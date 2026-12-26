// Regression test for: PDF renderer daemon failures are now detected at
// construction time instead of silently stalling the first render request.
#include <catch_amalgamated.hpp>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include "turbo_ocr/common/errors.h"
#include "turbo_ocr/pdf/render/pdf_renderer.h"
#include "../../src/pdf/render/pdf_renderer_internal.h"

namespace fs = std::filesystem;
using turbo_ocr::render::PdfRenderer;

namespace {

// Write a shell script that exits with the given code and return its path.
// Caller must unlink; the test uses /tmp so the kernel cleans up on reboot.
std::string write_stub(const char *basename, int exit_code) {
  std::string path = std::string("/tmp/") + basename + "_" + std::to_string(::getpid());
  {
    std::ofstream o(path);
    o << "#!/bin/sh\nexit " << exit_code << '\n';
  }
  REQUIRE(chmod(path.c_str(), 0755) == 0);
  return path;
}

struct EnvScope {
  std::string key;
  bool had;
  std::string prev;
  EnvScope(const char *k, const char *v) : key(k) {
    if (const char *p = std::getenv(k)) { had = true; prev = p; } else { had = false; }
    ::setenv(k, v, 1);
  }
  ~EnvScope() {
    if (had) ::setenv(key.c_str(), prev.c_str(), 1);
    else ::unsetenv(key.c_str());
  }
};

} // namespace

TEST_CASE("PdfRenderer ctor throws when the binary path doesn't exist", "[pdf_renderer][liveness]") {
  EnvScope scope{"FASTPDF2PNG_PATH", "/nonexistent/fastpdf2png-does-not-exist"};
  REQUIRE_THROWS_AS(PdfRenderer(1, 1), turbo_ocr::PdfRenderError);
}

TEST_CASE("PdfRenderer ctor throws when the binary exits immediately (execl succeeds, program fails)",
          "[pdf_renderer][liveness]") {
  std::string stub = write_stub("turbo_ocr_pdf_liveness_stub", 7);
  EnvScope scope{"FASTPDF2PNG_PATH", stub.c_str()};

  // Without the liveness probe this would return cleanly and the first render
  // call would block on a dead pipe. With the fix it raises before we ever
  // accept requests.
  REQUIRE_THROWS_AS(PdfRenderer(2, 1), turbo_ocr::PdfRenderError);

  ::unlink(stub.c_str());
}

// A binary built for another CPU fails exec() with ENOEXEC and, before this
// check existed, surfaced as "fastpdf2png binary not found" although the file
// was right there. The probe must name the architecture instead.
TEST_CASE("PdfRenderer ctor names a wrong-architecture binary", "[pdf_renderer][liveness][elf]") {
  // 20-byte ELF header for the architecture this test was NOT built for.
#if defined(__x86_64__)
  const unsigned char e_machine[2] = {0xb7, 0x00};  // EM_AARCH64
  const char *expected = "built for aarch64; this machine is x86-64";
#else
  const unsigned char e_machine[2] = {0x3e, 0x00};  // EM_X86_64
  const char *expected = "built for x86-64; this machine is aarch64";
#endif
  std::string path = "/tmp/turbo_ocr_pdf_wrong_arch_" + std::to_string(::getpid());
  {
    unsigned char hdr[20] = {0x7f, 'E', 'L', 'F', 2, 1, 1};
    hdr[16] = 2; hdr[17] = 0;
    hdr[18] = e_machine[0]; hdr[19] = e_machine[1];
    std::ofstream o(path, std::ios::binary);
    o.write(reinterpret_cast<const char *>(hdr), sizeof hdr);
  }
  REQUIRE(chmod(path.c_str(), 0755) == 0);
  EnvScope scope{"FASTPDF2PNG_PATH", path.c_str()};

  REQUIRE_THROWS_WITH(PdfRenderer(1, 1), Catch::Matchers::ContainsSubstring(expected));

  ::unlink(path.c_str());
}

TEST_CASE("PdfRenderer stale sweep spares a live job's files",
          "[pdf_renderer][sweep]") {
  const std::string stub =
      "/tmp/turbo_ocr_pdf_sweep_stub_" + std::to_string(::getpid());
  {
    std::ofstream o(stub);
    o << "#!/bin/sh\n"
         "while IFS=\"$(printf '\\t')\" read -r cmd pdf rest; do\n"
         "  [ \"$cmd\" = QUIT ] && exit 0\n"
         "  case \"$pdf\" in\n"
         "    */turboocr-sync-*) printf 'ERROR cannot open %s\\n' \"$pdf\" ;;\n"
         "    *) echo 'OK 0' ;;\n"
         "  esac\n"
         "done\n";
  }
  REQUIRE(chmod(stub.c_str(), 0755) == 0);
  EnvScope scope{"FASTPDF2PNG_PATH", stub.c_str()};

  const auto backdate = [](const fs::path &p) {
    fs::last_write_time(p, fs::file_time_type::clock::now() -
                               std::chrono::hours(2));
  };
  const fs::path orphan =
      "/tmp/ocr_out_orphan_test_" + std::to_string(::getpid());
  fs::create_directory(orphan);
  backdate(orphan);

  PdfRenderer renderer(1, 1);
  const uint8_t pdf[] = {'%', 'P', 'D', 'F'};
  std::string dir, file;
  {
    auto handle = renderer.render_streamed(pdf, sizeof pdf, 72,
                                           [](int, std::string) {});
    dir = handle.ppm_tmpdir;
    file = handle.pdf_tmpfile;
    backdate(dir);
    backdate(file);
    turbo_ocr::render::pdfrdetail::sweep_stale_temp_entries();
    CHECK(fs::exists(dir));
    CHECK(fs::exists(file));
    CHECK_FALSE(fs::exists(orphan));
  }
  CHECK_FALSE(fs::exists(dir));
  CHECK_FALSE(fs::exists(file));

  ::unlink(stub.c_str());
}

TEST_CASE("PdfRenderer timeout counts idle time, not the whole render",
          "[pdf_renderer][timeout]") {
  const std::string stub =
      "/tmp/turbo_ocr_pdf_slow_stub_" + std::to_string(::getpid());
  {
    std::ofstream o(stub);
    o << "#!/bin/sh\n"
         "while IFS=\"$(printf '\\t')\" read -r cmd pdf pattern rest; do\n"
         "  [ \"$cmd\" = QUIT ] && exit 0\n"
         "  case \"$pdf\" in\n"
         "    */turboocr-sync-*) printf 'ERROR cannot open %s\\n' \"$pdf\" ;;\n"
         // Each page is removed at once, as a fast consumer would.
         "    *) for i in 1 2 3 4 5 6; do sleep 0.3; : > \"${pattern%/*}/w$i\"; rm \"${pattern%/*}/w$i\"; done\n"
         "       echo 'OK 0' ;;\n"
         "  esac\n"
         "done\n";
  }
  REQUIRE(chmod(stub.c_str(), 0755) == 0);
  EnvScope scope{"FASTPDF2PNG_PATH", stub.c_str()};
  EnvScope limit{"PDF_RENDER_REPLY_TIMEOUT_MS", "1000"};

  PdfRenderer renderer(1, 1);
  const uint8_t pdf[] = {'%', 'P', 'D', 'F'};
  // 1.8 s in total, never more than 0.3 s without a page.
  CHECK(renderer.render(pdf, sizeof pdf).empty());

  ::unlink(stub.c_str());
}

TEST_CASE("PdfRenderer kills a daemon that times out twice",
          "[pdf_renderer][timeout]") {
  const std::string stub =
      "/tmp/turbo_ocr_pdf_hang_stub_" + std::to_string(::getpid());
  const std::string pids = stub + ".pids";
  {
    std::ofstream o(stub);
    o << "#!/bin/sh\n"
         "echo $$ >> " << pids << "\n"
         "while read -r line; do\n"
         "  [ \"$line\" = QUIT ] && exit 0\n"
         "  sleep 30\n"
         "done\n";
  }
  REQUIRE(chmod(stub.c_str(), 0755) == 0);
  EnvScope scope{"FASTPDF2PNG_PATH", stub.c_str()};
  EnvScope limit{"PDF_RENDER_REPLY_TIMEOUT_MS", "300"};

  PdfRenderer renderer(1, 1);
  const uint8_t pdf[] = {'%', 'P', 'D', 'F'};
  CHECK_THROWS_AS(renderer.render(pdf, sizeof pdf), turbo_ocr::PdfRenderError);

  std::ifstream in(pids);
  pid_t first = 0, second = 0;
  REQUIRE(in >> first >> second);
  CHECK(::kill(first, 0) == -1);
  CHECK(::kill(second, 0) == -1);

  ::unlink(stub.c_str());
  ::unlink(pids.c_str());
}

// A line left over on the pipe must not become the next command's reply: the
// caller would get another document's page count.
TEST_CASE("PdfRenderer skips stale daemon replies", "[pdf_renderer][protocol]") {
  const std::string stub =
      "/tmp/turbo_ocr_pdf_stale_stub_" + std::to_string(::getpid());
  {
    std::ofstream o(stub);
    o << "#!/bin/sh\n"
         "while IFS=\"$(printf '\\t')\" read -r cmd pdf rest; do\n"
         "  [ \"$cmd\" = QUIT ] && exit 0\n"
         "  case \"$pdf\" in\n"
         "    */turboocr-sync-*) printf 'ERROR cannot open %s\\n' \"$pdf\" ;;\n"
         "    *) printf 'OK 9\\nOK 0\\n' ;;\n"
         "  esac\n"
         "done\n";
  }
  REQUIRE(chmod(stub.c_str(), 0755) == 0);
  EnvScope scope{"FASTPDF2PNG_PATH", stub.c_str()};

  PdfRenderer renderer(1, 1);
  const uint8_t pdf[] = {'%', 'P', 'D', 'F'};
  // "OK 9" is stale; the reply to this command is "OK 0". Twice, so the pipe
  // is shown to be in step afterwards.
  CHECK(renderer.render(pdf, sizeof pdf).empty());
  CHECK(renderer.render(pdf, sizeof pdf).empty());

  ::unlink(stub.c_str());
}

TEST_CASE("PdfRenderer rejects a page count that is not the document's",
          "[pdf_renderer][protocol]") {
  const std::string stub =
      "/tmp/turbo_ocr_pdf_count_stub_" + std::to_string(::getpid());
  {
    std::ofstream o(stub);
    o << "#!/bin/sh\n"
         "while IFS=\"$(printf '\\t')\" read -r cmd pdf rest; do\n"
         "  [ \"$cmd\" = QUIT ] && exit 0\n"
         "  case \"$pdf\" in\n"
         "    */turboocr-sync-*) printf 'ERROR cannot open %s\\n' \"$pdf\" ;;\n"
         "    *) echo 'OK 3' ;;\n"
         "  esac\n"
         "done\n";
  }
  REQUIRE(chmod(stub.c_str(), 0755) == 0);
  EnvScope scope{"FASTPDF2PNG_PATH", stub.c_str()};

  PdfRenderer renderer(1, 1);
  const std::string one_page =
      "%PDF-1.4\n"
      "1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
      "2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
      "3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 10 10]>>endobj\n"
      "trailer<</Root 1 0 R>>\n%%EOF\n";
  CHECK_THROWS_WITH(
      renderer.render(reinterpret_cast<const uint8_t *>(one_page.data()),
                      one_page.size()),
      Catch::Matchers::ContainsSubstring("3 pages for a 1-page"));

  ::unlink(stub.c_str());
}
