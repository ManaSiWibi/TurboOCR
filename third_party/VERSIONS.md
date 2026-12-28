# Vendored third-party libraries

Pinned versions of the libraries vendored under `third_party/`. Update this file
whenever a vendored library is bumped, and re-record the upstream URL and the
exact version/commit you pulled.

| Library | Vendored as | Pinned version / commit | Upstream |
|---|---|---|---|
| nlohmann/json | `nlohmann/json.hpp` (single header) | 3.12.0 | https://github.com/nlohmann/json/releases/tag/v3.12.0 |
| CLI11 | `cli11/CLI11.hpp` (single header) | 2.7.2 | https://github.com/CLIUtils/CLI11/releases/tag/v2.7.2 |
| ONNX Runtime | fetched into `onnxruntime/` (prebuilt) | 1.32.0 | https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0 |
| Catch2 | `catch2/catch_amalgamated.{hpp,cpp}` | 3.16.1 | https://github.com/catchorg/Catch2/releases/tag/v3.16.1 |
| Clipper | `clipper/clipper.{hpp,cpp}` | 6.4.2 | https://sourceforge.net/projects/polyclipping/ |
| Wuffs | `wuffs/wuffs-v0.4.c` (single file) | 0.4.0-alpha.13+4116.20261212 (tag `v0.4.0-alpha.13`) | https://github.com/google/wuffs |
| simdutf | `simdutf/simdutf.{h,cpp}` (amalgamated) | 9.6.0 | https://github.com/simdutf/simdutf/releases/tag/v9.6.0 |
| PDFium (bblanchon binaries) | vendored x86-64 SDK in `pdfium/`; CMake (`cmake/TurboPdfium.cmake`) fetches the target's build into `build/_deps/` when the vendored one is another architecture; `scripts/install_pdfium.sh` does the same in place for Docker | `chromium/8230` (pinned in both; SHA256-verified per arch — x64 `c6574db9…ad63a8`, arm64 `2aa7b686…ae5842`) | https://github.com/bblanchon/pdfium-binaries |
| fastpdf2png (PDF page renderer) | built from source by CMake (`cmake/TurboFastpdf2png.cmake`) into `build/fastpdf2png`; `scripts/install_fastpdf2png.sh` builds it into `bin/` for Docker; the x86-64 copies committed in `bin/` are a fallback for x86-64 only | v2.0.10, commit `8358bdc1` (pinned in both) | https://github.com/aiptimizer/fastpdf2png |

## ONNX Runtime checksum pinning

The prebuilt ONNX Runtime tarball is fetched by `CMakeLists.txt` (CPU-only build)
when no system/vendored copy is found.

- **x86_64** (`onnxruntime-linux-x64-1.32.0.tgz`): pinned by default —
  SHA256 `bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503`.
- **aarch64** (`onnxruntime-linux-aarch64-1.32.0.tgz`): no verified default hash
  is shipped. The build fails with a hard error unless you pin the hash with
  `-DORT_SHA256=<sha256>`. To pin it: download the release tarball, run
  `sha256sum` on it, record the value here, and pass it via `-DORT_SHA256=`.
  `-DALLOW_UNVERIFIED_ORT=ON` bypasses the check for CI/dev only and emits a
  warning; never use it for release builds.
