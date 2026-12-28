#include <catch_amalgamated.hpp>

#include "turbo_ocr/detection/tiled_retry.h"

using turbo_ocr::Box;
using turbo_ocr::GpuImage;
using turbo_ocr::detection::retry_sparse;

namespace {
Box line(int x, int y, int width) {
  Box box{};
  box[0] = {x, y};
  box[1] = {x + width, y};
  box[2] = {x + width, y + 16};
  box[3] = {x, y + 16};
  return box;
}
}  // namespace

TEST_CASE("Overlapping views keep one complete line and preserve nearby text") {
  constexpr size_t pitch = 6208;
  std::vector<unsigned char> pixels(pitch * 500);
  std::vector<Box> boxes{line(12, 4, 330)};
  retry_sparse({pixels.data(), pitch, 500, 2000}, boxes, [&](const auto& views, const auto& dims) {
    REQUIRE(views.size() == 3);
    CHECK(views[1].step == pitch);
    CHECK(views[1].data == pixels.data() + 488 * 3);
    CHECK(dims[2].first == 500);
    return std::vector<std::vector<Box>>{{line(13, 5, 329), line(900, 60, 123)},
                                         {line(412, 60, 320), line(412, 81, 320)},
                                         {line(0, 61, 244)}};
  });
  CHECK(boxes == std::vector<Box>{line(12, 4, 330), line(900, 60, 320), line(900, 81, 320)});
}

TEST_CASE("Tiled retry maps the final batch back to the bottom edge") {
  std::vector<unsigned char> pixels(600 * 4200);
  std::vector<Box> boxes;
  int calls = 0;
  retry_sparse({pixels.data(), 600, 4200, 200}, boxes, [&](const auto& views, const auto&) {
    std::vector<std::vector<Box>> results(views.size());
    if (++calls == 2) results.back().push_back(line(8, 1000, 80));
    return results;
  });
  CHECK(boxes == std::vector<Box>{line(8, 4176, 80)});
}

TEST_CASE("Small, dense and over-budget pages retain baseline detection") {
  std::vector<unsigned char> pixels(1);
  for (auto [side, count] : {std::pair{1024, 1}, {3000, 64}, {16384, 1}}) {
    std::vector<Box> boxes(count, line(2, 3, 100));
    retry_sparse({pixels.data(), 3, side, side}, boxes, [](auto&, auto&) {
      FAIL("Unexpected tile inference");
      return std::vector<std::vector<Box>>{};
    });
    CHECK(boxes.size() == static_cast<size_t>(count));
  }
}
