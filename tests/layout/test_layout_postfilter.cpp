// Unit tests for the shared layout post-decode cleanup.
//
// Regression: a full-bleed page is detected as one class-14 "image" box that
// covers almost the whole page. The old oversized-image filter dropped those
// boxes (>82% portrait / >93% landscape), so TurboOCR returned no image box
// for a full-page photo. The postfilter must keep them.

#include <catch_amalgamated.hpp>

#include "turbo_ocr/layout/layout_postfilter.h"

using turbo_ocr::layout::LayoutBox;
using turbo_ocr::layout::postfilter_layout_boxes;

namespace {

LayoutBox make_box(int x0, int y0, int x1, int y1, int class_id, float score) {
  LayoutBox lb;
  lb.class_id = class_id;
  lb.score = score;
  lb.box[0] = {x0, y0};
  lb.box[1] = {x1, y0};
  lb.box[2] = {x1, y1};
  lb.box[3] = {x0, y1};
  return lb;
}

} // namespace

TEST_CASE("postfilter keeps a full-bleed portrait image box",
          "[layout][postfilter]") {
  constexpr int w = 1000, h = 1400;
  const auto out = postfilter_layout_boxes(
      {make_box(0, 0, w - 1, h - 1, 14, 0.94f)}, h, w);
  REQUIRE(out.size() == 1);
  REQUIRE(out[0].class_id == 14);
}

TEST_CASE("postfilter keeps a full-bleed landscape image box",
          "[layout][postfilter]") {
  constexpr int w = 1400, h = 1000;
  const auto out = postfilter_layout_boxes(
      {make_box(0, 0, w - 1, h - 1, 14, 0.90f)}, h, w);
  REQUIRE(out.size() == 1);
  REQUIRE(out[0].class_id == 14);
}
