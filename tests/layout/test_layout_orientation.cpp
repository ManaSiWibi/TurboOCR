// Unit tests for the horizontal-text guard that fixes PP-DocLayoutV4's
// "vertical_text" over-labelling on horizontal scanned text.

#include <catch_amalgamated.hpp>

#include <cstdint>
#include <vector>

#include "turbo_ocr/layout/layout_text_orientation.h"

using turbo_ocr::layout::LayoutBox;
using turbo_ocr::layout::horizontal_text_profile_score;
using turbo_ocr::layout::kTextClassId;
using turbo_ocr::layout::kVerticalTextClassId;
using turbo_ocr::layout::relabel_horizontal_vertical_text;

namespace {

LayoutBox make_box(int x0, int y0, int x1, int y1, int class_id) {
  LayoutBox lb;
  lb.class_id = class_id;
  lb.score = 0.9f;
  lb.box[0] = {x0, y0};
  lb.box[1] = {x1, y0};
  lb.box[2] = {x1, y1};
  lb.box[3] = {x0, y1};
  return lb;
}

// White page with dark horizontal text-like bands (or vertical columns).
std::vector<uint8_t> make_page(int w, int h, bool horizontal) {
  std::vector<uint8_t> page(static_cast<size_t>(w) * h * 3, 245);
  const auto ink = [&](int x, int y) {
    const size_t p = (static_cast<size_t>(y) * w + x) * 3;
    page[p] = page[p + 1] = page[p + 2] = 25;
  };
  if (horizontal) {
    for (int y = 8; y < h - 8; ++y) {
      if ((y - 8) % 16 >= 5) continue;
      for (int x = 6; x < w - 6; ++x) ink(x, y);
    }
  } else {
    for (int x = 8; x < w - 8; ++x) {
      if ((x - 8) % 16 >= 5) continue;
      for (int y = 6; y < h - 6; ++y) ink(x, y);
    }
  }
  return page;
}

} // namespace

TEST_CASE("horizontal line structure scores positive, vertical negative",
          "[layout][orientation]") {
  constexpr int w = 64, h = 120;
  const auto horizontal = make_page(w, h, true);
  const auto vertical = make_page(w, h, false);
  REQUIRE(horizontal_text_profile_score(horizontal.data(), w, h, w * 3, 3) >
          0.05f);
  REQUIRE(horizontal_text_profile_score(vertical.data(), w, h, w * 3, 3) <
          0.0f);
}

TEST_CASE("tall vertical_text box is relabelled when it holds horizontal lines",
          "[layout][orientation]") {
  constexpr int w = 64, h = 120;
  const auto page = make_page(w, h, true);
  std::vector<LayoutBox> boxes{make_box(0, 0, w, h, kVerticalTextClassId)};
  relabel_horizontal_vertical_text(boxes, page.data(), w, h, w * 3, 3);
  REQUIRE(boxes[0].class_id == kTextClassId);
}

TEST_CASE("tall vertical_text box with vertical columns stays vertical_text",
          "[layout][orientation]") {
  constexpr int w = 64, h = 120;
  const auto page = make_page(w, h, false);
  std::vector<LayoutBox> boxes{make_box(0, 0, w, h, kVerticalTextClassId)};
  relabel_horizontal_vertical_text(boxes, page.data(), w, h, w * 3, 3);
  REQUIRE(boxes[0].class_id == kVerticalTextClassId);
}

TEST_CASE("wide vertical_text box is relabelled without needing pixels",
          "[layout][orientation]") {
  std::vector<LayoutBox> boxes{
      make_box(0, 0, 200, 80, kVerticalTextClassId),
      make_box(0, 0, 120, 120, kTextClassId),
  };
  relabel_horizontal_vertical_text(boxes, nullptr, 200, 200, 0, 3);
  REQUIRE(boxes[0].class_id == kTextClassId);
  REQUIRE(boxes[1].class_id == kTextClassId);
}
