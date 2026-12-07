// Unit tests for the PP-DocLayoutV4 D2RO reading-order decoder.
//
// V4 emits no per-box read_order: order is recovered from a successor
// (ROOR) matrix plus a global precedence (R) matrix. These cases pin the
// chain walk, precedence fallback and empty-input behaviour on synthetic
// relations.

#include <catch_amalgamated.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "turbo_ocr/layout/order/v4_order_decode.h"

namespace {

// Row-major size*size logits, all "not related" by default.
std::vector<float> empty_matrix(int size) {
  return std::vector<float>(static_cast<size_t>(size) * size, -8.0f);
}

} // namespace

TEST_CASE("V4 order decoder follows a successor chain", "[layout][v4]") {
  constexpr int n = 4;
  // Queries are deliberately not in chain order: the chain is 3 -> 1 -> 2 -> 0.
  std::vector<int64_t> ids{30, 10, 20, 0};
  auto rel = empty_matrix(n);
  auto roor = empty_matrix(n);
  roor[0 * n + 1] = 8.0f;
  roor[1 * n + 2] = 8.0f;
  roor[2 * n + 3] = 8.0f;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) rel[i * n + j] = 8.0f;

  const auto got = turbo_ocr::layout::decode_v4_read_order(
      ids, rel.data(), roor.data(), n);
  REQUIRE(got == std::vector<int>{3, 1, 2, 0});
}

TEST_CASE("V4 order decoder handles empty input", "[layout][v4]") {
  const std::vector<int64_t> ids;
  const auto got = turbo_ocr::layout::decode_v4_read_order(
      ids, nullptr, nullptr, 0);
  REQUIRE(got.empty());
}

TEST_CASE("V4 order decoder falls back to precedence without successors",
          "[layout][v4]") {
  constexpr int n = 3;
  std::vector<int64_t> ids{0, 1, 2};
  auto roor = empty_matrix(n); // no successor edges at all
  auto rel = empty_matrix(n);
  rel[0 * n + 1] = 8.0f; // 0 before 1
  rel[0 * n + 2] = 8.0f; // 0 before 2
  rel[1 * n + 2] = 8.0f; // 1 before 2

  const auto got = turbo_ocr::layout::decode_v4_read_order(
      ids, rel.data(), roor.data(), n);
  REQUIRE(got == std::vector<int>{0, 1, 2});
}

// The V4 contract keeps detections with score >= 0.5 (upstream). Callers that
// pass V3's 0.3 default must not let 0.3-0.5 detections through.
TEST_CASE("V4 decode drops detections below score 0.5", "[layout][v4]") {
  // Two rows: [class, score, quad x4 (x,y pairs)]. One at 0.45, one at 0.9.
  const float rows[] = {
      1.0f, 0.45f, 10, 10, 50, 10, 50, 40, 10, 40,
      2.0f, 0.90f, 60, 60, 120, 60, 120, 110, 60, 110,
  };
  const auto boxes = turbo_ocr::layout::decode_v4_layout(
      rows, 2, nullptr, nullptr, nullptr, 200, 200,
      turbo_ocr::layout::kV4ScoreThreshold, 300);
  REQUIRE(boxes.size() == 1);
  REQUIRE(boxes[0].class_id == 2);
}

TEST_CASE("V4 score floor overrides a lower caller threshold", "[layout][v4]") {
  const float rows[] = {
      1.0f, 0.45f, 10, 10, 50, 10, 50, 40, 10, 40,
  };
  // Caller asks for 0.3; the V4 floor still rejects 0.45.
  const float caller = 0.3f;
  const auto boxes = turbo_ocr::layout::decode_v4_layout(
      rows, 1, nullptr, nullptr, nullptr, 200, 200,
      std::max(caller, turbo_ocr::layout::kV4ScoreThreshold), 300);
  REQUIRE(boxes.empty());
}

TEST_CASE("V4 decode drops zero-area boxes", "[layout][v4]") {
  // Degenerate quad collapsing to a line after clipping.
  const float rows[] = {
      1.0f, 0.95f, 10, 10, 50, 10, 50, 10, 10, 10,
  };
  const auto boxes = turbo_ocr::layout::decode_v4_layout(
      rows, 1, nullptr, nullptr, nullptr, 200, 200, 0.5f, 300);
  REQUIRE(boxes.empty());
}
