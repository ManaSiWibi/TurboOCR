#pragma once

#include <string_view>

#include "turbo_ocr/common/geometry/box.h"
#include "turbo_ocr/decode/gpu_image.h"

namespace turbo_ocr::detection {

// Retain the full-page pass (especially headlines). Prefer complete lines
// over fragments at internal tile boundaries before recognition.
inline bool same_line(const Box& a, const Box& b) {
  const auto [l, t, r, d] = aabb(a);
  const auto [x, y, u, v] = aabb(b);
  const int dx = std::min(r, u) - std::max(l, x);
  const int dy = std::min(d, v) - std::max(t, y);
  return dx > 0 && dy > 0 && 5 * dx >= 4 * std::min(r - l, u - x) &&
         3 * dy >= 2 * std::min(d - t, v - y);
}

// Batch receives non-owning BGR views. Never change the source pitch.
template <class Batch>
void retry_sparse(const GpuImage& image, std::vector<Box>& boxes, Batch detect) {
  constexpr int side = 1024, stride = side - 128;
  const int w = image.cols, h = image.rows;
  if (std::max(w, h) < 2000 || boxes.size() >= 64) return;
  const int tw = std::min(w, side), th = std::min(h, side);
  const int nx = 1 + (w - tw + stride - 1) / stride;
  const int ny = 1 + (h - th + stride - 1) / stride;
  if (nx * ny > 64) return;
  auto origin = [&](int i) {
    return std::pair{(i % nx) * (w - tw) / std::max(1, nx - 1),
                     (i / nx) * (h - th) / std::max(1, ny - 1)};
  };
  std::vector<GpuImage> views;
  std::vector<std::pair<int, int>> dims;
  std::vector<Box> candidates;
  for (int first = 0; first < nx * ny; first += 4) {
    views.clear();
    dims.clear();
    for (int i = first; i < std::min(first + 4, nx * ny); ++i) {
      auto [x, y] = origin(i);
      views.push_back(
          {static_cast<unsigned char*>(image.data) + y * image.step + 3 * x, image.step, th, tw});
      dims.emplace_back(th, tw);
    }
    auto results = detect(views, dims);
    for (int j = 0; j < static_cast<int>(views.size()); ++j) {
      auto [x, y] = origin(first + j);
      for (auto b : results.at(j)) {
        for (auto& p : b.pts) {
          p[0] += x;
          p[1] += y;
        }
        if (candidates.size() >= 8192) return;  // noisy page: retain baseline
        candidates.push_back(b);
      }
    }
  }
  auto width = [](const Box& b) {
    auto r = aabb(b);
    return r[2] - r[0];
  };
  std::stable_sort(candidates.begin(), candidates.end(),
                   [&](const Box& a, const Box& b) { return width(a) > width(b); });
  auto merged = boxes;
  for (const auto& b : candidates) {
    if (std::none_of(merged.begin(), merged.end(), [&](const Box& a) { return same_line(a, b); }))
      merged.push_back(b);
    if (merged.size() > 2048) return;
  }
  if (merged.size() == boxes.size()) return;
  std::stable_sort(merged.begin(), merged.end(), [](const Box& a, const Box& b) {
    return std::pair{a[0][1], a[0][0]} < std::pair{b[0][1], b[0][0]};
  });
  boxes.swap(merged);
}

template <class Detector, class Stream>
std::vector<Box> detect_page(Detector& det, const GpuImage& image, Stream stream) {
  auto boxes = det.run(image, image.rows, image.cols, stream);
  static const bool enabled = [] {
    const char* s = std::getenv("DET_TILE_SPARSE");
    return s && std::string_view(s) == "1";
  }();
  if (enabled)
    retry_sparse(image, boxes, [&](const auto& tiles, const auto& dims) {
      return det.run_batch(tiles, dims, stream);
    });
  return boxes;
}
}  // namespace turbo_ocr::detection
