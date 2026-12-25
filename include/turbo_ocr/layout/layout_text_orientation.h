#pragma once

// PP-DocLayoutV4 mislabels some horizontally set scanned text blocks as
// "vertical_text" (observed on 1940s Dutch newspaper scans; the official
// PaddleX / HuggingFace model does the same). Genuine vertical text is set in
// columns: its box is taller than wide and its ink profile alternates between
// columns. Two cheap signals let us take back only boxes that are clearly
// horizontal: an AABB at least as wide as tall, or an ROI whose row-wise ink
// profile varies more than its column-wise profile.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "turbo_ocr/layout/layout_types.h"

namespace turbo_ocr::layout {

inline constexpr int kTextClassId = 22;
inline constexpr int kVerticalTextClassId = 23;
static_assert(kLayoutLabels[kTextClassId] == "text" &&
                  kLayoutLabels[kVerticalTextClassId] == "vertical_text",
              "layout class indices drifted — update layout_text_orientation.h");

// Row-profile difference minus column-profile difference, normalized to
// [-1, 1]. Positive = horizontal text lines (rows alternate ink/blank),
// negative = vertical text columns (columns alternate ink/blank).
inline float horizontal_text_profile_score(const uint8_t *pixels, int width,
                                           int height, int step,
                                           int channels) {
  if (!pixels || width < 8 || height < 8 || step <= 0 || channels < 1)
    return 0.0f;

  const size_t n = static_cast<size_t>(width) * height;
  std::vector<uint8_t> lum(n);
  std::array<uint64_t, 256> hist{};
  for (int y = 0; y < height; ++y) {
    const uint8_t *row = pixels + static_cast<size_t>(y) * step;
    for (int x = 0; x < width; ++x) {
      const uint8_t *p = row + static_cast<size_t>(x) * channels;
      unsigned sum = 0;
      for (int c = 0; c < channels; ++c) sum += p[c];
      const uint8_t v = static_cast<uint8_t>(sum / channels);
      lum[static_cast<size_t>(y) * width + x] = v;
      ++hist[v];
    }
  }

  // Otsu threshold separates ink from paper without assuming a fixed level.
  const uint64_t total = static_cast<uint64_t>(n);
  uint64_t hist_sum = 0;
  for (int t = 0; t < 256; ++t) hist_sum += static_cast<uint64_t>(t) * hist[t];
  uint64_t w_bg = 0, sum_bg = 0;
  double best_var = -1.0;
  int threshold = 127;
  for (int t = 0; t < 256; ++t) {
    w_bg += hist[t];
    if (w_bg == 0) continue;
    const uint64_t w_fg = total - w_bg;
    if (w_fg == 0) break;
    sum_bg += static_cast<uint64_t>(t) * hist[t];
    const double mean_bg = static_cast<double>(sum_bg) / w_bg;
    const double mean_fg =
        static_cast<double>(hist_sum - sum_bg) / static_cast<double>(w_fg);
    const double var =
        static_cast<double>(w_bg) * static_cast<double>(w_fg) *
        (mean_bg - mean_fg) * (mean_bg - mean_fg);
    if (var > best_var) {
      best_var = var;
      threshold = t;
    }
  }

  std::vector<float> row_frac(static_cast<size_t>(height), 0.0f);
  std::vector<float> col_frac(static_cast<size_t>(width), 0.0f);
  uint64_t ink = 0;
  for (int y = 0; y < height; ++y) {
    uint64_t row_ink = 0;
    const size_t off = static_cast<size_t>(y) * width;
    for (int x = 0; x < width; ++x) {
      if (lum[off + x] <= threshold) {
        ++row_ink;
        ++col_frac[x];
      }
    }
    ink += row_ink;
    row_frac[y] = static_cast<float>(row_ink) / width;
  }
  if (ink < 16 || ink * 20 > n * 19) return 0.0f; // blank / solid ROI
  for (int x = 0; x < width; ++x)
    col_frac[x] /= static_cast<float>(height);

  double row_mean = 0.0, col_mean = 0.0;
  for (float v : row_frac) row_mean += v;
  for (float v : col_frac) col_mean += v;
  row_mean /= height;
  col_mean /= width;

  double row_diff = 0.0, col_diff = 0.0;
  for (int y = 1; y < height; ++y)
    row_diff += std::fabs(row_frac[y] - row_frac[y - 1]);
  row_diff /= (height - 1);
  for (int x = 1; x < width; ++x)
    col_diff += std::fabs(col_frac[x] - col_frac[x - 1]);
  col_diff /= (width - 1);

  const double row_norm = row_diff / (row_mean + 1e-6);
  const double col_norm = col_diff / (col_mean + 1e-6);
  return static_cast<float>((row_norm - col_norm) /
                            (row_norm + col_norm + 1e-6));
}

// A tall box needs this much horizontal-profile evidence before relabelling;
// the wrong-label scans measured 0.10..0.58 on horizontal text and negative
// values on vertical columns.
inline constexpr float kHorizontalTextProfileThreshold = 0.05f;

inline bool vertical_text_is_horizontal(const LayoutBox &lb,
                                        const uint8_t *page, int page_w,
                                        int page_h, int step, int channels) {
  const int x0 = std::clamp(lb.box[0][0], 0, page_w);
  const int y0 = std::clamp(lb.box[0][1], 0, page_h);
  const int x1 = std::clamp(lb.box[2][0], 0, page_w);
  const int y1 = std::clamp(lb.box[2][1], 0, page_h);
  const int w = x1 - x0;
  const int h = y1 - y0;
  if (w <= 0 || h <= 0) return false;
  if (w >= h) return true; // genuine vertical columns are taller than wide
  if (!page) return false;
  const uint8_t *roi = page + static_cast<size_t>(y0) * step +
                       static_cast<size_t>(x0) * channels;
  return horizontal_text_profile_score(roi, w, h, step, channels) >=
         kHorizontalTextProfileThreshold;
}

inline void relabel_horizontal_vertical_text(std::vector<LayoutBox> &boxes,
                                             const uint8_t *page, int page_w,
                                             int page_h, int step,
                                             int channels) {
  for (auto &lb : boxes) {
    if (lb.class_id != kVerticalTextClassId) continue;
    if (vertical_text_is_horizontal(lb, page, page_w, page_h, step, channels))
      lb.class_id = kTextClassId;
  }
}

} // namespace turbo_ocr::layout
