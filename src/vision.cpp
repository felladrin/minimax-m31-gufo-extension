#include "vision.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace gufo::models::minimax_m31::vision {
namespace {

// mtmd-image.cpp resize_pillow (Pillow's Resample.c): bicubic, a = -0.5.
constexpr int kPrecisionBits = 32 - 8 - 2;

double Bicubic(double x) {
  constexpr double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

struct Coefficients {
  std::vector<int> first, count;
  std::vector<std::int32_t> weights;  // [output][size]
  int size{0};
};

Coefficients Precompute(std::uint32_t input, std::uint32_t output) {
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(scale, 1.0);
  const double support = 2.0 * filter_scale;
  Coefficients c;
  c.size = static_cast<int>(std::ceil(support)) * 2 + 1;
  c.first.resize(output);
  c.count.resize(output);
  c.weights.assign(std::size_t{output} * c.size, 0);
  std::vector<double> k(c.size);
  for (std::uint32_t xx = 0; xx < output; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filter_scale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > static_cast<int>(input)) xmax = static_cast<int>(input);
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      k[x] = Bicubic((x + xmin - center + 0.5) * ss);
      ww += k[x];
    }
    for (int x = 0; x < xmax; ++x) {
      if (ww != 0.0) k[x] /= ww;
      // Pillow adds +/- 0.5 then truncates toward zero.
      const double scaled = k[x] * (1 << kPrecisionBits);
      c.weights[std::size_t{xx} * c.size + x] = static_cast<std::int32_t>(scaled + (k[x] < 0 ? -0.5 : 0.5));
    }
    c.first[xx] = xmin;
    c.count[xx] = xmax;
  }
  return c;
}

std::uint8_t Clip8(std::int32_t value) {
  return static_cast<std::uint8_t>(std::clamp(value >> kPrecisionBits, 0, 255));
}

core::Image Horizontal(const core::Image& image, std::uint32_t width) {
  const auto c = Precompute(image.width, width);
  core::Image out{.width = width, .height = image.height, .pixels = {}};
  out.pixels.resize(std::size_t{width} * image.height * 3);
  for (std::uint32_t y = 0; y < image.height; ++y) {
    const std::uint8_t* row = image.pixels.data() + std::size_t{y} * image.width * 3;
    for (std::uint32_t x = 0; x < width; ++x) {
      const std::int32_t* k = c.weights.data() + std::size_t{x} * c.size;
      std::int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      const std::uint8_t* p = row + std::size_t(c.first[x]) * 3;
      for (int i = 0; i < c.count[x]; ++i, p += 3) {
        s0 += p[0] * k[i];
        s1 += p[1] * k[i];
        s2 += p[2] * k[i];
      }
      std::uint8_t* d = out.pixels.data() + (std::size_t{y} * width + x) * 3;
      d[0] = Clip8(s0);
      d[1] = Clip8(s1);
      d[2] = Clip8(s2);
    }
  }
  return out;
}

core::Image Vertical(const core::Image& image, std::uint32_t height) {
  const auto c = Precompute(image.height, height);
  core::Image out{.width = image.width, .height = height, .pixels = {}};
  const std::size_t stride = std::size_t{image.width} * 3;
  out.pixels.resize(stride * height);
  std::vector<std::int32_t> acc(stride);
  for (std::uint32_t y = 0; y < height; ++y) {
    const std::int32_t* k = c.weights.data() + std::size_t{y} * c.size;
    std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
    for (int i = 0; i < c.count[y]; ++i) {
      const std::uint8_t* row = image.pixels.data() + std::size_t(c.first[y] + i) * stride;
      for (std::size_t x = 0; x < stride; ++x) acc[x] += row[x] * k[i];
    }
    for (std::size_t x = 0; x < stride; ++x) out.pixels[std::size_t{y} * stride + x] = Clip8(acc[x]);
  }
  return out;
}

}  // namespace

void CheckImageBudget(std::size_t text_tokens, std::size_t images, std::size_t max_context) {
  if (images > max_context / kMinImageSpan || text_tokens > max_context - images * kMinImageSpan)
    throw std::invalid_argument(std::to_string(images) + " images need at least " +
                                std::to_string(kMinImageSpan) + " tokens each, and the context holds " +
                                std::to_string(max_context) + " tokens with " + std::to_string(text_tokens) +
                                " text tokens");
}

Grid PlanGrid(std::uint32_t width, std::uint32_t height, std::uint32_t max_tokens) {
  if (width == 0 || height == 0) throw std::invalid_argument("image has no pixels");
  if (max_tokens < kMinTokens || max_tokens > kMaxTokens) throw std::invalid_argument("image token limit out of range");
  // mtmd-image.cpp calc_size_preserved_ratio, in its float arithmetic.
  constexpr int f = static_cast<int>(kFactor);
  constexpr int min_pixels = static_cast<int>(kMinTokens * kFactor * kFactor);
  const int max_pixels = static_cast<int>(max_tokens * kFactor * kFactor);
  const auto round_by = [](float x) { return static_cast<int>(std::round(x / static_cast<float>(f))) * f; };
  const auto ceil_by = [](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(f))) * f; };
  const auto floor_by = [](float x) { return static_cast<int>(std::floor(x / static_cast<float>(f))) * f; };
  const int w = static_cast<int>(width), h = static_cast<int>(height);
  int w_bar = std::max(f, round_by(static_cast<float>(w)));
  int h_bar = std::max(f, round_by(static_cast<float>(h)));
  if (static_cast<long long>(h_bar) * w_bar > max_pixels) {
    const float beta = std::sqrt(static_cast<float>(h) * w / max_pixels);
    h_bar = std::max(f, floor_by(h / beta));
    w_bar = std::max(f, floor_by(w / beta));
  } else if (static_cast<long long>(h_bar) * w_bar < min_pixels) {
    const float beta = std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(h) * w));
    h_bar = ceil_by(h * beta);
    w_bar = ceil_by(w * beta);
  }
  const Grid grid{static_cast<std::uint32_t>(w_bar), static_cast<std::uint32_t>(h_bar)};
  // An extreme aspect ratio can leave the bounds (mtmd encodes it anyway; the
  // encoder's buffers are sized for kMaxTokens).
  if (grid.Tokens() > max_tokens || grid.Tokens() == 0)
    throw std::invalid_argument("image aspect ratio is too extreme (" + std::to_string(width) + "x" +
                                std::to_string(height) + ")");
  return grid;
}

core::Image ResizeBicubic(const core::Image& image, std::uint32_t width, std::uint32_t height) {
  if (width == 0 || height == 0 || width > 65536 || height > 65536)
    throw std::invalid_argument("resize target out of range");
  if (image.pixels.size() != std::size_t{image.width} * image.height * 3)
    throw std::invalid_argument("image is not packed RGB8");
  if (width == image.width && height == image.height) return image;
  if (width == image.width) return Vertical(image, height);
  core::Image horizontal = Horizontal(image, width);
  return height == image.height ? horizontal : Vertical(horizontal, height);
}

std::vector<float> Normalize(const core::Image& image, const std::array<float, 3>& mean,
                             const std::array<float, 3>& std) {
  const std::size_t n = std::size_t{image.width} * image.height;
  std::vector<float> out(3 * n);
  for (std::size_t i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c)
      out[c * n + i] = (static_cast<float>(image.pixels[i * 3 + c]) / 255.0f - mean[c]) / std[c];
  return out;
}

std::span<const std::uint8_t> Prompt::IdentityForPrefix(std::size_t token_count) const {
  const PreparedImage* last = nullptr;
  for (const auto& image : images)
    if (image.offset < token_count) last = &image;
  if (!last) return {};
  return last->prefix_identity;
}

}  // namespace gufo::models::minimax_m31::vision
