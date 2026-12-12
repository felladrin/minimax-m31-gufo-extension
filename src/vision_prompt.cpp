#include <algorithm>
#include <fstream>
#include <gufo/ext/sha256.hpp>
#include <stdexcept>
#include <string>

#include "vision.hpp"

// The parts of image input that use Gufo's host (image decoding, SHA-256):
// built into the module only.
namespace gufo::models::minimax_m31::vision {
namespace {

void HashU32(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
                                          static_cast<std::uint8_t>(value >> 16),
                                          static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

void HashText(crypto::Sha256Hasher& hash, std::string_view text) {
  HashU32(hash, static_cast<std::uint32_t>(text.size()));
  hash.Update({reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

}  // namespace

std::string MmprojIdentity(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("mmproj: cannot open " + path);
  crypto::Sha256Hasher hash;
  std::vector<char> chunk(16 << 20);
  while (in) {
    in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    const auto n = static_cast<std::size_t>(in.gcount());
    if (n) hash.Update({reinterpret_cast<const std::uint8_t*>(chunk.data()), n});
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex;
  for (const std::uint8_t b : hash.Digest()) {
    hex += kHex[b >> 4];
    hex += kHex[b & 15];
  }
  return "minimax-m31-mmproj-sha256:" + hex;
}

Prompt Expand(std::span<const std::int32_t> rendered, std::span<const ImageInput> images,
              std::string_view encoder_identity, std::size_t max_context, std::size_t image_budget,
              bool size_only) {
  const auto placeholders = static_cast<std::size_t>(std::count(rendered.begin(), rendered.end(), kImageToken));
  if (placeholders != images.size())
    throw std::invalid_argument("the prompt has " + std::to_string(placeholders) + " image placeholders for " +
                                std::to_string(images.size()) + " images");
  CheckImageBudget(rendered.size() - placeholders, placeholders, image_budget);
  Prompt prompt;
  crypto::Sha256Hasher all;
  HashText(all, kPreprocessingVersion);
  HashText(all, encoder_identity);
  std::size_t next = 0;
  for (std::size_t r = 0; r < rendered.size(); ++r) {
    if (rendered[r] != kImageToken) {
      prompt.tokens.push_back(rendered[r]);
      continue;
    }
    const auto& input = images[next++];
    if (!input.bytes) throw std::invalid_argument("image without bytes");
    const core::Image decoded = core::DecodeImage(*input.bytes);
    PreparedImage image;
    image.grid = PlanGrid(decoded.width, decoded.height, input.low_detail ? kLowDetailMaxTokens : kMaxTokens);
    prompt.tokens.push_back(kImageStartToken);
    image.offset = static_cast<std::uint32_t>(prompt.tokens.size());
    prompt.tokens.insert(prompt.tokens.end(), image.grid.Tokens(), kImageToken);
    prompt.tokens.push_back(kImageEndToken);
    if (prompt.tokens.size() > max_context)
      throw std::invalid_argument("the prompt with its images exceeds the context (" + std::to_string(max_context) +
                                  " tokens)");
    if (size_only) continue;
    image.pixels = std::make_shared<const core::Image>(ResizeBicubic(decoded, image.grid.width, image.grid.height));
    HashU32(all, image.offset);
    HashU32(all, image.grid.width);
    HashU32(all, image.grid.height);
    all.Update(image.pixels->pixels);
    image.prefix_identity = all.Digest();
    prompt.images.push_back(std::move(image));
  }
  if (!prompt.images.empty()) {
    const auto& digest = prompt.images.back().prefix_identity;
    prompt.cache_identity.assign(digest.begin(), digest.end());
  }
  return prompt;
}

}  // namespace gufo::models::minimax_m31::vision
