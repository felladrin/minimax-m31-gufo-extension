#pragma once

#include <gufo/ext/options.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string_view>

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::models::minimax_m31 {

namespace engine {
struct Options;
}  // namespace engine

inline constexpr std::string_view kModelId = "MiniMax-M3.1-Flash";
inline constexpr std::string_view kStateAbi = "minimax-m31-kv-v1";
// Positions per session when --context is not given. A position takes
// 153,600 bytes of rows (4.69 GiB at 32,768); the native 1,048,576 would not
// fit beside the weights.
inline constexpr int kDefaultContext = 32768;

// The sampling the GGUF recommends (general.sampling.temp, top_p, top_k;
// Unsloth's MiniMax-M3.1 file: temperature 1.0, top_p 0.95), for every
// thinking mode. Missing keys stay neutral.
std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader& reader);

// --expert-cache-gib and --prefill-ubatch; throws std::invalid_argument.
void ApplyProviderOptions(const ext::ParsedOptions& given,
                          engine::Options& options);

}  // namespace gufo::models::minimax_m31
