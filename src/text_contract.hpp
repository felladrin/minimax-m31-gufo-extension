#pragma once

#include <gufo/ext/options.hpp>
#include <gufo/ext/text.hpp>

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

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

// MiniMax-M3.1's own tool-call syntax, as a Gufo tool dialect
// (gufo-org/gufo#1999). The model writes every tag behind its namespace token
// and closes each argument with a tag repeating its own key:
//
//   ]<]minimax[>[<tool_call>\n
//   ]<]minimax[>[<invoke name="get_weather">]<]minimax[>[<city>Recife]<]minimax[>[</city>]<]minimax[>[</invoke>\n
//   ]<]minimax[>[</tool_call>
//
// which is the GGUF chat template's rendering (tests/data/chat_template.jinja,
// the `to_xml` macro), byte for byte. TaggedArguments' value_close_prefix and
// value_close_suffix (gufo-org/gufo#2016) are what make the per-key closer
// expressible; without them the extension could only prompt for Gufo's JSON
// form.
inline constexpr std::string_view kToolDialectId = "minimax-m31";

// The call grammar, and the dialect's parser for Gufo's buffered and streamed
// response parsers. `markers` and the host's registry rules are Gufo's.
sampling::JsonConstraint::ToolSyntax ToolGrammarSyntax();
void ScanToolCalls(std::string_view text, std::span<const std::string_view> markers,
                   std::vector<ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial);
// The dialect the provider registers (host side, before any runner exists).
// Building it touches no host symbol, so the CPU checks can read it.
ext::ToolDialect Dialect();

}  // namespace gufo::models::minimax_m31
