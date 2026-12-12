#pragma once

#include <gufo/ext/text.hpp>
#include <string>
#include <vector>

namespace gufo::models::minimax_m31 {

// Text of a rendered prompt. `framing` pieces are written by the template and
// may spell special tokens; the rest is client text, tokenized as plain text.
struct PromptPiece {
  std::string text;
  bool framing{false};
};

enum class ThinkingMode { kAdaptive, kOn, kOff };

// MiniMax-M3.1's chat template (the GGUF's `tokenizer.chat_template`), ported
// by hand. OpenAI system and developer messages are the template's developer
// role; its higher-priority `root` system turn keeps the default text.
// Thinking on ends the prompt with `<mm:think>`, off with `</mm:think>` (the
// template's "thinking disabled" prefix); adaptive adds nothing.
std::vector<PromptPiece> RenderChat(const ext::ChatRequest& request,
                                    bool add_generation_prompt = true);
ThinkingMode ResolveThinking(const ReasoningOptions& reasoning);
std::string JoinPieces(const std::vector<PromptPiece>& pieces);

inline constexpr std::string_view kThinkOpen = "<mm:think>";
inline constexpr std::string_view kThinkClose = "</mm:think>";
inline constexpr std::string_view kNs = "]<]minimax[>[";
inline constexpr std::string_view kToolCallOpen = "]<]minimax[>[<tool_call>";
inline constexpr std::string_view kToolCallClose = "]<]minimax[>[</tool_call>";

}  // namespace gufo::models::minimax_m31
