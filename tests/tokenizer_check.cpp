// Standalone check of the tokenizer and chat template against llama.cpp's
// tokenization of the validation prompts (one user message, adaptive
// thinking). Each reference token file is decoded to text, the user message is
// cut out, rendered again and tokenized; the tokens must match exactly.
//
// Usage: tokenizer_check MODEL_FIRST_SHARD.gguf TOKENS_FILE...
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "gguf.h"
#include "tokenizer.hpp"

namespace mm = gufo::models::minimax_m31;

// The test renders no tools, so JSON parsing is never reached.
namespace gufo::json {
Value parse(std::string_view) { throw std::runtime_error("unused"); }
}  // namespace gufo::json

static std::unique_ptr<mm::Tokenizer> Load(const char* path) {
  gguf_init_params p = {true, nullptr};
  gguf_context* g = gguf_init_from_file(path, p);
  assert(g);
  const auto key = [&](const char* k) {
    const int64_t id = gguf_find_key(g, k);
    assert(id >= 0);
    return id;
  };
  std::vector<std::string> tokens, merges;
  std::vector<std::int32_t> types;
  const int64_t t = key("tokenizer.ggml.tokens");
  for (size_t i = 0; i < gguf_get_arr_n(g, t); ++i)
    tokens.emplace_back(gguf_get_arr_str(g, t, i));
  const int64_t m = key("tokenizer.ggml.merges");
  for (size_t i = 0; i < gguf_get_arr_n(g, m); ++i)
    merges.emplace_back(gguf_get_arr_str(g, m, i));
  const int64_t ty = key("tokenizer.ggml.token_type");
  const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(g, ty));
  types.assign(data, data + gguf_get_arr_n(g, ty));
  const auto eos = gguf_get_val_u32(g, key("tokenizer.ggml.eos_token_id"));
  gguf_free(g);
  std::string error;
  auto tok = mm::Tokenizer::FromVocabulary(std::move(tokens), merges, types,
                                           static_cast<std::int32_t>(eos), &error);
  if (!tok) {
    fprintf(stderr, "tokenizer: %s\n", error.c_str());
    std::exit(1);
  }
  return tok;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: tokenizer_check MODEL TOKENS...\n");
    return 2;
  }
  const auto tok = Load(argv[1]);
  int failures = 0;
  for (int a = 2; a < argc; ++a) {
    std::vector<std::int32_t> ref;
    std::ifstream f(argv[a]);
    if (!f) {
      printf("%s: cannot read\n", argv[a]);
      ++failures;
      continue;
    }
    for (std::int32_t v; f >> v;) ref.push_back(v);
    std::string text;
    for (auto id : ref) text += tok->Piece(id);
    const std::string open = "]~b]user\n", close = "[e~[\n]~b]ai\n";
    const auto b = text.find(open), e = text.rfind(close);
    if (b == std::string::npos || e == std::string::npos || e + close.size() != text.size()) {
      printf("%s: not a single-user-message prompt\n", argv[a]);
      ++failures;
      continue;
    }
    gufo::ext::ChatRequest request;
    request.messages.push_back(gufo::ext::ChatMessage(
        gufo::ext::ChatRole::kUser, text.substr(b + open.size(), e - b - open.size())));
    const auto pieces = mm::RenderChat(request);
    if (mm::JoinPieces(pieces) != text) {
      printf("%s: rendered text differs\n", argv[a]);
      ++failures;
      continue;
    }
    std::vector<std::pair<std::string_view, bool>> views;
    for (const auto& p : pieces) views.emplace_back(p.text, p.framing);
    const auto got = tok->EncodePieces(views);
    size_t first_diff = 0;
    while (first_diff < got.size() && first_diff < ref.size() && got[first_diff] == ref[first_diff])
      ++first_diff;
    const bool same = got == ref;
    printf("%s: %zu reference tokens, %zu ours, %s", argv[a], ref.size(), got.size(),
           same ? "identical\n" : "DIFFER");
    if (!same) {
      printf(" at %zu\n", first_diff);
      ++failures;
    }
  }
  // Special-token spellings in client text stay text.
  const auto plain = tok->Encode("[e~[");
  assert(plain.size() > 1);
  assert(tok->EncodeWithSpecial("[e~[") == std::vector<std::int32_t>{tok->Eos()});
  printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
