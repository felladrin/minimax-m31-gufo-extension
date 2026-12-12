#include <gufo/ext/gguf_reader.hpp>
#include <variant>

#include "tokenizer.hpp"

// Kept apart from the tokenizer so standalone checks can build it without
// Gufo's GGUF reader.
namespace gufo::models::minimax_m31 {

std::unique_ptr<Tokenizer> Tokenizer::FromGguf(const core::GgufReader& reader,
                                               std::string* error) {
  const auto fail = [&](std::string message) -> std::unique_ptr<Tokenizer> {
    if (error)
      *error = std::move(message);
    return nullptr;
  };
  if (reader.GetMetadataString("tokenizer.ggml.model").value_or("") != "gpt2")
    return fail("tokenizer model is not gpt2 (byte-level BPE)");
  if (reader.GetMetadataString("tokenizer.ggml.pre").value_or("") !=
      "minimax-m2")
    return fail("tokenizer pre-tokenizer is not minimax-m2");
  const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  const auto merges = reader.GetMetadataStringArray("tokenizer.ggml.merges");
  const auto* types = reader.FindMetadata("tokenizer.ggml.token_type");
  if (tokens.empty() || merges.empty() || types == nullptr)
    return fail("GGUF lacks tokenizer tokens, merges or token types");
  std::vector<std::int32_t> type_values;
  if (const auto* v = std::get_if<std::vector<std::int64_t>>(&types->value))
    type_values.assign(v->begin(), v->end());
  else if (const auto* u =
               std::get_if<std::vector<std::uint64_t>>(&types->value))
    type_values.assign(u->begin(), u->end());
  const auto eos =
      reader.GetMetadataUint32("tokenizer.ggml.eos_token_id").value_or(0);
  return FromVocabulary(
      std::vector<std::string>(tokens.begin(), tokens.end()),
      std::vector<std::string>(merges.begin(), merges.end()), type_values,
      static_cast<std::int32_t>(eos), error);
}

}  // namespace gufo::models::minimax_m31
