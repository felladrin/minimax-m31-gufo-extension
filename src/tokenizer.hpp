#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::models::minimax_m31 {

// MiniMax's byte-level BPE (GGUF `gpt2` model, `minimax-m2` pre-tokenizer: the
// GPT-4o split). Words come from llama.cpp's unicode splitter and merge with
// llama.cpp's BPE loop, so prompts tokenize as llama.cpp tokenizes them. Text
// is NFC-normalized first, as the Hugging Face tokenizer does.
class Tokenizer {
public:
  static std::unique_ptr<Tokenizer> FromGguf(const core::GgufReader& reader,
                                             std::string* error);
  // `types` are llama.cpp's token types (1 normal, 3 control, 4 user-defined,
  // 5 unused).
  static std::unique_ptr<Tokenizer> FromVocabulary(
      std::vector<std::string> tokens, const std::vector<std::string>& merges,
      const std::vector<std::int32_t>& types, std::int32_t eos,
      std::string* error);

  // Ordinary text: special-token spellings stay text.
  [[nodiscard]] std::vector<std::int32_t> Encode(std::string_view text) const;
  // Text the server writes (chat framing): spellings of the model's special
  // tokens become those tokens, the longest first.
  [[nodiscard]] std::vector<std::int32_t> EncodeWithSpecial(
      std::string_view text) const;
  void EncodeWithSpecial(std::string_view text,
                         std::vector<std::int32_t>& out) const;
  void Encode(std::string_view text, std::vector<std::int32_t>& out) const;
  // A prompt of framing (special spellings allowed) and plain pieces. Plain
  // text between two special tokens forms one BPE run across pieces, as when
  // llama.cpp tokenizes the rendered prompt whole.
  [[nodiscard]] std::vector<std::int32_t> EncodePieces(
      std::span<const std::pair<std::string_view, bool>> pieces) const;

  // The bytes a token stands for; special tokens decode to their spelling.
  [[nodiscard]] const std::string& Piece(std::int32_t token) const;
  [[nodiscard]] std::size_t VocabSize() const { return pieces_.size(); }
  [[nodiscard]] std::int32_t Find(std::string_view spelling) const;
  [[nodiscard]] bool IsSpecial(std::int32_t token) const;
  [[nodiscard]] std::int32_t Eos() const { return eos_; }

private:
  void EncodeWord(const std::string& word,
                  std::vector<std::int32_t>& out) const;
  std::vector<std::string> tokens_;  // byte-encoded spellings (GGUF)
  std::vector<std::string> pieces_;  // decoded bytes
  std::vector<bool> special_;
  std::unordered_map<std::string, std::int32_t> token_to_id_;
  // Merge rank by the merge's GGUF spelling "left right" (byte-encoded text
  // never holds a space).
  std::unordered_map<std::string, int> ranks_;
  // Special-token spellings, longest first.
  std::vector<std::pair<std::string, std::int32_t>> specials_;
  bool special_first_byte_[256]{};
  std::int32_t eos_{-1};
};

}  // namespace gufo::models::minimax_m31
