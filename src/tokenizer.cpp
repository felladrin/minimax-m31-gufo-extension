#include "tokenizer.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>

#include "unicode.h"

namespace gufo::models::minimax_m31 {
namespace {

// llama.cpp's MINIMAX_M2 (= GPT4O) split: the tokenizer.json regex adapted for
// its splitter, with the digit alternative as a separate custom pass.
const std::vector<std::string>& SplitRegex() {
  static const std::vector<std::string> regex = {
      "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])("
      "[^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^"
      "\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^"
      "A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| "
      "?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
      "\\p{N}{1,3}",
  };
  return regex;
}

std::string Nfc(std::string_view text) {
  bool ascii = std::all_of(text.begin(), text.end(), [](char c) {
    return static_cast<unsigned char>(c) < 0x80;
  });
  if (ascii)
    return std::string(text);
  std::string out;
  for (const std::uint32_t cpt :
       unicode_cpts_normalize_nfc(unicode_cpts_from_utf8(std::string(text))))
    out += unicode_cpt_to_utf8(cpt);
  return out;
}

struct Symbol {
  int prev, next;
  std::size_t start, n;
};
struct Bigram {
  int left, right, rank;
  std::size_t size;
};
struct BigramOrder {
  bool operator()(const Bigram& l, const Bigram& r) const {
    return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
  }
};

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::FromVocabulary(
    std::vector<std::string> tokens, const std::vector<std::string>& merges,
    const std::vector<std::int32_t>& types, std::int32_t eos,
    std::string* error) {
  const auto fail = [&](std::string message) -> std::unique_ptr<Tokenizer> {
    if (error)
      *error = std::move(message);
    return nullptr;
  };
  if (types.size() != tokens.size())
    return fail("token types do not match the vocabulary");
  auto t = std::unique_ptr<Tokenizer>(new Tokenizer());
  t->tokens_.reserve(tokens.size());
  t->pieces_.reserve(tokens.size());
  t->special_.resize(tokens.size());
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    std::string spelling = std::move(tokens[i]);
    const auto type = types[i];
    const bool special = type == 3 || type == 4;
    t->special_[i] = special || type == 5;
    std::string piece;
    if (special || type == 5) {
      piece = spelling;
    } else {
      for (std::size_t offset = 0; offset < spelling.size();) {
        const std::uint32_t cpt = unicode_cpt_from_utf8(spelling, offset);
        piece.push_back(static_cast<char>(unicode_cpt_to_byte(cpt)));
      }
    }
    if (special && !spelling.empty()) {
      t->specials_.emplace_back(spelling, static_cast<std::int32_t>(i));
      t->special_first_byte_[static_cast<unsigned char>(spelling[0])] = true;
    }
    t->token_to_id_.emplace(spelling, static_cast<std::int32_t>(i));
    t->tokens_.push_back(std::move(spelling));
    t->pieces_.push_back(std::move(piece));
  }
  std::stable_sort(t->specials_.begin(), t->specials_.end(),
                   [](const auto& a, const auto& b) {
                     return a.first.size() > b.first.size();
                   });
  t->ranks_.reserve(merges.size());
  for (std::size_t i = 0; i < merges.size(); ++i)
    t->ranks_.emplace(merges[i], static_cast<int>(i));
  t->eos_ = eos;
  if (t->eos_ <= 0 || static_cast<std::size_t>(t->eos_) >= t->tokens_.size())
    return fail("invalid EOS token");
  return t;
}

void Tokenizer::EncodeWord(const std::string& word,
                           std::vector<std::int32_t>& out) const {
  std::vector<Symbol> symbols;
  for (std::size_t offset = 0; offset < word.size();) {
    const std::size_t n = std::min(word.size() - offset,
                                   unicode_len_utf8(word[offset]));
    const int index = static_cast<int>(symbols.size());
    symbols.push_back({index - 1, offset + n == word.size() ? -1 : index + 1,
                       offset, n});
    offset += n;
  }
  std::priority_queue<Bigram, std::vector<Bigram>, BigramOrder> queue;
  std::string key;
  const auto add = [&](int left, int right) {
    if (left < 0 || right < 0)
      return;
    const auto& l = symbols[left];
    const auto& r = symbols[right];
    key.assign(word, l.start, l.n);
    key.push_back(' ');
    key.append(word, r.start, r.n);
    const auto it = ranks_.find(key);
    if (it == ranks_.end())
      return;
    queue.push({left, right, it->second, l.n + r.n});
  };
  for (int i = 1; i < static_cast<int>(symbols.size()); ++i)
    add(i - 1, i);
  while (!queue.empty()) {
    const Bigram bigram = queue.top();
    queue.pop();
    auto& left = symbols[bigram.left];
    auto& right = symbols[bigram.right];
    if (left.n == 0 || right.n == 0 || left.n + right.n != bigram.size)
      continue;
    left.n += right.n;
    right.n = 0;
    left.next = right.next;
    if (right.next >= 0)
      symbols[right.next].prev = bigram.left;
    add(left.prev, bigram.left);
    add(bigram.left, left.next);
  }
  for (const auto& symbol : symbols) {
    if (symbol.n == 0)
      continue;
    const std::string text = word.substr(symbol.start, symbol.n);
    if (const auto it = token_to_id_.find(text); it != token_to_id_.end()) {
      out.push_back(it->second);
      continue;
    }
    // As llama.cpp: a symbol outside the vocabulary falls back to its bytes.
    for (const char c : text)
      if (const auto it = token_to_id_.find(std::string(1, c));
          it != token_to_id_.end())
        out.push_back(it->second);
  }
}

void Tokenizer::Encode(std::string_view text,
                       std::vector<std::int32_t>& out) const {
  if (text.empty())
    return;
  for (const auto& word : unicode_regex_split(Nfc(text), SplitRegex()))
    EncodeWord(word, out);
}

std::vector<std::int32_t> Tokenizer::Encode(std::string_view text) const {
  std::vector<std::int32_t> out;
  Encode(text, out);
  return out;
}

void Tokenizer::EncodeWithSpecial(std::string_view text,
                                  std::vector<std::int32_t>& out) const {
  const std::pair<std::string_view, bool> piece{text, true};
  const auto tokens = EncodePieces({&piece, 1});
  out.insert(out.end(), tokens.begin(), tokens.end());
}

std::vector<std::int32_t> Tokenizer::EncodePieces(
    std::span<const std::pair<std::string_view, bool>> pieces) const {
  std::vector<std::int32_t> out;
  std::string pending;
  for (const auto& [text, framing] : pieces) {
    if (!framing) {
      pending.append(text);
      continue;
    }
    std::size_t plain = 0;
    for (std::size_t i = 0; i < text.size();) {
      const std::pair<std::string, std::int32_t>* match = nullptr;
      if (special_first_byte_[static_cast<unsigned char>(text[i])]) {
        for (const auto& special : specials_)
          if (text.compare(i, special.first.size(), special.first) == 0) {
            match = &special;
            break;
          }
      }
      if (!match) {
        ++i;
        continue;
      }
      pending.append(text.substr(plain, i - plain));
      Encode(pending, out);
      pending.clear();
      out.push_back(match->second);
      i += match->first.size();
      plain = i;
    }
    pending.append(text.substr(plain));
  }
  Encode(pending, out);
  return out;
}

std::vector<std::int32_t> Tokenizer::EncodeWithSpecial(
    std::string_view text) const {
  std::vector<std::int32_t> out;
  EncodeWithSpecial(text, out);
  return out;
}

const std::string& Tokenizer::Piece(std::int32_t token) const {
  if (token < 0 || static_cast<std::size_t>(token) >= pieces_.size())
    throw std::out_of_range("MiniMax token id out of range");
  return pieces_[token];
}

std::int32_t Tokenizer::Find(std::string_view spelling) const {
  const auto it = token_to_id_.find(std::string(spelling));
  return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::IsSpecial(std::int32_t token) const {
  return token >= 0 && static_cast<std::size_t>(token) < special_.size() &&
         special_[token];
}

}  // namespace gufo::models::minimax_m31
