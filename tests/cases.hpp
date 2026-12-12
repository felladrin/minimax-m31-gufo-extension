#pragma once

// Test inputs shared by the conformance check and the llama.cpp reference
// renderer, so both read the same cases.
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm31_tests {

// One tokenizer case per line, with \n, \t, \r and \\ escapes; "## " starts a comment.
inline std::vector<std::string> ReadCorpus(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<std::string> out;
  for (std::string line; std::getline(f, line);) {
    if (line.empty() || line.rfind("## ", 0) == 0) continue;
    std::string text;
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] != '\\' || i + 1 == line.size()) {
        text += line[i];
        continue;
      }
      const char c = line[++i];
      text += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c;
    }
    out.push_back(text);
  }
  return out;
}

struct Message {
  std::string role, content, reasoning;
};
struct Conversation {
  std::string name;
  std::vector<Message> messages;
};

// Blocks: "@case NAME", then "@ROLE" (system, developer, user, assistant) or
// "@reasoning" (of the assistant message before it), each followed by its
// text lines; a block's text is its lines joined by newlines.
inline std::vector<Conversation> ReadConversations(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<Conversation> out;
  std::string* target = nullptr;
  bool first = true;
  for (std::string line; std::getline(f, line);) {
    if (line.rfind("@case ", 0) == 0) {
      out.push_back({line.substr(6), {}});
      target = nullptr;
    } else if (line == "@reasoning") {
      if (out.empty() || out.back().messages.empty() || out.back().messages.back().role != "assistant")
        throw std::runtime_error("@reasoning must follow an assistant message");
      target = &out.back().messages.back().reasoning;
      first = true;
    } else if (!line.empty() && line[0] == '@') {
      if (out.empty()) throw std::runtime_error("message before @case");
      out.back().messages.push_back({line.substr(1), "", ""});
      target = &out.back().messages.back().content;
      first = true;
    } else if (target) {
      if (!first) *target += '\n';
      *target += line;
      first = false;
    }
  }
  return out;
}

}  // namespace mm31_tests
