// Independent reference for the chat template: llama.cpp's Jinja engine
// (common_chat_templates_apply) renders the GGUF's own template for every
// conversation in a case file. Built against a CPU-only llama.cpp by
// tests/make_references.sh.
//
// Usage: render_template TEMPLATE.jinja CASES.txt > OUT
// OUT: "### NAME" lines, each followed by the rendered prompt and "### END".
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

#include "../cases.hpp"
#include "chat.h"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: render_template TEMPLATE CASES\n");
    return 2;
  }
  std::ifstream t(argv[1]);
  std::stringstream source;
  source << t.rdbuf();
  auto templates = common_chat_templates_init(nullptr, source.str());
  for (const auto& conversation : mm31_tests::ReadConversations(argv[2])) {
    common_chat_templates_inputs inputs;
    for (const auto& m : conversation.messages) {
      common_chat_msg msg;
      msg.role = m.role;
      msg.content = m.content;
      msg.reasoning_content = m.reasoning;
      inputs.messages.push_back(msg);
    }
    inputs.add_generation_prompt = true;
    inputs.use_jinja = true;
    const auto params = common_chat_templates_apply(templates.get(), inputs);
    std::cout << "### " << conversation.name << "\n" << params.prompt.str() << "\n### END\n";
  }
  return 0;
}
