#include "chat_template.hpp"

#include <gufo/ext/json.hpp>
#include <stdexcept>

namespace gufo::models::minimax_m31 {
namespace {

constexpr std::string_view kBod = "]~!b[";
constexpr std::string_view kBos = "]~b]";
constexpr std::string_view kEos = "[e~[";

constexpr std::string_view kDefaultSystem =
    "Your model version is MiniMax-M3.1, developed by MiniMax. Knowledge "
    "cutoff: January 2026. Founded in early 2022, MiniMax is a global AI "
    "foundation model company committed to advancing the frontiers of AI "
    "towards AGI.";
constexpr std::string_view kThinkingInstructions =
    "\n\n<thinking_instructions>\nYou have a thinking capability that allows "
    "you to reason step by step before responding. When thinking is enabled, "
    "wrap your reasoning in <mm:think></mm:think> tags before your response. "
    "When thinking is disabled, begin your response directly after the "
    "</mm:think> prefix. When thinking is adaptive, decide on your own whether "
    "to think for the current turn.\nCurrent thinking mode: adaptive. You are "
    "encouraged to think for complex decision-making, multi-step reasoning, or "
    "when analyzing function/tool results.\n</thinking_instructions>\n\n"
    "<model_id>8bb8149fe</model_id>";
constexpr std::string_view kToolsIntro =
    "\n\n# Tools\nYou may call one or more tools to assist with the user "
    "query.\nHere are the tools available in JSONSchema format:\n\n<tools>\n";
constexpr std::string_view kToolsOutro =
    "</tools>\n\nTo call tools, wrap all invocations in a single "
    "]<]minimax[>[<tool_call>]<]minimax[>[</tool_call> block. Parameter "
    "values containing nested objects or arrays are recursively expanded "
    "into XML elements. Example:\n\n"
    "]<]minimax[>[<tool_call>\n"
    "]<]minimax[>[<invoke name=\"tool-name-1\">"
    "]<]minimax[>[<param-1>value-1]<]minimax[>[</param-1>"
    "]<]minimax[>[<param-2>]<]minimax[>[<item>"
    "]<]minimax[>[<key-a>val-a]<]minimax[>[</key-a>"
    "]<]minimax[>[<key-b>val-b]<]minimax[>[</key-b>"
    "]<]minimax[>[</item>]<]minimax[>[</param-2>]<]minimax[>[</invoke>\n"
    "]<]minimax[>[<invoke name=\"tool-name-2\">"
    "]<]minimax[>[<param-1>value-1]<]minimax[>[</param-1>"
    "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";

std::string_view EffortName(ReasoningEffort effort) {
  switch (effort) {
    case ReasoningEffort::kMinimal:
      return "minimal";
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kMedium:
      return "medium";
    case ReasoningEffort::kHigh:
      return "high";
    case ReasoningEffort::kXHigh:
      return "xhigh";
    case ReasoningEffort::kMax:
      return "max";
  }
  return "medium";
}

class Builder {
public:
  void Frame(std::string_view text) { Add(text, true); }
  void Text(std::string_view text) { Add(text, false); }
  std::vector<PromptPiece> Take() { return std::move(pieces_); }

private:
  void Add(std::string_view text, bool framing) {
    if (text.empty())
      return;
    if (!pieces_.empty() && pieces_.back().framing == framing)
      pieces_.back().text.append(text);
    else
      pieces_.push_back({std::string(text), framing});
  }
  std::vector<PromptPiece> pieces_;
};

// The template's to_xml macro for one argument value: objects and arrays
// become nested tags, null members are skipped, booleans use JSON spelling
// and strings are written raw.
void ToXml(Builder& out, const json::Value& value) {
  if (value.is_object()) {
    for (const auto& [key, member] : value.members()) {
      if (member.is_null())
        continue;
      out.Frame(kNs);
      out.Text("<" + key + ">");
      ToXml(out, member);
      out.Frame(kNs);
      out.Text("</" + key + ">");
    }
  } else if (value.is_array()) {
    for (const auto& item : value.items()) {
      out.Frame(kNs);
      out.Text("<item>");
      ToXml(out, item);
      out.Frame(kNs);
      out.Text("</item>");
    }
  } else if (value.is_string()) {
    out.Text(value.str());
  } else if (!value.is_null()) {
    out.Text(value.dump(json::Value::Numbers::kAsParsed));
  }
}

void RenderToolCalls(Builder& out, const ext::ChatMessage& message) {
  out.Frame(kToolCallOpen);
  out.Frame("\n");
  for (const auto& call : message.tool_calls) {
    out.Frame(kNs);
    out.Text("<invoke name=\"" + call.name + "\">");
    for (const auto& argument : call.arguments) {
      json::Value value;
      if (argument.is_string) {
        value = json::Value(argument.value);
      } else {
        try {
          value = json::parse(argument.value);
        } catch (const std::exception&) {
          value = json::Value(argument.value);
        }
      }
      if (value.is_null())
        continue;
      out.Frame(kNs);
      out.Text("<" + argument.name + ">");
      ToXml(out, value);
      out.Frame(kNs);
      out.Text("</" + argument.name + ">");
    }
    out.Frame(kNs);
    out.Text("</invoke>");
    out.Frame("\n");
  }
  out.Frame(kToolCallClose);
}

std::string ToolDefinition(const ext::ChatTool& tool) {
  if (!tool.definition_json.empty())
    return json::parse(tool.definition_json).tojson();
  auto function = json::Value::object();
  function["name"] = json::Value(tool.name);
  function["description"] = json::Value(tool.description);
  function["parameters"] = tool.parameters_json.empty()
                               ? json::Value::object()
                               : json::parse(tool.parameters_json);
  return function.tojson();
}

// Strips leading and trailing newlines, as Python's str.strip('\n').
std::string_view StripNewlines(std::string_view text) {
  while (!text.empty() && text.front() == '\n')
    text.remove_prefix(1);
  while (!text.empty() && text.back() == '\n')
    text.remove_suffix(1);
  return text;
}

}  // namespace

ThinkingMode ResolveThinking(const ReasoningOptions& reasoning) {
  if (reasoning.enabled.has_value())
    return *reasoning.enabled ? ThinkingMode::kOn : ThinkingMode::kOff;
  if (reasoning.effort.has_value())
    return ThinkingMode::kOn;
  return ThinkingMode::kAdaptive;
}

std::vector<PromptPiece> RenderChat(const ext::ChatRequest& request,
                                    bool add_generation_prompt) {
  using ext::ChatRole;
  Builder out;
  const auto& messages = request.messages;
  std::size_t first = 0;
  const ext::ChatMessage* developer = nullptr;
  if (!messages.empty() && (messages[0].role == ChatRole::kSystem ||
                            messages[0].role == ChatRole::kDeveloper)) {
    developer = &messages[0];
    first = 1;
  }
  // The root system turn: the default text and the thinking instructions.
  out.Frame(kBod);
  out.Frame(kBos);
  out.Frame("system\n");
  out.Frame(kDefaultSystem);
  out.Frame(kThinkingInstructions);
  if (request.reasoning.effort.has_value()) {
    out.Frame("\n\n<effort>");
    out.Frame(EffortName(*request.reasoning.effort));
    out.Frame("</effort>");
  }
  out.Frame(kEos);
  out.Frame("\n");
  // The developer turn: the client's system message and the tools.
  out.Frame(kBos);
  out.Frame("developer\n");
  if (developer && !developer->content.empty())
    out.Text(developer->content);
  else
    out.Frame("You are a helpful assistant.");
  if (!request.tools.empty()) {
    out.Frame(kToolsIntro);
    for (const auto& tool : request.tools) {
      out.Frame("<tool>");
      out.Text(ToolDefinition(tool));
      out.Frame("</tool>\n");
    }
    out.Frame(kToolsOutro);
  }
  out.Frame(kEos);
  out.Frame("\n");

  bool last_tool_call = false;
  for (std::size_t i = first; i < messages.size(); ++i) {
    const auto& message = messages[i];
    switch (message.role) {
      case ChatRole::kAssistant: {
        out.Frame(kBos);
        out.Frame("ai\n");
        std::string_view content = message.content;
        std::string_view reasoning = message.thought;
        if (reasoning.empty()) {
          if (const auto end = content.find(kThinkClose);
              end != std::string_view::npos) {
            auto before = StripNewlines(content.substr(0, end));
            if (const auto open = before.rfind(kThinkOpen);
                open != std::string_view::npos)
              before = before.substr(open + kThinkOpen.size());
            reasoning = StripNewlines(before);
            content = StripNewlines(
                content.substr(content.rfind(kThinkClose) + kThinkClose.size()));
          }
        }
        if (!reasoning.empty()) {
          out.Frame(kThinkOpen);
          out.Text(reasoning);
          out.Frame(kThinkClose);
        } else {
          out.Frame(kThinkClose);
        }
        out.Text(content);
        last_tool_call = !message.tool_calls.empty();
        if (last_tool_call)
          RenderToolCalls(out, message);
        out.Frame(kEos);
        out.Frame("\n");
        break;
      }
      case ChatRole::kTool: {
        if (!last_tool_call)
          throw std::invalid_argument(
              "Message has tool role, but there was no previous assistant "
              "message with a tool call!");
        if (i == first || messages[i - 1].role != ChatRole::kTool)
          out.Frame(std::string(kBos) + "tool");
        out.Frame("\n<response>");
        out.Text(message.content);
        out.Frame("</response>");
        if (i + 1 == messages.size() || messages[i + 1].role != ChatRole::kTool) {
          out.Frame(kEos);
          out.Frame("\n");
        }
        break;
      }
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        out.Frame(kBos);
        out.Frame("developer\n");
        if (!message.content.empty())
          out.Text(message.content);
        else
          out.Frame("You are a helpful assistant.");
        out.Frame(kEos);
        out.Frame("\n");
        break;
      case ChatRole::kUser:
        out.Frame(kBos);
        out.Frame("user\n");
        out.Text(message.content);
        out.Frame(kEos);
        out.Frame("\n");
        break;
    }
  }
  if (add_generation_prompt) {
    out.Frame(kBos);
    out.Frame("ai\n");
    switch (ResolveThinking(request.reasoning)) {
      case ThinkingMode::kOn:
        out.Frame(kThinkOpen);
        break;
      case ThinkingMode::kOff:
        out.Frame(kThinkClose);
        break;
      case ThinkingMode::kAdaptive:
        break;
    }
  }
  return out.Take();
}

std::string JoinPieces(const std::vector<PromptPiece>& pieces) {
  std::string text;
  for (const auto& piece : pieces)
    text += piece.text;
  return text;
}

}  // namespace gufo::models::minimax_m31
