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
// MiniMax's own call syntax (nested XML closed by per-key tags) has no Gufo
// grammar yet, so tool calls use Gufo's built-in JSON form: the server
// constrains `<tool_call>{"name":...,"arguments":{...}}</tool_call>` and adds
// its instruction to the system message (framing_suffix). The tool list keeps
// the template's wording; its XML call example is left out.
// MiniMax's own call syntax, registered as a Gufo tool dialect
// (text_contract.cpp), so the prompt keeps the template's wording and its XML
// example: the model was trained on it and the grammar now enforces it.
std::string ToolsOutro() {
  std::string out = "</tools>\n\n";
  out += "To call tools, wrap all invocations in a single ";
  out += std::string(kNs) + "<tool_call>" + std::string(kNs) + "</tool_call>";
  out += " block. Parameter values containing nested objects or arrays are "
         "recursively expanded into XML elements. Example:\n\n";
  out += std::string(kNs) + "<tool_call>\n";
  out += std::string(kNs) + "<invoke name=\"tool-name-1\">";
  out += std::string(kNs) + "<param-1>value-1" + std::string(kNs) + "</param-1>";
  out += std::string(kNs) + "<param-2>" + std::string(kNs) + "<item>";
  out += std::string(kNs) + "<key-a>val-a" + std::string(kNs) + "</key-a>";
  out += std::string(kNs) + "<key-b>val-b" + std::string(kNs) + "</key-b>";
  out += std::string(kNs) + "</item>" + std::string(kNs) + "</param-2>";
  out += std::string(kNs) + "</invoke>\n";
  out += std::string(kNs) + "<invoke name=\"tool-name-2\">";
  out += std::string(kNs) + "<param-1>value-1" + std::string(kNs) + "</param-1>";
  out += std::string(kNs) + "</invoke>\n";
  out += std::string(kNs) + "</tool_call>";
  return out;
}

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

// One argument as the template writes it: a string as it is, a boolean or a
// container as JSON (its `to_xml`).
std::string ArgumentText(const ext::ChatMessage::ToolArgument& argument) {
  if (argument.is_string)
    return argument.value;
  try {
    return json::parse(argument.value).dump(json::Value::Numbers::kAsParsed);
  } catch (const std::exception&) {
    return argument.value;
  }
}

// The template's history rendering: one `<tool_call>` block holding every
// call, each an `<invoke name="…">` whose arguments are tags that close with
// their own key (the template's `to_xml`).
void RenderToolCalls(Builder& out, const ext::ChatMessage& message) {
  if (message.tool_calls.empty())
    return;
  out.Frame(std::string(kNs) + "<tool_call>\n");
  for (const auto& call : message.tool_calls) {
    out.Frame(std::string(kNs) + "<invoke name=\"");
    out.Text(call.name);
    out.Frame("\">");
    for (const auto& argument : call.arguments) {
      out.Frame(std::string(kNs) + "<" + argument.name + ">");
      out.Text(ArgumentText(argument));
      out.Frame(std::string(kNs) + "</" + argument.name + ">");
    }
    out.Frame(std::string(kNs) + "</invoke>\n");
  }
  out.Frame(std::string(kNs) + "</tool_call>");
}

// The template renders `tool.function | tojson`; Gufo's definition_json is the
// whole tool entry ({"type": "function", "function": {...}}).
std::string ToolDefinition(const ext::ChatTool& tool) {
  if (!tool.definition_json.empty()) {
    const auto definition = json::parse(tool.definition_json);
    if (const auto* function = definition.find("function"))
      return function->tojson();
    return definition.tojson();
  }
  auto function = json::Value::object();
  function["name"] = json::Value(tool.name);
  function["description"] = json::Value(tool.description);
  function["parameters"] = tool.parameters_json.empty()
                               ? json::Value::object()
                               : json::parse(tool.parameters_json);
  return function.tojson();
}

// Client text with one `]<]image[>[` at each image's byte offset, as the
// template's visible_text renders image items; the runner expands each into
// the image's rows.
void Content(Builder& out, const ext::ChatMessage& message) {
  const std::string_view content = message.content;
  std::size_t at = 0;
  for (const auto& image : message.images) {
    if (image.offset < at || image.offset > content.size())
      throw std::invalid_argument("image offsets are out of order");
    out.Text(content.substr(at, image.offset - at));
    out.Frame(kImagePlaceholder);
    at = image.offset;
  }
  out.Text(content.substr(at));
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
  if (developer && (!developer->content.empty() || !developer->images.empty()))
    Content(out, *developer);
  else
    out.Frame("You are a helpful assistant.");
  if (!request.tools.empty()) {
    out.Frame(kToolsIntro);
    for (const auto& tool : request.tools) {
      out.Frame("<tool>");
      out.Text(ToolDefinition(tool));
      out.Frame("</tool>\n");
    }
    out.Frame(ToolsOutro());
  }
  // Server-written instructions (tool form, response format).
  if (developer)
    out.Text(developer->framing_suffix);
  out.Frame(kEos);
  out.Frame("\n");

  bool last_tool_call = false;
  for (std::size_t i = first; i < messages.size(); ++i) {
    const auto& message = messages[i];
    switch (message.role) {
      case ChatRole::kAssistant: {
        if (!message.images.empty())
          throw std::invalid_argument("MiniMax-M3.1 takes images in user, system and tool messages only");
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
        Content(out, message);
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
        if (!message.content.empty() || !message.images.empty())
          Content(out, message);
        else
          out.Frame("You are a helpful assistant.");
        out.Text(message.framing_suffix);
        out.Frame(kEos);
        out.Frame("\n");
        break;
      case ChatRole::kUser:
        out.Frame(kBos);
        out.Frame("user\n");
        Content(out, message);
        out.Text(message.framing_suffix);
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
