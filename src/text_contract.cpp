#include "text_contract.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include <gufo/ext/gguf_reader.hpp>

#include "chat_template.hpp"
#include "engine.hpp"

namespace gufo::models::minimax_m31 {

std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader& reader) {
  sampling::TextSamplingValues values;
  values.temperature = reader.GetMetadataFloat32("general.sampling.temp");
  values.top_p = reader.GetMetadataFloat32("general.sampling.top_p");
  if (const auto top_k = reader.GetMetadataUint32("general.sampling.top_k"))
    values.top_k = static_cast<std::int32_t>(*top_k);
  if (values == sampling::TextSamplingValues{})
    return std::nullopt;
  return sampling::TextSamplingDefaults{values, values, values};
}

void ApplyProviderOptions(const ext::ParsedOptions& given,
                          engine::Options& options) {
  if (const auto* gib = ext::FindOption<double>(given, "--expert-cache-gib")) {
    if (!std::isfinite(*gib) || *gib < 0 || *gib > 120)
      throw std::invalid_argument("--expert-cache-gib must be within 0-120");
    options.expert_cache_gib = *gib;
  }
  if (const auto* ubatch =
          ext::FindOption<std::int64_t>(given, "--prefill-ubatch")) {
    if (*ubatch < 1 || *ubatch > 32768)
      throw std::invalid_argument("--prefill-ubatch must be within 1-32768");
    options.ubatch = static_cast<int>(*ubatch);
  }
}

namespace {

// The template's tags, all behind the namespace token.
constexpr std::string_view kTagOpen = "]<]minimax[>[<";
constexpr std::string_view kTagCloseOpen = "]<]minimax[>[</";
constexpr std::string_view kBlockOpen = "]<]minimax[>[<tool_call>";
constexpr std::string_view kBlockClose = "]<]minimax[>[</tool_call>";
constexpr std::string_view kInvokeOpen = "]<]minimax[>[<invoke name=\"";
constexpr std::string_view kInvokeClose = "]<]minimax[>[</invoke>";
// A complete call header: the reasoning phase ends when the model writes one.
// Static storage, because the dialect holds string_views into it.
constexpr std::string_view kCallHeader =
    "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"";
static_assert(kTagOpen.starts_with(kNs) && kBlockOpen.starts_with(kNs) &&
              kBlockClose.starts_with(kNs) && kInvokeOpen.starts_with(kNs));

// What scanning a block ended on: a complete call, a call that is not the
// native syntax, or text that stops inside one.
enum class Step { kCall, kBroken, kShort, kDropped };

// The tag at `at` (its '<' already consumed): its name, the index after its
// '>', and whether that '>' is there.
struct Tag {
  std::string_view name;
  std::size_t end{0};
  bool closed{false};
};

Tag ReadTag(std::string_view text, std::size_t at) {
  const auto stop = text.find('>', at);
  if (stop == std::string_view::npos)
    return {.name = text.substr(at), .end = text.size(), .closed = false};
  return {.name = text.substr(at, stop - at), .end = stop + 1, .closed = true};
}

// The names the template writes: identifiers, never a tag's own delimiters.
bool IsTagName(std::string_view name) {
  return !name.empty() &&
         name.find_first_of("<>/\"= \t\r\n") == std::string_view::npos;
}

// The template writes booleans with tojson and every other value verbatim, so
// its own wire format cannot tell the string "true" from the boolean. Read the
// two booleans and JSON containers as values for the host to check against the
// schema, and everything else as the string it is: a string argument that
// happens to start with a brace or hold a number is not rejected for its
// spelling, and the host still reads a number where the schema's const/enum
// lists one (generation_parse's read_arguments).
bool IsJsonValue(std::string_view value) {
  return value == "true" || value == "false" || value.starts_with('{') ||
         value.starts_with('[');
}

// One `<tool_call>` block, with `at` at its open. On kCall, `at` is past the
// block's `</tool_call>`; on kBroken the text is complete but not the native
// syntax, and the call it holds is reported invalid; on kShort the text stops
// inside the block, which `partial` streams as an unfinished call; on kDropped
// the same truncation seen by a final parse, which leaves it as content.
Step ScanBlock(std::string_view text, std::size_t* at, bool partial,
               std::vector<ext::ScannedToolCall>* calls) {
  ext::ScannedToolCall call;
  call.valid = true;
  std::size_t p = *at + kBlockOpen.size();
  auto starts = [&](std::string_view literal) {
    return text.substr(p).starts_with(literal);
  };
  // The template's rendering puts a newline after the block open and after
  // every `</invoke>`.
  if (starts("\n"))
    ++p;
  // The parameter whose value is still open, for the partial case.
  std::string open_key;
  std::size_t open_value = 0;
  // The text ran out where the scan stopped, so later text could still complete
  // this block; a byte that is not the syntax is a different case.
  bool ran_out = false;
  for (;;) {
    if (starts(kBlockClose)) {
      p += kBlockClose.size();
      *at = p;
      call.complete = true;
      calls->push_back(std::move(call));
      return Step::kCall;
    }
    if (!starts(kInvokeOpen))
      break;
    // The name ends at its closing quote, and `">` follows it.
    p += kInvokeOpen.size();
    const auto quote = text.find('"', p);
    if (quote == std::string_view::npos || quote + 1 >= text.size()) {
      ran_out = true;
      break;
    }
    if (text[quote + 1] != '>')
      break;
    const std::string_view name = text.substr(p, quote - p);
    if (!IsTagName(name))
      break;
    p = quote + 2;
    call.name = name;
    // Arguments in the order the model wrote them: the template's history loop
    // and the grammar both leave the order free.
    bool invoke_closed = false;
    for (;;) {
      if (starts(kInvokeClose)) {
        p += kInvokeClose.size();
        invoke_closed = true;
        break;
      }
      if (!starts(kTagOpen) || starts(kTagCloseOpen))
        break;
      const Tag key = ReadTag(text, p + kTagOpen.size());
      if (!key.closed || !IsTagName(key.name))
        break;
      const std::size_t value = key.end;
      // The value ends at the closer of its own key. A nested tag inside it
      // (the template's `to_xml` for objects and arrays) opens one more level,
      // so `<item>` and `<key-a>` do not end the parameter that holds them.
      std::size_t cursor = value;
      std::size_t end = value;
      std::vector<std::string_view> open;  // nested tags, innermost last
      bool closed = false;
      while (cursor < text.size()) {
        const auto next = text.find(kTagOpen, cursor);
        if (next == std::string_view::npos) {
          cursor = text.size();
          ran_out = true;
          break;
        }
        cursor = next;
        // `]<]minimax[>[<` opens a tag and `]<]minimax[>[</` closes one.
        const bool closing = text.substr(cursor).starts_with(kTagCloseOpen);
        const Tag tag =
            ReadTag(text, cursor + (closing ? kTagCloseOpen.size()
                                            : kTagOpen.size()));
        if (!tag.closed) {
          cursor = text.size();
          ran_out = true;
          break;
        }
        // A closer must name the tag it closes, the parameter's own at the top
        // level. The grammar refuses any other, so report the call malformed
        // instead of repairing it.
        if (closing) {
          if (!open.empty()) {
            if (open.back() != tag.name) {
              cursor = text.size();
              break;
            }
            open.pop_back();
          } else if (tag.name == key.name) {
            end = cursor;
            closed = true;
            break;
          } else {
            cursor = text.size();
            break;
          }
        } else {
          open.push_back(tag.name);
        }
        cursor = tag.end;
      }
      if (!closed)
        break;
      const auto raw = text.substr(value, end - value);
      call.arguments.push_back({std::string(key.name), std::string(raw),
                                !IsJsonValue(raw)});
      p = end + kTagCloseOpen.size() + key.name.size() + 1;
      open_key.clear();
    }
    if (!invoke_closed)
      break;
    if (starts("\n"))
      ++p;
  }
  // The text ran out here, so a later chunk could still finish the block: an
  // ordinary chunk boundary between `</invoke>` and `</tool_call>` is one.
  ran_out = ran_out || p >= text.size();
  if (!ran_out) {
    call.valid = false;
    call.complete = true;
    *at = p;
    calls->push_back(std::move(call));
    return Step::kBroken;
  }
  if (!partial)
    return Step::kDropped;
  // Streamed: the arguments already closed, and the one still open.
  call.complete = false;
  p = text.size();
  {
    // The last `<key>` seen without its closer, when the text stops in it.
    if (!call.name.empty()) {
      std::size_t scan = *at + kBlockOpen.size();
      for (;;) {
        const auto next = text.find(kTagOpen, scan);
        if (next == std::string_view::npos || next >= p)
          break;
        const Tag tag = ReadTag(text, next + kTagOpen.size());
        if (tag.closed && IsTagName(tag.name) &&
            !text.substr(next).starts_with(kTagCloseOpen)) {
          open_key.assign(tag.name);
          open_value = tag.end;
        }
        scan = tag.end;
      }
      if (!open_key.empty() && open_value <= p)
        call.unfinished = ext::ScannedToolArgument{
            open_key, std::string(text.substr(open_value, p - open_value)), true};
    }
    calls->push_back(std::move(call));
    return Step::kShort;
  }
}

}  // namespace

sampling::JsonConstraint::ToolSyntax ToolGrammarSyntax() {
  // The bytes the chat template renders and the only spelling the grammar
  // admits: `close` ends each `<invoke>`, `block_close` ends the block, and
  // each argument's closer repeats its own key.
  return {
      // `open` is the dialect's marker, byte for byte: the host requires it.
      // The template's newline after the block open belongs to the first call.
      .open = std::string(kBlockOpen),
      .name_prefix = "\n" + std::string(kInvokeOpen),
      .name_suffix = "\">",
      .close = std::string(kInvokeClose) + "\n",
      .block_close = std::string(kBlockClose),
      // A name ends at its closing quote; `<` and `>` would open a tag.
      .name_delimiters = "\"<>",
      .tagged =
          sampling::JsonConstraint::TaggedArguments{
              .parameter_open = std::string(kTagOpen),
              .raw_value_open = ">",
              .typed_value_open = ">",
              .value_close_prefix = std::string(kTagCloseOpen),
              .value_close_suffix = ">",
          },
      // A call header written inside the reasoning phase ends it.
      .reasoning_header = true,
  };
}

void ScanToolCalls(std::string_view text,
                   std::span<const std::string_view> markers,
                   std::vector<ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial) {
  const std::string_view marker =
      markers.empty() ? std::string_view(kBlockOpen) : markers.front();
  std::size_t at = 0;
  while ((at = text.find(marker, at)) != std::string_view::npos) {
    const std::size_t begin = at;
    std::vector<ext::ScannedToolCall> found;
    const Step step = ScanBlock(text, &at, partial, &found);
    if (step == Step::kDropped || step == Step::kShort) {
      // A call that never finished: the streamed parse reports it, the final
      // parse leaves the text as content.
      if (step == Step::kShort)
        calls->insert(calls->end(), found.begin(), found.end());
      at = begin + marker.size();
      continue;
    }
    calls->insert(calls->end(), found.begin(), found.end());
    spans->emplace_back(begin, at);
  }
}

ext::ToolDialect Dialect() {
  ext::ToolDialect dialect;
  dialect.format = sampling::JsonConstraint::ToolFormat::kJson;
  dialect.markers = {kBlockOpen};
  dialect.reasoning_markers = {kCallHeader};
  // The block's closer is the only bare echo worth stripping: every other tag
  // is part of a call the grammar writes.
  dialect.closers = {kBlockClose};
  dialect.scan_tool_calls = &ScanToolCalls;
  dialect.id = std::string(kToolDialectId);
  dialect.syntax = ToolGrammarSyntax();
  return dialect;
}

}  // namespace gufo::models::minimax_m31
