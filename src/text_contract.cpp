#include "text_contract.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>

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
// native syntax, or text that stops inside one (streamed, cut after closed
// invokes in a final parse, or cut before any).
enum class Step { kCall, kBroken, kShort, kCut, kDropped };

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

// The template writes booleans with tojson, containers as JSON and every
// other value verbatim, with no type marker. Read the two booleans and a value
// that parses whole as JSON as values for the host to check against the
// schema, and everything else as the string it is. A leading brace or bracket
// alone does not make JSON: the host refuses the whole call for a JSON value it
// cannot parse (`[section]` of an INI file), while as a string it reaches a
// `type: string` parameter unchanged; and the host still reads a number where
// the schema's const/enum lists one (generation_parse's read_arguments). A
// string that is a whole JSON object or array, or exactly true/false, still
// reads as JSON: Gufo gives the scanner no tool schemas, so the two are the
// same bytes.
bool IsJsonValue(std::string_view value) {
  if (value == "true" || value == "false")
    return true;
  if (!value.starts_with('{') && !value.starts_with('['))
    return false;
  try {
    (void)json::parse(value);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// `rest` is shorter than `literal` and could still grow into it: the text ran
// out inside that literal.
bool CouldBecome(std::string_view rest, std::string_view literal) {
  return rest.size() < literal.size() && literal.starts_with(rest);
}

// What of an open value may stream: the host streams it as a string that later
// chunks only extend (ext::ToolDialect), so stop before the namespace token
// (the start of the value's closer, or of a nested tag) and before a tail that
// may still become one; and hold back a value that may read as JSON, which the
// final parse would not report as a longer string.
std::optional<std::string_view> StreamableValue(std::string_view value) {
  if (const auto ns = value.find(kNs); ns != std::string_view::npos)
    value = value.substr(0, ns);
  for (std::size_t k = std::min(value.size(), kNs.size() - 1); k > 0; --k)
    if (kNs.starts_with(value.substr(value.size() - k))) {
      value.remove_suffix(k);
      break;
    }
  if (value.starts_with('{') || value.starts_with('[') ||
      std::string_view("true").starts_with(value) ||
      std::string_view("false").starts_with(value))
    return std::nullopt;
  return value;
}

// One `<tool_call>` block, with `at` at its open. Every `<invoke>` in it is one
// call. On kCall, `at` is past the block's `</tool_call>`; on kBroken the text
// is complete but not the native syntax, and the call it stopped in is reported
// invalid; on kShort the text stops inside the block, which `partial` streams
// with its last call unfinished; on kCut a final parse of that truncation keeps
// the invokes already closed, which the stream sent whole; on kDropped it had
// none and leaves the text as content.
Step ScanBlock(std::string_view text, std::size_t* at, bool partial,
               std::vector<ext::ScannedToolCall>* calls) {
  std::vector<ext::ScannedToolCall> found;  // the invokes already closed
  ext::ScannedToolCall call;                // the invoke being read
  bool in_call = false;
  std::size_t p = *at + kBlockOpen.size();
  auto rest = [&] { return text.substr(std::min(p, text.size())); };
  auto starts = [&](std::string_view literal) {
    return rest().starts_with(literal);
  };
  // The template's rendering puts a newline after the block open and after
  // every `</invoke>`.
  if (starts("\n"))
    ++p;
  // The parameter whose value is still open, for the partial case.
  std::optional<std::pair<std::string, std::size_t>> open_value;
  // The text ran out where the scan stopped, so later text could still complete
  // this block; a byte that is not the syntax is a different case.
  bool ran_out = false;
  for (;;) {
    if (starts(kBlockClose)) {
      p += kBlockClose.size();
      *at = p;
      calls->insert(calls->end(), std::make_move_iterator(found.begin()),
                    std::make_move_iterator(found.end()));
      return Step::kCall;
    }
    if (!starts(kInvokeOpen)) {
      ran_out = CouldBecome(rest(), kBlockClose) ||
                CouldBecome(rest(), kInvokeOpen);
      break;
    }
    call = ext::ScannedToolCall{};
    call.valid = true;
    in_call = true;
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
      if (!starts(kTagOpen) || starts(kTagCloseOpen)) {
        ran_out = CouldBecome(rest(), kInvokeClose) ||
                  CouldBecome(rest(), kTagOpen);
        break;
      }
      const Tag key = ReadTag(text, p + kTagOpen.size());
      if (!key.closed) {
        ran_out = key.name.empty() || IsTagName(key.name);
        break;
      }
      if (!IsTagName(key.name))
        break;
      const std::size_t value = key.end;
      open_value.emplace(std::string(key.name), value);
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
      // The text stops right after `<key>`: the value has not started yet.
      if (!closed && value >= text.size())
        ran_out = true;
      if (!closed)
        break;
      const auto raw = text.substr(value, end - value);
      call.arguments.push_back({std::string(key.name), std::string(raw),
                                !IsJsonValue(raw)});
      p = end + kTagCloseOpen.size() + key.name.size() + 1;
      open_value.reset();
    }
    if (!invoke_closed)
      break;
    if (starts("\n"))
      ++p;
    call.complete = true;
    found.push_back(std::move(call));
    in_call = false;
  }
  // The text ran out here, so a later chunk could still finish the block: an
  // ordinary chunk boundary between `</invoke>` and `</tool_call>` is one.
  ran_out = ran_out || p >= text.size();
  if (!ran_out) {
    // The invokes before the one that broke are calls of their own.
    ext::ScannedToolCall broken;
    broken.name = in_call ? call.name : std::string();
    broken.arguments = in_call ? std::move(call.arguments)
                               : std::vector<ext::ScannedToolArgument>{};
    broken.valid = false;
    broken.complete = true;
    *at = p;
    calls->insert(calls->end(), std::make_move_iterator(found.begin()),
                  std::make_move_iterator(found.end()));
    calls->push_back(std::move(broken));
    return Step::kBroken;
  }
  // A final parse of a cut block (the output hit its token limit): the invokes
  // already closed are calls, as the stream sent them once the next invoke
  // began, and the host forgives only the unfinished one going missing.
  if (!partial) {
    if (found.empty())
      return Step::kDropped;
    calls->insert(calls->end(), std::make_move_iterator(found.begin()),
                  std::make_move_iterator(found.end()));
    return Step::kCut;
  }
  // Streamed: the calls already closed, then the last one unfinished, with the
  // arguments it closed and the one still open. Until `</tool_call>`, the last
  // invoke may still be followed by more, so it stays unfinished even when its
  // `</invoke>` is there.
  if (in_call) {
    call.complete = false;
    if (open_value)
      if (const auto value =
              StreamableValue(text.substr(open_value->second)))
        call.unfinished = ext::ScannedToolArgument{
            open_value->first, std::string(*value), true};
    found.push_back(std::move(call));
  } else if (!found.empty()) {
    found.back().complete = false;
  } else {
    ext::ScannedToolCall empty;
    empty.valid = true;
    found.push_back(std::move(empty));
  }
  calls->insert(calls->end(), std::make_move_iterator(found.begin()),
                std::make_move_iterator(found.end()));
  return Step::kShort;
}

}  // namespace

sampling::JsonConstraint::ToolSyntax ToolGrammarSyntax() {
  // The bytes the chat template renders and the only spelling the grammar
  // admits: `close` ends each `<invoke>`, `block_close` ends the block, and
  // each argument's closer repeats its own key. The template's newline after
  // `</invoke>` is written by what follows it (the next `name_prefix` or
  // `block_close`), as in DeepSeek's syntax: on `close`, a second call would
  // start with two newlines, so the model, which never saw that, ended the
  // block after its first call instead.
  return {
      // `open` is the dialect's marker, byte for byte: the host requires it.
      // The template's newline after the block open belongs to the first call.
      .open = std::string(kBlockOpen),
      .name_prefix = "\n" + std::string(kInvokeOpen),
      .name_suffix = "\">",
      .close = std::string(kInvokeClose),
      .block_close = "\n" + std::string(kBlockClose),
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
    if (step == Step::kCut) {
      // The closed invokes are calls; the cut one after them was never
      // content, so the block's span runs to the end of the text.
      calls->insert(calls->end(), found.begin(), found.end());
      spans->emplace_back(begin, text.size());
      break;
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
