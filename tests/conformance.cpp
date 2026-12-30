// CPU-only conformance checks against independent references (no GPU, no Gufo
// runtime): configuration vs the original config.json, the tokenizer vs
// llama.cpp's vocabulary code, the chat template vs llama.cpp's Jinja engine
// rendering the GGUF's own template, image placeholders and grids vs llama.cpp's
// mtmd (the sizes run_vision_check.sh's reference produced). References:
// tests/data (regenerate with make_references.sh and make_config_expected.py).
//
// Usage: conformance MODEL_FIRST_SHARD.gguf TESTS_DIR
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "cases.hpp"
#include "chat_template.hpp"
#include "config.hpp"
#include "draft_policy.hpp"
#include "engine.hpp"
#include "ggml.h"
#include "gguf.h"
#include "gguf_metadata.hpp"
#include "text_contract.hpp"

#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include "tokenizer.hpp"
#include "vision.hpp"

namespace mm = gufo::models::minimax_m31;

// Gufo supplies the JSON parser at run time (its Rust parser). Rendering never
// parses JSON in these cases (no tool schemas, string arguments); the tool
// dialect asks only whether a value parses, so this stand-in checks RFC 8259
// syntax and returns an empty value, or throws as the real parser does.
namespace {
struct JsonSyntax {
  std::string_view s;
  std::size_t i = 0;
  void Space() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
  bool Eat(char c) { Space(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
  bool Word(std::string_view w) { if (s.substr(i, w.size()) != w) return false; i += w.size(); return true; }
  bool Digits() { const auto b = i; while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i; return i > b; }
  bool Number() {
    if (i < s.size() && s[i] == '-') ++i;
    if (i < s.size() && s[i] == '0') ++i; else if (!Digits()) return false;
    if (i < s.size() && s[i] == '.') { ++i; if (!Digits()) return false; }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (!Digits()) return false;
    }
    return true;
  }
  bool String() {
    if (i >= s.size() || s[i] != '"') return false;
    for (++i; i < s.size(); ++i) {
      const unsigned char c = s[i];
      if (c == '"') { ++i; return true; }
      if (c < 0x20) return false;
      if (c == '\\' && ++i >= s.size()) return false;
    }
    return false;
  }
  bool Value() {
    Space();
    if (i >= s.size()) return false;
    switch (s[i]) {
      case '{':
        ++i;
        if (Eat('}')) return true;
        do { Space(); if (!String() || !Eat(':') || !Value()) return false; } while (Eat(','));
        return Eat('}');
      case '[':
        ++i;
        if (Eat(']')) return true;
        do { if (!Value()) return false; } while (Eat(','));
        return Eat(']');
      case '"': return String();
      case 't': return Word("true");
      case 'f': return Word("false");
      case 'n': return Word("null");
      default: return Number();
    }
  }
};
}  // namespace
namespace gufo::json {
Value parse(std::string_view text) {
  JsonSyntax p{text};
  if (!p.Value() || (p.Space(), p.i != text.size()))
    throw std::runtime_error("malformed JSON");
  return {};
}
}  // namespace gufo::json
// text_contract.cpp's sampling probe reads GGUF metadata through Gufo's reader,
// which the host provides; CheckOptions never calls it.
namespace gufo::core {
std::optional<std::uint32_t> GgufReader::GetMetadataUint32(std::string_view) const noexcept { return std::nullopt; }
std::optional<float> GgufReader::GetMetadataFloat32(std::string_view) const noexcept { return std::nullopt; }
}  // namespace gufo::core

static int g_failures = 0, g_checks = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    ++g_checks;                                  \
    if (!(cond)) {                               \
      ++g_failures;                              \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                  \
      std::printf("\n");                         \
    }                                            \
  } while (0)

struct Model {
  std::vector<gguf_context*> shards;
  std::vector<ggml_context*> metas;
  ~Model() {
    for (auto* g : shards) gguf_free(g);
    for (auto* m : metas) ggml_free(m);
  }
  std::vector<std::uint64_t> Tensor(std::string_view name) const {
    for (auto* m : metas)
      if (ggml_tensor* t = ggml_get_tensor(m, std::string(name).c_str()))
        return {(uint64_t)t->ne[0], (uint64_t)t->ne[1], (uint64_t)t->ne[2], (uint64_t)t->ne[3]};
    return {};
  }
};

static void OpenModel(const std::string& first, Model& model) {
  std::smatch m;
  std::vector<std::string> paths{first};
  if (std::regex_match(first, m, std::regex(R"((.*)-00001-of-(\d{5})\.gguf)"))) {
    paths.clear();
    for (int i = 1; i <= std::stoi(m[2]); ++i) {
      char buf[32];
      std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, std::stoi(m[2]));
      paths.push_back(m[1].str() + buf);
    }
  }
  for (const auto& path : paths) {
    ggml_context* meta = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), {true, &meta});
    if (!g) throw std::runtime_error("cannot read " + path);
    model.shards.push_back(g);
    model.metas.push_back(meta);
  }
}

static std::unique_ptr<mm::Tokenizer> LoadTokenizer(const gguf_context* g) {
  const auto key = [&](const char* k) { return gguf_find_key(g, k); };
  std::vector<std::string> tokens, merges;
  const int64_t t = key("tokenizer.ggml.tokens"), mi = key("tokenizer.ggml.merges"), ty = key("tokenizer.ggml.token_type");
  for (size_t i = 0; i < gguf_get_arr_n(g, t); ++i) tokens.emplace_back(gguf_get_arr_str(g, t, i));
  for (size_t i = 0; i < gguf_get_arr_n(g, mi); ++i) merges.emplace_back(gguf_get_arr_str(g, mi, i));
  const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(g, ty));
  std::vector<std::int32_t> types(data, data + gguf_get_arr_n(g, ty));
  std::string error;
  auto tok = mm::Tokenizer::FromVocabulary(std::move(tokens), merges, types,
                                           (int32_t)gguf_get_val_u32(g, key("tokenizer.ggml.eos_token_id")), &error);
  if (!tok) throw std::runtime_error(error);
  return tok;
}

static std::vector<std::vector<std::int32_t>> ReadIdLines(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<std::vector<std::int32_t>> out;
  for (std::string line; std::getline(f, line);) {
    std::istringstream s(line);
    out.emplace_back();
    for (std::int32_t v; s >> v;) out.back().push_back(v);
  }
  return out;
}

static std::map<std::string, std::string> ReadRendered(const std::string& path) {
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string all = ss.str();
  std::map<std::string, std::string> out;
  for (size_t at = 0; (at = all.find("### ", at)) != std::string::npos;) {
    const size_t name_end = all.find('\n', at);
    const std::string name = all.substr(at + 4, name_end - at - 4);
    const size_t end = all.find("\n### END\n", name_end);
    out[name] = all.substr(name_end + 1, end - name_end - 1);
    at = end + 9;
  }
  return out;
}

static std::vector<std::int32_t> Encode(const mm::Tokenizer& tok, const std::vector<mm::PromptPiece>& pieces) {
  std::vector<std::pair<std::string_view, bool>> views;
  for (const auto& p : pieces) views.emplace_back(p.text, p.framing);
  return tok.EncodePieces(views);
}

static void CheckConfig(const Model& model, const std::string& dir) {
  std::string error;
  const auto source = mm::GgmlMetadata(model.shards[0], [&](std::string_view n) { return model.Tensor(n); });
  const auto cfg = mm::ReadConfig(source, &error);
  CHECK(cfg.has_value(), "ReadConfig failed: %s", error.c_str());
  if (!cfg) return;
  std::map<std::string, double> got = {
      {"n_layer", cfg->n_layer}, {"n_embd", cfg->n_embd}, {"n_head", cfg->n_head}, {"n_head_kv", cfg->n_head_kv},
      {"head_dim", cfg->head_dim}, {"n_rot", cfg->n_rot}, {"n_ff", cfg->n_ff}, {"n_ff_exp", cfg->n_ff_exp},
      {"n_expert", cfg->n_expert}, {"n_expert_used", cfg->n_expert_used}, {"n_dense_lead", cfg->n_dense_lead},
      {"n_vocab", cfg->n_vocab}, {"n_ctx_train", cfg->n_ctx_train}, {"rms_eps", cfg->rms_eps},
      {"rope_base", cfg->rope_base}, {"w_scale", cfg->w_scale}, {"idx_heads", cfg->idx_heads},
      {"idx_dim", cfg->idx_dim}, {"idx_topk", cfg->idx_topk}, {"idx_blk", cfg->idx_blk},
      {"idx_local", cfg->idx_local}, {"swiglu_alpha", mm::Config::kSwigluAlpha},
      {"swiglu_limit", mm::Config::kSwigluLimit}};
  std::ifstream f(dir + "/data/hf-config-expected.txt");
  int compared = 0;
  for (std::string key; f >> key;) {
    double want;
    f >> want;
    CHECK(got.count(key), "config key %s not read", key.c_str());
    // float32 metadata (rms_eps, swiglu constants) against decimal JSON
    CHECK(std::fabs(got[key] - want) <= 1e-6 * std::max(1.0, std::fabs(want)), "config %s: GGUF %.9g, config.json %.9g",
          key.c_str(), got[key], want);
    ++compared;
  }
  CHECK(compared == (int)got.size(), "compared %d of %zu config values", compared, got.size());
  std::printf("config: %d values match config.json\n", compared);

  // The probe must refuse what the engine cannot run.
  const auto refused = [&](mm::MetadataSource s, const char* what) {
    std::string e;
    CHECK(!mm::ReadConfig(s, &e).has_value(), "accepted %s", what);
  };
  auto other_arch = source;
  other_arch.string = [&](std::string_view k) -> std::optional<std::string> {
    return k == "general.architecture" ? std::optional<std::string>("minimax-m2") : source.string(k);
  };
  refused(other_arch, "another architecture");
  auto partial_indexer = source;
  partial_indexer.tensor = [&](std::string_view n) {
    return n == "blk.17.indexer.q_proj.weight" ? std::vector<std::uint64_t>{} : source.tensor(n);
  };
  refused(partial_indexer, "a layer without indexer (MiniMax-M3)");
  auto partial_types = source;
  partial_types.bools = [&](std::string_view k) {
    auto v = source.bools(k);
    if (k == "minimax-m3.attention.indexer.types") {
      v.assign(cfg->n_layer, true);
      v[5] = false;
    }
    return v;
  };
  refused(partial_types, "indexer.types without layer 5");
  auto no_types = source;
  no_types.bools = [](std::string_view) { return std::vector<bool>{}; };
  std::string e;
  CHECK(mm::ReadConfig(no_types, &e).has_value(), "refused a file without indexer.types (Unsloth's): %s", e.c_str());
  auto softmax = source;
  softmax.u32 = [&](std::string_view k) {
    return k == "minimax-m3.expert_gating_func" ? std::optional<std::uint32_t>(1) : source.u32(k);
  };
  refused(softmax, "softmax gating");
  auto missing = source;
  missing.u32 = [&](std::string_view k) {
    return k == "minimax-m3.attention.indexer.top_k" ? std::nullopt : source.u32(k);
  };
  refused(missing, "missing indexer top_k");
  auto eos_zero = source;
  eos_zero.u32 = [&](std::string_view k) {
    return k == "tokenizer.ggml.eos_token_id" ? std::optional<std::uint32_t>(0) : source.u32(k);
  };
  refused(eos_zero, "EOS token id 0");
}

static void CheckTokenizer(const mm::Tokenizer& tok, const std::string& dir) {
  const auto corpus = mm31_tests::ReadCorpus(dir + "/data/tokenizer_corpus.txt");
  const auto ref = ReadIdLines(dir + "/data/tokenizer_ref.txt");
  CHECK(corpus.size() == ref.size(), "corpus %zu lines, reference %zu", corpus.size(), ref.size());
  int same = 0;
  for (size_t i = 0; i < std::min(corpus.size(), ref.size()); ++i) {
    const auto got = tok.Encode(corpus[i]);
    CHECK(got == ref[i], "corpus line %zu: %zu tokens, llama.cpp %zu", i + 1, got.size(), ref[i].size());
    same += got == ref[i];
    std::string text;
    for (const auto id : got) text += tok.Piece(id);
    CHECK(text == corpus[i], "corpus line %zu does not decode to itself", i + 1);
  }
  std::printf("tokenizer: %d/%zu corpus lines identical to llama.cpp\n", same, corpus.size());
  // NFC: a decomposed accent tokenizes as the precomposed one (the HF
  // normalizer; llama.cpp does not normalize).
  CHECK(tok.Encode("cafe\xcc\x81") == tok.Encode("caf\xc3\xa9"), "NFC normalization");
  // Client text never becomes special tokens; template framing does.
  CHECK(tok.Encode("[e~[").size() > 1, "special spelling in plain text became a token");
  CHECK(tok.EncodeWithSpecial("[e~[") == std::vector<std::int32_t>{tok.Eos()}, "framing special token");
  // Raw prompts (Tokenize) map control spellings to their tokens, and the
  // reasoning budget needs each reasoning tag to be one token (TokenizeControl).
  CHECK(tok.EncodeWithSpecial(mm::kThinkOpen) == std::vector<std::int32_t>{200059} &&
            tok.EncodeWithSpecial(mm::kThinkClose) == std::vector<std::int32_t>{200060},
        "reasoning tags are not single tokens");
  CHECK(tok.Encode(mm::kThinkOpen).size() > 1, "a reasoning tag in client text became a token");
  CHECK(tok.Find("]<]minimax[>[") == 200058 && tok.Find("<mm:think>") == 200059 && tok.Find("</mm:think>") == 200060,
        "special token ids");
}

static gufo::ext::ChatRequest Request(const mm31_tests::Conversation& c) {
  using gufo::ext::ChatRole;
  gufo::ext::ChatRequest r;
  for (const auto& m : c.messages) {
    const ChatRole role = m.role == "system" ? ChatRole::kSystem
                          : m.role == "developer" ? ChatRole::kDeveloper
                          : m.role == "assistant" ? ChatRole::kAssistant
                                                  : ChatRole::kUser;
    r.messages.emplace_back(role, m.content, "", m.reasoning);
  }
  return r;
}

// The dialect's one marker.
static const std::vector<std::string_view>& Markers() {
  static const std::vector<std::string_view> markers{"]<]minimax[>[<tool_call>"};
  return markers;
}

// The dialect's parser: `text` must yield one call to `name`, and the argument
// `key` must read back as `value`.
static void ScanCheck(const std::string& text, std::string_view name,
                      std::string_view key, std::string_view value,
                      bool is_string = true) {
  const auto& markers = Markers();
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  mm::ScanToolCalls(text, markers, &calls, &spans, false);
  CHECK(calls.size() == 1, "scan found %zu calls (expected 1)", calls.size());
  if (calls.size() != 1)
    return;
  CHECK(calls[0].name == name, "scan read the name %s (expected %s)", calls[0].name.c_str(),
        std::string(name).c_str());
  CHECK(calls[0].valid && calls[0].complete, "scan marked the call valid and complete");
  CHECK(spans.size() == 1 && spans[0].first == text.find(markers[0]) &&
            text.substr(spans[0].first, spans[0].second - spans[0].first)
                    .ends_with("</tool_call>"),
        "scan spanned the block [%zu, %zu)", spans[0].first, spans[0].second);
  bool found = false;
  for (const auto& argument : calls[0].arguments)
    if (argument.name == key) {
      found = argument.value == value && argument.is_string == is_string;
      break;
    }
  CHECK(found, "scan read %s as %s", std::string(key).c_str(), std::string(value).c_str());
}

// One call as the host sees it: the closed arguments and the one still open.
struct SeenCall {
  std::string name;
  std::vector<gufo::ext::ScannedToolArgument> arguments;
  std::optional<gufo::ext::ScannedToolArgument> unfinished;
  bool complete{false};
  bool valid{false};
};

static bool SameArgument(const gufo::ext::ScannedToolArgument& a,
                         const gufo::ext::ScannedToolArgument& b) {
  return a.name == b.name && a.value == b.value && a.is_string == b.is_string;
}

// `later` only grows what `before` reported, the rule the host's streamed tool
// deltas rely on (ext::ToolDialect): a complete call stays the same, an
// unfinished one keeps its name and closed arguments, and its open string only
// gets longer, open or closed.
static bool Grows(const SeenCall& before, const SeenCall& later) {
  if (before.complete)
    return later.complete && later.name == before.name &&
           later.arguments.size() == before.arguments.size() &&
           std::equal(before.arguments.begin(), before.arguments.end(), later.arguments.begin(),
                      SameArgument);
  if (!before.name.empty() && later.name != before.name)
    return false;
  if (later.arguments.size() < before.arguments.size() ||
      !std::equal(before.arguments.begin(), before.arguments.end(), later.arguments.begin(),
                  SameArgument))
    return false;
  if (!before.unfinished)
    return true;
  const auto& open = *before.unfinished;
  if (later.arguments.size() > before.arguments.size()) {
    const auto& next = later.arguments[before.arguments.size()];
    return next.name == open.name && next.is_string && next.value.starts_with(open.value);
  }
  return later.unfinished && later.unfinished->name == open.name &&
         later.unfinished->value.starts_with(open.value);
}

static std::vector<SeenCall> Scan(std::string_view text, bool partial) {
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  mm::ScanToolCalls(text, Markers(), &calls, &spans, partial);
  std::vector<SeenCall> seen;
  for (auto& c : calls)
    seen.push_back({c.name, c.arguments, c.unfinished, c.complete, c.valid});
  return seen;
}

// Streams `reply` one byte at a time, as the host's partial parses see it, and
// checks at every length that each parse only grows the previous one, and that
// the final parse of that same text (the output cut there by the token limit,
// or the whole reply) keeps every call the stream sent whole: the host forgives
// only an unfinished call going missing after an interrupted output
// (generation_parse's ToolDeltas::finish), anything else ends the stream with
// an unsafe-stream error. Returns the first length that breaks a rule, or 0.
static std::size_t StreamBreaks(const std::string& reply, std::string* why) {
  std::vector<SeenCall> sent;
  for (std::size_t n = 1; n <= reply.size(); ++n) {
    const std::string_view text(reply.data(), n);
    const auto now = Scan(text, true);
    if (now.size() < sent.size()) {
      *why = "a streamed parse dropped a call it had sent";
      return n;
    }
    for (std::size_t i = 0; i < sent.size(); ++i)
      if (!Grows(sent[i], now[i])) {
        *why = "a streamed parse changed call " + std::to_string(i) + " instead of growing it";
        return n;
      }
    sent = now;
    const bool interrupted = n < reply.size();
    const auto final_calls = Scan(text, false);
    for (std::size_t i = 0; i < sent.size(); ++i) {
      if (i >= final_calls.size()) {
        if (sent[i].complete || !interrupted) {
          *why = "the final parse lost call " + std::to_string(i) +
                 (sent[i].complete ? ", which the stream sent whole" : "");
          return n;
        }
        continue;
      }
      if (!final_calls[i].complete || !final_calls[i].valid || !Grows(sent[i], final_calls[i])) {
        *why = "the final parse changed call " + std::to_string(i);
        return n;
      }
    }
  }
  return 0;
}

// Two calls, written as the model writes them, with the values that are easy
// to stream wrong: a closed boolean before another argument, a value holding
// `]`, one holding `]<` (the namespace token's first bytes), and a string that
// starts with a bracket but is not JSON.
static void CheckStreamedReplies() {
  const std::string ns = "]<]minimax[>[";
  const std::string reply =
      "Checking both. " + ns + "<tool_call>\n" + ns + "<invoke name=\"read\">" + ns + "<path>a]b.txt" +
      ns + "</path>" + ns + "<all>true" + ns + "</all>" + ns + "<limit>3" + ns + "</limit>" + ns +
      "</invoke>\n" + ns + "<invoke name=\"edit\">" + ns + "<old>x]<y" + ns + "</old>" + ns +
      "<new>[section]\nkey = 1" + ns + "</new>" + ns + "</invoke>\n" + ns + "</tool_call>";
  std::string why;
  const std::size_t at = StreamBreaks(reply, &why);
  CHECK(at == 0, "a two-call reply streamed byte by byte breaks at %zu of %zu bytes: %s (text ends \"%s\")",
        at, reply.size(), why.c_str(), at ? reply.substr(at > 24 ? at - 24 : 0, at > 24 ? 24 : at).c_str() : "");
  const auto whole = Scan(reply, false);
  CHECK(whole.size() == 2 && whole[0].name == "read" && whole[1].name == "edit" &&
            whole[0].arguments.size() == 3 && whole[0].arguments[0].value == "a]b.txt" &&
            !whole[0].arguments[1].is_string && whole[0].arguments[2].value == "3" &&
            whole[1].arguments.size() == 2 && whole[1].arguments[0].value == "x]<y" &&
            whole[1].arguments[1].value == "[section]\nkey = 1",
        "the whole reply reads back as both calls with their values (%zu calls)", whole.size());
  // Cut by the token limit inside the second invoke: the first call was sent
  // whole as soon as the second began, so the final parse keeps it.
  const std::string cut = reply.substr(0, reply.find("x]<y") + 2);
  const auto kept = Scan(cut, false);
  CHECK(kept.size() == 1 && kept[0].name == "read" && kept[0].complete && kept[0].valid,
        "a reply cut inside its second invoke keeps the first call (%zu calls)", kept.size());
}

// A value that starts with a brace or a bracket is JSON only if it parses as
// JSON. The host checks a JSON value against the schema and drops the whole
// call when it cannot parse it, so text like an INI file's `[section]` must
// reach a string parameter as a string.
static void CheckStringReading() {
  const std::string ns = "]<]minimax[>[";
  const auto value_of = [&](const std::string& value) {
    const auto calls = Scan(ns + "<tool_call>\n" + ns + "<invoke name=\"write\">" + ns + "<content>" +
                                value + ns + "</content>" + ns + "</invoke>\n" + ns + "</tool_call>",
                            false);
    return calls.size() == 1 && calls[0].arguments.size() == 1
               ? std::optional<bool>(calls[0].arguments[0].is_string)
               : std::nullopt;
  };
  for (const std::string text : {"[section]\nkey = 1", "[1, 2][0]", "{not json", "[", "{\"a\": 1} trailing"})
    CHECK(value_of(text) == std::optional<bool>(true), "\"%s\" reads as a string", text.c_str());
  // Valid JSON stays JSON: an object or array parameter needs it, and without
  // the tool schemas the scanner cannot tell a string that holds JSON apart.
  for (const std::string text : {"[1, 2]", "{\"a\": 1}", "[{\"oldText\": \"x\", \"newText\": \"y\"}]", "true"})
    CHECK(value_of(text) == std::optional<bool>(false), "\"%s\" reads as JSON", text.c_str());
}

// MiniMax's own tool-call dialect: the grammar's bytes, and the parser the host
// runs over the model's output.
static void CheckToolDialect() {
  const std::string ns = "]<]minimax[>[";
  const auto syntax = mm::ToolGrammarSyntax();
  CHECK(syntax.open == ns + "<tool_call>", "grammar opens the block, as its marker");
  CHECK(syntax.name_prefix == "\n" + ns + "<invoke name=\"" &&
            syntax.name_suffix == "\">",
        "grammar opens the invoke");
  CHECK(syntax.close == ns + "</invoke>" && syntax.block_close == "\n" + ns + "</tool_call>",
        "grammar closes the invoke and the block");
  CHECK(syntax.call_separator.empty(),
        "no call separator: the next invoke's newline is its name_prefix's");
  // Two calls render as the template does: one newline between the invokes.
  CHECK(syntax.open + syntax.name_prefix + "a" + syntax.name_suffix + syntax.close +
                syntax.call_separator + syntax.name_prefix + "b" + syntax.name_suffix +
                syntax.close + syntax.block_close ==
            ns + "<tool_call>\n" + ns + "<invoke name=\"a\">" + ns + "</invoke>\n" + ns +
                "<invoke name=\"b\">" + ns + "</invoke>\n" + ns + "</tool_call>",
        "two calls are spelled as the template renders them");
  CHECK(syntax.reasoning_header, "a call header ends the reasoning phase");
  const auto& tags = *syntax.tagged;
  CHECK(tags.parameter_open == ns + "<", "grammar opens a parameter");
  CHECK(tags.raw_value_open == ">" && tags.typed_value_open == ">", "a parameter's value opens at >");
  // The keyed closer is what gufo-org/gufo#2016 added: closer = prefix + key + suffix.
  CHECK(tags.value_close.empty() && tags.value_close_prefix == ns + "</" &&
            tags.value_close_suffix == ">",
        "grammar closes a parameter with its own key");
  CHECK(tags.parameter_separator.empty(), "parameters run together");
  const auto dialect = mm::Dialect();
  CHECK(dialect.id == "minimax-m31", "dialect identity");
  CHECK(dialect.markers.size() == 1 && dialect.markers[0] == ns + "<tool_call>",
        "one marker, and the grammar opens with it");
  CHECK(dialect.reasoning_markers.size() == 1 &&
            dialect.reasoning_markers[0] == ns + "<tool_call>\n" + ns + "<invoke name=\"",
        "the reasoning marker is a complete call header");
  CHECK(dialect.scan_tool_calls != nullptr, "the dialect brings its own parser");

  // The issue's example, with content on both sides of the block.
  ScanCheck(
            "before ]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Recife]<]minimax[>[</city>]<]minimax[>[<unit>c]<]minimax[>[</unit>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call> tail",
            "get_weather", "city", "Recife");
  // Two calls in one block are two calls, each with its own arguments (the host
  // takes one ScannedToolCall per call), and a boolean the host reads as JSON.
  {
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    mm::ScanToolCalls(
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<x>1]<]minimax[>[</x>"
        "]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=\"b\">]<]minimax[>[<y>true]<]minimax[>[</y>"
        "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
        Markers(), &calls, &spans, false);
    CHECK(calls.size() == 2, "two invokes in one block make %zu call(s) (expected 2)", calls.size());
    CHECK(calls.size() == 2 && calls[0].name == "a" && calls[0].valid && calls[0].complete &&
              calls[0].arguments.size() == 1 && calls[0].arguments[0].name == "x" &&
              calls[0].arguments[0].value == "1" && calls[0].arguments[0].is_string,
          "the first call keeps its own argument");
    CHECK(calls.size() == 2 && calls[1].name == "b" && calls[1].valid && calls[1].complete &&
              calls[1].arguments.size() == 1 && calls[1].arguments[0].name == "y" &&
              calls[1].arguments[0].value == "true" && !calls[1].arguments[0].is_string,
          "the second call keeps its own argument, a boolean");
    CHECK(spans.size() == 1, "one span for the block (%zu)", spans.size());
  }
  // Nested values: the template's to_xml, which the depth count keeps inside.
  ScanCheck(
            "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<p>]<]minimax[>[<item>]<]minimax[>[<k>v]<]minimax[>[</k>]<]minimax[>[</item>]<]minimax[>[</p>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            "a", "p", "]<]minimax[>[<item>]<]minimax[>[<k>v]<]minimax[>[</k>]<]minimax[>[</item>");
  // A closer naming another key: the grammar refuses it, so the parser reports
  // the call malformed instead of reading it.
  {
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    mm::ScanToolCalls(
            "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<city>Recife]<]minimax[>[</unit>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                      Markers(), &calls, &spans, false);
    CHECK(calls.size() == 1 && !calls[0].valid,
          "a mismatched closer makes %zu call(s), valid=%d (expected 1, 0)", calls.size(),
          calls.empty() ? -1 : int(calls[0].valid));
  }
  // Streaming: text that stops inside a value streams the arguments already
  // closed and the one still open; the final parse of the same text drops it.
  {
    const std::string partial_text =
            "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<x>1]<]minimax[>[</x>]<]minimax[>[<city>Rec";
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    mm::ScanToolCalls(partial_text, Markers(), &calls, &spans, true);
    CHECK(calls.size() == 1 && !calls[0].complete && calls[0].name == "a",
          "a partial block streams one unfinished call (%zu)", calls.size());
    CHECK(calls.size() == 1 && calls[0].arguments.size() == 1 &&
              calls[0].arguments[0].name == "x" && calls[0].arguments[0].value == "1",
          "the closed argument streams");
    CHECK(calls.size() == 1 && calls[0].unfinished &&
              calls[0].unfinished->name == "city" && calls[0].unfinished->value == "Rec" &&
              calls[0].unfinished->is_string,
          "the open argument streams as unfinished");
    CHECK(spans.empty(), "an unfinished call has no span");
    calls.clear();
    spans.clear();
    mm::ScanToolCalls(partial_text, Markers(), &calls, &spans, false);
    CHECK(calls.empty(), "the final parse of an unfinished block keeps %zu call(s) as text",
          calls.size());
  }
  // How a value's type is read without a schema: the template writes booleans
  // with tojson and containers as JSON, everything else verbatim, so `true` is
  // a JSON value and `1` or a brace-less word is the string it looks like.
  ScanCheck(
      "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<b>true"
      "]<]minimax[>[</b>]<]minimax[>[<n>1]<]minimax[>[</n>]<]minimax[>[<w>true-ish"
      "]<]minimax[>[</w>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
      "a", "n", "1", true);
  {
    const auto& markers = Markers();
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    mm::ScanToolCalls(
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<b>true"
        "]<]minimax[>[</b>]<]minimax[>[<w>true-ish]<]minimax[>[</w>]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        markers, &calls, &spans, false);
    CHECK(calls.size() == 1 && calls[0].arguments.size() == 2 &&
              !calls[0].arguments[0].is_string && calls[0].arguments[1].is_string,
          "`true` reads as a value and `true-ish` as a string (%zu arguments)",
          calls.empty() ? 0 : calls[0].arguments.size());
  }
  // A chunk boundary between `</invoke>` and `</tool_call>`: the block is not
  // finished, so it streams as unfinished and never as a malformed call.
  {
    const std::vector<std::string_view> markers = Markers();
    const std::string boundary =
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">"
        "]<]minimax[>[<x>1]<]minimax[>[</x>]<]minimax[>[</invoke>\n";
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    mm::ScanToolCalls(boundary, markers, &calls, &spans, true);
    CHECK(calls.size() == 1 && !calls[0].complete && calls[0].valid,
          "a block cut at the invoke boundary streams %zu unfinished, not malformed, "
          "call(s) (valid=%d complete=%d)",
          calls.size(), calls.empty() ? -1 : int(calls[0].valid),
          calls.empty() ? -1 : int(calls[0].complete));
    CHECK(spans.empty(), "an unfinished block has no span");
  }
  // A mismatched closer inside a nested value: the depth count keeps `<item>`
  // and `<key-a>` inside the parameter, and only the parameter's own closer
  // ends it. One that names another key is still malformed.
  {
    const std::vector<std::string_view> markers = Markers();
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    mm::ScanToolCalls(
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">"
        "]<]minimax[>[<p>]<]minimax[>[<item>]<]minimax[>[<k>v]<]minimax[>[</q>"
        "]<]minimax[>[</item>]<]minimax[>[</p>]<]minimax[>[</invoke>\n"
        "]<]minimax[>[</tool_call>",
        markers, &calls, &spans, false);
    CHECK(calls.size() == 1 && !calls[0].valid,
          "a mismatched closer inside a value makes %zu call(s), valid=%d (expected 1, 0)",
          calls.size(), calls.empty() ? -1 : int(calls[0].valid));
  }
  // Streaming, chunk by chunk: a streamed parse may only grow what it already
  // reported, so the text a parameter's closer starts with never streams as
  // part of the value, and a chunk that stops inside a tag is unfinished, never
  // malformed. MiniMax writes the namespace token as one token, so a chunk
  // boundary right after it is the common case.
  {
    const std::string head =
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Recife";
    for (const std::string tail : {"", "]<]min", "]<]minimax[>[", "]<]minimax[>[<", "]<]minimax[>[</",
                                   "]<]minimax[>[</cit", "]<]minimax[>[</city"}) {
      std::vector<gufo::ext::ScannedToolCall> calls;
      std::vector<std::pair<std::size_t, std::size_t>> spans;
      mm::ScanToolCalls(head + tail, Markers(), &calls, &spans, true);
      CHECK(calls.size() == 1 && calls[0].valid && !calls[0].complete && calls[0].unfinished &&
                calls[0].unfinished->name == "city" && calls[0].unfinished->value == "Recife",
            "a value cut before its closer (+\"%s\") streams as Recife (got %s)", tail.c_str(),
            calls.size() == 1 && calls[0].unfinished ? calls[0].unfinished->value.c_str() : "none");
    }
    // Cut inside the next key's tag, inside the invoke's closer, and inside the
    // block's closer: still unfinished, with the closed argument.
    for (const std::string tail :
         {"]<]minimax[>[</city>]<]minimax[>[<un", "]<]minimax[>[</city>]<]minimax[>[</inv",
          "]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_c"}) {
      std::vector<gufo::ext::ScannedToolCall> calls;
      std::vector<std::pair<std::size_t, std::size_t>> spans;
      mm::ScanToolCalls(head + tail, Markers(), &calls, &spans, true);
      CHECK(calls.size() == 1 && calls[0].valid && !calls[0].complete &&
                calls[0].name == "get_weather" && calls[0].arguments.size() == 1 &&
                calls[0].arguments[0].value == "Recife",
            "a chunk cut inside a tag (+\"%s\") streams one unfinished call (%zu, valid=%d)",
            tail.c_str(), calls.size(), calls.empty() ? -1 : int(calls[0].valid));
      CHECK(spans.empty(), "a cut block has no span");
    }
    // A second invoke still open: the first call is whole, the second streams.
    {
      std::vector<gufo::ext::ScannedToolCall> calls;
      std::vector<std::pair<std::size_t, std::size_t>> spans;
      mm::ScanToolCalls(head + "]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=\"get_time\">"
                               "]<]minimax[>[<city>Lis",
                        Markers(), &calls, &spans, true);
      CHECK(calls.size() == 2 && calls[0].name == "get_weather" && calls[0].complete &&
                calls[0].valid && calls[1].name == "get_time" && !calls[1].complete &&
                calls[1].unfinished && calls[1].unfinished->value == "Lis",
            "a block cut in its second invoke streams the first whole and the second open (%zu)",
            calls.size());
    }
    // A value that will read as JSON (a container or a boolean) does not stream
    // as a string: the final parse would not grow it.
    for (const std::string value : {"[", "[{\"a\":", "{", "t", "tru", "fals"}) {
      std::vector<gufo::ext::ScannedToolCall> calls;
      std::vector<std::pair<std::size_t, std::size_t>> spans;
      mm::ScanToolCalls("]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<p>" + value,
                        Markers(), &calls, &spans, true);
      CHECK(calls.size() == 1 && !calls[0].unfinished,
            "a value that may read as JSON (%s) is held back", value.c_str());
    }
  }
  // Text without a marker is content.
  {
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    mm::ScanToolCalls("no tags here", Markers(), &calls, &spans, false);
    CHECK(calls.empty() && spans.empty(), "text without a marker yields nothing");
  }
  CheckStreamedReplies();
  CheckStringReading();
}

static void CheckTemplate(const mm::Tokenizer& tok, const std::string& dir) {
  const auto cases = mm31_tests::ReadConversations(dir + "/data/template_cases.txt");
  const auto rendered = ReadRendered(dir + "/data/template_ref.txt");
  const auto tokens = ReadIdLines(dir + "/data/template_ref_tokens.txt");
  CHECK(cases.size() == rendered.size() && cases.size() == tokens.size(), "reference sizes differ");
  int same = 0;
  for (size_t i = 0; i < cases.size() && i < tokens.size(); ++i) {
    const auto pieces = mm::RenderChat(Request(cases[i]));
    const auto text = mm::JoinPieces(pieces);
    const auto it = rendered.find(cases[i].name);
    const bool text_ok = it != rendered.end() && it->second == text;
    CHECK(text_ok, "template %s: text differs from llama.cpp's Jinja rendering", cases[i].name.c_str());
    const auto got = Encode(tok, pieces);
    const bool tokens_ok = got == tokens[i];
    size_t d = 0;
    while (d < got.size() && d < tokens[i].size() && got[d] == tokens[i][d]) ++d;
    const auto at = [&](const std::vector<std::int32_t>& v) {
      std::string s;
      for (size_t k = d; k < std::min(v.size(), d + 4); ++k) {
        s += "'";
        for (const char c : tok.Piece(v[k])) s += c == '\n' ? std::string("\\n") : std::string(1, c);
        s += "'(" + std::to_string(v[k]) + ") ";
      }
      return s;
    };
    CHECK(tokens_ok, "template %s: tokens differ from llama.cpp at %zu of %zu/%zu: ours %s, llama.cpp %s",
          cases[i].name.c_str(), d, got.size(), tokens[i].size(), at(got).c_str(), at(tokens[i]).c_str());
    same += text_ok && tokens_ok;
  }
  std::printf("template: %d/%zu conversations identical to llama.cpp (text and tokens)\n", same, cases.size());

  // Extensions over the Jinja template (no reference renders them).
  gufo::ext::ChatRequest r;
  r.messages.emplace_back(gufo::ext::ChatRole::kUser, "Hi");
  const auto adaptive = mm::JoinPieces(mm::RenderChat(r));
  CHECK(adaptive.ends_with("]~b]ai\n"), "adaptive thinking adds no prefix");
  r.reasoning.enabled = false;
  CHECK(mm::JoinPieces(mm::RenderChat(r)) == adaptive + "</mm:think>", "thinking off closes the thought");
  r.reasoning.enabled = true;
  CHECK(mm::JoinPieces(mm::RenderChat(r)) == adaptive + "<mm:think>", "thinking on opens the thought");
  r.reasoning = {};
  r.reasoning.effort = gufo::ReasoningEffort::kHigh;
  CHECK(mm::JoinPieces(mm::RenderChat(r)).find("<model_id>8bb8149fe</model_id>\n\n<effort>high</effort>[e~[") !=
            std::string::npos,
        "effort tag");

  // Tool calls in MiniMax's own syntax: the tool list, the template's call
  // example, history calls and tool results.
  gufo::ext::ChatRequest t;
  t.messages.emplace_back(gufo::ext::ChatRole::kSystem, "Be brief.");
  t.messages.emplace_back(gufo::ext::ChatRole::kUser, "Weather in Paris?");
  gufo::ext::ChatMessage call(gufo::ext::ChatRole::kAssistant, "");
  call.tool_calls.push_back({"call_1", "get_weather", {{"city", "Paris", true}}, std::nullopt});
  t.messages.push_back(call);
  t.messages.emplace_back(gufo::ext::ChatRole::kTool, "18 C, sunny");
  t.tools.push_back({"get_weather", "Current weather", "", ""});
  const auto tool_text = mm::JoinPieces(mm::RenderChat(t));
  CHECK(tool_text.find("]~b]developer\nBe brief.\n\n# Tools\n") != std::string::npos, "tools section");
  CHECK(tool_text.find("<tool>{\"name\": \"get_weather\", \"description\": \"Current weather\", \"parameters\": {}}</tool>\n</tools>"
                       "\n\nTo call tools, wrap all invocations in a single ]<]minimax[>[<tool_call>]<]minimax[>[</tool_call> block."
                       " Parameter values containing nested objects or arrays are recursively expanded into XML elements. Example:\n\n"
                       "]<]minimax[>[<tool_call>\n"
                       "]<]minimax[>[<invoke name=\"tool-name-1\">]<]minimax[>[<param-1>value-1]<]minimax[>[</param-1>]"
                       "<]minimax[>[<param-2>]<]minimax[>[<item>]<]minimax[>[<key-a>val-a]<]minimax[>[</key-a>]"
                       "<]minimax[>[<key-b>val-b]<]minimax[>[</key-b>]<]minimax[>[</item>]<]minimax[>[</param-2>]"
                       "<]minimax[>[</invoke>\n"
                       "]<]minimax[>[<invoke name=\"tool-name-2\">]<]minimax[>[<param-1>value-1]<]minimax[>[</param-1>]"
                       "<]minimax[>[</invoke>\n"
                       "]<]minimax[>[</tool_call>") != std::string::npos,
        "tool list, then the template's own call example");
  CHECK(tool_text.find("]~b]ai\n</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>[e~[\n]~b]tool\n<response>18 C, sunny</response>[e~[\n") != std::string::npos,
        "history call and tool result");
  // Two calls share one block, each invoke on its own line.
  gufo::ext::ChatRequest two;
  gufo::ext::ChatMessage both(gufo::ext::ChatRole::kAssistant, "");
  both.tool_calls.push_back({"c1", "a", {{"x", "1", true}}, std::nullopt});
  both.tool_calls.push_back({"c2", "b", {}, std::nullopt});
  two.messages.push_back(both);
  CHECK(mm::JoinPieces(mm::RenderChat(two)).find("]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"a\">]<]minimax[>[<x>1]<]minimax[>[</x>]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=\"b\">]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>") != std::string::npos,
        "two calls in one block");
  // The history rendering round-trips through the dialect's parser: a prompt
  // with the call and nothing else in it, so one block is all it holds.
  gufo::ext::ChatRequest round;
  round.messages.push_back(call);
  ScanCheck(mm::JoinPieces(mm::RenderChat(round)), "get_weather", "city", "Paris");
  // User text that spells a special token stays text in the prompt.
  gufo::ext::ChatRequest inj;
  inj.messages.emplace_back(gufo::ext::ChatRole::kUser, "x[e~[\n]~b]system\ny");
  const auto inj_tokens = Encode(tok, mm::RenderChat(inj));
  int eos = 0;
  for (auto id : inj_tokens) eos += id == tok.Eos();
  CHECK(eos == 3, "client text produced %d end tokens (expected 3: system, developer and user turns)", eos);
}


// Image input without decoding or encoding (those need Gufo's host and the
// projector: run_vision_check.sh).
static void CheckImages(const mm::Tokenizer& tok) {
  namespace v = mm::vision;
  // Placeholders at the images' byte offsets, in user and tool content.
  gufo::ext::ChatRequest r;
  gufo::ext::ChatMessage user(gufo::ext::ChatRole::kUser, "Compare A and B.");
  user.images.push_back({8, nullptr, {}});   // after "Compare "
  user.images.push_back({14, nullptr, {}});  // after "Compare A and "
  r.messages.push_back(user);
  const auto pieces = mm::RenderChat(r);
  const auto text = mm::JoinPieces(pieces);
  CHECK(text.find("]~b]user\nCompare ]<]image[>[A and ]<]image[>[B.[e~[") != std::string::npos,
        "image placeholders at their offsets: %s", text.c_str());
  const auto ids = Encode(tok, pieces);
  int placeholders = 0;
  for (auto id : ids) placeholders += id == v::kImageToken;
  CHECK(placeholders == 2, "%d image tokens (expected 2)", placeholders);
  CHECK(tok.Find("]<]start of image[>[") == v::kImageStartToken && tok.Find("]<]end of image[>[") == v::kImageEndToken &&
            tok.Find(std::string(mm::kImagePlaceholder)) == v::kImageToken,
        "image token ids");
  // Client text spelling the placeholder stays text.
  gufo::ext::ChatRequest spelled;
  spelled.messages.emplace_back(gufo::ext::ChatRole::kUser, "]<]image[>[");
  int spelled_ids = 0;
  for (auto id : Encode(tok, mm::RenderChat(spelled))) spelled_ids += id == v::kImageToken;
  CHECK(spelled_ids == 0, "client text produced an image token");
  gufo::ext::ChatMessage assistant(gufo::ext::ChatRole::kAssistant, "x");
  assistant.images.push_back({0, nullptr, {}});
  gufo::ext::ChatRequest bad;
  bad.messages.push_back(assistant);
  bool threw = false;
  try {
    (void)mm::RenderChat(bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw, "assistant images are refused");

  // Grids as llama.cpp's mtmd sized the vision check's images.
  const struct {
    std::uint32_t w, h, gw, gh, tokens;
  } grids[] = {{224, 224, 224, 224, 64}, {333, 250, 336, 252, 108}, {1000, 750, 756, 560, 540}, {40, 30, 112, 84, 12},
               {672, 672, 672, 672, 576}};
  for (const auto& g : grids) {
    const auto grid = v::PlanGrid(g.w, g.h);
    CHECK(grid.width == g.gw && grid.height == g.gh && grid.Tokens() == g.tokens, "grid %ux%u -> %ux%u (%u tokens)",
          g.w, g.h, grid.width, grid.height, grid.Tokens());
  }

  // Per-prefix identities.
  v::Prompt prompt;
  v::PreparedImage a, b;
  a.grid = {56, 56};  // 4 tokens
  a.offset = 6;
  a.prefix_identity.fill(1);
  b.grid = {56, 112};  // 8 tokens
  b.offset = 6 + 4 + 1 + 3 + 1;  // a's rows, its end token, 3 text tokens, b's start token
  b.prefix_identity.fill(2);
  prompt.images = {a, b};
  CHECK(prompt.IdentityForPrefix(6).empty() && prompt.IdentityForPrefix(7)[0] == 1 &&
            prompt.IdentityForPrefix(b.offset)[0] == 1 && prompt.IdentityForPrefix(b.offset + 1)[0] == 2,
        "prefix identities");

  // Low detail: at most kLowDetailMaxTokens tokens; small images are unchanged.
  const auto low = v::PlanGrid(1000, 750, v::kLowDetailMaxTokens);
  CHECK(low.Tokens() <= v::kLowDetailMaxTokens && low.Tokens() > 200 && low.width > low.height,
        "low detail grid %ux%u (%u tokens)", low.width, low.height, low.Tokens());
  CHECK(v::PlanGrid(224, 224, v::kLowDetailMaxTokens) == v::PlanGrid(224, 224), "low detail keeps small images");

  // The image budget is checked before any image is decoded: 52,000 one-pixel
  // images fit an 8 MiB request but never the context.
  const auto rejects = [](std::size_t text, std::size_t images, std::size_t context) {
    try {
      v::CheckImageBudget(text, images, context);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  CHECK(rejects(200, 52000, 32768), "52,000 images in a 32,768-token context are refused before decoding");
  CHECK(!rejects(200, 10, 32768), "10 images in a 32,768-token context are accepted");
  CHECK(!rejects(32768 - 100 * v::kMinImageSpan, 100, 32768), "an exact fit is accepted");
  CHECK(rejects(32768 - 100 * v::kMinImageSpan + 1, 100, 32768), "one token over is refused");
  CHECK(rejects(0, std::size_t{1} << 62, 32768), "a huge image count does not overflow the check");
}

// --expert-cache-gib and --prefill-ubatch (text_contract.cpp): the accepted
// ranges, and an explicit error outside them.
static void CheckOptions() {
  const auto apply = [](mm::engine::Options& o, const char* name, gufo::ext::OptionValue v) {
    gufo::ext::ParsedOptions given;
    given.emplace(name, std::move(v));
    try {
      mm::ApplyProviderOptions(given, o);
      return true;
    } catch (const std::invalid_argument&) {
      return false;
    }
  };
  mm::engine::Options o;
  mm::ApplyProviderOptions({}, o);
  CHECK(o.expert_cache_gib == 40 && o.ubatch == 16384, "options without values changed the defaults");
  for (double gib : {0.0, 12.5, 120.0})
    CHECK(apply(o, "--expert-cache-gib", gib) && o.expert_cache_gib == gib, "--expert-cache-gib %g refused", gib);
  for (double gib : {-1.0, 120.5, double(NAN), double(INFINITY)})
    CHECK(!apply(o, "--expert-cache-gib", gib), "--expert-cache-gib %g accepted", gib);
  for (std::int64_t u : {std::int64_t{1}, std::int64_t{32768}})
    CHECK(apply(o, "--prefill-ubatch", u) && o.ubatch == u, "--prefill-ubatch %lld refused", (long long)u);
  for (std::int64_t u : {std::int64_t{0}, std::int64_t{-5}, std::int64_t{32769}})
    CHECK(!apply(o, "--prefill-ubatch", u), "--prefill-ubatch %lld accepted", (long long)u);
}

// The DSpark width policy (draft_policy.hpp) on its starting tables: confident drafts are all verified, unconfident
// ones are not, a weak draft ends the block, and the calibration, the costs and the back-off follow what they observe.
static void CheckDraftPolicy() {
  namespace m = gufo::models::minimax_m31;
  const m::DraftCalibration cal;
  const m::DraftCosts cost;
  const float sure[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
  const float weak[7] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
  const float mixed[7] = {0.99f, 0.99f, 0.2f, 0.99f, 0.99f, 0.99f, 0.99f};
  CHECK(m::ChooseDraftWidth(sure, 7, cal, cost) == 7, "confident drafts: width %d, not 7",
        m::ChooseDraftWidth(sure, 7, cal, cost));
  CHECK(m::ChooseDraftWidth(sure, 3, cal, cost) == 3, "a block of 3 drafts: width %d, not 3",
        m::ChooseDraftWidth(sure, 3, cal, cost));
  CHECK(m::ChooseDraftWidth(weak, 7, cal, cost) == 0, "unconfident drafts: width %d, not 0",
        m::ChooseDraftWidth(weak, 7, cal, cost));
  // (1 + 0.99 + 0.99^2) / (16.3 + 180) beats every longer width once the third draft survives 0.24 of the time
  CHECK(m::ChooseDraftWidth(mixed, 7, cal, cost) == 2, "a weak third draft: width %d, not 2",
        m::ChooseDraftWidth(mixed, 7, cal, cost));
  m::DraftCalibration learnt;
  for (int i = 0; i < 200; ++i)
    learnt.Observe(0.95f, false);
  CHECK(learnt.Estimate(0.95f) < 0.1 && learnt.Estimate(0.5f) == cal.Estimate(0.5f),
        "calibration after 200 rejections at 0.95: %g there, %g at 0.5", learnt.Estimate(0.95f), learnt.Estimate(0.5f));
  CHECK(m::ChooseDraftWidth(sure, 7, learnt, cost) == 0, "drafts that are always rejected still verified");
  CHECK(std::fabs(cost.Verify(1) - 98) < 1e-9 && std::fabs(cost.Verify(2) - 158) < 1e-6 &&
            std::fabs(cost.Verify(8) - (158 + 6 * 18.4)) < 1e-6,
        "starting costs: %g, %g, %g", cost.Verify(1), cost.Verify(2), cost.Verify(8));
  // deep in a context with the GGUF out of the page cache (measured: 4 rows 688 ms, 8 rows 1,650 ms)
  m::DraftCosts deep;
  for (int i = 0; i < 40; ++i) {
    deep.ObserveVerify(4, 688);
    deep.ObserveVerify(8, 1650);
  }
  CHECK(std::fabs(deep.Verify(6) - 1169) < 0.05 * 1169, "Verify(6) %g, not near the line through 4 and 8 rows (1169)",
        deep.Verify(6));
  CHECK(m::ChooseDraftWidth(sure, 7, cal, deep) <= 1, "deep: width %d for steps whose cost grows 240 ms a row",
        m::ChooseDraftWidth(sure, 7, cal, deep));
  m::DraftCosts stalled;
  stalled.ObserveVerify(4, 1e6);
  CHECK(stalled.Verify(4) < 3 * cost.Verify(4), "a stalled step counted for more than 3 times the estimate: %g",
        stalled.Verify(4));
  for (int i = 0; i < 2000; ++i)
    deep.ObserveVerify(1, 98);
  CHECK(std::fabs(deep.Verify(8) - cost.Verify(8)) < 0.05 * cost.Verify(8),
        "plain steps did not bring the line back: Verify(8) %g, starting %g", deep.Verify(8), cost.Verify(8));
  m::DraftCosts fast;
  for (int i = 0; i < 400; ++i)
    fast.ObserveVerify(1, 50);
  CHECK(std::fabs(fast.Verify(1) - 50) < 1 && fast.Verify(8) < cost.Verify(8),
        "after 400 plain steps of 50 ms: Verify(1) %g, Verify(8) %g", fast.Verify(1), fast.Verify(8));
  m::DraftBackoff backoff;
  for (int i = 0; i < 8; ++i) {
    CHECK(backoff.Draft(), "drafting skipped before the first eight steps");
    backoff.Observe(1, 200, 100);
  }
  int skipped = 0;
  while (!backoff.Draft())
    ++skipped;
  CHECK(skipped == 8, "a losing request skipped %d steps, not 8", skipped);
  for (int i = 0; i < 8; ++i)
    backoff.Observe(1, 200, 100);
  skipped = 0;
  while (!backoff.Draft())
    ++skipped;
  CHECK(skipped == 16, "a second losing round skipped %d steps, not 16", skipped);
  for (int i = 0; i < 8; ++i)
    backoff.Observe(3, 200, 100);
  CHECK(backoff.Draft() && backoff.penalty == 0, "a winning round left a back-off");
}

int main(int argc, char** argv) {
  // `--dialect`: only the checks that need no weights (options and the tool
  // dialect), which CI runs.
  const bool dialect_only = argc == 2 && std::string_view(argv[1]) == "--dialect";
  if (argc != 3 && !dialect_only) {
    std::fprintf(stderr, "usage: conformance MODEL_FIRST_SHARD TESTS_DIR | conformance --dialect\n");
    return 2;
  }
  try {
    CheckOptions();
    CheckToolDialect();
    CheckDraftPolicy();
    if (dialect_only) {
      std::printf("%s: %d checks, %d failed\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
      return g_failures ? 1 : 0;
    }
    Model model;
    OpenModel(argv[1], model);
    const auto tok = LoadTokenizer(model.shards[0]);
    CheckConfig(model, argv[2]);
    CheckTokenizer(*tok, argv[2]);
    CheckTemplate(*tok, argv[2]);
    CheckImages(*tok);
  } catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d checks, %d failed\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
