#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::minimax_m31 {

// The probe (ReadConfig) and the tokenizer accept the same end-of-sequence ids:
// inside the vocabulary and not 0, which a converter writes when it has none
// (MiniMax-M3.1's is 200020).
constexpr bool ValidEos(std::uint64_t id, std::uint64_t vocab_size) {
  return id > 0 && id < vocab_size;
}

// GGUF metadata and tensor lookups, so the probe (Gufo's GGUF reader), the
// engine (ggml's) and CPU tests read the configuration the same way.
struct MetadataSource {
  std::function<std::optional<std::string>(std::string_view)> string;
  std::function<std::optional<std::uint32_t>(std::string_view)> u32;
  std::function<std::optional<float>(std::string_view)> f32;
  std::function<std::optional<bool>(std::string_view)> boolean;
  // Bool array; empty when missing.
  std::function<std::vector<bool>(std::string_view)> bools;
  // Dimensions of a tensor; empty when missing.
  std::function<std::vector<std::uint64_t>(std::string_view)> tensor;
};

// MiniMax-M3.1's text configuration as the engine needs it. Constants the GGUF
// does not carry are fixed by the model (Hugging Face config.json of
// MiniMaxAI/MiniMax-M3.1-Flash: swiglu_alpha, swiglu_limit). The engine also
// assumes sparse_init_block 0 (no always-attended leading blocks), which
// tests/make_config_expected.py asserts.
struct Config {
  int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0,
      n_rot = 0;
  int n_ff = 0, n_ff_exp = 0, n_expert = 0, n_expert_used = 0,
      n_dense_lead = 0;
  int n_vocab = 0, n_ctx_train = 0;
  float rms_eps = 0, rope_base = 0, w_scale = 0;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0, idx_blk = 0, idx_local = 0;
  int eos = 0;
  static constexpr float kSwigluAlpha = 1.702f;
  static constexpr float kSwigluLimit = 7.0f;
};

// Reads and checks the configuration: architecture `minimax-m3`, sigmoid
// routing with normalized weights and one shared expert, and the sparse
// attention indexer in every layer (M3.1; `indexer.types`, when present, must
// select every layer). Returns nullopt with `error` set otherwise.
std::optional<Config> ReadConfig(const MetadataSource& source,
                                 std::string* error);

}  // namespace gufo::models::minimax_m31
