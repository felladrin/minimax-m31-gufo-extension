#include "config.hpp"

#include <algorithm>

namespace gufo::models::minimax_m31 {

std::optional<Config> ReadConfig(const MetadataSource& m, std::string* error) {
  std::string missing;
  const auto fail = [&](std::string message) -> std::optional<Config> {
    if (error)
      *error = std::move(message);
    return std::nullopt;
  };
  if (m.string("general.architecture").value_or("") != "minimax-m3")
    return fail("architecture is not minimax-m3");
  const std::string p = "minimax-m3.";
  const auto u32 = [&](const char* key, int& out) {
    const auto v = m.u32(p + key);
    if (!v || *v == 0 || *v > 1u << 30)
      missing += missing.empty() ? key : std::string(", ") + key;
    else
      out = static_cast<int>(*v);
  };
  const auto f32 = [&](const char* key, float& out) {
    const auto v = m.f32(p + key);
    if (!v || !(*v > 0))
      missing += missing.empty() ? key : std::string(", ") + key;
    else
      out = *v;
  };
  Config c;
  u32("block_count", c.n_layer);
  u32("embedding_length", c.n_embd);
  u32("attention.head_count", c.n_head);
  u32("attention.head_count_kv", c.n_head_kv);
  u32("attention.key_length", c.head_dim);
  u32("rope.dimension_count", c.n_rot);
  u32("feed_forward_length", c.n_ff);
  u32("expert_feed_forward_length", c.n_ff_exp);
  u32("expert_count", c.n_expert);
  u32("expert_used_count", c.n_expert_used);
  u32("leading_dense_block_count", c.n_dense_lead);
  u32("context_length", c.n_ctx_train);
  u32("attention.indexer.head_count", c.idx_heads);
  u32("attention.indexer.key_length", c.idx_dim);
  u32("attention.indexer.top_k", c.idx_topk);
  u32("attention.indexer.block_size", c.idx_blk);
  u32("attention.indexer.local_blocks", c.idx_local);
  f32("attention.layer_norm_rms_epsilon", c.rms_eps);
  f32("rope.freq_base", c.rope_base);
  f32("expert_weights_scale", c.w_scale);
  if (!missing.empty())
    return fail("missing or invalid minimax-m3 metadata: " + missing);
  if (m.u32(p + "expert_gating_func").value_or(0) != 2)
    return fail("expert gating is not sigmoid (expert_gating_func 2)");
  if (!m.boolean(p + "expert_weights_norm").value_or(false))
    return fail("expert weights are not normalized");
  if (m.u32(p + "expert_shared_count").value_or(0) != 1)
    return fail("expected one shared expert");
  if (m.u32(p + "attention.value_length").value_or(0) !=
      static_cast<std::uint32_t>(c.head_dim))
    return fail("value length differs from key length");
  if (c.n_head % c.n_head_kv != 0 || c.n_rot > c.head_dim ||
      c.n_dense_lead >= c.n_layer || c.n_expert_used > c.n_expert ||
      c.idx_heads != c.n_head_kv || c.idx_blk % 128 != 0)
    return fail("inconsistent minimax-m3 dimensions");
  const auto types = m.bools(p + "attention.indexer.types");
  if (!types.empty() &&
      (types.size() != static_cast<std::size_t>(c.n_layer) ||
       !std::ranges::all_of(types, [](bool b) { return b; })))
    return fail("the indexer does not cover every layer (MiniMax-M3, not M3.1)");
  for (int l = 0; l < c.n_layer; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".indexer.";
    if (m.tensor(b + "q_proj.weight").empty() ||
        m.tensor(b + "k_proj.weight").empty())
      return fail("layer " + std::to_string(l) +
                  " has no indexer (only MiniMax-M3.1 layouts are supported)");
  }
  const auto embd = m.tensor("token_embd.weight");
  if (embd.size() < 2 || embd[0] != static_cast<std::uint64_t>(c.n_embd) ||
      m.tensor("output.weight").empty())
    return fail("missing or mismatched token embeddings or output");
  c.n_vocab = static_cast<int>(embd[1]);
  const auto eos = m.u32("tokenizer.ggml.eos_token_id");
  if (!eos || !ValidEos(*eos, static_cast<std::uint64_t>(c.n_vocab)))
    return fail("missing or invalid EOS token");
  c.eos = static_cast<int>(*eos);
  return c;
}

}  // namespace gufo::models::minimax_m31
