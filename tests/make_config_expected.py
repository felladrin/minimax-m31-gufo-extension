#!/usr/bin/env python3
"""Write data/hf-config-expected.txt from data/hf-config.json, the config.json of the pruned model this extension
serves (https://huggingface.co/primitive-ai/MiniMax-M3.1-Flash-pruned-285B-NVFP4, commit 16b627f408548d35b44cf942593bc90aa3f377ed; it differs from
MiniMaxAI/MiniMax-M3.1-Flash's only in num_local_experts, 84 instead of 128), in the engine's names. The conformance
check compares the GGUF's configuration with it."""
import json, os
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
t = json.load(open(os.path.join(here, "hf-config.json")))["text_config"]
s = t["sparse_attention_config"]
exp = {
    "n_layer": t["num_hidden_layers"], "n_embd": t["hidden_size"], "n_head": t["num_attention_heads"],
    "n_head_kv": t["num_key_value_heads"], "head_dim": t["head_dim"], "n_rot": t["rotary_dim"],
    "n_ff": t["dense_intermediate_size"], "n_ff_exp": t["intermediate_size"], "n_expert": t["num_local_experts"],
    "n_expert_used": t["num_experts_per_tok"], "n_dense_lead": t["moe_layer_freq"].index(1),
    "n_vocab": t["vocab_size"], "n_ctx_train": t["max_position_embeddings"], "rms_eps": t["rms_norm_eps"],
    "rope_base": t["rope_theta"], "w_scale": t["routed_scaling_factor"], "idx_heads": s["sparse_num_index_heads"],
    "idx_dim": s["sparse_index_dim"], "idx_topk": s["sparse_topk_blocks"], "idx_blk": s["sparse_block_size"],
    "idx_local": s["sparse_local_block"], "swiglu_alpha": t["swiglu_alpha"], "swiglu_limit": t["swiglu_limit"],
}
# What the engine assumes and the GGUF does not state.
assert all(x == 1 for x in t["moe_layer_freq"][exp["n_dense_lead"]:])
assert t["n_shared_experts"] == 1 and t["shared_intermediate_size"] == t["intermediate_size"]
assert t["scoring_func"] == "sigmoid" and t["use_routing_bias"] and t["hidden_act"] == "swigluoai"
assert all(x == 1 for x in s["sparse_attention_freq"]) and s["sparse_score_type"] == "max" and s["sparse_init_block"] == 0
assert t["qk_norm_type"] == "per_head" and not t["attention_output_gate"] and not t["tie_word_embeddings"]
open(os.path.join(here, "hf-config-expected.txt"), "w").write("".join(f"{k} {v}\n" for k, v in exp.items()))
