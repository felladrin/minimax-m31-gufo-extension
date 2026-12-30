// MiniMax-M3.1-Flash's DSpark drafter. The math follows llama.cpp 1f48d0c2d (src/models/dflash.cpp,
// src/models/dspark.cpp, common/speculative.cpp) for this checkpoint's variant: plain decoder layers with sliding
// window attention, no Markov context, the target's embeddings and output projection, and the in-graph greedy
// Markov chain with sample_from_anchor.

#include "dspark.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gufo::models::minimax_m31::dspark {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("minimax-m31 dspark: " + m); }

// llama.cpp's LLM_FFN_SWIGLU_OAI_MOE constants (llama-graph.cpp), which its dflash builder uses for
// hidden_activation "swigluoai".
constexpr float kSwigluAlpha = 1.702f;
constexpr float kSwigluLimit = 7.0f;
// Feature rows injected per graph: bounds the F32 copy of the rows the fc projection reads.
constexpr int kInjectChunk = 512;
// Cells past the context window for the block's own keys and values; 256 keeps the attended length a multiple of
// 256, as llama.cpp pads its caches.
constexpr int kBlockCells = 256;

struct Layer {
  ggml_tensor *attn_norm, *wq, *wk, *wv, *wo, *q_norm, *k_norm, *ffn_norm, *gate, *up, *down;
  ggml_tensor *kc, *vc;  // [head_dim, n_head_kv, cells] F16
};

struct Hparams {
  int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
  int block = 0, window = 0, mask = 0, markov = 0;
  float eps = 0, rope_base = 0;
  std::vector<int> targets;
};

ggml_backend_t g_be = nullptr;
Hparams g_hp;
std::vector<Layer> g_layers;
ggml_tensor *g_fc, *g_enc_norm, *g_out_norm, *g_mw1, *g_mw2, *g_conf_w, *g_conf_b, *g_feat;
ggml_context *g_wctx = nullptr, *g_sctx = nullptr;
ggml_backend_buffer_t g_wbuf = nullptr, g_sbuf = nullptr;
ggml_gallocr_t g_alloc = nullptr;
int g_ring = 0, g_cells = 0;  // context cells (the window), and those plus the block cells
std::vector<int> g_cell_pos;  // the position each context cell holds, -1 when empty
engine::Session* g_owner = nullptr;
// The context cells' positions and owner: Invalidate also runs from cache restores.
std::mutex g_mu;
std::size_t g_bytes = 0;
bool g_loaded = false;

// A graph under construction with its host inputs.
struct Graph {
  ggml_context* c = nullptr;
  ggml_cgraph* gf = nullptr;
  std::vector<std::pair<ggml_tensor*, std::vector<char>>> inputs;
  explicit Graph(size_t nodes = 2048) {
    c = ggml_init({ggml_tensor_overhead() * nodes * 2 + ggml_graph_overhead_custom(nodes, false), nullptr, true});
    gf = ggml_new_graph_custom(c, nodes, false);
  }
  ~Graph() { ggml_free(c); }
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  template <class T>
  ggml_tensor* in(ggml_type type, std::vector<int64_t> ne, const std::vector<T>& data) {
    ggml_tensor* t = ggml_new_tensor(c, type, (int)ne.size(), ne.data());
    ggml_set_input(t);
    std::vector<char> b(data.size() * sizeof(T));
    memcpy(b.data(), data.data(), b.size());
    if (b.size() != ggml_nbytes(t)) fail("input size mismatch");
    inputs.push_back({t, std::move(b)});
    return t;
  }
  void expand(ggml_tensor* t) { ggml_build_forward_expand(gf, t); }
};

void compute(Graph& g) {
  if (!ggml_gallocr_alloc_graph(g_alloc, g.gf)) fail("graph allocation failed");
  for (auto& [t, b] : g.inputs) ggml_backend_tensor_set(t, b.data(), 0, b.size());
  if (ggml_backend_graph_compute(g_be, g.gf) != GGML_STATUS_SUCCESS) fail("graph compute failed");
}

ggml_tensor* norm(ggml_context* c, ggml_tensor* x, ggml_tensor* w) {
  return ggml_mul(c, ggml_rms_norm(c, x, g_hp.eps), w);
}

// NEOX rotation of the first n_rot dimensions of each head (llama.cpp's dflash loads rope type NEOX).
ggml_tensor* rope(ggml_context* c, ggml_tensor* x, ggml_tensor* pos) {
  return ggml_rope_ext(c, x, pos, nullptr, g_hp.n_rot, GGML_ROPE_TYPE_NEOX, 0, g_hp.rope_base, 1.0f, 0.0f, 1.0f,
                       32.0f, 1.0f);
}

// The key and value cache of layer l as [head_dim * n_head_kv, cells] rows.
ggml_tensor* rows2d(ggml_context* c, ggml_tensor* t) {
  return ggml_view_2d(c, t, (int64_t)g_hp.head_dim * g_hp.n_head_kv, g_cells, t->nb[2], 0);
}

// Keys (or values) of x for layer L, rotated (keys) or not (values), as [head_dim, n_head_kv, n].
ggml_tensor* project_k(ggml_context* c, const Layer& L, ggml_tensor* x, ggml_tensor* pos, int n) {
  ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, L.wk, x), g_hp.head_dim, g_hp.n_head_kv, n);
  return rope(c, norm(c, k, L.k_norm), pos);
}
ggml_tensor* project_v(ggml_context* c, const Layer& L, ggml_tensor* x, int n) {
  return ggml_reshape_3d(c, ggml_mul_mat(c, L.wv, x), g_hp.head_dim, g_hp.n_head_kv, n);
}

// fc(features) -> RMSNorm * enc.output_norm, then each layer's rotated keys and values written to the cells of
// positions p.. (llama.cpp build_inject_inp and build_inject: the fused row skips the decoder layers).
void build_inject(Graph& g, int row, int p, int n) {
  ggml_context* c = g.c;
  ggml_tensor* f = ggml_view_2d(c, g_feat, g_feat->ne[0], n, g_feat->nb[1], (size_t)row * g_feat->nb[1]);
  ggml_tensor* x = norm(c, ggml_mul_mat(c, g_fc, f), g_enc_norm);
  std::vector<int32_t> pos(n), cell(n);
  for (int i = 0; i < n; ++i) {
    pos[i] = p + i;
    cell[i] = (p + i) % g_ring;
  }
  ggml_tensor* tpos = g.in(GGML_TYPE_I32, {n}, pos);
  ggml_tensor* tcell = g.in(GGML_TYPE_I32, {n}, cell);
  const int64_t rw = (int64_t)g_hp.head_dim * g_hp.n_head_kv;
  for (const Layer& L : g_layers) {
    g.expand(ggml_set_rows(c, rows2d(c, L.kc), ggml_reshape_2d(c, project_k(c, L, x, tpos, n), rw, n), tcell));
    g.expand(ggml_set_rows(c, rows2d(c, L.vc), ggml_reshape_2d(c, project_v(c, L, x, n), rw, n), tcell));
  }
}

struct ProposeOut {
  std::vector<ggml_tensor*> token, confidence;
};

// The block [last, mask x (n - 1)] at positions p..: five non-causal layers that attend to the context cells in the
// window and to the whole block, the target's output projection, then the Markov chain (llama.cpp
// build_dspark_markov_head without Markov context): m_i = markov_w1[prev_i], logits_i = base_i + markov_w2 m_i,
// prev_{i+1} = argmax(logits_i), confidence_i = sigmoid(conf_proj . [hn_i ; m_i] + conf_b), prev_0 = last.
ProposeOut build_propose(Graph& g, int32_t last, int p, int n, const std::vector<float>& mask) {
  ggml_context* c = g.c;
  const Hparams& h = g_hp;
  std::vector<int32_t> toks(n, h.mask), pos(n), cell(n);
  toks[0] = last;
  for (int i = 0; i < n; ++i) {
    pos[i] = p + i;
    cell[i] = g_ring + i;
  }
  ggml_tensor* cur = ggml_get_rows(c, engine::TokenEmbeddings(), g.in(GGML_TYPE_I32, {n}, toks));
  ggml_tensor* tpos = g.in(GGML_TYPE_I32, {n}, pos);
  ggml_tensor* tcell = g.in(GGML_TYPE_I32, {n}, cell);
  ggml_tensor* kq_mask = ggml_cast(c, g.in(GGML_TYPE_F32, {g_cells, n}, mask), GGML_TYPE_F16);
  const int64_t rw = (int64_t)h.head_dim * h.n_head_kv;
  for (const Layer& L : g_layers) {
    ggml_tensor* x = norm(c, cur, L.attn_norm);
    ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, L.wq, x), h.head_dim, h.n_head, n);
    q = rope(c, norm(c, q, L.q_norm), tpos);
    // the block's keys and values go to its own cells first; attention reads the caches through those writes
    ggml_tensor* kw = ggml_set_rows(c, rows2d(c, L.kc), ggml_reshape_2d(c, project_k(c, L, x, tpos, n), rw, n), tcell);
    ggml_tensor* vw = ggml_set_rows(c, rows2d(c, L.vc), ggml_reshape_2d(c, project_v(c, L, x, n), rw, n), tcell);
    ggml_tensor* k = ggml_permute(c, ggml_reshape_3d(c, kw, h.head_dim, h.n_head_kv, g_cells), 0, 2, 1, 3);
    ggml_tensor* v = ggml_permute(c, ggml_reshape_3d(c, vw, h.head_dim, h.n_head_kv, g_cells), 0, 2, 1, 3);
    ggml_tensor* o = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), k, v, kq_mask,
                                         1.0f / sqrtf((float)h.head_dim), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    cur = ggml_add(c, cur, ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, o, (int64_t)h.head_dim * h.n_head, n)));
    ggml_tensor* y = norm(c, cur, L.ffn_norm);
    ggml_tensor* act = ggml_swiglu_oai(c, ggml_mul_mat(c, L.gate, y), ggml_mul_mat(c, L.up, y), kSwigluAlpha,
                                       kSwigluLimit);
    cur = ggml_add(c, cur, ggml_mul_mat(c, L.down, act));
  }
  ggml_tensor* hn = norm(c, cur, g_out_norm);
  ggml_tensor* base = ggml_mul_mat(c, engine::OutputWeights(), hn);  // [vocab, n]
  ProposeOut out;
  ggml_tensor* prev = g.in(GGML_TYPE_I32, {1}, std::vector<int32_t>{last});
  for (int i = 0; i < n; ++i) {
    ggml_tensor* m = ggml_get_rows(c, g_mw1, prev);  // [markov, 1]
    ggml_tensor* col = ggml_view_2d(c, base, base->ne[0], 1, base->nb[1], (size_t)i * base->nb[1]);
    col = ggml_add(c, col, ggml_mul_mat(c, g_mw2, m));
    prev = ggml_argmax(c, col);
    ggml_tensor* hv = ggml_view_2d(c, hn, h.n_embd, 1, hn->nb[1], (size_t)i * hn->nb[1]);
    ggml_tensor* conf = ggml_sigmoid(c, ggml_add(c, ggml_mul_mat(c, g_conf_w, ggml_concat(c, hv, m, 0)), g_conf_b));
    ggml_set_output(prev);
    ggml_set_output(conf);
    g.expand(prev);
    g.expand(conf);
    out.token.push_back(prev);
    out.confidence.push_back(conf);
  }
  return out;
}

int64_t key(gguf_context* g, const char* name) {
  const int64_t i = gguf_find_key(g, name);
  if (i < 0) fail(std::string("missing metadata ") + name);
  return i;
}
int get_int(gguf_context* g, const char* name) {
  const int64_t i = key(g, name);
  switch (gguf_get_kv_type(g, i)) {
    case GGUF_TYPE_UINT32: return (int)gguf_get_val_u32(g, i);
    case GGUF_TYPE_INT32: return gguf_get_val_i32(g, i);
    case GGUF_TYPE_UINT64: return (int)gguf_get_val_u64(g, i);
    default: fail(std::string("metadata ") + name + " is not an integer");
  }
}
float get_float(gguf_context* g, const char* name) {
  const int64_t i = key(g, name);
  if (gguf_get_kv_type(g, i) != GGUF_TYPE_FLOAT32) fail(std::string("metadata ") + name + " is not a float");
  return gguf_get_val_f32(g, i);
}
// An optional bool: `fallback` when absent.
bool get_bool(gguf_context* g, const char* name, bool fallback) {
  const int64_t i = gguf_find_key(g, name);
  if (i < 0) return fallback;
  if (gguf_get_kv_type(g, i) != GGUF_TYPE_BOOL) fail(std::string("metadata ") + name + " is not a bool");
  return gguf_get_val_bool(g, i);
}
std::string get_str(gguf_context* g, const char* name) {
  const int64_t i = key(g, name);
  if (gguf_get_kv_type(g, i) != GGUF_TYPE_STRING) fail(std::string("metadata ") + name + " is not a string");
  return gguf_get_val_str(g, i);
}
std::vector<int> get_ints(gguf_context* g, const char* name) {
  const int64_t i = key(g, name);
  if (gguf_get_kv_type(g, i) != GGUF_TYPE_ARRAY) fail(std::string("metadata ") + name + " is not an array");
  const size_t n = gguf_get_arr_n(g, i);
  const void* d = gguf_get_arr_data(g, i);
  std::vector<int> v(n);
  switch (gguf_get_arr_type(g, i)) {
    case GGUF_TYPE_INT32: for (size_t j = 0; j < n; ++j) v[j] = ((const int32_t*)d)[j]; break;
    case GGUF_TYPE_UINT32: for (size_t j = 0; j < n; ++j) v[j] = (int)((const uint32_t*)d)[j]; break;
    default: fail(std::string("metadata ") + name + " is not an integer array");
  }
  return v;
}

ggml_tensor* tensor(ggml_context* meta, const std::string& name, std::vector<int64_t> ne) {
  ggml_tensor* t = ggml_get_tensor(meta, name.c_str());
  if (!t) fail("missing tensor " + name);
  for (int d = 0; d < GGML_MAX_DIMS; ++d)
    if (t->ne[d] != (d < (int)ne.size() ? ne[d] : 1)) fail("tensor " + name + " has an unexpected shape");
  return t;
}

void pread_all(int fd, char* dst, size_t n, uint64_t off) {
  while (n) {
    const ssize_t r = pread(fd, dst, n, (off_t)off);
    if (r <= 0) fail("short read");
    dst += r;
    n -= (size_t)r;
    off += (uint64_t)r;
  }
}

}  // namespace

void Load(const std::string& path) {
  if (g_loaded) fail("the drafter is already loaded in this process");
  if (!engine::Loaded()) fail("load the engine before the drafter");
  const engine::Info& ti = engine::GetInfo();
  g_be = engine::Backend();
  ggml_context* meta = nullptr;
  gguf_context* g = gguf_init_from_file(path.c_str(), {true, &meta});
  if (!g) fail("cannot read " + path);
  struct Free {
    gguf_context* g;
    ~Free() { gguf_free(g); }
  } free_gguf{g};
  g_wctx = meta;
  if (get_str(g, "general.architecture") != "dflash")
    fail(path + " is not a DSpark drafter (general.architecture is not dflash)");
  Hparams& h = g_hp;
  h.n_layer = get_int(g, "dflash.block_count");
  h.n_embd = get_int(g, "dflash.embedding_length");
  h.n_ff = get_int(g, "dflash.feed_forward_length");
  h.n_head = get_int(g, "dflash.attention.head_count");
  h.n_head_kv = get_int(g, "dflash.attention.head_count_kv");
  h.head_dim = get_int(g, "dflash.attention.key_length");
  h.eps = get_float(g, "dflash.attention.layer_norm_rms_epsilon");
  h.rope_base = get_float(g, "dflash.rope.freq_base");
  h.n_rot = get_int(g, "dflash.rope.dimension_count");
  h.block = get_int(g, "dflash.block_size");
  h.window = get_int(g, "dflash.attention.sliding_window");
  h.targets = get_ints(g, "dflash.target_layers");
  h.mask = get_int(g, "tokenizer.ggml.mask_token_id");
  // The variant this module implements; the others (llama.cpp's DFlash, causal or Markov-context DSpark, hyper
  // connections, latent attention) carry other keys or tensors.
  if (!get_bool(g, "dflash.sample_from_anchor", false) || !get_bool(g, "dflash.has_confidence_head", false) ||
      get_bool(g, "dflash.has_markov_context", false) || get_bool(g, "dflash.attention.causal", false) ||
      get_str(g, "dflash.hidden_activation") != "swigluoai")
    fail("unsupported DSpark variant: needs sample_from_anchor, a confidence head, no Markov context, "
         "non-causal attention and swigluoai");
  if (get_int(g, "dflash.attention.value_length") != h.head_dim) fail("key and value head sizes differ");
  if (gguf_find_key(g, "dflash.rope.scaling.type") >= 0) fail("RoPE scaling is not supported");
  {
    const int64_t i = key(g, "dflash.attention.sliding_window_pattern");
    const size_t n = gguf_get_arr_n(g, i);
    const int8_t* d = (const int8_t*)gguf_get_arr_data(g, i);
    if (gguf_get_arr_type(g, i) != GGUF_TYPE_BOOL || (int)n != h.n_layer || std::count(d, d + n, 0) != 0)
      fail("every drafter layer must use the sliding window");
  }
  if (gguf_get_n_tensors(g) != 7 + 11 * (int64_t)h.n_layer)
    fail("unsupported DSpark variant: unexpected tensors (expected 7 + 11 per layer)");
  // against the target
  const int nt = (int)h.targets.size();
  if (h.n_embd != ti.n_embd) fail("drafter width differs from the target's");
  if (nt < 1 || h.targets.back() > ti.layers || !std::is_sorted(h.targets.begin(), h.targets.end()) ||
      h.targets.front() < 0)
    fail("target layers out of range or unordered");
  if (h.mask < 0 || h.mask >= ti.vocab) fail("mask token outside the target's vocabulary");
  if (h.block < 1 || h.window < 1 || h.n_rot > h.head_dim || h.n_head % h.n_head_kv != 0) fail("invalid drafter shape");
  const ggml_tensor* mw1 = ggml_get_tensor(meta, "markov_w1.weight");
  if (!mw1) fail("missing tensor markov_w1.weight");
  h.markov = (int)mw1->ne[0];
  const int64_t E = h.n_embd, V = ti.vocab, hd = h.head_dim;
  g_fc = tensor(meta, "fc.weight", {E * nt, E});
  g_enc_norm = tensor(meta, "enc.output_norm.weight", {E});
  g_out_norm = tensor(meta, "output_norm.weight", {E});
  g_mw1 = tensor(meta, "markov_w1.weight", {h.markov, V});
  g_mw2 = tensor(meta, "markov_w2.weight", {h.markov, V});
  g_conf_w = tensor(meta, "conf_proj.weight", {E + h.markov, 1});
  g_conf_b = tensor(meta, "conf_proj.bias", {1});
  g_layers.resize(h.n_layer);
  for (int l = 0; l < h.n_layer; ++l) {
    Layer& L = g_layers[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    L.attn_norm = tensor(meta, p + "attn_norm.weight", {E});
    L.wq = tensor(meta, p + "attn_q.weight", {E, hd * h.n_head});
    L.wk = tensor(meta, p + "attn_k.weight", {E, hd * h.n_head_kv});
    L.wv = tensor(meta, p + "attn_v.weight", {E, hd * h.n_head_kv});
    L.wo = tensor(meta, p + "attn_output.weight", {hd * h.n_head, E});
    L.q_norm = tensor(meta, p + "attn_q_norm.weight", {hd});
    L.k_norm = tensor(meta, p + "attn_k_norm.weight", {hd});
    L.ffn_norm = tensor(meta, p + "ffn_norm.weight", {E});
    L.gate = tensor(meta, p + "ffn_gate.weight", {E, h.n_ff});
    L.up = tensor(meta, p + "ffn_up.weight", {E, h.n_ff});
    L.down = tensor(meta, p + "ffn_down.weight", {h.n_ff, E});
  }
  // weights
  g_wbuf = ggml_backend_alloc_ctx_tensors(meta, g_be);
  if (!g_wbuf) fail("cannot allocate the drafter's weights");
  {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + path);
    std::vector<char> tmp(64ull << 20);
    const size_t data = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
      ggml_tensor* t = ggml_get_tensor(meta, gguf_get_tensor_name(g, i));
      const size_t bytes = ggml_nbytes(t), off = data + gguf_get_tensor_offset(g, i);
      for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(tmp.size(), bytes - done);
        pread_all(fd, tmp.data(), n, off + done);
        ggml_backend_tensor_set(t, tmp.data(), done, n);
        done += n;
      }
    }
    close(fd);
  }
  // context cells and captured features
  g_ring = h.window;
  g_cells = h.window + kBlockCells;
  if (h.block > kBlockCells) fail("block larger than its cells");
  g_sctx = ggml_init({ggml_tensor_overhead() * (size_t)(2 * h.n_layer + 4), nullptr, true});
  for (Layer& L : g_layers) {
    L.kc = ggml_new_tensor_3d(g_sctx, GGML_TYPE_F16, hd, h.n_head_kv, g_cells);
    L.vc = ggml_new_tensor_3d(g_sctx, GGML_TYPE_F16, hd, h.n_head_kv, g_cells);
  }
  g_feat = ggml_new_tensor_2d(g_sctx, GGML_TYPE_F32, E * nt, h.window);
  g_sbuf = ggml_backend_alloc_ctx_tensors(g_sctx, g_be);
  if (!g_sbuf) fail("cannot allocate the drafter's context cells");
  // masked cells still enter the attention sums times zero: no garbage in them
  ggml_backend_buffer_clear(g_sbuf, 0);
  g_cell_pos.assign(g_ring, -1);
  // the compute buffer at its peak: the largest injection and the largest block
  g_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_be));
  {
    Graph gi;
    build_inject(gi, 0, 0, std::min(kInjectChunk, h.window));
    if (!ggml_gallocr_reserve(g_alloc, gi.gf)) fail("cannot allocate the drafter's compute buffer");
    Graph gp;
    (void)build_propose(gp, 0, 0, h.block, std::vector<float>((size_t)g_cells * h.block, 0.0f));
    if (!ggml_gallocr_reserve(g_alloc, gp.gf)) fail("cannot allocate the drafter's compute buffer");
  }
  g_bytes = ggml_backend_buffer_get_size(g_wbuf) + ggml_backend_buffer_get_size(g_sbuf) +
            ggml_gallocr_get_buffer_size(g_alloc, 0);
  engine::SetFeatureCapture({.feat = g_feat, .layers = h.targets, .max_rows = h.window});
  g_loaded = true;
  fprintf(stderr, "minimax-m31: DSpark drafter loaded (%d layers, block %d, window %d, %.2f GiB)\n", h.n_layer,
          h.block, h.window, g_bytes / 1073741824.0);
}

bool Loaded() { return g_loaded; }
std::size_t DeviceBytes() { return g_bytes; }
int BlockSize() { return g_hp.block; }

void Invalidate(engine::Session* session, int first) {
  if (!g_loaded) return;
  const std::lock_guard lock(g_mu);
  if (session != g_owner || first <= 0) {
    std::fill(g_cell_pos.begin(), g_cell_pos.end(), -1);
    g_owner = session;
    return;
  }
  for (int& p : g_cell_pos)
    if (p >= first) p = -1;
}

void Inject(engine::Session* session, int p, int row, int count) {
  if (!g_loaded) fail("the drafter is not loaded");
  if (row < 0 || count < 0 || row + count > engine::CapturedRows() || p < 0) fail("injected rows outside the capture");
  const std::lock_guard lock(g_mu);
  if (session != g_owner) {
    std::fill(g_cell_pos.begin(), g_cell_pos.end(), -1);
    g_owner = session;
  }
  // only the last window of positions can be attended to
  if (count > g_ring) {
    row += count - g_ring;
    p += count - g_ring;
    count = g_ring;
  }
  for (int done = 0; done < count;) {
    const int n = std::min(kInjectChunk, count - done);
    Graph g;
    build_inject(g, row + done, p + done, n);
    compute(g);
    for (int i = 0; i < n; ++i) g_cell_pos[(p + done + i) % g_ring] = p + done + i;
    done += n;
  }
}

Proposal Propose(engine::Session* session, std::int32_t last, int p, int n) {
  if (!g_loaded) fail("the drafter is not loaded");
  if (n < 1 || n > g_hp.block || p < 0) fail("block size out of range");
  const std::lock_guard lock(g_mu);
  if (session != g_owner) {
    std::fill(g_cell_pos.begin(), g_cell_pos.end(), -1);
    g_owner = session;
  }
  // query p + i sees the context cells of positions before p within its window, and the whole block
  std::vector<float> mask((size_t)g_cells * n, -INFINITY);
  for (int i = 0; i < n; ++i) {
    float* m = mask.data() + (size_t)i * g_cells;
    for (int c = 0; c < g_ring; ++c) {
      const int cp = g_cell_pos[c];
      if (cp >= 0 && cp < p && p + i - cp < g_hp.window) m[c] = 0.0f;
    }
    for (int j = 0; j < n; ++j) m[g_ring + j] = 0.0f;
  }
  Graph g;
  const ProposeOut out = build_propose(g, last, p, n, mask);
  compute(g);
  Proposal r;
  for (int i = 0; i < n; ++i) {
    int32_t t = 0;
    float cf = 0;
    ggml_backend_tensor_get(out.token[i], &t, 0, sizeof t);
    ggml_backend_tensor_get(out.confidence[i], &cf, 0, sizeof cf);
    r.tokens.push_back(t);
    r.confidence.push_back(cf);
  }
  return r;
}

}  // namespace gufo::models::minimax_m31::dspark
