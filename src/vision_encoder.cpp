#include "vision_encoder.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "vision.hpp"

namespace gufo::models::minimax_m31::vision {
namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error("mmproj: " + message); }

struct GgufDeleter {
  void operator()(gguf_context* g) const { gguf_free(g); }
};

int64_t Key(const gguf_context* g, const char* key, gguf_type type, bool required = true) {
  const int64_t id = gguf_find_key(g, key);
  if (id < 0) {
    if (required) Fail(std::string("missing ") + key);
    return id;
  }
  if (gguf_get_kv_type(g, id) != type) Fail(std::string(key) + " has the wrong type");
  return id;
}

std::uint32_t U32(const gguf_context* g, const char* key) {
  return gguf_get_val_u32(g, Key(g, key, GGUF_TYPE_UINT32));
}

// Checks a weight's shape and type before anything is allocated, so a wrong
// file fails with its tensor's name instead of a ggml assertion in a graph.
void Expect(const ggml_tensor* t, std::initializer_list<int64_t> ne, bool matrix) {
  int d = 0;
  for (const int64_t n : ne) {
    if (t->ne[d] != n)
      Fail(std::string(t->name) + " has dimension " + std::to_string(d) + " = " + std::to_string(t->ne[d]) +
           ", expected " + std::to_string(n));
    ++d;
  }
  for (; d < GGML_MAX_DIMS; ++d)
    if (t->ne[d] != 1) Fail(std::string(t->name) + " has too many dimensions");
  const bool ok = t->type == GGML_TYPE_F32 || (matrix && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16));
  if (!ok) Fail(std::string(t->name) + " has type " + ggml_type_name(t->type) + (matrix ? ", expected F32, F16 or BF16" : ", expected F32"));
}

std::array<float, 3> Triple(const gguf_context* g, const char* key) {
  const int64_t id = gguf_find_key(g, key);
  if (id < 0 || gguf_get_arr_n(g, id) != 3 || gguf_get_arr_type(g, id) != GGUF_TYPE_FLOAT32)
    Fail(std::string("missing or malformed ") + key);
  std::array<float, 3> v{};
  std::memcpy(v.data(), gguf_get_arr_data(g, id), sizeof(v));
  return v;
}

ggml_tensor* Norm(ggml_context* c, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
  return ggml_add(c, ggml_mul(c, ggml_norm(c, x, eps), w), b);
}

ggml_tensor* Linear(ggml_context* c, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
  return ggml_add(c, ggml_mul_mat(c, w, x), b);
}

// The time, height and width axes each rotate `axd` dimensions (NEOX pairs);
// time is always 0 for images, so its part and the padding stay unrotated.
ggml_tensor* Rope2d(ggml_context* c, ggml_tensor* x, ggml_tensor* pos_h, ggml_tensor* pos_w) {
  const int dh = static_cast<int>(x->ne[0]);
  const int axd = 2 * ((2 * (dh / 2) / 3) / 2);
  constexpr float theta = 10000.0f;  // vision_config.rope_theta
  x = ggml_rope_ext(c, x, pos_h, nullptr, axd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  x = ggml_rope_set_offset(x, axd);
  x = ggml_rope_ext(c, x, pos_w, nullptr, axd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
  return ggml_rope_set_offset(x, 2 * axd);
}

}  // namespace

Encoder::Encoder(const std::string& path, ggml_backend* backend, bool flash_attention)
    : backend_(backend), flash_(flash_attention) {
  if (!backend_) Fail("no backend");
  std::unique_ptr<gguf_context, GgufDeleter> g(gguf_init_from_file(path.c_str(), {true, &meta_}));
  if (!g) Fail("cannot read " + path);
  const int64_t type_id = Key(g.get(), "clip.projector_type", GGUF_TYPE_STRING);
  if (std::string(gguf_get_val_str(g.get(), type_id)) != "minimax_m3")
    Fail("not a MiniMax-M3 projector (clip.projector_type must be minimax_m3)");
  n_embd_ = static_cast<int>(U32(g.get(), "clip.vision.embedding_length"));
  n_head_ = static_cast<int>(U32(g.get(), "clip.vision.attention.head_count"));
  n_layer_ = static_cast<int>(U32(g.get(), "clip.vision.block_count"));
  n_ff_ = static_cast<int>(U32(g.get(), "clip.vision.feed_forward_length"));
  if (U32(g.get(), "clip.vision.patch_size") != kPatch) Fail("patch size is not 14");
  if (const int64_t id = Key(g.get(), "clip.vision.spatial_merge_size", GGUF_TYPE_UINT32, false);
      id >= 0 && gguf_get_val_u32(g.get(), id) != kMerge)
    Fail("spatial merge size is not 2");
  if (const int64_t id = Key(g.get(), "clip.vision.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, false); id >= 0)
    eps_ = gguf_get_val_f32(g.get(), id);
  mean_ = Triple(g.get(), "clip.vision.image_mean");
  std_ = Triple(g.get(), "clip.vision.image_std");
  if (n_embd_ <= 0 || n_layer_ <= 0 || n_ff_ <= 0 || n_head_ <= 0 || n_embd_ % n_head_ != 0 ||
      (n_embd_ / n_head_) % 2 != 0)
    Fail("bad width, depth or head count");

  // Weight tensors in their own context, allocated on the backend, then read
  // from the file.
  const int64_t n = gguf_get_n_tensors(g.get());
  weights_ = ggml_init({static_cast<size_t>(n + 1) * ggml_tensor_overhead(), nullptr, true});
  for (int64_t i = 0; i < n; ++i) {
    ggml_tensor* src = ggml_get_tensor(meta_, gguf_get_tensor_name(g.get(), i));
    ggml_tensor* dst = ggml_dup_tensor(weights_, src);
    ggml_set_name(dst, src->name);
  }
  patch0_ = Get("v.patch_embd.weight");
  patch1_ = Get("v.patch_embd.weight.1");
  pre_ln_w_ = Get("v.pre_ln.weight");
  pre_ln_b_ = Get("v.pre_ln.bias");
  for (int l = 0; l < n_layer_; ++l) {
    const auto b = "v.blk." + std::to_string(l) + ".";
    layers_.push_back({Get(b + "ln1.weight"), Get(b + "ln1.bias"), Get(b + "attn_q.weight"), Get(b + "attn_q.bias"),
                       Get(b + "attn_k.weight"), Get(b + "attn_k.bias"), Get(b + "attn_v.weight"),
                       Get(b + "attn_v.bias"), Get(b + "attn_out.weight"), Get(b + "attn_out.bias"),
                       Get(b + "ln2.weight"), Get(b + "ln2.bias"), Get(b + "ffn_up.weight"), Get(b + "ffn_up.bias"),
                       Get(b + "ffn_down.weight"), Get(b + "ffn_down.bias")});
  }
  mm1_w_ = Get("mm.1.weight");
  mm1_b_ = Get("mm.1.bias");
  mm2_w_ = Get("mm.2.weight");
  mm2_b_ = Get("mm.2.bias");
  fc1_w_ = Get("mm.merger.fc1.weight");
  fc1_b_ = Get("mm.merger.fc1.bias");
  fc2_w_ = Get("mm.merger.fc2.weight");
  fc2_b_ = Get("mm.merger.fc2.bias");
  proj_dim_ = static_cast<int>(fc2_b_->ne[0]);
  const int64_t E = n_embd_, F = n_ff_, P = mm2_w_->ne[1], D = proj_dim_, k = kPatch;
  Expect(patch0_, {k, k, 3, E}, true);
  Expect(patch1_, {k, k, 3, E}, true);
  Expect(pre_ln_w_, {E}, false);
  Expect(pre_ln_b_, {E}, false);
  for (const Layer& L : layers_) {
    for (ggml_tensor* t : {L.ln1_w, L.ln1_b, L.ln2_w, L.ln2_b, L.q_b, L.k_b, L.v_b, L.o_b, L.down_b}) Expect(t, {E}, false);
    for (ggml_tensor* t : {L.q_w, L.k_w, L.v_w, L.o_w}) Expect(t, {E, E}, true);
    Expect(L.up_w, {E, F}, true);
    Expect(L.up_b, {F}, false);
    Expect(L.down_w, {F, E}, true);
  }
  Expect(mm1_w_, {E, P}, true);
  Expect(mm1_b_, {P}, false);
  Expect(mm2_w_, {P, P}, true);
  Expect(mm2_b_, {P}, false);
  Expect(fc1_w_, {P * kMerge * kMerge, D}, true);
  Expect(fc1_b_, {D}, false);
  Expect(fc2_w_, {D, D}, true);
  Expect(fc2_b_, {D}, false);
  buffer_ = ggml_backend_alloc_ctx_tensors(weights_, backend_);
  if (!buffer_) Fail("cannot allocate the weights on the backend");
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  weight_bytes_ = ggml_backend_buffer_get_size(buffer_);
  {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) Fail("cannot open " + path);
    std::vector<char> data;
    const size_t base = gguf_get_data_offset(g.get());
    for (int64_t i = 0; i < n; ++i) {
      ggml_tensor* t = ggml_get_tensor(weights_, gguf_get_tensor_name(g.get(), i));
      data.resize(ggml_nbytes(t));
      if (fseeko(f, static_cast<off_t>(base + gguf_get_tensor_offset(g.get(), i)), SEEK_SET) != 0 ||
          std::fread(data.data(), 1, data.size(), f) != data.size()) {
        std::fclose(f);
        Fail(std::string("short read of ") + t->name);
      }
      ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    std::fclose(f);
  }

  alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
}

Encoder::~Encoder() {
  if (alloc_) ggml_gallocr_free(alloc_);
  if (buffer_) ggml_backend_buffer_free(buffer_);
  if (weights_) ggml_free(weights_);
  if (meta_) ggml_free(meta_);
}

void Encoder::Warmup() {
  const std::uint32_t side = kFactor * 24;  // 24 x 24 = kMaxTokens
  (void)Encode(core::Image{side, side, std::vector<std::uint8_t>(std::size_t{side} * side * 3, 0)});
}

std::size_t Encoder::ComputeBytes() const { return ggml_gallocr_get_buffer_size(alloc_, 0); }

ggml_tensor* Encoder::Get(const std::string& name) const {
  ggml_tensor* t = ggml_get_tensor(weights_, name.c_str());
  if (!t) Fail("missing tensor " + name);
  return t;
}

std::vector<float> Encoder::Encode(const core::Image& pixels) {
  const int nx = static_cast<int>(pixels.width), ny = static_cast<int>(pixels.height);
  if (nx <= 0 || ny <= 0 || nx % kFactor || ny % kFactor) Fail("image size is not a multiple of 28");
  const int px = nx / kPatch, py = ny / kPatch, n_pos = px * py, merge = kMerge;
  const int d_head = n_embd_ / n_head_;
  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

  constexpr size_t kNodes = 8192;
  ggml_context* c = ggml_init({ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false), nullptr, true});
  struct Free {
    ggml_context* c;
    ~Free() { ggml_free(c); }
  } free_ctx{c};
  ggml_cgraph* gf = ggml_new_graph_custom(c, kNodes, false);

  ggml_tensor* inp_raw = ggml_new_tensor_4d(c, GGML_TYPE_F32, nx, ny, 3, 1);
  ggml_set_input(inp_raw);
  ggml_tensor* pos_h = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pos);
  ggml_set_input(pos_h);
  ggml_tensor* pos_w = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_pos);
  ggml_set_input(pos_w);

  // Patch embedding: the Conv3d of temporal size 2 on a still image, as two
  // Conv2d over the same frame.
  ggml_tensor* x = ggml_add(c, ggml_conv_2d(c, patch0_, inp_raw, kPatch, kPatch, 0, 0, 1, 1),
                            ggml_conv_2d(c, patch1_, inp_raw, kPatch, kPatch, 0, 0, 1, 1));
  // Patches in 2x2 merge-block order.
  x = ggml_permute(c, x, 1, 2, 0, 3);
  x = ggml_cont_4d(c, x, n_embd_ * merge, px / merge, py, 1);
  x = ggml_reshape_4d(c, x, n_embd_ * merge, px / merge, merge, py / merge);
  x = ggml_permute(c, x, 0, 2, 1, 3);
  x = ggml_cont_2d(c, x, n_embd_, n_pos);

  x = Norm(c, x, pre_ln_w_, pre_ln_b_, eps_);
  for (const Layer& L : layers_) {
    ggml_tensor* cur = Norm(c, x, L.ln1_w, L.ln1_b, eps_);
    ggml_tensor* q = ggml_reshape_4d(c, Linear(c, cur, L.q_w, L.q_b), d_head, n_head_, n_pos, 1);
    ggml_tensor* k = ggml_reshape_4d(c, Linear(c, cur, L.k_w, L.k_b), d_head, n_head_, n_pos, 1);
    ggml_tensor* v = ggml_reshape_4d(c, Linear(c, cur, L.v_w, L.v_b), d_head, n_head_, n_pos, 1);
    q = Rope2d(c, q, pos_h, pos_w);
    k = Rope2d(c, k, pos_h, pos_w);
    q = ggml_permute(c, q, 0, 2, 1, 3);
    k = ggml_permute(c, k, 0, 2, 1, 3);
    if (flash_) {
      v = ggml_permute(c, v, 0, 2, 1, 3);
      k = ggml_cast(c, k, GGML_TYPE_F16);
      v = ggml_cast(c, v, GGML_TYPE_F16);
      cur = ggml_flash_attn_ext(c, q, k, v, nullptr, kq_scale, 0.0f, 0.0f);
      (void)ggml_prec_set_acc(cur, GGML_PREC_F32);
      cur = ggml_reshape_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    } else {
      v = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
      ggml_tensor* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, k, q), nullptr, kq_scale, 0.0f);
      cur = ggml_permute(c, ggml_mul_mat(c, v, kq), 0, 2, 1, 3);
      cur = ggml_cont_2d(c, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    }
    x = ggml_add(c, Linear(c, cur, L.o_w, L.o_b), x);
    cur = Norm(c, x, L.ln2_w, L.ln2_b, eps_);
    cur = Linear(c, ggml_gelu_erf(c, Linear(c, cur, L.up_w, L.up_b)), L.down_w, L.down_b);
    x = ggml_add(c, x, cur);
  }
  // Per-patch MLP, then the 2x2 merger over four consecutive patches.
  ggml_tensor* e = Linear(c, ggml_gelu_erf(c, Linear(c, x, mm1_w_, mm1_b_)), mm2_w_, mm2_b_);
  e = ggml_reshape_2d(c, e, e->ne[0] * merge * merge, n_pos / (merge * merge));
  e = Linear(c, ggml_gelu_erf(c, Linear(c, e, fc1_w_, fc1_b_)), fc2_w_, fc2_b_);
  ggml_set_output(e);
  ggml_build_forward_expand(gf, e);

  if (!ggml_gallocr_alloc_graph(alloc_, gf)) Fail("cannot allocate the encoder graph");
  const std::vector<float> planar = Normalize(pixels, mean_, std_);
  ggml_backend_tensor_set(inp_raw, planar.data(), 0, planar.size() * sizeof(float));
  std::vector<int32_t> ph, pw;
  ph.reserve(n_pos);
  pw.reserve(n_pos);
  for (int bh = 0; bh < py / merge; ++bh)
    for (int bw = 0; bw < px / merge; ++bw)
      for (int mh = 0; mh < merge; ++mh)
        for (int mw = 0; mw < merge; ++mw) {
          ph.push_back(bh * merge + mh);
          pw.push_back(bw * merge + mw);
        }
  ggml_backend_tensor_set(pos_h, ph.data(), 0, ph.size() * sizeof(int32_t));
  ggml_backend_tensor_set(pos_w, pw.data(), 0, pw.size() * sizeof(int32_t));
  if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) Fail("encoder graph failed");
  std::vector<float> rows(ggml_nelements(e));
  ggml_backend_tensor_get(e, rows.data(), 0, rows.size() * sizeof(float));
  return rows;
}

}  // namespace gufo::models::minimax_m31::vision
