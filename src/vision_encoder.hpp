#pragma once

#include <array>
#include <cstddef>
#include <gufo/ext/image.hpp>
#include <string>
#include <vector>

struct ggml_backend;
struct ggml_context;
struct ggml_tensor;
struct ggml_backend_buffer;
struct ggml_gallocr;

namespace gufo::models::minimax_m31::vision {

// MiniMax-M3.1's vision encoder and projector, from an mmproj GGUF with
// `clip.projector_type = minimax_m3` (unsloth's mmproj-BF16.gguf), as
// llama.cpp's tools/mtmd/models/minimax-m3.cpp builds it: a 32-layer ViT with
// 2D rotary positions over 14x14 patches in 2x2 merge order, a per-patch MLP
// and a 2x2 merger MLP into the language model's width.
class Encoder {
public:
  // Loads every tensor onto `backend` (not owned). Throws std::runtime_error.
  // `flash_attention`: ggml_flash_attn_ext with F16 keys and values, as mtmd
  // does when flash attention is on; otherwise F32 scores and softmax.
  Encoder(const std::string& path, ggml_backend* backend, bool flash_attention);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // Rows of the image tokens, [grid tokens][Dim()] F32, in merge-block raster
  // order. `pixels` must already be resized to a vision::Grid.
  [[nodiscard]] std::vector<float> Encode(const core::Image& pixels);

  // Encodes a 672x672 image (kMaxTokens, the most patches), so the compute
  // buffer is allocated at load and ComputeBytes() is its final size.
  void Warmup();

  [[nodiscard]] int Dim() const noexcept { return proj_dim_; }
  [[nodiscard]] std::size_t WeightBytes() const noexcept { return weight_bytes_; }
  [[nodiscard]] std::size_t ComputeBytes() const;

private:
  struct Layer {
    ggml_tensor *ln1_w, *ln1_b, *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
    ggml_tensor *ln2_w, *ln2_b, *up_w, *up_b, *down_w, *down_b;
  };
  ggml_tensor* Get(const std::string& name) const;

  ggml_backend* backend_;
  bool flash_;
  ggml_context* meta_ = nullptr;     // gguf tensor metadata
  ggml_context* weights_ = nullptr;  // weight tensors on the backend
  ggml_backend_buffer* buffer_ = nullptr;
  ggml_gallocr* alloc_ = nullptr;
  std::size_t weight_bytes_ = 0;
  int n_embd_ = 0, n_head_ = 0, n_layer_ = 0, n_ff_ = 0, proj_dim_ = 0;
  float eps_ = 1e-5f;
  std::array<float, 3> mean_{}, std_{};
  ggml_tensor *patch0_ = nullptr, *patch1_ = nullptr, *pre_ln_w_ = nullptr, *pre_ln_b_ = nullptr;
  ggml_tensor *mm1_w_ = nullptr, *mm1_b_ = nullptr, *mm2_w_ = nullptr, *mm2_b_ = nullptr;
  ggml_tensor *fc1_w_ = nullptr, *fc1_b_ = nullptr, *fc2_w_ = nullptr, *fc2_b_ = nullptr;
  std::vector<Layer> layers_;
};

}  // namespace gufo::models::minimax_m31::vision
