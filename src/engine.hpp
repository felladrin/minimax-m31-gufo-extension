#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

struct ggml_backend;

// The MiniMax-M3.1 engine: ggml (HIP) graphs, an own expert cache (device
// slots for decode, a prefetched staging area for prefill, hybrid CPU experts
// for decode misses) and MiniMax Sparse Attention over the union of the
// selected blocks per 128-query tile. One engine per process; callers
// serialize every call.
namespace gufo::models::minimax_m31::engine {

struct Options {
  std::string model_path;  // first shard
  int context{32768};      // positions per session
  int ubatch{16384};       // most tokens per Forward
  double expert_cache_gib{40};
  int admit_per_layer{4};  // decode misses admitted to the GPU cache per layer
};

struct Info {
  int layers{0};
  int n_embd{0};  // model width (input rows)
  int vocab{0};
  int eos{0};
  int context{0};
  int ubatch{0};
  // Bytes per position of one layer's key, value and indexer-key rows.
  std::size_t row_bytes[3]{};
  std::size_t resident_bytes{0};      // weights and activations
  std::size_t expert_cache_bytes{0};  // device slots
  std::size_t staging_bytes{0};       // device staging + pinned host areas
  std::size_t session_bytes{0};       // one session's rows
  std::size_t compute_bytes{0};       // the graph compute buffer, allocated at load at its peak
};

// Per-session state: the key, value and indexer-key rows of every layer.
struct Session;

// Loads the model; throws std::runtime_error. A second call throws.
void Load(const Options& options);
[[nodiscard]] const Info& GetInfo();
[[nodiscard]] bool Loaded();
// Stops the engine's worker threads (process teardown).
void Shutdown();

[[nodiscard]] Session* CreateSession();
void DestroySession(Session* session);
// Device rows of one layer: part 0 keys, 1 values, 2 indexer keys. Row p is
// position p, `GetInfo().row_bytes[part]` bytes.
[[nodiscard]] void* Rows(Session* session, int layer, int part);

// Input rows that replace the token embeddings of `count` consecutive tokens
// of a Forward call, starting at index `first` of its tokens: `count` rows of
// the model width, F32 (image embeddings).
struct InputRows {
  int first{0};
  int count{0};
  const float* rows{nullptr};
};

// Evaluates `tokens` at positions p0.. in `session` and returns the logits of
// the last token. Positions before p0 must hold earlier rows.
std::vector<float> Forward(Session* session, std::span<const std::int32_t> tokens,
                           int p0, std::span<const InputRows> rows = {});

// The engine's GPU backend (a ggml_backend_t), for the vision encoder; callers
// serialize its use with Forward.
[[nodiscard]] ::ggml_backend* Backend();

}  // namespace gufo::models::minimax_m31::engine
