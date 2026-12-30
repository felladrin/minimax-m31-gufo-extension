#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "engine.hpp"

// MiniMax-M3.1-Flash's DSpark drafter (the checkpoint's dspark/ folder as a
// GGUF of architecture dflash): five non-causal layers over hidden states of
// the target, the target's token embeddings and output projection, a Markov
// head that chains the block's tokens and a confidence head. One drafter per
// process, on the engine's backend; callers serialize its calls with the
// engine's.
namespace gufo::models::minimax_m31::dspark {

// Loads the drafter after engine::Load, checks it against the target and
// turns on the engine's feature capture. Throws std::runtime_error.
void Load(const std::string& path);
[[nodiscard]] bool Loaded();
// Device bytes: weights, the context rows, the captured features and the
// compute buffer, all allocated at load.
[[nodiscard]] std::size_t DeviceBytes();
// Most tokens one block proposes.
[[nodiscard]] int BlockSize();

// Positions from `first` on no longer hold the session's context (their
// target rows are being rewritten); every position when `first` is 0.
void Invalidate(engine::Session* session, int first);
// Adds the hidden states the last engine::Forward captured as context: its
// captured rows [row, row + count) are the tokens at positions p, p + 1, ...
void Inject(engine::Session* session, int p, int row, int count);

struct Proposal {
  std::vector<std::int32_t> tokens;
  std::vector<float> confidence;  // the confidence head's estimate per token
};
// Proposes `n` tokens (1..BlockSize()) after `last`, the token at position
// `p` that the target has not evaluated yet.
Proposal Propose(engine::Session* session, std::int32_t last, int p, int n);

}  // namespace gufo::models::minimax_m31::dspark
