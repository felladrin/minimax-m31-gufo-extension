#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

#include "config.hpp"

namespace gufo::models::minimax_m31 {

// GPU-free checks that a GGUF is a MiniMax-M3.1 text model (ReadConfig):
// architecture `minimax-m3` with a sparse-attention indexer in every layer.
// MiniMax-M3 files whose indexer covers only some layers are not claimed.
bool ProbeGguf(const core::GgufReader& reader);
bool Probe(std::string_view model_root);
MetadataSource GgufMetadata(const core::GgufReader& reader);

}  // namespace gufo::models::minimax_m31
