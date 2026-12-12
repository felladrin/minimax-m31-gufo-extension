#pragma once

// MetadataSource over ggml's GGUF reader: the engine and the CPU tests read
// the first shard's metadata and the tensors of every shard with it.
#include <cstring>
#include <functional>

#include "config.hpp"
#include "gguf.h"

namespace gufo::models::minimax_m31 {

inline MetadataSource GgmlMetadata(
    const gguf_context* g,
    std::function<std::vector<std::uint64_t>(std::string_view)> tensor) {
  const auto key = [g](std::string_view k, gguf_type type) -> int64_t {
    const int64_t id = gguf_find_key(g, std::string(k).c_str());
    return id >= 0 && gguf_get_kv_type(g, id) == type ? id : -1;
  };
  MetadataSource m;
  m.string = [key, g](std::string_view k) -> std::optional<std::string> {
    const auto id = key(k, GGUF_TYPE_STRING);
    if (id < 0)
      return std::nullopt;
    return std::string(gguf_get_val_str(g, id));
  };
  m.u32 = [key, g](std::string_view k) -> std::optional<std::uint32_t> {
    const auto id = key(k, GGUF_TYPE_UINT32);
    if (id < 0)
      return std::nullopt;
    return gguf_get_val_u32(g, id);
  };
  m.f32 = [key, g](std::string_view k) -> std::optional<float> {
    const auto id = key(k, GGUF_TYPE_FLOAT32);
    if (id < 0)
      return std::nullopt;
    return gguf_get_val_f32(g, id);
  };
  m.boolean = [key, g](std::string_view k) -> std::optional<bool> {
    const auto id = key(k, GGUF_TYPE_BOOL);
    if (id < 0)
      return std::nullopt;
    return gguf_get_val_bool(g, id);
  };
  m.bools = [key, g](std::string_view k) {
    std::vector<bool> out;
    const auto id = key(k, GGUF_TYPE_ARRAY);
    if (id < 0 || gguf_get_arr_type(g, id) != GGUF_TYPE_BOOL)
      return out;
    const auto* data = static_cast<const std::int8_t*>(gguf_get_arr_data(g, id));
    for (size_t i = 0; i < gguf_get_arr_n(g, id); ++i)
      out.push_back(data[i] != 0);
    return out;
  };
  m.tensor = std::move(tensor);
  return m;
}

}  // namespace gufo::models::minimax_m31
