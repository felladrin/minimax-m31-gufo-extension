#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>
#include <variant>

#include "config.hpp"

namespace gufo::models::minimax_m31 {

MetadataSource GgufMetadata(const core::GgufReader& reader) {
  MetadataSource m;
  m.string = [&reader](std::string_view key) -> std::optional<std::string> {
    if (const auto v = reader.GetMetadataString(key))
      return std::string(*v);
    return std::nullopt;
  };
  m.u32 = [&reader](std::string_view key) { return reader.GetMetadataUint32(key); };
  m.f32 = [&reader](std::string_view key) { return reader.GetMetadataFloat32(key); };
  m.boolean = [&reader](std::string_view key) { return reader.GetMetadataBool(key); };
  m.bools = [&reader](std::string_view key) {
    std::vector<bool> out;
    const auto* value = reader.FindMetadata(key);
    if (!value)
      return out;
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&value->value))
      for (const auto x : *u)
        out.push_back(x != 0);
    else if (const auto* i = std::get_if<std::vector<std::int64_t>>(&value->value))
      for (const auto x : *i)
        out.push_back(x != 0);
    return out;
  };
  m.tensor = [&reader](std::string_view name) {
    const auto* t = reader.FindTensor(name);
    return t ? t->dimensions : std::vector<std::uint64_t>{};
  };
  return m;
}

bool ProbeGguf(const core::GgufReader& reader) {
  return ReadConfig(GgufMetadata(reader), nullptr).has_value();
}

bool Probe(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec))
      return false;
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path, &error, {.allow_unsized_tensors = true});
    return reader != nullptr && ProbeGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::minimax_m31
