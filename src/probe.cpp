#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::minimax_m31 {

bool ProbeGguf(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "minimax-m3")
    return false;
  const auto layers = reader.GetMetadataUint32("minimax-m3.block_count");
  if (!layers || *layers == 0)
    return false;
  // The M3.1 layout: every layer carries the indexer. Unsloth's conversion
  // lacks `indexer.types`, so the tensors are the evidence.
  for (std::uint32_t l = 0; l < *layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".indexer.";
    if (!reader.HasTensor(p + "q_proj.weight") ||
        !reader.HasTensor(p + "k_proj.weight"))
      return false;
  }
  return reader.HasTensor("token_embd.weight") &&
         reader.HasTensor("output.weight");
}

bool Probe(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec))
      return false;
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path, &error);
    return reader != nullptr && ProbeGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::minimax_m31
