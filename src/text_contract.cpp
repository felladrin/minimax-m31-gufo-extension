#include "text_contract.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include <gufo/ext/gguf_reader.hpp>

#include "engine.hpp"

namespace gufo::models::minimax_m31 {

std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader& reader) {
  sampling::TextSamplingValues values;
  values.temperature = reader.GetMetadataFloat32("general.sampling.temp");
  values.top_p = reader.GetMetadataFloat32("general.sampling.top_p");
  if (const auto top_k = reader.GetMetadataUint32("general.sampling.top_k"))
    values.top_k = static_cast<std::int32_t>(*top_k);
  if (values == sampling::TextSamplingValues{})
    return std::nullopt;
  return sampling::TextSamplingDefaults{values, values, values};
}

void ApplyProviderOptions(const ext::ParsedOptions& given,
                          engine::Options& options) {
  if (const auto* gib = ext::FindOption<double>(given, "--expert-cache-gib")) {
    if (!std::isfinite(*gib) || *gib < 0 || *gib > 120)
      throw std::invalid_argument("--expert-cache-gib must be within 0-120");
    options.expert_cache_gib = *gib;
  }
  if (const auto* ubatch =
          ext::FindOption<std::int64_t>(given, "--prefill-ubatch")) {
    if (*ubatch < 1 || *ubatch > 32768)
      throw std::invalid_argument("--prefill-ubatch must be within 1-32768");
    options.ubatch = static_cast<int>(*ubatch);
  }
}

}  // namespace gufo::models::minimax_m31
