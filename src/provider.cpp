#include <gufo/ext/generated/minimax_m31_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "probe.hpp"

namespace gufo::models::minimax_m31 {
namespace {

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  (void)options;
  if (error)
    *error = "minimax-m31: runner not implemented yet (" +
             std::to_string(ggml_backend_cuda_get_device_count()) +
             " HIP devices)";
  return nullptr;
}

}  // namespace
}  // namespace gufo::models::minimax_m31

void minimax_m31_provider_register(gufo::ext::Registry& registry) {
  namespace mm = gufo::models::minimax_m31;
  registry.AddProvider(
      gufo::ext::generated::extension_minimax_m31::kProvider_minimax_m31);
  registry.AddTextProvider({
      .id = "minimax-m31",
      .probe = &mm::Probe,
      .probe_gguf = &mm::ProbeGguf,
      .create = &mm::CreateRunner,
  });
}
