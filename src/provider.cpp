#include <gufo/ext/generated/minimax_m31_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "runner.hpp"
#include "text_contract.hpp"

void minimax_m31_provider_register(gufo::ext::Registry& registry) {
  namespace mm = gufo::models::minimax_m31;
  // Before any runner exists: the runner selects this dialect by identity.
  gufo::ext::RegisterToolDialect(mm::Dialect());
  registry.AddProvider(
      gufo::ext::generated::extension_minimax_m31::kProvider_minimax_m31);
  registry.AddTextProvider({
      .id = "minimax-m31",
      .probe = &mm::Probe,
      .probe_gguf = &mm::ProbeGguf,
      .create = &mm::CreateRunner,
      .sampling_defaults = &mm::ProbeSamplingDefaults,
      // NVFP4 experts (unsloth UD-IQ3_S) are a type core cannot size; the engine reads them with ggml.
      .accepts_unsized_tensors = true,
      // --dspark-model turns on the checkpoint's DSpark drafter (src/dspark.cpp); its block is 7 tokens.
      .speculative_defaults = {{.backend = "dspark", .max_draft_tokens = 7, .min_draft_tokens = 1}},
  });
}
