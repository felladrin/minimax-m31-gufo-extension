#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"

// HIP builds register the provider from gufo_minimax_m31_text (provider.cpp);
// without HIP the probe registers with no execution factory.
void minimax_m31_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "minimax-m31",
      .probe = &gufo::models::minimax_m31::Probe,
      .probe_gguf = &gufo::models::minimax_m31::ProbeGguf,
  });
#else
  (void)registry;
#endif
}
