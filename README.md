# minimax-m31-gufo-extension

A [Gufo](https://gufo.blog) community extension that serves
[MiniMax-M3.1-Flash](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF)
(arch `minimax-m3`, 60 layers, 128 experts, MiniMax Sparse Attention) on one
AMD Strix Halo (gfx1151, 128 GB unified memory).

Status: **0.1.0, experimental.** Text only. Tool calls use Gufo's JSON form,
not MiniMax's native one; vision and the DSpark drafter are not supported yet
(see [Limits](#limits)).

## Install

```sh
gufo extension install /path/to/minimax-m31-gufo-extension --yes
gufo serve llm -m MiniMax-M3.1-Flash-UD-IQ2_XXS-00001-of-00004.gguf -c 32768 -j 1
```

The build vendors ggml, so the first install compiles for several minutes.
`CMAKE_BUILD_PARALLEL_LEVEL` limits the build jobs.

Provider options (`serve`, `prompt`, `chat`, `bench`):

| Option | Default | Meaning |
| --- | --- | --- |
| `--expert-cache-gib` | 40 | Device memory for cached routed experts |
| `--prefill-ubatch` | 16384 | Prompt tokens per prefill pass |

Without `-c` a session holds 32,768 positions (153,600 bytes each, 4.7 GiB).

## How it works

- **Engine** (`src/engine.cpp`): ggml (HIP) graphs per layer part. Dense
  weights stay resident; routed experts (16.2 MiB each in UD-IQ2_XXS) stream
  from the memory-mapped GGUF through a per-layer device cache. Prefill
  stages every expert of a layer, prefetched one layer ahead by 8 reader
  threads. Decode runs cached experts on the GPU and missed ones on the CPU
  at the same time, then admits the misses into the cache.
- **Sparse attention**: every query tile of 128 positions attends only to the
  union of the blocks its indexer heads selected (top 16 of 128-position
  blocks), gathered into a dense flash-attention call.
- **Gufo runner** (`src/runner.cpp`): continuation through Gufo's component
  cache (one row component with every layer's keys, values and indexer keys,
  plus the frontier logits), the tokenizer (`src/tokenizer.cpp`, byte-level
  BPE with the GPT-4o split) and the chat template (`src/chat_template.cpp`,
  a port of the GGUF's Jinja template). Reasoning uses `<mm:think>` and
  `</mm:think>`: `--think on` opens it, `--think off` closes it in the prompt.

## Validation

CPU-only checks (`tests/run_cpu_tests.sh`, no GPU) against independent
references kept in `tests/data`:

- Configuration: the GGUF's 23 hyperparameters equal the original
  `config.json` (MiniMaxAI/MiniMax-M3.1-Flash at `ce7f4df8`), and the probe
  refuses other architectures, partial indexers and other routing.
- Tokenizer: 24 corpus lines (scripts, emoji, code, whitespace runs) tokenize
  exactly as llama.cpp's vocabulary code does (`llama-tokenize`), and so do
  the 415, 4,860 and 25,773-token validation prompts.
- Chat template: 10 conversations render to the same text and tokens as
  llama.cpp's Jinja engine running the GGUF's own template.

`tests/make_references.sh` regenerates the references from a CPU-only
llama.cpp build. Engine numerics (greedy tokens and top-5 log-probabilities
against llama.cpp with real sparse attention, `-np 1`) are checked through
Gufo's HTTP API; see `docs/` once measured.

## Limits

- Tool calls: MiniMax's native syntax closes each argument with its own key
  tag (`]<]minimax[>[</city>`), which Gufo's tagged-argument grammar cannot
  express yet. Calls therefore use Gufo's built-in JSON form
  (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`), constrained by
  Gufo's grammar and described in the system turn; the template's XML example
  is left out. Expect lower tool-call quality than the native format.
- One engine per process; sessions run one at a time.
- No vision (`mmproj`) and no speculative decoding.

## Licenses

MIT (`LICENSE`). Vendored: ggml and llama.cpp's unicode tables, MIT
(`third_party/*/LICENSE`). The model weights have their own license
(MiniMax community license).

Maintainer: Victor Nogueira (Felladrin).
