# minimax-m31-gufo-extension

A [Gufo](https://gufo.blog) extension that serves [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) (a MoE with 4 routed experts active per layer and MiniMax Sparse Attention) on a single AMD Strix Halo with 128 GB of unified memory.

It reads [Felladrin/gguf-MiniMax-M3.1-Flash-pruned-285B](https://huggingface.co/Felladrin/gguf-MiniMax-M3.1-Flash-pruned-285B) (85.57 GiB): unsloth's `UD-IQ2_XXS` with each MoE layer cut to the 84 routed experts (of 128) that [primitive-ai/MiniMax-M3.1-Flash-pruned-285B-NVFP4](https://huggingface.co/primitive-ai/MiniMax-M3.1-Flash-pruned-285B-NVFP4) keeps. The kept tensors are copied byte for byte, so nothing was quantized again. The extension streams the routed experts from the NVMe through a cache in GPU memory.

Status: 2.0.1. Text, images and tool calls. Maintainer: [@felladrin](https://github.com/felladrin).

Requires Gufo 0.45.0 or 0.46.0 (extension API 0.3.138 to 0.3.154). A later Gufo needs a new release. Supported: Linux on Strix Halo (gfx1151).

Up to 1.0.0, the extension listed unsloth's full `UD-IQ2_XXS` (125.7 GiB). 2.0.0 lists only the pruned file, and the numbers below come from it, except in [Full GGUFs](#full-ggufs). On 9 test prompts (greedy, thinking off), the pruned file matched the full model on English facts, code, logic and a tool call. In Portuguese and Chinese it did worse: it mixed English words into the answers, repeated characters in Chinese and got a date wrong.

## Numbers

Gufo 0.45.0 on the same machine, the pruned GGUF, `-c 131072 --expert-cache-gib 49 --mmproj`, greedy decoding:

| Workload | 1.0.0 prefill / decode (tok/s) | 2.0.0 prefill / decode (tok/s) |
| --- | --- | --- |
| A 9-turn conversation (mean of the 8 turns after the first) | 160.7 / 6.43 | 364.7-424.5 / 10.81-11.00 |
| One 105,657-token prompt, 200 tokens out | 115.76 / 5.90 | 394.82 / 8.15 |

The conversation starts with a 6,987-token prompt. Each turn adds 3,438 to 5,331 tokens, up to 39,567, and generates 109 to 255. The 2.0.0 ranges come from 4 runs (two builds of the same code); 1.0.0 ran once, and the long prompt ran once on each. Per turn, 2.0.0 also read less from the NVMe: 10.0 to 11.8 GB, against 33.25 GB.

Output stays close to 1.0.0. On three code prompts (20,000, 50,000 and 78,000 characters), the first-token KL divergence was at most 1.14e-04, and the 48 greedy tokens matched for the first 36, 19 and 28. It isn't bit-identical: the new prefill passes and kernels add in a different order.

[`docs/benchmarks.json`](docs/benchmarks.json) has the numbers of Gufo's `model-bench` for 2.0.1 on Gufo 0.46.0 (thinking off, greedy decoding, a 36,864-token context and the default 40 GiB expert cache), one run per depth. A 2,048-token prompt with 128 tokens out ran at 387.90 tok/s prefill and 11.19 tok/s decode with nothing cached, and at 365.90 and 11.30 tok/s behind 32,768 cached tokens. With the DSpark drafter, decode was 1.07x to 1.36x faster (12.06 to 15.17 tok/s). The gain changes from run to run: earlier runs of the same code on Gufo 0.45.0 got 1.00x to 1.19x and 1.08x to 1.31x, because the width policy decides from the drafter's confidence and the costs it measures. Loading time, memory and several users aren't in it: a cold load needs root, `model-bench` reads memory through a Gufo binary on the host, and the extension has only been tested with one session.

### Full GGUFs

2.0.0 also serves unsloth's full files (all 128 experts): pass the first shard to `--model`. But on this machine they're much slower. Both are bigger than its 123.46 GiB of RAM (UD-IQ2_XXS is 125.68 GiB, and UD-IQ3_S 163.40 GiB), so the experts that neither the expert cache nor the page cache holds are read from the NVMe.

`model-bench` with the settings above (a 2,048-token prompt, 128 tokens out, the default 40 GiB expert cache, one run per depth), prefill / decode in tok/s:

| Cached tokens | Pruned | UD-IQ2_XXS | UD-IQ3_S |
| --- | --- | --- | --- |
| 0 | 395.14 / 11.42 | 161.98 / 8.84 | 113.36 / 4.55 |
| 4,096 | 381.61 / 11.72 | 145.22 / 9.04 | 111.89 / 3.37 |
| 8,192 | 367.65 / 11.51 | 175.18 / 7.67 | 96.15 / 2.48 |
| 16,384 | 361.53 / 11.54 | 49.11 / 3.06 | 89.57 / 2.79 |
| 32,768 | 358.37 / 11.39 | 183.14 / 6.19 | 107.76 / 2.58 |

Right after a load they're slower still: on 9 short prompts, the median decode was 2.86 tok/s for UD-IQ2_XXS and 2.39 for UD-IQ3_S, against 10.3 for the pruned file.

A bigger expert cache doesn't help. At 52 GiB, UD-IQ2_XXS got slower prefill at all four depths up to 16,384 (29.17 tok/s behind 4,096 tokens) and slower decode at three of them, and the median page cache fell from 36.3 GB to 7.5 GB.

## Install

```sh
gufo extension install /path/to/minimax-m31-gufo-extension --yes
gufo serve llm --model /path/to/MiniMax-M3.1-Flash-UD-IQ2_XXS-P84-00001-of-00004.gguf --mmproj /path/to/mmproj-BF16.gguf -c 131072 --expert-cache-gib 49 -j 1
```

Gufo can also download the files: `gufo model install minimax-m31-pruned-285b-iq2xxs` gets the weights and the projector (93.6 GB), and `gufo serve llm --model minimax-m31-pruned-285b-iq2xxs` loads both.

The build vendors ggml and compiles for several minutes (`CMAKE_BUILD_PARALLEL_LEVEL` limits the build jobs). It builds the CPU kernels for the CPU of the machine that runs the install, so install it on the machine that will serve it.

Provider options (`serve`, `prompt`, `chat`, `bench`):

| Option | Default | Range | Meaning |
| --- | --- | --- | --- |
| `--expert-cache-gib` | 40 | 0-120 | GPU memory for cached routed experts |
| `--prefill-ubatch` | 16384 | 1-32768 | Prompt tokens per prefill pass |

### Sampling

I serve it with temperature 0.8, `top_k` 40, `top_p` 0.95 and `min_p` 0.05. MiniMax's card recommends temperature 1.0 and `top_p` 0.95, and primitive-ai's card recommends 0.6 and 0.95. On 8 prompts (Portuguese, Spanish, Chinese, English and a tool call), 2 rounds each:

| Sampling | Replies | Leaked reasoning | Repetition loops | Decode (tok/s) |
| --- | --- | --- | --- | --- |
| 1.0, `top_p` 0.95 (MiniMax) | 16 | 3 | 0 | 10.83 |
| 0.6, `top_p` 0.95 (primitive-ai) | 16 | 0 | 1 | 11.99 |
| 0.8, `top_k` 40, `top_p` 0.95, `min_p` 0.05 | 16 | 1 | 0 | 12.00 |

The leaks were `</mm:think>` and the English reasoning written into a Chinese answer. Portuguese and Spanish answers were clean under all three, and every Chinese answer with content (11 of 12; one at 1.0 was empty) mixed in English words. The tool calls were all right, but some came with an English preamble in a Portuguese conversation. That's a small sample, so take the table as a hint.

### Tool calls

Tool calls use MiniMax's own syntax, which the extension registers as a Gufo tool dialect: every tag behind the `]<]minimax[>[` namespace token, each argument closed by a tag repeating its key (`]<]minimax[>[<city>Recife]<]minimax[>[</city>`), and one `<tool_call>` block holding every call. Gufo gives each value the type in the tool's schema (since 0.44.0, gufo-org/gufo#2185), as llama.cpp's MiniMax-M3 parser does.

One limit stays: an array of objects can come back empty. The template teaches the model to write nested values as XML, but the grammar this extension builds has no XML spelling, so it admits only JSON inside the parameter's tags, and the model sometimes closes the array at once. On Gufo 0.43.0, a client got `"attendees": []` for a two-person meeting in 4 of 6 runs, and `"edits": []` in 16 of 18 calls to Pi's `edit` tool (Pi rejects the call, and the model retries or rewrites the file with `write`). Gufo 0.44.0 added an XML spelling (`TaggedArguments::xml_item`, gufo-org/gufo#2185), but this extension doesn't set it yet.

Two limits of the native format, both inherited from the template: `true` and `false` are the only scalars it writes through `tojson`, so a string parameter whose whole value is the word `true` reads back as a boolean. And the grammar admits no text after a call: tagged arguments end the output, as for DeepSeek and Qwen.

### Containers: allow io_uring

If Gufo runs in a container (podman or Docker), its seccomp profile must allow `io_uring_setup` and `io_uring_register`. The default profiles block them. Gufo uses them to pin its prompt cache memory (see Gufo's `docs/internal/cache.md`), and without the pin the kernel keeps pausing the GPU queues (in my first test, a 200-token answer still hadn't finished after 29 minutes).

Copy the default profile (`/usr/share/containers/seccomp.json` for podman), add this rule to its `syscalls` list, and pass it with `--security-opt seccomp=/path/to/profile.json`:

```json
{ "names": ["io_uring_setup", "io_uring_register"], "action": "SCMP_ACT_ALLOW", "args": [] }
```

The container also needs `--ulimit memlock=-1:-1`.

### Images

Pass unsloth's vision projector ([`mmproj-BF16.gguf`](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF/blob/main/mmproj-BF16.gguf)) with `--mmproj` to accept images. It adds 1.62 GiB of weights and a 147 MiB compute buffer to GPU memory. An image is resized (aspect kept, sides in multiples of 28 pixels) to 8 to 576 tokens (672 x 672 pixels at most), or to at most 324 tokens with `"detail": "low"`.

### Memory

The routed experts are 76.46 GiB (16.4 MiB each), and the rest of the weights 9.11 GiB, which stays in GPU memory. A 49 GiB expert cache holds 53 of the 84 experts of each layer, and the page cache holds the rest of the file. A session holds up to `-c` positions (138,240 bytes each: 16.88 GiB at 131,072). The engine allocates its compute buffer at load, sized for a full prefill pass at the end of the context (2.94 GiB at 131,072), and Gufo checks `-j` sessions against the GPU memory left after that. On a unified-memory machine that memory is also the system's RAM, so stay well under the number of sessions it accepts.

With the flags above, GPU memory (GTT) peaked at 83,978 MiB in the 9-turn conversation, and at least 26.7 GiB of RAM stayed available. So, don't run other large models next to it. Every expert in GPU memory doesn't fit either: by my estimate, at 128K it would leave about 3 GiB of RAM.

Gufo's default disk cache budget (`--cache-disk-bytes`, 8 GiB) holds a session of about 62,000 tokens. Past that, a restart prefills the whole session again.

### DSpark drafter

MiniMax ships a DSpark drafter with the model (unsloth's [`dspark-MiniMax-M3.1-Flash-Q8_0.gguf`](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF/blob/main/dspark-MiniMax-M3.1-Flash-Q8_0.gguf), 2.09 GB). Pass it with `--dspark-model` to draft up to 7 tokens per step. The manifest lists it as an optional part of the model: `gufo model install minimax-m31-pruned-285b-iq2xxs --component mmproj --component dspark` downloads it with the projector (`--component` replaces the default list), and serving the model by id then turns it on (`--speculative off` leaves it out). The extension verifies only the drafts it expects to keep: it ports the width policy of Gufo's Inkling engine, from the drafter's confidence and the measured cost of each verify width.

I don't serve it yet. In one run of the 9-turn conversation, decode went from 10.81-11.00 to 11.84 tok/s (2.65 to 2.85 tokens per step), prefill didn't change, GTT peaked 2,952 MiB higher, and each turn read 17.0 GB from the NVMe instead of 10.0-11.8. Every extra token in a verify step routes to its own experts, and the ones the cache misses are read from the NVMe, so drafting gains less on this machine than on a model that fits in GPU memory.

## Diagnostics

The extension reads no `MM31_*` variable: the module compiles them out, so an inherited variable cannot change what the server returns. The prototype in `proto/` reads its own:

- `MM31_CPU_THREADS=N`: threads for the experts computed on the CPU (default: half the hardware threads, at least 4).
- `MM31_NO_MERGE`: decode with separate attention and router graphs instead of one merged graph, for comparisons.
- `MM31_DEBUG`: log each layer's steps.
- `MM31_SUMS`: log the sum of every named intermediate tensor, to compare with llama.cpp's; `MM31_VALS` adds the first and last values of the first rows. Slow.

What the extension does read is `GGML_NO_BACKTRACE=1`, which stops the vendored ggml forking `gdb` into the server when a `GGML_ASSERT` or an uncaught exception ends the process.

## How it works

- Engine (`src/engine.cpp`): ggml (HIP) graphs per layer. Dense weights stay in GPU memory; routed experts stream from the memory-mapped GGUF through a per-layer cache in GPU memory.
- Prefill: the extension splits a prompt into passes of equal width (at most `--prefill-ubatch` tokens). For each layer, the pass stages the routed experts while 8 reader threads prefetch the next layer's uncached ones. The routed gate, up and `swiglu_oai` run fused in an F16 WMMA kernel, and the dense quantized matmuls run through F16 and hipBLASLt, fused with the adds after them.
- Decode: the cached experts run on the GPU and the missed ones on the CPU at the same time. A missed expert joins the GPU cache only on its second miss within 10 decode steps, so the cached set stays stable and the page cache keeps holding the rest.
- Sparse attention: each query attends only to the blocks its indexer heads selected (the top 16 blocks of 128 positions, plus the local block). One kernel reads those blocks for every chunk of a prefill pass. At decode, the attention and the indexer's block scores run in kernels that spread the single query over the GPU. The indexer keys are stored in F16.
- Gufo runner (`src/runner.cpp`): continuation through Gufo's component cache (the keys, values and indexer keys of every layer, plus the last logits), the tokenizer (`src/tokenizer.cpp`, byte-level BPE) and the chat template (`src/chat_template.cpp`, a port of the model's Jinja template). Reasoning uses `<mm:think>` and `</mm:think>`: `--think on` opens it, `--think off` closes it in the prompt.
- DSpark (`src/dspark.cpp`, `src/draft_policy.hpp`): the drafter and its width policy.

The custom kernels live in the vendored ggml (`third_party/ggml/src/ggml-cuda/mm31.cu`, `mm31.cuh` and `mm31-moe.cuh`).

## Tests

`tests/run_cpu_tests.sh` runs CPU-only checks (no GPU) inside the `gufo-runtime` container, against references in `tests/data`. It takes the GGUF's first shard (the other shards must be next to it, because the configuration check reads the metadata of all of them, not the weights) and a build directory of this extension made with Gufo's SDK, which `tests/build_sdk.sh` creates (it builds only the vendored ggml libraries the checks link):

```sh
podman run --rm -v "$PWD":/ext:ro -v /path/to/model:/model:ro ghcr.io/gufo-org/toolboxes/gufo-runtime:0.45.0 sh -c \
  '/ext/tests/build_sdk.sh /tmp/build && /ext/tests/run_cpu_tests.sh /model/MiniMax-M3.1-Flash-UD-IQ2_XXS-P84-00001-of-00004.gguf /tmp/build'
```

An optional third argument is a folder with `short.tokens`, `mid.tokens` and `long.tokens`: longer prompts as llama.cpp templates and tokenizes them, which `proto/ref.py` writes. With it, the checks also compare our template and tokenizer on those prompts. `run_cpu_tests.sh --dialect /tmp/build` runs only the checks that need no weights (the options, the tool dialect and the DSpark width policy), as CI does.

What it checks:

- Configuration: the 23 hyperparameters in the GGUF equal primitive-ai's `config.json` (at `16b627f4`, which differs from MiniMax's only in `num_local_experts`, 84), and the probe refuses other architectures, partial indexers and other routing.
- Tokenizer: 24 corpus lines (scripts, emoji, code, whitespace runs) tokenize exactly like llama.cpp's `llama-tokenize`.
- Chat template: 10 conversations render to the same text and tokens as llama.cpp's Jinja engine running the model's template.
- Images: placeholders, image token ids and image sizes match llama.cpp's `mtmd`, and a request with more images than the context could hold is refused before any image is decoded.
- DSpark: the width policy verifies confident drafts, skips unconfident ones and follows the costs it observes.

`tests/make_references.sh` regenerates the tokenizer and chat template references from a CPU-only llama.cpp build, and `tests/make_config_expected.py` regenerates `tests/data/hf-config-expected.txt` from that `config.json`.

`tests/run_vision_check.sh` compares the vision encoder (on the CPU) with llama.cpp's `mtmd` on four synthetic images. Linked against llama.cpp's own ggml, the rows are identical; on the vendored ggml (different BF16 kernels), the lowest row cosine similarity is 0.9988.

`tests/run_session_fit_check.sh` needs the GPU (run it in the container with the GPU devices, nothing else loaded, under a memory guard): one session must load with its compute buffer allocated at load, and Gufo must refuse 1,000 sessions at load.

`tests/run_prefill_check.sh` needs the GPU too, and a GGUF with NVFP4 experts (unsloth's `UD-IQ3_S`): a 683-token prompt in one prefill pass must give the same first-token distribution as the same prompt fed one token at a time (`--prefill-ubatch 1`), within a KL of 0.004. With the code merged in [#8](https://github.com/felladrin/minimax-m31-gufo-extension/pull/8), a pass gave each staged NVFP4 expert the weight scale of another expert, and the check failed with 0.0170. With the fix, it passes with 0.00058. On the pruned GGUF, which has no scales, it gives 0.0036 (the two paths add in a different order), so the check is meant for NVFP4 files.

`proto/` has the standalone prototype of the engine (`mm31.cpp`, from before it became a Gufo extension) and the scripts I used to compare it with llama.cpp (`ref.py`, `compare.py`). You don't need it to run the extension. To build it, pass `-DLLAMA_CPP_DIR=/path/to/llama.cpp` (it builds that checkout's ggml).

## What could still make it faster

Leads I haven't followed yet, with what I know about each:

- Decode has room left. Without a drafter, its ceiling on this machine is about 15 to 18 tok/s (12.10 GiB read per token at 200 to 240 GB/s), and 2.0.0 decodes at about 11. The largest part I measured is the missed experts computed on the CPU: 36 to 44 ms of about 115 ms per token at 25K tokens of depth, on an earlier build (before the admission filter).
- DSpark needs a repeat of the run above, and a memory check with the 52 GiB cache I serve. An earlier build lost at depth with it (4.34 against 6.71 tok/s on a 25,773-token prompt), and a cheaper multi-token verify step would help most.
- FP8 indexer keys. primitive-ai's card serves the model in vLLM with `--attention-config '{"indexer_kv_dtype": "fp8"}'`. Here the indexer keys are F16 (1.88 GiB at 128K), and decode reads all of them every token: about 2.8 ms per token at 25K tokens of depth, growing with the depth. FP8 would halve that read and the memory, but it needs a quality check first (F16 indexer projections reached about twice the KL of the worst step I kept, over a long prompt, so I dropped them), and it changes the cache format.
- Prefill reaches about 40 % of its FLOP ceiling (481 of about 1,200 tok/s on a 78,000-character prompt). In the last prefill profile I took (before the WMMA kernels), the routed-expert GEMMs were the largest part, and on a 105,657-token prompt the sparse attention came next.
- Arrays of objects in tool calls: set `TaggedArguments::xml_item` (see Tool calls). Not speed, but it would fix Pi's `edit` calls.
- Tested and dropped, so not worth trying again as they are: keys and values read from the NVMe at decode (2.6 to 6.6 tok/s by a read benchmark, against 11), prompt-lookup drafting (predicted 0.82x to 1.03x over 8 agent sessions), and staging copies beside compute (copies don't overlap compute on gfx1151).

## Releases

- 2.0.1 (2027-01-01): `api_version` allows Gufo 0.46.0 (`>= 0.3.138, < 0.3.155`), with no code change. In `model-bench` on Gufo 0.46.0, prefill is within -1.8 % to +4.2 % of 2.0.0's on Gufo 0.45.0, and decode within -3.7 % to -0.7 %. With DSpark, decode moves with the drafts accepted per step (-9.5 % to +17.7 %).
- 2.0.0 (2026-12-29): prefill 2.3x to 2.6x and decode about 1.7x faster than 1.0.0 on the same file (see Numbers). The manifest lists only the pruned GGUF, [Felladrin/gguf-MiniMax-M3.1-Flash-pruned-285B](https://huggingface.co/Felladrin/gguf-MiniMax-M3.1-Flash-pruned-285B), and requires Gufo 0.45.0. New: an optional DSpark drafter (`--component dspark` at install, or `--dspark-model`), and `gufo model install minimax-m31-pruned-285b-iq2xxs` works (Gufo 0.45.0 refused the model of 1.0.0, which named no entry among its shards). The indexer keys are stored in F16 now, so prompt caches of 1.0.0 aren't reused.
- 1.0.0 (2026-12-28): the code of 0.2.1. The manifest bounds the extension API below 0.3.139 (Gufo 0.45.0 is 0.3.138), so a later Gufo needs a new release, and `docs/benchmarks.json` had `model-bench`'s numbers on Gufo 0.45.0 (depth 0 only).
- 0.2.1 (2026-12-18): tool calls work on Gufo 0.43.0. Several calls in one block come back as separate calls (they came back as one); the grammar lets the model write a second call (it had to close the block); a streamed call no longer leaks the closer into its arguments or ends with an unsafe-stream error; a reply cut by the token limit during a second call keeps the first one, as it was streamed; and a string argument that starts with a bracket or a brace but isn't JSON (an INI file) no longer makes Gufo drop the call. The manifest asks for extension API 0.3.111 (Gufo 0.43.0): the code needs only 0.3.97, but 0.43.0 is the Gufo I tested it on, and no release has the APIs in between. Needs Gufo 0.43.0 or later.
- 0.2.0 (2026-12-15): MiniMax's own tool-call syntax, registered as a Gufo tool dialect; needs a Gufo built from main after gufo-org/gufo#2016 (extension API 0.3.97).
- 0.1.1 (2026-12-15): the reviewer's non-blocking notes. The model sources are pinned and `models.lock.json` records every file's size and SHA-256; the vendored ggml's settings stay out of the CMake cache, so a second extension keeps its own; the diagnostics variables are compiled out of the module; and a ggml assert no longer forks `gdb` into the server.
- 0.1.0 (2026-12-13): first release.

## Licenses

MIT (`LICENSE`). Vendored code: ggml and llama.cpp's unicode tables, both MIT (`third_party/*/LICENSE`).

`tests/data/hf-config.json` is a copy of primitive-ai's `config.json`, `tests/data/chat_template.jinja` is a copy of MiniMax's template, and the template references in `tests/data` are rendered from that template. They are under the MiniMax Community License (`tests/data/LICENSE-MiniMax`), which allows non-commercial use only, and so are the model weights.
