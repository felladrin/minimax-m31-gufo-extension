# minimax-m31-gufo-extension

A [Gufo](https://gufo.blog) extension that serves [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) (427B MoE, 4 of 128 experts active per layer, MiniMax Sparse Attention) on a single AMD Strix Halo with 128 GB of unified memory.

It reads the [unsloth/MiniMax-M3.1-Flash-GGUF](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) `UD-IQ2_XXS` files (125.7 GiB) and streams the routed experts from the NVMe through a cache in GPU memory.

Files with NVFP4 experts load too (`UD-IQ3_S` has them in three layers, each with a per-expert `.scale` tensor), but all the numbers below are from `UD-IQ2_XXS`.

Status: 1.0.0. Text, images and tool calls. Maintainer: [@felladrin](https://github.com/felladrin).

Requires Gufo 0.43.0, 0.44.0 or 0.45.0 (extension API 0.3.111 to 0.3.138). A later Gufo needs a new release. From Gufo 0.44.0, tool arguments come back with the types in the tool's schema.

Supported: Linux on Strix Halo (gfx1151). Every number below was measured on Gufo 0.41.0 (extension API 0.3.76); the native tool dialect (since 0.2.0) uses the keyed tag closers of gufo-org/gufo#2016, so 0.41.0 and 0.42.0 (API 0.3.92) don't build it. 0.2.0 needed a Gufo built from main after that PR; 0.2.1 requires Gufo 0.43.0 (extension API 0.3.111), the first release with it. On 0.42.0 prefill was 2.5 % slower than on 0.41.0 in the same session. (Decode speed varies too much between runs of this model to compare the two.)

The code of 0.2.1, which 1.0.0 keeps, also runs unchanged on Gufo 0.44.0 and 0.45.0 (rebuilt from the same source). On 0.44.0 it passed the CPU checks (252), the dialect checks (89) and 14 of 14 tool-call checks (2026-12-20). There, the 25,773-token prompt below ran at 159.09 tok/s prefill and 3.60 tok/s decode (mean of two fresh loads). That's inside the spread of 0.43.0's runs. On 0.45.0 (2026-12-25), over 12 runs, prefill was 5.1 % slower than on 0.44.0 and decode 0.1 % slower. Output, tools and images passed. But on a single version, prefill moved between 129 and 184 tok/s and decode between 2.5 and 4.0, so that difference isn't settled. I serve it on 0.44.0.

## Numbers

Same machine (Strix Halo, gfx1151, 128 GB), same GGUF, a 25,773-token prompt and 200 generated tokens:

| Engine | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | --- |
| Gufo 0.41.0 + this extension, first request | 175.02 | 5.13 |
| Gufo 0.41.0 + this extension, second request (expert cache warm) | 177.03 | 6.06 |
| llama.cpp HIP, `-cmoe -np 1 --moe-cache-mib 32000` | 120.64 | 4.29 |
| llama.cpp Vulkan b13146, `-ncmoe 40 -np 1` | 56.23 | 4.88 |

Peak GPU memory (GTT) during the Gufo run was 63,725 MiB.

[`docs/benchmarks.json`](docs/benchmarks.json) has the numbers of Gufo's `model-bench` for 1.0.0 on Gufo 0.45.0 (thinking off, greedy decoding, a 36,864-token context and the default 40 GiB expert cache): a 2,048-token prompt and 128 generated tokens ran at 160.76 tok/s prefill and 6.77 tok/s decode, in one run.

It has no deeper depths: there, `model-bench` cut each new turn by the template's 192 tokens of system and developer turns, which were already in the cached prefix, so every turn missed its tolerance. Loading time, memory and several users aren't in it either (a cold load needs root, `model-bench` reads memory through a Gufo binary on the host, and the extension has only been tested with one session).

Short prompts are slow, though: a prompt of a few hundred tokens already routes to most experts of every layer, and the ones that aren't in the GPU cache are read from the GGUF. So, prompts of 228 to 384 tokens took about 12 s each (24 s for the first prompt after loading).

Output agrees with llama.cpp (`-np 1`, real sparse attention) through Gufo's HTTP API: on a 4,860-token prompt, all 16 greedy tokens match, with a max top-5 log-probability difference of 0.0205. On the 25,773-token prompt, the first 5 tokens match, then both engines hit a near-tie (two tokens 0.04 apart in log-probability) and pick different ones.

With images (one image and "Describe this image in one sentence."), 3 of 4 test images give the same 16 greedy tokens as llama.cpp with `--mmproj` (max log-probability difference 0.142). The 4th one matches until a near-tie at the 4th token (" flat" or " vector", 0.06 apart in Gufo). Every description was correct (a tabby cat, tomatoes on a wooden table, a desert landscape with red mesas, a red circle and a blue rectangle on a gradient), and each request took 15 to 33 s.

## Install

```sh
gufo extension install /path/to/minimax-m31-gufo-extension --yes
gufo serve llm --model /path/to/MiniMax-M3.1-Flash-UD-IQ2_XXS-00001-of-00004.gguf -c 65536 -j 1
```

The build vendors ggml and compiles for several minutes (`CMAKE_BUILD_PARALLEL_LEVEL` limits the build jobs). It builds the CPU kernels for the CPU of the machine that runs the install, so install it on the machine that will serve it.

Provider options (`serve`, `prompt`, `chat`, `bench`):

| Option | Default | Range | Meaning |
| --- | --- | --- | --- |
| `--expert-cache-gib` | 40 | 0-120 | GPU memory for cached routed experts |
| `--prefill-ubatch` | 16384 | 1-32768 | Prompt tokens per prefill pass |

Tool calls use MiniMax's own syntax, which the extension registers as a Gufo tool dialect: every tag behind the `]<]minimax[>[` namespace token, each argument closed by a tag repeating its key (`]<]minimax[>[<city>Recife]<]minimax[>[</city>`), and one `<tool_call>` block holding every call. That per-key closer needs Gufo's `TaggedArguments` keyed closers (gufo-org/gufo#2016), so this needs Gufo 0.43.0 or later (the closers landed at extension API 0.3.97; 0.42.0 is 0.3.92).

Gufo 0.43.0 had three limits that the client sees. Gufo 0.44.0 fixes two of them (gufo-org/gufo#2185): it gives each untyped value the type in the tool's schema, as llama.cpp's MiniMax-M3 parser does. With no change in this extension, the string and number checks pass on 0.44.0 (2026-12-20).

- An array of objects can come back empty. The template teaches the model to write nested values as XML, but the grammar this extension builds has no XML spelling, so it admits only JSON inside the parameter's tags, and the model sometimes closes the array at once: a client gets `"attendees": []` for a two-person meeting (4 of 6 runs on 0.43.0), or `"edits": []` from Pi's `edit` tool (16 of 18 calls over two sessions; Pi rejects the call, and the model retries or rewrites the file with `write`). Objects and arrays of numbers came back right in every run. The parser reads both spellings. I opened gufo-org/gufo#2178 for an XML spelling in Gufo's grammar, and gufo-org/gufo#2185 added it in 0.44.0 as `TaggedArguments::xml_item`. This extension doesn't set it yet, so this limit stays. (On 0.44.0 the meeting came back with both people in the one run I did, but one run doesn't prove a limit that comes and goes. I haven't seen a Pi `edit` call on 0.44.0 yet.)
- Fixed in 0.44.0. A string argument that is a whole JSON object or array, or exactly `true` or `false`, is dropped by Gufo 0.43.0: writing a `.json` file through a `content` string, or a string parameter that is just `true`, fails: the client gets no call (with `tool_choice` naming the tool, an HTTP 502), and a streamed reply ends with Gufo's "streamed tool call did not complete safely" error, losing the calls after it. The native format has no type marker, and the dialect's parser gets no tool schemas from Gufo, so it can't tell that string from an object. Text that only starts with a bracket or a brace (an INI file's `[section]`) reaches the parameter as a string. I opened gufo-org/gufo#2177 for it. On 0.44.0, a `.json` file's content comes back as a string.
- Fixed in 0.44.0. On 0.43.0, a number comes back as a string: `{"days": "3"}` for an integer parameter. The native format writes numbers with no type marker, the dialect's parser gets no tool schemas from Gufo, and Gufo converts a string only when the schema's `const`/`enum` lists it. Pi converts such strings back for its own tools; a strict client may not. gufo-org/gufo#2177 covers this one too. On 0.44.0, `days` comes back as `3`, an integer.

Two limits of the native format, both inherited from the template. `true` and `false` are the only scalars it writes through `tojson`, so a boolean parameter reads back as a JSON boolean, and a string parameter whose whole value is the word `true` reads as one too, which Gufo 0.43.0 then drops (the limit above); every other value is text, and Gufo takes the JSON reading when the schema's `const`/`enum` lists it. And the grammar admits no text after a call: tagged arguments end the output, as for DeepSeek and Qwen.

### Containers: allow io_uring

If Gufo runs in a container (podman or Docker), its seccomp profile must allow `io_uring_setup` and `io_uring_register`. The default profiles block them. Gufo uses them to pin its prompt cache memory (see Gufo's `docs/internal/cache.md`), and without the pin the kernel keeps pausing the GPU queues (in my first test, a 200-token answer still hadn't finished after 29 minutes).

Copy the default profile (`/usr/share/containers/seccomp.json` for podman), add this rule to its `syscalls` list, and pass it with `--security-opt seccomp=/path/to/profile.json`:

```json
{ "names": ["io_uring_setup", "io_uring_register"], "action": "SCMP_ACT_ALLOW", "args": [] }
```

The container also needs `--ulimit memlock=-1:-1`.

### Images

Pass unsloth's vision projector to accept images:

```sh
gufo serve llm --model /path/to/MiniMax-M3.1-Flash-UD-IQ2_XXS-00001-of-00004.gguf --mmproj /path/to/mmproj-BF16.gguf -c 65536 -j 1
```

It adds 1.62 GiB of weights and a 147 MiB compute buffer to GPU memory. An image is resized (aspect kept, sides in multiples of 28 pixels) to 8 to 576 tokens (672 x 672 pixels at most), or to at most 324 tokens with `"detail": "low"`.

### Memory

With `-c 32768` and the default 40 GiB expert cache, the run above used about 62 GiB of GTT, and the rest of the RAM went to the page cache, which holds the GGUF. So, don't run other large models next to it. A session holds up to 32,768 positions by default (153,600 bytes each, 4.7 GiB). The engine allocates its compute buffer at load, sized for a full prefill pass at the end of the context, and Gufo checks `-j` sessions against the GPU memory left after that; on a unified-memory machine that memory is also the system's RAM, so stay well under the number of sessions it accepts.

### Expert cache and context

A bigger expert cache gives more hits, but on unified memory it also shrinks the page cache that holds the GGUF, and the context's rows and compute buffer take the same GPU memory. I measured these with Gufo 0.41.0, `--mmproj` and `-j 1`, at temperature 0: a 25,773-token prompt with 200 tokens out, and a 315-token prompt with 128 out (the short decode). The rows come from two test sessions (A, then B later the same day), and speeds moved between them, so compare rows within a session:

| Session | `--expert-cache-gib` | `-c` | Runs | Peak GTT | Prefill (tok/s) | Decode after the long prompt (tok/s) | Short decode (tok/s) | Cache hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 40 (default) | 32,768 | 4 | 65,953 MiB | 160.9 | 5.53 | 7.95 | 75.6 % |
| A | 50 | 32,768 | 2 | 76,205 MiB | 161.8 | 5.87 | 8.29 | 82.4 % |
| A | 60 | 32,768 | 2 | 86,459 MiB | 165.7 | 6.14 | 8.68 | 87.3 % |
| B | 40 (default) | 32,768 | 2 | 65,958 MiB | 173.1 | 5.20 | 6.52 | 64.0 % |
| B | 50 | 65,536 | 2 | 81,256 MiB | 157.1 | 4.68 | 6.14 | 72.3 % |
| B | 36 | 131,072 | 2 | 77,772 MiB | 164.6 | 3.54 | 5.17 | 60.2 % |

- At 32K, the cache barely changes prefill (a long prompt reads every expert of a layer anyway), and decode gains about 11 % from 40 to 60 GiB.
- At 64K, a 50 GiB cache was slower than the 40 GiB, 32K control of the same session (decode -10 % after the long prompt), even with more hits, and it peaks at 81 GiB. A 58,804-token prompt ran at 132.87 tok/s prefill, then 4.48 tok/s decode.
- 128K needs the cache cut to 36 GiB to stay under 78 GiB of GTT (the compute buffer grows from 3.57 to 4.69 GiB, and the session rows from 4.7 to 18.8 GiB). Decode drops by about a third (-32 % after the long prompt, -21 % short), and a 112,573-token prompt took 18.8 minutes (99.80 tok/s prefill, then 3.51 tok/s decode).
- In agent use, 128K cost more than that. In a Pi session on Gufo 0.44.0 (2026-12-28, at the model card's temperature 1.0 and top_p 0.95), replies over 100 tokens decoded at a median 1.19 tok/s (14 replies, prompts of 25,555 to 70,264 tokens). A Pi session that morning with `-c 65536` and the 40 GiB cache got 2.22 (23 replies, prompts of 19,911 to 47,056 tokens). At the prompt sizes both sessions share (25,555 to 47,056 tokens), the medians were 1.43 and 2.22.
- A long session also outgrows Gufo's default disk cache budget (`--cache-disk-bytes`, 8 GiB). At 153,600 bytes per position, that holds about 55,900 tokens. At 70,264 tokens, Gufo refused a 10.79 GB snapshot, so a restart would prefill the whole session again. I didn't test a larger budget.
- On this machine, the GPU driver failed twice at 78 to 84 GiB of GTT under memory pressure (once with llama.cpp streaming this model), and the trigger isn't known. So I keep streamed loads under about 78 GiB.

On 128 GB, I served it with `-c 65536` and the default 40 GiB cache until 2026-12-28. I didn't run the long-prompt protocol at that point: its peak was 69,938 MiB in a smoke test with an image, and the extra 32K of context only adds session rows (4.7 GiB) and 0.18 GiB of compute buffer. Since then, I serve it with `-c 131072 --expert-cache-gib 36`, so agent sessions compact less often, at the decode cost above.

## Diagnostics

These environment variables of the server process turn on diagnostics. None of them changes the output.

- `MM31_STATS`: every 50 decoded tokens, log where the time went (attention, experts, experts on the CPU, expert routing, admission waits, the time between calls) and the expert-cache hit rate.
- `MM31_CPU_THREADS=N`: threads for the experts computed on the CPU (default: half the hardware threads, at least 4).
- `MM31_NO_MERGE`: decode with separate attention and router graphs instead of one merged graph, for comparisons.
- `MM31_DEBUG`: log each layer's steps.
- `MM31_SUMS`: log the sum of every named intermediate tensor, to compare with llama.cpp's; `MM31_VALS` adds the first and last values of the first rows. Slow.

These belong to the prototype in `proto/`, which reads them itself; the extension compiles them out, so an inherited variable cannot change what the server returns. What the extension does read is `GGML_NO_BACKTRACE=1`, which stops the vendored ggml forking `gdb` into the server when a `GGML_ASSERT` or an uncaught exception ends the process.

## How it works

- Engine (`src/engine.cpp`): ggml (HIP) graphs per layer. Dense weights stay in GPU memory; routed experts (16.2 MiB each in `UD-IQ2_XXS`) stream from the memory-mapped GGUF through a per-layer cache in GPU memory. Prefill steps of 100 tokens or more stage the routed experts of a layer while 8 reader threads prefetch the next layer's uncached experts; shorter steps read only the experts they miss. Decode runs the cached experts on the GPU and the missed ones on the CPU at the same time, then adds the missed ones to the cache.
- Sparse attention: each query tile of 128 positions attends only to the blocks its indexer heads selected (top 16 blocks of 128 positions, plus the local block), gathered into one dense flash-attention call.
- Gufo runner (`src/runner.cpp`): continuation through Gufo's component cache (the keys, values and indexer keys of every layer, plus the last logits), the tokenizer (`src/tokenizer.cpp`, byte-level BPE) and the chat template (`src/chat_template.cpp`, a port of the model's Jinja template). Reasoning uses `<mm:think>` and `</mm:think>`: `--think on` opens it, `--think off` closes it in the prompt.

## Tests

`tests/run_cpu_tests.sh` runs CPU-only checks (no GPU) inside the `gufo-runtime` container, against references in `tests/data`. It takes the GGUF's first shard (the other shards must be next to it, because the configuration check reads the metadata of all of them, not the weights) and a build directory of this extension made with Gufo's SDK, which `tests/build_sdk.sh` creates (it builds only the vendored ggml libraries the checks link):

```sh
podman run --rm -v "$PWD":/ext:ro -v /path/to/model:/model:ro ghcr.io/gufo-org/toolboxes/gufo-runtime:0.41.0 sh -c \
  '/ext/tests/build_sdk.sh /tmp/build && /ext/tests/run_cpu_tests.sh /model/MiniMax-M3.1-Flash-UD-IQ2_XXS-00001-of-00004.gguf /tmp/build'
```

An optional third argument is a folder with `short.tokens`, `mid.tokens` and `long.tokens`: longer prompts as llama.cpp templates and tokenizes them, which `proto/ref.py` writes. With it, the checks also compare our template and tokenizer on those prompts.

What it checks:

- Configuration: the 23 hyperparameters in the GGUF equal the original `config.json` (MiniMaxAI/MiniMax-M3.1-Flash at `ce7f4df8`), and the probe refuses other architectures, partial indexers and other routing.
- Tokenizer: 24 corpus lines (scripts, emoji, code, whitespace runs) tokenize exactly like llama.cpp's `llama-tokenize`.
- Chat template: 10 conversations render to the same text and tokens as llama.cpp's Jinja engine running the model's template.
- Images: placeholders, image token ids and image sizes match llama.cpp's `mtmd`, and a request with more images than the context could hold is refused before any image is decoded.

`tests/make_references.sh` regenerates the tokenizer and chat template references from a CPU-only llama.cpp build, and `tests/make_config_expected.py` regenerates `tests/data/hf-config-expected.txt` from the original `config.json`.

`tests/run_vision_check.sh` compares the vision encoder (on the CPU) with llama.cpp's `mtmd` on four synthetic images. Linked against llama.cpp's own ggml, the rows are identical; on the vendored ggml (different BF16 kernels), the lowest row cosine similarity is 0.9988.

`tests/run_session_fit_check.sh` needs the GPU (run it in the container with the GPU devices, nothing else loaded, under a memory guard): one session must load with its compute buffer allocated at load, and Gufo must refuse 1,000 sessions at load.

`proto/` has the standalone prototype of the engine (`mm31.cpp`, from before it became a Gufo extension) and the scripts I used to compare it with llama.cpp (`ref.py`, `compare.py`). You don't need it to run the extension. To build it, pass `-DLLAMA_CPP_DIR=/path/to/llama.cpp` (it builds that checkout's ggml).

## Releases

- 1.0.0 (2026-12-28): the code of 0.2.1. The manifest now bounds the extension API below 0.3.139 (Gufo 0.45.0 is 0.3.138), so a later Gufo needs a new release, and [`docs/benchmarks.json`](docs/benchmarks.json) has `model-bench`'s numbers on Gufo 0.45.0 (depth 0 only).
- 0.2.1 (2026-12-18): tool calls work on Gufo 0.43.0. Several calls in one block come back as separate calls (they came back as one); the grammar lets the model write a second call (it had to close the block); a streamed call no longer leaks the closer into its arguments or ends with an unsafe-stream error; a reply cut by the token limit during a second call keeps the first one, as it was streamed; and a string argument that starts with a bracket or a brace but isn't JSON (an INI file) no longer makes Gufo drop the call. The manifest asks for extension API 0.3.111 (Gufo 0.43.0): the code needs only 0.3.97, but 0.43.0 is the Gufo I tested it on, and no release has the APIs in between. Needs Gufo 0.43.0 or later.
- 0.2.0 (2026-12-15): MiniMax's own tool-call syntax, registered as a Gufo tool dialect; needs a Gufo built from main after gufo-org/gufo#2016 (extension API 0.3.97).
- 0.1.1 (2026-12-15): the reviewer's non-blocking notes. The model sources are pinned and `models.lock.json` records every file's size and SHA-256; the vendored ggml's settings stay out of the CMake cache, so a second extension keeps its own; the diagnostics variables are compiled out of the module; and a ggml assert no longer forks `gdb` into the server.
- 0.1.0 (2026-12-13): first release.

## Licenses

MIT (`LICENSE`). Vendored code: ggml and llama.cpp's unicode tables, both MIT (`third_party/*/LICENSE`).

`tests/data/hf-config.json` and `tests/data/chat_template.jinja` are copies of MiniMax's files, and the template references in `tests/data` are rendered from that template. They are under the MiniMax Community License (`tests/data/LICENSE-MiniMax`), which allows non-commercial use only, and so are the model weights.
