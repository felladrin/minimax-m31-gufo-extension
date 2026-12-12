// Independent reference for the vision encoder: llama.cpp's mtmd (CPU) encodes
// one image with the minimax_m3 projector and writes the language-model rows
// it would feed the text model. Built against a CPU-only llama.cpp with the
// mtmd library.
//
// Usage: image_embd MODEL_FIRST_SHARD MMPROJ IMAGE.ppm OUT.f32 [fa]
//   IMAGE: binary PPM (P6, maxval 255), so both sides start from the same RGB8.
//   OUT: n_tokens x n_embd float32, row-major; prints "tokens N dim D".
//   fa: flash attention on (default off).
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gguf.h"
#include "llama.h"
#include "mtmd.h"

static bool ReadPpm(const char* path, unsigned& w, unsigned& h, std::vector<unsigned char>& rgb) {
  std::ifstream in(path, std::ios::binary);
  std::string magic;
  unsigned maxval = 0;
  if (!(in >> magic >> w >> h >> maxval) || magic != "P6" || maxval != 255) return false;
  in.get();
  rgb.resize(std::size_t{w} * h * 3);
  return static_cast<bool>(in.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size())));
}

// The rows' width; a vocab-only text model has no hyperparameters to read it from.
static int ProjectionDim(const char* mmproj) {
  gguf_context* g = gguf_init_from_file(mmproj, {true, nullptr});
  const int64_t id = g ? gguf_find_key(g, "clip.vision.projection_dim") : -1;
  const int dim = id >= 0 ? static_cast<int>(gguf_get_val_u32(g, id)) : 0;
  if (g) gguf_free(g);
  return dim;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: image_embd MODEL MMPROJ IMAGE.ppm OUT.f32 [fa]\n");
    return 2;
  }
  const bool fa = argc > 5 && std::strcmp(argv[5], "fa") == 0;
  llama_backend_init();
  auto mparams = llama_model_default_params();
  mparams.vocab_only = true;
  llama_model* model = llama_model_load_from_file(argv[1], mparams);
  if (!model) return 1;
  auto cparams = mtmd_context_params_default();
  cparams.use_gpu = false;
  cparams.n_threads = 16;
  cparams.warmup = false;
  cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
  mtmd_context* ctx = mtmd_init_from_file(argv[2], model, cparams);
  if (!ctx) return 1;
  unsigned w = 0, h = 0;
  std::vector<unsigned char> rgb;
  if (!ReadPpm(argv[3], w, h, rgb)) {
    std::fprintf(stderr, "bad PPM %s\n", argv[3]);
    return 1;
  }
  mtmd_bitmap* bitmap = mtmd_bitmap_init(w, h, rgb.data());
  const std::string prompt = std::string("x") + mtmd_default_marker();
  mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  const mtmd_bitmap* bitmaps[] = {bitmap};
  if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) return 1;
  for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
    const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, i);
    if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
    if (mtmd_encode_chunk(ctx, chunk) != 0) return 1;
    const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
    const int dim = ProjectionDim(argv[2]);
    if (dim <= 0) return 1;
    std::FILE* out = std::fopen(argv[4], "wb");
    if (!out || std::fwrite(mtmd_get_output_embd(ctx), sizeof(float) * dim, n, out) != n) return 1;
    std::fclose(out);
    std::printf("tokens %zu dim %d\n", n, dim);
  }
  mtmd_input_chunks_free(chunks);
  mtmd_bitmap_free(bitmap);
  mtmd_free(ctx);
  llama_model_free(model);
  return 0;
}
