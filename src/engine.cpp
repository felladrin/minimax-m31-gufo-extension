// MiniMax-M3.1-Flash engine: ggml (HIP) for the math, an own expert cache with
// slots in device memory for decode and a staging area for prefill, filled from two host areas
// that prefetch the next layer's experts,
// and MiniMax Sparse Attention (MSA) computed over the union of the selected blocks per
// 128-query tile instead of over the whole cache.
//
// Reference graph: llama.cpp src/models/minimax-m3.cpp (MIT). Validated against llama.cpp with
// real MSA (-np 1): greedy tokens and top-5 log-probabilities on 415, 4,860 and 25,773-token
// prompts (see the extension's docs). Moved here from the prototype (proto/mm31.cpp) with errors
// as exceptions and the key/value/indexer rows per session.

#include "engine.hpp"
#include "gguf_metadata.hpp"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "gguf.h"

#include <gufo/ext/experimental/host_allocations.hpp>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fstream>
#include <memory>
#include <span>
#include <map>
#include <mutex>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define HIP_OK(x)                                                                        \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess)                                                                \
      throw std::runtime_error(std::string("minimax-m31: HIP error ") +                  \
                               hipGetErrorString(e_) + " at " + __FILE__ + ":" +         \
                               std::to_string(__LINE__));                                \
  } while (0)

namespace gufo::models::minimax_m31::engine {

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] static void die(const std::string& m) { throw std::runtime_error("minimax-m31: " + m); }

// The MM31_* knobs belong to the prototype's driver, which keeps its own copies in
// proto/mm31.cpp. No build in this repository defines MM31_STANDALONE, so the module always
// compiles them out: an inherited variable must not change what the server returns, or how much
// of the machine it spends.
#ifdef MM31_STANDALONE
static const char* knob(const char* name) { return getenv(name); }
#else
static constexpr const char* knob(const char*) { return nullptr; }
#endif

// A failed GGML_ASSERT would otherwise print, walk the stack and fork gdb into the host process
// (ggml's own ggml_print_backtrace). This keeps the message and drops the debugger. It covers
// every ggml call the module makes: Load() runs before the vision encoder is built, and the
// host-side target links no ggml.
//
// An uncaught C++ exception still reaches the std::set_terminate handler ggml installs while it
// loads. That one is left alone on purpose: ggml chains only to whatever preceded it, so a
// handler here that skipped ggml's would also drop Gufo's own (serve_process.cpp
// ReportTerminationReason), trading the server's termination log for the fork.
static void abort_message(const char* message) { fprintf(stderr, "minimax-m31: %s\n", message); }

// ---------------------------------------------------------------------------------------------
// Model files

struct FileTensor {
  int file = -1;          // index into Model::fds
  uint64_t offset = 0;    // absolute byte offset in that file
  size_t bytes = 0;
  ggml_type type;
  int64_t ne[4] = {1, 1, 1, 1};
};

// Filled from the GGUF by ReadConfig (config.cpp).
struct Hparams {
  int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
  int n_ff = 0, n_ff_exp = 0, n_expert = 0, n_expert_used = 0, n_dense_lead = 0;
  int n_vocab = 0;
  float rms_eps = 0, rope_base = 0, w_scale = 0;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0, idx_blk = 0, idx_local = 0;
  int eos = 0;
};

static std::map<std::string, FileTensor> g_tensors;
static std::vector<int> g_fds;
static Hparams g_hp;

static void open_model(const std::string& first) {
  std::vector<std::string> shards;
  gguf_context* first_meta = nullptr;  // the first shard's metadata, read after every tensor
  std::smatch m;
  if (std::regex_match(first, m, std::regex(R"((.*)-00001-of-(\d{5})\.gguf)"))) {
    const int n = std::stoi(m[2]);
    for (int i = 1; i <= n; ++i) {
      char buf[32];
      snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, n);
      shards.push_back(m[1].str() + buf);
    }
  } else {
    shards.push_back(first);
  }
  for (size_t si = 0; si < shards.size(); ++si) {
    ggml_context* meta = nullptr;
    gguf_init_params p = {true, &meta};
    gguf_context* g = gguf_init_from_file(shards[si].c_str(), p);
    if (!g) die("cannot read " + shards[si]);
    int fd = open(shards[si].c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + shards[si]);
    g_fds.push_back(fd);
    const size_t data = gguf_get_data_offset(g);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
      const char* name = gguf_get_tensor_name(g, i);
      ggml_tensor* t = ggml_get_tensor(meta, name);
      FileTensor ft;
      ft.file = (int)si;
      ft.offset = data + gguf_get_tensor_offset(g, i);
      ft.bytes = gguf_get_tensor_size(g, i);
      ft.type = gguf_get_tensor_type(g, i);
      for (int d = 0; d < 4; ++d) ft.ne[d] = t->ne[d];
      g_tensors[name] = ft;
    }
    if (si == 0)
      first_meta = g;
    else
      gguf_free(g);
    ggml_free(meta);
  }
  std::string error;
  const auto cfg = ReadConfig(GgmlMetadata(first_meta, [](std::string_view name) {
                                auto it = g_tensors.find(std::string(name));
                                std::vector<std::uint64_t> dims;
                                if (it != g_tensors.end())
                                  for (int d = 0; d < 4; ++d) dims.push_back((uint64_t)it->second.ne[d]);
                                return dims;
                              }),
                              &error);
  gguf_free(first_meta);
  if (!cfg) die(error);
  Hparams& h = g_hp;
  h.n_layer = cfg->n_layer;
  h.n_embd = cfg->n_embd;
  h.n_head = cfg->n_head;
  h.n_head_kv = cfg->n_head_kv;
  h.head_dim = cfg->head_dim;
  h.n_rot = cfg->n_rot;
  h.n_ff = cfg->n_ff;
  h.n_ff_exp = cfg->n_ff_exp;
  h.n_expert = cfg->n_expert;
  h.n_expert_used = cfg->n_expert_used;
  h.n_dense_lead = cfg->n_dense_lead;
  h.n_vocab = cfg->n_vocab;
  h.rms_eps = cfg->rms_eps;
  h.rope_base = cfg->rope_base;
  h.w_scale = cfg->w_scale;
  h.idx_heads = cfg->idx_heads;
  h.idx_dim = cfg->idx_dim;
  h.idx_topk = cfg->idx_topk;
  h.idx_blk = cfg->idx_blk;
  h.idx_local = cfg->idx_local;
  h.eos = cfg->eos;
}

static const FileTensor& ft(const std::string& name) {
  auto it = g_tensors.find(name);
  if (it == g_tensors.end()) die("missing tensor " + name);
  return it->second;
}

static void pread_all(int fd, void* dst, size_t n, uint64_t off) {
  char* p = (char*)dst;
  while (n) {
    ssize_t r = pread(fd, p, n, (off_t)off);
    if (r <= 0) die("short read");
    p += r;
    n -= (size_t)r;
    off += (uint64_t)r;
  }
}

// ---------------------------------------------------------------------------------------------
// Backend and resident weights

static ggml_backend_t g_be;

struct Layer {
  // wq, wk and wv as one matrix, and the indexer's q and k projections as another: rows concatenated at load, so a
  // token costs one mat-vec for each (kbench/mmv.cpp, 2026-12-29: 182 us against 192 for wq, wk, wv apart; 93.5
  // against 101 for the projections), with the same per-row results
  ggml_tensor *attn_norm, *wqkv, *wo, *q_norm, *k_norm, *ffn_norm;
  ggml_tensor *iqk, *iq_norm, *ik_norm;
  ggml_tensor *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;              // dense lead
  ggml_tensor *gate_inp = nullptr, *probs_b = nullptr;                                 // router
  ggml_tensor *gate_sh = nullptr, *up_sh = nullptr, *down_sh = nullptr;                // shared expert
  ggml_tensor *kc, *vc, *ic;                                                           // caches
  bool moe = false;
};

static ggml_tensor* g_tok_embd;
static ggml_tensor* g_out_norm;
static ggml_tensor* g_output;
static std::vector<Layer> g_layers;

static ggml_context* g_wctx;
struct WeightLoad {
  ggml_tensor* t;
  const FileTensor* f;
  size_t at;  // byte offset in t
};
static std::vector<WeightLoad> g_wload;

static ggml_tensor* wt(const std::string& name) {
  const FileTensor& f = ft(name);
  ggml_tensor* t = ggml_new_tensor(g_wctx, f.type, 4, f.ne);
  ggml_set_name(t, name.c_str());
  g_wload.push_back({t, &f, 0});
  return t;
}

// Several 2-D weights of one type and width as one tensor, their rows in the given order.
static ggml_tensor* wcat(const std::vector<std::string>& names) {
  const FileTensor& f0 = ft(names[0]);
  int64_t rows = 0;
  for (const std::string& n : names) {
    const FileTensor& f = ft(n);
    if (f.type != f0.type || f.ne[0] != f0.ne[0] || f.ne[2] != 1 || f.ne[3] != 1)
      die("cannot concatenate " + n + " with " + names[0] + ": type or shape differs");
    rows += f.ne[1];
  }
  ggml_tensor* t = ggml_new_tensor_2d(g_wctx, f0.type, f0.ne[0], rows);
  ggml_set_name(t, (names[0] + "+").c_str());
  size_t at = 0;
  for (const std::string& n : names) {
    const FileTensor& f = ft(n);
    if (f.bytes != (size_t)f.ne[1] * ggml_row_size(f.type, f.ne[0])) die("unexpected byte size of " + n);
    g_wload.push_back({t, &f, at});
    at += (size_t)f.ne[1] * t->nb[1];
  }
  return t;
}

static int g_ctx = 32768;
static size_t g_resident_bytes = 0, g_staging_bytes = 0;

static void load_weights() {
  ggml_init_params ip = {ggml_tensor_overhead() * 4096, nullptr, true};
  g_wctx = ggml_init(ip);
  const Hparams& h = g_hp;
  g_tok_embd = wt("token_embd.weight");
  g_out_norm = wt("output_norm.weight");
  g_output = wt("output.weight");
  g_layers.resize(h.n_layer);
  for (int l = 0; l < h.n_layer; ++l) {
    Layer& L = g_layers[l];
    std::string p = "blk." + std::to_string(l) + ".";
    L.attn_norm = wt(p + "attn_norm.weight");
    L.wqkv = wcat({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
    L.wo = wt(p + "attn_output.weight");
    L.q_norm = wt(p + "attn_q_norm.weight");
    L.k_norm = wt(p + "attn_k_norm.weight");
    L.ffn_norm = wt(p + "ffn_norm.weight");
    L.iqk = wcat({p + "indexer.q_proj.weight", p + "indexer.k_proj.weight"});
    L.iq_norm = wt(p + "indexer.q_norm.weight");
    L.ik_norm = wt(p + "indexer.k_norm.weight");
    if (l < h.n_dense_lead) {
      L.ffn_gate = wt(p + "ffn_gate.weight");
      L.ffn_up = wt(p + "ffn_up.weight");
      L.ffn_down = wt(p + "ffn_down.weight");
    } else {
      L.moe = true;
      L.gate_inp = wt(p + "ffn_gate_inp.weight");
      L.probs_b = wt(p + "exp_probs_b.bias");
      L.gate_sh = wt(p + "ffn_gate_shexp.weight");
      L.up_sh = wt(p + "ffn_up_shexp.weight");
      L.down_sh = wt(p + "ffn_down_shexp.weight");
    }
  }
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g_wctx, g_be);
  if (!buf) die("cannot allocate resident weights");
  g_resident_bytes += ggml_backend_buffer_get_size(buf);
  fprintf(stderr, "minimax-m31: resident weights %.2f GiB\n", ggml_backend_buffer_get_size(buf) / 1073741824.0);
  std::vector<char> tmp(64ull << 20);
  for (auto& [t, f, at] : g_wload) {
    size_t done = 0;
    while (done < f->bytes) {
      size_t n = std::min(tmp.size(), f->bytes - done);
      pread_all(g_fds[f->file], tmp.data(), n, f->offset + done);
      ggml_backend_tensor_set(t, tmp.data(), at + done, n);
      done += n;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Expert store: per MoE layer, `slots` device slots per piece (decode), plus two staging areas
// of every expert of a layer (prefill), filled from pinned host buffers read by worker threads.

struct ExpertLayer {
  const FileTensor* f[3];   // gate, up, down
  size_t eb[3];             // bytes per expert per piece
  ggml_tensor* slot[3];     // [.., .., S] device slots
  ggml_tensor* vex[3];      // [.., .., S + g_nstage]: the slots, then a staging area mapped behind them (init_experts)
  std::vector<int> slot_of; // expert -> slot or -1
  std::vector<int> expert_of; // slot -> expert or -1
  std::vector<double> score;  // per slot
  std::vector<float> scale[3];  // per-expert weight scale per piece, empty when the type has none
};

static std::vector<ExpertLayer> g_ex;  // indexed by layer (dense layers unused)
static int g_slots = 0;

struct Stats {
  uint64_t uses = 0, hits = 0, bytes_read = 0;
  double io_wait = 0;
} g_st;

// Prefetch: a worker reads every listed expert of a layer into a pinned host area.
struct HostArea {
  char* mem = nullptr;
  size_t size = 0;
  int layer = -1;
  std::vector<int> experts;          // experts present (all pieces)
  std::vector<size_t> pos;           // offset of expert e's pieces in mem, or SIZE_MAX
  std::atomic<bool> ready{false};
};

static HostArea g_host[2];
// Every host buffer the GPU reads comes from here: anonymous pages with a long-term pin. hipHostMalloc pages
// and pageable copies (including from the mapped GGUF) stay movable, and each compaction or swap of them evicts
// all of the process's GPU queues (Gufo src/runtime/hip/host_allocations.hpp).
static gufo::hip::HostAllocations g_pinned;
static char* g_one = nullptr;      // one expert, for misses read on the forward thread
static char* g_adm_one = nullptr;  // one expert, for the admission worker
static char* g_up_ring = nullptr;  // graph inputs (upload_inputs)
static constexpr size_t kUpRing = 32u << 20;
static std::thread g_pref;

static void read_expert_into(const ExpertLayer& X, int e, char* dst) {
  size_t o = 0;
  for (int p = 0; p < 3; ++p) {
    pread_all(g_fds[X.f[p]->file], dst + o, X.eb[p], X.f[p]->offset + (uint64_t)e * X.eb[p]);
    o += X.eb[p];
  }
}

static size_t expert_bytes(const ExpertLayer& X) { return X.eb[0] + X.eb[1] + X.eb[2]; }

static void prefetch_start(int area, int layer, const std::vector<int>& experts) {
  if (g_pref.joinable()) g_pref.join();
  HostArea& A = g_host[area];
  A.ready = false;
  A.layer = layer;
  A.experts = experts;
  g_pref = std::thread([&A, layer]() {
    const ExpertLayer& X = g_ex[layer];
    const size_t eb = expert_bytes(X);
    A.pos.assign(g_hp.n_expert, SIZE_MAX);
    // eight readers over the list
    std::atomic<size_t> next{0};
    std::vector<std::thread> rd;
    for (int r = 0; r < 8; ++r)
      rd.emplace_back([&]() {
        for (size_t i; (i = next++) < A.experts.size();) {
          int e = A.experts[i];
          read_expert_into(X, e, A.mem + i * eb);
        }
      });
    for (auto& t : rd) t.join();
    for (size_t i = 0; i < A.experts.size(); ++i) A.pos[A.experts[i]] = i * eb;
    A.ready = true;
  });
}

static void prefetch_wait() {
  double t = now_s();
  if (g_pref.joinable()) g_pref.join();
  g_st.io_wait += now_s() - t;
}

static size_t g_slot_bytes = 0, g_stage_bytes = 0;
static int g_nstage = 0;  // staging positions behind each layer's slots: the experts a sweep finds uncached
static constexpr int kStageAreas = 1;  // staging areas, every kStageAreas-th MoE layer maps the same one

static void init_experts(double cache_gib) {
  const Hparams& h = g_hp;
  g_ex.resize(h.n_layer);
  size_t per_expert_max = 0, stage_max = 0, sum_eb = 0;
  int n_moe = 0;
  for (int l = h.n_dense_lead; l < h.n_layer; ++l) {
    ExpertLayer& X = g_ex[l];
    std::string p = "blk." + std::to_string(l) + ".";
    X.f[0] = &ft(p + "ffn_gate_exps.weight");
    X.f[1] = &ft(p + "ffn_up_exps.weight");
    X.f[2] = &ft(p + "ffn_down_exps.weight");
    static const char* const kPiece[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    for (int i = 0; i < 3; ++i) {
      X.eb[i] = X.f[i]->bytes / h.n_expert;
      // NVFP4 pieces (unsloth's UD-IQ3_S has them in three down projections) carry one F32 scale per expert,
      // which ggml requires as the matmul's weight scale.
      auto s = g_tensors.find(p + kPiece[i] + ".scale");
      if (s != g_tensors.end()) {
        if (s->second.type != GGML_TYPE_F32 || s->second.bytes != (size_t)h.n_expert * sizeof(float))
          die(p + kPiece[i] + ".scale: expected " + std::to_string(h.n_expert) + " F32 values");
        X.scale[i].resize(h.n_expert);
        pread_all(g_fds[s->second.file], (char*)X.scale[i].data(), s->second.bytes, s->second.offset);
      } else if (ggml_needs_scale(X.f[i]->type)) {
        die(p + kPiece[i] + ".weight is " + ggml_type_name(X.f[i]->type) + " but has no .scale tensor");
      }
    }
    per_expert_max = std::max(per_expert_max, expert_bytes(X));
    stage_max = std::max(stage_max, expert_bytes(X) * h.n_expert);
    sum_eb += expert_bytes(X);
    ++n_moe;
  }
  g_slots = std::max(h.n_expert_used, (int)std::min<double>(h.n_expert, cache_gib * 1073741824.0 / (double)sum_eb));
  // Each layer's pieces live in one virtual range: its g_slots slots (its own memory), then a staging area for the
  // routed experts a prefill sweep finds uncached, shared by the layers. A sweep reads cached experts in their slots;
  // copying them to a staging area first took 8.5 ms per layer for 53 of them (kbench/stagecp), and a mapped range
  // reads as fast as hipMalloc memory (kbench/vmm: 241 against 242 GB/s), both on gfx1151, 2026-12-29.
  g_nstage = h.n_expert - g_slots;
  hipMemAllocationProp prop = {};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = 0;
  size_t gran = 0;
  HIP_OK(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum));
  size_t stage_eb[3] = {0, 0, 0};
  for (int l = h.n_dense_lead; l < h.n_layer; ++l)
    for (int p = 0; p < 3; ++p) stage_eb[p] = std::max(stage_eb[p], g_ex[l].eb[p]);
  size_t stage_sz[3];
  hipMemGenericAllocationHandle_t stage_h[kStageAreas][3];
  for (int p = 0; p < 3; ++p) {
    stage_sz[p] = ((size_t)g_nstage * stage_eb[p] + gran - 1) / gran * gran;
    for (int a = 0; a < kStageAreas && g_nstage > 0; ++a) {
      HIP_OK(hipMemCreate(&stage_h[a][p], stage_sz[p], &prop, 0));
      g_stage_bytes += stage_sz[p];
    }
  }
  hipMemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = hipMemAccessFlagsProtReadWrite;
  ggml_context* sctx = ggml_init({ggml_tensor_overhead() * 1024, nullptr, true});
  int moe_i = 0;
  for (int l = h.n_dense_lead; l < h.n_layer; ++l) {
    ExpertLayer& X = g_ex[l];
    const int area = moe_i++ % kStageAreas;
    for (int p = 0; p < 3; ++p) {
      const size_t sb = (size_t)g_slots * X.eb[p], vsz = sb + (g_nstage > 0 ? stage_sz[p] : 0);
      if (sb % gran) die("an expert piece of layer " + std::to_string(l) + " is not a whole number of mapping pages");
      hipMemGenericAllocationHandle_t hs;
      HIP_OK(hipMemCreate(&hs, sb, &prop, 0));
      char* va = nullptr;
      HIP_OK(hipMemAddressReserve((void**)&va, vsz, 0, nullptr, 0));
      HIP_OK(hipMemMap(va, sb, 0, hs, 0));
      if (g_nstage > 0) HIP_OK(hipMemMap(va + sb, stage_sz[p], 0, stage_h[area][p], 0));
      HIP_OK(hipMemSetAccess(va, vsz, &acc, 1));
      g_slot_bytes += sb;
      ggml_backend_buffer_t buf = ggml_backend_cuda_buffer_from_device_ptr(0, va, vsz);
      X.vex[p] = ggml_new_tensor_3d(sctx, X.f[p]->type, X.f[p]->ne[0], X.f[p]->ne[1], g_slots + g_nstage);
      X.slot[p] = ggml_new_tensor_3d(sctx, X.f[p]->type, X.f[p]->ne[0], X.f[p]->ne[1], g_slots);
      if ((size_t)X.vex[p]->nb[2] != X.eb[p]) die("an expert tensor's stride does not match its size");
      for (ggml_tensor* t : {X.vex[p], X.slot[p]}) {
        t->buffer = buf;
        t->data = va;
      }
    }
    X.slot_of.assign(h.n_expert, -1);
    X.expert_of.assign(g_slots, -1);
    X.score.assign(g_slots, 0.0);
  }
  for (int a = 0; a < 2; ++a) {
    g_host[a].size = stage_max;
    HIP_OK(g_pinned.Allocate(&g_host[a].mem, stage_max));
  }
  HIP_OK(g_pinned.Allocate(&g_one, per_expert_max));
  HIP_OK(g_pinned.Allocate(&g_adm_one, per_expert_max));
  HIP_OK(g_pinned.Allocate(&g_up_ring, kUpRing));
  g_staging_bytes = g_stage_bytes + 2 * stage_max + 2 * per_expert_max + kUpRing;
  fprintf(stderr, "minimax-m31: expert cache: %d slots per layer (%.2f GiB), staging %d experts (%.2f GiB), pinned host %.2f GiB\n",
          g_slots, g_slot_bytes / 1073741824.0, g_nstage, g_stage_bytes / 1073741824.0, 2 * stage_max / 1073741824.0);
  (void)n_moe;
}

static char* tdata(ggml_tensor* t, size_t off) { return (char*)t->data + off; }

// Decode/small-batch path: make every routed expert resident in a slot; returns slot ids.
static void route_to_slots(int l, const std::vector<int32_t>& ids, std::vector<int32_t>& slot_ids) {
  ExpertLayer& X = g_ex[l];
  const int n = (int)ids.size();
  std::vector<char> need(g_hp.n_expert, 0);
  for (int i = 0; i < n; ++i) need[ids[i]] = 1;
  std::vector<int> miss;
  for (int e = 0; e < g_hp.n_expert; ++e) {
    if (!need[e]) continue;
    ++g_st.uses;
    if (X.slot_of[e] >= 0) {
      ++g_st.hits;
    } else {
      miss.push_back(e);
    }
  }
  // decayed use count; victims are the lowest-scoring slots not needed now
  for (int e = 0; e < g_hp.n_expert; ++e)
    if (need[e] && X.slot_of[e] >= 0) X.score[X.slot_of[e]] = X.score[X.slot_of[e]] * 0.98 + 1.0;
  if (!miss.empty()) {
    std::vector<int> order(g_slots);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      bool fa = X.expert_of[a] < 0, fb = X.expert_of[b] < 0;
      if (fa != fb) return fa;
      return X.score[a] < X.score[b];
    });
    size_t vi = 0;
    const size_t eb = expert_bytes(X);
    // pinned scratch for the misses: prefill areas are idle outside a sweep and hold a whole layer
    if (g_pref.joinable()) die("expert slots filled during a sweep");
    char* tmp_data = g_host[0].mem;
    double t0 = now_s();
    std::atomic<size_t> next{0};
    std::vector<std::thread> rd;
    for (int r = 0; r < std::min<int>(8, (int)miss.size()); ++r)
      rd.emplace_back([&]() {
        for (size_t i; (i = next++) < miss.size();) read_expert_into(X, miss[i], tmp_data + i * eb);
      });
    for (auto& t : rd) t.join();
    g_st.io_wait += now_s() - t0;
    g_st.bytes_read += eb * miss.size();
    for (size_t i = 0; i < miss.size(); ++i) {
      int s;
      do {
        s = order[vi++];
      } while (X.expert_of[s] >= 0 && need[X.expert_of[s]]);
      if (X.expert_of[s] >= 0) X.slot_of[X.expert_of[s]] = -1;
      X.expert_of[s] = miss[i];
      X.slot_of[miss[i]] = s;
      X.score[s] = 1.0;
      size_t o = 0;
      for (int p = 0; p < 3; ++p) {
        HIP_OK(hipMemcpyAsync(tdata(X.slot[p], (size_t)s * X.eb[p]), tmp_data + i * eb + o, X.eb[p], hipMemcpyHostToDevice, 0));
        o += X.eb[p];
      }
    }
  }
  HIP_OK(hipDeviceSynchronize());
  slot_ids.resize(n);
  for (int i = 0; i < n; ++i) slot_ids[i] = X.slot_of[ids[i]];
}

// Prefill (and a batch too wide for the slots): every routed expert of layer l must be in X.vex. A cached one is read
// in its slot. A missed one fills an empty slot if there is one (nothing routed lives there); the others go to the
// staging positions behind the slots, and those the cache rule admits over a used slot are copied into it after the
// expert graph (admit_staged), since that slot's expert may be routed in this layer too. The admission order and rule
// are those of the earlier staging, which copied every routed expert to a staging area. `pos` receives each route's
// position in X.vex, and `held` the expert at each position for this layer's expert graph (-1 where none is routed):
// a slot taken by a later admission still holds its old expert until admit_staged.
struct StagedAdmit {
  int slot, at;
};
static std::vector<StagedAdmit> fill_staging(int l, const std::vector<int32_t>& ids, int host_area,
                                             std::vector<int32_t>& pos, std::vector<int>& held) {
  // host_area < 0: nothing was prefetched for this layer; misses are read now
  ExpertLayer& X = g_ex[l];
  std::vector<int> cnt(g_hp.n_expert, 0);
  for (int32_t e : ids) cnt[e]++;
  HostArea* H = host_area >= 0 ? &g_host[host_area] : nullptr;
  if (H) {
    prefetch_wait();
    if (H->layer != l) die("prefetch area holds the wrong layer");
  }
  std::vector<int> where(g_hp.n_expert, -1);
  std::vector<int> misses;
  for (int e = 0; e < g_hp.n_expert; ++e) {
    if (!cnt[e]) continue;
    ++g_st.uses;
    if (X.slot_of[e] >= 0) {
      ++g_st.hits;
      const int s = X.slot_of[e];
      where[e] = s;
      X.score[s] = X.score[s] * 0.98 + std::min(cnt[e], 64) / 16.0;
    } else {
      misses.push_back(e);
    }
  }
  auto upload = [&](int e, int at) {
    const bool now = !H || H->pos[e] == SIZE_MAX;  // not prefetched
    if (now) read_expert_into(X, e, g_one);
    size_t o = now ? 0 : H->pos[e];
    for (int p = 0; p < 3; ++p) {
      char* dst = tdata(X.vex[p], (size_t)at * X.eb[p]);
      if (now) HIP_OK(hipMemcpy(dst, g_one + o, X.eb[p], hipMemcpyHostToDevice));
      else HIP_OK(hipMemcpyAsync(dst, H->mem + o, X.eb[p], hipMemcpyHostToDevice, 0));
      o += X.eb[p];
    }
    g_st.bytes_read += expert_bytes(X);
  };
  // admit misses that were used more than the weakest cached expert
  std::sort(misses.begin(), misses.end(), [&](int x, int y) { return cnt[x] > cnt[y]; });
  std::vector<StagedAdmit> later;
  int staged = 0;
  bool admitting = true;
  for (int e : misses) {
    int victim = -1;
    double best = 1e300;
    const double sc = std::min(cnt[e], 64) / 16.0;
    if (admitting) {
      for (int s = 0; s < g_slots; ++s) {
        if (X.expert_of[s] < 0) { victim = s; best = -1; break; }
        if (X.score[s] < best) { best = X.score[s]; victim = s; }
      }
      if (best >= 0 && best >= sc) admitting = false;
    }
    if (admitting && best < 0) {
      where[e] = victim;
      upload(e, victim);
    } else {
      if (staged == g_nstage) die("more uncached experts than staging positions in layer " + std::to_string(l));
      where[e] = g_slots + staged++;
      upload(e, where[e]);
      if (admitting) later.push_back({victim, where[e]});
    }
    if (admitting) {
      if (X.expert_of[victim] >= 0) X.slot_of[X.expert_of[victim]] = -1;
      X.expert_of[victim] = e;
      X.slot_of[e] = victim;
      X.score[victim] = sc;
    }
  }
  HIP_OK(hipDeviceSynchronize());
  pos.resize(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) pos[i] = where[ids[i]];
  held.assign(g_slots + g_nstage, -1);
  for (int e = 0; e < g_hp.n_expert; ++e)
    if (where[e] >= 0) held[where[e]] = e;
  return later;
}

// After layer l's expert graph: the staged experts admitted over used slots go into those slots.
static void admit_staged(int l, const std::vector<StagedAdmit>& later) {
  if (later.empty()) return;
  ExpertLayer& X = g_ex[l];
  for (const StagedAdmit& a : later)
    for (int p = 0; p < 3; ++p)
      HIP_OK(hipMemcpyAsync(tdata(X.vex[p], (size_t)a.slot * X.eb[p]), tdata(X.vex[p], (size_t)a.at * X.eb[p]), X.eb[p],
                            hipMemcpyDeviceToDevice, 0));
  HIP_OK(hipDeviceSynchronize());
}

static std::vector<int> uncached(int l) {
  std::vector<int> v;
  for (int e = 0; e < g_hp.n_expert; ++e)
    if (g_ex[l].slot_of[e] < 0) v.push_back(e);
  return v;
}

// ---------------------------------------------------------------------------------------------
// Persistent activations

static ggml_tensor *g_x, *g_cur, *g_w;
static ggml_tensor* g_q_step;  // the step's roped queries in the current graph (build_A), read by sparse_attn
static int g_tmax = 8192;

static void init_acts() {
  const Hparams& h = g_hp;
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
  g_x = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, g_tmax);
  g_cur = ggml_new_tensor_2d(c, GGML_TYPE_F32, h.n_embd, g_tmax);
  g_w = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, h.n_expert_used, g_tmax);
  ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, g_be);
  if (!buf) die("cannot allocate activations");
  g_resident_bytes += ggml_backend_buffer_get_size(buf);
}

static ggml_tensor* cols(ggml_context* c, ggml_tensor* t, int T) {
  if (ggml_n_dims(t) == 2) return ggml_view_2d(c, t, t->ne[0], T, t->nb[1], 0);
  return ggml_view_3d(c, t, t->ne[0], t->ne[1], T, t->nb[1], t->nb[2], 0);
}

static ggml_tensor* norm(ggml_context* c, ggml_tensor* x, ggml_tensor* w) {
  return ggml_mul(c, ggml_rms_norm(c, x, g_hp.rms_eps), w);
}

static ggml_tensor* rope(ggml_context* c, ggml_tensor* x, ggml_tensor* pos) {
  return ggml_rope_ext(c, x, pos, nullptr, g_hp.n_rot, GGML_ROPE_TYPE_NEOX, 0, g_hp.rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

// A graph under construction with its host inputs.
struct G {
  ggml_context* c = nullptr;
  ggml_cgraph* gf = nullptr;
  std::vector<std::pair<ggml_tensor*, std::vector<char>>> inputs;
  explicit G(size_t nodes = 8192) {
    c = ggml_init({ggml_tensor_overhead() * nodes * 2 + ggml_graph_overhead_custom(nodes, false), nullptr, true});
    gf = ggml_new_graph_custom(c, nodes, false);
  }
  ~G() { ggml_free(c); }
  template <class T>
  ggml_tensor* in(ggml_type type, std::vector<int64_t> ne, const std::vector<T>& data) {
    ggml_tensor* t = ggml_new_tensor(c, type, (int)ne.size(), ne.data());
    ggml_set_input(t);
    std::vector<char> b(data.size() * sizeof(T));
    memcpy(b.data(), data.data(), b.size());
    if (b.size() != ggml_nbytes(t)) die("input size mismatch");
    inputs.push_back({t, std::move(b)});
    return t;
  }
  void expand(ggml_tensor* t) { ggml_build_forward_expand(gf, t); }
  std::vector<std::pair<std::string, ggml_tensor*>> dbg;
  void sum(const std::string& name, ggml_tensor* t) {
    if (!knob("MM31_SUMS")) return;
    if (t->type != GGML_TYPE_F32) t = ggml_cast(c, t, GGML_TYPE_F32);
    if (!ggml_is_contiguous(t)) t = ggml_cont(c, t);
    ggml_set_output(t);
    expand(t);
    dbg.push_back({name, t});
  }
};

static ggml_gallocr_t g_alloc;
static std::vector<ggml_tensor*> g_ids_parts;  // router outputs of the last B graph

// ggml_get_rows always declares an F32 result, but the HIP kernel also writes F16: gather the
// keys and values straight into F16 instead of gathering F32 and casting.
static ggml_tensor* get_rows_f16(ggml_context* c, ggml_tensor* a, ggml_tensor* rows) {
  ggml_tensor* t = ggml_get_rows(c, a, rows);
  t->type = GGML_TYPE_F16;
  t->nb[0] = ggml_type_size(GGML_TYPE_F16);
  for (int i = 1; i < GGML_MAX_DIMS; ++i) t->nb[i] = t->nb[i - 1] * t->ne[i - 1];
  return t;
}

// HIP launches some row-wise kernels (argsort, top-k) with one grid row per tensor row, at most
// 65535; per-query ops on the indexer run over chunks of this many tokens.
static constexpr int kRowChunk = 8192;

// Hybrid decode: routed experts that are not in a GPU slot are computed on the CPU, straight
// from the memory-mapped model files (page cache), while the GPU computes the cached ones. On a
// unified-memory machine this reads each missed expert once instead of copying it twice.
static ggml_backend_t g_cpu;
static ggml_gallocr_t g_cpu_alloc;
static std::vector<char*> g_maps;
static std::vector<std::array<ggml_tensor*, 3>> g_cpu_ex;  // per layer: gate, up, down in the maps

static void init_cpu_experts() {
  g_cpu = ggml_backend_cpu_init();
  if (!g_cpu) die("no CPU backend");
  const char* nt = knob("MM31_CPU_THREADS");
  const int n_cpu_threads = nt ? atoi(nt) : (int)std::max(4u, std::thread::hardware_concurrency() / 2);
  ggml_backend_cpu_set_n_threads(g_cpu, n_cpu_threads);
  g_cpu_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu));
  std::vector<ggml_backend_buffer_t> bufs;
  for (int fd : g_fds) {
    struct stat st;
    if (fstat(fd, &st) != 0) die("fstat failed");
    void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) die("mmap failed");
    g_maps.push_back((char*)m);
    bufs.push_back(ggml_backend_cpu_buffer_from_ptr(m, (size_t)st.st_size));
  }
  ggml_context* c = ggml_init({ggml_tensor_overhead() * 1024, nullptr, true});
  g_cpu_ex.assign(g_hp.n_layer, {nullptr, nullptr, nullptr});
  for (int l = g_hp.n_dense_lead; l < g_hp.n_layer; ++l) {
    for (int p = 0; p < 3; ++p) {
      const FileTensor* f = g_ex[l].f[p];
      ggml_tensor* t = ggml_new_tensor_3d(c, f->type, f->ne[0], f->ne[1], f->ne[2]);
      if (ggml_backend_tensor_alloc(bufs[f->file], t, g_maps[f->file] + f->offset) != GGML_STATUS_SUCCESS)
        die("cannot map an expert tensor");
      g_cpu_ex[l][p] = t;
    }
  }
}


// Decode-time admission: after a layer's experts ran, a worker copies the experts the CPU just
// computed (now in the page cache) into the weakest GPU slots of that layer, so later tokens hit.
// A layer's copies finish before that layer's next expert graph (admit_wait).
struct Admission {
  int layer, expert, slot;
};
static std::mutex g_adm_mu;
static std::condition_variable g_adm_cv;
static std::vector<Admission> g_adm_queue;
static std::vector<int> g_adm_pending;  // per layer: queued or running copies
static bool g_adm_stop = false;
static std::thread g_adm_thread;
static hipStream_t g_adm_stream;
static int g_adm_per_layer = Options{}.admit_per_layer;  // Load sets it from the caller's Options

static void admit_worker() {
  HIP_OK(hipSetDevice(0));
  for (;;) {
    Admission a;
    {
      std::unique_lock<std::mutex> lk(g_adm_mu);
      g_adm_cv.wait(lk, [] { return g_adm_stop || !g_adm_queue.empty(); });
      if (g_adm_stop && g_adm_queue.empty()) return;
      a = g_adm_queue.front();
      g_adm_queue.erase(g_adm_queue.begin());
    }
    ExpertLayer& X = g_ex[a.layer];
    // through a pinned buffer: a copy straight from the mapping lets HIP register file-backed pages
    size_t o = 0;
    for (int p = 0; p < 3; ++p) {
      const FileTensor* f = X.f[p];
      std::memcpy(g_adm_one + o, g_maps[f->file] + f->offset + (uint64_t)a.expert * X.eb[p], X.eb[p]);
      HIP_OK(hipMemcpyAsync(tdata(X.slot[p], (size_t)a.slot * X.eb[p]), g_adm_one + o, X.eb[p], hipMemcpyHostToDevice,
                            g_adm_stream));
      o += X.eb[p];
    }
    HIP_OK(hipStreamSynchronize(g_adm_stream));
    {
      std::lock_guard<std::mutex> lk(g_adm_mu);
      --g_adm_pending[a.layer];
    }
    g_adm_cv.notify_all();
  }
}

static double g_t_admit = 0;  // forward thread waiting for admissions
static void admit_wait(int l) {
  const double t = now_s();
  std::unique_lock<std::mutex> lk(g_adm_mu);
  g_adm_cv.wait(lk, [l] { return g_adm_pending[l] == 0; });
  g_t_admit += now_s() - t;
}

// madvise(MADV_WILLNEED) over a decode step's missed experts, off the forward thread: the call took 187-205 us per
// expert whose pages were not cached (12 us when they were), and the expert graph and the CPU misses start meanwhile
// (kbench/d2h, 2026-12-29). Advice for an expert already computed is harmless.
static std::mutex g_adv_mu;
static std::condition_variable g_adv_cv;
static std::vector<std::pair<void*, size_t>> g_adv_queue;
static bool g_adv_stop = false;
static std::thread g_adv_thread;

static void advise_worker() {
  std::vector<std::pair<void*, size_t>> work;
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(g_adv_mu);
      g_adv_cv.wait(lk, [] { return g_adv_stop || !g_adv_queue.empty(); });
      if (g_adv_stop) return;
      work.swap(g_adv_queue);
    }
    for (const auto& [p, n] : work) madvise(p, n, MADV_WILLNEED);
    work.clear();
  }
}

static void admit_init() {
  g_adm_pending.assign(g_hp.n_layer, 0);
  HIP_OK(hipStreamCreateWithFlags(&g_adm_stream, hipStreamNonBlocking));
  g_adm_thread = std::thread(admit_worker);
  g_adv_thread = std::thread(advise_worker);
}

// Graph inputs go up through a pinned ring, copied on the backend's stream: a plain tensor_set copies from pageable
// memory and then waits for the copy, a round trip per input (several per layer, every step).
static size_t g_up_off = 0;

static void upload_inputs(G& g) {
  for (auto& [t, b] : g.inputs) {
    if (b.size() > kUpRing / 2) {  // a large prefill input: wait for the stream, then a plain copy
      ggml_backend_synchronize(g_be);
      ggml_backend_tensor_set(t, b.data(), 0, b.size());
      continue;
    }
    if (g_up_off + b.size() > kUpRing) {  // the stream has read the ring when it is idle
      ggml_backend_synchronize(g_be);
      g_up_off = 0;
    }
    memcpy(g_up_ring + g_up_off, b.data(), b.size());
    ggml_backend_tensor_set_async(g_be, t, g_up_ring + g_up_off, 0, b.size());
    g_up_off += (b.size() + 255) & ~(size_t)255;
  }
}

static void run_async(G& g) {
  if (!ggml_gallocr_alloc_graph(g_alloc, g.gf)) die("graph allocation failed");
  upload_inputs(g);
  if (ggml_backend_graph_compute_async(g_be, g.gf) != GGML_STATUS_SUCCESS) die("graph compute failed");
}

static void run_cpu(G& g) {
  if (!ggml_gallocr_alloc_graph(g_cpu_alloc, g.gf)) die("CPU graph allocation failed");
  for (auto& [t, b] : g.inputs) ggml_backend_tensor_set(t, b.data(), 0, b.size());
  if (ggml_backend_graph_compute(g_cpu, g.gf) != GGML_STATUS_SUCCESS) die("CPU graph compute failed");
}

static void run(G& g) {
  if (!ggml_gallocr_alloc_graph(g_alloc, g.gf)) die("graph allocation failed");
  upload_inputs(g);
  if (ggml_backend_graph_compute(g_be, g.gf) != GGML_STATUS_SUCCESS) die("graph compute failed");
  for (auto& [name, t] : g.dbg) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    double sm = 0;
    for (float f : v) sm += f;
    fprintf(stderr, "SUM %-16s %lld x %lld x %lld = %.6f\n", name.c_str(), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], sm);
    if (knob("MM31_VALS"))
      for (int64_t r = 0; r < std::min<int64_t>(5, ggml_nelements(t) / t->ne[0]); ++r)
        fprintf(stderr, "    [%.4f %.4f %.4f ... %.4f %.4f %.4f]\n", v[r * t->ne[0]], v[r * t->ne[0] + 1], v[r * t->ne[0] + 2],
                v[r * t->ne[0] + t->ne[0] - 3], v[r * t->ne[0] + t->ne[0] - 2], v[r * t->ne[0] + t->ne[0] - 1]);
  }
}

// ---------------------------------------------------------------------------------------------
// Layer pieces

struct Step {
  int p0 = 0, T = 0;
  std::vector<int32_t> pos;
};

// A: attention inputs, cache writes, indexer block selection. The selected blocks ([K, Hd, T],
// in token chunks) are output tensors appended to idx_parts.
static void build_A(G& g, int l, const Step& s, ggml_tensor* x, ggml_tensor* pos, int& K,
                            std::vector<ggml_tensor*>& idx_parts) {
  const Hparams& h = g_hp;
  Layer& L = g_layers[l];
  ggml_context* c = g.c;
  const int T = s.T;
  ggml_tensor* cur = norm(c, x, L.attn_norm);
  const std::string sl = "-" + std::to_string(l);
  g.sum("attn_norm" + sl, cur);
  ggml_tensor* qkv = ggml_mul_mat(c, L.wqkv, cur);  // [q | k | v, T]
  const size_t fs = ggml_element_size(qkv), hs = (size_t)h.head_dim * fs;
  ggml_tensor* q = ggml_view_3d(c, qkv, h.head_dim, h.n_head, T, hs, qkv->nb[1], 0);
  g.sum("Qcur_normed" + sl, norm(c, q, L.q_norm));
  q = rope(c, norm(c, q, L.q_norm), pos);
  g.sum("Qcur_rope" + sl, q);
  g_q_step = q;
  ggml_tensor* k = ggml_view_3d(c, qkv, h.head_dim, h.n_head_kv, T, hs, qkv->nb[1], hs * h.n_head);
  k = rope(c, norm(c, k, L.k_norm), pos);
  ggml_tensor* v = ggml_view_3d(c, qkv, h.head_dim, h.n_head_kv, T, hs, qkv->nb[1], hs * (h.n_head + h.n_head_kv));
  g.sum("Kcur_rope" + sl, k);
  g.sum("Vcur" + sl, v);
  g.expand(ggml_cpy(c, k, ggml_view_3d(c, L.kc, h.head_dim, h.n_head_kv, T, L.kc->nb[1], L.kc->nb[2], (size_t)s.p0 * L.kc->nb[2])));
  g.expand(ggml_cpy(c, v, ggml_view_3d(c, L.vc, h.head_dim, h.n_head_kv, T, L.vc->nb[1], L.vc->nb[2], (size_t)s.p0 * L.vc->nb[2])));
  ggml_tensor* iqk = ggml_mul_mat(c, L.iqk, cur);  // [iq | ik, T]
  const size_t is = (size_t)h.idx_dim * ggml_element_size(iqk);
  ggml_tensor* iq_raw = ggml_view_3d(c, iqk, h.idx_dim, h.idx_heads, T, is, iqk->nb[1], 0);
  // per-head ops over [*, 4, T] run in token chunks (one grid row per head and token, at most 65535)
  ggml_tensor* iq = nullptr;
  for (int t0 = 0; t0 < T; t0 += kRowChunk) {
    const int tc = std::min(kRowChunk, T - t0);
    // a single chunk is the whole (contiguous) tensor: no copy
    ggml_tensor* part = tc == T ? iq_raw : ggml_cont(c, ggml_view_3d(c, iq_raw, h.idx_dim, h.idx_heads, tc, iq_raw->nb[1], iq_raw->nb[2], (size_t)t0 * iq_raw->nb[2]));
    ggml_tensor* pp = ggml_view_1d(c, pos, tc, (size_t)t0 * pos->nb[0]);
    part = rope(c, norm(c, part, L.iq_norm), pp);
    iq = iq ? ggml_concat(c, iq, part, 2) : part;
  }
  ggml_tensor* ik = ggml_view_3d(c, iqk, h.idx_dim, 1, T, is, iqk->nb[1], is * h.idx_heads);
  ik = rope(c, norm(c, ik, L.ik_norm), pos);
  g.expand(ggml_cpy(c, ggml_reshape_2d(c, ik, h.idx_dim, T), ggml_view_2d(c, L.ic, h.idx_dim, T, L.ic->nb[1], (size_t)s.p0 * L.ic->nb[1])));
  const int blk = h.idx_blk;
  const int n_ps = (s.p0 + T + blk - 1) / blk * blk;
  const int nblk = n_ps / blk;
  K = std::min(h.idx_topk, nblk);
  ggml_tensor* ikp = ggml_view_2d(c, L.ic, h.idx_dim, n_ps, L.ic->nb[1], 0);
  // block scores [nblk, Hd, T] in one kernel (third_party/ggml/src/ggml-cuda/mm31.cuh): the block maxima of the indexer
  // scores, the forced local blocks at 1e30 and the future blocks at -inf; only the past blocks are scored
  ggml_tensor* args[3] = {iq, ikp, pos};
  ggml_tensor* bsc = ggml_custom_4d(c, GGML_TYPE_F32, nblk, h.idx_heads, T, 1, args, 3, nullptr, 1, (void*)"mm31_index_blockmax");
  bsc->op_params[GGML_INTERNAL_OP_PARAMS] = h.idx_local;
  for (int t0 = 0; t0 < T; t0 += kRowChunk) {
    const int tc = std::min(kRowChunk, T - t0);
    ggml_tensor* part = tc == T ? bsc : ggml_cont(c, ggml_view_3d(c, bsc, nblk, h.idx_heads, tc, bsc->nb[1], bsc->nb[2], (size_t)t0 * bsc->nb[2]));
    ggml_tensor* idx = ggml_top_k(c, part, K);  // [K, Hd, tc], a new contiguous tensor
    ggml_set_output(idx);
    g.expand(idx);
    idx_parts.push_back(idx);
  }
}

// After attention: output projection, residual, then the dense FFN (leading layers) or the router,
// whose expert ids leave through g_ids_parts. o is the attention output, [D * n_head, T].
static void post_attn(G& g, int l, const Step& s, ggml_tensor* x, ggml_tensor* o) {
  const Hparams& h = g_hp;
  Layer& L = g_layers[l];
  ggml_context* c = g.c;
  const int T = s.T, D = h.head_dim, Hd = h.n_head_kv;
  if (knob("MM31_SUMS") && s.p0 == 0) {
    // reference: standard GQA flash attention over positions 0..T-1 with a causal mask
    ggml_tensor* qs = ggml_permute(c, g_q_step, 0, 2, 1, 3);  // [D, T, 64]
    ggml_tensor* ks = ggml_permute(c, ggml_view_3d(c, L.kc, D, Hd, T, L.kc->nb[1], L.kc->nb[2], 0), 0, 2, 1, 3);
    ggml_tensor* vs = ggml_permute(c, ggml_view_3d(c, L.vc, D, Hd, T, L.vc->nb[1], L.vc->nb[2], 0), 0, 2, 1, 3);
    std::vector<float> cm((size_t)T * T, 0.0f);
    for (int i = 0; i < T; ++i) for (int j = i + 1; j < T; ++j) cm[(size_t)i * T + j] = -INFINITY;
    ggml_tensor* m = ggml_cast(c, g.in(GGML_TYPE_F32, {T, T}, cm), GGML_TYPE_F16);
    ggml_tensor* oref = ggml_flash_attn_ext(c, qs, ks, vs, m, 1.0f / sqrtf((float)D), 0.0f, 0.0f);
    ggml_prec_set_acc(oref, GGML_PREC_F32);
    oref = ggml_reshape_2d(c, oref, D * h.n_head, T);
    g.sum("oref-" + std::to_string(l), oref);
    g.sum("odiff-" + std::to_string(l), ggml_abs(c, ggml_sub(c, oref, o)));
    g.sum("woref-" + std::to_string(l), ggml_mul_mat(c, L.wo, oref));
  }
  ggml_tensor* wo_out = ggml_mul_mat(c, L.wo, o);
  g.sum("wo_out-" + std::to_string(l), wo_out);
  g.sum("resid-" + std::to_string(l), x);
  // In place: x is a view of g_x (forward() adds pending rows into it in place too), so g_x holds the FFN input from
  // here on and the expert graph adds into it (build_C), with no copies through a separate buffer. Every read of x
  // above comes earlier in the graph. Each add keeps its operands (only their order changes, and IEEE addition is
  // commutative), so the results are bit-identical to those of the copies.
  ggml_tensor* ffn_inp = ggml_add_inplace(c, x, wo_out);
  ggml_tensor* cur = norm(c, ffn_inp, L.ffn_norm);
  const std::string sl = "-" + std::to_string(l);
  g.sum("kqv_out" + sl, o);
  g.sum("ffn_inp" + sl, ffn_inp);
  if (!L.moe) {
    ggml_tensor* up = ggml_mul_mat(c, L.ffn_up, cur);
    ggml_tensor* gate = ggml_mul_mat(c, L.ffn_gate, cur);
    ggml_tensor* y = ggml_mul_mat(c, L.ffn_down, ggml_swiglu_oai(c, gate, up, Config::kSwigluAlpha, Config::kSwigluLimit));
    g.sum("ffn_out" + sl, y);
    ggml_tensor* out = ggml_add_inplace(c, ffn_inp, y);
    g.sum("l_out" + sl, out);
    g.expand(out);
    return;
  }
  g.expand(ggml_cpy(c, cur, cols(c, g_cur, T)));
  // router in token chunks (get_rows over [4, T] routes launches one grid row per route)
  std::vector<ggml_tensor*> ids_parts;
  for (int t0 = 0; t0 < T; t0 += kRowChunk) {
    const int tc = std::min(kRowChunk, T - t0);
    ggml_tensor* cc = ggml_view_2d(c, cur, h.n_embd, tc, cur->nb[1], (size_t)t0 * cur->nb[1]);
    ggml_tensor* logits = ggml_mul_mat(c, L.gate_inp, cc);  // [n_expert, tc]
    ggml_tensor* probs = ggml_sigmoid(c, logits);
    // The op order of llama.cpp's build_moe_ffn: the HIP backend fuses sigmoid, bias, top-k, weights, normalization
    // and scale into one kernel (third_party/ggml/src/ggml-cuda/topk-moe.cu, fusion.cu) when the nodes match it.
    ggml_tensor* sel = ggml_argsort_top_k(c, ggml_add(c, probs, L.probs_b), h.n_expert_used);  // [4, tc], a view
    ggml_tensor* w = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, h.n_expert, tc), sel);    // [1, 4, tc]
    w = ggml_reshape_2d(c, w, h.n_expert_used, tc);
    w = ggml_div(c, w, ggml_clamp(c, ggml_sum_rows(c, w), 6.103515625e-5f, INFINITY));
    w = ggml_reshape_3d(c, w, 1, h.n_expert_used, tc);
    w = ggml_scale(c, w, h.w_scale);
    g.expand(ggml_cpy(c, w, ggml_view_3d(c, g_w, 1, h.n_expert_used, tc, g_w->nb[1], g_w->nb[2], (size_t)t0 * g_w->nb[2])));
    // the top-k view strides over the whole sort; the host reads a contiguous copy
    ggml_tensor* ids = ggml_cont(c, sel);
    if (t0 == 0) {
      g.sum("ffn_moe_probs" + sl, probs);
      g.sum("ffn_moe_topk" + sl, ids);
      g.sum("ffn_moe_weights_scaled" + sl, w);
    }
    ggml_set_output(ids);
    g.expand(ids);
    ids_parts.push_back(ids);
  }
  g_ids_parts = ids_parts;
}

// Attention of the step's queries in one kernel (third_party/ggml/src/ggml-cuda/mm31.cuh): each query attends to the blocks
// build_A selected for it, read from the cache in place. Returns [D * n_head, T].
static ggml_tensor* sparse_attn(G& g, int l, const Step& s, ggml_tensor* pos, const std::vector<ggml_tensor*>& idx_parts) {
  const Hparams& h = g_hp;
  Layer& L = g_layers[l];
  ggml_context* c = g.c;
  const int T = s.T, D = h.head_dim;
  const float scale = 1.0f / sqrtf((float)D);
  // one op over every token chunk's selections, so the output needs no concatenation
  std::vector<ggml_tensor*> args = {ggml_view_3d(c, g_q_step, D, h.n_head, T, g_q_step->nb[1], g_q_step->nb[2], 0), L.kc, L.vc,
                                    ggml_view_1d(c, pos, T, 0)};
  args.insert(args.end(), idx_parts.begin(), idx_parts.end());
  GGML_ASSERT(args.size() <= GGML_MAX_SRC);
  ggml_tensor* o = ggml_custom_4d(c, GGML_TYPE_F32, D, h.n_head, T, 1, args.data(), (int)args.size(), nullptr, 1, (void*)"mm31_sparse_attn");
  memcpy(&o->op_params[GGML_INTERNAL_OP_PARAMS], &scale, sizeof scale);
  return ggml_reshape_2d(c, o, D * h.n_head, T);
}

// C: routed experts from `exps` (slots or staging) with remapped ids, shared expert, residual. `held` names the expert
// at each position of `exps` (-1 for none), for the NVFP4 weight scales.
static void build_C(G& g, int l, int T, ggml_tensor* const exps[3], const std::vector<int32_t>& slot_ids,
                    const std::vector<int>& held, const std::vector<float>* w_host = nullptr) {
  const Hparams& h = g_hp;
  // routes per token: every routed expert, or with host weights as many as given (0 when every route missed)
  const int nr = w_host ? (int)(w_host->size() / T) : h.n_expert_used;
  if (slot_ids.size() != (size_t)nr * T) die("build_C: route count mismatch");
  Layer& L = g_layers[l];
  ggml_context* c = g.c;
  // tokens in chunks: mul_mat_id launches one grid row per (token, expert) route, at most 65535
  for (int t0 = 0; t0 < T; t0 += kRowChunk) {
    const int tc = std::min(kRowChunk, T - t0);
    auto colv = [&](ggml_tensor* t) {
      if (ggml_n_dims(t) == 2) return ggml_view_2d(c, t, t->ne[0], tc, t->nb[1], (size_t)t0 * t->nb[1]);
      return ggml_view_3d(c, t, t->ne[0], t->ne[1], tc, t->nb[1], t->nb[2], (size_t)t0 * t->nb[2]);
    };
    ggml_tensor* cur = colv(g_cur);
    ggml_tensor* moe = nullptr;
    if (nr > 0) {
    std::vector<int32_t> part(slot_ids.begin() + (size_t)t0 * nr, slot_ids.begin() + (size_t)(t0 + tc) * nr);
    ggml_tensor* ids = g.in(GGML_TYPE_I32, {nr, tc}, part);
    ggml_tensor* cur3 = ggml_reshape_3d(c, cur, h.n_embd, 1, tc);
    const ExpertLayer& X = g_ex[l];
    auto mm = [&](int p, ggml_tensor* x) {
      if (X.scale[p].empty()) return ggml_mul_mat_id(c, exps[p], x, ids);
      if (held.size() != (size_t)exps[p]->ne[2]) die("build_C: expert map size mismatch");
      std::vector<float> sc(held.size());
      for (size_t i = 0; i < sc.size(); ++i)
        sc[i] = held[i] >= 0 ? X.scale[p][held[i]] : 0.0f;  // a position with no expert is never routed with a nonzero weight
      return ggml_mul_mat_id_ext(c, exps[p], x, ids, g.in(GGML_TYPE_F32, {(int64_t)sc.size()}, sc), nullptr);
    };
    ggml_tensor* up = mm(1, cur3);    // [3072, 4, tc]
    ggml_tensor* gate = mm(0, cur3);
    ggml_tensor* act = ggml_swiglu_oai(c, gate, up, Config::kSwigluAlpha, Config::kSwigluLimit);
    ggml_tensor* down = mm(2, act);   // [6144, 4, tc]
    ggml_tensor* wt;
    if (w_host) {
      std::vector<float> wp(w_host->begin() + (size_t)t0 * nr, w_host->begin() + (size_t)(t0 + tc) * nr);
      wt = g.in(GGML_TYPE_F32, {1, nr, tc}, wp);
    } else {
      wt = colv(g_w);
    }
    down = ggml_mul(c, down, wt);
    for (int i = 0; i < nr; ++i) {
      ggml_tensor* vi = ggml_view_2d(c, down, h.n_embd, tc, down->nb[2], (size_t)i * down->nb[1]);
      moe = moe ? ggml_add(c, moe, vi) : vi;
    }
    }
    ggml_tensor* su = ggml_mul_mat(c, L.up_sh, cur);
    ggml_tensor* sg = ggml_mul_mat(c, L.gate_sh, cur);
    ggml_tensor* sh = ggml_mul_mat(c, L.down_sh, ggml_swiglu_oai(c, sg, su, Config::kSwigluAlpha, Config::kSwigluLimit));
    ggml_tensor* y = ggml_add_inplace(c, colv(g_x), moe ? ggml_add(c, moe, sh) : sh);  // g_x holds the FFN input
    if (t0 == 0) {
      const std::string sl = "-" + std::to_string(l);
      if (moe) g.sum("ffn_moe_out" + sl, moe);
      g.sum("ffn_shexp" + sl, sh);
      g.sum("l_out" + sl, y);
    }
    g.expand(y);
  }
}

// ---------------------------------------------------------------------------------------------
// One forward step over T tokens at positions p0..p0+T-1; returns last-token logits.

// Prefill steps of at least this many tokens prefetch every uncached expert of the next layer (8 readers)
// instead of reading their misses on the forward thread. Measured 2026-12-12 (40 GiB cache, per step):
// 64 tokens 5-11 s without the prefetch, 11-20 s with it; 100 tokens 14-16 s against 12 s; 228 tokens
// 18-26 s against 12 s.
static int g_sweep = 100;
static bool g_dbg = knob("MM31_DEBUG") != nullptr;
#define DBG(...) do { if (g_dbg) { fprintf(stderr, __VA_ARGS__); fflush(stderr); } } while (0)
static double g_t_graph = 0, g_t_experts = 0, g_tA = 0, g_tC = 0, g_t_cpu = 0;

// DSpark feature capture (SetFeatureCapture).
static ggml_tensor* g_cap_feat = nullptr;
static std::vector<int> g_cap_layers;
static int g_cap_max = 0, g_cap_rows = 0;

// n_logits > 1 is a speculative verify batch (Forward).
static std::vector<float> forward(const std::vector<int32_t>& toks, int p0, std::span<const InputRows> rows = {},
                                  int n_logits = 1) {
  const Hparams& h = g_hp;
  Step s;
  s.p0 = p0;
  s.T = (int)toks.size();
  const int T = s.T;
  for (int t = 0; t < T; ++t) s.pos.push_back(p0 + t);
  const bool sweep = T >= g_sweep;
  const bool verify = n_logits > 1;
  // The batch's last `cap` rows of `x` ([n_embd, T]) into the capture blocks of `layer`.
  const int cap = g_cap_feat ? std::min(T, g_cap_max) : 0;
  g_cap_rows = 0;
  auto capture = [&](G& g, int layer, ggml_tensor* x) {
    for (size_t j = 0; j < g_cap_layers.size(); ++j) {
      if (cap == 0 || g_cap_layers[j] != layer) continue;
      ggml_tensor* src = ggml_view_2d(g.c, x, h.n_embd, cap, x->nb[1], (size_t)(T - cap) * x->nb[1]);
      ggml_tensor* dst = ggml_view_2d(g.c, g_cap_feat, h.n_embd, cap, g_cap_feat->nb[1], j * h.n_embd * sizeof(float));
      g.expand(ggml_cpy(g.c, src, dst));
    }
  };
  // embeddings
  {
    G g;
    ggml_tensor* ids = g.in(GGML_TYPE_I32, {T}, toks);
    ggml_tensor* e = ggml_get_rows(g.c, g_tok_embd, ids);
    g.sum("embd", e);
    g.expand(ggml_cpy(g.c, e, cols(g.c, g_x, T)));
    run(g);
  }
  // Image rows overwrite their placeholders' embeddings. run() has finished the
  // embedding graph and tensor_set is synchronous, so the order does not depend
  // on how the backend schedules graph nodes.
  for (const InputRows& r : rows) {
    if (r.first < 0 || r.count <= 0 || r.first + r.count > T || !r.rows) die("input rows outside the batch");
    ggml_backend_tensor_set(g_x, r.rows, (size_t)r.first * g_x->nb[1], (size_t)r.count * h.n_embd * sizeof(float));
  }
  int host_area = 0;
  std::vector<float> pending;  // CPU-computed expert output still to add to the hidden state
  if (sweep) prefetch_start(host_area, h.n_dense_lead, uncached(h.n_dense_lead));
  for (int l = 0; l < h.n_layer; ++l) {
    DBG("layer %d A\n", l);
    double t0 = now_s();
    double ta = now_s();
    std::vector<int32_t> ids_host;
    {
      // one graph for attention and router
      int K = 0;
      G g;
      ggml_tensor* pos = g.in(GGML_TYPE_I32, {T}, s.pos);
      std::vector<ggml_tensor*> parts;
      ggml_tensor* xin = cols(g.c, g_x, T);
      if (!pending.empty()) {
        // in place: post_attn adds the attention output into g_x through this view
        xin = ggml_add_inplace(g.c, xin, g.in(GGML_TYPE_F32, {h.n_embd, T}, pending));
        pending.clear();
      }
      capture(g, l, xin);
      build_A(g, l, s, xin, pos, K, parts);
      ggml_tensor* o = sparse_attn(g, l, s, pos, parts);
      g_ids_parts.clear();
      post_attn(g, l, s, xin, o);
      run(g);
      if (!g_ids_parts.empty()) {
        ids_host.resize((size_t)h.n_expert_used * T);
        size_t off = 0;
        for (ggml_tensor* p : g_ids_parts) {
          ggml_backend_tensor_get(p, ids_host.data() + off, 0, ggml_nbytes(p));
          off += ggml_nelements(p);
        }
      }
      g_tA += now_s() - ta;
    }

    g_t_graph += now_s() - t0;
    if (!g_layers[l].moe) continue;
    DBG("layer %d experts\n", l);
    double t1 = now_s();
    std::vector<int32_t> slot_ids;
    std::vector<StagedAdmit> staged_admits;
    std::vector<int> held;  // the expert at each position of exps (build_C)
    ggml_tensor* exps[3];
    admit_wait(l);
    int distinct = 0;
    {
      std::vector<char> seen(h.n_expert, 0);
      for (int32_t e : ids_host) distinct += !seen[e]++;
    }
    if (sweep || distinct > g_slots - h.n_expert_used) {
      staged_admits = fill_staging(l, ids_host, sweep ? host_area : -1, slot_ids, held);
      for (int p = 0; p < 3; ++p) exps[p] = g_ex[l].vex[p];
      if (sweep) {
        host_area ^= 1;
        if (l + 1 < h.n_layer) prefetch_start(host_area, l + 1, uncached(l + 1));
      }
    } else if (T == 1 || verify) {
      // cached experts on the GPU, missed ones on the CPU from the mapped files, concurrently (a decode step, and a
      // speculative verify batch, whose few tokens would otherwise wait for every miss to be copied to a slot)
      ExpertLayer& X = g_ex[l];
      const int nu = h.n_expert_used;
      std::vector<float> cur_h((size_t)h.n_embd * T), w_h((size_t)nu * T);
      ggml_backend_tensor_get(g_cur, cur_h.data(), 0, cur_h.size() * 4);
      ggml_backend_tensor_get(g_w, w_h.data(), 0, w_h.size() * 4);
      std::vector<float> w_gpu = w_h;
      // missed experts in order of first use, each with its routes as (token, weight)
      std::vector<std::pair<int, std::vector<std::pair<int, float>>>> miss;
      std::vector<int> miss_of(h.n_expert, -1);
      std::vector<char> seen(h.n_expert, 0);
      std::vector<std::pair<void*, size_t>> advise;
      slot_ids.assign((size_t)nu * T, 0);
      for (int t = 0; t < T; ++t)
        for (int k = 0; k < nu; ++k) {
          const size_t r = (size_t)t * nu + k;
          const int e = ids_host[r];
          ++g_st.uses;
          if (X.slot_of[e] >= 0) {
            ++g_st.hits;
            slot_ids[r] = X.slot_of[e];
            if (!seen[e]++) X.score[X.slot_of[e]] = X.score[X.slot_of[e]] * 0.98 + 1.0;
            continue;
          }
          w_gpu[r] = 0.0f;
          if (miss_of[e] < 0) {
            miss_of[e] = (int)miss.size();
            miss.push_back({e, {}});
            for (int p = 0; p < 3; ++p) {
              const FileTensor* f = X.f[p];
              const uintptr_t a = (uintptr_t)(g_maps[f->file] + f->offset + (uint64_t)e * X.eb[p]);
              const uintptr_t pg = a & ~(uintptr_t)4095;
              advise.push_back({(void*)pg, X.eb[p] + (a - pg)});
            }
            g_st.bytes_read += expert_bytes(X);
          }
          miss[miss_of[e]].second.push_back({t, w_h[r]});
        }
      if (!advise.empty()) {
        {
          std::lock_guard<std::mutex> lk(g_adv_mu);
          g_adv_queue.insert(g_adv_queue.end(), advise.begin(), advise.end());
        }
        g_adv_cv.notify_one();
      }
      for (int p = 0; p < 3; ++p) exps[p] = X.slot[p];
      g_t_experts += now_s() - t1;
      double t2 = now_s();
      admit_wait(l);
      G gg;
      if (T == 1) {
        // A decode step's missed routes are left out of the GPU graph. Running them as slot 0 with weight 0 gave the
        // same logits bit for bit but read one more expert per miss, and that traffic slowed the CPU misses running
        // beside it (measured 2026-12-29 at 25.8K depth, same hit rates: 3.84 s of CPU misses per 50 tokens against
        // 1.96 s, decode 7.12 tok/s against 8.47-8.88).
        std::vector<int32_t> hit_slots;
        std::vector<float> hit_w;
        for (int k = 0; k < nu; ++k)
          if (X.slot_of[ids_host[k]] >= 0) {
            hit_slots.push_back(slot_ids[k]);
            hit_w.push_back(w_h[k]);
          }
        build_C(gg, l, T, exps, hit_slots, X.expert_of, &hit_w);
      } else
      build_C(gg, l, T, exps, slot_ids, X.expert_of, &w_gpu);
      run_async(gg);
      if (!miss.empty()) {
        double tc0 = now_s();
        G cg(T == 1 ? 1024 : 1024 + 16 * miss.size());
        ggml_tensor* xh = cg.in(GGML_TYPE_F32, {h.n_embd, T}, cur_h);
        ggml_tensor* acc = nullptr;    // one token: the sum of its missed experts
        std::vector<ggml_tensor*> ys;  // several: each missed expert's weighted output for its tokens
        for (const auto& [e, routes] : miss) {
          auto v = [&](int p) {
            ggml_tensor* t = g_cpu_ex[l][p];
            return ggml_view_2d(cg.c, t, t->ne[0], t->ne[1], t->nb[1], (size_t)e * t->nb[2]);
          };
          auto mm = [&](int p, ggml_tensor* x) {
            if (X.scale[p].empty()) return ggml_mul_mat(cg.c, v(p), x);
            return ggml_mul_mat_ext(cg.c, v(p), x, cg.in(GGML_TYPE_F32, {1}, std::vector<float>{X.scale[p][e]}), nullptr);
          };
          ggml_tensor* x = xh;
          if (T > 1) {
            std::vector<int32_t> tok;
            for (const auto& rt : routes) tok.push_back(rt.first);
            x = ggml_get_rows(cg.c, xh, cg.in(GGML_TYPE_I32, {(int64_t)tok.size()}, tok));
          }
          ggml_tensor* gt = mm(0, x);
          ggml_tensor* ut = mm(1, x);
          ggml_tensor* y = mm(2, ggml_swiglu_oai(cg.c, gt, ut, Config::kSwigluAlpha, Config::kSwigluLimit));
          if (T == 1) {
            y = ggml_scale(cg.c, y, routes[0].second);
            acc = acc ? ggml_add(cg.c, acc, y) : y;
            continue;
          }
          std::vector<float> w;
          for (const auto& rt : routes) w.push_back(rt.second);
          y = ggml_mul(cg.c, y, cg.in(GGML_TYPE_F32, {1, (int64_t)w.size()}, w));
          ggml_set_output(y);
          cg.expand(y);
          ys.push_back(y);
        }
        if (acc) {
          ggml_set_output(acc);
          cg.expand(acc);
        }
        run_cpu(cg);
        pending.assign((size_t)h.n_embd * T, 0.0f);
        if (acc) {
          ggml_backend_tensor_get(acc, pending.data(), 0, pending.size() * 4);
        } else {
          // per token in route order, as its own decode step would add them
          std::vector<std::vector<float>> out(miss.size());
          for (size_t i = 0; i < miss.size(); ++i) {
            out[i].resize((size_t)h.n_embd * miss[i].second.size());
            ggml_backend_tensor_get(ys[i], out[i].data(), 0, out[i].size() * 4);
          }
          std::vector<size_t> next(miss.size(), 0);
          for (int t = 0; t < T; ++t)
            for (int k = 0; k < nu; ++k) {
              const int i = miss_of[ids_host[(size_t)t * nu + k]];
              if (i < 0) continue;  // a cached expert, computed on the GPU
              if (next[i] >= miss[i].second.size() || miss[i].second[next[i]].first != t)
                die("verify batch: missed expert routes out of order");
              const float* y = out[i].data() + next[i]++ * h.n_embd;
              float* d = pending.data() + (size_t)t * h.n_embd;
              for (int c = 0; c < h.n_embd; ++c) d[c] += y[c];
            }
        }
        g_t_cpu += now_s() - tc0;
      }
      ggml_backend_synchronize(g_be);
      // admit up to g_adm_per_layer of the missed experts into this layer's weakest unused slots
      // A decode miss is admitted only if the same expert of this layer also missed within the last 10 decode steps.
      // Each admission copies 16 MiB from the page cache through a pinned buffer to the GPU (64 MiB of memory traffic)
      // beside the decode, and most single misses are not routed again before their slot is taken. Contprobe, 9 turns
      // (ct3-ct8): admissions per layer-step 0.40 -> 0.17 (kbench/cachesim.py), hits 90.6 -> 89.7 %, forward 4.90 ->
      // 4.64 s per 50 tokens (3 runs each).
      constexpr int kAdmitWindow = 10;
      static std::vector<int64_t> last_miss;
      static int64_t dec_step = 0;
      if (T == 1) {
        if (last_miss.empty()) last_miss.assign((size_t)h.n_layer * h.n_expert, INT64_MIN / 2);
        if (l == h.n_layer - 1) ++dec_step;
        std::vector<std::pair<int, std::vector<std::pair<int, float>>>> keep;
        for (auto& m : miss) {
          int64_t& lm = last_miss[(size_t)l * h.n_expert + m.first];
          if (dec_step - lm <= kAdmitWindow) keep.push_back(std::move(m));
          lm = dec_step;
        }
        miss.swap(keep);
      }
      if (!miss.empty() && g_adm_per_layer > 0) {
        std::vector<char> used(g_slots, 0);
        for (size_t r = 0; r < (size_t)nu * T; ++r)
          if (X.slot_of[ids_host[r]] >= 0) used[X.slot_of[ids_host[r]]] = 1;
        int admitted = 0;
        for (const auto& [e, routes] : miss) {
          if (admitted >= g_adm_per_layer) break;
          int victim = -1;
          double best = 1e300;
          for (int sl = 0; sl < g_slots; ++sl) {
            if (used[sl]) continue;
            const double sc = X.expert_of[sl] < 0 ? -1.0 : X.score[sl];
            if (sc < best) { best = sc; victim = sl; }
          }
          if (victim < 0) break;
          if (X.expert_of[victim] >= 0) X.slot_of[X.expert_of[victim]] = -1;
          X.expert_of[victim] = e;
          X.slot_of[e] = victim;
          X.score[victim] = 1.0;
          used[victim] = 1;
          {
            std::lock_guard<std::mutex> lk(g_adm_mu);
            g_adm_queue.push_back({l, e, victim});
            ++g_adm_pending[l];
          }
          g_adm_cv.notify_all();
          ++admitted;
        }
      }
      g_t_graph += now_s() - t2;
      g_tC += now_s() - t2;
      continue;
    } else {
      route_to_slots(l, ids_host, slot_ids);
      for (int p = 0; p < 3; ++p) exps[p] = g_ex[l].slot[p];
      held = g_ex[l].expert_of;
    }
    g_t_experts += now_s() - t1;
    DBG("layer %d C\n", l);
    double t2 = now_s();
    G g;
    build_C(g, l, T, exps, slot_ids, held);
    run(g);
    g_t_graph += now_s() - t2;
    g_tC += now_s() - t2;
    admit_staged(l, staged_admits);
  }
  if (g_pref.joinable()) g_pref.join();
  G g;
  ggml_tensor* xs = cols(g.c, g_x, T);
  if (!pending.empty()) {
    if (T != 1 && !verify) die("pending CPU expert output outside decode");
    xs = ggml_add(g.c, xs, g.in(GGML_TYPE_F32, {h.n_embd, T}, pending));
    g.expand(ggml_cpy(g.c, xs, cols(g.c, g_x, T)));
  }
  capture(g, h.n_layer, xs);
  ggml_tensor* last = ggml_view_2d(g.c, xs, h.n_embd, n_logits, xs->nb[1], (size_t)(T - n_logits) * xs->nb[1]);
  g.sum("result_norm", norm(g.c, last, g_out_norm));
  ggml_tensor* logits = ggml_mul_mat(g.c, g_output, norm(g.c, last, g_out_norm));
  g.sum("result_output", logits);
  ggml_set_output(logits);
  g.expand(logits);
  run(g);
  g_cap_rows = cap;
  std::vector<float> out((size_t)h.n_vocab * n_logits);
  ggml_backend_tensor_get(logits, out.data(), 0, out.size() * 4);
  return out;
}

// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// API

struct Session {
  ggml_context* ctx = nullptr;
  ggml_backend_buffer_t buf = nullptr;
  std::vector<ggml_tensor*> kc, vc, ic;  // per layer
};

static bool g_loaded = false;
static Info g_info;

// The compute buffer only grows (ggml-alloc keeps it at the largest graph so far). Allocate its peak at load, so the
// free memory Gufo checks --sessions against (ResourceClaim) already excludes it: the attention and expert graphs of
// a full prefill pass that ends at the context end (the most key rows), for the first dense and the first MoE layer,
// reserved without computing. No buffer size depends on which blocks the indexer selects.
static void reserve_compute() {
  const Hparams& h = g_hp;
  Session* sess = CreateSession();
  for (int l = 0; l < h.n_layer; ++l) {
    g_layers[l].kc = sess->kc[l];
    g_layers[l].vc = sess->vc[l];
    g_layers[l].ic = sess->ic[l];
  }
  const auto reserve = [](G& g) {
    if (!ggml_gallocr_reserve(g_alloc, g.gf)) die("cannot allocate the compute buffer");
  };
  Step s;
  s.T = std::min(g_tmax, g_ctx);
  s.p0 = g_ctx - s.T;
  for (int t = 0; t < s.T; ++t) s.pos.push_back(s.p0 + t);
  const int T = s.T;
  std::vector<int> layers;
  if (h.n_dense_lead > 0) layers.push_back(0);
  if (h.n_dense_lead < h.n_layer) layers.push_back(h.n_dense_lead);
  try {
    for (const int l : layers) {
      {
        G g;
        ggml_tensor* pos = g.in(GGML_TYPE_I32, {T}, s.pos);
        ggml_tensor* x = cols(g.c, g_x, T);
        std::vector<ggml_tensor*> parts;
        int K = 0;
        build_A(g, l, s, x, pos, K, parts);
        post_attn(g, l, s, x, sparse_attn(g, l, s, pos, parts));
        reserve(g);
      }
      if (!g_layers[l].moe) continue;
      const bool sweep = T >= g_sweep;
      ggml_tensor* exps[3];
      for (int p = 0; p < 3; ++p) exps[p] = sweep ? g_ex[l].vex[p] : g_ex[l].slot[p];
      std::vector<int32_t> ids((size_t)T * h.n_expert_used);
      const int rows = sweep ? h.n_expert : g_slots;
      for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t)(i % rows);
      G g;
      build_C(g, l, T, exps, ids, std::vector<int>(exps[0]->ne[2], -1));  // sizes only: the scale values do not matter
      reserve(g);
    }
  } catch (...) {
    DestroySession(sess);
    throw;
  }
  DestroySession(sess);
}

static size_t session_bytes() {
  const Hparams& h = g_hp;
  return (size_t)h.n_layer * g_ctx * ((size_t)h.head_dim * h.n_head_kv * 2 * 2 + (size_t)h.idx_dim * 2);
}

void Load(const Options& o) {
  if (g_loaded) die("the engine is already loaded in this process");
  ggml_set_abort_callback(abort_message);
  if (o.context < 256 || o.ubatch < 1) die("invalid context or ubatch");
  g_ctx = o.context;
  g_tmax = o.ubatch;
  g_adm_per_layer = std::max(0, o.admit_per_layer);
  g_be = ggml_backend_cuda_init(0);
  if (!g_be) die("no HIP device");
  const double t = now_s();
  open_model(o.model_path);
  load_weights();
  init_experts(o.expert_cache_gib);
  init_acts();
  init_cpu_experts();
  admit_init();
  g_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_be));
  const Hparams& h = g_hp;
  g_info.layers = h.n_layer;
  g_info.vocab = h.n_vocab;
  g_info.n_embd = h.n_embd;
  g_info.eos = h.eos;
  g_info.context = g_ctx;
  g_info.ubatch = g_tmax;
  g_info.row_bytes[0] = g_info.row_bytes[1] = (size_t)h.head_dim * h.n_head_kv * 2;
  g_info.row_bytes[2] = (size_t)h.idx_dim * 2;
  g_info.resident_bytes = g_resident_bytes;
  g_info.expert_cache_bytes = g_slot_bytes;
  g_info.staging_bytes = g_staging_bytes;
  g_info.session_bytes = session_bytes();
  g_loaded = true;
  reserve_compute();
  g_info.compute_bytes = ggml_gallocr_get_buffer_size(g_alloc, 0);
  fprintf(stderr, "minimax-m31: loaded in %.1f s (compute buffer %.2f GiB)\n", now_s() - t,
          g_info.compute_bytes / 1073741824.0);
}

const Info& GetInfo() { return g_info; }
bool Loaded() { return g_loaded; }

void Shutdown() {
  if (!g_adm_thread.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(g_adm_mu);
    g_adm_stop = true;
  }
  g_adm_cv.notify_all();
  g_adm_thread.join();
  {
    std::lock_guard<std::mutex> lk(g_adv_mu);
    g_adv_stop = true;
  }
  g_adv_cv.notify_all();
  g_adv_thread.join();
  if (g_pref.joinable()) g_pref.join();
  // unregister while the HIP runtime is alive, not in static destruction
  (void)hipDeviceSynchronize();
  g_pinned.Reset();
}

Session* CreateSession() {
  if (!g_loaded) die("the engine is not loaded");
  const Hparams& h = g_hp;
  auto s = std::make_unique<Session>();
  s->ctx = ggml_init({ggml_tensor_overhead() * (size_t)(3 * h.n_layer + 8), nullptr, true});
  for (int l = 0; l < h.n_layer; ++l) {
    s->kc.push_back(ggml_new_tensor_3d(s->ctx, GGML_TYPE_F16, h.head_dim, h.n_head_kv, g_ctx));
    s->vc.push_back(ggml_new_tensor_3d(s->ctx, GGML_TYPE_F16, h.head_dim, h.n_head_kv, g_ctx));
    // indexer keys in F16, as the reference stores them; mm31_index_blockmax scores them against an F32 query
    s->ic.push_back(ggml_new_tensor_2d(s->ctx, GGML_TYPE_F16, h.idx_dim, g_ctx));
  }
  s->buf = ggml_backend_alloc_ctx_tensors(s->ctx, g_be);
  if (!s->buf) {
    ggml_free(s->ctx);
    die("cannot allocate a session's key and value rows");
  }
  ggml_backend_buffer_clear(s->buf, 0);
  return s.release();
}

void DestroySession(Session* s) {
  if (!s) return;
  if (s->buf) ggml_backend_buffer_free(s->buf);
  if (s->ctx) ggml_free(s->ctx);
  delete s;
}

void* Rows(Session* s, int layer, int part) {
  if (!s || layer < 0 || layer >= g_hp.n_layer || part < 0 || part > 2) die("invalid row request");
  ggml_tensor* t = part == 0 ? s->kc[layer] : part == 1 ? s->vc[layer] : s->ic[layer];
  return t->data;
}

::ggml_backend* Backend() {
  if (!g_loaded) die("the engine is not loaded");
  return g_be;
}

void SetFeatureCapture(const FeatureCapture& capture) {
  if (!g_loaded) die("the engine is not loaded");
  if (capture.feat) {
    if (capture.feat->type != GGML_TYPE_F32 || capture.max_rows < 1 ||
        capture.feat->ne[0] != (int64_t)capture.layers.size() * g_hp.n_embd || capture.feat->ne[1] < capture.max_rows)
      die("feature capture tensor does not match its layers and rows");
    for (const int l : capture.layers)
      if (l < 0 || l > g_hp.n_layer) die("feature capture layer out of range");
  }
  g_cap_feat = capture.feat;
  g_cap_layers = capture.feat ? capture.layers : std::vector<int>{};
  g_cap_max = capture.feat ? capture.max_rows : 0;
  g_cap_rows = 0;
}

int CapturedRows() { return g_cap_rows; }

ggml_tensor* TokenEmbeddings() {
  if (!g_loaded) die("the engine is not loaded");
  return g_tok_embd;
}

ggml_tensor* OutputWeights() {
  if (!g_loaded) die("the engine is not loaded");
  return g_output;
}

std::vector<float> Forward(Session* s, std::span<const std::int32_t> tokens, int p0, std::span<const InputRows> rows,
                           int n_logits) {
  if (!g_loaded || !s) die("the engine is not loaded");
  if (tokens.empty() || (int)tokens.size() > g_tmax || p0 < 0 || p0 + (int)tokens.size() > g_ctx)
    die("forward outside the session's context or the prefill batch");
  if (n_logits < 1 || n_logits > (int)tokens.size()) die("logit rows outside the batch");
  if (n_logits > 1 && !rows.empty()) die("a verify batch carries no image rows");
  for (const std::int32_t t : tokens)
    if (t < 0 || t >= g_hp.n_vocab) die("token id out of range");
  for (int l = 0; l < g_hp.n_layer; ++l) {
    g_layers[l].kc = s->kc[l];
    g_layers[l].vc = s->vc[l];
    g_layers[l].ic = s->ic[l];
  }
  // MM31_STATS: every 50 single-token calls, where decode time went (engine sections, admission waits, and the
  // gap between calls, which is the host's time)
  static const bool stats = knob("MM31_STATS") != nullptr;
  if (!stats || tokens.size() != 1)
    return forward(std::vector<int32_t>(tokens.begin(), tokens.end()), p0, rows, n_logits);
  static int n = 0;
  static double last_end = 0, wall = 0, gap = 0, a0, c0, cpu0, adm0, exp0, gr0;
  static uint64_t uses0, hits0;
  if (n == 0) {
    wall = gap = 0;
    a0 = g_tA; c0 = g_tC; cpu0 = g_t_cpu; adm0 = g_t_admit; exp0 = g_t_experts; gr0 = g_t_graph;
    uses0 = g_st.uses; hits0 = g_st.hits;
  }
  const double t0 = now_s();
  if (n > 0) gap += t0 - last_end;
  auto out = forward(std::vector<int32_t>(tokens.begin(), tokens.end()), p0, rows);
  last_end = now_s();
  wall += last_end - t0;
  if (++n == 50) {
    fprintf(stderr,
            "minimax-m31: decode stats 50 tokens: forward %.2f s, gap %.2f s, A %.2f, C %.2f (CPU experts %.2f), "
            "expert routing %.2f, admission wait %.2f, graphs %.2f, hits %.1f%%\n",
            wall, gap, g_tA - a0, g_tC - c0, g_t_cpu - cpu0, g_t_experts - exp0, g_t_admit - adm0, g_t_graph - gr0,
            100.0 * (g_st.hits - hits0) / std::max<uint64_t>(1, g_st.uses - uses0));
    n = 0;
  }
  return out;
}

}  // namespace gufo::models::minimax_m31::engine
