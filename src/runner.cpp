#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "draft_policy.hpp"
#include "dspark.hpp"
#include "engine.hpp"
#include "text_contract.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"
#include "vision_encoder.hpp"

namespace gufo::models::minimax_m31 {
namespace {

using cache::Rows;
using cache::TransferResult;

void Check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(std::string("minimax-m31: ") +
                             hipGetErrorString(result));
}

void Log(std::string_view message) {
  std::fprintf(stderr, "minimax-m31: %.*s\n", static_cast<int>(message.size()),
               message.data());
}

// One component holds every layer's key, value and indexer-key rows of a
// position (153,600 bytes); a chunk of 256 positions is 37.5 MiB.
constexpr Rows kChunkRows = 256;
constexpr cache::ComponentId kRowsId{1};
constexpr cache::ComponentId kLogitsId{2};
// Pinned RAM-cache backing, as DeepSeek's adapter plans it: payloads take
// whole 64 KiB pages with per-page metadata, and a tenth of the budget beyond
// a fixed reserve is left to the cache's other memory.
constexpr std::size_t kBackingPage = 65536, kBackingBlockMetadata = 1024,
                      kBackingHeader = 4096, kBackingReserve = 4ULL << 20;
// Prompt-cache transfer streams besides each session's own.
constexpr std::size_t kBatchTransferStreams = 16;
// The automatic RAM prompt cache: at most this much pinned host memory, so
// the expert cache and the page cache keep the rest.
constexpr std::size_t kRamCacheCapBytes = std::size_t{8} << 30;

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;
bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier)
      return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

// Where one layer part's rows sit inside a 153,600-byte position row.
struct RowPart {
  int layer, part;
  std::size_t offset, bytes;
};
std::vector<RowPart> RowLayout() {
  const auto& info = engine::GetInfo();
  std::vector<RowPart> parts;
  std::size_t offset = 0;
  for (int l = 0; l < info.layers; ++l)
    for (int p = 0; p < 3; ++p) {
      parts.push_back({l, p, offset, info.row_bytes[p]});
      offset += info.row_bytes[p];
    }
  return parts;
}

class Adapter;

class Slot final : public cache::Slot {
public:
  Slot(Adapter& adapter, cache::MutationGuard& guard)
      : adapter(adapter), guard(guard), session(engine::CreateSession()) {}
  ~Slot() override;
  bool IsValid() const noexcept override { return !restoring && !failed; }

  struct Job {
    Slot* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;
    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed)
          owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };
  class Signal final : public cache::CompletionSignal {
  public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

  private:
    std::shared_ptr<Job> job_;
  };

  // Runs before an evaluation writes positions [first, end).
  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed || pending)
      throw std::logic_error("MiniMax slot is not ready for mutation");
    if (first < end)
      guard.BeforeOverwrite(kRowsId, first, end);
    dspark::Invalidate(session, static_cast<int>(first));
  }
  void BeforeRelease() noexcept;

  Adapter& adapter;
  cache::MutationGuard& guard;
  engine::Session* session;
  std::size_t position{0};
  std::vector<float> logits;
  // DSpark decode: a token already emitted but not evaluated yet (DecodeStep).
  std::optional<std::int32_t> spec_pending;
  DraftBackoff backoff;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
};

class Adapter final : public cache::Adapter {
public:
  Adapter(std::uint32_t context, std::size_t vocab, cache::Identity identity)
      : context_(context), vocab_(vocab), identity_(std::move(identity)) {
    layout_ = RowLayout();
    std::size_t row = 0;
    for (const auto& part : layout_)
      row += part.bytes;
    descriptors_ = {
        {.id = kRowsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = row,
         .rows_per_chunk = kChunkRows},
        {.id = kLogitsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kPrivateState,
         .state_bytes = vocab * sizeof(float)},
    };
  }

  std::vector<cache::BackingClass> BackingPlan(std::size_t ram) const override {
    const auto budget =
        ram > kBackingReserve ? (ram - kBackingReserve) / 10 * 9 : 0;
    const auto blocks =
        budget > kBackingHeader
            ? (budget - kBackingHeader) / (kBackingPage + kBackingBlockMetadata)
            : 0;
    if (!blocks)
      return {};
    return {{kBackingPage, blocks,
             kBackingHeader + blocks * kBackingBlockMetadata}};
  }
  cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  std::span<const cache::ComponentDescriptor> Components() const override {
    return descriptors_;
  }
  cache::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard& guard) override {
    return std::make_unique<Slot>(*this, guard);
  }
  std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    const auto& state = As(slot);
    if (!state.IsValid())
      throw std::logic_error("cannot query an invalid MiniMax slot");
    return PositionsAt(state.position);
  }
  std::vector<Rows> PlanPrefill(const cache::Slot& slot, Rows first,
                                Rows end) const override {
    const auto& state = As(slot);
    if (!state.IsValid() || first > end || end > context_)
      throw std::invalid_argument("invalid MiniMax prefill plan");
    // Equal passes of at most one engine batch: every pass reads each uncached expert its rows route to, however
    // few rows it has, so a short last pass costs nearly a whole one (209 rows after 16,384 took 2.5-2.9 s).
    const Rows batch = static_cast<Rows>(engine::GetInfo().ubatch);
    std::vector<Rows> result;
    if (first == end) return result;
    const Rows n = (end - first + batch - 1) / batch, width = (end - first + n - 1) / n;
    while (first < end) {
      first += std::min(end - first, width);
      result.push_back(first);
    }
    return result;
  }
  Rows OptionalCaptureBoundary(const cache::Slot& slot, Rows position,
                               Rows prompt) const override {
    // A split pass repeats that read, so an optional checkpoint goes to the last planned pass end at or before it,
    // or is dropped (0).
    const auto& state = As(slot);
    if (!state.IsValid() || state.position >= position) return 0;
    Rows at = 0;
    for (const Rows end : PlanPrefill(slot, state.position, prompt))
      if (end <= position) at = end;
    return at;
  }
  void BeginRestore(cache::Slot& slot,
                    std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (state.restoring || state.failed || state.pending)
      throw std::logic_error(
          "reset failed restores and settle transfers before BeginRestore");
    if (positions.size() != descriptors_.size())
      throw std::invalid_argument("incomplete MiniMax restore positions");
    std::vector<cache::ComponentPosition> ordered;
    for (const auto& d : descriptors_) {
      if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
        throw std::invalid_argument("missing or duplicate MiniMax frontier");
      ordered.push_back(
          *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
    }
    const auto n = ordered.front().valid_rows;
    // A frontier at the context end leaves no row to decode, so it is refused
    // like deepseek41flash's adapter does; the host then invalidates the slot
    // and prefills instead (Gufo src/runtime/cache/streaming.cpp).
    if (n >= context_)
      throw std::invalid_argument("MiniMax restore frontier at the context end");
    if (!n || ordered != PositionsAt(n))
      throw std::invalid_argument("inconsistent MiniMax component frontiers");
    // Guard every replaced range while the old rows are still readable.
    state.guard.BeforeOverwrite(kRowsId, 0, context_);
    state.expected = std::move(ordered);
    state.coverage.assign(descriptors_.size(), {});
    state.logits.assign(vocab_, 0.0f);
    state.spec_pending.reset();
    // restored rows carry no drafter context
    dspark::Invalidate(state.session, 0);
    state.restoring = true;
  }
  cache::Completion CapturePrivate(const cache::Slot& slot, cache::ComponentId id,
                                   std::span<std::byte> bytes,
                                   cache::Stream& stream) override {
    return CapturePrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion CapturePrivatePiece(const cache::Slot& slot,
                                        cache::ComponentId id,
                                        std::size_t offset,
                                        std::span<std::byte> bytes,
                                        cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid() || state.position == 0 ||
        state.logits.size() != vocab_)
      throw std::logic_error("cannot capture an empty or invalid MiniMax slot");
    const auto total = vocab_ * sizeof(float);
    if (id != kLogitsId || offset > total || bytes.size() > total - offset)
      throw std::invalid_argument("invalid MiniMax private piece");
    return Transfer(state, false, stream, [&](hip::TransferStream&) {
      std::memcpy(bytes.data(),
                  reinterpret_cast<const std::byte*>(state.logits.data()) + offset,
                  bytes.size());
    });
  }
  cache::Completion LoadPrivate(cache::Slot& slot, cache::ComponentId id,
                                std::span<const std::byte> bytes,
                                cache::Stream& stream) override {
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion LoadPrivatePiece(cache::Slot& slot, cache::ComponentId id,
                                     std::size_t offset,
                                     std::span<const std::byte> bytes,
                                     cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("MiniMax load requires an unfailed restore");
    try {
      const auto total = vocab_ * sizeof(float);
      if (id != kLogitsId || offset > total || bytes.size() > total - offset)
        throw std::invalid_argument("invalid MiniMax private piece");
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[1].emplace_back(offset, offset + bytes.size());
      }
      return Transfer(state, true, stream, [&](hip::TransferStream&) {
        std::memcpy(reinterpret_cast<std::byte*>(state.logits.data()) + offset,
                    bytes.data(), bytes.size());
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  cache::Completion CopyRowsOut(const cache::Slot& slot, cache::ComponentId id,
                                Rows first, Rows end, std::span<std::byte> bytes,
                                cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid())
      throw std::logic_error("cannot read an invalid MiniMax slot");
    const auto row = descriptors_[0].row_bytes;
    if (id != kRowsId || first > end || end > state.position ||
        bytes.size() != (end - first) * row)
      throw std::invalid_argument("invalid MiniMax row capture");
    return Transfer(state, false, stream, [&](hip::TransferStream& transfer) {
      if (bytes.empty())
        return;
      for (const auto& part : layout_) {
        const auto* source =
            static_cast<const std::byte*>(
                engine::Rows(state.session, part.layer, part.part)) +
            first * part.bytes;
        Check(hipMemcpy2DAsync(bytes.data() + part.offset, row, source,
                               part.bytes, part.bytes, end - first,
                               hipMemcpyDeviceToHost, transfer.Native()));
      }
    });
  }
  cache::Completion CopyRowsIn(cache::Slot& slot, cache::ComponentId id,
                               Rows first, Rows end,
                               std::span<const std::byte> bytes,
                               cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("MiniMax load requires an unfailed restore");
    try {
      const auto row = descriptors_[0].row_bytes;
      if (id != kRowsId || first > end || end > state.expected[0].valid_rows ||
          bytes.size() != (end - first) * row)
        throw std::invalid_argument("invalid MiniMax row restore");
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[0].emplace_back(first * row, end * row);
      }
      return Transfer(state, true, stream, [&](hip::TransferStream& transfer) {
        if (bytes.empty())
          return;
        for (const auto& part : layout_) {
          auto* destination =
              static_cast<std::byte*>(
                  engine::Rows(state.session, part.layer, part.part)) +
              first * part.bytes;
          Check(hipMemcpy2DAsync(destination, part.bytes,
                                 bytes.data() + part.offset, row, part.bytes,
                                 end - first, hipMemcpyHostToDevice,
                                 transfer.Native()));
        }
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  bool Validate(cache::Slot& slot,
                std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (!state.restoring)
      throw std::logic_error("MiniMax validation requires an active restore");
    const auto refuse = [&] {
      state.failed = true;
      return false;
    };
    if (state.failed || state.pending ||
        positions.size() != state.expected.size())
      return refuse();
    for (std::size_t i = 0; i < state.expected.size(); ++i) {
      if (std::ranges::count(positions, state.expected[i]) != 1)
        return refuse();
      const auto& d = descriptors_[i];
      const auto total =
          d.row_bytes ? state.expected[i].valid_rows * d.row_bytes : d.state_bytes;
      if (!Covered(state.coverage[i], total))
        return refuse();
    }
    state.position = state.expected.front().valid_rows;
    state.restoring = false;
    state.coverage.clear();
    state.expected.clear();
    return true;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    Slot* resetting = nullptr;
    try {
      auto& state = As(slot);
      if (state.pending)
        return false;
      resetting = &state;
      state.BeforeRelease();
      state.position = 0;
      state.logits.clear();
      state.spec_pending.reset();
      dspark::Invalidate(state.session, 0);
      state.failed = false;
      state.restoring = false;
      state.expected.clear();
      state.coverage.clear();
      state.guard.AfterReset();
      return true;
    } catch (...) {
      if (resetting)
        resetting->failed = true;
      return false;
    }
  }

  Slot& As(cache::Slot& slot) const {
    auto& state = dynamic_cast<Slot&>(slot);
    if (&state.adapter != this)
      throw std::invalid_argument("slot belongs to another MiniMax adapter");
    return state;
  }
  const Slot& As(const cache::Slot& slot) const {
    return As(const_cast<cache::Slot&>(slot));
  }
  std::uint32_t Context() const { return context_; }

private:
  std::vector<cache::ComponentPosition> PositionsAt(Rows tokens) const {
    return {{kRowsId, tokens}, {kLogitsId, tokens}};
  }
  cache::Completion Transfer(
      Slot& state, bool load, cache::Stream& stream,
      const std::function<void(hip::TransferStream&)>& submit) {
    auto& hip_stream = dynamic_cast<hip::TransferStream&>(stream);
    auto job = std::make_shared<Slot::Job>();
    job->owner = &state;
    job->load = load;
    auto signal = std::make_unique<Slot::Signal>(job);
    {
      const std::lock_guard lock(state.jobs_mutex);
      std::erase_if(state.jobs,
                    [](const auto& previous) { return previous->Settled(); });
      state.jobs.push_back(job);
    }
    ++state.pending;
    try {
      submit(hip_stream);
      job->completion.emplace(hip_stream.Complete());
    } catch (...) {
      (void)hip_stream.Synchronize();
      job->result = TransferResult::kFailed;
      --state.pending;
      if (load)
        state.failed = true;
      throw;
    }
    return cache::Completion(std::move(signal));
  }

  std::uint32_t context_;
  std::size_t vocab_;
  cache::Identity identity_;
  std::vector<RowPart> layout_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

Slot::~Slot() {
  for (const auto& job : jobs)
    (void)job->Wait();
  BeforeRelease();
  engine::DestroySession(session);
}

void Slot::BeforeRelease() noexcept {
  guard.BeforeRelease(kRowsId, 0, adapter.Context());
}

// A prompt with images: their pixels and where their rows go.
struct ImageContext final : ext::TextPromptContext {
  std::shared_ptr<const vision::Prompt> prompt;
};

class State final : public ext::TextRunnerState {
public:
  State(Adapter& adapter, Slot& slot) : adapter_(&adapter), slot_(&slot) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  Slot& slot() const { return *slot_; }

  // The current request's images; each is encoded on its first prefill step
  // and its rows are released once prefill has passed it.
  void SetImages(std::shared_ptr<const vision::Prompt> prompt) {
    if (prompt != images_) {
      images_ = std::move(prompt);
      embeddings_.clear();
    }
  }
  const vision::Prompt* images() const { return images_.get(); }
  const std::vector<float>& Embedding(vision::Encoder& encoder, std::size_t index) {
    auto& rows = embeddings_[index];
    if (rows.empty())
      rows = encoder.Encode(*images_->images.at(index).pixels);
    return rows;
  }
  void ReleaseEmbedding(std::size_t index) { embeddings_.erase(index); }

private:
  Adapter* adapter_;
  Slot* slot_;
  std::shared_ptr<const vision::Prompt> images_;
  std::map<std::size_t, std::vector<float>> embeddings_;
};

State& RequireState(ext::TextRunnerState& state) {
  auto* minimax = dynamic_cast<State*>(&state);
  if (!minimax)
    throw std::invalid_argument("not a MiniMax runner state");
  return *minimax;
}
const State& RequireState(const ext::TextRunnerState& state) {
  return RequireState(const_cast<ext::TextRunnerState&>(state));
}

class Runner final : public ext::HipTextModelRunner {
public:
  Runner(std::unique_ptr<Tokenizer> tokenizer, std::uint32_t context,
         std::size_t sessions, std::string fingerprint,
         std::optional<sampling::TextSamplingDefaults> sampling_defaults,
         std::shared_ptr<vision::Encoder> vision, std::string vision_identity)
      : tokenizer_(std::move(tokenizer)),
        context_(context),
        sessions_(sessions),
        sampling_defaults_(std::move(sampling_defaults)),
        vision_(std::move(vision)),
        vision_identity_(std::move(vision_identity)) {
    std::ostringstream id;
    id << "schema=gufo-text-continuation-v2\n"
       << "model_kind=minimax-m31\n";
    if (!fingerprint.empty())
      id << "artifact_id=" << ext::kGgufIdentityScheme << ':' << fingerprint
         << '\n';
    else
      id << "model_instance=" << static_cast<const void*>(this) << '\n';
    id << "tokenizer=minimax-m2-bpe-nfc-v1\n"
       << "chat_template=minimax-m31-v1\n"
       << "state_abi=" << kStateAbi << '\n'
       << "payload_layout=minimax-m31-kv-f16-indexer-f16-v1\n"
       << "context_tokens=" << context_ << '\n'
       << "prefill_ubatch=" << engine::GetInfo().ubatch << '\n';
    const auto canonical = id.str();
    identity_.assign(canonical.begin(), canonical.end());
  }
  ~Runner() override { engine::Shutdown(); }

  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    (void)ram;
    auto adapter = std::make_unique<Adapter>(
        context_, static_cast<std::size_t>(engine::GetInfo().vocab), identity_);
    return hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[] { return ext::HostSnapshotCeilingBytes(); },
         [](std::string_view message) { Log(message); },
         [](std::string_view message) { Log(message); },
         kBatchTransferStreams + sessions_});
  }
  std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& minimax = dynamic_cast<Adapter&>(adapter);
    return std::make_unique<State>(minimax, minimax.As(slot));
  }
  void ReconcileComponentState(ext::TextRunnerState& state,
                               std::size_t position) const override {
    if (RequireState(state).slot().position != position)
      throw std::logic_error("MiniMax component state position differs");
  }

  ext::TextRunnerDescriptor Descriptor() const override {
    const auto ubatch = static_cast<std::size_t>(engine::GetInfo().ubatch);
    return {
        .model_id = std::string(kModelId),
        .state_abi = std::string(kStateAbi),
        .max_context = context_,
        .capabilities =
            ext::TextRunnerCapabilities{
                .supports_vision = vision_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                // DSpark: DecodeStep emits up to a block plus one token per verification pass
                .multi_token_decode = dspark::Loaded(),
                .prefix_reuse = true,
            },
        .sampling_defaults = sampling_defaults_,
        // One prefill pass is one engine batch; passes run unsplit.
        .scheduling = {.pass_tokens = ubatch,
                       .max_layer_groups = 1u,
                       .max_yield_decode_width = 1u},
    };
  }
  ext::TextRunnerResourceClaim ResourceClaim() const override {
    const auto& info = engine::GetInfo();
    std::size_t free_bytes = 0, total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    const std::size_t vision_bytes =
        vision_ ? vision_->WeightBytes() + vision_->ComputeBytes() : 0;
    return {
        .resident_weights_bytes = info.resident_bytes + info.expert_cache_bytes +
                                  info.staging_bytes + info.compute_bytes + vision_bytes +
                                  (dspark::Loaded() ? dspark::DeviceBytes() : 0),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = info.session_bytes,
        // The engine allocates its compute buffer at its peak during load and every session shares it, so
        // nothing more per session; set, so Gufo checks --sessions x per_request_state_bytes against the free
        // memory (unset skips that check).
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes =
            std::min(ext::HostSnapshotBudgetBytes(), kRamCacheCapBytes),
        .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }
  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->VocabSize(), [this](std::uint32_t id) {
          const auto token = static_cast<std::int32_t>(id);
          return sampling::ConstraintVocabulary::Piece{
              OutputPiece(token), token == tokenizer_->Eos()};
        });
  }
  std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->VocabSize());
  }
  ReasoningTags ReasoningBudgetTags() const override {
    return {kThinkOpen, kThinkClose, {kThinkClose}};
  }
  // The model's own call syntax, registered by the provider (text_contract.cpp).
  // Gufo then constrains and parses MiniMax's native tags instead of the JSON
  // form the extension prompted for before.
  std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }

  // Raw prompts map control-token spellings to their tokens, as the chat
  // template's render does, llama-server's /completion does and Gufo's
  // deepseek41flash, inkling2 and loom runners do. TokenizeControl keeps the
  // SDK default (this), which gives the reasoning tags one token each.
  std::vector<ext::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return Convert(tokenizer_->EncodeWithSpecial(text));
  }
  std::optional<std::vector<ext::TextRunnerToken>> RenderAndTokenize(
      const ext::ChatRequest& request) const override {
    const auto pieces = RenderChat(request);
    std::vector<std::pair<std::string_view, bool>> views;
    views.reserve(pieces.size());
    for (const auto& piece : pieces)
      views.emplace_back(piece.text, piece.framing);
    auto tokens = Convert(tokenizer_->EncodePieces(views));
    if (tokens.empty())
      return std::nullopt;
    return tokens;
  }
  std::optional<std::string> RenderPrompt(
      const ext::ChatRequest& request) const override {
    return JoinPieces(RenderChat(request));
  }
  std::optional<ext::TextPreparedPrompt> PreparePrompt(
      const ext::ChatRequest& request) const override {
    if (!HasImages(request)) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens)
        return std::nullopt;
      return ext::TextPreparedPrompt{std::move(*tokens), nullptr};
    }
    auto expanded = ExpandImages(request, context_, false);
    if (!expanded)
      return std::nullopt;
    auto prompt = std::make_shared<const vision::Prompt>(std::move(*expanded));
    auto context = std::make_shared<ImageContext>();
    context->cache_identity = prompt->cache_identity;
    // A prefix that ends before an image's first row holds only the earlier images.
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.offset);
      context->cache_prefixes.push_back({image.offset, {identity.begin(), identity.end()}});
    }
    context->prompt = prompt;
    return ext::TextPreparedPrompt{Convert(prompt->tokens), std::move(context)};
  }
  std::optional<std::size_t> CountPromptTokens(
      const ext::ChatRequest& request) const override {
    if (!HasImages(request))
      return ext::TextModelRunner::CountPromptTokens(request);
    // Sized without a context limit, so oversized prompts can still be
    // reported; the image count is still bounded by the context, and no pixels
    // are kept.
    const auto expanded = ExpandImages(request, std::numeric_limits<std::size_t>::max(), true);
    if (!expanded)
      return std::nullopt;
    return expanded->tokens.size();
  }
  void SetPromptContext(
      ext::TextRunnerState& state,
      std::shared_ptr<const ext::TextPromptContext> context) const override {
    std::shared_ptr<const vision::Prompt> prompt;
    if (context) {
      const auto* images = dynamic_cast<const ImageContext*>(context.get());
      if (!images)
        throw std::invalid_argument("invalid MiniMax prompt context");
      prompt = images->prompt;
    }
    RequireState(state).SetImages(std::move(prompt));
  }
  ext::InitialOutputState InitialOutputState(
      const ext::ChatRequest& request) const override {
    switch (ResolveThinking(request.reasoning)) {
      case ThinkingMode::kOn:
      // Adaptive output starts with `<mm:think>` or skips reasoning with a bare
      // `</mm:think>`. kAuto would leave that closer in the content (and its
      // grammar would refuse it); kThought drops a repeated opener and ends an
      // empty reasoning block at the closer.
      case ThinkingMode::kAdaptive:
        return ext::InitialOutputState::kThought;
      case ThinkingMode::kOff:
        return ext::InitialOutputState::kTextAfterThought;
    }
    return ext::InitialOutputState::kAuto;
  }
  std::string Decode(std::span<const ext::TextRunnerToken> tokens) const override {
    std::string text;
    for (const auto token : tokens)
      text += OutputPiece(Token(token));
    return text;
  }

  ext::TextPrefillStep Prefill(ext::TextRunnerState& state,
                               std::span<const ext::TextRunnerToken> prompt,
                               std::size_t offset,
                               std::size_t max_input_tokens) const override {
    auto& slot = RequireState(state).slot();
    if (offset != slot.position)
      throw std::logic_error("MiniMax prefill offset does not match its state");
    if (offset >= prompt.size())
      throw std::logic_error("MiniMax prefill has no remaining input");
    // a token a decode step emitted but did not evaluate is part of this prompt
    slot.spec_pending.reset();
    slot.backoff = {};
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset,
         static_cast<std::size_t>(engine::GetInfo().ubatch)});
    if (offset + consumed > context_)
      throw std::invalid_argument("MiniMax prompt exceeds the context");
    std::vector<std::int32_t> tokens;
    tokens.reserve(consumed);
    for (std::size_t i = offset; i < offset + consumed; ++i)
      tokens.push_back(Token(prompt[i]));
    // The rows of the images this step covers; attention is causal, so a step
    // may end inside an image.
    std::vector<engine::InputRows> rows;
    std::vector<std::size_t> finished;  // images whose last row this step evaluates
    auto& minimax = RequireState(state);
    if (const auto* images = minimax.images()) {
      const auto dim = static_cast<std::size_t>(vision_ ? vision_->Dim() : 0);
      for (std::size_t i = 0; i < images->images.size(); ++i) {
        const auto& image = images->images[i];
        const std::size_t first = image.offset, end = first + image.grid.Tokens();
        if (end <= offset || first >= offset + consumed)
          continue;
        if (!vision_)
          throw std::logic_error("MiniMax image prompt without an encoder");
        if (end > prompt.size() || prompt[first] != vision::kImageToken)
          throw std::logic_error("MiniMax image rows do not match the prompt");
        const std::vector<float>* embedding = nullptr;
        {
          const std::lock_guard lock(engine_mutex_);
          embedding = &minimax.Embedding(*vision_, i);
        }
        const std::size_t from = std::max(first, offset), to = std::min(end, offset + consumed);
        rows.push_back({static_cast<int>(from - offset), static_cast<int>(to - from),
                        embedding->data() + (from - first) * dim});
        if (to == end)
          finished.push_back(i);
      }
    }
    Evaluate(slot, tokens, rows);
    for (const std::size_t i : finished)
      minimax.ReleaseEmbedding(i);
    return {.consumed_tokens = consumed,
            .decode_ready = slot.position == prompt.size()};
  }
  ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& slot = RequireState(state).slot();
    if (slot.position >= context_)
      return {.stop = true, .piece = {}};
    if (slot.logits.empty())
      throw std::logic_error("MiniMax selection without logits");
    const auto token = sampler.Sample(slot.logits);
    const bool stop = state.stop_at_eos() &&
                      static_cast<std::int32_t>(token) == tokenizer_->Eos();
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : OutputPiece(Token(token)),
            .logprobs = sampling::CollectLogprobs(slot.logits, token,
                                                  sampler.config().logprobs)};
  }
  void Advance(ext::TextRunnerState& state,
               ext::TextRunnerToken token) const override {
    auto& slot = RequireState(state).slot();
    if (slot.position >= context_)
      throw std::invalid_argument("MiniMax decode exceeds the context");
    const std::int32_t t = Token(token);
    Evaluate(slot, {&t, 1});
  }
  // DSpark decode: the drafter proposes a block after `pending` (emitted, not evaluated yet), one pass verifies
  // [pending, drafts], and each draft that equals the sample from the logits before it is emitted; the first sample
  // that differs (or the one after the last draft) is emitted too and becomes the next `pending`, as Gufo's DSpark
  // runner leaves its bonus token. Sampling every row with the request's sampler keeps the output distribution.
  ext::TextDecodeStep DecodeStep(ext::TextRunnerState& state, std::size_t max_tokens,
                                 sampling::SamplerState& sampler) const override {
    if (!dspark::Loaded())
      return ext::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    ext::TextDecodeStep step;
    if (max_tokens == 0)
      return step;
    auto& slot = RequireState(state).slot();
    const std::size_t vocab = static_cast<std::size_t>(engine::GetInfo().vocab);
    // The host accepts the emitted tokens into `sampler` after the step; later tokens of the same step are sampled
    // from a copy that has accepted the earlier ones, and the copy's RNG state goes back to `sampler`.
    sampling::SamplerState local = sampler;
    struct RngBack {
      sampling::SamplerState& to;
      sampling::SamplerState& from;
      ~RngBack() { to.SetRngState(from.rng_state()); }
    } rng_back{sampler, local};
    const auto emit = [&](std::int32_t token, const float* logits) {
      auto lp = sampling::CollectLogprobs({logits, vocab}, static_cast<ext::TextRunnerToken>(token),
                                          sampler.config().logprobs);
      if (state.stop_at_eos() && token == tokenizer_->Eos()) {
        step.stop = true;
        step.terminal_logprobs = std::move(lp);
        return true;
      }
      step.selections.push_back({.stop = false,
                                 .token = static_cast<ext::TextRunnerToken>(token),
                                 .piece = OutputPiece(token),
                                 .logprobs = std::move(lp)});
      local.Accept(static_cast<sampling::TokenId>(token));
      return step.selections.size() >= max_tokens;
    };
    const auto sample = [&](const float* logits) {
      return static_cast<std::int32_t>(local.Sample(std::span<const float>(logits, vocab)));
    };
    if (!slot.spec_pending) {
      if (slot.position >= context_)
        return {.stop = true};
      if (slot.logits.empty())
        throw std::logic_error("MiniMax selection without logits");
      const std::int32_t t = sample(slot.logits.data());
      const bool done = emit(t, slot.logits.data());
      if (step.stop)
        return step;
      slot.spec_pending = t;
      if (done)
        return step;
    }
    const std::lock_guard lock(engine_mutex_);
    const int P = static_cast<int>(slot.position);
    if (P >= static_cast<int>(context_)) {  // the pending token is the context's last one
      step.stop = true;
      return step;
    }
    const std::int32_t q = *slot.spec_pending;
    using clock = std::chrono::steady_clock;
    const auto ms_since = [](clock::time_point t) {
      return std::chrono::duration<double, std::milli>(clock::now() - t).count();
    };
    // the batch [pending, drafts] fills positions P..P+w, within the context and one engine pass
    const int room = std::min({static_cast<int>(context_) - P - 1, engine::GetInfo().ubatch - 1, draft_max_});
    const bool draft = room >= 1 && slot.backoff.Draft();
    dspark::Proposal proposal;
    double propose_ms = 0;
    int w = 0;
    if (draft) {
      const auto t0 = clock::now();
      proposal = dspark::Propose(slot.session, q, P, room);
      propose_ms = ms_since(t0);
      draft_costs_.ObservePropose(propose_ms);
      w = ChooseDraftWidth(proposal.confidence.data(), room, draft_calibration_, draft_costs_);
    }
    std::vector<std::int32_t> batch{q};
    batch.insert(batch.end(), proposal.tokens.begin(), proposal.tokens.begin() + w);
    slot.BeforeWrite(slot.position, slot.position + batch.size());
    slot.spec_pending.reset();
    std::vector<float> v;
    const auto t1 = clock::now();
    try {
      v = engine::Forward(slot.session, batch, P, {}, static_cast<int>(batch.size()));
    } catch (...) {
      slot.logits.clear();
      throw;
    }
    const double verify_ms = ms_since(t1);
    draft_costs_.ObserveVerify(w + 1, verify_ms);
    if (w > 0) {
      ++step.draft_rounds;
      step.draft_tokens += static_cast<std::size_t>(w);
    }
    const std::size_t emitted_before = step.selections.size();
    // rows [0, valid) hold the history; the logits of row `next` predict the token after them
    int valid = 0, next = 0, reached = 0;  // reached: drafts compared with a sample
    for (int i = 0;; ++i) {
      const float* li = v.data() + static_cast<std::size_t>(i) * vocab;
      const std::int32_t t = sample(li);
      reached = std::min(i + 1, w);
      if (i < w && t == proposal.tokens[static_cast<std::size_t>(i)]) {
        ++step.draft_accepted_tokens;
        const bool full = emit(t, li);
        if (step.stop) {  // an accepted stop token is not emitted, so it is not part of the history either
          valid = next = i + 1;
          break;
        }
        if (full) {  // the accepted draft is evaluated: the next step samples from the row after it
          valid = i + 2;
          next = i + 1;
          break;
        }
        continue;
      }
      emit(t, li);
      valid = i + 1;
      next = i;
      if (!step.stop)
        slot.spec_pending = t;
      break;
    }
    slot.position = static_cast<std::size_t>(P + valid);
    slot.logits.assign(v.data() + static_cast<std::size_t>(next) * vocab,
                       v.data() + static_cast<std::size_t>(next + 1) * vocab);
    dspark::Inject(slot.session, P, 0, valid);
    const int accepted = static_cast<int>(step.draft_accepted_tokens);
    for (int i = 0; i < reached; ++i)
      draft_calibration_.Observe(proposal.confidence[static_cast<std::size_t>(i)], i < accepted);
    const int emitted = static_cast<int>(step.selections.size() - emitted_before) + (step.stop ? 1 : 0);
    if (draft)
      slot.backoff.Observe(emitted, propose_ms + verify_ms, draft_costs_.Verify(1));
    draft_stats_.Add(draft, w, accepted, reached, emitted, proposal.confidence, propose_ms, verify_ms);
    return step;
  }
  std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override {
    return RequireState(state).slot().position;
  }
  // Most drafts per verification pass (the provider's --speculative settings, at most the drafter's block).
  void SetDraftTokens(int max_tokens) { draft_max_ = std::clamp(max_tokens, 1, dspark::BlockSize()); }

private:
  static std::vector<ext::TextRunnerToken> Convert(
      const std::vector<std::int32_t>& tokens) {
    return {tokens.begin(), tokens.end()};
  }
  // The namespace token is part of the native call syntax the dialect's
  // grammar writes, so the constraint vocabulary must expose it: a token that
  // maps to no text cannot be sampled. It is ordinary content outside a call.
  std::string OutputPiece(std::int32_t token) const {
    return tokenizer_->Piece(token);
  }
  std::int32_t Token(ext::TextRunnerToken token) const {
    if (token >= tokenizer_->VocabSize())
      throw std::invalid_argument("MiniMax token id out of range");
    return static_cast<std::int32_t>(token);
  }
  static bool HasImages(const ext::ChatRequest& request) {
    return std::ranges::any_of(request.messages,
                               [](const auto& m) { return !m.images.empty(); });
  }
  // The rendered prompt with each image placeholder expanded into its rows.
  std::optional<vision::Prompt> ExpandImages(const ext::ChatRequest& request,
                                             std::size_t max_context, bool size_only) const {
    if (!vision_)
      throw std::invalid_argument(
          "image input requires MiniMax-M3.1's vision projector (--mmproj mmproj-BF16.gguf)");
    const auto rendered = RenderAndTokenize(request);
    if (!rendered)
      return std::nullopt;
    const std::vector<std::int32_t> tokens(rendered->begin(), rendered->end());
    std::vector<vision::ImageInput> images;
    for (const auto& message : request.messages)
      for (const auto& image : message.images)
        images.push_back({image.bytes, image.detail == ext::ChatMessage::ImageDetail::kLow});
    return vision::Expand(tokens, images, vision_identity_, max_context, context_, size_only);
  }
  void Evaluate(Slot& slot, std::span<const std::int32_t> tokens,
                std::span<const engine::InputRows> rows = {}) const {
    const std::lock_guard lock(engine_mutex_);
    const auto first = slot.position;
    slot.BeforeWrite(first, first + tokens.size());
    try {
      slot.logits = engine::Forward(slot.session, tokens, static_cast<int>(first), rows);
    } catch (...) {
      // Rows past the frontier may hold partial writes; the frontier stays.
      slot.logits.clear();
      throw;
    }
    slot.position = first + tokens.size();
    if (dspark::Loaded()) {
      const int captured = engine::CapturedRows();
      dspark::Inject(slot.session, static_cast<int>(slot.position) - captured, 0, captured);
    }
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  std::uint32_t context_;
  std::size_t sessions_;
  std::optional<sampling::TextSamplingDefaults> sampling_defaults_;
  cache::Identity identity_;
  std::shared_ptr<vision::Encoder> vision_;
  std::string vision_identity_;
  mutable std::mutex engine_mutex_;
  int draft_max_{1};
  mutable DraftCalibration draft_calibration_;
  mutable DraftCosts draft_costs_;
  // Every 100 decode steps, on the log: drafted steps, drafts verified and accepted, tokens per step, the acceptance
  // of each reached draft by the confidence head's value (tenths), and the mean proposal and verification times by
  // rows verified.
  struct DraftStats {
    long total{0}, steps{0}, drafted{0}, drafts{0}, accepted{0}, emitted{0}, bin_n[10]{}, bin_ok[10]{}, rows_n[9]{};
    double propose_ms{0}, rows_ms[9]{}, emit_ms{0};
    void Add(bool draft, int w, int acc, int reached, int out, const std::vector<float>& confidence,
             double prop_ms, double verify_ms) {
      ++steps;
      drafted += draft;
      drafts += w;
      accepted += acc;
      emitted += out;
      propose_ms += prop_ms;
      emit_ms += prop_ms + verify_ms;
      for (int i = 0; i < reached; ++i) {
        const int b = std::clamp(static_cast<int>(confidence[static_cast<std::size_t>(i)] * 10), 0, 9);
        ++bin_n[b];
        bin_ok[b] += i < acc;
      }
      rows_ms[w + 1] += verify_ms;
      ++rows_n[w + 1];
      if (steps < 100)
        return;
      total += steps;
      std::ostringstream o;
      o.setf(std::ios::fixed);
      o.precision(2);
      o << "dspark: " << total << " steps, the last " << steps << " (" << drafted << " drafted), " << drafts << " drafts verified, " << accepted
        << " accepted, " << static_cast<double>(emitted) / steps << " tokens per step, "
        << 1000.0 * emitted / emit_ms << " tok/s; propose ms " << (drafted ? propose_ms / drafted : 0.0)
        << "; accepted by confidence:";
      for (int b = 0; b < 10; ++b)
        if (bin_n[b])
          o << ' ' << b << '=' << bin_ok[b] << '/' << bin_n[b];
      o << "; verify ms by rows:";
      for (int r = 1; r < 9; ++r)
        if (rows_n[r])
          o << ' ' << r << '=' << rows_ms[r] / rows_n[r] << '/' << rows_n[r];
      Log(o.str());
      const long keep = total;
      *this = {};
      total = keep;
    }
  };
  mutable DraftStats draft_stats_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto fail = [&](std::string message)
      -> std::shared_ptr<ext::TextModelRunner> {
    if (error)
      *error = std::move(message);
    return nullptr;
  };
  try {
    const bool dspark_on = options.speculative.backend == ext::TextSpeculativeBackend::kDSpark;
    if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled && !dspark_on)
      return fail("MiniMax-M3.1 drafts only with DSpark (--dspark-model)");
    if (dspark_on && options.speculative.draft_model_path.empty())
      return fail("--speculative dspark needs the drafter: --dspark-model dspark-MiniMax-M3.1-Flash-Q8_0.gguf");
    if (options.session_count == 0)
      return fail("HTTP session count must be at least one");
    std::shared_ptr<const core::GgufReader> reader = options.reader;
    if (!reader) {
      std::string open_error;
      auto owner = core::GgufReader::OpenFile(options.model_path, &open_error,
                                              {.allow_unsized_tensors = true});
      if (!owner)
        return fail("Failed to open GGUF: " + open_error);
      reader = std::move(owner);
    }
    std::string tokenizer_error;
    auto tokenizer = Tokenizer::FromGguf(*reader, &tokenizer_error);
    if (!tokenizer)
      return fail("MiniMax tokenizer: " + tokenizer_error);
    engine::Options engine_options;
    engine_options.model_path = options.model_path;
    engine_options.context = options.max_context
                                 ? static_cast<int>(options.max_context)
                                 : kDefaultContext;
    ApplyProviderOptions(options.provider_options, engine_options);
    engine::Load(engine_options);
    if (dspark_on) {
      try {
        dspark::Load(options.speculative.draft_model_path);
      } catch (const std::exception& e) {
        return fail(std::string("Invalid MiniMax-M3.1 --dspark-model: ") + e.what());
      }
    }
    // Vision is opt-in: only an explicit --mmproj loads it (1.62 GiB of BF16
    // weights on the GPU, plus its compute buffer, allocated here).
    std::shared_ptr<vision::Encoder> vision;
    std::string vision_identity;
    if (!options.vision_model_path.empty()) {
      try {
        vision = std::make_shared<vision::Encoder>(options.vision_model_path,
                                                   engine::Backend(), true);
        if (vision->Dim() != engine::GetInfo().n_embd)
          throw std::runtime_error("projector width " + std::to_string(vision->Dim()) +
                                   " is not the model's");
        vision->Warmup();
        vision_identity = vision::MmprojIdentity(options.vision_model_path);
      } catch (const std::exception& e) {
        return fail(std::string("Invalid MiniMax-M3.1 --mmproj: ") + e.what());
      }
      Log("vision projector loaded: " + std::to_string(vision->WeightBytes()) +
          " weight bytes, " + std::to_string(vision->ComputeBytes()) + " compute bytes");
    }
    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (!options.disk_cache.directory.empty() && fingerprint.empty())
      fingerprint = core::GgufIdentityHex(*reader);
    auto runner = std::make_shared<Runner>(
        std::move(tokenizer), static_cast<std::uint32_t>(engine_options.context),
        options.session_count, std::move(fingerprint),
        ProbeSamplingDefaults(*reader), std::move(vision), std::move(vision_identity));
    if (dspark_on)
      runner->SetDraftTokens(static_cast<int>(options.speculative.max_draft_tokens));
    return runner;
  } catch (const std::exception& e) {
    return fail(std::string("MiniMax-M3.1 load failed: ") + e.what());
  }
}

}  // namespace gufo::models::minimax_m31
