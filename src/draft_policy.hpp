// How many of the drafter's tokens a DSpark step verifies. Adapted from Gufo's Inkling 2 Mini policy
// (src/models/inkling2/draft_policy.hpp, Gufo 0.45.0, MIT): the width maximises the expected emitted tokens per
// millisecond, from the drafter's confidence mapped through an acceptance calibration that keeps learning, and from
// running averages of each width's verification time. Requests whose drafts stop paying fall back to plain decoding
// for a while and probe again. None of this changes a token, because the verification pass is exact.
#pragma once

#include <algorithm>
#include <array>

namespace gufo::models::minimax_m31 {

/// P(accepted | the confidence head's value), by tenths, as running counts from a measured prior.
class DraftCalibration {
public:
  static constexpr int kBins = 10;
  DraftCalibration() {
    // MiniMax-M3.1-Flash's DSpark drafter on the 84-expert cut, 400 verification passes of 7 drafts over code, JSON,
    // English prose and Portuguese prompts, greedy (each reached draft's confidence against its acceptance).
    constexpr std::array<double, kBins> prior{0.25, 0.21, 0.24, 0.45, 0.46, 0.60, 0.67, 0.79, 0.91, 0.99};
    for (int b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const { return hit_[Bin(p)] / seen_[Bin(p)]; }
  void Observe(float p, bool accepted) {
    const int b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static int Bin(float p) { return std::clamp(static_cast<int>(p * 10.f), 0, kBins - 1); }
  std::array<double, kBins> seen_{}, hit_{};
};

/// Step costs in milliseconds. One row (a plain decode step) is a running average. Several rows follow a line,
/// a + b * (rows - 2), fitted to the recent verification times with exponential forgetting: the cost per row changes
/// with the context depth and with how many missed experts the page cache holds (25,773 tokens deep, with the GGUF
/// mostly out of the page cache, 3 rows took 498 ms and 8 rows 1,650 ms, against 180 and 265 at the start of a
/// context), and a fitted line moves every width at once, also the widths the policy stopped choosing. The starting
/// line, scaled by the one-row cost, stays in the fit at a small fixed weight, so the slope has a value when recent
/// steps used one width only; and plain steps fade the samples slowly, so a request that stopped drafting tries again
/// once the line has moved back towards it (the depth or the page cache may have changed).
class DraftCosts {
public:
  static constexpr int kMaxRows = 8;  // the pending token and the drafter's block of 7
  DraftCosts() { Fit(); }
  [[nodiscard]] double Verify(int rows) const { return rows <= 1 ? one_ : std::max(one_, a_ + b_ * (rows - 2)); }
  [[nodiscard]] double Propose() const { return propose_; }
  /// A sample more than 3 times the estimate counts as 3 times it, so a step that something else stalled can't by
  /// itself make drafting look unaffordable.
  void ObserveVerify(int rows, double ms) {
    if (rows < 1 || rows > kMaxRows)
      return;
    ms = std::min(ms, 3 * Verify(rows));
    if (rows == 1) {
      one_ += 0.1 * (ms - one_);
      for (double* v : {&s0_, &sx_, &sy_, &sxx_, &sxy_})
        *v *= kFade;
      Fit();
      return;
    }
    const double x = rows - 2;
    for (double* v : {&s0_, &sx_, &sy_, &sxx_, &sxy_})
      *v *= kForget;
    s0_ += 1;
    sx_ += x;
    sy_ += ms;
    sxx_ += x * x;
    sxy_ += x * ms;
    Fit();
  }
  void ObservePropose(double ms) { propose_ += 0.1 * (std::min(ms, 3 * propose_) - propose_); }

private:
  static constexpr double kForget = 0.9, kFade = 0.995, kPriorWeight = 0.25;
  // Strix Halo, MiniMax-M3.1-Flash 84-expert cut, 40 GiB expert cache, 32K context, warm, near the start of the
  // context: every width in turn over 15 greedy answers, the last 300 steps (rows 2-8: 153, 180, 201, 230, 247, 256,
  // 265 ms; a straight line through them gives 158 + 18.4 per row).
  static constexpr double kOne = 98, kA = 158, kB = 18.4;
  void Fit() {
    // the recent samples plus the starting line (scaled by the one-row cost) at x = 0 and x = 6, at kPriorWeight each
    const double w = kPriorWeight, x1 = 6, k = one_ / kOne, pa = k * kA, pb = k * kB;
    const double n = s0_ + 2 * w, sx = sx_ + w * x1, sy = sy_ + w * (pa + pa + pb * x1);
    const double sxx = sxx_ + w * x1 * x1, sxy = sxy_ + w * x1 * (pa + pb * x1);
    const double d = n * sxx - sx * sx;
    b_ = std::max(0.0, (n * sxy - sx * sy) / d);
    a_ = (sy - b_ * sx) / n;
  }
  double one_ = kOne, propose_ = 16.3, a_ = kA, b_ = kB;
  double s0_ = 0, sx_ = 0, sy_ = 0, sxx_ = 0, sxy_ = 0;
};

/// The number of drafts (0 .. n) to verify, given each draft's confidence: argmax over W of E[emitted] / cost, with
/// E = 1 + the survival of each prefix and cost = the proposal already spent + Verify(W + 1).
[[nodiscard]] inline int ChooseDraftWidth(const float* confidence, int n, const DraftCalibration& cal,
                                          const DraftCosts& cost) {
  double survive = 1, expect = 1;
  int best = 0;
  double best_rate = 1 / (cost.Propose() + cost.Verify(1));
  for (int w = 1; w <= n && w + 1 <= DraftCosts::kMaxRows; ++w) {
    survive *= cal.Estimate(confidence[w - 1]);
    expect += survive;
    const double rate = expect / (cost.Propose() + cost.Verify(w + 1));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    }
  }
  return best;
}

/// Per-request back-off: every eight drafted steps, when they emitted fewer tokens per millisecond than plain decoding
/// steps would (times 0.97: a lone request's eight-step rate is noisy), skip drafting for 8 steps, doubling to 64,
/// then probe again.
struct DraftBackoff {
  int skip = 0, penalty = 0, cycles = 0;
  double tokens = 0, ms = 0;
  [[nodiscard]] bool Draft() {
    if (skip > 0) {
      --skip;
      return false;
    }
    return true;
  }
  void Observe(int emitted, double cycle_ms, double plain_ms) {
    tokens += emitted;
    ms += cycle_ms;
    if (++cycles < 8)
      return;
    const double gain = tokens * plain_ms / std::max(ms, 1e-3);
    tokens = ms = 0;
    cycles = 0;
    if (gain < 0.97) {
      penalty = std::clamp(penalty ? 2 * penalty : 8, 8, 64);
      skip = penalty;
    } else {
      penalty = 0;
    }
  }
};

}  // namespace gufo::models::minimax_m31
