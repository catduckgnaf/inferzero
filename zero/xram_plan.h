// The RAM tier's room on Windows and its runtime guard, as pure functions (no GPU, no Windows call), so they are tested
// on the host alone (tests/test_xram_plan.cpp) with the numbers of the machines that failed. engine_stream.h feeds them
// what it reads (Windows' non-local budget and usage, zrt::video_budget) and what it knows it maps.
// PR #100 (manoreken2, 4 Pro B60s, Windows, 1 TB RAM, DeepSeek-V4.1-Flash UD-Q8_K_XL): the pinned host memory of the
// one context the shards share counts against Windows' budget once per GPU, so a split's tiers together get about
// budget / N; the automatic size 49.1 GiB a GPU ran out of memory or hung at 204.5-205.5 GiB mapped, 47 ran, 48 failed.
#pragma once
#include <algorithm>
#include <cstdint>
#include <mutex>

namespace xram {

constexpr uint64_t kGiB = 1ull << 30;

// what the engine maps of RAM outside the tiers, known before the other GPUs have made it: every GPU's expert staging
// (xcache.h: 2 x the largest record x ARC_XSTAGE records) and 64 MiB of other pinned buffers a GPU (the read bounce
// buffers, the expert tables), and a split's sum buffers (engine_tp.h comm_.host: 2 x N x the chunk x n_embd floats)
inline uint64_t known_mapped(int n_gpus, bool split, uint64_t stage_bytes, uint64_t chunk, uint64_t n_embd) {
  const uint64_t N = split ? (uint64_t)std::max(1, n_gpus) : 1;
  const uint64_t sums = split ? 2 * N * chunk * n_embd * 4 : 0;
  return N * (stage_bytes + (64ull << 20)) + sums;
}

// the margin above it: a split max(8 GiB, 5 % of budget / N), one GPU max(4 GiB, 2.5 %), the 4 GiB of before its floor
inline uint64_t margin(uint64_t top, bool split) {
  return split ? std::max<uint64_t>(8 * kGiB, top / 20) : std::max<uint64_t>(4 * kGiB, top / 40);
}

// The start size: the RAM tier a GPU may take. budget / in_use: Windows' non-local budget and usage as this GPU reads
// them (in use read on GPU 0 before the others have made their staging, so the known mapped buffers count when they
// are more). A split: budget / N for all the GPUs, less what they map and the margin, / N a GPU; one GPU: the budget
// less those. 0 when nothing is left.
struct Room {
  uint64_t top = 0, used = 0, margin = 0, total = 0, per_gpu = 0;
};
inline Room room(uint64_t budget, uint64_t in_use, uint64_t known, int n_gpus, bool split) {
  Room r;
  const uint64_t N = split ? (uint64_t)std::max(1, n_gpus) : 1;
  r.top = budget / N;
  r.used = std::max(in_use, known);
  r.margin = margin(r.top, split);
  r.total = r.top > r.used + r.margin ? r.top - r.used - r.margin : 0;
  r.per_gpu = r.total / N;
  return r;
}

// The runtime guard: before the tier pins `piece` more bytes, with `in_use` of RAM mapped now (Windows' non-local
// usage, every GPU's tier and staging in it), whether it may: budget / N less min(4 GiB, a tenth of it). A budget of
// 0 (unknown: Linux, or the query failed) never stops it.
inline uint64_t guard_margin(uint64_t top) { return std::min<uint64_t>(4 * kGiB, top / 10); }
inline bool may_take(uint64_t budget, uint64_t in_use, int n_gpus, bool split, uint64_t piece) {
  if (budget == 0) return true;
  const uint64_t top = budget / (split ? (uint64_t)std::max(1, n_gpus) : 1);
  return in_use + piece + guard_margin(top) <= top;
}

// The same guard for the machine's own RAM: with `avail` of it free now, whether `piece` more leaves `floor` free. 0:
// not known, never stops it. Read at every piece, not at load alone: the tier grows while requests run, and other
// programs take RAM meanwhile (a Linux box at 0.65 GiB free, 2026-12-25: a copy out of memory ended the program)
inline bool ram_may_take(uint64_t avail, uint64_t floor, uint64_t piece) {
  return avail == 0 || avail >= floor + piece;
}
// The floor with `held` bytes of a `reserve` in it already taken (the prompt checkpoints stored so far): those are
// missing from the free RAM read, so only the rest of the reserve is still to be left free, for each of n shares
inline uint64_t floor_left(uint64_t floor, uint64_t reserve, uint64_t held, uint64_t n) {
  return floor - std::min(floor, std::min(reserve, held) * n);
}
// What a tier may still grow by, for each of n_gpus, with `avail` free now
inline uint64_t ram_growth(uint64_t avail, uint64_t floor, int n_gpus) {
  return avail == 0 ? UINT64_MAX : (avail > floor ? avail - floor : 0) / (uint64_t)std::max(1, n_gpus);
}

// The tier in complement mode, sized again once the GPU's cache is (engine_stream.h fit_tier_to_complement).
// The room to pack the experts the cache does not hold: gaps between records of several sizes, and records on their way
// in or out. 0.39 GB was used on a 6.85 GiB complement (#133), so a sixteenth, at least half a GiB.
inline uint64_t pack_room(uint64_t comp) { return std::max<uint64_t>(kGiB / 2, comp / 16); }
// An automatic size below what it is for (need) grows to it: up to the RAM free now less `floor` (the 4 GiB every
// automatic size leaves free, and the prompt checkpoints' RAM) and to Windows' room (0: not known). Nothing of the tier
// is pinned yet. Never below the size it had.
inline uint64_t grow(uint64_t size, uint64_t need, uint64_t avail, uint64_t floor, uint64_t win_room) {
  uint64_t top = std::min(need, avail > floor ? avail - floor : 0);
  if (win_room) top = std::min(top, win_room);
  return std::max(size, top);
}

// The guard's check and the allocation as one step for the whole process: a split's GPUs fill their tiers on threads
// of their own, and N pieces passing the same check together are N GiB, the guard's whole margin on 4 GPUs (the
// Researcher's review of c85d0d9). read(budget, in_use) -> false when the budget is unknown (no stop then);
// alloc(n) -> the memory or null. *stopped: set when the guard refused (not when the allocation failed).
inline std::mutex& take_mutex() {
  static std::mutex m;
  return m;
}
template <typename Read, typename Alloc>
void* guarded_alloc(Read read, Alloc alloc, int n_gpus, bool split, uint64_t piece, bool* stopped = nullptr,
                    uint64_t* budget_out = nullptr, uint64_t* in_use_out = nullptr) {
  std::lock_guard<std::mutex> lock(take_mutex());
  uint64_t budget = 0, in_use = 0;
  if (read(budget, in_use) && !may_take(budget, in_use, n_gpus, split, piece)) {
    if (stopped) *stopped = true;
    if (budget_out) *budget_out = budget;
    if (in_use_out) *in_use_out = in_use;
    return nullptr;
  }
  return alloc(piece);
}

// A layer split's automatic RAM tier offer for stage r from the budget still free (`rem`), weighted by this stage's
// layers over the remaining stages' layers (`rem_layers`), with an optional per-stage ceiling (`stage_cap`, 0: none;
// Linux keeps 32 GiB a stage until its limit is measured). A stage whose experts fit on its card (or need less than
// its offer) keeps less, leaving the unused part in `rem` for the stages after it (#219).
inline uint64_t pp_stage_offer(uint64_t rem, int stage_layers, int rem_layers, uint64_t stage_cap = 0) {
  if (rem == 0 || stage_layers <= 0 || rem_layers <= 0) return 0;
  const uint64_t share = stage_layers >= rem_layers
                             ? rem
                             : (uint64_t)((double)rem * (double)stage_layers / (double)rem_layers);
  return stage_cap > 0 ? std::min(share, stage_cap) : share;
}

// Budget remaining after a layer-split stage kept `used` bytes (its RAM tier plus any prompt-checkpoint reserve).
inline uint64_t pp_stage_remaining(uint64_t rem, uint64_t used) { return rem > used ? rem - used : 0; }

// Physical RAM ceiling for one shared host budget (all stages of an isolated-context layer split, matching one GPU's
// rule): the free RAM beyond 16 GiB (+ extra_keep for staging / host weights), or half the free RAM leaving 4 GiB +
// extra_keep on smaller machines (#219).
inline uint64_t avail_tier_cap(uint64_t avail, uint64_t extra_keep = 0) {
  const uint64_t keep = 16 * kGiB + extra_keep, low = 4 * kGiB + extra_keep;
  const uint64_t r_big = avail > keep ? avail - keep : 0;
  const uint64_t r_half = avail > low ? std::min(avail / 2, avail - low) : 0;
  return std::max(r_big, r_half);
}

}  // namespace xram
