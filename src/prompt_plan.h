// How the server cuts a long prompt into calls of the engine, host only (tools/server_chat.h;
// tests/test_prompt_plan.cpp; docs/design-server-layer-prompts.md): chunk by chunk, or in segments of several chunks
// that go through the layers together; where the prompt checkpoints (#147) fall, which of them fit their RAM, and which
// prompts lost a segment to a cancel.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace prompt_plan {

// A chunk's tokens for Qwen4 / Flash Next with streamed experts, the engine's default and the catalog's: 4,096
// on a split model and on GPUs of 20 GiB or more (an iGPU's share: 15), else 2,048, which leaves the expert cache more
// room. Qwen4 on an A770 16 GB (0x56A0), a B580 (0xE20B) or a Pro B50 16 GB (0xE212): 4,096 (B50 since 2026-12-25:
// +8.4 % default / +15 % fast 4K prompt, level generation, identical logits; #262), as each chunk decodes every expert
// again. mem: the GPU's bytes; id: its PCI device ID
inline int hc_chunk(bool qwen4, bool split, bool igpu, uint64_t mem, uint32_t id) {
  if (split || mem >= (igpu ? 15ull : 20ull) << 30) return 4096;
  const bool card = id == 0x56A0 || id == 0xE20B || id == 0xE212;
  return qwen4 && !igpu && card && mem >= 11ull << 30 ? 4096 : 2048;
}

// The checkpoints' places: base + k * step (k >= 1) below lim; step 0: none. A step is a multiple of the chunk.
struct Grid {
  size_t base = 0, step = 0, lim = 0;
  bool at(size_t p) const { return step > 0 && p > base && p < lim && (p - base) % step == 0; }
  size_t next(size_t p) const {  // (the first one past p; 0: none)
    if (step == 0) return 0;
    const size_t n = p < base ? base + step : base + ((p - base) / step + 1) * step;
    return n < lim ? n : 0;
  }
};

struct Piece {
  size_t to = 0;            // the call runs the tokens [done, to)
  bool segment = false;     // more than one chunk: layer by layer
  std::vector<int> inside;  // the checkpoints' places strictly inside it
};

// The next call from `done`, at most to `upto`. seg: the tokens a call may have (the chunk: chunk by chunk). The chunks
// inside a segment start where chunk by chunk starts them, so both give the same output bit for bit: a segment only
// starts where the next checkpoint is whole chunks away. Under two whole chunks it is a chunk: a short second one reads
// most of the first one's experts again, whatever the order, and a cancel would lose more.
inline Piece next_piece(size_t done, size_t upto, size_t chunk, size_t seg, const Grid& g) {
  Piece p;
  const size_t nb = g.next(done);
  if (seg >= 2 * chunk && (nb == 0 || (nb - done) % chunk == 0)) {
    const size_t to = std::min(upto, done + seg / chunk * chunk);
    if (to - done >= 2 * chunk) {
      p.to = to;
      p.segment = true;
      for (size_t c = nb; c != 0 && c < to; c = g.next(c)) p.inside.push_back((int)c);
      return p;
    }
  }
  p.to = std::min(upto, done + chunk);
  if (nb != 0) p.to = std::min(p.to, nb);
  return p;
}

// Just-in-time weights (layer by layer, every matrix decoded once per segment of the engine, `seg` tokens): the
// server's calls end where the engine's own segments of one whole call would, so its segments, decodes and chunks stay
// the same and a checkpoint fits between two calls. The step from one checkpoint to the next: whole segments, 2,048
// tokens or more
inline size_t jit_step(size_t seg) { return (std::max<size_t>(seg, 2048) + seg - 1) / seg * seg; }
// The end of the next such call from `done` (step 0: all of it). A rest of up to kJitRest tokens stays with the call
// before it: alone it would run in the engine's passes of 8 rows (forward's `few`, up to 40 tokens), whose results
// differ in the last bits
constexpr size_t kJitRest = 64;
inline size_t jit_to(size_t done, size_t upto, size_t step) {
  return step == 0 || upto - done <= step + kJitRest ? upto : done + step;
}

// The places inside such a call [done, to), whole chunks from its start, 2,048 tokens or more apart: the engine takes a
// checkpoint there as the layers run (Engine::ckpt_inside), so the call is not cut and nothing is decoded again. Not
// where one of the engine's segments (seg) ends inside the call: none is taken there. Nor within kJitRest of its end,
// from where a resumed prompt would run in passes of 8 rows.
// Of those only the last, where a changed last message resumes, and from 8,192 tokens on the one nearest the middle:
// each is a copy over PCIe while the GPU waits (the 27B on a B580: 150 MiB, 12 ms, 0.4 % of an 8,192-token call)
inline std::vector<int> jit_inside(size_t done, size_t to, size_t chunk, size_t seg) {
  std::vector<int> at;
  const size_t step = (std::max<size_t>(chunk, 2048) + chunk - 1) / chunk * chunk;
  for (size_t p = step; done + p + kJitRest < to; p += step)
    if (p % seg != 0) at.push_back((int)(done + p));
  if (at.size() < 2) return at;
  if (to - done < 8192) return {at.back()};
  const auto off = [&](int p) { return std::abs((long long)p * 2 - (long long)(done + to)); };
  const int mid = *std::min_element(at.begin(), at.end() - 1, [&](int a, int b) { return off(a) < off(b); });
  return {mid, at.back()};
}

// The checkpoints left when `add` (ascending, past the others) join `have` one after the other, each `one` bytes, under
// `budget`: past it the one whose neighbours are closest goes, so they thin out evenly; the last one always stays,
// unless it alone is over the budget. Worked out before the tokens run, so no checkpoint is copied only to be dropped;
// the caller drops the old ones after the call, so a cancelled one loses none.
inline std::vector<int> kept(std::vector<int> have, const std::vector<int>& add, size_t base, size_t one,
                             size_t budget) {
  for (int a : add) {
    while (!have.empty() && have.back() >= a) have.pop_back();
    have.push_back(a);
    while (have.size() > 1 && have.size() * one > budget) {
      size_t drop = 0, gap = SIZE_MAX;
      for (size_t i = 0; i + 1 < have.size(); ++i) {
        const size_t lo = i > 0 ? (size_t)have[i - 1] : base, g = (size_t)have[i + 1] - lo;
        if (g < gap) gap = g, drop = i;
      }
      have.erase(have.begin() + drop);
    }
    if (have.size() * one > budget) have.clear();
  }
  return have;
}

// The prompts whose segment a client cancelled (a timeout, then a retry): the same prompt goes chunk by chunk until it
// is finished, so every retry gets as far as it does without segments. Known by their tokens up to the lost segment's
// end, not by slot: another conversation in between, a saved session or another slot does not forget them.
class Lost {
 public:
  void add(const std::vector<int>& P, size_t to) {
    if (has(P)) return;
    if (l_.size() >= 32) l_.erase(l_.begin());
    l_.push_back({to, hash(P, to)});
  }
  bool has(const std::vector<int>& P) const {
    return std::any_of(l_.begin(), l_.end(), [&](const One& o) { return same(o, P); });
  }
  void finished(const std::vector<int>& P) {
    l_.erase(std::remove_if(l_.begin(), l_.end(), [&](const One& o) { return same(o, P); }), l_.end());
  }

 private:
  struct One { size_t n; uint64_t h; };
  std::vector<One> l_;
  static uint64_t hash(const std::vector<int>& P, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ (uint32_t)P[i]) * 1099511628211ull;
    return h;
  }
  static bool same(const One& o, const std::vector<int>& P) { return P.size() >= o.n && hash(P, o.n) == o.h; }
};

}  // namespace prompt_plan
