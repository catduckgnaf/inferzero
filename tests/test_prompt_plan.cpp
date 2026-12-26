// How the server cuts a long prompt (src/prompt_plan.h), host only: the chunks of both orders start at the same places,
// the checkpoints are the same ones, and a client that times out and retries is never held up by more than one retry.
// Build: .\build.ps1 tests\test_prompt_plan.cpp   Run: .\bin\test_prompt_plan.exe   (prints ALL OK)
#include "../src/prompt_plan.h"
#include <cstdio>
#include <set>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
using namespace prompt_plan;

// the checkpoint loop as it was before segments: one at a time, the closest dropped over the budget
static std::vector<int> one_by_one(std::vector<int> have, const std::vector<int>& add, size_t base, size_t one,
                                   size_t budget) {
  for (int a : add) have = kept(have, {a}, base, one, budget);
  return have;
}

struct Run {
  std::vector<size_t> starts;  // every chunk's first token
  std::vector<int> ckpts;
  size_t calls = 0;
};
static Run run(size_t from, size_t stage1, size_t n, size_t chunk, size_t seg, const Grid& g, size_t one,
               size_t budget) {
  Run r;
  size_t done = from;
  for (size_t upto : {stage1, n})
    while (done < upto) {
      const Piece p = next_piece(done, upto, chunk, seg, g);
      CHECK(p.to > done && p.to <= upto);
      CHECK(p.segment ? p.to - done >= 2 * chunk && p.to - done <= seg : p.to - done <= chunk && p.inside.empty());
      for (size_t c = done; c < p.to; c += chunk) r.starts.push_back(c);
      std::vector<int> add = p.inside;
      for (int c : add) CHECK((c - done) % chunk == 0 && (size_t)c > done && (size_t)c < p.to);
      if (g.at(p.to)) add.push_back((int)p.to);
      r.ckpts = kept(r.ckpts, add, g.base, one, budget);
      CHECK(r.ckpts.size() * one <= budget);
      done = p.to;
      ++r.calls;
    }
  return r;
}

// a client that gives up after `limit` units of time and retries; a chunk takes 10, a segment's chunks 5 each
static int retries(const std::vector<int>& P, size_t chunk, size_t seg, int limit) {
  Lost lost;
  size_t done = 0;
  const Grid g{0, chunk, P.size()};
  for (int tries = 0; tries < 1000; ++tries) {
    int t = 0;
    const bool by_chunk = lost.has(P);
    while (done < P.size()) {
      const Piece p = next_piece(done, P.size(), chunk, by_chunk ? chunk : seg, g);
      const int cost = p.segment ? 5 * (int)((p.to - done + chunk - 1) / chunk) : 10;
      if (p.segment && t + cost > limit) {  // (stopped inside it: nothing of it is kept)
        lost.add(P, p.to);
        break;
      }
      t += cost;  // (a chunk is finished and kept even when the client is gone by then)
      done = p.to;
      if (t >= limit) break;
    }
    if (done == P.size()) {
      lost.finished(P);
      CHECK(!lost.has(P));
      return tries;
    }
  }
  return -1;
}

int main() {
  // the same chunks and checkpoints in both orders
  for (size_t chunk : {512, 2048, 4096})
    for (size_t seg : {8192, 16384})
      for (size_t from : {0, 37, 3000, 4096})
        for (size_t sys : {0, 37, 2900})
          for (size_t n : {4097, 8191, 8192, 8193, 12289, 22777, 40001})
            for (size_t tail : {0, 1, 60, 5000})
              for (size_t budget : {0, 1, 3, 100}) {
                if (n <= from + tail + 1) continue;
                const size_t lim = n - tail, step = std::max<size_t>(chunk, 2048);
                const Grid g{std::min(sys, from), step, lim};
                const Run a = run(from, lim, n, chunk, chunk, g, 1, budget);
                const Run b = run(from, lim, n, chunk, seg, g, 1, budget);
                CHECK(a.starts == b.starts);
                CHECK(a.ckpts == b.ckpts);
                CHECK(b.calls <= a.calls);
              }
  // a segment of 8,192 over a 22,777-token prompt, chunk 2,048: three calls, not twelve
  {
    const Run r = run(0, 22777, 22777, 2048, 8192, Grid{0, 2048, 22777}, 1, 100);
    CHECK(r.calls == 3 && r.starts.size() == 12 && r.ckpts.size() == 11);
  }
  // between one chunk and two: a chunk
  CHECK(next_piece(0, 4095, 2048, 8192, Grid{}).to == 2048);
  CHECK(next_piece(0, 4096, 2048, 8192, Grid{}).to == 4096);
  // several at once are kept as one at a time are
  for (size_t budget = 0; budget < 12; ++budget) {
    const std::vector<int> have = {2048, 4096, 8192, 10240}, add = {12288, 14336, 16384, 18432};
    CHECK(kept(have, add, 0, 1, budget) == one_by_one(have, add, 0, 1, budget));
  }
  // just-in-time weights: the calls end where the engine's own segments of one call would, a short rest stays with the
  // call before it, and a prompt that resumes at a checkpoint is cut where it was the first time
  CHECK(jit_step(16384) == 16384 && jit_step(8192) == 8192 && jit_step(512) == 2048 && jit_step(1536) == 3072);
  CHECK(jit_to(5, 90000, 0) == 90000);
  for (size_t seg : {512, 1536, 2048, 4096, 8192, 16384})
    for (size_t from : {0, 37, 2346})
      for (size_t n : {1, 40, 64, 65, 2048, 16384, 16424, 16448, 16449, 32768, 32800, 40001, 80000}) {
        const size_t step = jit_step(seg), upto = from + n;
        const Grid g{from, step, upto};
        std::vector<size_t> cuts;
        for (size_t done = from; done < upto;) {
          const size_t to = jit_to(done, upto, step);
          CHECK(to > done && to <= upto);
          if (to == upto) {
            CHECK(done == from || to - done > kJitRest);
            break;
          }
          CHECK((to - from) % seg == 0 && g.at(to));
          cuts.push_back(done = to);
        }
        for (size_t c : cuts)
          for (size_t done = c; done < upto; done = jit_to(done, upto, step))
            CHECK(done == c || std::find(cuts.begin(), cuts.end(), done) != cuts.end());
      }
  // the places inside a just-in-time call: a 5,055-token rest of the 27B, chunk 1,024, had none; whole chunks from the
  // call's start, never where the engine's segment ends, none near the call's end
  CHECK((jit_inside(48, 5103, 1024, 16384) == std::vector<int>{4144}));
  CHECK((jit_inside(0, 8192, 2048, 4096) == std::vector<int>{2048, 6144}));
  CHECK((jit_inside(0, 12288, 4096, 8192) == std::vector<int>{4096}));
  // (the last one, and from 8,192 tokens on the one nearest the middle)
  CHECK((jit_inside(0, 8192, 1024, 16384) == std::vector<int>{4096, 6144}));
  CHECK((jit_inside(0, 8191, 1024, 16384) == std::vector<int>{6144}));
  CHECK((jit_inside(100, 16484, 1024, 16384) == std::vector<int>{8292, 14436}));
  CHECK((jit_inside(0, 16384, 1024, 8192) == std::vector<int>{6144, 14336}));
  CHECK((jit_inside(0, 6200, 1536, 16384) == std::vector<int>{3072}));
  CHECK(jit_inside(10, 2050, 1024, 16384).empty() && jit_inside(0, 2048 + 64, 2048, 16384).empty());
  CHECK((jit_inside(0, 2048 + 65, 2048, 16384) == std::vector<int>{2048}));
  // the lost prompts: by their tokens, forgotten once finished
  {
    Lost l;
    std::vector<int> a(9000, 7), b = a, c = a;
    b[100] = 8, c[8500] = 8;
    l.add(a, 8192);
    CHECK(l.has(a) && !l.has(b) && l.has(c));  // (c differs past the lost segment only)
    CHECK(!l.has(std::vector<int>(a.begin(), a.begin() + 5000)));
    l.finished(b);
    CHECK(l.has(a));
    l.finished(a);
    CHECK(!l.has(a));
    for (int i = 0; i < 100; ++i) { a[0] = i; l.add(a, 8192); }
    CHECK(l.has(a));
  }
  // a client that times out and retries: at most one retry more than chunk by chunk, whatever its patience
  for (size_t n : {5000, 22777, 60000})
    for (size_t seg : {8192, 16384})
      for (int limit = 1; limit <= 200; ++limit) {
        std::vector<int> P(n);
        for (size_t i = 0; i < n; ++i) P[i] = (int)(i * 31 % 1000);
        const int off = retries(P, 2048, 2048, limit), on = retries(P, 2048, seg, limit);
        CHECK(off >= 0 && on >= 0 && on <= off + 1);
      }
  // the chunk of Qwen4 / Flash Next: by the memory, and Qwen4 on the A770 16 GB, the B580 and the Pro B50
  {
    const uint64_t g = 1ull << 30;
    const auto at = [&](bool q4, bool split, bool igpu, int gib, uint32_t id) {
      return hc_chunk(q4, split, igpu, gib * g + g / 3, id);
    };
    CHECK(at(true, false, false, 11, 0xE20B) == 4096 && at(true, false, false, 15, 0x56A0) == 4096 &&
          at(true, false, false, 15, 0xE212) == 4096);
    CHECK(at(false, false, false, 11, 0xE20B) == 2048 && at(false, false, false, 15, 0x56A0) == 2048 &&
          at(false, false, false, 15, 0xE212) == 2048);
    CHECK(at(true, false, false, 11, 0xE20C) == 2048 && at(true, false, false, 7, 0x56A0) == 2048);
    CHECK(at(false, false, false, 23, 0xE211) == 4096 && at(false, true, false, 15, 0x56A0) == 4096);
    CHECK(at(true, false, true, 15, 0x7D55) == 4096 && at(true, false, true, 14, 0x7D55) == 2048);
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails != 0;
}
