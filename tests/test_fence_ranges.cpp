// The memory ranges of the barrier after expert copies (zero/fence_ranges.h): every written slot inside one range,
// every range inside its allocation, one a chunk at most, and few entries in the runtime's command buffer (counted by
// a plain copy of its rule). The chunks as XCache::set_cache makes them: slots of one size, up to 1 GiB, in any order,
// next to each other or apart. Prints the bytes of one barrier over all slots, as until 2026-12-31. No GPU needed.
//   .\build.ps1 tests\test_fence_ranges.cpp; .\bin\test_fence_ranges.exe   (ALL OK)
#include "../zero/fence_ranges.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

// the runtime's cut of a range (l3_range.h, coverRangeExactImpl): whole pages, powers of two aligned to their size
static size_t entries(uint64_t at, uint64_t bytes) {
  uint64_t off = at / 4096 * 4096;
  const uint64_t end = (at + bytes + 4095) / 4096 * 4096;
  size_t n = 0;
  while (off < end) {
    uint64_t p = 1ull << 32;
    while (p > end - off || off % p) p /= 2;
    off += p, ++n;
  }
  return n;
}

int main() {
  int fails = 0;
  size_t cases = 0, most_old = 0, most_new = 0;
  auto check = [&](bool ok, const char* what, size_t rec) {
    ++cases;
    if (!ok && fails++ < 10) printf("FAIL %s: records of %zu bytes\n", what, rec);
  };
  uint32_t rnd = 1;
  auto next = [&](uint32_t n) { return (rnd = rnd * 1664525u + 1013904223u) / 65536 % n; };
  for (size_t rec = 4096; rec < 8u << 20; rec += 77760)
    for (int gap = 0; gap < 2; ++gap) {
      const size_t per = std::max<size_t>(1, (1ull << 30) / rec), bytes = per * rec + 65536;
      std::vector<void*> chunks;
      std::vector<uint64_t> base;
      for (uint64_t c : {2, 0, 3, 1}) {  // (not in the order of their addresses)
        base.push_back(0xffff800000000000ull + c * (bytes + (gap ? 3u << 20 : 0)));
        chunks.push_back((void*)(uintptr_t)base.back());
      }
      std::vector<const void*> slots;
      size_t old = 0;
      for (int i = 0; i < 400; ++i) {
        const uint64_t a = base[next(gap ? 4 : 3)] + (uint64_t)next((uint32_t)std::min<size_t>(per, 60000)) * rec;
        slots.push_back((const void*)(uintptr_t)a);
        old += entries(a, rec);
      }
      most_old = std::max(most_old, old);
      const auto r = fence::ranges(chunks, slots, rec);
      check(r.size() <= chunks.size() && !r.empty(), "the number of ranges", rec);
      for (const auto& [lo, n] : r) {
        const uint64_t a = (uint64_t)(uintptr_t)lo;
        check(std::any_of(base.begin(), base.end(), [&](uint64_t b) { return a >= b && a + n <= b + bytes; }),
              "a range outside its allocation", rec);
        most_new = std::max(most_new, entries(a, n));
      }
      for (const void* p : slots) {
        const char* a = (const char*)p;
        check(std::count_if(r.begin(), r.end(),
                            [&](const auto& x) { return a >= x.first && a + rec <= x.first + x.second; }) == 1,
              "a slot not in one range", rec);
      }
    }
  check(fence::ranges({}, {}, 4096).empty(), "nothing written", 0);
  check(most_new * 8 + 20 < 2048, "a range's entries", 0);
  printf("%zu checks; 400 slots in one barrier: up to %zu bytes (the runtime makes room for 4096); a range now: %zu\n",
         cases, most_old * 8 + (most_old + 125) / 126 * 20, most_new * 8 + 20);
  if (fails) printf("%d FAILED\n", fails);
  else printf("ALL OK\n");
  return fails != 0;
}
