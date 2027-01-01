// The memory ranges of the barrier after expert copies (XCache::wait_copies): one a piece of the cache's memory, from
// its lowest written slot to its highest, each for a zeCommandListAppendMemoryRangesBarrier of its own. Not one a slot
// in one call, as until 2026-12-31: on Alchemist Intel's runtime writes several 8-byte entries a range into the list's
// 1 MB command buffer but makes room for 4 KB alone, whatever the number of ranges, and the process is aborted when a
// barrier of some hundred slots meets the buffer's end (an A770, NemoChonk). A range of up to 1 GiB takes some 40
// entries at most. No GPU, no Level Zero: tests/test_fence_ranges.cpp.
#pragma once
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace fence {
// chunks: the first bytes of the allocations the slots of `rec` bytes lie in; a range never leaves its allocation (the
// runtime passes over one that does)
inline std::vector<std::pair<const char*, size_t>> ranges(const std::vector<void*>& chunks,
                                                          const std::vector<const void*>& slots, size_t rec) {
  std::vector<const char*> base;
  for (const void* c : chunks) base.push_back((const char*)c);
  std::sort(base.begin(), base.end());
  std::vector<std::pair<const char*, const char*>> r(base.size(), {nullptr, nullptr});
  for (const void* p : slots) {
    const char* a = (const char*)p;
    const size_t i = std::upper_bound(base.begin(), base.end(), a) - base.begin();
    if (!i) continue;  // (in none of them: not a slot of this pool)
    auto& [lo, hi] = r[i - 1];
    if (!lo || a < lo) lo = a;
    if (!hi || a + rec > hi) hi = a + rec;
  }
  std::vector<std::pair<const char*, size_t>> out;
  for (const auto& [lo, hi] : r)
    if (lo) out.push_back({lo, (size_t)(hi - lo)});
  return out;
}
}  // namespace fence
