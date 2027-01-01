// The barrier after expert copies against the command buffer's room (zero/fence_ranges.h). SLOTS slots of 1.97 MB lie
// in chunks of up to 1 GiB, as in the expert cache of a NemoChonk layer. (The form until 2026-12-31, a range a slot,
// aborted NemoChonk itself on an A770, but never this program in 4,000 barriers: it is only timed here)
//   bin/test_fence_room new [SLOTS]   the engine's form, 12,000 layers, 0 to 299 plain barriers before each so that
//                                     the buffer's end is met at every fill; then ALL OK
//   bin/test_fence_room time [SLOTS]  us a layer, host and until the GPU is done: a range a slot, in calls of 16, and
//                                     the engine's form
// Opens a GPU.
#include "../zero/clrt.h"
#include "../zero/fence_ranges.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "new";
  const int n = argc > 2 ? std::clamp(atoi(argv[2]), 1, 4000) : 400;
  ClRt cl;
  if (!cl.init()) return 1;
  if (!zeCommandListAppendMemoryRangesBarrier) {
    printf("this loader has no memory-ranges barrier: nothing to test\nALL OK\n");
    return 0;
  }
  const size_t rec = 1970176, per = (1ull << 30) / rec;
  std::vector<void*> chunks;
  std::vector<const void*> slots;
  for (int s = 0; s < n; ++s) {
    if (s % per == 0) chunks.push_back(zrt::device_alloc(per * rec + 65536));
    slots.push_back((const char*)chunks.back() + s % per * rec);
  }
  const std::vector<size_t> bytes(slots.size(), rec);
  auto a_slot = [&](ze_command_list_handle_t l, size_t per_call) {
    for (size_t i = 0; i < slots.size(); i += per_call)
      ZE_CHECK(zeCommandListAppendMemoryRangesBarrier(l, (uint32_t)std::min(per_call, slots.size() - i), bytes.data(),
                                                      slots.data() + i, nullptr, 0, nullptr));
  };
  auto engine = [&](ze_command_list_handle_t l) {
    for (const auto& [at, len] : fence::ranges(chunks, slots, rec)) {
      const void* p = at;
      ZE_CHECK(zeCommandListAppendMemoryRangesBarrier(l, 1, &len, &p, nullptr, 0, nullptr));
    }
  };
  if (!strcmp(mode, "time")) {
    using clk = std::chrono::steady_clock;
    const char* names[] = {"a range a slot, one call", "a range a slot, calls of 16", "a range a chunk"};
    for (int turn = 0; turn < 2; ++turn)
      for (int w = 0; w < 3; ++w) {
        double host = 0, all = 0;
        const int rounds = 100, reps = 5;
        for (int r = 0; r < rounds; ++r) {
          // (a new list a round: the old form must not meet its buffer's end)
          ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)zrt::D().q_ord,
                                     (uint32_t)zrt::D().q_idx, 0, 2 /* asynchronous */, 0};
          ze_command_list_handle_t l = nullptr;
          ZE_CHECK(zeCommandListCreateImmediate(zrt::C(), zrt::D().dev, &qd, &l));
          const auto t0 = clk::now();
          for (int i = 0; i < reps; ++i) w == 0 ? a_slot(l, slots.size()) : w == 1 ? a_slot(l, 16) : engine(l);
          const auto t1 = clk::now();
          zrt::list_wait(l);
          const auto t2 = clk::now();
          ZE_CHECK(zeCommandListDestroy(l));
          host += std::chrono::duration<double, std::micro>(t1 - t0).count();
          all += std::chrono::duration<double, std::micro>(t2 - t0).count();
        }
        printf("TIME %-28s host %8.1f us, done %8.1f a layer\n", names[w], host / rounds / reps, all / rounds / reps);
        fflush(stdout);
      }
    return 0;
  }
  for (int i = 0; i < 12000; ++i) {
    for (int k = 0; k < i % 300; ++k) ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 0, nullptr));
    engine(zrt::imm());
    if (i % 200 == 199) zrt::sync();
  }
  zrt::sync();
  printf("12000 layers of %d slots\nALL OK\n", n);
  return 0;
}
