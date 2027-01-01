// Does a kernel see what the copy engine has just written? The expert cache's copies (zero/xcache.h, ensure() and the
// prompt's prefetch) run on a copy engine while kernels run, and the next kernels wait for them with a barrier on the
// copies' event, no host wait. If an earlier kernel left lines of that memory in the GPU's caches (an expert's block
// reads run a little past its last row, into the next slot), the barrier must also drop those lines. Each round, all
// of it queued without a host wait:
//   a kernel reads 64 KB that nobody writes (the expert before) and the first TOUCH bytes after them (the next slot,
//   holding the old values), many times over,
//   the copy engine writes the new values over the next slot, after that kernel ("after it") or while it runs
//   ("during it", as the engine does), and signals an event,
//   the main list waits for the event in one of the ways below,
//   a kernel counts the words that are not the new value.
// Ways: event (a plain barrier on the event, the engine's until 2026-12-31), ranges (a memory-ranges barrier on the
// event, the slot alone), wide (the engine's range, fence::ranges, over a 1 GiB piece of the cache whose first slot,
// last slot and this one were written: XCache::wait_copies), both (one after the other), host (the host waits for the
// event and the main list first), done (the host waits for the copies, then a memory-ranges barrier without the
// event: a prefetch whose layer never came), main (no second list: the copy on the main list between the two kernels,
// as where the cache copies without a copy engine). 0 bytes touched is the control. Kernels are sent one by one
// (ARC_BATCH=0), as the engine sends
// a MoE model's: recorded in lists, an A770 shows nothing.
//   bin/test_copy_fence [ROUNDS]    a line a case, then ALL OK (the plain barrier may leave old values: said, no
//                                   error) or the other ways that left some (exit code 3); opens a GPU
#include "../zero/clrt.h"
#include "../zero/fence_ranges.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static const char* kSrc = R"CLC(
#ifdef BLOCK
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
// (16 lanes by name: left to the compiler a B580 got 32, whose block reads ran 32 lanes past the end)
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))
#define STEP 64
#define READ(p) intel_sub_group_block_read4(p)
#else
#define SG16
#define STEP 64
#define READ(p) (uint4)((p)[0], (p)[16], (p)[32], (p)[48])
#endif
// words of x[at, at + n) that differ from want, a count a work-group, summed over the passes; spin: work before the
// reads; zero: 0, so that every pass reads again
SG16 __kernel __attribute__((reqd_work_group_size(16, 1, 1)))
void count(__global const uint* x, uint at, uint n, uint want, uint spin, uint passes, uint zero, __global uint* out) {
  uint s = get_global_id(0) + 1, bad = 0;
  for (uint i = 0; i < spin; ++i) s = s * 1664525u + 1013904223u;
  const uint g = get_num_groups(0), lane = get_local_id(0);
  x += at;
  for (uint r = 0; r < passes; ++r, x += zero)
#ifdef BLOCK
  {
  const uint sg = get_sub_group_id(), ns = get_num_sub_groups();
  for (uint i = (get_group_id(0) * ns + sg) * STEP; i + STEP <= n; i += g * ns * STEP) {
    const uint4 v = READ(x + i);
#else
  {
  for (uint i = get_group_id(0) * STEP; i + STEP <= n; i += g * STEP) {
    const uint4 v = READ(x + i + lane);
#endif
    bad += (v.x != want) + (v.y != want) + (v.z != want) + (v.w != want);
  }
  }
  if (s == 0x9e3779b9u) bad += 1u << 30;  // (keeps the work; not with these seeds)
  out[get_group_id(0)] = work_group_reduce_add(bad);
}
)CLC";

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::max(1, atoi(argv[1])) : 200;
#ifdef _WIN32
  if (!getenv("ARC_BATCH")) _putenv_s("ARC_BATCH", "0");
#else
  setenv("ARC_BATCH", "0", 0);
#endif
  ClRt cl;
  if (!cl.init()) return 1;
  if (!zrt::has_copy_engine()) {
    printf("no copy engine: the expert cache copies on the main list here, nothing to test\nALL OK\n");
    return 0;
  }
  const size_t kLead = 65536, kBytes = 1536 * 1024, kAll = kLead + kBytes, kGroups = 64;
  const size_t kRec = 1970176, kPer = (1ull << 30) / kRec;  // (a NemoChonk expert's slot)
  char* piece = (char*)zrt::device_alloc(kPer * kRec + 65536);
  char* buf = piece + 313 * kRec - kLead;
  char* slot = buf + kLead;  // (what the copy engine writes)
  const auto wide = fence::ranges({piece}, {slot, piece + (kPer - 1) * kRec, piece}, kRec);
  if (wide.size() != 1 || wide[0].second != kPer * kRec) return printf("the engine's range is not the piece\n"), 4;
  uint32_t* host = (uint32_t*)zrt::host_alloc(kAll);
  cl_mem x = (cl_mem)zrt::wrap(buf, kAll);
  cl_mem out = cl.buffer(CL_MEM_READ_WRITE, kGroups * 4), junk = cl.buffer(CL_MEM_READ_WRITE, kGroups * 4);
  ze_command_list_handle_t cp = zrt::copy_list();
  ze_event_handle_t read_ev = zrt::copy_event(0), copy_ev = zrt::copy_event(1);
  auto launch = [&](cl_kernel k, uint32_t at, uint32_t words, uint32_t want, uint32_t spin, uint32_t passes,
                    cl_mem to) {
    const uint32_t a[] = {at, words, want, spin, passes, 0};
    const size_t gws = 16 * kGroups, lws = 16;
    CL_CHECK(clSetKernelArg(k, 0, sizeof x, &x));
    for (int i = 0; i < 6; ++i) CL_CHECK(clSetKernelArg(k, 1 + i, 4, &a[i]));
    CL_CHECK(clSetKernelArg(k, 7, sizeof to, &to));
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 1, nullptr, &gws, &lws, 0, nullptr, nullptr));
  };
  enum Way { kEvent, kRanges, kWide, kBoth, kHost, kDone, kMain, kWays };
  const char* names[] = {"event", "ranges", "wide", "both", "host", "done", "main"};
  int bad_ways[kWays] = {};
  bool bad_setup = false;
  uint32_t value = 0;
  for (int block = 0; block < 2; ++block) {
    cl_kernel k = cl.kernel(cl.build(kSrc, std::string("-cl-std=CL3.0") + (block ? " -DBLOCK" : "")), "count");
    for (bool during : {false, true})
      for (uint32_t spin : {0u, 100000u})
        for (size_t touch : {(size_t)0, (size_t)256, (size_t)4096, kBytes})
          for (int way = 0; way < kWays; ++way) {
            const bool ranges = way == kRanges || way == kWide || way == kBoth || way == kDone;
            if (ranges && !zeCommandListAppendMemoryRangesBarrier) continue;
            if (way == kMain && during) continue;  // (in order on one list: always after the first kernel)
            int hit = 0, wrong_old = 0;
            uint64_t words = 0;
            const uint32_t passes = touch == kBytes ? 4 : 64;
            for (int r = 0; r < rounds; ++r) {
              // (the old values in place and known, everything idle)
              const uint32_t before = ++value, after = ++value;
              std::fill(host, host + kAll / 4, before);
              ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), buf, host, kAll, nullptr, 0, nullptr));
              zrt::sync();
              std::fill(host, host + kBytes / 4, after);
              ZE_CHECK(zeEventHostReset(read_ev));
              ZE_CHECK(zeEventHostReset(copy_ev));
              launch(k, 0, (uint32_t)((kLead + touch) / 4), before, spin, passes, junk);
              if (!during && way != kMain) {
                ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), read_ev, 0, nullptr));
                ZE_CHECK(zeCommandListAppendBarrier(cp, nullptr, 1, &read_ev));
              }
              ZE_CHECK(zeCommandListAppendMemoryCopy(way == kMain ? zrt::imm() : cp, slot, host, kBytes, nullptr, 0,
                                                     nullptr));
              if (way != kMain) ZE_CHECK(zeCommandListAppendBarrier(cp, copy_ev, 0, nullptr));
              if (way == kDone) zrt::list_wait(cp);
              if (way == kHost) zrt::event_wait(copy_ev), zrt::sync();
              if (way == kEvent || way == kBoth)
                ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &copy_ev));
              if (ranges) {
                const size_t n = way == kWide ? wide[0].second : kBytes;
                const void* p = way == kWide ? wide[0].first : slot;
                ze_event_handle_t* w = way == kRanges || way == kWide ? &copy_ev : nullptr;
                ZE_CHECK(zeCommandListAppendMemoryRangesBarrier(zrt::imm(), 1, &n, &p, nullptr, w ? 1 : 0, w));
              }
              launch(k, kLead / 4, kBytes / 4, after, 0, 1, out);
              uint32_t got[kGroups], old[kGroups];
              CL_CHECK(clEnqueueReadBuffer(cl.queue, out, CL_TRUE, 0, sizeof got, got, 0, nullptr, nullptr));
              CL_CHECK(clEnqueueReadBuffer(cl.queue, junk, CL_TRUE, 0, sizeof old, old, 0, nullptr, nullptr));
              uint64_t n = 0, o = 0;
              for (size_t g = 0; g < kGroups; ++g) n += got[g], o += old[g];
              hit += n > 0, wrong_old += o > 0, words += n;
            }
            // (saw: rounds whose first kernel already read new values; none in "after it", some in "during it" when the
            //  copy really ran beside it)
            printf("%s reads, copy %s, %s reads, %7zu bytes touched, %-6s: old values in %d of %d rounds, "
                   "%.1f words a bad round, saw %d\n",
                   block ? "block" : "plain", during ? "during it" : "after it", spin ? "late " : "early", touch,
                   names[way],
                   hit, rounds, hit ? (double)words / hit : 0.0, wrong_old);
            fflush(stdout);
            bad_ways[way] += hit;
            if (!during && wrong_old) bad_setup = true;
          }
  }
  if (bad_setup) {  // (the copy ran before the first kernel had ended: the case is not what it says)
    printf("SETUP WRONG: a copy that had to wait for the first kernel did not\n");
    return 4;
  }
  std::string s;
  if (bad_ways[kEvent])
    printf("the plain barrier on the event leaves old values on this GPU (%d rounds)\n", bad_ways[kEvent]);
  for (int w = kRanges; w < kWays; ++w)
    if (bad_ways[w]) s += std::string(" ") + names[w];
  if (s.empty()) printf("ALL OK\n");
  else printf("OLD VALUES LEFT BY:%s\n", s.c_str());
  return s.empty() ? 0 : 3;
}
