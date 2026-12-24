// What a whole token in one kernel could save, and whether a GPU can run it safely (docs/design-shared-gemm.md 3.7b,
// ARC_MEGA's first step; no engine code): a chain of small dependent steps launched one by one on the in-order
// immediate list, as the engine does, against the same chain in ONE cooperative launch whose work-groups keep the
// steps apart with a barrier across the grid. Also what each queue group says about cooperative launches, and the
// work-groups the driver keeps resident at once, at 128 and 256 registers.
//   bin/coop_probe [--list] [--groups N] [--steps 700] [--floats 4096] [--reps 30] [--rounds 200000] [--abort]
// --list only asks the driver: no kernel runs. On a new card run --list, then --abort with --groups 2, then --groups 2
// --steps 1, before larger grids.
// Every step reads values other work-groups wrote in the step before (a shift that changes a step), so a barrier that
// lets a work-group see old memory shows in the results, which are compared bit for bit with the launches'.
// Safety (3.7b's rules): only a cooperative launch, only with the driver's own count, and a barrier waits at most
// --rounds reads, all of a chain's barriers together four times that: past them it raises a flag, every work-group
// leaves, and the probe says so. --abort tests that: the barriers wait for one work-group more than the grid has, at
// every size, and each must give up. Without it the first grid that gives up, or whose values differ, ends the probe
// (exit code 2).
#include "../zero/clrt.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

static const char* kSrc = R"CLC(
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define STEP(d, s, i) d[i] = s[((i) + shift) & (n - 1)] * 0.999f + x[i]
int shift_of(int s, int n) { return (int)(((uint)s * 2654435761u) >> 7) & (n - 1); }

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void step(__global float* d, __global const float* s, __global const float* x, int n, int shift) {
  const int i = get_global_id(0);
  STEP(d, s, i);
}

// c[0]: work-groups arrived; c[64]: the last barrier opened, counted on over the tokens; c[128]: the abort flag
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mega(__global float* a, __global float* b, __global const float* x, int n, int steps,
                   __global volatile atomic_uint* c, uint first, uint need, uint rounds) {
  __local int stop;
  const bool lead = get_local_id(0) == 0;
  if (lead) stop = 0;
  uint all = 4u * rounds;  // (the reads left to the whole chain, not to one barrier)
  for (int s = 0; s < steps; ++s) {
    const int shift = shift_of(s, n);
    __global float* d = s & 1 ? a : b;
    __global const float* r = s & 1 ? b : a;
    for (int i = get_global_id(0); i < n; i += get_global_size(0)) STEP(d, r, i);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
    if (lead) {
      const uint open = first + (uint)s + 1u;
      if (atomic_fetch_add_explicit(c, 1u, memory_order_acq_rel, memory_scope_device) + 1u == need) {
        atomic_store_explicit(c, 0u, memory_order_relaxed, memory_scope_device);
        atomic_store_explicit(c + 64, open, memory_order_release, memory_scope_device);
      } else {
        uint left = rounds;
        while ((int)(atomic_load_explicit(c + 64, memory_order_acquire, memory_scope_device) - open) < 0) {
          --left, --all;
          const bool out = left == 0u || all == 0u;
          if (out) atomic_store_explicit(c + 128, 1u, memory_order_release, memory_scope_device);
          if (out || ((left & 63u) == 0u &&
                      atomic_load_explicit(c + 128, memory_order_acquire, memory_scope_device) != 0u)) {
            stop = 1;
            break;
          }
        }
      }
    }
    work_group_barrier(CLK_LOCAL_MEM_FENCE);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    if (stop) return;
  }
}
)CLC";

typedef ze_result_t(__stdcall* PFN_coopCount)(ze_kernel_handle_t, uint32_t*);
typedef ze_result_t(__stdcall* PFN_coopLaunch)(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*,
                                              ze_event_handle_t, uint32_t, ze_event_handle_t*);

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  int steps = 700, nf = 4096, reps = 30, rounds = 200000;
  uint32_t groups = 0;  // (0: as many as the driver keeps resident, and the floats fill)
  bool abort_test = false, list = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      printf("usage: coop_probe [--list] [--groups N] [--steps 700] [--floats 4096] [--reps 30] [--rounds 200000]\n"
             "                  [--abort]\n"
             "Times a chain of small dependent steps launched one by one against the same chain in one cooperative\n"
             "launch with barriers across its work-groups, and checks that both give the same values.\n"
             "  --list       only what the driver says of cooperative launches; no kernel runs\n"
             "  --groups N   at most N work-groups (default: as many as the driver keeps resident at once)\n"
             "  --steps N    steps per chain (default 700, about one token of Qwen4 35B-A3B)\n"
             "  --floats N   floats a step reads and writes, a power of two (default 4096)\n"
             "  --reps N     chains timed per way, the median counts (default 30)\n"
             "  --rounds N   reads a barrier waits at most before every work-group leaves (default 200000)\n"
             "  --abort      test that: the barriers wait for one work-group more than there is\n");
      return 0;
    }
    if (a == "--abort") abort_test = true;
    else if (a == "--list") list = true;
    else if (i + 1 < argc) {
      const int v = atoi(argv[++i]);
      if (a == "--steps") steps = std::clamp(v, 1, 1 << 16);
      else if (a == "--groups") groups = (uint32_t)std::max(v, 1);
      else if (a == "--floats") nf = std::clamp(v, 1024, 1 << 24);
      else if (a == "--reps") reps = std::clamp(v, 1, 100000);
      else if (a == "--rounds") rounds = std::clamp(v, 1000, 1 << 20);
    }
  }
  if (nf & (nf - 1)) { LOG_ERR("--floats: a power of two\n"); return 1; }
  ClRt cl;
  if (!cl.init()) return 1;
  void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
  if (!zl) { LOG_ERR("Level Zero: the loader is not loaded\n"); return 1; }
  auto coop_count = (PFN_coopCount)plat::dl_sym(zl, "zeKernelSuggestMaxCooperativeGroupCount");
  auto coop_launch = (PFN_coopLaunch)plat::dl_sym(zl, "zeCommandListAppendLaunchCooperativeKernel");
  if (!coop_count || !coop_launch) { printf("cooperative launches: not in this driver\n"); return 0; }

  uint32_t ng = 0;
  zeDeviceGetCommandQueueGroupProperties(zrt::D().dev, &ng, nullptr);
  std::vector<ze_command_queue_group_properties_t> gp(
      ng, ze_command_queue_group_properties_t{ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES, nullptr});
  zeDeviceGetCommandQueueGroupProperties(zrt::D().dev, &ng, gp.data());
  int ours = -1;  // (the engine's lists: the first compute group)
  for (uint32_t g = 0; g < ng; ++g) {
    if (ours < 0 && (gp[g].flags & 1)) ours = (int)g;
    printf("queue group %u: flags 0x%x (compute %s, cooperative %s)%s\n", g, gp[g].flags,
           gp[g].flags & 1 ? "yes" : "no", gp[g].flags & 4 ? "yes" : "no", ours == (int)g ? ", the engine's" : "");
  }
  const bool flagged = ours >= 0 && (gp[ours].flags & 4);

  const size_t bytes = (size_t)nf * 4;
  cl_mem a = cl.buffer(CL_MEM_READ_WRITE, bytes), b = cl.buffer(CL_MEM_READ_WRITE, bytes),
         x = cl.buffer(CL_MEM_READ_WRITE, bytes), c = cl.buffer(CL_MEM_READ_WRITE, 1024);
  std::vector<float> xs(nf), ref(nf), got(nf);
  for (int i = 0; i < nf; ++i) xs[i] = (float)((i * 7919) % 1000) * 1e-3f;
  const cl_uint zero = 0;
  CL_CHECK(clEnqueueWriteBuffer(cl.queue, x, CL_TRUE, 0, bytes, xs.data(), 0, nullptr, nullptr));
  auto clear = [&](cl_mem m, size_t n) {
    CL_CHECK(clEnqueueFillBuffer(cl.queue, m, &zero, 4, 0, n, 0, nullptr, nullptr));
  };
  auto ms_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };

  // (a chain reads the first buffer first; an odd one ends in the second)
  cl_mem last = steps & 1 ? b : a;
  // 1. the launches
  cl_program prog = cl.build(kSrc, "-cl-std=CL3.0");
  cl_kernel ks = cl.kernel(prog, "step");
  double base = 0;
  if (!list) {
    const uint32_t lws = 256;
    ze_group_count_t gc{(uint32_t)((nf + lws - 1) / lws), 1, 1};
    ZE_CHECK(zeKernelSetGroupSize(ks->k, lws, 1, 1));
    std::vector<double> t;
    clear(a, bytes), clear(b, bytes), clear(c, 1024);
    clFinish(cl.queue);
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int s = 0; s < steps; ++s) {
        const int shift = (int)(((uint32_t)s * 2654435761u) >> 7) & (nf - 1);
        if (s & 1) set_args(ks, 0, a, b, x, nf, shift);
        else set_args(ks, 0, b, a, x, nf, shift);
        ZE_CHECK(zeCommandListAppendLaunchKernel(zrt::D().cl, ks->k, &gc, nullptr, 0, nullptr));
      }
      zrt::sync();
      t.push_back(ms_since(t0));
    }
    base = median(t);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, last, CL_TRUE, 0, bytes, ref.data(), 0, nullptr, nullptr));
    printf("%d dependent steps of %d floats, median of %d chains\n", steps, nf, reps);
    printf("%-44s %8.3f ms a chain, %6.2f us a step\n", "launched one by one", base, base * 1000 / steps);
  }

  // 2. one cooperative launch a chain
  uint32_t first = 0;
  bool aborted = false, differ = false, missed = false;  // (missed: --abort, and no barrier gave up)
  for (const char* grf : {"", "-cl-intel-256-GRF-per-thread "}) {
    cl_program pm = cl.build(kSrc, (std::string(grf) + "-cl-std=CL3.0").c_str());
    cl_kernel km = cl.kernel(pm, "mega");
    for (uint32_t lws : {16u, 64u, 128u, 256u}) {
      if ((aborted && !abort_test) || differ || missed) break;
      ZE_CHECK(zeKernelSetGroupSize(km->k, lws, 1, 1));
      uint32_t most = 0;
      const ze_result_t cr = coop_count(km->k, &most);
      char what[96];
      snprintf(what, sizeof what, "one launch, %s registers, groups of %u", *grf ? "256" : "128", lws);
      if (cr != 0 || !most) { printf("%-44s no count (0x%x): off\n", what, (unsigned)cr); continue; }
      if (!flagged) {
        printf("%-44s at most %u groups; the queue group has no cooperative flag: not run\n", what, most);
        continue;
      }
      if (list) { printf("%-44s at most %u groups at once\n", what, most); continue; }
      uint32_t G = std::min<uint32_t>(most, std::max<uint32_t>(1, (uint32_t)nf / lws));
      if (groups) G = std::min(G, groups);
      const cl_uint need = G + (abort_test ? 1 : 0), rr = (cl_uint)rounds;
      ze_group_count_t gc{G, 1, 1};
      clear(a, bytes), clear(b, bytes), clear(c, 1024);
      clFinish(cl.queue);
      first = 0;
      aborted = false;
      std::vector<double> t;
      cl_uint cs[256] = {0};
      for (int r = 0; r < reps && !aborted; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        set_args(km, 0, a, b, x, nf, steps, c, first, need, rr);
        ZE_CHECK(coop_launch(zrt::D().cl, km->k, &gc, nullptr, 0, nullptr));
        zrt::sync();
        t.push_back(ms_since(t0));
        first += (uint32_t)steps;
        // (after every chain, outside its time: no other one after a barrier gave up)
        CL_CHECK(clEnqueueReadBuffer(cl.queue, c, CL_TRUE, 0, sizeof cs, cs, 0, nullptr, nullptr));
        aborted = cs[128] != 0;
      }
      if (aborted) {
        printf("%-44s a barrier gave up after %d reads, every work-group left (%.1f ms)%s\n", what, rounds, t.back(),
               abort_test ? ": as asked with --abort" : ": please report");
        continue;
      }
      if (abort_test) {
        printf("%-44s no barrier gave up, though a work-group was missing: please report\n", what);
        missed = true;
        continue;
      }
      CL_CHECK(clEnqueueReadBuffer(cl.queue, last, CL_TRUE, 0, bytes, got.data(), 0, nullptr, nullptr));
      const bool same = memcmp(got.data(), ref.data(), bytes) == 0;
      differ = !same;
      const double m = median(t);
      printf("%-44s %8.3f ms a chain, %6.2f us a step (%u of at most %u groups, %+.0f %%); values %s\n", what, m,
             m * 1000 / steps, G, most, (m / base - 1) * 100, same ? "the same" : "DIFFER: please report");
    }
  }
  return differ || missed || (aborted && !abort_test) ? 2 : 0;
}
