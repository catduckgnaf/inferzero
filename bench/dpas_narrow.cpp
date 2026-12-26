// The DPAS with 2-bit and 4-bit operands (queue_catduckgnaf.md item 1b, idea 1): does the driver build each form, are
// its results exact, and how fast does it run against int8? 16-lane sub-groups (B-series, Lunar Lake, Panther Lake).
//
// usage (from the package folder): bin/dpas_narrow [--ms 300]
//
// Each form is checked first on random operands against the sums computed here on the CPU, then timed as gpu_bench
// times int8: 8 independent chains a sub-group, operands in registers, no memory in the loop.
#include "../zero/clrt.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// A: 8 rows of K values, a row's values in order over the 16 lanes. B: K values a column, one column a lane, in order
// from the low bits of its first word.
static const char* kSrc = R"CLC(
#if NB == 8
#define BVEC(v) (BT)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
#elif NB == 4
#define BVEC(v) (BT)(v[0], v[1], v[2], v[3])
#else
#define BVEC(v) (BT)(v[0], v[1])
#endif
#define OPERANDS                                                          \
  const int l = get_sub_group_local_id();                                 \
  AE av[8];                                                               \
  BE bv[NB];                                                              \
  for (int r = 0; r < 8; ++r) av[r] = ((__global const AE*)xa)[r * 16 + l]; \
  for (int w = 0; w < NB; ++w) bv[w] = ((__global const BE*)xb)[w * 16 + l]; \
  const AT a = (AT)(av[0], av[1], av[2], av[3], av[4], av[5], av[6], av[7]); \
  const BT b = BVEC(bv);

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void check(__global const uint* xa, __global const uint* xb, __global int* out) {
  OPERANDS
  const int8 c = MAD(a, b, (int8)(0));
  const int v[8] = {c.s0, c.s1, c.s2, c.s3, c.s4, c.s5, c.s6, c.s7};
  for (int r = 0; r < 8; ++r) out[r * 16 + l] = v[r];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rate(__global const uint* xa, __global const uint* xb, int iters, __global int* out) {
  OPERANDS
  int8 c[8];
  for (int i = 0; i < 8; ++i) c[i] = (int8)(i);
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = MAD(a, b, c[i]);
  }
  int s = 0;
  for (int i = 0; i < 8; ++i) s += c[i].s0 ^ c[i].s1 ^ c[i].s2 ^ c[i].s3 ^ c[i].s4 ^ c[i].s5 ^ c[i].s6 ^ c[i].s7;
  if (s == 0x7f3e9a15) out[get_global_id(0)] = s;
}
)CLC";

// Idea 3: 2 x 2 blocks (16 rows x 64 values x 32 columns), int8 x int8. WINO 0: 8 DPAS. WINO 1: Winograd's 7, B's four
// sums taken as made beforehand, the four sums of A made here for each block (they change with every block of K);
// the sums of C once after the loop. The A values are 6 bits, so that no sum leaves int8.
static const char* kWino = R"CLC(
#define MAD(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (c))
#if WINO == 2  // (the least the sums can cost: 16-bit adds, whose bytes carry into each other: a bound, not a result)
#define ADD(x, y) ((x) + (y))
#define SUB(x, y) ((x) - (y))
#else
#define ADD(x, y) as_short8(as_char16(x) + as_char16(y))
#define SUB(x, y) as_short8(as_char16(x) - as_char16(y))
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void wino(__global const ushort* xa, __global const uint* xb, int iters, __global int* out) {
  short8 a[4];
  int8 b[7], c[8];
  const int l = get_sub_group_local_id();
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = as_short8(intel_sub_group_block_read_us8(xa + i * 128));
#pragma unroll
  for (int i = 0; i < 7; ++i) b[i] = as_int8(intel_sub_group_block_read8(xb + i * 128));
#pragma unroll
  for (int i = 0; i < 8; ++i) c[i] = (int8)(0);
  for (int it = 0; it < iters; ++it) {
#if WINO
    const short8 s1 = ADD(a[2], a[3]), s2 = SUB(s1, a[0]), s3 = SUB(a[0], a[2]), s4 = SUB(a[1], s2);
    c[0] = MAD(a[0], b[0], c[0]);
    c[1] = MAD(a[1], b[1], c[1]);
    c[2] = MAD(s4, b[2], c[2]);
    c[3] = MAD(a[3], b[3], c[3]);
    c[4] = MAD(s1, b[4], c[4]);
    c[5] = MAD(s2, b[5], c[5]);
    c[6] = MAD(s3, b[6], c[6]);
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = MAD(a[(i / 4) * 2 + (i & 1)], b[i % 4], c[i]);
#endif
    // (the next block's activations: a cheap change, the same in both forms, so that no sum is moved out of the loop)
#pragma unroll
    for (int i = 0; i < 4; ++i) a[i].s0 ^= (short)(it & 0x0101);
  }
  int8 t = c[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) t ^= c[i];
  const int s = t.s0 ^ t.s1 ^ t.s2 ^ t.s3 ^ t.s4 ^ t.s5 ^ t.s6 ^ t.s7;
  if (s == 0x7f3e9a15) out[get_global_id(0)] = s;
}
)CLC";

struct Form { int ab; bool as; int bb; bool bs; };  // (bits and sign of A and of B)

static uint32_t g_seed = 12345;
static uint32_t rnd() { g_seed ^= g_seed << 13; g_seed ^= g_seed >> 17; g_seed ^= g_seed << 5; return g_seed; }

// value i of a packed array of b-bit values
static int value(const std::vector<uint32_t>& x, size_t i, int b, bool sgn) {
  const uint32_t v = (x[i * b / 32] >> (i * b % 32)) & ((1u << b) - 1);
  return sgn && (v >> (b - 1)) ? (int)v - (1 << b) : (int)v;
}

int main(int argc, char** argv) {
  double want_ms = 300;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--ms") && i + 1 < argc) want_ms = std::max(1.0, atof(argv[++i]));
    else { printf("usage: dpas_narrow [--ms 300]\n"); return 2; }
  }
  ClRt cl;
  if (!cl.init()) return 1;
  if (!cl.xmx || cl.sg8) { printf("dpas_narrow: needs 16-lane XMX (B-series, Lunar Lake, Panther Lake)\n"); return 0; }
  cl.soft_fail = true;
  char name[256] = {}, drv[128] = {};
  cl_uint eus = 0, mhz = 0;
  zrt::rcl::getDeviceInfo(zrt::rcl::device, 0x102B, sizeof(name) - 1, name, nullptr);
  zrt::rcl::getDeviceInfo(zrt::rcl::device, 0x102D, sizeof(drv) - 1, drv, nullptr);
  zrt::rcl::getDeviceInfo(zrt::rcl::device, 0x1002, sizeof(eus), &eus, nullptr);
  zrt::rcl::getDeviceInfo(zrt::rcl::device, 0x100C, sizeof(mhz), &mhz, nullptr);
  printf("dpas_narrow: %s, %u EUs, %u MHz, driver %s\n\n", name, eus, mhz, drv);
  printf("%-10s %4s %10s %10s %9s %10s %8s  %s\n",
         "A x B", "K", "A bytes", "B bytes", "TOPS", "G DPAS/s", "vs i8", "results");

  const std::vector<Form> forms = {{8, true, 8, true},  {8, true, 4, true}, {8, true, 4, false}, {8, true, 2, true},
                                   {8, true, 2, false}, {4, true, 8, true}, {4, true, 4, true},  {4, false, 4, true},
                                   {4, true, 4, false}, {4, true, 2, true}, {2, true, 2, true},  {8, true, 8, true}};
  double base = 0;
  int bad = 0;
  for (const Form& f : forms) {
    const int K = f.ab == 8 || f.bb == 8 ? 32 : 64;
    const int abytes = K * f.ab / 8, nb = K * f.bb / 32;  // (a row of A; words a column of B)
    const std::string fn = std::string(f.as ? "i" : "u") + std::to_string(f.ab) + "_" +
                           (f.bs ? "i" : "u") + std::to_string(f.bb);
    const std::string ae = std::string(f.as ? "" : "u") + (abytes == 32 ? "short" : "char"), be = f.bs ? "int" : "uint";
    const std::string opts = "-cl-std=CL3.0 -DMAD=intel_sub_group_" + fn + "_matrix_mad_k" + std::to_string(K) +
                             " -DAE=" + ae +
                             " -DAT=" + ae + "8 -DBE=" + be + " -DBT=" + be +
                             std::to_string(nb) + " -DNB=" + std::to_string(nb);
    try {
      cl_program pr = cl.build(kSrc, opts);
      std::vector<uint32_t> xa(64), xb(128);
      for (auto& x : xa) x = rnd();
      for (auto& x : xb) x = rnd();
      cl_mem ba = cl.buffer(CL_MEM_READ_ONLY, xa.size() * 4, xa.data());
      cl_mem bb = cl.buffer(CL_MEM_READ_ONLY, xb.size() * 4, xb.data());
      cl_mem bo = cl.buffer(CL_MEM_READ_WRITE, 128 * 4);
      cl_kernel kc = cl.kernel(pr, "check");
      set_args(kc, 0, ba, bb, bo);
      size_t g1[1] = {16}, l1[1] = {16};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kc, 1, nullptr, g1, l1, 0, nullptr, nullptr));
      std::vector<int> got(128);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bo, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
      int diff = 0;
      for (int r = 0; r < 8; ++r)
        for (int n = 0; n < 16; ++n) {
          int s = 0;
          for (int k = 0; k < K; ++k) {
            const int w = k * f.bb / 32, sh = k * f.bb % 32;  // (column n's word w is xb[16 w + n])
            const std::vector<uint32_t> one = {xb[(size_t)w * 16 + n]};
            s += value(xa, (size_t)r * K + k, f.ab, f.as) * value(one, sh / f.bb, f.bb, f.bs);
          }
          diff += s != got[(size_t)r * 16 + n];
        }

      cl_kernel kr = cl.kernel(pr, "rate");
      const size_t groups = std::max(256u, eus * 16);
      cl_mem br = cl.buffer(CL_MEM_READ_WRITE, groups * 64 * 4);
      int iters = 4096;
      set_args(kr, 0, ba, bb, iters, br);
      size_t g[1] = {groups * 64}, l[1] = {64};
      double best = 1e30, spent = 0;
      for (int r = 0; r < 1000 && (r < 4 || spent < want_ms); ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kr, 1, nullptr, g, l, 0, nullptr, nullptr));
        zrt::sync();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r) best = std::min(best, ms), spent += ms;  // (the first: the upload, the clocks ramping)
      }
      const double dpas = (double)groups * 4 * 8 * iters / (best / 1e3), tops = dpas * 2 * 8 * 16 * K / 1e12;
      if (base == 0) base = tops;
      printf("%-10s %4d %10d %10d %9.2f %10.2f %7.2fx  %s\n",
             fn.c_str(), K, abytes * 8, nb * 64, tops, dpas / 1e9, tops / base,
             diff ? (std::to_string(diff) + " of 128 sums WRONG").c_str() : "exact");
      bad += diff != 0;
      for (cl_mem m : {ba, bb, bo, br}) clReleaseMemObject(m);
    } catch (const std::exception& e) {
      printf("%-10s %4d does not build or run: %s\n", fn.c_str(), K, e.what());
    }
    fflush(stdout);
  }
  printf("\nidea 3, one Winograd level, operands in registers (time for the same products):\n");
  for (const int w : {0, 1, 2, 0, 1, 2}) {
    cl_program pr = cl.build(kWino, "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DWINO=" + std::to_string(w));
    cl_kernel k = cl.kernel(pr, "wino");
    std::vector<uint32_t> xa(256), xb(7 * 128);
    for (auto& x : xa) x = rnd() & 0x1F1F1F1F;
    for (auto& x : xb) x = rnd() & 0x1F1F1F1F;
    const size_t groups = std::max(256u, eus * 16);
    cl_mem ba = cl.buffer(CL_MEM_READ_ONLY, xa.size() * 4, xa.data());
    cl_mem bb = cl.buffer(CL_MEM_READ_ONLY, xb.size() * 4, xb.data());
    cl_mem bo = cl.buffer(CL_MEM_READ_WRITE, groups * 64 * 4);
    int iters = 4096;
    set_args(k, 0, ba, bb, iters, bo);
    size_t g[1] = {groups * 64}, l[1] = {64};
    double best = 1e30, spent = 0;
    for (int r = 0; r < 1000 && (r < 4 || spent < want_ms); ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 1, nullptr, g, l, 0, nullptr, nullptr));
      zrt::sync();
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (r) best = std::min(best, ms), spent += ms;
    }
    printf("  %-22s %8.3f ms  spill %zu B\n",
           w == 2 ? "7 DPAS + 16-bit adds" : w ? "7 DPAS + 4 sums of A" : "8 DPAS", best, cl.spill_bytes(k));
    for (cl_mem m : {ba, bb, bo}) clReleaseMemObject(m);
  }
  return bad ? 1 : 0;
}
