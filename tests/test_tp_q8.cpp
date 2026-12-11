// ARC_TP_PARTS=q8's 8-bit parts (zero/kernels/tp_q8.cl, zero/mgpu/tp_q8.h, #131), no model and no GPU needed:
//  1. the wire format on the host: 32 signed bytes then an f32 scale a block; the layout and sizes; pack / unpack round
//     trips within half a step of the block's scale; blocks of zeros, of one value, of a huge or a tiny range; the
//     per-block scale (one large value does not spoil another block)
//  2. the switch's parsing (ARC_TP_PARTS)
//  3. the kernels, built on an OpenCL device where there is one (a CPU device such as PoCL is enough) and run: tp_q8_pack
//     bit for bit against the host's, its range failsafe (a value beyond the limit, NaN and inf set the flag and leave
//     the block unwritten; a GPU's own blocks are only checked), and a whole reduce-scatter of 2, 3 and 4 GPUs in
//     pieces through tp_q8_pack / tp_q8_rs_sum / tp_q8_rs_add_r: every GPU's residual stream equal bit for bit, equal
//     to the host's arithmetic, and within the bound the scales give of the exact f32 sum
// Without an OpenCL device (the Windows CI runner), part 3 is skipped and said; TP_Q8_NEED_CL=1 (the Linux CI job,
// with PoCL installed) makes that a failure.
// Linux: g++ -std=c++20 -O2 -mavx2 -mfma -mf16c -include src/cpu_check.h -include src/log.h tests/test_tp_q8.cpp -ldl -o /tmp/test_tp_q8
// Windows: .\build.ps1 tests\test_tp_q8.cpp   Run from the repository root; prints "test_tp_q8: all passed".
// (the host's arithmetic must round q * scale before it is added, as the kernels do (FP_CONTRACT OFF): no fused
//  multiply-add here, whatever the build's flags)
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#include "../src/cl_min.h"
#include "../zero/mgpu/tp_q8.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

// ---- the host's form of the kernels' arithmetic (the kernels' q8_* functions, line for line)
static float h_amax(const float* v) {
  float m = 0.0f;
  for (int j = 0; j < 32; ++j) m = std::max(m, std::fabs(v[j]));
  return m;
}
static float h_scale(float amax) { return amax / 127.0f; }
static int h_q(float v, float sc) {
  if (!(sc > 0.0f)) return 0;
  const int q = (int)std::nearbyint(v / sc);
  return q > 127 ? 127 : (q < -127 ? -127 : q);
}
// a block into its 36 bytes; q: the 32 values' bytes
static void h_pack(const float* v, uint8_t* out, int* q = nullptr) {
  const float sc = h_scale(h_amax(v));
  int qq[32];
  for (int j = 0; j < 32; ++j) {
    qq[j] = h_q(v[j], sc);
    out[j] = (uint8_t)(int8_t)qq[j];
    if (q) q[j] = qq[j];
  }
  memcpy(out + 32, &sc, 4);
}
static float h_scale_of(const uint8_t* b) { float sc; memcpy(&sc, b + 32, 4); return sc; }
static float h_val(const uint8_t* b, int j) { return (float)(int8_t)b[j] * h_scale_of(b); }

static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// ---- 1. the wire format
static void test_format() {
  CHECK(kTpQ8Block == 32 && kTpQ8Bytes == 36);
  CHECK(tp_q8_off(0) == 0 && tp_q8_off(32) == 36 && tp_q8_off(64) == 72 && tp_q8_off(32 * 1000) == 36000);
  CHECK(tp_q8_off(5120 * 7) == 5120 * 7 / 32 * 36);  // (a row of the 27B: n_embd 5120 is 160 blocks)
  CHECK(tp_q8_off(32) < 32 * 2);                       // (smaller than f16's 64 bytes a block)

  std::mt19937 rng(131);
  std::normal_distribution<float> nd;
  // random blocks over magnitudes from 1e-6 to 1e4: error within half a step, the largest value to one rounding
  int worst_step = 0;
  for (int t = 0; t < 20000; ++t) {
    const float mag = std::pow(10.0f, -6.0f + 10.0f * (t % 100) / 100.0f);
    float v[32];
    for (float& x : v) x = nd(rng) * mag;
    uint8_t b[36];
    int q[32];
    h_pack(v, b, q);
    const float amax = h_amax(v), sc = h_scale_of(b);
    CHECK(sc == amax / 127.0f);
    int imax = 0;
    for (int j = 1; j < 32; ++j) if (std::fabs(v[j]) > std::fabs(v[imax])) imax = j;
    CHECK(std::abs(q[imax]) == 127);                     // (the largest value takes the largest byte)
    CHECK(std::fabs(h_val(b, imax) - v[imax]) <= amax * 2e-7f);
    for (int j = 0; j < 32; ++j) {
      CHECK(q[j] >= -127 && q[j] <= 127);                // (never -128: the range stays symmetric)
      const float err = std::fabs(h_val(b, j) - v[j]);
      CHECK(err <= sc * 0.5f * 1.0001f + amax * 1e-6f);
      worst_step = std::max(worst_step, (int)(err / sc * 1000));
    }
  }
  CHECK(worst_step <= 501);
  // layout: value j in byte j (two's complement), the scale as a little-endian f32 after them
  {
    float v[32];
    for (int j = 0; j < 32; ++j) v[j] = (float)(j - 16);  // -16 .. 15, largest magnitude 16
    uint8_t b[36];
    h_pack(v, b);
    CHECK(h_scale_of(b) == 16.0f / 127.0f);
    CHECK((int8_t)b[0] == -127 && (int8_t)b[16] == 0);
    CHECK((int8_t)b[31] == (int)std::nearbyint(15.0f / (16.0f / 127.0f)));
    float sc = 16.0f / 127.0f;
    uint32_t u = bits(sc);
    CHECK(b[32] == (u & 255) && b[33] == ((u >> 8) & 255) && b[34] == ((u >> 16) & 255) && b[35] == (u >> 24));
  }
  // blocks of zeros: scale 0, every byte 0, read back 0 (no division by the scale)
  {
    float v[32] = {};
    uint8_t b[36];
    memset(b, 0xAB, sizeof b);
    h_pack(v, b);
    CHECK(h_scale_of(b) == 0.0f);
    for (int j = 0; j < 36; ++j) CHECK(b[j] == 0);
    for (int j = 0; j < 32; ++j) CHECK(h_val(b, j) == 0.0f);
  }
  // one value in a block of zeros: it is the largest, exact to one rounding; negative zero reads back as zero
  {
    float v[32] = {};
    v[9] = -3.5f;
    v[10] = -0.0f;
    uint8_t b[36];
    h_pack(v, b);
    CHECK((int8_t)b[9] == -127);
    CHECK(std::fabs(h_val(b, 9) + 3.5f) <= 3.5f * 2e-7f);
    CHECK(h_val(b, 10) == 0.0f && h_val(b, 11) == 0.0f);
  }
  // the scale is per block: a block of 1e4-sized values next to a block of 1e-3-sized ones; each keeps its own step
  {
    std::vector<float> v(64);
    for (int j = 0; j < 32; ++j) v[j] = nd(rng) * 1e4f;
    for (int j = 32; j < 64; ++j) v[j] = nd(rng) * 1e-3f;
    uint8_t b0[36], b1[36];
    h_pack(v.data(), b0);
    h_pack(v.data() + 32, b1);
    CHECK(h_scale_of(b0) > 1000.0f * h_scale_of(b1));
    double e1 = 0, r1 = 0;
    for (int j = 0; j < 32; ++j) { e1 += std::fabs(h_val(b1, j) - v[32 + j]); r1 += std::fabs(v[32 + j]); }
    CHECK(e1 / r1 < 0.01);  // (one scale for both blocks would have sent the small block to zeros)
  }
  // an outlier sets its block's step: the others in the block lose precision, the next block does not
  {
    float v[32];
    for (int j = 0; j < 32; ++j) v[j] = 0.01f * (j + 1);
    v[0] = 1000.0f;
    uint8_t b[36];
    h_pack(v, b);
    CHECK(std::fabs(h_val(b, 5) - v[5]) <= h_scale_of(b) * 0.5f * 1.0001f);
    CHECK(h_val(b, 5) == 0.0f);  // (0.06 is under half a step of 7.87)
  }
  // a value half a step off a byte rounds to even (rint), as the kernel's rint does
  {
    float v[32] = {};
    v[0] = 127.0f;  // scale 1
    v[1] = 2.5f;
    v[2] = 3.5f;
    v[3] = -2.5f;
    uint8_t b[36];
    h_pack(v, b);
    CHECK(h_scale_of(b) == 1.0f);
    CHECK((int8_t)b[1] == 2 && (int8_t)b[2] == 4 && (int8_t)b[3] == -2);
  }
}

static void test_switch() {
  CHECK(tp_parts_parse(nullptr) == TpParts::f16);
  CHECK(tp_parts_parse("") == TpParts::f16);
  CHECK(tp_parts_parse("f16") == TpParts::f16);
  CHECK(tp_parts_parse("q8") == TpParts::q8);
  CHECK(tp_parts_parse("Q8") == TpParts::bad);  // (said and f16: a misspelt switch does not turn it on)
  CHECK(tp_parts_parse("q4") == TpParts::bad);
  CHECK(tp_parts_parse("8") == TpParts::bad);
}

// ---- 3. the kernels on an OpenCL device
struct Cl {
  cl_context ctx = nullptr;
  cl_command_queue q = nullptr;
  cl_device_id dev = nullptr;
  cl_program prog = nullptr;
  std::string name;
};
static bool cl_open(Cl& c) {
  if (!cl_load()) return false;
  cl_uint np = 0;
  if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || !np) return false;
  std::vector<cl_platform_id> ps(np);
  clGetPlatformIDs(np, ps.data(), nullptr);
  for (cl_platform_id p : ps) {  // (any device: a GPU first, then whatever there is; CL_DEVICE_TYPE_ALL)
    cl_uint nd = 0;
    if (clGetDeviceIDs(p, 0xFFFFFFFFu, 0, nullptr, &nd) != CL_SUCCESS || !nd) continue;
    std::vector<cl_device_id> ds(nd);
    clGetDeviceIDs(p, 0xFFFFFFFFu, nd, ds.data(), nullptr);
    c.dev = ds[0];
    break;
  }
  if (!c.dev) return false;
  char nm[256] = {};
  clGetDeviceInfo(c.dev, CL_DEVICE_NAME, sizeof nm - 1, nm, nullptr);
  c.name = nm;
  cl_int e = 0;
  c.ctx = clCreateContext(nullptr, 1, &c.dev, nullptr, nullptr, &e);
  if (e != CL_SUCCESS) return false;
  c.q = clCreateCommandQueueWithProperties(c.ctx, c.dev, nullptr, &e);
  return e == CL_SUCCESS;
}
static std::string read_text(const char* path) {
  std::ifstream f(path, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
static cl_mem mk(Cl& c, size_t bytes, const void* host = nullptr) {
  cl_int e = 0;
  cl_mem m = clCreateBuffer(c.ctx, CL_MEM_READ_WRITE | (host ? CL_MEM_COPY_HOST_PTR : 0), std::max<size_t>(bytes, 4),
                            (void*)host, &e);
  if (e != CL_SUCCESS) { printf("clCreateBuffer %d\n", e); ++fails; }
  return m;
}
static void rd(Cl& c, cl_mem m, size_t off, size_t bytes, void* out) {
  CHECK(clEnqueueReadBuffer(c.q, m, CL_TRUE, off, bytes, out, 0, nullptr, nullptr) == CL_SUCCESS);
}
static void cp(Cl& c, cl_mem src, size_t so, cl_mem dst, size_t d_off, size_t bytes) {
  if (!bytes) return;
  CHECK(clEnqueueCopyBuffer(c.q, src, dst, so, d_off, bytes, 0, nullptr, nullptr) == CL_SUCCESS);
  clFinish(c.q);
}
template <typename T> static void arg(cl_kernel k, cl_uint i, const T& v) { CHECK(clSetKernelArg(k, i, sizeof(T), &v) == CL_SUCCESS); }
static void go(Cl& c, cl_kernel k, size_t n) {
  const size_t l = 64, g = (n + l - 1) / l * l;
  CHECK(clEnqueueNDRangeKernel(c.q, k, 1, nullptr, &g, &l, 0, nullptr, nullptr) == CL_SUCCESS);
  clFinish(c.q);
}

// tp_q8_pack against the host's pack, and its failsafe
static void test_pack_kernel(Cl& c, cl_kernel kp) {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd;
  const int nb = 200;
  std::vector<float> v((size_t)nb * 32);
  for (int b = 0; b < nb; ++b) {
    const float mag = std::pow(10.0f, -3.0f + 6.0f * b / nb);
    for (int j = 0; j < 32; ++j) v[(size_t)b * 32 + j] = nd(rng) * mag;
  }
  for (int j = 0; j < 32; ++j) v[(size_t)7 * 32 + j] = 0.0f;  // (a block of zeros)
  const float lim = 1e6f;
  cl_mem src = mk(c, v.size() * 4, v.data());
  std::vector<uint8_t> sentinel((size_t)nb * 36, 0xEE), out((size_t)nb * 36);
  cl_mem dst = mk(c, sentinel.size(), sentinel.data());
  int zero = 0;
  cl_mem flag = mk(c, 4, &zero);
  const int b0 = 50, b1 = 120;  // (this GPU's own blocks: checked, not written)
  arg(kp, 0, src); arg(kp, 1, dst); arg(kp, 2, nb); arg(kp, 3, flag); arg(kp, 4, lim); arg(kp, 5, b0); arg(kp, 6, b1);
  go(c, kp, nb);
  int fl = -1;
  rd(c, flag, 0, 4, &fl);
  rd(c, dst, 0, out.size(), out.data());
  CHECK(fl == 0);
  int diff = 0, own_touched = 0;
  for (int b = 0; b < nb; ++b) {
    uint8_t h[36];
    h_pack(&v[(size_t)b * 32], h);
    if (b >= b0 && b < b1) {
      for (int j = 0; j < 36; ++j) own_touched += out[(size_t)b * 36 + j] != 0xEE;
    } else {
      diff += memcmp(h, &out[(size_t)b * 36], 36) != 0;
    }
  }
  CHECK(diff == 0);
  CHECK(own_touched == 0);

  // the failsafe: a value beyond lim, +-inf and NaN each set the flag and the block is left as it was
  const float bad_vals[] = {lim * 1.001f, -lim * 2.0f, INFINITY, -INFINITY, NAN};
  for (float bv : bad_vals) {
    std::vector<float> w = v;
    w[(size_t)10 * 32 + 5] = bv;  // (block 10: outside the own range, so it would be written)
    clEnqueueWriteBuffer(c.q, src, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr);
    clEnqueueWriteBuffer(c.q, dst, CL_TRUE, 0, sentinel.size(), sentinel.data(), 0, nullptr, nullptr);
    clEnqueueWriteBuffer(c.q, flag, CL_TRUE, 0, 4, &zero, 0, nullptr, nullptr);
    go(c, kp, nb);
    rd(c, flag, 0, 4, &fl);
    rd(c, dst, 0, out.size(), out.data());
    CHECK(fl == 1);
    int touched = 0;
    for (int j = 0; j < 36; ++j) touched += out[(size_t)10 * 36 + j] != 0xEE;
    CHECK(touched == 0);  // (the bad block is not written; the others are: the flag decides, not the data)
    uint8_t h[36];
    h_pack(&w[(size_t)11 * 32], h);
    CHECK(memcmp(h, &out[(size_t)11 * 36], 36) == 0);
  }
  // a bad value in this GPU's own range sets the flag too (every GPU sums the projection in f32 then)
  {
    std::vector<float> w = v;
    w[(size_t)60 * 32 + 3] = NAN;
    clEnqueueWriteBuffer(c.q, src, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr);
    clEnqueueWriteBuffer(c.q, flag, CL_TRUE, 0, 4, &zero, 0, nullptr, nullptr);
    go(c, kp, nb);
    rd(c, flag, 0, 4, &fl);
    CHECK(fl == 1);
  }
  // exactly at the limit is not beyond it
  {
    std::vector<float> w = v;
    w[(size_t)10 * 32 + 5] = lim;
    clEnqueueWriteBuffer(c.q, src, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr);
    clEnqueueWriteBuffer(c.q, flag, CL_TRUE, 0, 4, &zero, 0, nullptr, nullptr);
    go(c, kp, nb);
    rd(c, flag, 0, 4, &fl);
    CHECK(fl == 0);
  }
  clReleaseMemObject(src); clReleaseMemObject(dst); clReleaseMemObject(flag);
}

// a whole reduce-scatter of N GPUs through the kernels, as tp_reduce_rs_pipe runs it (rows, E, P pieces of every block)
static void test_reduce(Cl& c, cl_kernel kp, cl_kernel ks, cl_kernel ka, int N, int rows, int E, int P, uint32_t seed,
                        bool wide) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd;
  const size_t n = (size_t)rows * E, nbk = n / 32;
  std::vector<std::vector<float>> part(N, std::vector<float>(n));
  std::vector<float> x0(n);
  for (size_t i = 0; i < n; ++i) {
    // (columns of very different size, as a residual stream's: some blocks 100x the others)
    const float colmag = (wide ? 1.0f : 0.1f) * std::pow(10.0f, 2.0f * (float)((i / 32) % 7) / 6.0f);
    x0[i] = nd(rng) * colmag;
    for (int k = 0; k < N; ++k) part[k][i] = nd(rng) * colmag * 0.5f;
  }
  auto blk = [&](int b, int p, size_t& p0, size_t& p1) {  // (values of block b's piece p: tp_reduce_rs_pipe's piece())
    const size_t R0 = (size_t)rows * b / N, R1 = (size_t)rows * (b + 1) / N;
    p0 = (R0 + (R1 - R0) * p / P) * E;
    p1 = (R0 + (R1 - R0) * (p + 1) / P) * E;
  };
  const size_t S = n * 2;  // (a part's slot in bytes: 2 per value, as the engine's slots: 36/32 of 1 fits)
  std::vector<uint8_t> hostmem((size_t)(N + 1) * S, 0xEE);
  cl_mem shared = mk(c, hostmem.size(), hostmem.data());
  std::vector<cl_mem> cpart(N), cx(N), cdev(N), cflag(N);
  int zero = 0;
  for (int r = 0; r < N; ++r) {
    cpart[r] = mk(c, n * 4, part[r].data());
    cx[r] = mk(c, n * 4, x0.data());
    cdev[r] = mk(c, nbk * 36);
    cflag[r] = mk(c, 4, &zero);
  }
  const float lim_n = 65504.0f * (1.0f - 1.0f / 1024) / N;
  // 1. every GPU packs its part (its own block only checked), and puts its other blocks' pieces into its slot
  for (int r = 0; r < N; ++r) {
    const int ba = (int)((size_t)rows * r / N * E / 32), bb = (int)((size_t)rows * (r + 1) / N * E / 32);
    arg(kp, 0, cpart[r]); arg(kp, 1, cdev[r]); arg(kp, 2, (int)nbk); arg(kp, 3, cflag[r]); arg(kp, 4, lim_n);
    arg(kp, 5, ba); arg(kp, 6, bb);
    go(c, kp, nbk);
    int fl = -1;
    rd(c, cflag[r], 0, 4, &fl);
    CHECK(fl == 0);
    for (int p = 0; p < P; ++p)
      for (int k = 0; k < N; ++k) {
        if (k == r) continue;
        size_t p0, p1;
        blk(k, p, p0, p1);
        cp(c, cdev[r], tp_q8_off(p0), shared, (size_t)r * S + tp_q8_off(p0), tp_q8_off(p1) - tp_q8_off(p0));
      }
  }
  // 2. every GPU sums its block piece by piece and puts its sums
  for (int p = 0; p < P; ++p)
    for (int r = 0; r < N; ++r) {
      size_t p0, p1;
      blk(r, p, p0, p1);
      if (p1 <= p0) continue;
      const int pa = (int)(p0 / 32), pb = (int)(p1 / 32);
      const cl_ulong off = 0, str = S;
      arg(ks, 0, cx[r]); arg(ks, 1, cpart[r]); arg(ks, 2, shared); arg(ks, 3, off); arg(ks, 4, str); arg(ks, 5, N);
      arg(ks, 6, r); arg(ks, 7, pa); arg(ks, 8, pb); arg(ks, 9, cdev[r]);
      go(c, ks, pb - pa);
      cp(c, cdev[r], tp_q8_off(p0), shared, (size_t)N * S + tp_q8_off(p0), tp_q8_off(p1) - tp_q8_off(p0));
    }
  // 3. every GPU adds the other blocks' sums
  for (int p = 0; p < P; ++p)
    for (int r = 0; r < N; ++r)
      for (int k = 0; k < N; ++k) {
        if (k == r) continue;
        size_t p0, p1;
        blk(k, p, p0, p1);
        if (p1 <= p0) continue;
        const int ja = (int)(p0 / 32), jb = (int)(p1 / 32);
        const cl_ulong res_off = (cl_ulong)N * S;
        arg(ka, 0, cx[r]); arg(ka, 1, shared); arg(ka, 2, res_off); arg(ka, 3, ja); arg(ka, 4, jb);
        go(c, ka, jb - ja);
      }
  std::vector<std::vector<float>> xr(N, std::vector<float>(n));
  for (int r = 0; r < N; ++r) rd(c, cx[r], 0, n * 4, xr[r].data());
  // the host's arithmetic: each block's owner, the parts in rank order (the owner's own in f32, the others' as 8 bits)
  std::vector<float> ref(n), exact(n);
  double worst_over_bound = 0;
  for (size_t b = 0; b < nbk; ++b) {
    const size_t row = b * 32 / E;
    int owner = 0;
    for (int k = 0; k < N; ++k) if (row >= (size_t)rows * k / N && row < (size_t)rows * (k + 1) / N) owner = k;
    float s[32] = {};
    double bound = 0;
    float ex[32] = {};
    for (int k = 0; k < N; ++k) {
      uint8_t pk[36];
      h_pack(&part[k][b * 32], pk);
      for (int j = 0; j < 32; ++j) {
        s[j] += k == owner ? part[k][b * 32 + j] : h_val(pk, j);
        ex[j] += part[k][b * 32 + j];
      }
      if (k != owner) bound += h_scale_of(pk) * 0.5;
    }
    uint8_t rb[36];
    h_pack(s, rb);
    bound += h_scale_of(rb) * 0.5;
    for (int j = 0; j < 32; ++j) {
      ref[b * 32 + j] = x0[b * 32 + j] + h_val(rb, j);
      const double err = std::fabs((double)xr[0][b * 32 + j] - ((double)x0[b * 32 + j] + ex[j]));
      worst_over_bound = std::max(worst_over_bound, err / (bound * 1.0001 + 1e-6 * std::fabs((double)ref[b * 32 + j])));
    }
  }
  int unequal_gpus = 0, unequal_ref = 0;
  for (int r = 1; r < N; ++r) unequal_gpus += memcmp(xr[0].data(), xr[r].data(), n * 4) != 0;
  for (size_t i = 0; i < n; ++i) unequal_ref += bits(xr[0][i]) != bits(ref[i]);
  CHECK(unequal_gpus == 0);        // (every GPU's residual stream is the same bit for bit)
  CHECK(unequal_ref == 0);         // (and what the host's arithmetic says)
  CHECK(worst_over_bound <= 1.0);  // (within the scales' bound of the exact f32 sum)
  if (unequal_gpus || unequal_ref || worst_over_bound > 1.0)
    printf("  (N %d rows %d E %d P %d: GPUs differ %d, from the host %d, worst error / bound %.3f)\n", N, rows, E, P,
           unequal_gpus, unequal_ref, worst_over_bound);
  for (int r = 0; r < N; ++r) { clReleaseMemObject(cpart[r]); clReleaseMemObject(cx[r]); clReleaseMemObject(cdev[r]); clReleaseMemObject(cflag[r]); }
  clReleaseMemObject(shared);
}

static void test_kernels() {
  const bool need = getenv("TP_Q8_NEED_CL") && atoi(getenv("TP_Q8_NEED_CL")) != 0;
  Cl c;
  if (!cl_open(c)) {
    printf("test_tp_q8: no OpenCL device: the kernels were not built or run%s\n", need ? " (TP_Q8_NEED_CL=1: a failure)" : "");
    if (need) ++fails;
    return;
  }
  printf("test_tp_q8: kernels on %s\n", c.name.c_str());
  const std::string src = read_text("zero/kernels/tp_q8.cl");
  CHECK(!src.empty());
  const char* sp = src.c_str();
  const size_t sl = src.size();
  cl_int e = 0;
  cl_program p = clCreateProgramWithSource(c.ctx, 1, &sp, &sl, &e);
  CHECK(e == CL_SUCCESS);
  e = clBuildProgram(p, 1, &c.dev, "-cl-std=CL3.0", nullptr, nullptr);
  if (e != CL_SUCCESS) {
    size_t n = 0;
    clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
    std::string log(n, 0);
    clGetProgramBuildInfo(p, c.dev, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
    printf("tp_q8.cl does not build (%d):\n%s\n", e, log.c_str());
    ++fails;
    return;
  }
  CHECK(e == CL_SUCCESS);
  cl_kernel kp = clCreateKernel(p, "tp_q8_pack", &e);
  CHECK(e == CL_SUCCESS);
  cl_kernel ks = clCreateKernel(p, "tp_q8_rs_sum", &e);
  CHECK(e == CL_SUCCESS);
  cl_kernel ka = clCreateKernel(p, "tp_q8_rs_add_r", &e);
  CHECK(e == CL_SUCCESS);
  if (!kp || !ks || !ka) return;
  test_pack_kernel(c, kp);
  uint32_t seed = 1;
  for (int N : {2, 3, 4})
    for (int P : {1, 2, 3})
      for (int rows : {N, 17, 64})
        for (int E : {32, 96, 160}) {
          test_reduce(c, kp, ks, ka, N, rows, E, P, seed, (seed & 1) != 0);
          ++seed;
        }
}

int main() {
  test_format();
  test_switch();
  test_kernels();
  if (fails) {
    printf("test_tp_q8: %d of %d checks FAILED\n", fails, checks);
    return 1;
  }
  printf("test_tp_q8: all passed (%d checks)\n", checks);
  return 0;
}
