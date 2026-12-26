// Checks the MoE routing kernels of zero/kernels/moe.cl (moe_route, moe_route1) against a CPU computation on random
// logits: softmax weights (Qwen), top NU of NE experts, weights normalized over the selection,
// the shared-expert gate, the per-expert counts.
// moe_route_rows (the 2-8 tokens of a verification pass in one launch) against moe_route's ids and weights, bit for
// bit, and against the slots and tiles its ids give on the CPU.
// usage: test_route [kernel_file]
#include "../src/clrt.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// moe_route_rows for T tokens of NU experts in tiles of TM slots. The logits share a strong bias per expert, so that
// tokens choose the same experts and tiles fill
static bool check_rows(ClRt& cl, const std::string& src, std::mt19937& rng, int NE, int NU, int T, int TM) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int ldl = NE + 1, n = T * NU;
  std::vector<float> lg((size_t)T * ldl), bias(ldl);
  for (auto& x : bias) x = nd(rng) * 2.0f;
  for (int i = 0; i < T * ldl; ++i) lg[i] = nd(rng) + bias[i % ldl];
  cl_program pr = cl.build(src, "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread -DNE=" + std::to_string(NE) +
                                    " -DNU=" + std::to_string(NU) + " -DTM=" + std::to_string(TM) +
                                    " -DRT=" + std::to_string(T));
  cl_mem blg = cl.buffer(CL_MEM_READ_ONLY, lg.size() * 4, lg.data());
  std::vector<int> zero(NE, 0);
  cl_mem bc = cl.buffer(CL_MEM_READ_WRITE, NE * 4, zero.data());
  auto out = [&](size_t words) { return cl.buffer(CL_MEM_READ_WRITE, words * 4); };
  auto get = [&](cl_mem b, auto& v) {
    CL_CHECK(clEnqueueReadBuffer(cl.queue, b, CL_TRUE, 0, v.size() * 4, v.data(), 0, nullptr, nullptr));
  };
  std::vector<int> id0(n), id1(n), tl(1 + 3 * n), stok(n), inv(n);
  std::vector<float> w0(n), w1(n), g0(T), g1(T), swt(n);
  {
    cl_kernel k = cl.kernel(pr, "moe_route");
    cl_mem bid = out(n), bw = out(n), bg = out(T);
    int ld = ldl, tt = T;
    set_args(k, 0, blg, ld, tt, bid, bw, bg, bc);
    size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
    get(bid, id0), get(bw, w0), get(bg, g0);
  }
  {
    cl_kernel k = cl.kernel(pr, "moe_route_rows");
    cl_mem bid = out(n), bw = out(n), bg = out(T), bt = out(1 + 3 * n), bs = out(n), bsw = out(n), bi = out(n);
    int ld = ldl;
    set_args(k, 0, blg, ld, bid, bw, bg, bt, bs, bsw, bi);
    size_t g = (size_t)16 * T, l = g;
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 1, nullptr, &g, &l, 0, nullptr, nullptr));
    get(bid, id1), get(bw, w1), get(bg, g1), get(bt, tl), get(bs, stok), get(bsw, swt), get(bi, inv);
  }
  const bool same = id0 == id1 && !memcmp(w0.data(), w1.data(), n * 4) && !memcmp(g0.data(), g1.data(), T * 4);
  // the slots: (token, expert) pairs by expert, then token; the tiles: each expert's slots, TM at a time
  std::vector<int> ord(n), tiles(1, 0);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return id0[a] < id0[b]; });
  bool slots = true;
  int full = 0;
  for (int s = 0; s < n; ++s)
    slots = slots && stok[s] == ord[s] / NU && inv[ord[s]] == s && !memcmp(&swt[s], &w0[ord[s]], 4);
  for (int s = 0; s < n;) {
    const int e = id0[ord[s]];
    int m = 0;
    while (m < TM && s + m < n && id0[ord[s + m]] == e) ++m;
    tiles.insert(tiles.end(), {e, s, m});
    ++tiles[0], s += m, full = std::max(full, m);
  }
  tl.resize(tiles.size());
  const bool ok = same && slots && tl == tiles;
  printf("moe_route_rows T %d NU %2d TM %d: ids and weights %s, slots %s, %d tiles (up to %d slots) %s %s\n", T, NU, TM,
         same ? "same" : "DIFFER", slots ? "same" : "DIFFER", tiles[0], full, tl == tiles ? "same" : "DIFFER",
         ok ? "OK" : "FAIL");
  return ok;
}

int main(int argc, char** argv) {
  const std::string file = argc > 1 ? argv[1] : "zero/kernels/moe.cl";
  const std::string src = read_file(file);
  ClRt cl;
  if (!cl.init()) return 1;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  int fails = 0;
  const int NE = 256, NU = 6, T = 7, ldl = NE + 1;
  {
    std::vector<float> lg((size_t)T * ldl);
    for (auto& x : lg) x = nd(rng) * 2.0f;
    // CPU
    std::vector<int> rid((size_t)T * NU), rcount(NE, 0);
    std::vector<double> rw((size_t)T * NU), rg(T);
    for (int t = 0; t < T; ++t) {
      const float* l = &lg[(size_t)t * ldl];
      std::vector<int> idx(NE);
      std::iota(idx.begin(), idx.end(), 0);
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return l[a] > l[b]; });
      const double mx = l[idx[0]];
      double sum = 0;
      for (int k = 0; k < NU; ++k) {
        const int e = idx[k];
        rid[(size_t)t * NU + k] = e;
        rw[(size_t)t * NU + k] = std::exp(l[e] - mx);
        sum += rw[(size_t)t * NU + k];
        ++rcount[e];
      }
      for (int k = 0; k < NU; ++k) rw[(size_t)t * NU + k] /= sum;
      rg[t] = 1.0 / (1.0 + std::exp(-(double)l[NE]));
    }
    const std::string opts = "-cl-std=CL3.0 -cl-mad-enable -DNE=" + std::to_string(NE) + " -DNU=" + std::to_string(NU) +
                             " -DTM=16";
    cl_program pr = cl.build(src, opts);
    cl_mem blg = cl.buffer(CL_MEM_READ_ONLY, lg.size() * 4, lg.data());
    cl_mem bid = cl.buffer(CL_MEM_READ_WRITE, (size_t)T * NU * 4), bw = cl.buffer(CL_MEM_READ_WRITE, (size_t)T * NU * 4);
    cl_mem bg = cl.buffer(CL_MEM_READ_WRITE, (size_t)T * 4);
    std::vector<int> zero(NE, 0);
    cl_mem bc = cl.buffer(CL_MEM_READ_WRITE, NE * 4, zero.data());
    {
      cl_kernel k = cl.kernel(pr, "moe_route");
      int ld = ldl, tt = T;
      set_args(k, 0, blg, ld, tt, bid, bw, bg, bc);
      size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
      std::vector<int> id((size_t)T * NU), cnt(NE);
      std::vector<float> w((size_t)T * NU), g(T);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bid, CL_TRUE, 0, id.size() * 4, id.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bw, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bg, CL_TRUE, 0, g.size() * 4, g.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bc, CL_TRUE, 0, cnt.size() * 4, cnt.data(), 0, nullptr, nullptr));
      double ew = 0, eg = 0;
      for (size_t i = 0; i < w.size(); ++i) ew = std::max(ew, std::fabs(w[i] - rw[i]));
      for (int t = 0; t < T; ++t) eg = std::max(eg, std::fabs(g[t] - rg[t]));
      const bool ok = id == rid && cnt == rcount && ew < 1e-6 && eg < 1e-6;
      printf("moe_route  %-8s ids %s, counts %s, max weight err %.1e, gate err %.1e %s\n", "softmax",
             id == rid ? "same" : "DIFFER", cnt == rcount ? "same" : "DIFFER", ew, eg, ok ? "OK" : "FAIL");
      fails += !ok;
    }
    {  // one token: the first row
      cl_kernel k = cl.kernel(pr, "moe_route1");
      cl_mem tiles = cl.buffer(CL_MEM_READ_WRITE, (1 + 3 * NU) * 4), stok = cl.buffer(CL_MEM_READ_WRITE, NU * 4);
      cl_mem swt = cl.buffer(CL_MEM_READ_WRITE, NU * 4), inv = cl.buffer(CL_MEM_READ_WRITE, NU * 4);
      set_args(k, 0, blg, bg, tiles, stok, swt, inv);
      size_t g1 = 16, l1 = 16;
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 1, nullptr, &g1, &l1, 0, nullptr, nullptr));
      std::vector<int> tl(1 + 3 * NU);
      std::vector<float> w(NU), g(1);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, tiles, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl.queue, swt, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bg, CL_TRUE, 0, 4, g.data(), 0, nullptr, nullptr));
      bool ids_ok = tl[0] == NU;
      double ew = 0;
      for (int k2 = 0; k2 < NU; ++k2) {
        ids_ok = ids_ok && tl[1 + 3 * k2] == rid[k2];
        ew = std::max(ew, std::fabs(w[k2] - rw[k2]));
      }
      const double eg = std::fabs(g[0] - rg[0]);
      const bool ok = ids_ok && ew < 1e-6 && eg < 1e-6;
      printf("moe_route1 %-8s ids %s, max weight err %.1e, gate err %.1e %s\n", "softmax",
             ids_ok ? "same" : "DIFFER", ew, eg, ok ? "OK" : "FAIL");
      fails += !ok;
    }
  }
  for (int t = 2; t <= 8; ++t)
    for (int tm : {1, 4, 8}) fails += !check_rows(cl, src, rng, NE, 8, t, tm);
  fails += !check_rows(cl, src, rng, 184, 8, 5, 4);  // (an expert count that is no multiple of 16)
  fails += !check_rows(cl, src, rng, NE, 6, 7, 2);
  fails += !check_rows(cl, src, rng, NE, 16, 8, 8);
  printf(fails ? "test_route: %d FAILED\n" : "test_route: all passed\n", fails);
  return fails ? 1 : 0;
}
