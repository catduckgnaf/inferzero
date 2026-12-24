// Checks the hyper-connection kernels of zero/kernels/ops.cl (Qwen3.8 Flash Next) against a CPU computation on
// random data: hc_norm_quant, hc_lo_quant, hc_gate_mean_quant, hc_combine;
// and hc_upmix (hc_x.cl) against the separate kernels. usage: test_hc [kernel_file]
#include "../src/clrt.h"
#include "../src/quants.h"
#include "../zero/hc_rows.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static double rel_err(const std::vector<float>& a, const std::vector<double>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i]) * (a[i] - b[i]); den += b[i] * b[i]; }
  return std::sqrt(num / std::max(den, 1e-30));
}
// int8 activations: elements whose dequantized value differs by more than one step from the CPU quantizer's
static int quant_mismatch(const std::vector<int8_t>& aq, const std::vector<float>& asc, const std::vector<float>& ref, int M,
                          int K, int Mv) {
  std::vector<int8_t> q2((size_t)M * K);
  std::vector<float> s2((size_t)(K / 32) * M);
  std::vector<uint16_t> a2((size_t)(K / 16) * M);
  quantize_act_cpu(ref.data(), M, K, q2.data(), s2.data(), a2.data(), true);
  int bad = 0;
  for (int m = 0; m < Mv; ++m)
    for (int k = 0; k < K; ++k) {
      const float g = aq[(size_t)m * K + k] * asc[(size_t)(k / 32) * M + m], c = q2[(size_t)m * K + k] * s2[(size_t)(k / 32) * M + m];
      if (std::fabs(g - c) > 1.01f * s2[(size_t)(k / 32) * M + m] + 1e-12f) ++bad;
    }
  return bad;
}

int main(int argc, char** argv) {
  // (the non-GEMM kernels are kept in parts since 2026-11-03, KernelParts in zero/clrt.h: all of them, in order)
  const std::string file = argc > 1 ? argv[1] : "";
  auto ops_src = [&]() {
    if (!file.empty()) return read_file(file);
    std::string s;
    for (const char* f : {"ops.cl", "gemm/tile.h.cl", "ops_attn.cl", "ops_attn_g.cl", "ops_vit.cl", "ops_flashnext.cl", "ops_dflash.cl"})
      s += read_file(std::string("zero/kernels/") + f);
    return s;
  };
  const int E = 2560, HC = 4, HD = HC * E, LR = 320, KP = 512, M = 16, Mv = 7;
  const float eps = 1e-6f;
  ClRt cl;
  if (!cl.init()) return 1;
  // (every build with the engine's options for this GPU: -DNO_SG8 where it has no 8-lane sub-groups (Xe2 / Xe3), as
  //  zero/engine_setup.h adds it; without it the ops parts' 8-lane kernels stopped the test on a B580, 2026-12-23)
  auto bld = [&](const std::string& src, const std::string& opts) {
    return cl.build(src, opts + (cl.sg8 ? "" : " -DNO_SG8"));
  };
  cl_program prog = bld(ops_src(), "-cl-std=CL3.0 -cl-mad-enable");
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto rnd = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = nd(rng) * sc; return v; };
  int fails = 0;
  // n random Q6_K superblocks as the mixers' Q8S and Q6S rows, by the engine's packers (zero/hc_rows.h)
  auto q6_rows = [&](size_t n, std::vector<uint8_t>& q8s, std::vector<uint8_t>& q6s) {
    const size_t sbb = (size_t)gguf_sb_bytes(GGML_Q6_K);
    std::vector<uint8_t> sb(sbb);
    q8s.resize(n * hcrows::kQ8sBytes), q6s.resize(n * hcrows::kQ6sBytes);
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
      for (auto& x : sb) x = (uint8_t)(rng() & 255);
      const uint16_t d = (uint16_t)(0x0800 + rng() % 0x400);  // (the scale, a small half: the last two bytes)
      memcpy(&sb[sbb - 2], &d, 2);
      ok = hcrows::q8s_sb(sb.data(), &q8s[i * hcrows::kQ8sBytes]) && ok;
      hcrows::q6s_sb(sb.data(), &q6s[i * hcrows::kQ6sBytes]);
    }
    return ok;
  };

  // hc_norm_quant
  auto res = rnd((size_t)M * HD, 2.0f), w = rnd(HD, 0.3f);
  for (auto& x : w) x += 1.0f;
  std::vector<float> xn((size_t)M * HD);
  {
    cl_mem bres = cl.buffer(CL_MEM_READ_WRITE, res.size() * 4, res.data()), bw = cl.buffer(CL_MEM_READ_ONLY, w.size() * 4, w.data());
    cl_mem bxn = cl.buffer(CL_MEM_READ_WRITE, xn.size() * 4), baq = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * HD);
    cl_mem basc = cl.buffer(CL_MEM_READ_WRITE, (size_t)(HD / 32) * M * 4), babs = cl.buffer(CL_MEM_READ_WRITE, (size_t)(HD / 16) * M * 2);
    cl_kernel k = cl.kernel(prog, "hc_norm_quant");
    int e = E, hc = HC, mm = M, mv = Mv, a32 = 1;
    float ep = eps;
    int r0 = 0;
    set_args(k, 0, bres, r0, bw, e, hc, mm, mv, ep, bxn, baq, basc, babs, a32);
    size_t gws[2] = {256, (size_t)M}, lws[2] = {256, 1};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
    std::vector<int8_t> aq((size_t)M * HD);
    std::vector<float> asc((size_t)(HD / 32) * M);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bxn, CL_TRUE, 0, xn.size() * 4, xn.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl.queue, baq, CL_TRUE, 0, aq.size(), aq.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl.queue, basc, CL_TRUE, 0, asc.size() * 4, asc.data(), 0, nullptr, nullptr));
    std::vector<double> ref((size_t)M * HD, 0.0);
    for (int m = 0; m < Mv; ++m)
      for (int c = 0; c < HC; ++c) {
        double ss = 0;
        for (int i = 0; i < E; ++i) ss += (double)res[(size_t)m * HD + c * E + i] * res[(size_t)m * HD + c * E + i];
        const double r = 1.0 / std::sqrt(ss / E + eps);
        for (int i = 0; i < E; ++i) ref[(size_t)m * HD + c * E + i] = res[(size_t)m * HD + c * E + i] * r * w[c * E + i];
      }
    const double er = rel_err(xn, ref);
    const int qb = quant_mismatch(aq, asc, xn, M, HD, Mv);
    printf("hc_norm_quant: xn rel err %.2e, int8 off by > 1 step: %d of %d %s\n", er, qb, Mv * HD, er < 1e-6 && qb == 0 ? "OK" : "FAIL");
    fails += !(er < 1e-6 && qb == 0);
  }
  // hc_lo_quant
  {
    auto lo = rnd((size_t)M * LR, 3.0f);
    cl_mem blo = cl.buffer(CL_MEM_READ_ONLY, lo.size() * 4, lo.data()), baq = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * KP);
    cl_mem basc = cl.buffer(CL_MEM_READ_WRITE, (size_t)(KP / 32) * M * 4), babs = cl.buffer(CL_MEM_READ_WRITE, (size_t)(KP / 16) * M * 2);
    cl_kernel k = cl.kernel(prog, "hc_lo_quant");
    int lr = LR, kp = KP, hc = HC, mm = M, mv = Mv, a32 = 1;
    set_args(k, 0, blo, lr, lr, kp, hc, mm, mv, baq, basc, babs, a32);
    size_t gws[2] = {(size_t)16 * KP / 256, (size_t)M}, lws[2] = {16, 1};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
    std::vector<int8_t> aq((size_t)M * KP);
    std::vector<float> asc((size_t)(KP / 32) * M);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, baq, CL_TRUE, 0, aq.size(), aq.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl.queue, basc, CL_TRUE, 0, asc.size() * 4, asc.data(), 0, nullptr, nullptr));
    std::vector<float> ref((size_t)M * KP, 0.0f);
    for (int m = 0; m < Mv; ++m)
      for (int i = 0; i < LR; ++i) { const float v = lo[(size_t)m * LR + i] / HC; ref[(size_t)m * KP + i] = v / (1.0f + std::exp(-v)); }
    const int qb = quant_mismatch(aq, asc, ref, M, KP, Mv);
    int pad_bad = 0;
    for (int m = 0; m < M; ++m)
      for (int i = (m < Mv ? LR : 0); i < KP; ++i) pad_bad += aq[(size_t)m * KP + i] != 0;
    printf("hc_lo_quant: int8 off by > 1 step: %d of %d, non-zero padding: %d %s\n", qb, Mv * KP, pad_bad, qb == 0 && !pad_bad ? "OK" : "FAIL");
    fails += !(qb == 0 && !pad_bad);
  }
  // hc_gate_mean_quant (xn from the first test)
  {
    auto gate = rnd((size_t)M * HD, 2.0f);
    cl_mem bxn = cl.buffer(CL_MEM_READ_ONLY, xn.size() * 4, xn.data()), bg = cl.buffer(CL_MEM_READ_ONLY, gate.size() * 4, gate.data());
    cl_mem bmix = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * E * 4), baq = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * E);
    cl_mem basc = cl.buffer(CL_MEM_READ_WRITE, (size_t)(E / 32) * M * 4), babs = cl.buffer(CL_MEM_READ_WRITE, (size_t)(E / 16) * M * 2);
    cl_kernel k = cl.kernel(prog, "hc_gate_mean_quant");
    int e = E, hc = HC, mm = M, mv = Mv, a32 = 1;
    set_args(k, 0, bxn, bg, e, hc, mm, mv, bmix, baq, basc, babs, a32);
    size_t gws[2] = {256, (size_t)M}, lws[2] = {256, 1};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
    std::vector<float> mix((size_t)M * E), asc((size_t)(E / 32) * M);
    std::vector<int8_t> aq((size_t)M * E);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bmix, CL_TRUE, 0, mix.size() * 4, mix.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl.queue, baq, CL_TRUE, 0, aq.size(), aq.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl.queue, basc, CL_TRUE, 0, asc.size() * 4, asc.data(), 0, nullptr, nullptr));
    std::vector<double> ref((size_t)M * E, 0.0);
    for (int m = 0; m < Mv; ++m)
      for (int i = 0; i < E; ++i) {
        double acc = 0;
        for (int c = 0; c < HC; ++c) { const size_t j = (size_t)m * HD + c * E + i; acc += xn[j] / (1.0 + std::exp(-(double)gate[j])); }
        ref[(size_t)m * E + i] = acc / HC;
      }
    const double er = rel_err(mix, ref);
    const int qb = quant_mismatch(aq, asc, mix, M, E, Mv);
    printf("hc_gate_mean_quant: mixed rel err %.2e, int8 off by > 1 step: %d of %d %s\n", er, qb, Mv * E, er < 1e-5 && qb == 0 ? "OK" : "FAIL");
    fails += !(er < 1e-5 && qb == 0);
  }
  // (hc_upmix's forms: tokens; negative: 16-lane DPAS emulated; + 100: real 16-lane DPAS with the 2D reads, -DHX_2D)
  std::vector<int> upmix_forms = {8, 16, 32, -16, -32};
  {
    char ext[16384] = {};
    clGetDeviceInfo(cl.device, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, nullptr);
    if (!cl.sg8 && strstr(ext, "cl_intel_subgroup_matrix_multiply_accumulate") &&
        strstr(ext, "cl_intel_subgroup_2d_block_io"))
      upmix_forms.insert(upmix_forms.end(), {108, 116});
  }
  auto upmix_xmx = [](int form) {
    return std::string(form < 0 ? " -DHX_XMX -DTILE_EMU" : form > 100 ? " -DHX_XMX -DHX_2D" : "");
  };
  auto upmix_name = [](int form) { return form < 0 ? "DPAS emulated" : form > 100 ? "DPAS, 2D reads" : "DP4a"; };
  // hc_upmix (hc_x.cl): the up projection's two int8 passes and the gated mean in one launch, bit for bit the separate
  // ones: gemm.cl QTYPE 8 (Q8_0 rows), hc_gemm_q8s (Q8S rows) or hc_gemm_q4s (Q4S rows, 2026-12-23) twice, the second
  // added, then hc_gate_mean_quant
  {
    const int UM = 32, UE = 2048, UW = HC * UE, UK = 256;
    auto bytes = [&](size_t n) {
      std::vector<int8_t> v(n);
      for (auto& x : v) x = (int8_t)((int)(rng() % 255) - 127);
      return v;
    };
    auto pos = [&](size_t n, float sc) { auto v = rnd(n, sc); for (auto& x : v) x = std::fabs(x); return v; };
    auto rows = [&](const void* p, size_t n) { return cl.buffer(CL_MEM_READ_WRITE, n, (void*)p); };
    auto a0 = bytes((size_t)UM * UK), a1 = bytes((size_t)UM * UK);
    auto s0 = pos(UM, 0.02f), s1 = pos(UM, 0.0002f), uxn = rnd((size_t)UM * UW, 1.0f);
    std::vector<uint16_t> ab((size_t)UM * (UK / 16), 0);  // (the types without mins do not read it)
    cl_mem ba[2] = {rows(a0.data(), a0.size()), rows(a1.data(), a1.size())};
    cl_mem bs[2] = {rows(s0.data(), s0.size() * 4), rows(s1.data(), s1.size() * 4)};
    cl_mem bx = rows(uxn.data(), uxn.size() * 4), bab = rows(ab.data(), ab.size() * 2);
    cl_mem bg = cl.buffer(CL_MEM_READ_WRITE, (size_t)UM * UW * 4);
    cl_mem bm = cl.buffer(CL_MEM_READ_WRITE, (size_t)UM * UE * 4);
    cl_mem bq = cl.buffer(CL_MEM_READ_WRITE, (size_t)UM * UE);
    cl_mem bqs = cl.buffer(CL_MEM_READ_WRITE, (size_t)UM * (UE / 32) * 4);
    cl_mem bqa = cl.buffer(CL_MEM_READ_WRITE, (size_t)UM * (UE / 16) * 2);
    const std::string std_opts = "-cl-std=CL3.0 -cl-mad-enable ";
    cl_program pg = bld(read_file("zero/kernels/gemm.cl"), std_opts + "-cl-intel-256-GRF-per-thread -DQTYPE=8");
    cl_program pq = bld(ops_src(), std_opts + "-DHCF_ROWS=16");
    cl_program pq6 = bld(ops_src(), std_opts + "-DHCF_ROWS=16 -DHC_Q6S");
    // (a two-pass model's: the residual's rows behind the values', both passes in one sum, -DHX_CHAIN)
    cl_program pq2 = bld(ops_src(), std_opts + "-DHCF_ROWS=16 -DQ2_AQ=" + std::to_string(UM * UK) + " -DQ2_SC=" +
                                             std::to_string(UM) + " -DQ2_AB=" + std::to_string(UM * UK / 16));
    auto a01 = a0;
    a01.insert(a01.end(), a1.begin(), a1.end());
    auto s01 = s0;
    s01.insert(s01.end(), s1.begin(), s1.end());
    cl_mem ba2 = rows(a01.data(), a01.size()), bs2 = rows(s01.data(), s01.size() * 4);
    const std::string hx = read_file("zero/kernels/gemm/tile.h.cl") + "\n" + read_file("zero/kernels/hc_x.cl");
    for (int rt = 0; rt < 7; ++rt) {
      // (5, 6: Q6S, Q8S's values in 224 bytes, against the separate launches on the same values' Q8S rows)
      const bool q6s = rt > 4, q4s = rt == 3 || rt == 4, q8s = rt == 1 || rt == 2 || q6s;
      const bool chain = rt == 2 || rt == 4 || rt == 6;
      // (Q8_0: W8 values and a scale per 32; Q8S: 16 scales, then the 256 values, a row; Q4S: 8 scales, 8 mins, then
      //  the 256 4-bit steps, any bytes, a row)
      const size_t rb = q4s ? 192 : q8s ? 320 : 256;
      auto wv = bytes((size_t)UW * rb);
      auto wd = pos((size_t)UW * (q4s || q8s ? 16 : 8), 0.01f);
      if (q4s || q8s)
        for (int n = 0; n < UW; ++n) memcpy(&wv[(size_t)n * rb], &wd[(size_t)n * 16], 64);
      std::vector<uint8_t> r8, r6;
      if (q6s) {
        fails += !q6_rows((size_t)UW, r8, r6);
        memcpy(wv.data(), r8.data(), wv.size());
      }
      cl_mem bw = rows(wv.data(), wv.size()), bh = rows(wd.data(), wd.size() * 4);
      cl_mem bwx = q6s ? rows(r6.data(), r6.size()) : bw;
      if (q6s && !chain) {  // (hc_gemm_q8s -DHC_Q6S against hc_gemm_q8s)
        std::vector<float> g8[2];
        for (int f = 0; f < 2; ++f) {
          int m = UM, n = UW, kk = UK, acc = 0;
          cl_kernel k = cl.kernel(f ? pq6 : pq, "hc_gemm_q8s");
          set_args(k, 0, ba[0], bs[0], kk, f ? bwx : bw, n, bg, n, m, acc);
          size_t g[2] = {(size_t)UW, (size_t)UM / 16}, l[2] = {256, 1};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr));
          g8[f].resize((size_t)UM * UW);
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bg, CL_TRUE, 0, g8[f].size() * 4, g8[f].data(), 0, nullptr, nullptr));
        }
        const bool same = memcmp(g8[0].data(), g8[1].data(), g8[0].size() * 4) == 0;
        printf("hc_gemm_q8s, Q6S rows: the Q8S rows' products bit for bit %s\n", same ? "OK" : "FAIL");
        fails += !same;
      }
      for (int acc = 0; acc < (chain ? 1 : 2); ++acc) {
        int m = UM, n = UW, kk = UK, off = 0, rg = 4, b0 = 0, b1 = 1;
        if (q4s || q8s) {
          cl_kernel k = cl.kernel(chain ? pq2 : pq, q4s ? "hc_gemm_q4s" : "hc_gemm_q8s");
          set_args(k, 0, chain ? ba2 : ba[acc], chain ? bs2 : bs[acc], kk, bw, n, bg, n, m, acc);
          size_t g[2] = {(size_t)UW, (size_t)UM / 16}, l[2] = {256, 1};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr));
        } else {
          cl_kernel k = cl.kernel(pg, "gemm");
          set_args(k, 0, bw, bh, ba[acc], bs[acc], bab, bg, m, n, kk, n, off, acc, rg, b0, b1);
          size_t g[2] = {(size_t)UW * (UM / 16), 1}, l[2] = {16, 1};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr));
        }
      }
      int e = UE, hc = HC, m = UM, a32 = 1;
      cl_kernel k = cl.kernel(prog, "hc_gate_mean_quant");
      set_args(k, 0, bx, bg, e, hc, m, m, bm, bq, bqs, bqa, a32);
      size_t g[2] = {256, (size_t)UM}, l[2] = {256, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr));
      std::vector<float> want((size_t)UM * UE), got(want.size());
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bm, CL_TRUE, 0, want.size() * 4, want.data(), 0, nullptr, nullptr));
      // (the mean's int8 rows from the stored mean, -DHC_MEAN, against the full form's, in the two-pass layout: the
      //  residual showed a product the compiler folded otherwise, a B580, 2026-12-15. As this GPU's compiler builds it)
      {
        const size_t nq = (size_t)UM * UE, ns = (size_t)UM * (UE / 32) * 4, nb = (size_t)UM * (UE / 16) * 2;
        const std::string d = "-DQ2_AQ=" + std::to_string(nq) + " -DQ2_SC=" + std::to_string(ns / 4) + " -DQ2_AB=" +
                              std::to_string(nb / 2);
        std::vector<uint8_t> r[2];
        for (int mean = 0; mean < 2; ++mean) {
          std::vector<uint8_t> z(nq * 2, 0x5a);
          cl_mem mm = cl.buffer(CL_MEM_READ_WRITE, want.size() * 4, want.data());
          cl_mem o[3] = {rows(z.data(), nq * 2), rows(z.data(), ns * 2), rows(z.data(), nb * 2)};
          const std::string o2 = std_opts + d + (mean ? " -DHC_MEAN" : "");
          cl_kernel km = cl.kernel(bld(ops_src(), o2), "hc_gate_mean_quant");
          a32 = 0;
          set_args(km, 0, bx, bg, e, hc, m, m, mm, o[0], o[1], o[2], a32);
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, km, 2, nullptr, g, l, 0, nullptr, nullptr));
          const size_t n[4] = {nq * 2, ns * 2, nb * 2, want.size() * 4};
          for (int i = 0; i < 4; ++i) {
            std::vector<uint8_t> v(n[i]);
            CL_CHECK(clEnqueueReadBuffer(cl.queue, i < 3 ? o[i] : mm, CL_TRUE, 0, n[i], v.data(), 0, nullptr, nullptr));
            r[mean].insert(r[mean].end(), v.begin(), v.end());
          }
        }
        const bool same = r[0] == r[1];
        printf("hc_gate_mean_quant from the stored mean, two-pass layout: the full form's rows bit for bit %s\n",
               same ? "OK" : "FAIL");
        fails += !same;
      }
      // (negative: the 16-lane DPAS form, its products emulated)
      for (int form : upmix_forms)
      for (int ah = 0; ah < 2; ++ah) {  // (-DHX_AHEAD: the rows read ahead)
        const int tm = std::abs(form) % 100;
        cl_program px = bld(hx, std_opts + (tm > 8 ? "-cl-intel-256-GRF-per-thread " : "") + "-DHX_TM=" +
                                         std::to_string(tm) + (q6s ? " -DHX_Q6S" : q8s ? " -DHX_Q8S" : "") +
                                         (q4s ? " -DHX_Q4S" : "") +
                                         (chain ? " -DHX_CHAIN" : "") +
                                         upmix_xmx(form) + (ah ? " -DHX_AHEAD" : ""));
        cl_kernel kx = cl.kernel(px, "hc_upmix");
        cl_mem out = cl.buffer(CL_MEM_READ_WRITE, got.size() * 4);
        set_args(kx, 0, bwx, bh, ba[0], bs[0], ba[1], bs[1], bx, e, hc, out);
        size_t gx[2] = {(size_t)UE, (size_t)UM / tm}, lx[2] = {16, 1};
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kx, 2, nullptr, gx, lx, 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl.queue, out, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
        double sum = 0;
        for (float x : want) sum += std::fabs(x);
        const bool same = memcmp(want.data(), got.data(), got.size() * 4) == 0 && sum > 0 && std::isfinite(sum);
        printf("hc_upmix, %s rows%s, %d tokens, %s%s: the separate launches' mean bit for bit (mean |x| %.3g) %s\n",
               q4s ? "Q4S" : q6s ? "Q6S" : q8s ? "Q8S" : "Q8_0", chain ? " chained" : "", tm, upmix_name(form),
               ah ? ", rows ahead" : "",
               sum / want.size(), same ? "OK" : "FAIL");
        fails += !same;
      }
    }
  }
  // ARC_HC_CNORM: hc_norm_quant -DHN_ADD ... bit for bit hc_combine, the plain hc_norm_quant and hc_xn_quant_res; then
  // hc_upmix -DHX_RES (xn from the streams and their 1 / rms) bit for bit the form that reads xn. Rows past the tokens
  // hold infinities, which no output may show
  {
    const int CM = 32, CV = 27, CE = 2048, CW = HC * CE, LD = 272, OFF = 256, CK = 256;
    auto r0v = rnd((size_t)CM * CW, 2.0f), nw = rnd(CW, 0.3f), bo = rnd((size_t)CM * CE, 1.0f);
    auto lo = rnd((size_t)CM * LD, 4.0f);
    for (size_t i = (size_t)CV * CW; i < r0v.size(); ++i) r0v[i] = INFINITY;
    auto mem = [&](size_t n) {
      std::vector<uint8_t> z(n, 0x5a);
      return cl.buffer(CL_MEM_READ_WRITE, n, z.data());
    };
    auto buf_of = [&](const std::vector<float>& v) {
      return cl.buffer(CL_MEM_READ_WRITE, v.size() * 4, (void*)v.data());
    };
    auto read = [&](cl_mem b, size_t n) {
      std::vector<uint8_t> v(n);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, b, CL_TRUE, 0, n, v.data(), 0, nullptr, nullptr));
      return v;
    };
    auto go = [&](cl_kernel k, size_t g0, size_t g1, size_t l0) {
      size_t g[2] = {g0, g1}, l[2] = {l0, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr));
    };
    const size_t nq = (size_t)CM * CW, ns = (size_t)CM * (CW / 256) * 4, nb = (size_t)CM * (CW / 16) * 2;
    cl_mem bw = buf_of(nw), bout = buf_of(bo), blo = buf_of(lo);
    int rr = 0, e = CE, hc = HC, mm = CM, mv = CV, a32 = 0, ld = LD, off = OFF, kk = CW;
    float ep = eps;
    const std::string base = "-cl-std=CL3.0 -cl-mad-enable ";
    cl_mem bres = nullptr, bxn = nullptr, brinv = mem((size_t)CM * HC * 4);
    // (q2: the two-pass layout, the residual's rows behind the values'; else hc_xn_quant_res's / -DHN_RES's own)
    for (int q2 = 0; q2 < 2; ++q2) {
      const std::string d = q2 ? " -DQ2_AQ=" + std::to_string(nq) + " -DQ2_SC=" + std::to_string(ns / 4) +
                                     " -DQ2_AB=" + std::to_string(nb / 2)
                               : std::string();
      struct Out { cl_mem x, xn, q, s, b, rq, rs, rb; };
      auto outs = [&] {
        return Out{buf_of(r0v), mem(nq * 4), mem(nq * 2), mem(ns * 2), mem(nb * 2), mem(nq), mem(ns), mem(nb)};
      };
      cl_program ps = bld(ops_src(), base + d);
      for (int add = 0; add < 2; ++add) {
        const Out a = outs();
        if (add) {
          cl_kernel k = cl.kernel(ps, "hc_combine");
          set_args(k, 0, a.x, bout, blo, ld, off, e, hc);
          size_t g[2] = {(size_t)CW, (size_t)CV};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, nullptr, 0, nullptr, nullptr));
        }
        cl_kernel kn = cl.kernel(ps, "hc_norm_quant");
        set_args(kn, 0, a.x, rr, bw, e, hc, mm, mv, ep, a.xn, a.q, a.s, a.b, a32);
        go(kn, 256, CM, 256);
        if (!q2) {
          cl_kernel k = cl.kernel(ps, "hc_xn_quant_res");
          set_args(k, 0, a.xn, kk, mm, mv, a.rq, a.rs, a.rb, a32);
          go(k, (size_t)CW / 16, CM, 16);
        }
        for (int noxn = 0; noxn < 2; ++noxn) {
          const Out f = outs();
          const std::string forms = std::string(add ? "-DHN_ADD " : "") + "-DHN_RINV" + (noxn ? " -DHN_NOXN" : "") +
                                    (q2 ? "" : " -DHN_RES");
          cl_program pf = bld(ops_src(), base + forms + d);
          cl_kernel k = cl.kernel(pf, "hc_norm_quant");
          set_args(k, 0, f.x, rr, bw, e, hc, mm, mv, ep, f.xn, f.q, f.s, f.b, a32);
          int n = 13;
          if (add) set_args(k, n, bout, blo, ld, off), n += 4;
          set_args(k, n, brinv);
          if (!q2) set_args(k, n + 1, f.rq, f.rs, f.rb);
          go(k, 256, CM, 256);
          const bool same = read(a.x, nq * 4) == read(f.x, nq * 4) && read(a.q, nq * 2) == read(f.q, nq * 2) &&
                            read(a.s, ns * 2) == read(f.s, ns * 2) && read(a.b, nb * 2) == read(f.b, nb * 2) &&
                            (q2 || (read(a.rq, nq) == read(f.rq, nq) && read(a.rs, ns) == read(f.rs, ns) &&
                                    read(a.rb, nb) == read(f.rb, nb))) &&
                            (noxn || read(a.xn, nq * 4) == read(f.xn, nq * 4));
          printf("hc_norm_quant fused%s%s%s: the separate launches bit for bit %s\n", add ? ", the combine" : "",
                 noxn ? ", no xn" : "", q2 ? ", two-pass layout" : ", the residual's rows", same ? "OK" : "FAIL");
          fails += !same;
        }
        bres = a.x, bxn = a.xn;
      }
    }
    // (the streams after the combine, their xn and the last launch's 1 / rms)
    std::vector<int8_t> wv((size_t)CW * 320), q((size_t)CM * CK);
    for (auto& x : wv) x = (int8_t)((int)(rng() % 255) - 127);
    for (auto& x : q) x = (int8_t)((int)(rng() % 255) - 127);
    for (int n = 0; n < CW; ++n)
      for (int g = 0; g < 16; ++g) ((float*)&wv[(size_t)n * 320])[g] = 0.0001f * (1 + (n + g) % 90);
    std::vector<float> sc(CM, 0.01f);
    cl_mem bwv = cl.buffer(CL_MEM_READ_WRITE, wv.size(), wv.data());
    cl_mem bq = cl.buffer(CL_MEM_READ_WRITE, q.size(), q.data());
    cl_mem bsc = buf_of(sc);
    const std::string hx = read_file("zero/kernels/gemm/tile.h.cl") + "\n" + read_file("zero/kernels/hc_x.cl");
    for (int form : upmix_forms) {
      const int tm = std::abs(form) % 100;
      const std::string d = base + (tm > 8 ? "-cl-intel-256-GRF-per-thread " : "") + "-DHX_Q8S -DHX_TM=" +
                            std::to_string(tm) + upmix_xmx(form);
      std::vector<uint8_t> r[4];
      for (int f = 0; f < 4; ++f) {  // (f & 1: from the streams; f & 2: the rows read ahead)
        const int rs = f & 1;
        cl_kernel k = cl.kernel(bld(hx, d + (rs ? " -DHX_RES" : "") + (f & 2 ? " -DHX_AHEAD" : "")), "hc_upmix");
        cl_mem out = mem((size_t)CM * CE * 4);
        set_args(k, 0, bwv, bwv, bq, bsc, bq, bsc, rs ? bres : bxn, e, hc, out);
        if (rs) set_args(k, 10, bw, brinv);
        go(k, CE, CM / tm, 16);
        r[f] = read(out, (size_t)CM * CE * 4);
      }
      double sum = 0;
      for (int i = 0; i < CV * CE; ++i) sum += std::fabs(((const float*)r[0].data())[i]);
      const bool same = r[0] == r[1] && r[0] == r[2] && r[0] == r[3] && sum > 0 && std::isfinite(sum);
      printf("hc_upmix from the streams, %d tokens, %s, rows ahead or not: the stored xn's mean bit for bit %s\n", tm,
             upmix_name(form), same ? "OK" : "FAIL");
      fails += !same;
    }
    if (cl.sg8) {
      char ext8[16384] = {};
      clGetDeviceInfo(cl.device, CL_DEVICE_EXTENSIONS, sizeof(ext8) - 1, ext8, nullptr);
      const bool real_x8 = strstr(ext8, "cl_intel_subgroup_matrix_multiply_accumulate") != nullptr;
      // hc_upmix 8-lane XMX across Q8_0, Q8S, Q8S chained, Q4S, Q4S chained (vs DP4a bit-for-bit)
      auto bytes8 = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& x : v) x = (uint8_t)(rng() & 255);
        return v;
      };
      const int UW8 = HC * CE;
      std::vector<float> a0s_v = sc, a1s_v = sc;
      auto qa0 = bytes8((size_t)CM * 256), qa1 = bytes8((size_t)CM * 256);
      cl_mem bqa0 = cl.buffer(CL_MEM_READ_ONLY, qa0.size(), qa0.data());
      cl_mem bqa1 = cl.buffer(CL_MEM_READ_ONLY, qa1.size(), qa1.data());
      cl_mem bsa0 = buf_of(a0s_v), bsa1 = buf_of(a1s_v);
      for (int rt = 0; rt < 7; ++rt) {
        const bool q6s = rt > 4, q4s = rt == 3 || rt == 4, q8s = rt == 1 || rt == 2 || q6s;
        const bool chain = rt == 2 || rt == 4 || rt == 6;
        const size_t rb = q4s ? 192 : q8s ? 320 : 256;
        auto wv8 = bytes8((size_t)UW8 * rb);
        auto wd8 = rnd((size_t)UW8 * (q4s || q8s ? 16 : 8), 0.01f);
        for (auto& x : wd8) x = std::fabs(x);
        if (q4s || q8s)
          for (int n = 0; n < UW8; ++n) memcpy(&wv8[(size_t)n * rb], &wd8[(size_t)n * 16], 64);
        std::vector<uint8_t> r6;
        if (q6s) fails += !q6_rows((size_t)UW8, wv8, r6);
        cl_mem bw8 = cl.buffer(CL_MEM_READ_ONLY, wv8.size(), wv8.data()), bh8 = buf_of(wd8);
        cl_mem bw8x = q6s ? cl.buffer(CL_MEM_READ_ONLY, r6.size(), r6.data()) : bw8;
        const std::string cflag = chain ? " -DHX_CHAIN" : "";
        const std::string rflag = (q8s ? " -DHX_Q8S" : q4s ? " -DHX_Q4S" : "") + cflag;
        const std::string xflag = q6s ? " -DHX_Q6S" + cflag : rflag;
        const char* rname = q6s   ? (chain ? "Q6S chained" : "Q6S")
                            : q4s ? (chain ? "Q4S chained" : "Q4S")
                            : q8s ? (chain ? "Q8S chained" : "Q8S")
                                  : "Q8_0";
        for (int tm : {8, 16}) {
          const std::string grf_d = tm > 8 ? "-cl-intel-256-GRF-per-thread " : "";
          cl_kernel kref = cl.kernel(bld(hx, base + grf_d + "-DHX_TM=" + std::to_string(tm) + rflag), "hc_upmix");
          cl_mem oref = mem((size_t)CM * CE * 4);
          set_args(kref, 0, bw8, bh8, bqa0, bsa0, bqa1, bsa1, bxn, e, hc, oref);
          go(kref, CE, CM / tm, 16);
          const auto want = read(oref, (size_t)CM * CE * 4);
          for (int emu = real_x8 ? 0 : 1; emu < 2; ++emu) {
            const std::string grf_8 =
                emu || tm > 16 || (tm > 8 && (q8s || q4s) && !chain) ? "-cl-intel-256-GRF-per-thread " : "";
            for (int ah = 0; ah < 2; ++ah) {
              const std::string d = base + grf_8 + "-DHX_TM=" + std::to_string(tm) + xflag + " -DHX_XMX8" +
                                    (emu ? " -DX8_EMU" : "") + (ah ? " -DHX_AHEAD" : "");
              cl_kernel k8 = cl.kernel(bld(hx, d), "hc_upmix");
              cl_mem o8 = mem((size_t)CM * CE * 4);
              set_args(k8, 0, bw8x, bh8, bqa0, bsa0, bqa1, bsa1, bxn, e, hc, o8);
              go(k8, CE, CM / tm, 8);
              const auto got = read(o8, (size_t)CM * CE * 4);
              const bool same = got == want;
              printf("hc_upmix %s, %d tokens, 8-lane XMX%s%s: DP4a bit for bit %s\n", rname, tm,
                     emu ? " emulated" : "", ah ? ", rows ahead" : "", same ? "OK" : "FAIL");
              fails += !same;
            }
          }
        }
      }
      for (int emu = real_x8 ? 0 : 1; emu < 2; ++emu) {
        for (int tm : {8, 16}) {
          const std::string d = base + (emu || tm > 16 ? "-cl-intel-256-GRF-per-thread " : "") + "-DHX_Q8S -DHX_TM=" +
                                std::to_string(tm) + " -DHX_XMX8" + (emu ? " -DX8_EMU" : "");
          std::vector<uint8_t> r[2];
          for (int rs = 0; rs < 2; ++rs) {
            cl_kernel k = cl.kernel(bld(hx, d + (rs ? " -DHX_RES" : "")), "hc_upmix");
            cl_mem out = mem((size_t)CM * CE * 4);
            set_args(k, 0, bwv, bwv, bq, bsc, bq, bsc, rs ? bres : bxn, e, hc, out);
            if (rs) set_args(k, 10, bw, brinv);
            go(k, CE, CM / tm, 8);
            r[rs] = read(out, (size_t)CM * CE * 4);
          }
          double sum = 0;
          for (int i = 0; i < CV * CE; ++i) sum += std::fabs(((const float*)r[0].data())[i]);
          const bool same = r[0] == r[1] && sum > 0 && std::isfinite(sum);
          printf("hc_upmix from the streams, %d tokens, 8-lane XMX%s: bit for bit %s\n", tm,
                 emu ? " emulated" : "", same ? "OK" : "FAIL");
          fails += !same;
        }
      }
      // hc_down2 8-lane XMX (-DHD_TM=16 -DHD_XMX8) vs gemm.cl QTYPE=8 run twice (acc=0, then acc=1)
      {
        const int DM = 32, DK = 512, DN = 32;
        std::vector<int8_t> dw((size_t)DN * DK), da0((size_t)DM * DK), da1((size_t)DM * DK);
        for (auto& x : dw) x = (int8_t)((int)(rng() % 255) - 127);
        for (auto& x : da0) x = (int8_t)((int)(rng() % 255) - 127);
        for (auto& x : da1) x = (int8_t)((int)(rng() % 255) - 127);
        auto dd = rnd((size_t)DN * (DK / 32), 0.01f);
        auto ds0 = rnd((size_t)DM * (DK / 256), 0.02f), ds1 = rnd((size_t)DM * (DK / 256), 0.002f);
        for (auto& x : dd) x = std::fabs(x);
        for (auto& x : ds0) x = std::fabs(x);
        for (auto& x : ds1) x = std::fabs(x);
        std::vector<uint16_t> dab((size_t)DM * (DK / 16), 0);
        cl_mem bdw = cl.buffer(CL_MEM_READ_ONLY, dw.size(), dw.data()), bdd = buf_of(dd);
        cl_mem bda0 = cl.buffer(CL_MEM_READ_ONLY, da0.size(), da0.data());
        cl_mem bda1 = cl.buffer(CL_MEM_READ_ONLY, da1.size(), da1.data());
        cl_mem bds0 = buf_of(ds0), bds1 = buf_of(ds1);
        cl_mem bdab = cl.buffer(CL_MEM_READ_ONLY, dab.size() * 2, dab.data());
        cl_mem bdc = mem((size_t)DM * DN * 4);
        cl_program pg = bld(read_file("zero/kernels/gemm.cl"), base + "-cl-intel-256-GRF-per-thread -DQTYPE=8");
        for (int acc = 0; acc < 2; ++acc) {
          cl_kernel kg = cl.kernel(pg, "gemm");
          int m = DM, n = DN, dkk = DK, ldc = DN, doff = 0, rg = 4, b0 = 0, b1 = DK / 256;
          set_args(kg, 0, bdw, bdd, acc ? bda1 : bda0, acc ? bds1 : bds0, bdab, bdc, m, n, dkk, ldc, doff, acc, rg, b0,
                   b1);
          size_t gg[2] = {(size_t)DN * (DM / 16), 1}, gl[2] = {16, 1};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kg, 2, nullptr, gg, gl, 0, nullptr, nullptr));
        }
        const auto want = read(bdc, (size_t)DM * DN * 4);
        for (int emu = real_x8 ? 0 : 1; emu < 2; ++emu) {
          const std::string d = base + "-cl-intel-256-GRF-per-thread -DHD_TM=16 -DHD_XMX8" + (emu ? " -DX8_EMU" : "");
          cl_kernel kd = cl.kernel(bld(hx, d), "hc_down2");
          cl_mem out = mem((size_t)DM * DN * 4);
          int m = DM, dkk = DK, ldc = DN;
          set_args(kd, 0, bdw, bdd, bda0, bds0, bda1, bds1, out, m, dkk, ldc);
          size_t gd[2] = {(size_t)DN / 2, (size_t)DM / 16}, dld[2] = {8, 2};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kd, 2, nullptr, gd, dld, 0, nullptr, nullptr));
          const auto got = read(out, (size_t)DM * DN * 4);
          const bool same = got == want;
          printf("hc_down2 8-lane XMX%s: gemm.cl QTYPE=8 x2 bit for bit %s\n", emu ? " emulated" : "",
                 same ? "OK" : "FAIL");
          fails += !same;
        }
      }
    }
  }
  // hc_combine
  {
    auto out = rnd((size_t)M * E, 1.0f), inj = rnd((size_t)M * HC, 4.0f);
    cl_mem bres = cl.buffer(CL_MEM_READ_WRITE, res.size() * 4, res.data()), bo = cl.buffer(CL_MEM_READ_ONLY, out.size() * 4, out.data());
    cl_mem bi = cl.buffer(CL_MEM_READ_ONLY, inj.size() * 4, inj.data());
    cl_kernel k = cl.kernel(prog, "hc_combine");
    int e = E, hc = HC;
    int ld = HC, off = 0;
    set_args(k, 0, bres, bo, bi, ld, off, e, hc);
    size_t gws[2] = {(size_t)HD, (size_t)Mv};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, nullptr, 0, nullptr, nullptr));
    std::vector<float> got(res.size());
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bres, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
    std::vector<double> ref(res.begin(), res.end());
    for (int m = 0; m < Mv; ++m)
      for (int c = 0; c < HC; ++c) {
        const double wgt = 2.0 / (1.0 + std::exp(-(double)inj[(size_t)m * HC + c] / HC));
        for (int i = 0; i < E; ++i) ref[(size_t)m * HD + c * E + i] += wgt * out[(size_t)m * E + i];
      }
    const double er = rel_err(got, ref);
    printf("hc_combine: rel err %.2e %s\n", er, er < 1e-6 ? "OK" : "FAIL");
    fails += !(er < 1e-6);
  }
  // PLE block: ple_gate, then ple_conv_add over two chunks (the second reads the history the first left)
  {
    const int T1 = 5, T2 = 6, TT = T1 + T2, NTAP = 4, DIL = 3, HIST = 9;
    auto key = rnd((size_t)TT * HD, 1.5f), val = rnd((size_t)TT * E, 1.0f), rs = rnd((size_t)TT * HD, 2.0f);
    auto wk = rnd(HD, 0.2f), wq = rnd(HD, 0.2f), wc = rnd(HD, 0.2f), cw = rnd((size_t)HD * NTAP, 0.5f);
    for (auto* v : {&wk, &wq, &wc}) for (auto& x : *v) x += 1.0f;
    // CPU reference over all TT rows at once
    std::vector<double> gated((size_t)TT * HD), nrm((size_t)TT * HD), want(rs.begin(), rs.end());
    for (int m = 0; m < TT; ++m)
      for (int c = 0; c < HC; ++c) {
        const float* k = &key[(size_t)m * HD + c * E];
        const float* q = &rs[(size_t)m * HD + c * E];
        double kk = 0, qq = 0;
        for (int i = 0; i < E; ++i) { kk += (double)k[i] * k[i]; qq += (double)q[i] * q[i]; }
        const double rk = 1.0 / std::sqrt(kk / E + eps), rq = 1.0 / std::sqrt(qq / E + eps);
        double sdot = 0;
        for (int i = 0; i < E; ++i) sdot += k[i] * rk * wk[c * E + i] * q[i] * rq * wq[c * E + i];
        sdot /= std::sqrt((double)E);
        const double g = 1.0 / (1.0 + std::exp(-(sdot < 0 ? -1.0 : sdot > 0 ? 1.0 : 0.0) * std::sqrt(std::max(std::fabs(sdot), 1e-6))));
        double gg = 0;
        for (int i = 0; i < E; ++i) { gated[(size_t)m * HD + c * E + i] = val[(size_t)m * E + i] * g; gg += std::pow(val[(size_t)m * E + i] * g, 2); }
        const double r = 1.0 / std::sqrt(gg / E + eps);
        for (int i = 0; i < E; ++i) nrm[(size_t)m * HD + c * E + i] = gated[(size_t)m * HD + c * E + i] * r * wc[c * E + i];
      }
    for (int m = 0; m < TT; ++m)
      for (int ch = 0; ch < HD; ++ch) {
        double acc = 0;
        for (int k = 0; k < NTAP; ++k) { const int t = m - (NTAP - 1 - k) * DIL; if (t >= 0) acc += cw[(size_t)ch * NTAP + k] * nrm[(size_t)t * HD + ch]; }
        want[(size_t)m * HD + ch] += gated[(size_t)m * HD + ch] + acc / (1.0 + std::exp(-acc));
      }
    cl_mem bk = cl.buffer(CL_MEM_READ_ONLY, key.size() * 4, key.data()), bv = cl.buffer(CL_MEM_READ_ONLY, val.size() * 4, val.data());
    cl_mem bres = cl.buffer(CL_MEM_READ_WRITE, rs.size() * 4, rs.data());
    cl_mem bwk = cl.buffer(CL_MEM_READ_ONLY, HD * 4, wk.data()), bwq = cl.buffer(CL_MEM_READ_ONLY, HD * 4, wq.data()),
           bwc = cl.buffer(CL_MEM_READ_ONLY, HD * 4, wc.data()), bcw = cl.buffer(CL_MEM_READ_ONLY, cw.size() * 4, cw.data());
    cl_mem bg = cl.buffer(CL_MEM_READ_WRITE, (size_t)TT * HD * 4), bn = cl.buffer(CL_MEM_READ_WRITE, (size_t)TT * HD * 4);
    std::vector<float> zero((size_t)HIST * HD, 0.0f);
    cl_mem bh = cl.buffer(CL_MEM_READ_WRITE, zero.size() * 4, zero.data());
    cl_kernel kg = cl.kernel(prog, "ple_gate"), kc = cl.kernel(prog, "ple_conv_add"), ku = cl.kernel(prog, "ple_hist_update");
    for (int part = 0; part < 2; ++part) {
      const int m0 = part ? T1 : 0, n = part ? T2 : T1;
      cl_buffer_region rk{(size_t)m0 * HD * 4, (size_t)n * HD * 4}, rv{(size_t)m0 * E * 4, (size_t)n * E * 4};
      cl_int err;
      cl_mem sk = clCreateSubBuffer(bk, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rk, &err);
      cl_mem sv = clCreateSubBuffer(bv, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rv, &err);
      cl_mem sr = clCreateSubBuffer(bres, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rk, &err);
      int e = E, hc = HC, hcd = HD, nt = NTAP, dil = DIL, hist = HIST, tt = n;
      float ep = eps;
      set_args(kg, 0, sk, sv, sr, bwk, bwq, bwc, e, hc, ep, bg, bn);
      size_t g1[2] = {256, (size_t)n}, l1[2] = {256, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kg, 2, nullptr, g1, l1, 0, nullptr, nullptr));
      set_args(kc, 0, sr, bg, bn, bh, bcw, hcd, nt, dil, hist);
      size_t g2[2] = {(size_t)HD, (size_t)n};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kc, 2, nullptr, g2, nullptr, 0, nullptr, nullptr));
      set_args(ku, 0, bh, bn, hcd, tt, hist);
      size_t g3 = HD;
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, ku, 1, nullptr, &g3, nullptr, 0, nullptr, nullptr));
      CL_CHECK(clFinish(cl.queue));
    }
    std::vector<float> got(rs.size());
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bres, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
    const double er = rel_err(got, want);
    printf("ple_gate + ple_conv_add (2 chunks): rel err %.2e %s\n", er, er < 1e-5 ? "OK" : "FAIL");
    fails += !(er < 1e-5);
  }
  printf(fails ? "SOME FAILED\n" : "ALL OK\n");
  return fails ? 1 : 0;
}
