// Checks the float attention kernels of zero/kernels/ops.cl (Gemma 4, and head 128) against a CPU
// computation in double on random data: attn_fa_g (one row per sub-group, -DFA_ROWS, -DFA_SPLIT + attn_fa_gc) and
// attn_fa_gh (KB 1 and 2), heads of 128 and 256, global (causal) and sliding with a ring cache smaller than the
// positions. The forms that are meant to be bit-identical (attn_fa_g, FA_ROWS, attn_fa_gh) are compared byte for
// byte too. Then attn_prep sized to the heads (the attention plan's AttnPrep::Sized: -DPREP_HD, -DROPE_NORM, a layer
// without RoPE, -DPREP_RING; its float and int8 rows), attn_gate_quant at 128-dim heads, and the int8 attention
// (attn_q8, attn_split) over a ring smaller than the positions against a flat cache, with a window and chunks longer
// than it. The block drafter's own kernels (dfl_norm_rope, dfl_attn, dfl_attn_t) in DFlash2's form and DSpark's.
// usage: test_fa [kernel_file]
#include "../src/clrt.h"
#include "../src/quants.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static double rel_err(const std::vector<float>& a, const std::vector<double>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - b[i]) * (a[i] - b[i]); den += b[i] * b[i]; }
  return std::sqrt(num / std::max(den, 1e-30));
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
  const std::string src = ops_src();
  ClRt cl;
  if (!cl.init()) return 1;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  int fails = 0;
  const int nh = 8, nkv = 2, hpg = nh / nkv, M = 16;
  for (int HD : {128, 256}) {
    for (int win : {0, 100}) {
      // keys of positions 0 .. pos0 + M - 1 written at slot p % cap; the rows are pos0 .. pos0 + M - 1
      const int pos0 = 290, cap = win ? 128 : 320, P = pos0 + M;
      std::vector<float> q((size_t)M * nh * HD), kf((size_t)P * nkv * HD), vf((size_t)P * nkv * HD);
      for (auto& x : q) x = nd(rng) * 0.25f;
      for (auto& x : kf) x = nd(rng) * 0.25f;
      for (auto& x : vf) x = nd(rng);
      std::vector<float> kc((size_t)nkv * cap * HD, 0.0f);
      std::vector<uint16_t> vc((size_t)nkv * cap * HD, 0);
      for (int p = 0; p < P; ++p)
        for (int g = 0; g < nkv; ++g)
          for (int d = 0; d < HD; ++d) {
            const size_t at = ((size_t)g * cap + p % cap) * HD + d;
            kc[at] = kf[((size_t)p * nkv + g) * HD + d];
            vc[at] = f32_to_fp16(vf[((size_t)p * nkv + g) * HD + d]);
            vf[((size_t)p * nkv + g) * HD + d] = fp16_to_f32(vc[at]);  // (the reference sees the f16 values)
          }
      // CPU reference
      std::vector<double> ref((size_t)M * nh * HD, 0.0);
      for (int m = 0; m < M; ++m) {
        const int pos = pos0 + m, lo = win > 0 ? std::max(0, pos - win + 1) : 0;
        for (int h = 0; h < nh; ++h) {
          const int g = h / hpg;
          std::vector<double> s(pos - lo + 1);
          double mx = -1e300;
          for (int p = lo; p <= pos; ++p) {
            double a = 0;
            for (int d = 0; d < HD; ++d) a += (double)q[((size_t)m * nh + h) * HD + d] * kf[((size_t)p * nkv + g) * HD + d];
            s[p - lo] = a;
            mx = std::max(mx, a);
          }
          double z = 0.0;
          for (double& x : s) z += x = std::exp(x - mx);
          for (int p = lo; p <= pos; ++p)
            for (int d = 0; d < HD; ++d)
              ref[((size_t)m * nh + h) * HD + d] += s[p - lo] / z * vf[((size_t)p * nkv + g) * HD + d];
        }
      }
      cl_mem bq = cl.buffer(CL_MEM_READ_ONLY, q.size() * 4, q.data());
      cl_mem bk = cl.buffer(CL_MEM_READ_ONLY, kc.size() * 4, kc.data());
      cl_mem bv = cl.buffer(CL_MEM_READ_ONLY, vc.size() * 2, vc.data());
      cl_mem bo = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * nh * HD * 4);
      int cp = cap, nn = nh, nk = nkv, pp = pos0, w = win, nlo = -1, nhi = -1;
      auto result = [&](int rows) {
        std::vector<float> o((size_t)rows * nh * HD);
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bo, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
        return o;
      };
      auto check = [&](const char* name, const std::vector<float>& o, const std::vector<float>* same) {
        std::vector<double> r(ref.begin(), ref.begin() + o.size());
        const double er = rel_err(o, r);
        const bool bit = !same || (same->size() >= o.size() && !memcmp(same->data(), o.data(), o.size() * 4));
        const bool ok = er < 2e-6 && bit;
        printf("HD %3d %-8s %-22s rel err %.2e%s %s\n", HD, win ? "sliding" : "global", name, er,
               same ? (bit ? ", bit-identical" : ", NOT bit-identical") : "", ok ? "OK" : "FAIL");
        fails += !ok;
      };
      const std::string base = "-cl-std=CL3.0 -cl-mad-enable -DHD=" + std::to_string(HD);
      // attn_fa_g, one row per sub-group
      const int gq = 2;
      std::vector<float> o_g;
      {
        cl_kernel k = cl.kernel(cl.build(src, base + " -DFA_G -DGQ=" + std::to_string(gq)), "attn_fa_g");
        int MM = M;
        set_args(k, 0, bq, bk, bv, cp, nn, nk, pp, MM, bo, w, nlo, nhi);
        size_t gws[3] = {16, (size_t)(nh / gq), (size_t)M}, lws[3] = {16, 1, 1};
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 3, nullptr, gws, lws, 0, nullptr, nullptr));
        o_g = result(M);
        check("attn_fa_g", o_g, nullptr);
      }
      {  // FA_ROWS 4
        cl_kernel k = cl.kernel(cl.build(src, base + " -DFA_G -DGQ=" + std::to_string(gq) + " -DFA_ROWS=4"), "attn_fa_g");
        int MM = M;
        set_args(k, 0, bq, bk, bv, cp, nn, nk, pp, MM, bo, w, nlo, nhi);
        size_t gws[3] = {16, (size_t)(nh / gq), (size_t)M}, lws[3] = {16, 1, 4};
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 3, nullptr, gws, lws, 0, nullptr, nullptr));
        check("attn_fa_g FA_ROWS 4", result(M), &o_g);
      }
      {  // FA_SPLIT + attn_fa_gc, the first 8 rows
        const int n = 8, last = pos0 + n - 1, lo0 = win > 0 ? std::max(0, pos0 - win + 1) : 0;
        const int nb = last / 16 - lo0 / 16 + 1, ns = std::min(64, (nb + 7) / 8);
        cl_program pr = cl.build(src, base + " -DFA_G -DFA_SPLIT -DGQ=" + std::to_string(gq));
        cl_mem part = cl.buffer(CL_MEM_READ_WRITE, (size_t)n * nh * 64 * (HD + 2) * 4);
        cl_kernel k = cl.kernel(pr, "attn_fa_g");
        int MM = n, sg = ns;
        set_args(k, 0, bq, bk, bv, cp, nn, nk, pp, MM, bo, w, nlo, nhi, sg, part);
        size_t gws[3] = {16, (size_t)(nh / gq), (size_t)n * ns}, lws[3] = {16, 1, 1};
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 3, nullptr, gws, lws, 0, nullptr, nullptr));
        cl_kernel kc2 = cl.kernel(pr, "attn_fa_gc");
        set_args(kc2, 0, part, nn, pp, MM, bo, w, nlo, nhi);
        size_t g2[3] = {(size_t)HD, (size_t)nh, (size_t)n};
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kc2, 3, nullptr, g2, nullptr, 0, nullptr, nullptr));
        check("attn_fa_g FA_SPLIT", result(n), nullptr);
      }
      // attn_fa_gh: 4 output dims per lane (head 128: 2 sub-groups, head 256: 4)
      const int fs = HD / 64, gd = HD / fs / 16, gr = std::clamp(64 / (hpg * gd), 1, 4);
      for (int kb : {1, 2}) {
        cl_kernel k = cl.kernel(cl.build(src, base + " -DFA_GH -DHPG=" + std::to_string(hpg) + " -DFS=" + std::to_string(fs) +
                                                  " -DGR=" + std::to_string(gr) + " -DKB=" + std::to_string(kb)),
                                "attn_fa_gh");
        int MM = M;
        set_args(k, 0, bq, bk, bv, cp, nn, nk, pp, MM, bo, w, nlo, nhi);
        size_t gws[3] = {(size_t)16 * fs, (size_t)nkv, (size_t)(M + gr - 1) / gr}, lws[3] = {(size_t)16 * fs, 1, 1};
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 3, nullptr, gws, lws, 0, nullptr, nullptr));
        check(kb == 1 ? "attn_fa_gh KB 1" : "attn_fa_gh KB 2", result(M), &o_g);
      }
    }
  }
  // attn_prep_g at head 128: q / k RMS norms with weights, NEOX RoPE (base 10000) or none
  // (theta_base 0), q scaled by 1/sqrt(128), V as projected (has_v = 2, no norm); the f32 q and the float K / V rows.
  // Then Nanbeige4.3's form: no norms, RoPE on consecutive pairs (base 1.2e8), its angles computed, then from the table
  const struct { const char* name; bool rope, norm, table; } preps[] = {
      {"RoPE", true, false, false}, {"no RoPE", false, false, false},
      {"no norms, RoPE on pairs", true, true, false}, {"... from the table", true, true, true}};
  for (const auto& form : preps) {
    const bool rope = form.rope, pairs = form.norm;
    const double theta = pairs ? 1.2e8 : 10000.0;
    const int HD = 128, Mr = 4, pos0 = 37, cap = 64, ldq = (nh + 2 * nkv) * HD;
    const float eps = 1e-6f, base = rope ? (float)theta : 0.0f, qs = 1.0f / std::sqrt(128.0f);
    std::vector<float> qkv((size_t)Mr * ldq), qn(HD), kn(HD);
    for (auto& x : qkv) x = nd(rng);
    for (auto& x : qn) x = 1.0f + 0.3f * nd(rng);
    for (auto& x : kn) x = 1.0f + 0.3f * nd(rng);
    cl_program pr = cl.build(src, std::string("-cl-std=CL3.0 -cl-mad-enable -DHD=128 -DSB=2") +
                                      (pairs ? " -DNO_QKNORM -DROPE_NORM" : "") + (form.table ? " -DRT_TABLE" : ""));
    cl_mem bqkv = cl.buffer(CL_MEM_READ_ONLY, qkv.size() * 4, qkv.data());
    cl_mem bqn = cl.buffer(CL_MEM_READ_ONLY, qn.size() * 4, qn.data()), bkn = cl.buffer(CL_MEM_READ_ONLY, kn.size() * 4, kn.data());
    cl_mem bqf = cl.buffer(CL_MEM_READ_WRITE, (size_t)Mr * nh * HD * 4);
    cl_mem bkc = cl.buffer(CL_MEM_READ_WRITE, (size_t)nkv * cap * HD * 4), bvc = cl.buffer(CL_MEM_READ_WRITE, (size_t)nkv * cap * HD * 2);
    cl_mem dummy = cl.buffer(CL_MEM_READ_WRITE, (size_t)Mr * nh * HD * 4);
    cl_kernel k = cl.kernel(pr, "attn_prep_g");
    int ld = ldq, nn = nh, nk = nkv, hv = 2, MM = Mr, pp = pos0, uff = 0, cp = cap, f16 = 3;
    float ep = eps, bs = base, q_s = qs;
    cl_mem table = nullptr;
    if (form.table) {
      table = cl.buffer(CL_MEM_READ_WRITE, (size_t)Mr * (HD / 2) * 8);
      cl_kernel kt = cl.kernel(pr, "rope_table");
      int hd = HD, noff = 0;
      set_args(kt, 0, table, hd, pp, bs, bqn, noff);
      size_t g[2] = {(size_t)HD / 2, (size_t)Mr};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kt, 2, nullptr, g, nullptr, 0, nullptr, nullptr));
    }
    set_args(k, 0, bqkv, ld, nn, nk, hv, bqn, bkn, MM, pp, ep, bs, bqn, uff, q_s, dummy, dummy, dummy, dummy, dummy, dummy,
             cp, table);
    set_args(k, 22, f16, bqf, bkc, bvc);
    size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Mr}, lws[2] = {16, 1};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
    std::vector<float> qf((size_t)Mr * nh * HD), kcg((size_t)nkv * cap * HD);
    std::vector<uint16_t> vcg((size_t)nkv * cap * HD);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bqf, CL_TRUE, 0, qf.size() * 4, qf.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bkc, CL_TRUE, 0, kcg.size() * 4, kcg.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bvc, CL_TRUE, 0, vcg.size() * 2, vcg.data(), 0, nullptr, nullptr));
    // CPU: the same steps in double
    auto head = [&](const float* x, const float* w, int pos, double scale, std::vector<double>& out) {
      double ss = 0;
      for (int d = 0; d < HD; ++d) ss += (double)x[d] * x[d];
      const double r = 1.0 / std::sqrt(ss / HD + eps);
      std::vector<double> y(HD);
      for (int d = 0; d < HD; ++d) y[d] = pairs ? x[d] : x[d] * r * w[d];
      out = y;
      if (rope)
        for (int i = 0; i < HD / 2; ++i) {
          const double th = pos * std::pow(theta, -2.0 * i / HD), c = std::cos(th), s = std::sin(th);
          const int a = pairs ? 2 * i : i, b = pairs ? 2 * i + 1 : i + HD / 2;
          out[a] = y[a] * c - y[b] * s;
          out[b] = y[b] * c + y[a] * s;
        }
      for (double& v : out) v *= scale;
    };
    std::vector<float> gq, gk, gv;
    std::vector<double> rq, rk, rv;
    for (int m = 0; m < Mr; ++m) {
      const int pos = pos0 + m;
      for (int h = 0; h < nh; ++h) {
        std::vector<double> o;
        head(&qkv[(size_t)m * ldq + (size_t)h * HD], qn.data(), pos, qs, o);
        rq.insert(rq.end(), o.begin(), o.end());
        gq.insert(gq.end(), qf.begin() + ((size_t)m * nh + h) * HD, qf.begin() + ((size_t)m * nh + h + 1) * HD);
      }
      for (int g = 0; g < nkv; ++g) {
        std::vector<double> o;
        head(&qkv[(size_t)m * ldq + (size_t)(nh + g) * HD], kn.data(), pos, 1.0, o);
        rk.insert(rk.end(), o.begin(), o.end());
        const size_t at = ((size_t)g * cap + pos % cap) * HD;
        gk.insert(gk.end(), kcg.begin() + at, kcg.begin() + at + HD);
        for (int d = 0; d < HD; ++d) {
          const float v = qkv[(size_t)m * ldq + (size_t)(nh + nkv + g) * HD + d];
          rv.push_back(fp16_to_f32(f32_to_fp16(v)));
          gv.push_back(fp16_to_f32(vcg[at + d]));
        }
      }
    }
    const double eq = rel_err(gq, rq), ek = rel_err(gk, rk), ev = rel_err(gv, rv);
    const bool ok = eq < 1e-5 && ek < 1e-5 && ev == 0.0;
    printf("HD 128 attn_prep_g %-8s q rel err %.2e, k %.2e, v %.2e %s\n", form.name, eq, ek, ev, ok ? "OK" : "FAIL");
    fails += !ok;
  }
  // attn_prep sized to the heads (the attention plan's AttnPrep::Sized, 2026-12-19, Muse Glimmer): -DPREP_HD (128 and
  // 256) with -DROPE_NORM (consecutive pairs, base 10000 over every dim; n_rot 0: a layer without RoPE), rows of q |
  // gate per head then k and v; q / k RMS-normed with weights, q scaled by 1 / sqrt(head), the rotary position the
  // cache's plus rope_shift. Its float rows (f32_attn: q f32, K / V f16) and its int8 ones (q; K / V in the 16-key
  // blocks), at the position or with -DPREP_RING at slot pos % ctx (positions past a ring of 64); one or two scales a
  // row (SB); the blocks of slots not written stay zero. With -DGATE_SEP the gate is a matrix of its own: q's rows
  // without it (the row q | k | v | gate); with -DGATE_NONE and -DNO_QKNORM (Nanbeige4.3) q | k | v and q, k as they
  // come (their norms' weights must not be read: they stay random here). -DROPE_HALVES with -DGATE_HEAD (Spark-X, 256
  // dims): NeoX's halves in place of the pairs, over the whole head and over its first 64 dims
  for (int HD : {128, 256}) {
    for (int ring = 0; ring < 2; ++ring) {
      // (SB 2 / 1, the same with a gate of its own, with no gate or norms, and with halves and a gate a head)
      for (int form = 0; form < (HD == 256 ? 8 : 6); ++form) {
        const int sb = form % 2 ? 1 : 2, gs = form / 2;
        const int Mr = 4, pos0 = 100, rs = 3, cap = ring ? 64 : 128, ldq = (2 * nh + 2 * nkv) * HD;
        const size_t qs = gs ? HD : 2 * HD, kvoff = (size_t)nh * qs;
        cl_program pr = cl.build(src, "-cl-std=CL3.0 -cl-mad-enable -DSB=" + std::to_string(sb) + " -DPREP_HD=" +
                                          std::to_string(HD) + (gs == 3 ? " -DROPE_HALVES" : " -DROPE_NORM") +
                                          (ring ? " -DPREP_RING" : "") +
                                          (gs == 3   ? " -DGATE_HEAD -DNO_QKNORM"
                                           : gs == 2 ? " -DGATE_NONE -DNO_QKNORM"
                                           : gs      ? " -DGATE_SEP"
                                                     : ""));
        for (int rope : {HD, gs == 3 ? 64 : 0}) {  // (the dims that turn)
          const float eps = 1e-6f, ts = rope ? std::pow(10000.0f, -2.0f / rope) : 0.0f;
          const float q_scale = 1.0f / std::sqrt((float)HD);
          std::vector<float> qkv((size_t)Mr * ldq), qn(HD), kn(HD);
          for (auto& x : qkv) x = nd(rng);
          for (auto& x : qn) x = 1.0f + 0.3f * nd(rng);
          for (auto& x : kn) x = 1.0f + 0.3f * nd(rng);
          auto in = [&](const std::vector<float>& v) { return cl.buffer(CL_MEM_READ_ONLY, v.size() * 4, v.data()); };
          auto rw = [&](size_t n, const void* init = nullptr) { return cl.buffer(CL_MEM_READ_WRITE, n, init); };
          cl_mem bqkv = in(qkv), bqn = in(qn), bkn = in(kn);
          cl_mem bqf = rw((size_t)Mr * nh * HD * 4);
          cl_mem bkc = rw((size_t)nkv * cap * HD * 2), bvc = rw((size_t)nkv * cap * HD * 2);
          // (the int8 copies, zeroed: the blocks of slots not written must stay zero)
          std::vector<uint8_t> z8((size_t)nkv * cap * HD, 0);
          std::vector<float> zs((size_t)nkv * cap * sb, 0.0f);
          cl_mem bqi = rw((size_t)Mr * nh * HD), bqsc = rw((size_t)Mr * nh * sb * 4);
          cl_mem bkq = rw(z8.size(), z8.data()), bvq = rw(z8.size(), z8.data());
          cl_mem bksc = rw(zs.size() * 4, zs.data()), bvsc = rw(zs.size() * 4, zs.data());
          cl_kernel k = cl.kernel(pr, "attn_prep");
          struct alignas(16) Int4 { int x, y, z, w; } sect = {0, 0, 0, 0};
          for (int f32 : {1, 0}) {  // (the float rows, then the int8 ones)
            int ld = ldq, nn = nh, nk = nkv, MM = Mr, pp = pos0, nr = rope, cp = cap, fa = f32, rsh = rs;
            int ur = 0;
            float ep = eps, tsc = ts, q_s = q_scale;
            set_args(k, 0, bqkv, ld, nn, nk, bqn, bkn, MM, pp, ep, tsc, nr, q_s, bqf, bkc, bvc, cp, bqi, bqsc, bkq,
                     bksc, bvq, bvsc, fa, rsh, bqsc, ur, sect);
            size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)Mr}, lws[2] = {16, 1};
            CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
          }
          std::vector<float> qf((size_t)Mr * nh * HD), qsc((size_t)Mr * nh * sb), ksc(zs.size()), vsc(zs.size());
          std::vector<uint16_t> kcg((size_t)nkv * cap * HD), vcg((size_t)nkv * cap * HD);
          std::vector<int8_t> qi((size_t)Mr * nh * HD);
          std::vector<uint8_t> kq(z8.size()), vq(z8.size());
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bqf, CL_TRUE, 0, qf.size() * 4, qf.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bkc, CL_TRUE, 0, kcg.size() * 2, kcg.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bvc, CL_TRUE, 0, vcg.size() * 2, vcg.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bqi, CL_TRUE, 0, qi.size(), qi.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bqsc, CL_TRUE, 0, qsc.size() * 4, qsc.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bkq, CL_TRUE, 0, kq.size(), kq.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bvq, CL_TRUE, 0, vq.size(), vq.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bksc, CL_TRUE, 0, ksc.size() * 4, ksc.data(), 0, nullptr, nullptr));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bvsc, CL_TRUE, 0, vsc.size() * 4, vsc.data(), 0, nullptr, nullptr));
          // CPU: the same steps in double (NORM: pair i is dims 2i and 2i + 1; halves: i and i + rope / 2)
          auto head = [&](const float* x, const float* w, int pos, double scale, std::vector<double>& out) {
            double ss = 0;
            for (int d = 0; d < HD; ++d) ss += (double)x[d] * x[d];
            const double r = 1.0 / std::sqrt(ss / HD + eps);
            std::vector<double> y(HD);
            for (int d = 0; d < HD; ++d) y[d] = gs >= 2 ? x[d] : x[d] * r * w[d];
            out = y;
            for (int i = 0; i < rope / 2; ++i) {
              const double th = (pos + rs) * std::pow(10000.0, -2.0 * i / rope), c = std::cos(th), s = std::sin(th);
              const int a = gs == 3 ? i : 2 * i, b = gs == 3 ? i + rope / 2 : 2 * i + 1;
              out[a] = y[a] * c - y[b] * s;
              out[b] = y[b] * c + y[a] * s;
            }
            for (double& v : out) v *= scale;
          };
          // (an int8 row against its double values: within half a step of its scale block, and that scale the block's
          //  largest |value| / 127)
          int i8_bad = 0;
          auto i8_row = [&](const std::vector<double>& ref, auto byte, auto scale) {
            for (int b = 0; b < sb; ++b) {
              const int n = HD / sb;
              double amax = 0;
              for (int d = b * n; d < (b + 1) * n; ++d) amax = std::max(amax, std::fabs(ref[d]));
              const double sc = scale(b);
              if (std::fabs(sc - amax / 127.0) > 1e-5 * amax) ++i8_bad;
              for (int d = b * n; d < (b + 1) * n; ++d)
                if (std::fabs(byte(d) * sc - ref[d]) > 0.5 * sc + 1e-5 * amax) ++i8_bad;
            }
          };
          std::vector<float> gq, gk, gv;
          std::vector<double> rq, rk, rv;
          std::vector<bool> written((size_t)nkv * cap, false);
          for (int m = 0; m < Mr; ++m) {
            const int pos = pos0 + m;
            for (int h = 0; h < nh; ++h) {
              std::vector<double> o;
              head(&qkv[(size_t)m * ldq + (size_t)h * qs], qn.data(), pos, q_scale, o);
              rq.insert(rq.end(), o.begin(), o.end());
              gq.insert(gq.end(), qf.begin() + ((size_t)m * nh + h) * HD, qf.begin() + ((size_t)m * nh + h + 1) * HD);
              const size_t r = (size_t)m * nh + h;
              i8_row(o, [&](int d) { return (double)qi[r * HD + d]; }, [&](int b) { return (double)qsc[r * sb + b]; });
            }
            const int slot = ring ? pos % cap : pos, kk = slot % 16;
            for (int g = 0; g < nkv; ++g) {
              std::vector<double> o;
              head(&qkv[(size_t)m * ldq + kvoff + (size_t)g * HD], kn.data(), pos, 1.0, o);
              rk.insert(rk.end(), o.begin(), o.end());
              const size_t at = ((size_t)g * cap + slot) * HD, blk = (size_t)g * (cap / 16) + slot / 16;
              written[(size_t)g * cap + slot] = true;
              std::vector<double> vr(HD);
              for (int d = 0; d < HD; ++d) {
                const float v = qkv[(size_t)m * ldq + kvoff + (size_t)(nkv + g) * HD + d];
                vr[d] = v;
                rv.push_back(fp16_to_f32(f32_to_fp16(v)));
                gv.push_back(fp16_to_f32(vcg[at + d]));
                gk.push_back(fp16_to_f32(kcg[at + d]));
              }
              // (K: [block][HD / 4 words][16 keys], word w holding dims 4w .. 4w + 3; V: [block][HD dims][16 keys])
              i8_row(o, [&](int d) { return (double)(int8_t)kq[((blk * (HD / 4) + d / 4) * 16 + kk) * 4 + d % 4]; },
                     [&](int b) { return (double)ksc[(blk * sb + b) * 16 + kk]; });
              i8_row(vr, [&](int d) { return (double)(int8_t)vq[(blk * HD + d) * 16 + kk]; },
                     [&](int b) { return (double)vsc[(blk * sb + b) * 16 + kk]; });
            }
          }
          int stray = 0;  // (bytes of slots not written)
          for (int g = 0; g < nkv; ++g)
            for (int sl = 0; sl < cap; ++sl) {
              if (written[(size_t)g * cap + sl]) continue;
              const size_t blk = (size_t)g * (cap / 16) + sl / 16;
              for (int w = 0; w < HD / 4; ++w)
                for (int c = 0; c < 4; ++c) stray += kq[((blk * (HD / 4) + w) * 16 + sl % 16) * 4 + c] != 0;
              for (int d = 0; d < HD; ++d) stray += vq[(blk * HD + d) * 16 + sl % 16] != 0;
            }
          // (K's float rows are f16: within its rounding)
          const double eq = rel_err(gq, rq), ek = rel_err(gk, rk), ev = rel_err(gv, rv);
          const bool ok = eq < 1e-5 && ek < 1e-3 && ev == 0.0 && i8_bad == 0 && stray == 0;
          printf("attn_prep PREP_HD %d %s %-4s SB %d %-9s RoPE on %3d q rel err %.2e, k %.2e, v %.2e, int8 %d off, "
                 "%d stray %s\n",
                 HD, gs == 3 ? "halves" : "NORM", ring ? "ring" : "flat", sb,
                 gs == 3 ? "gate head" : gs == 2 ? "no gate" : gs ? "gate own" : "q|gate", rope, eq, ek, ev, i8_bad,
                 stray, ok ? "OK" : "FAIL");
          fails += !ok;
        }
      }
    }
  }
  // attn_prep -DKV_BLK (ARC_KV_BLK: K / V written a 16-key block at a time by work-groups of a block's 16 rows) against
  // attn_prep without it, byte for byte: chunks that start and end on a block's edge or inside one, or cover none
  // whole, flat and past a ring's end, at 128 and 256 dims, one to four scales a row, Qwen3.5's form with and without
  // the angles' table; every cache starts at a value of its own, so a byte written by one form alone shows too
  struct BlkCase { const char* what; int hd; std::string defs; bool table; };
  for (const BlkCase& c : {BlkCase{"Nanbeige", 128, " -DPREP_HD=128 -DROPE_NORM -DGATE_NONE -DNO_QKNORM", false},
                           BlkCase{"Glimmer", 128, " -DPREP_HD=128 -DROPE_NORM -DGATE_SEP", false},
                           BlkCase{"Spark-X", 256, " -DPREP_HD=256 -DROPE_HALVES -DGATE_HEAD", false},
                           BlkCase{"Qwen3.5", 256, "", false}, BlkCase{"Qwen3.5 table", 256, "", true}}) {
    for (int sb : {1, 2, 4}) {
      for (int ring = 0; ring < (c.defs.empty() ? 1 : 2); ++ring) {
        const std::string o = "-cl-std=CL3.0 -cl-mad-enable -DSB=" + std::to_string(sb) + c.defs +
                              (c.table ? " -DROPE_TAB" : "") + (ring ? " -DPREP_RING" : "");
        cl_kernel ks[2] = {cl.kernel(cl.build(src, o), "attn_prep"),
                           cl.kernel(cl.build(src, o + " -DKV_BLK"), "attn_prep")};
        const int HD = c.hd, cap = 128, ldq = (2 * nh + 2 * nkv) * HD + nh;
        for (auto [p0, T] : {std::pair{32, 48}, {37, 60}, {0, 16}, {35, 20}, {16, 41}, {ring ? 230 : 70, 57}}) {
          const int nrot = c.defs.empty() ? 64 : HD;
          std::vector<float> qkv((size_t)T * ldq), qn(HD), kn(HD), rt((size_t)T * nrot);
          for (auto& x : qkv) x = nd(rng);
          for (auto& x : qn) x = 1.0f + 0.3f * nd(rng);
          for (auto& x : kn) x = 1.0f + 0.3f * nd(rng);
          for (int m = 0; m < T; ++m)
            for (int i = 0; i < nrot / 2; ++i) {
              const float th = (float)(p0 + m) * std::pow(10000.0f, -2.0f * i / nrot);
              rt[(size_t)m * nrot + i] = std::cos(th), rt[(size_t)m * nrot + nrot / 2 + i] = std::sin(th);
            }
          // (qi, qsc, kq, ksc, vq, vsc: the sizes in bytes)
          const size_t n[6] = {(size_t)T * nh * HD, (size_t)T * nh * sb * 4, (size_t)nkv * cap * HD,
                               (size_t)nkv * cap * sb * 4, (size_t)nkv * cap * HD, (size_t)nkv * cap * sb * 4};
          std::vector<uint8_t> out[2][6];
          for (int f = 0; f < 2; ++f) {
            auto in = [&](const std::vector<float>& v) { return cl.buffer(CL_MEM_READ_ONLY, v.size() * 4, v.data()); };
            cl_mem b[6], bq = in(qkv), bqn = in(qn), bkn = in(kn), brt = in(rt);
            cl_mem none = cl.buffer(CL_MEM_READ_WRITE, 64, nullptr);
            for (int i = 0; i < 6; ++i) {
              out[f][i].assign(n[i], 0x5a);
              b[i] = cl.buffer(CL_MEM_READ_WRITE, n[i], out[f][i].data());
            }
            struct alignas(16) Int4 { int x, y, z, w; } sect = {0, 0, 0, 0};
            int ld = ldq, nn = nh, nk = nkv, MM = T, pp = p0, nr = nrot, cp = cap, fa = 0, rsh = 0, ur = 0;
            float ep = 1e-6f, tsc = std::pow(10000.0f, -2.0f / nrot), q_s = 1.0f / std::sqrt((float)HD);
            set_args(ks[f], 0, bq, ld, nn, nk, bqn, bkn, MM, pp, ep, tsc, nr, q_s, none, none, none, cp, b[0], b[1],
                     b[2], b[3], b[4], b[5], fa, rsh, c.table ? brt : none, ur, sect);
            size_t gws[2] = {(size_t)(nh + nkv) * 16, (size_t)T}, lws[2] = {16, 1};
            if (f) gws[1] = (size_t)(p0 % 16 + T + 15) / 16 * 16, lws[1] = 16;
            CL_CHECK(clEnqueueNDRangeKernel(cl.queue, ks[f], 2, nullptr, gws, lws, 0, nullptr, nullptr));
            for (int i = 0; i < 6; ++i)
              CL_CHECK(clEnqueueReadBuffer(cl.queue, b[i], CL_TRUE, 0, n[i], out[f][i].data(), 0, nullptr, nullptr));
          }
          size_t off[6] = {}, bad = 0;
          for (int i = 0; i < 6; ++i) {
            for (size_t j = 0; j < n[i]; ++j) off[i] += out[0][i][j] != out[1][i][j];
            bad += off[i];
          }
          // (the row form wrote something: not two caches left as they were)
          const bool wrote = std::any_of(out[0][2].begin(), out[0][2].end(), [](uint8_t x) { return x != 0x5a; });
          const bool ok = bad == 0 && wrote;
          printf("attn_prep KV_BLK %-13s SB %d %s rows %3d + %2d: bytes off q %zu, its scales %zu, k %zu, %zu, v %zu, "
                 "%zu %s\n", c.what, sb, ring ? "ring" : "flat", p0, T, off[0], off[1], off[2], off[3], off[4], off[5],
                 ok ? "OK" : "FAIL");
          fails += !ok;
        }
      }
    }
  }
  // attn_gate_quant -DGATE_HD=128 (the sized prep's heads): head h's gate at h * 256 + 128 in its q | gate row, and
  // with -DGATE_SEP from a matrix of its own (the pointer at its first column, the row stride ldq: other values between
  // the rows). Against the 256-dim build on the same values with each gate moved to where that build reads it: the int8
  // rows, their scales and sums byte for byte (rows past M_valid zero in all three)
  for (int act32 = 0; act32 < 2; ++act32) {
    const int K = nh * 128, M = 6, Mv = 5, ld128 = nh * 2 * 128 + 2 * nkv * 128, ld256 = (K / 256) * 512;
    std::vector<float> att((size_t)M * K), q128((size_t)M * ld128), q256((size_t)M * ld256);
    for (auto& x : att) x = nd(rng);
    for (auto& x : q128) x = nd(rng);
    for (int m = 0; m < M; ++m)
      for (int e = 0; e < K; ++e)
        q256[(size_t)m * ld256 + (e / 256) * 512 + 256 + e % 256] =
            q128[(size_t)m * ld128 + (e / 128) * 256 + 128 + e % 128];
    std::vector<float> gsep((size_t)(M - 1) * ld128 + K);
    for (auto& x : gsep) x = nd(rng);
    for (int m = 0; m < M; ++m)
      for (int e = 0; e < K; ++e)
        gsep[(size_t)m * ld128 + e] = q128[(size_t)m * ld128 + (e / 128) * 256 + 128 + e % 128];
    cl_mem batt = cl.buffer(CL_MEM_READ_ONLY, att.size() * 4, att.data());
    std::vector<uint8_t> out[3][3];
    for (int v = 0; v < 3; ++v) {  // (128 interleaved, 256, 128 a gate of its own)
      const std::vector<float>& qq = v == 0 ? q128 : v == 1 ? q256 : gsep;
      cl_program pr = cl.build(src, std::string("-cl-std=CL3.0 -cl-mad-enable") +
                                        (v == 0 ? " -DGATE_HD=128" : v == 2 ? " -DGATE_HD=128 -DGATE_SEP" : ""));
      cl_kernel k = cl.kernel(pr, "attn_gate_quant");
      std::vector<uint8_t> z((size_t)M * K * 4, 0);
      cl_mem bq = cl.buffer(CL_MEM_READ_ONLY, qq.size() * 4, qq.data());
      cl_mem baq = cl.buffer(CL_MEM_READ_WRITE, z.size(), z.data());
      cl_mem basc = cl.buffer(CL_MEM_READ_WRITE, z.size(), z.data());
      cl_mem babs = cl.buffer(CL_MEM_READ_WRITE, z.size(), z.data());
      int ld = v == 1 ? ld256 : ld128, KK = K, MM = M, MV = Mv, a32 = act32;
      set_args(k, 0, batt, bq, ld, KK, MM, MV, baq, basc, babs, a32);
      size_t gws[2] = {256, (size_t)M}, lws[2] = {256, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
      cl_mem bs[3] = {baq, basc, babs};
      for (int b = 0; b < 3; ++b) {
        out[v][b].resize(z.size());
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bs[b], CL_TRUE, 0, z.size(), out[v][b].data(), 0, nullptr, nullptr));
      }
    }
    size_t nz = 0;
    for (uint8_t c : out[0][0]) nz += c != 0;
    bool ok = nz > (size_t)Mv * K / 2;
    for (int b = 0; b < 3; ++b) ok = ok && out[0][b] == out[1][b] && out[2][b] == out[1][b];
    printf("attn_gate_quant GATE_HD 128 act32 %d, interleaved and a gate of its own: %s\n", act32,
           ok ? "byte for byte the 256-dim build's, OK" : "FAIL");
    fails += !ok;
  }
  // attn_gate_quant -DGATE_NONE (no output gate, Nanbeige4.3): the attention's output only quantized. Against a gate of
  // its own whose values are all 40 (1 + exp(-40) is 1 in f32): byte for byte
  for (int act32 = 0; act32 < 2; ++act32) {
    const int K = nh * 128, M = 6, Mv = 5;
    std::vector<float> att((size_t)M * K), g40((size_t)M * K, 40.0f);
    for (auto& x : att) x = nd(rng);
    cl_mem batt = cl.buffer(CL_MEM_READ_ONLY, att.size() * 4, att.data());
    cl_mem bg = cl.buffer(CL_MEM_READ_ONLY, g40.size() * 4, g40.data());
    std::vector<uint8_t> out[2][3];
    for (int v = 0; v < 2; ++v) {
      cl_program pr = cl.build(src, std::string("-cl-std=CL3.0 -cl-mad-enable -DGATE_HD=128") +
                                        (v ? " -DGATE_NONE" : " -DGATE_SEP"));
      cl_kernel k = cl.kernel(pr, "attn_gate_quant");
      std::vector<uint8_t> z((size_t)M * K * 4, 0);
      cl_mem bs[3];
      for (cl_mem& b : bs) b = cl.buffer(CL_MEM_READ_WRITE, z.size(), z.data());
      int ld = K, KK = K, MM = M, MV = Mv, a32 = act32;
      set_args(k, 0, batt, bg, ld, KK, MM, MV, bs[0], bs[1], bs[2], a32);
      size_t gws[2] = {256, (size_t)M}, lws[2] = {256, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
      for (int b = 0; b < 3; ++b) {
        out[v][b].resize(z.size());
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bs[b], CL_TRUE, 0, z.size(), out[v][b].data(), 0, nullptr, nullptr));
      }
    }
    size_t nz = 0;
    for (uint8_t c : out[0][0]) nz += c != 0;
    bool ok = nz > (size_t)Mv * K / 2;
    for (int b = 0; b < 3; ++b) ok = ok && out[0][b] == out[1][b];
    printf("attn_gate_quant GATE_NONE act32 %d: %s\n", act32, ok ? "byte for byte an open gate's, OK" : "FAIL");
    fails += !ok;
  }
  // attn_gate_quant -DGATE_HEAD (one gate value a head, Spark-X; 256-dim heads): against -DGATE_SEP with that value in
  // each of the head's 256 columns, byte for byte
  for (int act32 = 0; act32 < 2; ++act32) {
    const int H = 4, K = H * 256, M = 6, Mv = 5, ld = H + 20;
    std::vector<float> att((size_t)M * K), gh((size_t)M * ld), gs((size_t)M * K);
    for (auto& x : att) x = nd(rng);
    for (auto& x : gh) x = nd(rng);
    for (int m = 0; m < M; ++m)
      for (int e = 0; e < K; ++e) gs[(size_t)m * K + e] = gh[(size_t)m * ld + e / 256];
    cl_mem batt = cl.buffer(CL_MEM_READ_ONLY, att.size() * 4, att.data());
    std::vector<uint8_t> out[2][3];
    for (int v = 0; v < 2; ++v) {
      const std::vector<float>& g = v ? gh : gs;
      cl_mem bg = cl.buffer(CL_MEM_READ_ONLY, g.size() * 4, g.data());
      cl_program pr = cl.build(src, std::string("-cl-std=CL3.0 -cl-mad-enable -DGATE_HD=256") +
                                        (v ? " -DGATE_HEAD" : " -DGATE_SEP"));
      cl_kernel k = cl.kernel(pr, "attn_gate_quant");
      std::vector<uint8_t> z((size_t)M * K * 4, 0);
      cl_mem bs[3];
      for (cl_mem& b : bs) b = cl.buffer(CL_MEM_READ_WRITE, z.size(), z.data());
      int l = v ? ld : K, KK = K, MM = M, MV = Mv, a32 = act32;
      set_args(k, 0, batt, bg, l, KK, MM, MV, bs[0], bs[1], bs[2], a32);
      size_t gws[2] = {256, (size_t)M}, lws[2] = {256, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
      for (int b = 0; b < 3; ++b) {
        out[v][b].resize(z.size());
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bs[b], CL_TRUE, 0, z.size(), out[v][b].data(), 0, nullptr, nullptr));
      }
    }
    size_t nz = 0;
    for (uint8_t c : out[0][0]) nz += c != 0;
    bool ok = nz > (size_t)Mv * K / 2;
    for (int b = 0; b < 3; ++b) ok = ok && out[0][b] == out[1][b];
    printf("attn_gate_quant GATE_HEAD act32 %d: %s\n", act32, ok ? "byte for byte a full gate's, OK" : "FAIL");
    fails += !ok;
  }
  // The int8 attention over a ring (the shared attention's ring layers, Muse Glimmer: Engine::att_cap, 2026-12-19):
  // a window of 100 keys, prompt chunks of 160 (longer than the window), the ring's rows the window and a chunk
  // (272), so it wraps twice over 600 prompt positions and the decoded rows after them. Each step writes its keys as
  // the prep does (slot p % cap; a flat cache: slot p), then runs the prompt's attn_q8 or the decode's attn_split +
  // attn_combine (one, two and four rows, Engine::attn_decode_rows' split). HD 128, 16 q heads a kv head, one scale a
  // row: Glimmer's shape. The ring's output must be the flat cache's byte for byte; against the CPU's attention over
  // the same int8 values within 5e-3 (P goes through DP4a in 8 bits, gemm/tile.h.cl: ~2e-3), and at least twice
  // closer than a window one key shorter or longer, so the window's ends are the right keys
  {
    const int HD = 128, nh = 32, nkv = 2, hpg = nh / nkv, win = 100, chunk = 160, NP = 600;
    const int cap = (win + chunk + 15) / 16 * 16, flat = 1024, hs = 2, nsp = hpg / hs, tpw = 32 / nsp;
    std::vector<int8_t> kf((size_t)1024 * nkv * HD), vf(kf.size());
    std::vector<float> ks((size_t)1024 * nkv), vs(ks.size());
    for (auto& x : kf) x = (int8_t)std::clamp((int)std::lrint(nd(rng) * 40.0f), -127, 127);
    for (auto& x : vf) x = (int8_t)std::clamp((int)std::lrint(nd(rng) * 40.0f), -127, 127);
    for (auto& x : ks) x = 0.002f + 0.001f * std::fabs(nd(rng));
    for (auto& x : vs) x = 0.01f + 0.005f * std::fabs(nd(rng));
    // the blocked layouts (K [blk][HD/4 words][16 keys], V [blk][HD dims][16 keys], scales [blk][16]) of keys [0, hi)
    auto cache = [&](int c, int hi, std::vector<uint32_t>& kb, std::vector<uint8_t>& vb, std::vector<float>& ksb,
                     std::vector<float>& vsb) {
      kb.assign((size_t)nkv * c * HD / 4, 0);
      vb.assign((size_t)nkv * c * HD, 0);
      ksb.assign((size_t)nkv * c, 0.0f);
      vsb.assign((size_t)nkv * c, 0.0f);
      for (int p = 0; p < hi; ++p)
        for (int g = 0; g < nkv; ++g) {
          const int slot = p % c;
          const size_t blk = (size_t)g * (c / 16) + slot / 16, r = (size_t)p * nkv + g;
          for (int w = 0; w < HD / 4; ++w) memcpy(&kb[(blk * (HD / 4) + w) * 16 + slot % 16], &kf[r * HD + 4 * w], 4);
          for (int d = 0; d < HD; ++d) vb[(blk * HD + d) * 16 + slot % 16] = (uint8_t)vf[r * HD + d];
          ksb[blk * 16 + slot % 16] = ks[r];
          vsb[blk * 16 + slot % 16] = vs[r];
        }
    };
    const std::string o8 = "-cl-std=CL3.0 -cl-mad-enable -DHD=128 -DHPG=" + std::to_string(hpg) + " -DSB=1 -DHS=" +
                           std::to_string(hs);
    cl_kernel kq8 = cl.kernel(cl.build(src, o8 + " -DTPW=" + std::to_string(tpw)), "attn_q8");
    cl_kernel kcomb = cl.kernel(cl.build(src, "-cl-std=CL3.0 -cl-mad-enable"), "attn_combine");
    const size_t apart_n = (size_t)4 * 512 * nh * (HD + 2);
    cl_mem bpart = cl.buffer(CL_MEM_READ_WRITE, apart_n * 4);
    int bad_ring = 0, bad_ref = 0, steps = 0;
    double worst = 0, nearest_off = 1e30;
    // steps: the prompt's chunks, then decoded rows (1, 2, 4 at a time)
    std::vector<std::pair<int, int>> st;
    for (int p0 = 0; p0 < NP; p0 += chunk) st.push_back({p0, std::min(chunk, NP - p0)});
    st.push_back({NP, 1});
    st.push_back({NP + 1, 2});
    st.push_back({NP + 3, 4});
    for (auto [p0, T] : st) {
      const bool prompt = p0 < NP;
      std::vector<int8_t> qi((size_t)T * nh * HD);
      std::vector<float> qsc((size_t)T * nh);
      for (auto& x : qi) x = (int8_t)std::clamp((int)std::lrint(nd(rng) * 40.0f), -127, 127);
      for (auto& x : qsc) x = 0.002f + 0.001f * std::fabs(nd(rng));
      auto in = [&](size_t n, const void* p) { return cl.buffer(CL_MEM_READ_ONLY, n, const_cast<void*>(p)); };
      cl_mem bqi = in(qi.size(), qi.data()), bqs = in(qsc.size() * 4, qsc.data());
      cl_mem bo = cl.buffer(CL_MEM_READ_WRITE, (size_t)T * nh * HD * 4);
      std::vector<float> outs[2];
      for (int r = 0; r < 2; ++r) {  // (the flat cache, then the ring)
        const int c = r ? cap : flat;
        std::vector<uint32_t> kb;
        std::vector<uint8_t> vb;
        std::vector<float> ksb, vsb;
        cache(c, p0 + T, kb, vb, ksb, vsb);
        cl_mem bk = in(kb.size() * 4, kb.data()), bv = in(vb.size(), vb.data());
        cl_mem bks = in(ksb.size() * 4, ksb.data()), bvs = in(vsb.size() * 4, vsb.data());
        int cp = c, nn = nh, pp = p0, TT = T, w = win, nlo = -1, nhi = -1;
        if (prompt) {
          set_args(kq8, 0, bqi, bqs, bk, bks, bv, bvs, cp, nn, pp, TT, bo, w, nlo, nhi);
          const size_t lsz = (size_t)16 * nsp * tpw;
          size_t gws[2] = {(size_t)(T + tpw - 1) / tpw * lsz, (size_t)nkv}, lws[2] = {lsz, 1};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kq8, 2, nullptr, gws, lws, 0, nullptr, nullptr));
        } else {  // (attn_decode_rows at 16 * nsp >= 128: attn_split over up to 4 rows, attn_combine a row)
          int dt = 1;
          while (dt < T && dt < 4 && 16 * nsp * dt * 2 <= 512) dt *= 2;
          cl_kernel ksp = cl.kernel(cl.build(src, o8 + " -DTPW=" + std::to_string(dt)), "attn_split");
          const int lsz = 16 * nsp * dt, plast = p0 + T - 1, lo = std::max(0, p0 - win + 1);
          int S = 256;
          while (S > 32 && ((plast - lo / S * S) / S + 1) * nkv * (lsz / 16) < 512) S /= 2;
          int kstart = lo / S * S, ns = (plast - kstart) / S + 1, q0 = 0;
          set_args(ksp, 0, bqi, bqs, bk, bks, bv, bvs, cp, nn, pp, TT, bpart, w, kstart, S, ns, q0);
          size_t gws[2] = {(size_t)ns * lsz, (size_t)nkv}, lws[2] = {(size_t)lsz, 1};
          CL_CHECK(clEnqueueNDRangeKernel(cl.queue, ksp, 2, nullptr, gws, lws, 0, nullptr, nullptr));
          for (int m = 0; m < T; ++m) {
            int hdd = HD, orow = m, prow = m;
            set_args(kcomb, 0, bpart, ns, nn, bo, orow, hdd, prow);
            size_t g1 = (size_t)nh * HD, l1 = 64;
            CL_CHECK(clEnqueueNDRangeKernel(cl.queue, kcomb, 1, nullptr, &g1, &l1, 0, nullptr, nullptr));
          }
        }
        outs[r].resize((size_t)T * nh * HD);
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bo, CL_TRUE, 0, outs[r].size() * 4, outs[r].data(), 0, nullptr,
                                     nullptr));
        for (cl_mem m : {bk, bv, bks, bvs}) clReleaseMemObject(m);
      }
      bad_ring += memcmp(outs[0].data(), outs[1].data(), outs[0].size() * 4) != 0;
      // the CPU's attention over the int8 values: keys pos - w + 1 .. pos (the window, and one key less and more)
      auto cpu = [&](int w) {
        std::vector<double> ref((size_t)T * nh * HD, 0.0);
        for (int m = 0; m < T; ++m) {
          const int pos = p0 + m, lo = std::max(0, pos - w + 1);
          for (int h = 0; h < nh; ++h) {
            const int g = h / hpg;
            std::vector<double> sc(pos - lo + 1);
            double mx = -1e300, z = 0;
            for (int p = lo; p <= pos; ++p) {
              long a = 0;
              const int8_t* qr = &qi[((size_t)m * nh + h) * HD];
              const int8_t* kr = &kf[((size_t)p * nkv + g) * HD];
              for (int d = 0; d < HD; ++d) a += (long)qr[d] * kr[d];
              mx = std::max(mx, sc[p - lo] = (double)a * qsc[(size_t)m * nh + h] * ks[(size_t)p * nkv + g]);
            }
            for (double& x : sc) z += x = std::exp(x - mx);
            for (int p = lo; p <= pos; ++p)
              for (int d = 0; d < HD; ++d)
                ref[((size_t)m * nh + h) * HD + d] +=
                    sc[p - lo] / z * vf[((size_t)p * nkv + g) * HD + d] * vs[(size_t)p * nkv + g];
          }
        }
        return ref;
      };
      const double er = rel_err(outs[1], cpu(win));
      const double off = std::min(rel_err(outs[1], cpu(win - 1)), rel_err(outs[1], cpu(win + 1)));
      worst = std::max(worst, er);
      nearest_off = std::min(nearest_off, off);
      bad_ref += er > 5e-3 || 2 * er > off;
      ++steps;
      for (cl_mem m : {bqi, bqs, bo}) clReleaseMemObject(m);
    }
    const bool ok = !bad_ring && !bad_ref;
    printf("HD 128 int8 attention, window %d, chunks of %d, a ring of %d: %d steps (attn_q8, attn_split 1 / 2 / 4 "
           "rows), %d not the flat cache's bytes, %d off the CPU (worst rel err %.2e; a window one key off: %.2e at "
           "best) %s\n", win, chunk, cap, steps, bad_ring, bad_ref, worst, nearest_off, ok ? "OK" : "FAIL");
    fails += !ok;
  }
  // The block drafter (ops_dflash.cl) against the CPU: DFlash2's form (128 dims, q / k norms, a window a row, causal or
  // not) and DSpark's (256 dims, no norms, the first row's window for the whole block: Spark-X2.6), the context ring
  // smaller than the positions
  for (int form = 0; form < 3; ++form) {
    const bool spark = form == 2;
    const int HD = spark ? 256 : 128, NH = 8, NKV = 2, G = NH / NKV, rows = 7, R = 96, win = 64, start = 150;
    const int causal = form == 1, KVW = NKV * HD;
    const std::string defs = spark ? " -DDFL_HD=256 -DDFL_NO_QKNORM -DDFL_BLOCK_WIN" : "";
    const std::string base = "-cl-std=CL3.0 -cl-mad-enable", heads = spark ? "1" : std::to_string(G);
    cl_program pr = cl.build(src, base + defs), pt = cl.build(src, base + " -DDFT_G=" + heads + defs);
    auto rnd = [&](size_t n, float s) {
      std::vector<float> v(n);
      for (auto& x : v) x = nd(rng) * s;
      return v;
    };
    std::vector<float> q = rnd((size_t)rows * NH * HD, 1.0f), kb = rnd((size_t)rows * KVW, 1.0f);
    const std::vector<float> vb = rnd(kb.size(), 1.0f), rk = rnd((size_t)R * KVW, 1.0f), rv = rnd(rk.size(), 1.0f);
    const std::vector<float> w = rnd(HD, 0.2f);
    auto buf = [&](const std::vector<float>& v) { return cl.buffer(CL_MEM_READ_WRITE, v.size() * 4, v.data()); };
    auto read = [&](cl_mem b, size_t n) {
      std::vector<float> v(n);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, b, CL_TRUE, 0, n * 4, v.data(), 0, nullptr, nullptr));
      return v;
    };
    // (the norm and the rotation, on the q rows)
    std::vector<double> qr(q.size());
    for (int i = 0; i < rows; ++i)
      for (int h = 0; h < NH; ++h) {
        const float* s = &q[((size_t)i * NH + h) * HD];
        double* o = &qr[((size_t)i * NH + h) * HD];
        double ss = 0;
        for (int d = 0; d < HD; ++d) ss += (double)s[d] * s[d];
        const double r = spark ? 1.0 : 1.0 / std::sqrt(ss / HD + 1e-6);
        for (int d = 0; d < HD / 2; ++d) {
          const double th = (start + i) * std::pow(10000.0, -2.0 * d / HD), c = std::cos(th), sn = std::sin(th);
          const double a = s[d] * r * (spark ? 1.0 : w[d]), b = s[d + HD / 2] * r * (spark ? 1.0 : w[d + HD / 2]);
          o[d] = a * c - b * sn, o[d + HD / 2] = a * sn + b * c;
        }
      }
    cl_mem bq = buf(q), bw = buf(w), bkb = buf(kb), bvb = buf(vb), brk = buf(rk), brv = buf(rv);
    {
      cl_kernel k = cl.kernel(pr, "dfl_norm_rope");
      int ld = NH * HD, p0 = start;
      float eps = 1e-6f, ts = std::pow(10000.0f, -2.0f / HD);
      set_args(k, 0, bq, ld, bw, eps, p0, ts);
      size_t gws[2] = {(size_t)16 * NH, (size_t)rows}, lws[2] = {16, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
      q = read(bq, q.size());
      const double e = rel_err(q, qr);
      printf("dfl_norm_rope HD %d%s: rel err %.1e %s\n", HD, spark ? " no norm" : "", e, e < 1e-4 ? "OK" : "FAIL");
      fails += !(e < 1e-4);
    }
    std::vector<double> ref(q.size(), 0.0);
    for (int i = 0; i < rows; ++i)
      for (int h = 0; h < NH; ++h) {
        const int g = h / G, lo = std::max(0, start + (spark ? 0 : i) - win + 1), nc = start - lo;
        const int nk = nc + (causal ? i + 1 : rows);
        std::vector<double> s(nk, 0.0);
        double mx = -1e300, z = 0;
        auto at = [&](const std::vector<float>& ring, const std::vector<float>& blk, int k) {
          return (k < nc ? &ring[(size_t)((lo + k) % R) * KVW] : &blk[(size_t)(k - nc) * KVW]) + g * HD;
        };
        for (int k = 0; k < nk; ++k) {
          const float* kr = at(rk, kb, k);
          for (int d = 0; d < HD; ++d) s[k] += (double)q[((size_t)i * NH + h) * HD + d] * kr[d];
          mx = std::max(mx, s[k] /= std::sqrt((double)HD));
        }
        for (int k = 0; k < nk; ++k) z += s[k] = std::exp(s[k] - mx);
        for (int k = 0; k < nk; ++k)
          for (int d = 0; d < HD; ++d) ref[((size_t)i * NH + h) * HD + d] += s[k] / z * at(rv, vb, k)[d];
      }
    for (int tiled = 0; tiled < 2; ++tiled) {
      cl_kernel k = cl.kernel(tiled ? pt : pr, tiled ? "dfl_attn_t" : "dfl_attn");
      cl_mem bo = cl.buffer(CL_MEM_READ_WRITE, q.size() * 4, nullptr);
      int RR = R, st = start, rw = rows, wn = win, nh1 = NH, nk1 = NKV, ca = causal;
      set_args(k, 0, bq, bkb, bvb, brk, brv, RR, st, rw, wn, nh1, nk1, bo, ca);
      const size_t l0 = tiled ? 128 : HD, hg = tiled ? atoi(heads.c_str()) : 1;
      size_t gws[2] = {l0, (size_t)rows * (NH / hg)}, lws[2] = {l0, 1};
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, gws, lws, 0, nullptr, nullptr));
      const double e = rel_err(read(bo, q.size()), ref);
      printf("%s HD %d%s%s: rel err %.1e %s\n", tiled ? "dfl_attn_t" : "dfl_attn", HD, causal ? " causal" : "",
             spark ? " block window" : "", e, e < 1e-4 ? "OK" : "FAIL");
      fails += !(e < 1e-4);
    }
  }
  printf(fails ? "test_fa: %d FAILED\n" : "test_fa: all passed\n", fails);
  return fails ? 1 : 0;
}
