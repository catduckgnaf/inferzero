// bench/pp_kit.cpp's fifth part: the image encoders' two costly kernels, one launch of each on made-up rows. The f16
// product of a layer (vit_gemm_f16 against vit_gemm_x) and its attention (vit_attn_rows against vit_attn_x, with plain
// and with packed keys and values), 128 and 256 registers. On 16 and on 8 lanes. A part of that file.
#pragma once
#include "../src/quants.h"

static bool vit_part(ClRt& cl, bool emu, bool sg8) {
  const int L = sg8 ? 8 : 16, iters = emu ? 1 : env("PK_ITERS", 12);
  const auto part = [](const char* f) { return read_file(std::string("zero/kernels/") + f) + "\n"; };
  const std::string ops = part("ops.cl") + part("gemm/tile.h.cl") + part("ops_attn.cl") + part("ops_attn_g.cl") +
                          part("ops_vit.cl");
  const std::string vitx = part("gemm/tile.h.cl") + part("vit_x.cl");
  struct Form { const char* name; bool x, packed, g256; };
  const Form forms[] = {{"the engine's, no XMX", false, false, true}, {"XMX, plain", true, false, false},
                        {"XMX, plain", true, false, true}, {"XMX, packed", true, true, false},
                        {"XMX, packed", true, true, true}};
  const auto build = [&](const Form& f, const std::string& defs, const char* k) {
    const std::string o = std::string(f.g256 || emu ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + defs;
    if (!f.x) return cl.kernel(cl.build(ops, o + " -DVIT" + sg_defs(cl)), k);
    const std::string x = " -DVX_TM=64 -DVX_LANES=" + std::to_string(L) + (f.packed ? " -DVX_PACKED" : "");
    return cl.kernel(cl.build(vitx, o + x + (emu ? " -DTILE_EMU" : "")), k);
  };
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const auto halves = [&](size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_fp16(nd(rng) * scale);
    return v;
  };
  const auto buffer = [&](const auto& v) { return cl.buffer(CL_MEM_READ_WRITE, v.size() * sizeof(v[0]), v.data()); };
  const auto view = [&](cl_mem m, size_t off, size_t bytes) {  // (bytes of m from off on)
    const cl_buffer_region r{off, bytes};
    cl_int err = 0;
    cl_mem v = clCreateSubBuffer(m, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
    CL_CHECK(err);
    return v;
  };
  const auto read = [&](cl_mem m, size_t n) {
    std::vector<float> v(n);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, m, CL_TRUE, 0, n * 4, v.data(), 0, nullptr, nullptr));
    return v;
  };
  // the packing's GPU times of a form, printed beside its whole
  std::vector<double> packs;
  // a form's launches, the sum of their GPU times (the last is the kernel, those before it counted as its packing)
  const auto timed = [&](const std::vector<Launch>& ls) {
    std::vector<cl_event> ev;
    for (const Launch& l : ls) ev.push_back(enqueue(cl, l));
    CL_CHECK(clFinish(cl.queue));
    double ms = 0;
    for (size_t i = 0; i < ev.size(); ++i) {
      const double x = ClRt::event_ms(ev[i]);
      if (i + 1 < ev.size()) packs.push_back(x);
      ms += x;
      clReleaseEvent(ev[i]);
    }
    return ms;
  };
  bool ok = true;
  // (the plain XMX form against the engine's: close, the packed one against the plain: the same bits)
  const auto verdict = [&](const Form& f, const std::vector<float>& out, std::vector<double>& ref,
                           std::vector<float>& plain) {
    if (!f.x) {
      ref.assign(out.begin(), out.end());
      return std::string("the reference");
    }
    if (plain.empty()) plain = out;
    const double e = rel_err(out, ref);
    const bool same = memcmp(out.data(), plain.data(), out.size() * 4) == 0, fine = same && e < 2e-2;
    ok = ok && fine;
    char s[96];
    snprintf(s, sizeof s, "%.1e of their size off%s%s", e, same ? "" : ", NOT the plain form's bits",
             fine ? "" : "  WRONG");
    return std::string(s);
  };
  const auto line = [&](const Form& f, std::vector<double> ms, double ops_n, size_t spill, const std::string& v) {
    printf("  %-22s %3d registers %9.3f ms  (best %.3f, packing %.3f)  %5.2f TFLOPS  spill %zu B  %s\n", f.name,
           f.g256 || emu ? 256 : 128, median(ms), *std::min_element(ms.begin(), ms.end()),
           packs.empty() ? 0.0 : median(packs), ops_n / median(ms) / 1e9,
           spill, v.c_str());
  };

  {  // ---- the product: 1,024 patches, about the widest matrix of a 1,152-wide encoder's layer (4,304
    // there; 4,352 here, which work-groups of 32 and 64 columns divide)
    const int M = emu ? 128 : 1024, K = 1152, N = emu ? 64 : 4352, rows = 64;
    std::vector<float> A((size_t)M * K);
    for (auto& x : A) x = nd(rng);
    const std::vector<uint16_t> W = halves((size_t)N * K, 0.03f);
    cl_mem a = buffer(A), w = buffer(W);
    cl_mem p = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * K * 2), rs = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * 4);
    cl_mem c = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * N * 4);
    printf("\n== an image encoder's product, %d rows x %d x %d (the rows' rounding to f16 counted):\n", M, K, N);
    std::vector<double> ref, ref5;
    std::vector<float> plain, plain5;
    const std::vector<float> minus((size_t)M * N, -1.0f);
    const int few = 5;  // (a product of a few rows: the same kernels, the rows after them not written)
    for (const Form& f : forms) {
      if (f.packed) continue;
      cl_kernel k = build(f, "", f.x ? "vit_gemm_x" : "vit_gemm_f16");
      {
        cl_mem c5 = buffer(minus);
        std::vector<Launch> l5;
        if (f.x) {
          cl_kernel kp = build(f, "", "vit_pack_x");
          set_args(kp, 0, a, K, K, few, p, rs);
          l5.push_back({"pack", kp, 2, {128, (size_t)rows / 8}, {128, 1}});
          set_args(k, 0, p, rs, w, K, c5, N, 0, 0, few);
          l5.push_back({"gemm", k, 2, {(size_t)N, 1}, {16, 1}});
        } else {
          set_args(k, 0, a, K, w, K, c5, N, 0, 0, few);
          l5.push_back({"gemm", k, 2, {(size_t)N, 1}, {16, 1}});
        }
        timed(l5);
        const std::vector<float> out = read(c5, (size_t)M * N);
        const std::vector<float> got(out.begin(), out.begin() + (size_t)few * N);
        const bool kept = std::all_of(out.begin() + (size_t)few * N, out.end(), [](float x) { return x == -1.0f; });
        ok = ok && kept;
        printf("  check, %d rows: %-22s %3d registers  %s%s\n", few, f.name, f.g256 || emu ? 256 : 128,
               verdict(f, got, ref5, plain5).c_str(), kept ? "" : "  WRONG: rows after them written");
        clReleaseMemObject(c5);
      }
      std::vector<Launch> ls;
      if (f.x) {
        cl_kernel kp = build(f, "", "vit_pack_x");
        set_args(kp, 0, a, K, K, M, p, rs);
        ls.push_back({"pack", kp, 2, {128, (size_t)M / 8}, {128, 1}});
        set_args(k, 0, p, rs, w, K, c, N, 0, 0, M);
        ls.push_back({"gemm", k, 2, {(size_t)N, (size_t)M / rows}, {16, (size_t)std::min(8, M / rows)}});
      } else {
        set_args(k, 0, a, K, w, K, c, N, 0, 0, M);
        ls.push_back({"gemm", k, 2, {(size_t)N, (size_t)M / 16}, {16, 8}});
      }
      timed(ls);
      const std::string v = verdict(f, read(c, (size_t)M * N), ref, plain);
      std::vector<double> ms;
      packs.clear();
      for (int i = 0; i < iters; ++i) ms.push_back(timed(ls));
      line(f, ms, 2.0 * M * K * N, cl.spill_bytes(k), v);
    }
    // what holds the plain form back, at 128 registers: other work-groups (columns x row tiles), the weights by 2D
    // block reads, and every row tile reading the same 64 rows (147 KB: from L1 once read; only those are checked)
    struct Case { const char* name; int wx, wy; bool w2d, same; };
    const Case cases[] = {{"groups 16 x 8", 16, 8, false, false}, {"groups 32 x 4", 32, 4, false, false},
                          {"groups 64 x 2", 64, 2, false, false}, {"16 x 8, 2D weights", 16, 8, true, false},
                          {"16 x 8, the same rows", 16, 8, false, true}};
    for (const Case& x : cases) {
      if (x.w2d && (emu || L != 16)) continue;
      std::string src = vitx;
      if (x.same) {
        const std::string was = "P + (size_t)m0 * K;";
        const size_t at = src.find(was);
        if (at == std::string::npos) throw std::runtime_error("pp_kit vit: vit_gemm_x's row address not found");
        src.replace(at, was.size(), "P + (size_t)(m0 % 64) * K;");
      }
      const Form f{x.name, true, false, false};
      const std::string o = std::string(emu ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + " -DVX_TM=64 -DVX_LANES=" +
                            std::to_string(L) + (x.w2d ? " -DVX_W2D=" + std::to_string(N) : "") +
                            (emu ? " -DTILE_EMU" : "");
      cl_kernel kp = build(f, "", "vit_pack_x"), k = cl.kernel(cl.build(src, o), "vit_gemm_x");
      set_args(kp, 0, a, K, K, M, p, rs);
      set_args(k, 0, p, rs, w, K, c, N, 0, 0, M);
      const std::vector<Launch> ls = {
          {"pack", kp, 2, {128, (size_t)M / 8}, {128, 1}},
          {"gemm", k, 2, {(size_t)N, (size_t)M / rows}, {(size_t)x.wx, (size_t)std::min(x.wy, M / rows)}}};
      timed(ls);
      std::vector<float> out = read(c, (size_t)M * N), want = plain;
      std::vector<double> r = ref;
      if (x.same) out.resize((size_t)rows * N), want.resize(out.size()), r.resize(out.size());
      const std::string v = verdict(f, out, r, want);
      std::vector<double> ms;
      packs.clear();
      for (int i = 0; i < iters; ++i) ms.push_back(timed(ls));
      line(f, ms, 2.0 * M * K * N, cl.spill_bytes(k), v);
    }
    for (cl_mem m : {a, w, p, rs, c}) clReleaseMemObject(m);
  }

  // ---- the attention: 16 heads, every patch sees every patch
  for (const int hd : {64, 72, 128}) {  // (128: NemoChonk's)
    const int nh = emu ? 2 : 16;
    const std::string d = " -DHD=" + std::to_string(hd);
    std::vector<cl_kernel> ks, kp;
    for (const Form& f : forms) {
      ks.push_back(build(f, d + (hd == 72 && !f.x ? " -DFT=8" : ""), f.x ? "vit_attn_x" : "vit_attn_rows"));
      kp.push_back(f.packed ? build(f, d, "vit_attn_pack") : nullptr);
    }
    // (the first for the check: two windows one after another in the same buffers, as the audio encoder lays its
    //  windows; neither fills its last group or its last span of keys. NaNs after them, which no form may read and the
    //  packing must leave)
    for (const int n : emu ? std::vector<int>{189, 256, 1024} : std::vector<int>{189, 256, 1024, 4096, 8192}) {
      const bool check = n == 189;
      const std::vector<int> wins = check ? std::vector<int>{104, 85} : std::vector<int>{n};
      const int Mp = (n + 31) / 32 * 32;
      const size_t vals = (size_t)nh * Mp * hd;
      std::vector<uint16_t> q = halves(vals + 32, 0.5f), k = halves(vals + 32, 1.0f), v = halves(vals + 32, 1.0f);
      const auto after = [&](size_t i) { return i >= vals || i / hd % Mp >= (size_t)n; };
      for (size_t i = 0; i < k.size(); ++i)
        if (after(i)) q[i] = k[i] = v[i] = 0x7E00;
      const std::vector<float> zero(vals, 0.0f);
      cl_mem bq = buffer(q), out = buffer(zero);
      if (check) printf("\n== an image encoder's attention, %d heads of %d dims (the packing counted):\n", nh, hd);
      else printf("  %d patches:\n", n);
      std::vector<double> ref;
      std::vector<float> plain;
      for (size_t i = 0; i < ks.size(); ++i) {
        const Form& f = forms[i];
        cl_mem bk = buffer(k), bv = buffer(v);  // (the packing rewrites them: fresh ones a form)
        std::vector<double> ms;
        packs.clear();
        for (int it = 0; it <= (check ? 0 : iters); ++it) {
          double x = 0;
          size_t m0 = 0;
          for (const int wn : wins) {
            const size_t o = m0 * hd * 2, rest = (vals + 32) * 2 - o;
            cl_mem m[4] = {view(bq, o, rest), view(bk, o, rest), view(bv, o, rest),
                           view(out, m0 * nh * hd * 4, (vals - m0 * nh * hd) * 4)};
            std::vector<Launch> ls;
            if (f.packed) {
              set_args(kp[i], 0, m[1], m[2], Mp);
              ls.push_back({"pack", kp[i], 2, {(size_t)(wn / 16) * L, (size_t)nh}, {(size_t)L, 1}});
            }
            set_args(ks[i], 0, m[0], m[1], m[2], wn, Mp, nh, m[3]);
            const size_t lw = f.x ? (size_t)4 * L : 32;
            ls.push_back({"attn", ks[i], 2, {(size_t)(wn + 31) / 32 * lw, (size_t)nh}, {lw, 1}});
            x += timed(ls);
            for (cl_mem v1 : m) clReleaseMemObject(v1);
            m0 += wn;
          }
          if (check) {
            printf("  check, windows of 104 and 85: %-22s %3d registers  %s\n", f.name, f.g256 || emu ? 256 : 128,
                   verdict(f, read(out, vals), ref, plain).c_str());
          } else if (it) {
            ms.push_back(x);  // (packed again and again: other values, the same work)
          }
        }
        for (cl_mem m : {bk, bv}) {  // (another window's rows may follow: the packing must not touch them)
          std::vector<uint16_t> now(k.size());
          CL_CHECK(clEnqueueReadBuffer(cl.queue, m, CL_TRUE, 0, now.size() * 2, now.data(), 0, nullptr, nullptr));
          for (size_t j = 0; j < now.size(); ++j)
            if (after(j) && now[j] != 0x7E00) {
              printf("  %s: rows after the last one were written\n", f.name);
              ok = false;
              break;
            }
        }
        if (!check) line(f, ms, 4.0 * n * n * nh * hd, cl.spill_bytes(ks[i]), "");
        for (cl_mem m : {bk, bv}) clReleaseMemObject(m);
      }
      for (cl_mem m : {bq, out}) clReleaseMemObject(m);
      if (!ok) break;
    }
  }
  if (!ok) printf("a form's results are wrong here: please report this\n");
  return ok;
}
