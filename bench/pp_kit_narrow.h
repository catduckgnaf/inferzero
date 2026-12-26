// bench/pp_kit.cpp's narrow part (queue_catduckgnaf.md item 1b): the expert tile on 16-lane XMX with weights stored in
// 4 or 2 bits in the DPAS's own order (6: the IQ2 codebooks' values exactly, in two DPAS), and with one scale a column
// and a token, against the engine's tile (gemm.cl, forms a + b) on the same values. The tiles are pp_kit_moe.h's: 64
// experts of a Qwen4 prompt chunk.
#pragma once

static bool narrow_part(ClRt& cl) {
  const int G = 64, F = 512, E = 2048, M = 8192;  // (gate / up 2,048 -> 512, down 512 -> 2,048)
  std::mt19937 rng(11);
  std::vector<int> cnt(G), off(G + 1, 0), tiles, tstart(G + 1, 0);
  for (int e = 0; e < G; ++e) cnt[e] = kSlots[4 * e < (int)(sizeof(kSlots) / 4) ? 4 * e : 0];
  std::shuffle(cnt.begin(), cnt.end(), rng);
  for (int e = 0; e < G; ++e) {
    off[e + 1] = off[e] + cnt[e];
    tstart[e] = (int)(tiles.size() / 3);
    for (int i = 0; i < cnt[e]; i += 16) tiles.insert(tiles.end(), {e, off[e] + i, std::min(16, cnt[e] - i)});
  }
  const int slots = off[G], nt = (int)(tiles.size() / 3), MS = (slots + 15) / 16 * 16 + 16;
  tstart[G] = nt;
  tiles.insert(tiles.begin(), nt);
  std::vector<int> rowmap(slots);
  for (int e = 0; e < G; ++e) {
    std::vector<int> t(M);
    for (int i = 0; i < M; ++i) t[i] = i;
    std::shuffle(t.begin(), t.end(), rng);
    std::sort(t.begin(), t.begin() + cnt[e]);
    std::copy(t.begin(), t.begin() + cnt[e], rowmap.begin() + off[e]);
  }
  const size_t nw = (size_t)G * F * E, na = std::max((size_t)M * E, (size_t)MS * F);
  std::vector<float> asc(na / 32), rs(slots), one_a(MS), one_w((size_t)G * E);
  for (auto& v : asc) v = 0.01f + (float)(rng() % 1000) * 4e-5f;
  for (auto& v : rs) v = 0.01f + (float)(rng() % 1000) * 4e-4f;
  for (auto& v : one_a) v = 0.01f + (float)(rng() % 1000) * 4e-5f;
  for (auto& v : one_w) v = 0.0005f + (float)(rng() % 1000) * 1e-6f;
  std::vector<int8_t> aq(na);
  for (auto& v : aq) v = (int8_t)((int)(rng() % 255) - 127);
  std::vector<uint32_t> wh(nw / 256 * 10, 0);
  for (size_t b = 0; b < wh.size(); b += 160)
    for (int l = 0; l < 16; ++l) {
      const float dsb = 0.0005f + (float)(rng() % 1000) * 1.5e-6f;
      memcpy(&wh[b + l], &dsb, 4);
      for (int f = 2; f < 6; ++f) {
        const uint32_t s0 = rng() % 64, s1 = rng() % 64;  // (a scale per 32: both halves alike)
        wh[b + f * 16 + l] = s0 | s0 << 8 | s1 << 16 | s1 << 24;
      }
    }
  auto ro = [&](const auto& v) { return cl.buffer(CL_MEM_READ_ONLY, v.size() * sizeof(v[0]), v.data()); };
  cl_mem basc = ro(asc), brs = ro(rs), boa = ro(one_a), bow = ro(one_w), baq = ro(aq), bwh = ro(wh), bt = ro(tiles),
         bts = ro(tstart), brow = ro(rowmap), bnone = cl.buffer(CL_MEM_READ_WRITE, 64);
  cl_mem bc = cl.buffer(CL_MEM_READ_WRITE, (size_t)slots * E * 4);
  cl_uint eus = 0, mhz = 0;
  clGetDeviceInfo(cl.device, 0x1002, sizeof eus, &eus, nullptr);
  clGetDeviceInfo(cl.device, 0x100C, sizeof mhz, &mhz, nullptr);
  const double peak = (double)eus * mhz * 1e6 * 512 / 1e12;
  const int iters = env("PK_ITERS", 12), reps = 8;
  auto timed = [&](const Launch& x) {
    std::vector<double> ms;
    for (int it = 0; it < iters; ++it) {
      std::vector<cl_event> ev;
      for (int r = 0; r < reps; ++r) ev.push_back(enqueue(cl, x));
      CL_CHECK(clFinish(cl.queue));
      double t = 0;
      for (cl_event e : ev) t += ClRt::event_ms(e), clReleaseEvent(e);
      ms.push_back(t / reps);
    }
    return median(ms);
  };
  auto output = [&](const Launch& x, int N) {
    const float nan = NAN;
    const size_t cb = (size_t)slots * N * 4;
    CL_CHECK(clEnqueueFillBuffer(cl.queue, bc, &nan, 4, 0, cb, 0, nullptr, nullptr));
    clReleaseEvent(enqueue(cl, x));
    std::vector<float> out(cb / 4);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bc, CL_TRUE, 0, cb, out.data(), 0, nullptr, nullptr));
    return out;
  };
  const std::string gemm = read_file("zero/kernels/gemm.cl"), mine = read_file("bench/pp_kit_narrow.cl");
  printf("\n== narrow expert tiles: 64 experts, %d slots, %d tiles of 16; peak %.0f TOPS (%u EUs x %u MHz x 512)\n"
         "  B / 1,000: operand bytes a tile reads for 1,000 products; the engine's tile again after each group:"
         " the drift\n",
         slots, nt, peak, eus, mhz);
  bool ok = true;
  for (const bool dn : {false, true}) {
    const int N = dn ? E : F, K = dn ? F : E;
    for (const int wb : {4, 2, 6}) {
      // the same values, once a byte each and once packed. A lane's values of a chunk: 8-bit words 0..7 the first 32
      std::vector<uint32_t> w8(nw / 4), wn(nw * wb / 32, 0);
      const int lim = 1 << (wb - 1), per = 32 / wb;  // (values from -lim to lim - 1; per: values a packed word)
      for (size_t c = 0; c < nw / 1024; ++c)  // (a chunk: 64 values x 16 lanes)
        for (int l = 0; l < 16; ++l)
          for (int k = 0; k < 64; ++k) {
            if (wb == 6) {  // (a codebook value: q in the chunk's first 8 words, r in its last 4)
              static const int val[3] = {8, 25, 43};
              const int c3 = (int)(rng() % 3), sg = rng() & 1 ? -1 : 1, v = sg * val[c3], q = sg * (2 * c3 + 1);
              w8[c * 256 + (k / 4) * 16 + l] |= (uint32_t)(uint8_t)(int8_t)v << (8 * (k % 4));
              wn[c * 192 + (k / 8) * 16 + l] |= ((uint32_t)q & 15) << (4 * (k % 8));
              wn[c * 192 + (8 + k / 16) * 16 + l] |= ((uint32_t)(2 * v - 17 * q) & 3) << (2 * (k % 16));
              continue;
            }
            const int v = (int)(rng() % (2 * lim)) - lim;
            w8[c * 256 + (k / 4) * 16 + l] |= (uint32_t)(uint8_t)(int8_t)v << (8 * (k % 4));
            wn[c * 32 * wb + (k / per) * 16 + l] |= ((uint32_t)v & (2 * lim - 1)) << (wb * (k % per));
          }
      cl_mem b8 = ro(w8), bn = ro(wn);
      printf("%s, weights of %d bits:\n", dn ? "down" : "gate", wb);
      auto engine = [&](bool g256) {
        cl_kernel k = cl.kernel(cl.build(gemm, std::string(g256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable") +
                                                   " -DACT32 -DMOE_TILES -DXMX -DTP=8 -DNO_SG8"
                                                   " -DQTYPE=101 -DTILE_RD64 -DTILE_FSC"), "gemm");
        set_args(k, 0, b8, bwh, baq, basc, bnone, bc, dn ? MS : M, N, K, N, 0, bt, bts, 0, G,
                 brow, dn ? 0 : 1, brs, dn ? 1 : 0);
        return Launch{"gemm", k, 2, {(size_t)N, (size_t)nt}, {16, 1}};
      };
      auto form = [&](int bits, bool one, int nc, bool g256) {
        cl_kernel k = cl.kernel(cl.build(mine, std::string(g256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + " -DWB=" +
                                                   std::to_string(bits) + " -DNC=" + std::to_string(nc) +
                                                   (one ? " -DONE" : "")), "tile");
        set_args(k, 0, bits == 8 ? b8 : bn, one ? bow : bwh, baq, one ? boa : basc, bc, dn ? MS : M, N, K, bt, brow,
                 dn ? 0 : 1, brs, dn ? 1 : 0);
        return Launch{"tile", k, 2, {(size_t)N / nc, (size_t)nt}, {16, 1}};
      };
      auto row = [&](const std::string& name, const Launch& x, int bits, int nc, bool g256,
                     const std::vector<float>& ref) {
        const std::vector<float> o = output(x, N);
        size_t bad = 0;
        for (size_t i = 0; i < o.size(); ++i) bad += memcmp(&o[i], &ref[i], 4) != 0;
        ok = ok && !bad;
        const double t = timed(x), tops = 2.0 * slots * F * E / t / 1e9;
        const double per_k = 1000.0 * (1.0 / (16 * nc) + bits / 8.0 / 16);
        printf("  %-26s %3d registers %8.3f ms  %5.1f TOPS %4.1f %%  %4.0f B / 1,000  spill %zu B  %s\n", name.c_str(),
               g256 ? 256 : 128, t, tops, 100 * tops / peak, per_k, cl.spill_bytes(x.k),
               bad ? "DIFFERENT" : "same bits");
        fflush(stdout);
      };
      const std::vector<float> ref = output(engine(true), N);
      // (one scale a column and token: the exact integer sums on the CPU, then the kernel's own float steps)
      //  (not for the exact codebook values, wb 6: they run with a scale per 32 only)
      std::vector<float> ref1(wb == 6 ? 0 : (size_t)slots * N);
#pragma omp parallel for schedule(dynamic)
      for (int e = 0; e < (wb == 6 ? 0 : G); ++e)
        for (int r = off[e]; r < off[e + 1]; ++r) {
          const int tok = dn ? r : rowmap[r];
          for (int n = 0; n < N; ++n) {
            const size_t cg = (size_t)(e * (N / 16) + n / 16) * (K / 64);
            int sum = 0;
            for (int k = 0; k < K; ++k)
              sum += aq[(size_t)tok * K + k] *
                     (int8_t)(w8[(cg + k / 64) * 256 + (k % 64) / 4 * 16 + n % 16] >> (8 * (k % 4)));
            ref1[(size_t)r * N + n] = one_a[tok] * one_w[(size_t)e * N + n] * (float)sum * (dn ? rs[r] : 1.0f);
          }
        }
      for (const bool g : {true, false}) row("engine, 8 bits", engine(g), 8, 1, g, ref);
      for (const int nc : {1, 2})
        for (const int bits : {8, wb})
          for (const bool g : {true, false})
            row(std::to_string(bits) + " bits, 16 x " + std::to_string(16 * nc),
                form(bits, false, nc, g), bits, nc, g, ref);
      row("engine, 8 bits", engine(true), 8, 1, true, ref);
      for (const int nc : {1, 2, 4}) {
        if (wb == 6) break;  // (a scale per 32 only)
        for (const int bits : {8, wb})
          for (const bool g : {true, false})
            row("one scale, " + std::to_string(bits) + " bits, 16 x " + std::to_string(16 * nc),
                form(bits, true, nc, g), bits, nc, g, ref1);
      }
      row("engine, 8 bits", engine(true), 8, 1, true, ref);
      clReleaseMemObject(b8), clReleaseMemObject(bn);
    }
  }
  // idea 2: two int8 passes against three 4-bit digits, 4-bit weights, exact sums checked on the CPU
  for (const bool dn : {false, true}) {
    const int N = dn ? E : F, K = dn ? F : E, ch = K / 64;
    std::vector<uint32_t> w(nw / 8);
    for (auto& v : w) v = rng();
    cl_mem bw = ro(w), bi = cl.buffer(CL_MEM_READ_WRITE, (size_t)slots * N * 4);
    printf("%s, 4-bit weights, activations past 8 bits, one scale:\n", dn ? "down" : "gate");
    for (const int dig : {2, 3, 2, 3}) {
      const int pl = dig == 2 ? 128 : 96;
      std::vector<uint8_t> a((size_t)MS * ch * pl);
      for (auto& v : a) v = (uint8_t)rng();
      cl_mem ba = ro(a);
      for (const bool g256 : {true, false}) {
        cl_kernel kw = cl.kernel(cl.build(mine, std::string(g256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable") +
                                                    " -DWB=4 -DNC=1 -DONE -DDIG=" + std::to_string(dig)), "wide");
        set_args(kw, 0, bw, ba, bi, N, K, bt);
        const Launch x{"wide", kw, 2, {(size_t)N, (size_t)nt}, {16, 1}};
        clReleaseEvent(enqueue(cl, x));
        std::vector<int> o((size_t)slots * N);
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bi, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
        size_t bad = 0, seen = 0;
        for (int e = 0; e < G; ++e)
          for (int r = off[e]; r < off[e + 1]; r += 37)
            for (int n = 0; n < N; n += 5) {
              int s = 0;
              for (int k = 0; k < K; ++k) {
                const size_t cw = ((size_t)(e * (N / 16) + n / 16) * ch + k / 64) * 128;
                const uint32_t ww = w[cw + (k % 64) / 8 * 16 + n % 16];
                const int wv = (int)(((ww >> (4 * (k % 8))) & 15) ^ 8) - 8, j = k % 64;
                const uint8_t* p = &a[((size_t)r * ch + k / 64) * pl];
                auto nib = [&](int q) { return (p[32 * q + j / 2] >> (4 * (j % 2))) & 15; };
                s += wv * (dig == 2 ? (int8_t)p[j] * 256 + (int8_t)p[64 + j]
                                    : ((nib(0) ^ 8) - 8) * 256 + nib(1) * 16 + nib(2));
              }
              bad += s != o[(size_t)r * N + n], ++seen;
            }
        ok = ok && !bad;
        const double t = timed(x);
        printf("  %-26s %3d registers %8.3f ms  spill %zu B  %s (%zu sums checked)\n",
               dig == 2 ? "two int8 passes" : "three 4-bit digits", g256 ? 256 : 128, t, cl.spill_bytes(kw),
               bad ? "WRONG" : "exact", seen);
        fflush(stdout);
      }
      clReleaseMemObject(ba);
    }
    clReleaseMemObject(bw), clReleaseMemObject(bi);
  }
  for (cl_mem m : {basc, brs, boa, bow, baq, bwh, bt, bts, brow, bnone, bc}) clReleaseMemObject(m);
  return ok;
}
