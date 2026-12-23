// bench/pp_kit.cpp's "slab" part (2026-12-22, QUEUE row 23, ARC_MOE_SLAB's first step): how much of a prompt's expert
// products the weights' decoding costs, on any GPU. Real GGUF superblocks (IQ4_XS, random values), decoded and
// multiplied as the engine does it, timed four ways:
//   decode      decode_w8 alone (decode.cl decode_w8_sl / decode_w8_sb, the engine's choice): the raw rows into W8
//   tile        the expert tile alone on the decoded rows (gemm.cl -DMOE_TILES), in the form this GPU's engine runs:
//               16-lane XMX the lean tile (a + b) and a + b ahead, at 128 and 256 registers; else the DP4a tile (the
//               engine's default on 8-lane XMX too), and there also the opt-in 8-lane XMX tiles: gemm_x8.cl's
//               (ARC_MOE_X8=1) and moe_xw8.cl's wide one (ARC_MOE_XW8=1), each checked bit for bit against the DP4a
//               tile. Not gemm_x8's split DPAS (ARC_MOE_DPASW=1): its results are wrong on an A770 (no fused-EU
//               pairing in that kernel, #45, 2026-11-24; the box's A770 again 2026-12-22, every form DIFFERENT), so its
//               times mean nothing; the engine's start check keeps DP4a there
//   decode + tile  both, one after the other: today's prompt path
//   decoding tile  the tile that decodes its own weights into local memory (gemm.cl -DW8_INLINE, ARC_MOE_W8_INLINE):
//               a work-group per expert and 16 columns, W8I_WY sub-groups; the same words: decode + tile bit for bit
// The decode's share of decode + tile is the most a read-once form can save on this card: under ~25 % a slab form
// cannot win much there. Shapes: Qwen4 35B-A3B's experts (gate / up 2,048 -> 512, down 512 -> 2,048) at 64, 128 and
// 256 tokens an expert, and a dense matrix of 5,120 -> 25,600 (Muse Glimmer's FFN) at 16 rows, as one expert of 16
// slots. Every form's output is compared with decode + tile's, bit for bit. Each shape ends with its verdict: the
// fastest decoding tile against the fastest decode + tile of any form (the engine's best path here, opt-in or not).
// (moe_rg's 8-lane XMX form, ARC_MOE_RG_XMX=1 on Alchemist, also reads the raw rows once: not timed here, see its
//  own kit part, pp_kit moe)
#pragma once
#include "../src/quants.h"

static bool slab_part(ClRt& cl, bool emu) {
  char ext[16384] = {};
  clGetDeviceInfo(cl.device, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, nullptr);
  size_t sizes[8] = {}, got = 0;
  clGetDeviceInfo(cl.device, CL_DEVICE_SUB_GROUP_SIZES_INTEL, sizeof(sizes), sizes, &got);
  size_t least = 64;
  for (size_t i = 0; i < got / sizeof(size_t); ++i) least = std::min(least, sizes[i]);
  const bool has_xmx = strstr(ext, "cl_intel_subgroup_matrix_multiply_accumulate") != nullptr;
  // (the engine's expert tile: 16-lane XMX with the lean form on the B-series, the 140V, the B390; DP4a on 8-lane
  //  XMX (Alchemist, the Arc 140T: the engine's default there) and without XMX. PK_EMU=1: the 16-lane form emulated)
  const bool x16 = emu || (has_xmx && least >= 16);
  cl_ulong lmem = 0;
  clGetDeviceInfo(cl.device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof lmem, &lmem, nullptr);
  const uint32_t qt = GGML_IQ4_XS;
  const int layout = 101, sbb = gguf_sb_bytes(qt), bbp = raw_padded_sb_bytes(qt);
  printf("\n== the experts' decoding against their products (IQ4_XS, W8 layout %d), the engine's forms on this GPU:\n"
         "  %s; local memory %llu KB\n", layout,
         x16 ? (emu ? "16-lane XMX emulated (PK_EMU=1): the checks count, the times don't"
                    : "16-lane XMX (the B-series, Lunar Lake, Xe3): the lean tile")
             : has_xmx ? "8-lane XMX (Alchemist, the Arc 140T): the DP4a tile, the engine's default here"
                       : "no XMX (Xe-LPG, Xe-LP): the DP4a tile",
         (unsigned long long)(lmem / 1024));
  const std::vector<uint32_t> tabs = build_iq_tables();
  cl_mem btab = cl.buffer(CL_MEM_READ_ONLY, tabs.size() * 4, tabs.data());
  const std::string dec_src = read_file("zero/kernels/ink_conv.h.cl") + "\n" + read_file("zero/kernels/decode.cl");
  const std::string gemm_src = (x16 && emu ? read_file("zero/kernels/gemm/tile.h.cl") : std::string()) +
                               read_file("zero/kernels/gemm.cl");
  const std::string base = "-cl-std=CL3.0 -cl-mad-enable" + sg_defs(cl);
  const int iters = emu ? 1 : env("PK_ITERS", 12), reps = emu ? 1 : 4;
  auto timed = [&](const std::vector<Launch>& xs) {  // (median and best GPU ms of the launches together)
    std::vector<double> ms;
    for (int it = 0; it < iters; ++it) {
      std::vector<cl_event> ev;
      for (int r = 0; r < reps; ++r)
        for (const Launch& x : xs) ev.push_back(enqueue(cl, x));
      CL_CHECK(clFinish(cl.queue));
      double t = 0;
      for (cl_event e : ev) {
        t += ClRt::event_ms(e);
        clReleaseEvent(e);
      }
      ms.push_back(t / reps);
    }
    return std::make_pair(median(ms), *std::min_element(ms.begin(), ms.end()));
  };
  struct Shape { const char* name; int G, N, K, per; };
  const Shape shapes[] = {{"Qwen4 experts' gate / up, 64 tokens an expert", 64, 512, 2048, 64},
                          {"Qwen4 experts' gate / up, 128 tokens an expert", 64, 512, 2048, 128},
                          {"Qwen4 experts' gate / up, 256 tokens an expert", 64, 512, 2048, 256},
                          {"Qwen4 experts' down, 128 tokens an expert", 64, 2048, 512, 128},
                          {"a dense 5,120 -> 25,600 matrix at 16 rows", 1, 25600, 5120, 16}};
  // the tile's forms: name, defines, registers, kernel file (0 gemm.cl, 1 gemm_x8.cl, 2 moe_xw8.cl)
  struct TileForm { const char* name; std::string defs; bool g256; int src = 0; };
  std::vector<TileForm> forms;
  if (x16) {
    const std::string xd = std::string(" -DXMX -DTP=8") + (emu ? " -DTILE_EMU" : "");
    forms = {{"lean a + b", xd + " -DTILE_RD64 -DTILE_FSC", false},
             {"lean a + b", xd + " -DTILE_RD64 -DTILE_FSC", true},
             {"a + b ahead", xd + " -DTILE_RD64 -DTILE_FSC -DTILE_AHEAD", false},
             {"a + b ahead", xd + " -DTILE_RD64 -DTILE_FSC -DTILE_AHEAD", true}};
  } else {
    forms = {{"DP4a tile", "", false}, {"DP4a tile", "", true}};
    if (has_xmx && least < 16)  // (8-lane XMX: the opt-in XMX tiles, whose times the decoding tile must beat too)
      for (bool g : {false, true}) forms.push_back({"gemm_x8 tile", "", g, 1});
    if (has_xmx && least < 16) forms.push_back({"moe_xw8 tile", " -DXW_PF=1", true, 2});
  }
  const std::string x8_src = read_file("zero/kernels/gemm_x8.cl"), xw8_src = read_file("zero/kernels/moe_xw8.cl");
  const int wys[] = {4, 8, 16};
  std::mt19937 rng(23);
  bool ok = true;
  for (const Shape& sh : shapes) {
    const int G = sh.G, N = sh.N, K = sh.K, nsb = K / 256, slots = G * sh.per, M = slots;
    // the raw rows: G x N rows of nsb superblocks, GGUF bytes made into the GPU's raw form (gpu_raw_sb)
    std::vector<uint8_t> raw((size_t)G * N * nsb * bbp + 64, 0), sb((size_t)sbb);
    for (size_t r = 0; r < (size_t)G * N * nsb; ++r) {
      for (auto& b : sb) b = (uint8_t)rng();
      const uint16_t d = (uint16_t)(0x1400 + rng() % 0x800);  // (f16 0.001-0.004: no inf / NaN scales)
      memcpy(sb.data(), &d, 2);
      gpu_raw_sb(qt, sb.data(), raw.data() + r * bbp);
    }
    std::vector<int8_t> aq((size_t)M * K);
    for (auto& v : aq) v = (int8_t)((int)(rng() % 255) - 127);
    std::vector<float> asc((size_t)(K / 32) * M);
    for (auto& v : asc) v = 0.01f + (float)(rng() % 1000) * 4e-5f;
    std::vector<int> tiles{0}, tstart(G + 1, 0);
    for (int e = 0; e < G; ++e) {
      tstart[e] = (int)(tiles.size() - 1) / 3;
      for (int i = 0; i < sh.per; i += 16) tiles.insert(tiles.end(), {e, e * sh.per + i, std::min(16, sh.per - i)});
    }
    const int nt = (int)(tiles.size() - 1) / 3;
    tiles[0] = nt, tstart[G] = nt;
    cl_mem braw = cl.buffer(CL_MEM_READ_ONLY, raw.size(), raw.data());
    cl_mem baq = cl.buffer(CL_MEM_READ_ONLY, aq.size(), aq.data());
    cl_mem basc = cl.buffer(CL_MEM_READ_ONLY, asc.size() * 4, asc.data());
    cl_mem bt = cl.buffer(CL_MEM_READ_ONLY, tiles.size() * 4, tiles.data());
    cl_mem bts = cl.buffer(CL_MEM_READ_ONLY, tstart.size() * 4, tstart.data());
    cl_mem bnone = cl.buffer(CL_MEM_READ_WRITE, 64);
    const size_t rows = (size_t)G * N;
    cl_mem bwq = cl.buffer(CL_MEM_READ_WRITE, rows * K);
    cl_mem bwh = cl.buffer(CL_MEM_READ_WRITE, rows / 16 * nsb * 10 * 16 * 4);
    cl_mem bc = cl.buffer(CL_MEM_READ_WRITE, (size_t)slots * N * 4);
    // decode_w8: the engine's choice (decode_w8_sl for whole rows of up to 16 superblocks within 32 KB, else _sb)
    const bool sl = nsb <= 16 && 16 * nsb * bbp <= 32768;
    cl_kernel kd = cl.kernel(cl.build(dec_src, base + " -DQT=" + std::to_string(qt) +
                                                   (sl ? " -DSL_NSB=" + std::to_string(nsb) : std::string())),
                             sl ? "decode_w8_sl" : "decode_w8_sb");
    int Nr = (int)rows, KK = K;
    set_args(kd, 0, braw, Nr, KK, btab, bwq, bwh);
    size_t lx = 256;
    while (rows % lx) lx /= 2;
    const Launch ld = sl ? Launch{"decode", kd, 1, {rows * nsb, 1}, {(size_t)16 * nsb, 1}}
                         : Launch{"decode", kd, 2, {rows, (size_t)nsb}, {lx, 1}};
    clReleaseEvent(enqueue(cl, ld));
    CL_CHECK(clFinish(cl.queue));
    auto output = [&](const std::vector<Launch>& xs) {
      const float nan = NAN;
      CL_CHECK(clEnqueueFillBuffer(cl.queue, bc, &nan, 4, 0, (size_t)slots * N * 4, 0, nullptr, nullptr));
      for (const Launch& x : xs) clReleaseEvent(enqueue(cl, x));
      std::vector<float> out((size_t)slots * N);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, bc, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
      return out;
    };
    auto differ = [](const std::vector<float>& a, const std::vector<float>& b) {
      size_t n = 0;
      for (size_t i = 0; i < a.size(); ++i) n += memcmp(&a[i], &b[i], 4) != 0;
      return n;
    };
    const double ops = 2.0 * slots * (double)N * K;
    printf("%s (%d x %d, %d slots):\n", sh.name, N, K, slots);
    const auto td = timed({ld});
    const double dgb = (double)rows * nsb * (bbp + 256 + 32) / 1e9;
    printf("  %-26s %8.3f ms  (best %.3f)  %6.1f GB/s read + written\n", "decode", td.first, td.second,
           dgb / td.first * 1e3);
    std::vector<float> ref0;  // (the first form's output: every other form's, and every decoding tile's, against it)
    double best_db = 1e30, best_w = 1e30;
    std::string best_db_what, best_w_what;
    for (const TileForm& f : forms) {
      const std::string o = (f.g256 ? std::string(kBase) : base) + (f.g256 ? sg_defs(cl) : std::string()) +
                            " -DACT32 -DMOE_TILES -DQTYPE=" + std::to_string(layout) + f.defs;
      // (moe_xw8: a 16-slot tile x 16 * NC columns a sub-group, WGX column sub-groups a work-group: expert.h's shape)
      const int xnc = layout == 101 && N % 32 == 0 ? 2 : 1, xwg = N % (16 * xnc * 2) == 0 ? 2 : 1;
      cl_kernel kt = nullptr;
      try {
        kt = f.src == 0   ? cl.kernel(cl.build(gemm_src, o), "gemm")
             : f.src == 1 ? cl.kernel(cl.build(x8_src, o), "gemm_x8")
                          : cl.kernel(cl.build(xw8_src, o + " -DXW_NC=" + std::to_string(xnc) + " -DXW_WGX=" +
                                                            std::to_string(xwg)), "moe_xw8");
      } catch (const std::exception& e) {
        printf("  %-14s does not build here (%s)\n", f.name, e.what());
        continue;
      }
      int MM = M, NN = N, ld0 = N, acc = 0, e0 = 0, e1 = G, um = 0, us = 0;
      set_args(kt, 0, bwq, bwh, baq, basc, bnone, bc, MM, NN, KK, ld0, acc, bt, bts, e0, e1, bnone, um, bnone, us);
      const size_t ny = std::max<size_t>(64, (size_t)nt);
      const Launch lt = f.src == 2 ? Launch{"tile", kt, 2, {(size_t)N / (16 * xnc) * 8, ny}, {8 * (size_t)xwg, 1}}
                                   : Launch{"tile", kt, 2, {(size_t)N, ny}, {16, 1}};
      const std::vector<float> ref = output({lt});
      if (ref0.empty()) ref0 = ref;
      const size_t tbad = differ(ref, ref0);
      ok = ok && !tbad;
      const auto tt = timed({lt}), tb = timed({ld, lt});
      const int reg = f.g256 ? 256 : 128;
      printf("  %-14s %3d registers %8.3f ms  (best %.3f)  %6.1f TOPS  spill %zu B%s\n", f.name, reg, tt.first,
             tt.second, ops / tt.first / 1e9, cl.spill_bytes(kt), tbad ? "  DIFFERENT from the first form" : "");
      printf("  %-26s %8.3f ms  (best %.3f)  decode %.0f %% of it\n", "  decode + tile", tb.first, tb.second,
             100.0 * td.first / tb.first);
      if (!tbad && tb.first < best_db)
        best_db = tb.first, best_db_what = std::string(f.name) + ", " + std::to_string(reg) + " registers";
      if (f.src != 0) continue;  // (the decoding tile is gemm.cl's: after its own forms only)
      // the decoding tile: the column group's K x 16 weights in local memory (32 bits a value's word, 8 a header)
      const size_t need = (size_t)nsb * 256 * 16 + (size_t)nsb * 8 * 16 * 4 + 4096;
      if (need > lmem) {
        printf("  %-26s needs %zu KB of local memory, the GPU has %llu: not here\n", "  decoding tile", need / 1024,
               (unsigned long long)(lmem / 1024));
        continue;
      }
      for (int wy : wys) {
        const std::string ow = o + " -DW8_INLINE -DW8_AS=__local -DQT=" + std::to_string(qt) +
                               " -DW8I_NSB=" + std::to_string(nsb) + " -DW8I_WY=" + std::to_string(wy);
        cl_kernel kw = cl.kernel(cl.build(dec_src + "\n" + gemm_src, ow), "gemm");
        set_args(kw, 0, braw, btab, baq, basc, bnone, bc, MM, NN, KK, ld0, acc, bt, bts, e0, e1, bnone, um, bnone,
                 us);
        const Launch lw{"decoding tile", kw, 2, {(size_t)N, (size_t)G * wy}, {16, (size_t)wy}};
        const size_t bad = differ(output({lw}), ref0);
        ok = ok && !bad;
        const auto tw = timed({lw});
        if (!bad && tw.first < best_w)
          best_w = tw.first, best_w_what = std::to_string(reg) + " registers, " + std::to_string(wy) + " sub-groups";
        printf("    decoding tile, %2d sub-groups %8.3f ms  (best %.3f)  %+.0f %% against decode + tile  spill %zu B"
               "  %s\n", wy, tw.first, tw.second, 100.0 * (tw.first / tb.first - 1.0), cl.spill_bytes(kw),
               bad ? "DIFFERENT" : "same bits");
      }
    }
    if (best_db < 1e30 && best_w < 1e30)
      printf("  verdict: the best decoding tile (%s) %8.3f ms against the best decode + tile (%s) %8.3f ms: %+.0f %%"
             "\n", best_w_what.c_str(), best_w, best_db_what.c_str(), best_db, 100.0 * (best_w / best_db - 1.0));
    for (cl_mem m : {braw, baq, basc, bt, bts, bnone, bwq, bwh, bc}) clReleaseMemObject(m);
  }
  clReleaseMemObject(btab);
  if (!ok) printf("a decoding tile's results differ from decode + tile's: please report this\n");
  return ok;
}
