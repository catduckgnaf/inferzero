// Inkling 2's prompt attention as flash attention on 16-lane XMX (zero/kernels/ink_attn_x.cl), the attention plan's
// tile=3 (zero/gemm/attn_plan.h), in place of ink_attn_pt for prompt chunks of more than 8 rows. A part of class Engine
// (zero/engine.h), included inside the class body like zero/xe2/engine_xe2.h: not a header of its own.
//
// The B-series' default since 2026-12-18 (a Pro B60 and a B580 timed it, zero/gemm/kind_defaults.h); tile=2 is the form
// before, and other GPUs with 16-lane XMX take it by hand, ARC_ATTN_PLAN=tile=3. K and V are read from the cache's
// plain rows by 2D block reads; the only extra memory is each layer's relative bias as the products take it (34 KB a
// layer). q, r, the bias and P are rounded to f16: KL-checked, not bit for bit. ARC_ATTN_XEMU=1: the DPAS emulated,
// on any GPU (tests). For each kind of layer (a window of keys, every key) the first chunk's first rows are computed
// by both forms; where they differ, or the kernel does not build, that kind keeps ink_attn_pt, with a line.
//
// On 8-lane XMX (Alchemist, the Arc 140T; 2026-12-18, #125) the same tile=3 runs ink_attn_x8 (ink_attn_x8.cl), whose
// work-group is one KV head: its 3 query heads x 10 groups of 8 rows, and 2 sub-groups that lay the next 32 keys out
// in local memory (two buffers of 16 KB by turns) from the cache's plain rows; no 2D block reads there, no extra VRAM.
// 256 registers (it spills at 128). skipzx-lab's A770 in pp_kit iattn on 2026.12.18.05: 6.22 against ink_attn_pt's
// 9.17 ms a layer of 4,096 rows with the 1,024-key window, 106.3 against 135.8 with every key at 16K. Alchemist's
// default since 2026-12-22, when the A770 timed whole prompts (+5.1 % / +7.2 % at 4K / 16K, #125); the 140T by hand
// (ARC_ATTN_PLAN=tile=3); ARC_ATTN_XEMU=8 emulates it on any GPU (tests). Its
// fallback is ink_attn_pt at tile 1. Its 64-key form hung an A770 and is not offered.

  static constexpr int kInkXGroups = 4;  // (groups of 8 rows a work-group, the kernel's IAX_NT)
  // (8 lanes: groups of 8 rows a work-group, its loading sub-groups, keys a buffer: IA8_NT, IA8_LD, IA8_KEYS)
  static constexpr int kInkX8Groups = 10, kInkX8Loaders = 2, kInkX8Keys = 32;
  int ink_x_state_[2] = {0, 0};          // (layers with a window, with every key: 0 not checked, 1 passed, -1 off)

  bool ink_x_planned() const {
    const int G = hp.n_head / hp.n_head_kv;
    return attn_plan().ink_tile == 3 && hp.head_dim == 128 && ink_.nrel == 16 &&
           (attn_plan().ink_x8 ? G * kInkX8Groups + kInkX8Loaders <= 32 : G * kInkXGroups <= 32);
  }
  const char* ink_x_name() const { return attn_plan().ink_x8 ? "ink_attn_x8" : "ink_attn_x"; }
  static int ink_x_ldb(int ext) { return ext + 48; }  // (words a row of the bias operand)
  // A layer's relative bias as B operands: word x of row p the terms 2 p, 2 p + 1 of distance ext + 15 - x, else zeros
  cl_mem ink_x_bias(const std::string& name, int ext) {
    const int nrel = ink_.nrel, ldb = ink_x_ldb(ext);
    std::vector<uint32_t> w((size_t)(nrel / 2) * ldb, 0);
    if (!opt.dry) {
      const GgufTensor& t = T(name);
      std::vector<float> b((size_t)ext * nrel);
      dequant_row(t.type, t.data, (int)b.size(), b.data());
      for (int p = 0; p < nrel / 2; ++p)
        for (int d = 0; d < ext; ++d)
          w[(size_t)p * ldb + ext + 15 - d] = (uint32_t)f32_to_fp16(b[(size_t)d * nrel + 2 * p]) |
                                              (uint32_t)f32_to_fp16(b[(size_t)d * nrel + 2 * p + 1]) << 16;
    }
    return buf(w.size() * 4, w.data());
  }
  cl_kernel ink_x_kernel() {
    const std::string emu = attn_xemu() ? " -DTILE_EMU" : "";
    if (attn_plan().ink_x8)
      return kernel("inkx8", "-cl-intel-256-GRF-per-thread -DIA8_NT=" + std::to_string(kInkX8Groups) + " -DIA8_LD=" +
                                 std::to_string(kInkX8Loaders) + " -DIA8_KEYS=" + std::to_string(kInkX8Keys) + emu,
                    "ink_attn_x8");
    return kernel("inkx", "-cl-intel-256-GRF-per-thread -DIAX_PF -DIAX_NT=" + std::to_string(kInkXGroups) + emu,
                  "ink_attn_x");
  }
  void ink_x_run(const char* name, const InkLayer& L, const InkSlot& S, int T, int p0, int win, int cap) {
    cl_kernel k = ink_x_kernel();
    int H = hp.n_head, HKV = hp.n_head_kv, ext = L.ext, ldb = ink_x_ldb(L.ext);
    set_args(k, 0, ink_q_, ink_r_, ink_s_, ink_g_, S.kc, S.vc, L.bias_x, ext, ldb, ink_att_, H, HKV, p0, win, cap, T);
    const bool x8 = attn_plan().ink_x8;
    const int rows = 8 * (x8 ? kInkX8Groups : kInkXGroups);
    const size_t ls =
        x8 ? (size_t)8 * ((H / HKV) * kInkX8Groups + kInkX8Loaders) : (size_t)16 * (H / HKV) * kInkXGroups;
    ink_rung(name, k, (size_t)HKV * ((T + rows - 1) / rows), ls);
  }
  // Whether this chunk takes the form. old(name, rows) launches the plan's other form on the chunk's first rows: the
  // engine's first chunk compares the two in each kind's first layer, and the chunk's own launch then
  // writes every row again
  template <class Old>
  bool ink_x_takes(const InkLayer& L, const InkSlot& S, int T, int p0, int win, int cap, const Old& old) {
    int& state = ink_x_state_[win > 0 ? 0 : 1];
    const char* kind = win > 0 ? "the layers with a window" : "the layers that see every key";
    if (!L.bias_x || state < 0 || cap % 16) return false;
    if (state > 0 || zrt::launch_dry.load(std::memory_order_relaxed)) return true;  // (dry: nothing to compare)
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    const int n = std::min(T, 64);
    const double tol = 5e-2;
    try {
      std::vector<float> o[2];
      for (int x = 0; x < 2; ++x) {
        if (x) ink_x_run("ink_attn_check", L, S, n, p0, win, cap);
        else old("ink_attn_check", n);
        o[x].resize((size_t)n * hp.n_head * hp.head_dim);
        const size_t bytes = o[x].size() * 4;
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, ink_att_, CL_TRUE, 0, bytes, o[x].data(), 0, nullptr, nullptr));
      }
      double top = 0, worst = 0;
      for (size_t i = 0; i < o[0].size(); ++i) {
        top = std::max(top, (double)std::fabs(o[0][i]));
        const double d = std::fabs((double)o[0][i] - o[1][i]);
        worst = std::isfinite(d) ? std::max(worst, d) : 1e30;
      }
      const double rel = top > 0 ? worst / top : 1e30;
      state = rel <= tol ? 1 : -1;
      if (state > 0)
        zlog::eprintf("inferzero: Inkling 2: the prompt attention of %s on XMX%s (%s, %d x 8 rows a "
                      "work-group; against ink_attn_pt: max difference %.1e of the output range)\n",
                      kind, attn_xemu() ? " (DPAS emulated: tests)" : "", ink_x_name(),
                      attn_plan().ink_x8 ? kInkX8Groups : kInkXGroups, rel);
      else
        zlog::eprintf("inferzero: %s differs from ink_attn_pt by %.2e of the output range (more than %.0e) in "
                      "%s: ink_attn_pt there (please report)\n", ink_x_name(), rel, tol, kind);
    } catch (const zrt::GpuWaitError&) {
      throw;
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: %s does not run in %s here (%s): ink_attn_pt\n", ink_x_name(), kind, e.what());
      state = -1;
    }
    return state > 0;
  }
