// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the W8 tile strategy of
// prompt chunks (docs/design-shared-gemm.md 3.3 `tile_dp4a`, `tile_xmx16`, `tile_xmx8`; docs/design-qwen4.md section 2
// item 2): the column groups switch (tile_cg_for, from zero/gemm/switches.h), the planner's pick of the tile's values
// (plan_tile, into gemm::TileParams) and the route function that only reads them (mm_tile). Moved unchanged from
// zero/engine.h, zero/gemm/layer.h and zero/gemm/switches.h (2026-12-05), bit for bit. The H8 GEMM keeps its own
// files (zero/engine_h8.h, zero/gemm/strategies/h8_wide.h), the f16 GEMM its own (x16_matmul, zero/gemm/switches.h).
// ARC_GEMM_CG=2 / 4: 16-column groups per work-group of the prompt GEMM (a matrix whose column groups it does not
// divide keeps 1)
int tile_cg_for(int N) const {
  static const int cg = [] {
    const int c = getenv("ARC_GEMM_CG") ? atoi(getenv("ARC_GEMM_CG")) : 1;
    if (c == 1 || c == 2 || c == 4) return c;
    zlog::eprintf("inferzero: ARC_GEMM_CG=%d not supported (1, 2 or 4): 1\n", c);
    return 1;
  }();
  // (asked for with ARC_GEMM_CG: on any GPU, the DP4a GEMM of iGPUs without the xe2_ switches too)
  static const bool asked = getenv("ARC_GEMM_CG") != nullptr;
  return (xe2_ || asked) && (N / 16) % cg == 0 ? cg : 1;
}

// A chunk's W8 tile: the 140T preset's forms where it takes the GEMM (p140_take), else the GPU's default; the tile's
// tokens, column groups, split-K pieces, token tiles a work-group and the row sweep. act32: the activations in f32;
// g128: 128 registers asked for this product (hc_down_grf128), taken on the DP4a tile only
void plan_tile(const GpuWeight& w, int Mp, int acc, bool act32, gemm::TileParams& t, bool g128 = false) const {
  // (the 140T preset: XMX with 32 tokens, 2 column groups and 128 registers for H8R, 256 for the other layouts (p140_g128) where it takes the GEMM, else the DP4a
  //  default: 16 tokens, 256 registers, one column group)
  const bool pt = p140_take(w, Mp);
  t.form = pt ? 1 : p140_ ? 0 : -1;
  // (the GPU's default, its kind's entry (zero/gemm/kind_defaults.h), unless a switch is set: ARC_GEMM_CG, ARC_GEMM_TM,
  //  ARC_GEMM_SPLIT, ARC_GEMM_RG, ARC_GEMM_WGY)
  const gemm::GpuDefaults& gd = gemm_defaults();
  static const bool cg_set = getenv("ARC_GEMM_CG") != nullptr, tm_set = getenv("ARC_GEMM_TM") != nullptr;
  const int cg_def = gd.tile_cg > 0 && (w.N / 16) % gd.tile_cg == 0 ? gd.tile_cg : 1;
  t.cg = pt ? 2 : p140_ ? 1 : cg_set ? tile_cg_for(w.N) : cg_def;
  t.g128 = g128 && t.form != 1 && !gemm_on_xmx(w.gemm_qtype, t.form);
  const int tm_kind = gemm::tile_tokens(gd, Mp, act32, t.g128);
  t.tm = pt ? 32 : p140_ ? 16 : tm_set ? gemm_tm() : tm_kind;
  static const int rg_env = getenv("ARC_GEMM_RG") ? std::max(1, atoi(getenv("ARC_GEMM_RG"))) : 0;
  static const bool wgy_set = getenv("ARC_GEMM_WGY") != nullptr;
  static const int wgy_env = wgy_set ? atoi(getenv("ARC_GEMM_WGY")) : 0;
  const int wgy_max = wgy_set ? wgy_env : gd.tile_wgy_max;
  static const int sk_env = getenv("ARC_GEMM_SPLIT") ? std::clamp(atoi(getenv("ARC_GEMM_SPLIT")), 0, 4096) : -1;
  const int sk_sb = sk_env >= 0 ? sk_env : gd.tile_split_sb;
  // Long reductions are split into ~17-superblock pieces (the activation slab of a token-row group then stays in L3);
  // later pieces accumulate into C. Token rows are swept together per weight slice (rgroup).
  // (ARC_GEMM_SPLIT: superblocks per split-K piece, default 17; 0: no split-K; clamped: no overflow of the piece count.
  //  Not bit-identical to one pass: the pieces' float sums are added in another order. 27B, 600-token prompt + 8
  //  tokens, against ARC_GEMM_SPLIT=0: KL mean 0.00067, max 0.0017, the same greedy tokens (laptop, 2026-11-12, audit
  //  "needs a GPU" #1). The fused SwiGLU, acc 2, needs the whole sum in one piece: silu(gate) * (u1 + u2), not
  //  silu(gate) * u1 + u2; no model fuses it over rows longer than 8192 yet)
  const int nsb = w.K / 256;
  t.splits = acc != 2 && w.K > 8192 && sk_sb > 0 ? (nsb + sk_sb - 1) / sk_sb : 1;
  t.rgroup = rg_env > 0 ? rg_env : gd.tile_rgroup;
  // (the wide 8-lane XMX tile where it passed its check for this layout: w8_wide.h)
  if (!pt && w8x_shape(w.gemm_qtype, act32, w.N, w.K, Mp, t)) t.g128 = false;
  t.wgy = 1;
  if (t.tm > 0 && Mp % t.tm == 0)  // (a shape the tile does not cover: mm_tile throws before any launch)
    while (t.wgy < wgy_max && (Mp / t.tm) % (t.wgy * 2) == 0) t.wgy *= 2;
}

// the weight's W8 form: its resident buffers, else the role's staging buffers, decoded into unless they hold it
void w8_form(const char* name, const GpuWeight& w, cl_mem& wq, cl_mem& wh) {
  wq = w.wq, wh = w.wh;
  if (!wq) {
    wq = stage_q_[w.role];
    wh = stage_h_[w.role];
    // (still decoded from the previous chunk otherwise; the 140T preset's H8 chunks leave the rotated form there)
    if (stage_owner_[w.role] != &w || stage_h8_[w.role]) {
      // (the staging buffers were sized for every weight of this role (stage_need_*, ensure_stage): checked, not
      //  assumed, before writing into them; table B finding 3, 2026-12-02)
      if (w8_bytes_q(w.N, w.K) > stage_have_q_[w.role] || w8_bytes_h(w.N, w.K) > stage_have_h_[w.role])
        throw std::runtime_error(std::string("gemm ") + name + ": its decoded W8 form (" + std::to_string(w.N) + " x " +
                                 std::to_string(w.K) + ") is larger than the staging buffers of its role " +
                                 std::to_string(w.role));
      decode_w8(w, wq, wh);
      stage_owner_[w.role] = &w;
      stage_h8_[w.role] = false;
      stage_packed_[w.role] = false;
    }
  }
}

// ARC_HC_DOWN_GRF=128 / 256 (2026-12-18): the HC mixers' down product of a prompt chunk (hc_down, K 8,192) on the
// DP4a tile with 128 registers a thread, so twice the threads, the other products staying at 256. A 140T with
// ARC_GRF=gemm=128 (#127): hc_down 747.5 -> 613.5 ms of a 4,096-token prompt, every other product much slower. The same
// sums: bit for bit. -DKEEP_GRF128: the build stays at 128 where it spills too (zrt::grf128_asked). Unset: the kind's
// (gemm::GpuDefaults::hc_down_grf128, the 140T since 2026-12-19)
bool hc_down_grf128() const {
  static const int env = getenv("ARC_HC_DOWN_GRF") ? atoi(getenv("ARC_HC_DOWN_GRF")) : 0;
  return env == 128 || env == 256 ? env == 128 : gemm_defaults().hc_down_grf128;
}
// A tile's kernel and grid for a product of Mp tokens and N columns. xmx: gemm_kernel's, for the default form
gemm::TileLaunch tile_launch(int qtype, bool act32, const gemm::TileParams& t, int Mp, int N, int xmx = -1) {
  gemm::TileLaunch L;
  const size_t rows = Mp / t.tm / t.wgy;
  L.gws[1] = L.lws[1] = (size_t)t.wgy;
  if (t.form == 2) {  // (8 lanes, two column sub-groups of t.cg groups each a work-group)
    L.k = w8x_kernel(qtype, act32, t.tm, t.cg);
    L.gws[0] = 8 * (size_t)(N / (16 * t.cg)) * rows, L.lws[0] = 16;
    return L;
  }
  const bool f0 = t.form == 0;
  // (the plan's tokens passed on: the default form's kernel was built with gemm_tm()'s until 2026-12-20, the same 16
  //  (or ARC_GEMM_TM's) unless the kind's tile_tm_act32 chose another, the same build)
  L.k = t.g128        ? gemm_kernel(qtype, act32, 0, f0 ? 1 : t.cg, f0 ? 16 : t.tm, 1, "-DKEEP_GRF128 ")
        : t.form == 1 ? gemm_kernel(qtype, act32, 1, 2, 32, p140_g128(qtype))
        : f0          ? gemm_kernel(qtype, act32, 0, 1, 16, 0)
                      : gemm_kernel(qtype, act32, xmx, t.cg, t.tm);
  L.gws[0] = (size_t)N * rows, L.lws[0] = 16 * (size_t)t.cg;
  return L;
}
// a prompt chunk's GEMM on the weight's W8 form (gemm.cl, gemm_x8.cl; gemm_x16.cl where x16_ takes it), the form
// decoded into the role's staging buffers unless resident
// (t: the plan's values, plan_tile in zero/gemm/layer.h)
void mm_tile(const char* name, const GpuWeight& w, const gemm::TileParams& t, int Mp, cl_mem C, int ldc, int c_off,
             int acc, bool act32) {
  int a = acc;
  const GemmRouteScope rs(*this, gemm::Route::Tile);  // (its W8 form's decode too; X16 below in a scope of its own)
  cl_mem wq, wh;
  w8_form(name, w, wq, wh);
  if (x16_) {  // (zero/gemm/switches.h)
    const GemmRouteScope rx(*this, gemm::Route::X16);
    if (x16_matmul(name, w, wq, wh, Mp, C, ldc, c_off, a, act32)) return;
  }
  const int tm = t.tm;
  const bool on_xmx = t.form == 2 || gemm_on_xmx(w.gemm_qtype, t.form);
  int M = Mp, N = w.N, K = w.K;
  // (the grid covers whole 16-column groups and tm-token tiles: other shapes would leave rows or columns out)
  if (Mp % tm || N % 16 || K % 256)
    throw std::runtime_error(std::string("gemm ") + name + ": shape " + std::to_string(Mp) + " x " + std::to_string(N) + " x " +
                             std::to_string(K) + " is not a multiple of " + std::to_string(tm) + " x 16 x 256");
  const int nsb = K / 256, splits = t.splits, rgroup = t.rgroup, wgy = t.wgy;
  const gemm::TileLaunch L = tile_launch(w.gemm_qtype, act32, t, Mp, N);
  for (int sp = 0; sp < splits; ++sp) {
    int s0 = nsb * sp / splits, s1 = nsb * (sp + 1) / splits, ac = sp == 0 ? a : 1;
    set_args(L.k, 0, wq, wh, aq_, asc_, absum_, C, M, N, K, ldc, c_off, ac, rgroup, s0, s1);
    launch_bytes(gemm_bytes((uint64_t)(s1 - s0) * 256, N, Mp, w8_hdr_bytes(w.gemm_qtype), ac),
                 2ull * Mp * N * (uint64_t)(s1 - s0) * 256, on_xmx);
    if (kit_rec_) {  // (runz --kernel-kit: this product's other tile forms, zero/kernel_kit.h; nothing else changes)
      const int qt = w.gemm_qtype;
      kit_more_ = [this, qt, act32, Mp, N, wgy] { return kit_tile_forms(qt, act32, Mp, N, wgy); };
    }
    run(name, L.k, 2, L.gws, L.lws);
  }
}
