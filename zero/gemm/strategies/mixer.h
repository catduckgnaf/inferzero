// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the hyper-connection
// mixers' up projection and gated mean of a prompt chunk in one launch (kernels/hc_x.cl hc_upmix), in place of the int8
// up GEMM's two passes and hc_gate_mean_quant (engine_flashnext.h hc_mix, ARC_HC_W8). Qwen4 only: Flash Next's low rank
// pads to 512, the kernel takes 256. The gates, HC x E floats a token, stay in registers: before, the first pass wrote
// them, the second read and wrote them and the mean read them. Bit for bit the separate launches', checked at each
// form's first use.
// ARC_HC_UPMIX=1 / 0, else the kind's default (gemm::GpuDefaults::hc_upmix); =8 / 16 / 32: on, with so many tokens a
// sub-group (else gemm::GpuDefaults::hc_upmix_tm when > 0).
static int hc_upmix_env() {
  static const int e = [] {
    const char* s = getenv("ARC_HC_UPMIX");
    if (!s) return -1;
    const int v = atoi(s);
    if (v == 0 || v == 1 || v == 8 || v == 16 || v == 32) return v;
    zlog::eprintf("inferzero: ARC_HC_UPMIX=%s not supported (0, 1, 8, 16 or 32): the default\n", s);
    return -1;
  }();
  return e;
}

// The plan: tokens a sub-group (0: the separate launches), the DPAS or DP4a form and the register file. Tokens: ocloc
// 26.40, every row type, scratch messages: DPAS 32 at 256 registers 0 (bmg-g21), DP4a 16 at 256 registers 0 (mtl-h,
// dg2-g10; 32 spills 103-217), 8 at 128 registers 0: Xe-LP's, which has no 256-register mode
struct HcUpmixPlan {
  int tm = 0;
  bool xmx = false, xmx8 = false, g256 = true, res = false;  // (res: -DHX_RES, ARC_HC_CNORM; xmx8: 8-lane DPAS)
  bool rows2d = false;  // (16-lane XMX: 8 rows in one 2D block read, -DHX_2D, ARC_HC_UPMIX_2D)
};
HcUpmixPlan plan_hc_upmix(const GpuWeight& up, int KP, int Mp) const {
  HcUpmixPlan p;
  const int env = hc_upmix_env();
  if (env == 0 || (env < 0 && !gemm_defaults().hc_upmix)) return p;
  // (the kernel takes one superblock a row and whole sub-groups of columns)
  if (KP != 256 || up.K != 256 || hp.n_embd % 256 || up.N != hp.hce() || Mp % 8) return p;
  // (the streams a power of two: the mean's int8 rows are made from mean * HC, which must be exact)
  if (hp.hc_n & (hp.hc_n - 1)) return p;
  // (Q8_0 rows in gemm.cl's layout, so only where the planner sends the product to that tile)
  if (up.type == GGML_Q8_0) {
    if (x16_ || up.gemm_qtype != GGML_Q8_0 || plan_dense(up, Mp, 0, false).route != gemm::Route::Tile) return p;
  } else if ((up.type != kHcQ8S && up.type != kHcQ6S && up.type != kHcQ4S) || !up.raw)
    return p;  // (Q4S: 2026-12-23, the Q4_K rows' exact form)
  p.xmx = gemm_on_xmx(GGML_Q8_0);
  // (ARC_HC_UPMIX_X8=1 / 0, else the kind's hc_upmix_x8: 8-lane DPAS, 128 registers, 0 spill on A770 driver 9261;
  //  =2 tests -DX8_EMU on an 8-lane GPU without XMX; guarded by cl_.sg8 so 16-lane GPUs skip it)
  static const int x8e = getenv("ARC_HC_UPMIX_X8") ? std::clamp(atoi(getenv("ARC_HC_UPMIX_X8")), 0, 2) : -1;
  const bool want_x8 = x8e >= 0 ? x8e > 0 : gemm_defaults().hc_upmix_x8;
  p.xmx8 = !hc_upmix_x8_failed_ && want_x8 && !p.xmx && cl_.sg8 && (cl_.xmx || (x8e == 2 && !cl_.xmx));
  const bool q_row = up.type == kHcQ8S || up.type == kHcQ6S || up.type == kHcQ4S;
  const bool xelp = zrt::grf_xe_lp();
  const int def_tm = gemm_defaults().hc_upmix_tm;
  // (ARC_HC_UPMIX_2D=1 / 0, else the kind's hc_upmix_2d: 8 tokens in one pass, 16 in the precise mode's two, both at
  //  128 registers with 0 spill, 8 sub-groups along y)
  static const int e2d = getenv("ARC_HC_UPMIX_2D") ? (atoi(getenv("ARC_HC_UPMIX_2D")) != 0 ? 1 : 0) : -1;
  p.rows2d = !hc_upmix_2d_failed_ && p.xmx && (e2d >= 0 ? e2d == 1 : gemm_defaults().hc_upmix_2d);
  int tm = env > 1    ? env
           : p.rows2d ? (q2mm_ ? 16 : 8)
           : p.xmx    ? 32
           : p.xmx8   ? (q_row && !q2mm_ ? 8 : 16)
           : def_tm > 0 ? def_tm : xelp ? 8 : 16;
  while (tm > 8 && Mp % tm) tm /= 2;
  p.tm = tm;
  p.g256 = !xelp && (p.xmx8 ? (!cl_.xmx || tm > 16 || (tm > 8 && q_row && !q2mm_))
                       : p.rows2d ? tm > 16 || (tm > 8 && !q2mm_)
                                  : tm > 8);
  return p;
}

// each form's first-use check: 1 the same bits, -1 it differed or did not build (the separate launches kept)
std::unordered_map<int, int> hc_upmix_state_;
// set if the 8-lane XMX form fails to build or differs on first use: keep the fused DP4a form instead
bool hc_upmix_x8_failed_ = false;
// the same for the 2D reads: the 16 single reads a tile kept
bool hc_upmix_2d_failed_ = false;
int hc_upmix_key(const GpuWeight& up, const HcUpmixPlan& p, bool res) const {
  return (up.type == kHcQ6S ? 8192 : 0) + (p.rows2d ? 4096 : 0) + (p.xmx8 ? 2048 : 0) +
         (up.type == kHcQ4S ? 1024 : 0) + (res ? 256 : 0) + p.tm * 4 +
         (up.type == kHcQ8S || up.type == kHcQ6S ? 2 : 0) + (p.xmx ? 1 : 0);
}

// ARC_HC_UPMIX_SEQ=1 / 0, else the kind's (gemm::GpuDefaults::hc_upmix_seq) with one int8 pass, off with two: the
// products added one by one (-DHX_SEQ, the 8-lane form on Q8S / Q6S rows), so fewer registers are held at a time. The
// same values in the same order
bool hc_upmix_seq() const {
  static const int e = getenv("ARC_HC_UPMIX_SEQ") ? atoi(getenv("ARC_HC_UPMIX_SEQ")) : -1;
  return e >= 0 ? e != 0 : gemm_defaults().hc_upmix_seq && !q2mm_;
}

cl_kernel hc_upmix_kernel(const GpuWeight& up, const HcUpmixPlan& p) {
  const bool q6s = up.type == kHcQ6S, q8s = up.type == kHcQ8S || q6s, q4s = up.type == kHcQ4S;
  const std::string grf = p.g256 ? "-cl-intel-256-GRF-per-thread " : "";
  const std::string defs = grf + "-DHX_TM=" + std::to_string(p.tm) +
                           (p.xmx ? " -DHX_XMX" : "") + (p.rows2d ? " -DHX_2D" : "") +
                           (p.xmx8 ? (cl_.xmx ? " -DHX_XMX8" : " -DHX_XMX8 -DX8_EMU") : "") +
                           (q6s ? " -DHX_Q6S" : q8s ? " -DHX_Q8S" : "") + (q4s ? " -DHX_Q4S" : "") +
                           ((q8s || q4s) && q2mm_ ? " -DHX_CHAIN" : "") +
                           (p.res ? " -DHX_RES" : "") + (p.xmx8 && q8s && hc_upmix_seq() ? " -DHX_SEQ" : "");
  struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
  cl_.soft_fail = true;
  try {
    return kernel("hcx", defs, "hc_upmix");
  } catch (const std::exception& e) {
    zlog::eprintf("inferzero: hc_upmix%s does not build (%s): %s (please report)\n",
                  p.xmx8 ? " (8-lane XMX)" : p.rows2d ? " (2D reads)" : "", e.what(),
                  p.xmx8     ? "the DP4a form kept"
                  : p.rows2d ? "the single reads kept"
                             : "the mixers' separate launches kept");
    return nullptr;
  }
}

// hco_ [Mp][E] = the gated mean of hc_xn_ under the up projection of the two int8 passes a0 / s0 (the values) and a1 /
// s1 (their residual's); p.res: of the streams x_ times rinv [HC][Mp] and the norm's weights nw, hc_xn_ not read
void hc_upmix(cl_kernel k, const GpuWeight& up, const HcUpmixPlan& p, int Mp, cl_mem a0, cl_mem s0, cl_mem a1,
              cl_mem s1, cl_mem nw, cl_mem rinv) {
  const GemmRouteScope rs(*this, gemm::Route::Tile);
  const int E = hp.n_embd, HC = hp.hc_n, W = up.N;
  cl_mem wq = up.raw, wh = up.raw;
  if (up.type == GGML_Q8_0) w8_form("hc_up", up, wq, wh);
  int e = E, hc = HC;
  set_args(k, 0, wq, wh, a0, s0, a1, s1, p.res ? x_ : hc_xn_, e, hc, hco_);
  if (p.res) set_args(k, 10, nw, rinv);
  const int rows = Mp / p.tm;
  int wgy = 1;
  while (wgy < (p.xmx8 || p.rows2d ? 8 : 4) && rows % (wgy * 2) == 0) wgy *= 2;
  size_t gws[2] = {(size_t)E, (size_t)rows}, lws[2] = {(size_t)(p.xmx8 ? 8 : 16), (size_t)wgy};
  const uint64_t act = 2ull * Mp * (256 + 4) + 4ull * Mp * W + 4ull * Mp * E;
  // (the activation-bytes budget counts the planned products: Q8_0 rows' up was one, hc_gemm_q8s never was)
  if (zrt::launch_stats && up.type == GGML_Q8_0) gemm::act_bytes_n.fetch_add(act, std::memory_order_relaxed);
  launch_bytes((uint64_t)W * (up.type == GGML_Q8_0 ? 288 : raw_sb_bytes(up.type)) + act, 4ull * Mp * W * 256,
               p.xmx || (p.xmx8 && cl_.xmx));
  run("hc_upmix", k, 2, gws, lws);
}

// A form's first use: after the fused launch and its int8 rows, the separate ones (run_old: the chunk goes on with
// their results), compared whole: the mean, and the int8 rows and scales of each pass (a residual a last bit apart
// showed in the logits and not in the mean, 2026-12-15).
template <class Old>
void hc_upmix_first_use(int key, int Mp, int act32, const Old& run_old) {
  const size_t E = (size_t)hp.n_embd, M = (size_t)Mp;
  auto results = [&] {
    std::vector<std::vector<uint8_t>> r;
    auto rd = [&](cl_mem b, size_t n) {
      r.emplace_back(n);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, b, CL_TRUE, 0, n, r.back().data(), 0, nullptr, nullptr));
    };
    rd(hco_, M * E * 4);
    for (int ps = 0; ps < (q2mm_ ? 2 : 1); ++ps) {
      rd(ps ? from(aq_, q2_aq_) : aq_, M * E);
      rd(ps ? from(asc_, q2_sc_) : asc_, M * (E / (act32 ? 32 : 256)) * 4);
      rd(ps ? from(absum_, q2_ab_) : absum_, M * (E / 16) * 2);
    }
    return r;
  };
  const auto a = results();
  run_old();
  const auto b = results();
  const bool same = a == b;
  hc_upmix_state_[key] = same ? 1 : -1;
  if (!same && (key & 2048)) hc_upmix_x8_failed_ = true;
  if (!same && (key & 4096)) hc_upmix_2d_failed_ = true;
  zlog::eprintf("inferzero: HC mixers' up projection and mean in one launch (ARC_HC_UPMIX, %d tokens, %s, %s rows"
                "%s%s): %s\n",
                key % 256 / 4, key & 2048 ? (cl_.xmx ? "8-lane XMX" : "8-lane XMX emulated") : key & 1 ? "XMX" : "DP4a",
                key & 8192 ? "Q6S" : key % 2048 >= 1024 ? "Q4S" : key & 2 ? "Q8S" : "Q8_0",
                key % 512 >= 256 ? ", from the streams" : "",
                key & 4096 ? ", 2D reads" : "",
                same ? "the separate launches' results bit for bit"
                     : (key & 2048) ? "DIFFERS: the DP4a form kept (please report)"
                     : (key & 4096) ? "DIFFERS: the single reads kept (please report)"
                                    : "DIFFERS: the separate launches kept (please report)");
}

// A prompt chunk's down projection of both int8 passes in one launch (kernels/hc_x.cl hc_down2), in place of the tile
// GEMM's two launches (the values, then their rounding residual accumulated). 16-lane XMX / DP4a reads each weight
// superblock once for both passes; 8-lane XMX runs pass 0 then pass 1 sequentially so active A stays in L2 and C
// frees pass-0 accumulators (0 B spill at 256 GRF). Used where the norm makes the residual's rows (hc_mix's nres) or
// q2mm_ lays out both, and only where the planner sends hc_down to the W8 tile. Bit for bit the two launches', checked
// at its first use.
// ARC_HC_DOWN2=1 / 0, else the kind's (gemm::GpuDefaults::hc_down2); =2 / =3 (tests): on a GPU without XMX, its
// 16-lane (-DTILE_EMU) / 8-lane (-DX8_EMU) XMX form emulated
static int hc_down2_env() {
  static const int e = getenv("ARC_HC_DOWN2") ? std::clamp(atoi(getenv("ARC_HC_DOWN2")), 0, 3) : -1;
  return e;
}
// 0: not here, 1 DP4a, 2 16-lane XMX, 3 16-lane XMX emulated, 4 8-lane XMX, 5 8-lane XMX emulated
int hc_down2_form(const GpuWeight& down, int Mp) const {
  const int env = hc_down2_env();
  if (env == 0 || (env < 0 && !gemm_defaults().hc_down2)) return 0;
  if (down.type != GGML_Q8_0 || down.gemm_qtype != GGML_Q8_0 || x16_ || down.K % 256 || down.N % 16 || Mp % 16)
    return 0;
  const gemm::Plan p = plan_dense(down, Mp, 0, false);
  // (a K past 8,192, Flash Next's, is summed in split-K pieces by the two launches, each piece added to C: other last
  //  bits than hc_down2's one sum, so its first-use check would refuse it on every start; 2026-12-29)
  if (p.route != gemm::Route::Tile || p.tile.splits > 1) return 0;
  if (env == 2 && !cl_.xmx) return 3;
  if (env == 3 && !cl_.xmx && cl_.sg8) return 5;
  if (gemm_on_xmx(GGML_Q8_0)) return 2;
  if (cl_.xmx && cl_.sg8) return 4;
  // (Alchemist's default is 8-lane XMX only: if ARC_NO_SG8=1 hides sg8, keep gemm.cl's two launches)
  return env > 0 || gemm_kind() != gemm::Kind::XeHPG ? 1 : 0;
}
// each form's first-use check: 1 the same bits, -1 it differed or did not build (the two launches kept)
std::unordered_map<int, int> hc_down2_state_;
cl_kernel hc_down2_kernel(int form) {
  // (registers, ocloc 26.40 / driver 9261: 16-lane XMX 0 spill at 128 (bmg); DP4a 303 at 128, 0 at 256 (mtl);
  //  8-lane XMX (form 4) 0 spill at 256 (A770, 2.03-2.13x vs gemm x2); emulated forms 256. Xe-LP has no 256 mode)
  const std::string grf = form != 2 && !zrt::grf_xe_lp() ? "-cl-intel-256-GRF-per-thread " : "";
  const std::string defs = grf + "-DHD_TM=16" +
                           (form == 2 || form == 3 ? " -DHD_XMX" : "") + (form == 3 ? " -DTILE_EMU" : "") +
                           (form >= 4 ? " -DHD_XMX8" : "") + (form == 5 ? " -DX8_EMU" : "");
  struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
  cl_.soft_fail = true;
  try {
    return kernel("hcx", defs, "hc_down2");
  } catch (const std::exception& e) {
    zlog::eprintf("inferzero: hc_down2 does not build (%s): hc_down's two launches kept (please report)\n", e.what());
    return nullptr;
  }
}
// C [Mp][ldc] = the down projection of the rows a0 / s0 plus that of a1 / s1, as two tile launches would leave it
void hc_down2(cl_kernel k, int form, const GpuWeight& down, int Mp, cl_mem a0, cl_mem s0, cl_mem a1, cl_mem s1,
              cl_mem C, int ldc) {
  const GemmRouteScope rs(*this, gemm::Route::Tile);
  cl_mem wq = down.raw, wh = down.raw;
  w8_form("hc_down", down, wq, wh);
  int m = Mp, kk = down.K, ld = ldc;
  set_args(k, 0, wq, wh, a0, s0, a1, s1, C, m, kk, ld);
  const int rows = Mp / 16;
  const size_t wy = form >= 4 && rows % 2 == 0 ? 2 : 1;
  size_t gws[2] = {(size_t)(form >= 4 ? down.N / 2 : down.N), (size_t)rows},
         lws[2] = {(size_t)(form >= 4 ? 8 : 16), wy};
  // (--prof: the weights once, both passes' rows and scales, C written)
  const uint64_t K = (uint64_t)down.K, N = (uint64_t)down.N;
  launch_bytes(N * (K + K / 256 * 32) + 2ull * Mp * (K + K / 256 * 4) + 4ull * Mp * N, 4ull * Mp * N * K, form >= 2);
  run("hc_down", k, 2, gws, lws);
}
// its first use: after the fused launch, the two launches (run_old: the chunk goes on with their result), compared
template <class Old>
void hc_down2_first_use(int form, int Mp, cl_mem C, int ldc, const Old& run_old) {
  const size_t n = (size_t)Mp * ldc * 4;
  std::vector<uint8_t> a(n), b(n);
  CL_CHECK(clEnqueueReadBuffer(cl_.queue, C, CL_TRUE, 0, n, a.data(), 0, nullptr, nullptr));
  run_old();
  CL_CHECK(clEnqueueReadBuffer(cl_.queue, C, CL_TRUE, 0, n, b.data(), 0, nullptr, nullptr));
  const bool same = a == b;
  hc_down2_state_[form] = same ? 1 : -1;
  static const char* const kNames[] = {"", "DP4a", "XMX", "XMX emulated", "8-lane XMX", "8-lane XMX emulated"};
  zlog::eprintf("inferzero: HC mixers' down projection, both passes in one launch (ARC_HC_DOWN2, %s): %s\n",
                kNames[form],
                same ? "the two launches' result bit for bit" : "DIFFERS: the two launches kept (please report)");
}
