// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the f32 / BF16 strategy
// of the shared GEMM layer (docs/design-shared-gemm.md 3.3 `f32_small`; docs/design-qwen4.md section 2 item 2).
// The exact rows a model keeps in f32 or BF16, on f32 input rows, with f32 sums: Qwen4's and Flash Next's HC mixers
// (ARC_HC_F32, BF16 mixer rows), their PLE key and value in precise mode, their f32 router and DeltaNet's alpha / beta
// (fn_ab32). The caller describes the product (gemm::F32In); plan_f32 picks the form and its values (gemm::F32Params)
// with the rules the callers had; mm_f32 runs them. Before (Phase 1) each caller ran its own code inside linear_f32's
// body; the kernels, options, grids and launch names are the same, so the results are bit for bit as before.
// The other f32 products (Inkling's controllers, DSpark's) still pass their code as a body.

// One f32 / BF16 product: planned and run here with the layer off and on alike (as matmul1 runs a dense matrix); with
// the layer on it goes through gemm_run, which notes its route. name: the profile's row of the gemv_bf16 form (the
// tiles' row is hc_gemm_f32, as before)
void linear_f32(const char* name, const gemm::F32In& a, const std::source_location from = std::source_location::current()) {
  if (!gemm_shared()) return run_f32(name, a);
  gemm::GemmOp op;
  op.op = gemm::OpKind::F32, op.name = name, op.route = gemm::Route::F32, op.f32 = &a, op.from = &from;
  gemm_run(op);
}
void run_f32(const char* name, const gemm::F32In& a) {
  const gemm::Plan p = plan_f32(a, name);
  gemm_check_plan(gemm::OpKind::F32, p, name, nullptr);  // (the layer on: its catalog entry, ARC_GEMM_PLAN's line)
  if (zrt::launch_stats)  // (the activation-bytes budget, gemm_op.h act_bytes_f32)
    gemm::act_bytes_n.fetch_add(gemm::act_bytes_f32(p, (uint64_t)a.K, (uint64_t)a.N, (uint64_t)a.T, (uint64_t)a.Mp),
                                std::memory_order_relaxed);
  const GemmRouteScope rs(*this, gemm::Route::F32);
  mm_f32(name, a, p.f32);
}
// The form: hc_gemm_f32's tiles from the caller's tiles_from rows, else gemv_bf16 at 1 x 1 rows and tokens a sub-group
// up to 8 rows (one token: enough sub-groups to keep the reads going; 4 rows gave a router only 68), 4 x 4 beyond (a
// router's 4K prompt 744 -> 229 ms). The PLE block's rows up to 8 through gemv_bf16 (one read of the rows for all;
// hc_gemm_f32's 16-row tiles made a generated token ~5 % slower on the laptop), the tiles beyond
gemm::Plan plan_f32(const gemm::F32In& a, const char* name = nullptr) {
  gemm::Plan p;
  p.route = gemm::Route::F32;
  p.shape = gemm::shape_of(a.T);
  gemm::F32Params& f = p.f32;
  if (a.T > 8 && !a.lo_in && a.K % 16 == 0 && (a.wtype == GGML_F32 || a.wtype == GGML_BF16) && f32x_ok()) {
    f.form = 2, f.lanes = f32x_lanes(), f.tm = f32x_tm();
    p.why = "gemm_f32_x";
  } else if (a.T >= a.tiles_from) {
    f.form = 1;
    p.why = "hc_gemm_f32 tiles";
    // (rows a work-group, HCF_ROWS: each output is one work-item's sum in the same order at any value, so more rows
    //  only read the weights fewer times (a 2,048-row chunk at 16: 128 times); ARC_HCF_ROWS=16 / 32. Not 64: its rows,
    //  64 x 256 floats, are the whole 64 KiB of local memory (self audit 2026-11-19))
    static const int hcf_rows = [] {
      const int v = getenv("ARC_HCF_ROWS") ? atoi(getenv("ARC_HCF_ROWS")) : 16;
      return v == 32 ? v : 16;
    }();
    // (ARC_HCF_NB=n: output columns a work-item, 1 / 2 / 4, ops_flashnext.cl hc_gemm_f32: each input read once from
    //  local memory for all n; the same sums in the same order, bit-identical at any n)
    static const int hcf_nb = [] {
      const int v = getenv("ARC_HCF_NB") ? atoi(getenv("ARC_HCF_NB")) : 1;
      return v == 2 || v == 4 ? v : 1;
    }();
    f.rows = hcf_rows;
    f.nb = hcf_nb;
  } else {
    f.form = 0;
    p.why = "gemv_bf16";
    f.rt = f.tt = a.T > 8 ? 4 : 1;
    // (ARC_F32_SWAP=1: the router's one-row one-token form from 3 rows with token and row axes swapped, the same sums
    //  bit for bit. Off by default. The one-token routing epilogue and 1-2 rows keep the grid below)
    static const int swap_on = getenv("ARC_F32_SWAP") ? atoi(getenv("ARC_F32_SWAP")) : 0;
    if (swap_on != 0 && swap_on != 1) {
      static std::once_flag bad;
      std::call_once(bad, [] { zlog::eprintf("inferzero: ARC_F32_SWAP=%d ignored (0 or 1)\n", swap_on); });
    }
    f.swap = swap_on == 1 && f.rt == 1 && f.tt == 1 && a.T >= 3 && name && !std::strcmp(name, "gemm_router");
    if (f.swap) {
      static std::once_flag said;
      std::call_once(said, [] {
        zlog::eprintf("inferzero: ARC_F32_SWAP=1: gemm_router uses the swapped grid (T, 16 * N) from 3 rows\n");
      });
    }
  }
  return p;
}
void mm_f32(const char* name, const gemm::F32In& a, const gemm::F32Params& f) {
  if (f.form == 2) return mm_f32_x(name, a, f);
  if (f.form == 1) return hc_gemm_f32(a.in, a.ld_in, a.K, a.lo_in, a.w, a.wtype, a.N, a.C, a.ldc, a.Mp, f.rows, f.nb);
  if (a.ld_in != a.K || a.lo_in)
    throw std::logic_error(std::string("gemv_bf16 ") + name + ": an input stride other than K, or silu inputs");
  // (the experts' routing in the epilogue, gemv.h MRouteEpi)
  const bool mr = mroute_.armed && f.rt == 1 && f.tt == 1 && a.T == 1;
  const bool swap = f.swap && !mr && f.rt == 1 && f.tt == 1;
  cl_kernel k = kernel("ops", "-DRT=" + std::to_string(f.rt) + " -DTT=" + std::to_string(f.tt) +
                                  (a.wtype == GGML_F32 ? " -DW_F32" : "") + (swap ? " -DGEMV_SWAP" : "") +
                                  (mr ? " -DMROUTE" + mroute_.defs : std::string()),
                       "gemv_bf16");
  int K = a.K, N = a.N, nt = a.T, ld = a.ldc;
  set_args(k, 0, a.in, K, a.w, N, nt, a.C, ld);
  if (mr) mroute_args(k, 7);
  if (swap) {
    size_t gws[2] = {(size_t)a.T, (size_t)16 * ((N + f.rt - 1) / f.rt)}, lws[2] = {1, 16};
    run(name, k, 2, gws, lws);
  } else {
    size_t gws[2] = {(size_t)16 * ((N + f.rt - 1) / f.rt), (size_t)(a.T + f.tt - 1) / f.tt}, lws[2] = {16, 1};
    run(name, k, 2, gws, lws);
  }
}
// C [Mp][ldc] = in [Mp][ld_in] (K columns; lo_in: silu(in / hc_n) of the first hc_lr, zeros past them) times the exact
// rows w [N][K] (BF16 or f32), f32 sums: the mixers' f32 GEMMs, and the PLE block's in precise mode. (Moved from
// zero/engine_flashnext.h; its rows a work-group and columns a work-item now come from the plan)
void hc_gemm_f32(cl_mem in, int ld_in, int K, int lo_in, cl_mem w, int wtype, int N, cl_mem C, int ldc, int Mp, int hcf_rows,
                 int hcf_nb) {
  // (ocloc, BF16 rows, 16 rows a group: mtl spills at NB 2 (450 scratch messages) and 4 (1,515), at 256 registers
  //  at NB 4 (411); bmg-g31 none at NB 2, none at NB 4 with 256 registers, the loop 1,102 / 1,772 / 3,030
  //  instructions for 1 / 2 / 4 columns. So NB 4 is built with 256 registers; the laptop's iGPU is slower at 2 and
  //  4 (spills): opt-in until a B-series card measures it)
  const std::string wdefs = hc_wdefs(wtype);  // (F32 / BF16 / Q8S / Q4S / Q8_0 rows: hc_weight_defs)
  cl_kernel k = kernel("ops", wdefs + " -DHCF_ROWS=" + std::to_string(hcf_rows) +
                                  (hcf_nb > 1 ? " -DHCF_NB=" + std::to_string(hcf_nb) : std::string()) +
                                  (hcf_nb == 4 ? " -cl-intel-256-GRF-per-thread" : ""),
                       "hc_gemm_f32");
  int ldi = ld_in, kk = K, li = lo_in, lr = hp.hc_lr, hc = hp.hc_n, nn = N, lc = ldc, mm = Mp;
  set_args(k, 0, in, ldi, kk, li, lr, hc, w, nn, C, lc, mm);
  const size_t nwi = (size_t)(N + hcf_nb - 1) / hcf_nb;  // (work-items: hcf_nb columns each)
  size_t gws[2] = {(size_t)256 * ((nwi + 255) / 256), (size_t)(Mp + hcf_rows - 1) / hcf_rows}, lws[2] = {256, 1};
  // (--prof: the weight rows read once, the input rows and the f32 outputs; 2 x Mp x N x K floating-point operations)
  launch_flops((uint64_t)N * K * raw_sb_bytes((uint32_t)wtype) / 256 + (uint64_t)Mp * K * 4 + (uint64_t)Mp * N * 4,
               2ull * Mp * N * K);
  run("hc_gemm_f32", k, 2, gws, lws);
}
// The prompt chunk's f32 products on XMX (kernels/f32_x.cl): each f32 value as two BF16 halves through DPAS, f32 sums.
// Not bit for bit: a sum differs from gemv_bf16's by about its own rounding. ARC_F32_XMX=1 on (16 or 8 lanes, the
// GPU's), unset the kind's default (GpuDefaults::f32_xmx); =2 / =3 emulated at 16 / 8 lanes, on any GPU (tests).
// ARC_F32_XMX_TM: tokens a sub-group, 8 / 16 / 32 / 64; unset 16 at 16 lanes, 8 at 8 (the fastest on a B580, an A770)
int f32x_mode() const {
  static const int env = getenv("ARC_F32_XMX") ? atoi(getenv("ARC_F32_XMX")) : -1;
  if (env >= 0) return env;
  return gemm_defaults().f32_xmx && cl_.xmx ? 1 : 0;
}
int f32x_lanes() const { return f32x_mode() == 3 || (f32x_mode() == 1 && cl_.sg8) ? 8 : 16; }
int f32x_tm() const {
  static const int v = getenv("ARC_F32_XMX_TM") ? atoi(getenv("ARC_F32_XMX_TM")) : 0;
  return v == 8 || v == 16 || v == 32 || v == 64 ? v : f32x_lanes() == 8 ? 8 : 16;
}
void mm_f32_x(const char* name, const gemm::F32In& a, const gemm::F32Params& f) {
  const bool emu = f32x_mode() >= 2;
  cl_kernel k = kernel("f32x", std::string(emu ? "-cl-intel-256-GRF-per-thread -DBF_EMU " : "") + "-DLN=" +
                                   std::to_string(f.lanes) + " -DTM=" + std::to_string(f.tm) +
                                   (a.wtype == GGML_F32 ? " -DW_F32" : ""), "gemm_f32_x");
  int ldx = a.ld_in, K = a.K, N = a.N, T = a.T, ldo = a.ldc;
  set_args(k, 0, a.in, ldx, K, a.w, N, T, a.C, ldo);
  size_t g[2] = {(size_t)(N + f.lanes - 1) / f.lanes * f.lanes, (size_t)(T + f.tm - 1) / f.tm};
  size_t l[2] = {(size_t)f.lanes, 1};
  launch_flops((uint64_t)N * K * (a.wtype == GGML_F32 ? 4 : 2) + (uint64_t)T * (K + N) * 4, 2ull * T * N * K, true);
  run(name, k, 2, g, l);
}
// gemm_f32_x may run here: wanted, and its first-use check against gemv_bf16 passed (once a device)
bool f32x_ok() {
  if (!f32x_mode() || (f32x_mode() == 1 && !cl_.xmx)) return false;
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  const std::string key = cl_.device_id + "|" + std::to_string(f32x_lanes());
  auto it = known.find(key);
  if (it == known.end()) it = known.emplace(key, f32x_check()).first;
  return it->second;
}
// Random rows of very different sizes, one of zeros, a chunk that ends inside a tile, a count of columns off the lanes;
// f32 rows, then BF16's
bool f32x_check() {
  const int K = 512, N = 41, n = 75, M = 80, ldc = 48;
  uint32_t seed = 71993;
  const auto rnd = [&] { return (float)((seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f; };
  std::vector<float> A((size_t)M * K), W((size_t)N * K);
  std::vector<uint16_t> B((size_t)N * K);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) A[(size_t)m * K + k] = m == 7 ? 0.0f : rnd() * std::ldexp(1.0f, m % 40 - 20);
  for (size_t i = 0; i < W.size(); ++i) {
    W[i] = rnd() * 0.125f;
    uint32_t u;
    memcpy(&u, &W[i], 4);
    B[i] = (uint16_t)(u >> 16);
  }
  const std::vector<float> C((size_t)M * ldc, 1.0f);
  gemm::F32In a;
  a.ld_in = K, a.K = K, a.N = N, a.ldc = ldc, a.T = n, a.Mp = M;
  cl_mem wf = nullptr, wb = nullptr;
  return enc_x_check("the prompt's f32 products", "gemm_f32_x", "gemv_bf16", C, ldc, n, 0, 2,
                     [&](int round, bool x, cl_mem out, const auto& mk) {
    if (!a.in) a.in = mk(A.data(), A.size() * 4), wf = mk(W.data(), W.size() * 4), wb = mk(B.data(), B.size() * 2);
    a.w = round ? wb : wf, a.wtype = round ? GGML_BF16 : GGML_F32, a.C = out;
    gemm::F32Params f;
    f.rt = f.tt = 4;
    if (x) f.form = 2, f.lanes = f32x_lanes(), f.tm = f32x_tm();
    mm_f32("gemm_f32_check", a, f);
  });
}
