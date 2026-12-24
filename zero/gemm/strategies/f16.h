// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the f16 strategy of the
// shared GEMM layer (docs/design-shared-gemm.md 3.3 `f16_encoder`). The vision and audio encoders' products: the
// file's f16 weights, f32 input rows, f32 sums. The caller describes the product (gemm::F16In); plan_f16 picks the form
// and its values (gemm::F16Params); mm_f16 runs it. Before, each of the four encoders launched vit_gemm_f16 itself. Its
// forms:
//   vit_gemm_f16 (ops_vit.cl): 16 fma a step on the vector units, every GPU; bit for bit as before
//   vit_gemm_x (vit_x.cl): f16 DPAS with f32 sums on GPUs with XMX, at their 16 or 8 lanes. Not bit-identical

void linear_f16(const char* name, const gemm::F16In& a,
                const std::source_location from = std::source_location::current()) {
  if (!gemm_shared()) return run_f16(name, a);
  gemm::GemmOp op;
  op.op = gemm::OpKind::F16, op.name = name, op.route = gemm::Route::VitF16, op.f16 = &a, op.from = &from;
  gemm_run(op);
}
void run_f16(const char* name, const gemm::F16In& a) {
  const gemm::Plan p = plan_f16(a);
  gemm_check_plan(gemm::OpKind::F16, p, name, nullptr);  // (the layer on: its catalog entry, ARC_GEMM_PLAN's line)
  const GemmRouteScope rs(*this, gemm::Route::VitF16);
  mm_f16(name, a, p.f16);
}
// ARC_VIT_XMX: the encoders' f16 products on XMX. 1 on, 0 off, unset the GPU kind's default (GpuDefaults::vit_xmx)
// for the encoders it was measured with (enc); 2 the same kernel with its DPAS emulated, on any GPU (tests;
// ARC_VIT_XMX_LANES=8 its 8-lane form)
int vit_xmx_mode(bool enc = false) const {
  static const int env = getenv("ARC_VIT_XMX") ? atoi(getenv("ARC_VIT_XMX")) : -1;
  return gemm::encoder_xmx_mode(env, vit_forms < 0 ? -1 : vit_forms & 1, gemm_defaults().vit_xmx, enc, cl_.xmx);
}
// the form for this encoder's line in the log (E0)
std::string f16_path_name(bool enc = false) {
  return f16x_ok(enc) ? "f16 GEMMs on XMX" + std::string(vit_xmx_mode() == 2 ? " (DPAS emulated: tests)" : "")
                   : "f16 GEMMs (vit_gemm_f16, no XMX)";
}
gemm::Plan plan_f16(const gemm::F16In& a) {
  gemm::Plan p;
  p.route = gemm::Route::VitF16;
  p.shape = gemm::shape_of(a.n);
  gemm::F16Params& f = p.f16;
  if (a.K % 16 == 0 && a.N % 16 == 0 && !f16x_no_room_ && f16x_ok(a.kind_xmx)) {  // (any count of rows)
    f.lanes = f16x_lanes();
    f.rows = 64;
    p.why = "vit_gemm_x";
  } else {
    p.why = "vit_gemm_f16";
    f.rows = 16;
  }
  return p;
}
// An encoder's f16 weights on the GPU from its values. Every form reads the plain rows: laid out for vit_gemm_x's DPAS
// they were slower on a B60 (33.7 against 43.1 TFLOPS), an A770 (17.0 / 19.1) and a 140T (5.9 / 7.5), and 4 % faster on
// a B580 (33.2 / 32.0): pp_kit vit at 128 registers, 2026-12-16
cl_mem f16_weight(const std::vector<float>& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_fp16(v[i]);
  return buf(h.size() * 2, h.data());
}
void mm_f16(const char* name, const gemm::F16In& a, const gemm::F16Params& f) {
  int ld = a.lda, K = a.K, lc = a.ldc, co = a.c_off, ac = a.acc ? 1 : 0;
  const auto flops = [&](int rows, bool x) {  // (--prof: the rows and weights read once, the f32 outputs)
    launch_flops((uint64_t)a.N * K * 2 + (uint64_t)rows * (K * (x ? 2 : 4) + a.N * 4 * (1 + ac)),
                 2ull * rows * a.N * K, x);
  };
  if (!f.lanes || f16x_no_room_) {
    // (the sub-groups of a work-group, f.wgy row tiles, share the weight columns through L1)
    // (256 registers: at 128 it spills, 2.2x slower. 16 rows a sub-group: 8 was 36 % slower on the Qwen3 audio encoder)
    cl_kernel k = kernel("ops", "-DVIT -cl-intel-256-GRF-per-thread", "vit_gemm_f16");
    int mv = a.n;
    set_args(k, 0, a.A, ld, a.w, K, a.C, lc, co, ac, mv);
    const int tiles = a.M / 16;
    int wgy = f.wgy;
    while (tiles % wgy) wgy /= 2;
    size_t g[2] = {(size_t)a.N, (size_t)tiles}, lw[2] = {16, (size_t)wgy};
    flops(a.n, false);
    run(name, k, 2, g, lw);
    return;
  }
  // (1,024 rows at a time, so the f16 copy of the rows stays at a few MB whatever the picture)
  constexpr int kRows = 1024;
  const size_t need = (size_t)std::min(kRows, (a.n + f.rows - 1) / f.rows * f.rows) * K * 2;
  if (!f16x_rs_) f16x_rs_ = buf((size_t)kRows * 4);
  if (need > f16x_cap_) {
    if (f16x_p_) {
      clFinish(cl_.queue);  // (its last launch may still read it)
      free_buf(f16x_p_);
      f16x_cap_ = 0;
    }
    try {
      f16x_p_ = buf(need);
    } catch (const zrt::GpuWaitError&) {
      throw;
    } catch (const std::exception& e) {  // (a full card: the form that needs no copy, for this and the later products)
      f16x_no_room_ = true;
      LOG_WRN("inferzero: no room for the XMX products' %.1f MiB (%s): the encoder runs vit_gemm_f16\n",
              need / 1048576.0, e.what());
      return mm_f16(name, a, gemm::F16Params());  // (its own tiles of 16 rows)
    }
    f16x_cap_ = need;
  }
  cl_kernel kp = f16x_kernel("vit_pack_x", f), kx = f16x_kernel("vit_gemm_x", f);
  for (int r0 = 0; r0 < a.n; r0 += kRows) {
    int mv = std::min(kRows, a.n - r0);
    const int tiles = (mv + f.rows - 1) / f.rows;
    set_args(kp, 0, from(a.A, (size_t)r0 * ld * 4), ld, K, mv, f16x_p_, f16x_rs_);
    size_t gp[2] = {128, (size_t)tiles * f.rows / 8}, lp[2] = {128, 1};
    run(name, kp, 2, gp, lp);
    set_args(kx, 0, f16x_p_, f16x_rs_, a.w, K, from(a.C, (size_t)r0 * lc * 4), lc, co, ac, mv);
    int wgy = f.wgy;
    while (tiles % wgy) wgy /= 2;
    size_t g[2] = {(size_t)a.N, (size_t)tiles}, lw[2] = {16, (size_t)wgy};
    flops(mv, true);
    run(name, kx, 2, g, lw);
  }
}
cl_mem f16x_p_ = nullptr, f16x_rs_ = nullptr;  // (vit_pack_x's rows in f16 and their scales)
size_t f16x_cap_ = 0;
bool f16x_no_room_ = false;  // (f16x_p_ could not be allocated)
int f16x_lanes() const {
  static const int env = getenv("ARC_VIT_XMX_LANES") ? atoi(getenv("ARC_VIT_XMX_LANES")) : 0;
  const bool emu = vit_xmx_mode() == 2 || vit_attn_xmx_mode() == 2;
  return emu && (env == 8 || env == 16) ? env : cl_.xmx && cl_.sg8 ? 8 : 16;
}
cl_kernel f16x_kernel(const char* name, const gemm::F16Params& f) {
  // (64 rows fit 128 registers on every XMX kind without a spill: ocloc 26.40; the emulation takes 256)
  const bool emu = vit_xmx_mode() == 2;
  return kernel("vitx", std::string(emu ? "-cl-intel-256-GRF-per-thread -DTILE_EMU " : "") + "-DVX_LANES=" +
                            std::to_string(f.lanes) + " -DVX_TM=" + std::to_string(f.rows), name);
}
// vit_gemm_x may run here: wanted, and its first-use check passed. The check, once a device: a product of random rows
// and weights against vit_gemm_f16, stored and added, with rows of very different sizes, one of zeros and some past the
// valid ones
bool f16x_ok(bool enc = false) {
  if (!vit_xmx_mode(enc)) return false;
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  const std::string key = cl_.device_id + "|" + std::to_string(f16x_lanes());
  auto it = known.find(key);
  if (it == known.end()) {
    const bool ok = f16x_check();
    if (f16x_no_room_) return false;  // (vit_gemm_f16 ran in its place: nothing checked, nothing to remember)
    it = known.emplace(key, ok).first;
  }
  return it->second;
}
bool f16x_check() {
  const int K = 1152, N = 48, n = 75, M = 80, ldc = 64, off = 16;
  uint32_t seed = 90121;
  const auto rnd = [&] { return (float)((seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f; };
  std::vector<float> A((size_t)M * K), C((size_t)M * ldc);
  std::vector<uint16_t> W((size_t)N * K);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) A[(size_t)m * K + k] = m == 7 ? 0.0f : rnd() * std::ldexp(1.0f, m % 40 - 20);
  for (auto& v : W) {  // (f16 values of both signs from 2^-6 to 2^-3)
    rnd();
    v = (uint16_t)((seed >> 8 & 0x83FF) | (9 + (seed >> 24) % 3) << 10);
  }
  for (int m = 0; m < M; ++m)
    for (int c = 0; c < ldc; ++c) C[(size_t)m * ldc + c] = m == 7 ? 1.0f : std::ldexp(rnd(), m % 40 - 20);
  gemm::F16In a;
  a.lda = K, a.K = K, a.N = N, a.ldc = ldc, a.c_off = off, a.M = M, a.n = n;
  return enc_x_check("the encoders' f16 products", "vit_gemm_x", "vit_gemm_f16", C, ldc, n, off, 2,
                     [&](int round, bool x, cl_mem out, const auto& mk) {
    if (!a.A) {
      a.A = mk(A.data(), A.size() * 4), a.w = mk(W.data(), W.size() * 2);
    }
    a.C = out, a.acc = round == 1;
    gemm::F16Params f;
    if (x) f.lanes = f16x_lanes(), f.rows = 64;
    mm_f16("vit_gemm_check", a, f);
  });
}
// The first-use check of an encoder's (or f32.h's) XMX kernel (kern) against the one it replaces (base):
// launch(round, x, out, mk)
// runs either (x: kern) into out, which starts as C ([rows][ldc]); mk makes a buffer freed with the check. Each of the
// first n rows may differ by 0.5 % of its size from column off on; everything else must hold the same bits. One log
// line either way; false: keep base
template <class Fn>
bool enc_x_check(const char* what, const char* kern, const char* base, const std::vector<float>& C, int ldc, int n,
                 int off, int rounds, Fn&& launch) {
  zrt::LaunchReal real_;  // (run for real under runz --spill-dry: the check comes at the kernel's first use)
  std::vector<cl_mem> bufs;
  const auto mk = [&](const void* p, size_t bytes) { bufs.push_back(buf(bytes, p)); return bufs.back(); };
  struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
  cl_.soft_fail = true;
  const int M = (int)(C.size() / ldc);
  std::vector<float> out[2];
  double worst = 0;
  std::string err;
  try {
    for (int round = 0; round < rounds; ++round) {
      for (int x = 0; x < 2; ++x) {
        const cl_mem o = mk(C.data(), C.size() * 4);
        launch(round, x == 1, o, mk);
        out[x].resize(C.size());
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, o, CL_TRUE, 0, C.size() * 4, out[x].data(), 0, nullptr, nullptr));
      }
      for (int m = 0; m < M; ++m) {
        double ss = 0, d = 0;
        for (int c = 0; c < ldc; ++c) {
          const float a = out[0][(size_t)m * ldc + c], b = out[1][(size_t)m * ldc + c];
          if (m >= n || c < off) {
            if (a != b) d = INFINITY;
            continue;
          }
          ss += (double)a * a;
          d = std::isfinite(b) ? std::max(d, std::fabs((double)a - b)) : INFINITY;
        }
        if (d > 0) worst = std::max(worst, ss > 0 ? d / std::sqrt(ss / (ldc - off)) : INFINITY);
      }
    }
  } catch (const zrt::GpuWaitError&) {
    for (cl_mem& m : bufs) free_buf(m);
    throw;
  } catch (const std::exception& e) {
    err = e.what();
  }
  for (cl_mem& m : bufs) free_buf(m);
  const bool ok = err.empty() && worst < 5e-3;
  if (ok)
    LOG_INF("inferzero: %s on XMX (%s, %d lanes): within %.1e of a row's size of %s\n", what, kern,
            cl_.sg8 ? 8 : 16, worst, base);
  else
    zlog::eprintf("inferzero: %s on XMX (%s) %s: %s kept (please report)\n", what, kern,
                  err.empty() ? ("differ by " + std::to_string(worst) + " of a row's size").c_str()
                              : ("do not run (" + err + ")").c_str(), base);
  return ok;
}
