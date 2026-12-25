// A part of class Engine (zero/engine.h), included inside the class body by zero/gemm/layer.h: the attention of the
// vision and audio encoders (docs/design-shared-gemm.md 3.3). Every row sees every key; q, k and v are f16 rows per
// head, q scaled by the model's factor; f32 sums and softmax. The caller describes it (gemm::VitAttnIn), plan_vit_attn
// picks the form, run_vit_attn runs it; before, each encoder launched vit_attn_rows itself. Its forms:
//   vit_attn_rows (ops_vit.cl): f32 fma, a query row a lane, every GPU; bit for bit as before
//   vit_attn_x (vit_x.cl): 8 query rows a sub-group, the scores and P . V as f16 DPAS, at the GPU's 16 or 8 lanes, over
//   k and v that vit_attn_pack first laid out in place for it. Not bit-identical: P is rounded to f16 and the sums run
//   in another order
// (Whisper has an engine of its own, zero/whisper_engine.h, and launches vit_attn_rows there)

// ARC_VIT_ATTN_XMX: 1 on, 0 off, unset the GPU kind's default (GpuDefaults::vit_attn_xmx) for the encoders it was
// measured with (enc); 2 the DPAS emulated, on any GPU (tests; ARC_VIT_XMX_LANES=8 its 8-lane form)
int vit_attn_xmx_mode(bool enc = false) const {
  static const int env = getenv("ARC_VIT_ATTN_XMX") ? atoi(getenv("ARC_VIT_ATTN_XMX")) : -1;
  return gemm::encoder_xmx_mode(env, vit_forms < 0 ? -1 : vit_forms >> 1 & 1, gemm_defaults().vit_attn_xmx, enc,
                                cl_.xmx);
}
gemm::Plan plan_vit_attn(const gemm::VitAttnIn& a) {
  gemm::Plan p;
  p.route = gemm::Route::VitAttn;
  p.shape = gemm::shape_of(a.n);
  p.why = "vit_attn_rows";
  if (vit_attn_xmx_mode(a.kind_xmx) && vit_attn_x_ok(a.hd)) p.why = "vit_attn_x", p.vit_attn = vit_attn_x_params(a.hd);
  return p;
}
// (128 registers hold it at 16 lanes without a spill, ocloc 26.40. Heads of 64 are 1.3-1.5x faster there than at 256 on
//  a B580 and a B60, not on a B50 (gemm::GpuDefaults::vit_attn_grf128); heads of 72 are faster at 256 on all three:
//  pp_kit vit, #121, #123, #124, 2026-12-16)
gemm::VitAttnParams vit_attn_x_params(int hd) const {
  gemm::VitAttnParams f;
  f.lanes = f16x_lanes();
  f.grf = f.lanes == 16 && hd == 64 && vit_attn_xmx_mode() != 2 && gemm_defaults().vit_attn_grf128 ? 128 : 256;
  return f;
}
void vit_attention(const char* name, const gemm::VitAttnIn& a) {
  const gemm::Plan p = plan_vit_attn(a);
  gemm_check_plan(gemm::OpKind::Attn, p, name, nullptr);
  const GemmRouteScope rs(*this, gemm::Route::VitAttn);
  run_vit_attn(name, a, p.vit_attn);
}
void run_vit_attn(const char* name, const gemm::VitAttnIn& a, const gemm::VitAttnParams& f) {
  int n = a.n, mp = a.Mp, nh = a.nh;
  const std::string hd = " -DHD=" + std::to_string(a.hd);
  cl_kernel k;
  if (f.lanes) {
    const bool emu = vit_attn_xmx_mode() == 2;
    const std::string o = std::string(f.grf == 256 ? "-cl-intel-256-GRF-per-thread" : "") +
                          (emu ? " -DTILE_EMU" : "") + " -DVX_PACKED -DVX_LANES=" + std::to_string(f.lanes) + hd;
    if (n >= 16) {  // (whole spans of 16 keys; the kernel reads the rows after them plain)
      cl_kernel kp = kernel("vitx", o, "vit_attn_pack");
      set_args(kp, 0, a.k, a.v, mp);
      size_t gp[2] = {(size_t)(n / 16) * f.lanes, (size_t)nh}, lp[2] = {(size_t)f.lanes, 1};
      run(name, kp, 2, gp, lp);
    }
    k = kernel("vitx", o, "vit_attn_x");
  } else {
    // (tiles of 4 keys, or of 8 where the encoder asks for them)
    k = kernel("ops", "-DVIT -cl-intel-256-GRF-per-thread" + hd + (a.keys == 8 ? " -DFT=8" : ""), "vit_attn_rows");
  }
  set_args(k, 0, a.q, a.k, a.v, n, mp, nh, a.out);
  // (32 query rows a work-group: vit_attn_rows a lane each, vit_attn_x 8 a sub-group)
  const size_t lw = f.lanes ? (size_t)4 * f.lanes : 32;
  size_t g[2] = {(size_t)(a.n + 31) / 32 * lw, (size_t)a.nh}, l[2] = {lw, 1};
  run(name, k, 2, g, l);
}
// vit_attn_x may run for heads of hd dims: its first-use check passed. The check, once a device and head size: random
// rows with soft and sharp scores against vit_attn_rows, the valid rows not a whole number of groups or key spans and
// NaNs after them
bool vit_attn_x_ok(int hd) {
  if (hd != 64 && hd != 72 && hd != 128) return false;
  static std::mutex mu;
  static std::map<std::string, bool> known;
  std::lock_guard<std::mutex> g(mu);
  const std::string key = cl_.device_id + "|" + std::to_string(f16x_lanes()) + "|" + std::to_string(hd);
  auto it = known.find(key);
  if (it == known.end()) it = known.emplace(key, vit_attn_x_check(hd)).first;
  return it->second;
}
bool vit_attn_x_check(int hd) {
  const int n = 85, Mp = 96, nh = 3;
  uint32_t seed = 70921;
  // (f16 values of both signs, 2^e to 2^(e + 3))
  const auto rnd = [&](int e) {
    seed = seed * 1664525u + 1013904223u;
    return (uint16_t)((seed >> 8 & 0x83FF) | (uint32_t)(15 + e + (seed >> 24) % 3) << 10);
  };
  const size_t rows = (size_t)nh * Mp * hd;
  std::vector<uint16_t> q(rows + 32), k(rows + 32), v(rows + 32);
  for (size_t i = 0; i < rows; ++i) {
    const int m = (int)(i / hd) % Mp;
    q[i] = rnd(m % 3 - 4), k[i] = rnd(-2), v[i] = rnd(-1);
    if (m >= n) q[i] = k[i] = v[i] = 0x7E00;
  }
  gemm::VitAttnIn a;
  a.n = n, a.Mp = Mp, a.nh = nh, a.hd = hd;
  const std::vector<float> out((size_t)Mp * nh * hd, 1.0f);
  return enc_x_check("the encoders' attention", "vit_attn_x", "vit_attn_rows", out, nh * hd, n, 0, 1,
                     [&](int, bool x, cl_mem o, const auto& mk) {
    if (!a.q) a.q = mk(q.data(), q.size() * 2), a.k = mk(k.data(), k.size() * 2), a.v = mk(v.data(), v.size() * 2);
    a.out = o;
    gemm::VitAttnParams f;
    if (x) f = vit_attn_x_params(hd);
    run_vit_attn("vit_attn_check", a, f);
  });
}
