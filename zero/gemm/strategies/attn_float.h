// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the float
// attention of the models whose KL needs more than the int8 one (Qwen3 dense, Nemotron-H, and
// Nanbeige4.3 with ARC_NB_FLOAT=1). A model file describes a
// layer (FloatAttnLayer) and calls float_attention between its q / k / v products and its output product; the form,
// build options and grids come from gemm::plan_float_attn (zero/gemm/float_attn.h).

struct FloatAttnLayer {
  gemm::FloatAttn a;               // its shape
  const char* prof = "attention";  // the attention launches' name in the profile
  float rope_base = 0.0f;          // (0: no RoPE)
  float q_scale = 1.0f;            // the scores' scale, on the query
  bool plain = false;              // q and k as projected: no norms, no positions (attn_prep_g -DPREP_PLAIN)
  bool qk_norm = true;             // (false: no norms, the positions kept: -DNO_QKNORM)
  bool rope_norm = false;          // RoPE on consecutive pairs (-DROPE_NORM), not on halves of a head
};

// big_'s rows [q | k | v] of the pass to o_'s rows: the norms, RoPE, the cache's rows and the attention. A batched
// pass: each sequence's rows with its slot's cache and position
void float_attention(const Layer& L, const FloatAttnLayer& d, int T) {
  if (batch_.empty()) {
    float_prep(L, d, 0, T, pos);
    if (!kv_only_) float_scores(L, d, 0, T, pos);
    return;
  }
  for (const BatchSeq& q : batch_) {
    point_to(q.slot);
    float_prep(L, d, q.row, q.n, q.pos);
    float_scores(L, d, q.row, q.n, q.pos);
  }
}

// rows r0 .. r0 + n of the pass, at position p0: q for the attention, K / V into the cache
void float_prep(const Layer& L, const FloatAttnLayer& d, int r0, int n, int p0) {
  // (the large register file: it spilled 8.8 KB per thread; ARC_GPREP_GRF=128: the default file)
  static const bool small = getenv("ARC_GPREP_GRF") && std::string(getenv("ARC_GPREP_GRF")) == "128";
  int nn = d.a.nh, nk = d.a.nkv, cap = d.a.cap, TT = n, pp = p0;
  const int hd = d.a.hd;
  int ld = (nn + 2 * nk) * hd;
  float eps = hp.eps, base = d.rope_base, qs = d.q_scale;
  cl_kernel k = kernel("ops", (small ? std::string() : std::string("-cl-intel-256-GRF-per-thread ")) + "-DHD=" +
                                  std::to_string(hd) + sb_opt(hd) + (d.a.kf16 ? " -DK_F16" : "") +
                                  (d.plain ? " -DPREP_PLAIN"
                                           : std::string(d.qk_norm ? "" : " -DNO_QKNORM") +
                                                 (d.rope_norm ? " -DROPE_NORM" : "")),
                       "attn_prep_g");
  // (weights or angles a layer has none of are not read: any buffer stands for them)
  const bool norms = !d.plain && d.qk_norm;
  const cl_mem qnw = norms ? L.q_norm : qsc_, knw = norms ? L.k_norm : qsc_;
  const cl_mem rt = d.plain || base <= 0.0f ? qsc_ : rope_table(hd, base, p0, n);
  set_args(k, 0, from(big_, (size_t)r0 * ld * 4), ld, nn, nk, qnw, knw, TT, pp, eps, base, qs, cap, rt,
           from(qf_, (size_t)r0 * nn * hd * 4), L.kc, L.vc);
  size_t gws[2] = {(size_t)(nn + nk) * 16, (size_t)n}, lws[2] = {16, 1};
  run("attn_prep", k, 2, gws, lws);
}

// ... and their attention over the cache, to o_
void float_scores(const Layer& L, const FloatAttnLayer& d, int r0, int n, int p0) {
  static const gemm::FloatAttnEnv env = gemm::float_attn_env_read();
  int nn = d.a.nh, nk = d.a.nkv, cap = d.a.cap, pp = p0, MM = n, w = d.a.window;
  const int hd = d.a.hd;
  const size_t row = (size_t)r0 * nn * hd;
  const gemm::FloatLaunch l = gemm::plan_float_attn(d.a, n, p0, env);
  cl_kernel k = kernel("ops", l.defs, l.form == gemm::FloatForm::Shared ? "attn_fa_gh" : "attn_fa_g");
  set_args(k, 0, from(qf_, row * 4), L.kc, L.vc, cap, nn, nk, pp, MM, from(o_, row * 4), w);
  if (l.form == gemm::FloatForm::Split) {
    if (!fa_part_) fa_part_ = buf((size_t)8 * hp.n_head * 64 * (hp.head_dim + 2) * 4);
    int ns = l.splits;
    set_args(k, 10, ns, fa_part_);
  }
  const int keys = p0 + n - gemm::float_key_lo(d.a, p0);
  launch_flops(attn_f_bytes(nk, hd, keys, n, nn), attn_ops(nn, hd, p0, n, w));
  run(d.prof, k, 3, l.gws, l.lws);
  if (l.form != gemm::FloatForm::Split) return;
  cl_kernel kc = kernel("ops", l.defs, "attn_fa_gc");
  set_args(kc, 0, fa_part_, nn, pp, MM, from(o_, row * 4), w);
  size_t g2[3] = {(size_t)hd, (size_t)nn, (size_t)n};
  run(d.prof, kc, 3, g2, nullptr);
}
