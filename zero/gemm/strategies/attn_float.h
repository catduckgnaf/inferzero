// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the float
// attention of the models whose KL needs more than the int8 one (Gemma 4, Qwen3 dense, Nemotron-H, and Nanbeige4.3
// with ARC_NB_FLOAT=1). A model file describes a layer (FloatAttnLayer) and calls float_attention between its
// q / k / v products and its output product; the form, build options and grids come from gemm::plan_float_attn
// (zero/gemm/float_attn.h).

struct FloatAttnLayer {
  gemm::FloatAttn a;               // its shape
  const char* prof = "attention";  // the attention launches' name in the profile
  int v_mode = 1;                  // V: 0 the K projection RMS-normed, 1 the V projection RMS-normed, 2 it as it is
  float rope_base = 0.0f;          // (0: no RoPE)
  int rope_tab = 1;                // which of rope_tab_ holds its angles: one for each base and head size
  cl_mem rope_ff = nullptr;        // frequency factors
  float q_scale = 1.0f;            // the scores' scale, on the query
  bool plain = false;              // q and k as projected: no norms, no positions (attn_prep_g -DPREP_PLAIN)
  bool qk_norm = true;             // (false: no norms, the positions kept: -DNO_QKNORM)
  bool rope_norm = false;          // RoPE on consecutive pairs (-DROPE_NORM), not on halves of a head
  bool writes_kv = true;           // (false: it reads another layer's K / V)
  bool i8 = false;                 // keeps an int8 K / V copy as well
  bool i8_prompt = false;          // prompt chunks through attn_ps on that copy (E2B / E4B's global layers)
};

// big_'s rows [q | k | v] of the pass to o_'s rows: the norms, RoPE, the cache's rows and the attention. A batched
// pass: each sequence's rows with its slot's cache and position
void float_attention(const Layer& L, const FloatAttnLayer& d, int T) {
  if (batch_.empty()) {
    float_prep(L, d, 0, T, pos);
    float_scores(L, d, 0, T, pos);
    if (hp.swa_rings) written_hi_ = std::max(written_hi_, pos + T);
    return;
  }
  for (const BatchSeq& q : batch_) {
    point_to(q.slot);
    float_prep(L, d, q.row, q.n, q.pos);
    float_scores(L, d, q.row, q.n, q.pos);
    int& hi = slot_host_[q.slot].written_hi;  // (the slots are parked: rewind() reads it once the slot is bound)
    if (hp.swa_rings) hi = std::max(hi, q.pos + q.n);
  }
}

// rows r0 .. r0 + n of the pass, at position p0: q for the attention, K / V into the cache
void float_prep(const Layer& L, const FloatAttnLayer& d, int r0, int n, int p0) {
  // (the large register file: it spilled 8.8 KB per thread; E4B 8K prompt 676 -> 685 tok/s, decode 20.4 -> 20.7;
  //  ARC_GPREP_GRF=128: the default file)
  static const bool small = getenv("ARC_GPREP_GRF") && std::string(getenv("ARC_GPREP_GRF")) == "128";
  int nn = d.a.nh, nk = d.a.nkv, hd = d.a.hd, cap = d.a.cap, ld = (nn + 2 * nk) * hd, TT = n, pp = p0;
  int hv = d.v_mode, uff = d.rope_ff ? 1 : 0, rows = d.i8 ? 1 : 3;  // (rows: bit 0 the float rows, bit 1 no int8 copy)
  float eps = hp.eps, base = d.rope_base, qs = d.q_scale;
  cl_kernel k = kernel("ops", (small ? std::string() : std::string("-cl-intel-256-GRF-per-thread ")) + "-DHD=" +
                                  std::to_string(hd) + sb_opt(hd) + " -DRT_TABLE" + (d.a.kf16 ? " -DK_F16" : "") +
                                  (d.plain ? " -DPREP_PLAIN"
                                           : std::string(d.qk_norm ? "" : " -DNO_QKNORM") +
                                                 (d.rope_norm ? " -DROPE_NORM" : "")),
                       "attn_prep_g");
  // (weights or angles a layer has none of are not read: any buffer stands for them)
  const bool norms = !d.plain && d.qk_norm;
  const cl_mem qnw = norms ? L.q_norm : qsc_, knw = norms ? L.k_norm : qsc_;
  cl_mem rt = d.plain ? qsc_ : base > 0.0f ? rope_table(d.rope_tab, hd, base, d.rope_ff, p0, n) : rope_tab_[d.rope_tab];
  set_args(k, 0, from(big_, (size_t)r0 * ld * 4), ld, nn, nk, hv, qnw, knw, TT, pp, eps, base,
           d.rope_ff ? d.rope_ff : qnw, uff, qs, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, rt);
  set_args(k, 22, rows, from(qf_, (size_t)r0 * nn * hd * 4), L.kc, L.vc);
  size_t gws[2] = {(size_t)(nn + (d.writes_kv ? nk : 0)) * 16, (size_t)n}, lws[2] = {16, 1};
  run("attn_prep", k, 2, gws, lws);
}

// ... and their attention over the cache, to o_
void float_scores(const Layer& L, const FloatAttnLayer& d, int r0, int n, int p0) {
  static const gemm::FloatAttnEnv env = gemm::float_attn_env_read();
  int nn = d.a.nh, nk = d.a.nkv, cap = d.a.cap, pp = p0, MM = n, w = d.a.window;
  const int hd = d.a.hd;
  const size_t row = (size_t)r0 * nn * hd;
  if (d.i8_prompt && n > 8 && batch_.empty()) return float_i8_prompt(L, d, r0, n, p0);
  // (an image's rows see each other in the sliding layers only)
  const gemm::FloatSpan span = w > 0 ? gemm::FloatSpan{nc_lo_, nc_hi_} : gemm::FloatSpan{};
  int nlo = span.lo, nhi = span.hi;
  const gemm::FloatLaunch l = gemm::plan_float_attn(d.a, n, p0, span, env);
  cl_kernel k = kernel("ops", l.defs, l.form == gemm::FloatForm::Shared ? "attn_fa_gh" : "attn_fa_g");
  set_args(k, 0, from(qf_, row * 4), L.kc, L.vc, cap, nn, nk, pp, MM, from(o_, row * 4), w, nlo, nhi);
  if (l.form == gemm::FloatForm::Split) {
    if (!fa_part_) fa_part_ = buf((size_t)8 * hp.n_head * 64 * (hp.head_dim + 2) * 4);
    int ns = l.splits;
    set_args(k, 12, ns, fa_part_);
  }
  const int keys = gemm::float_key_hi(p0, n, span) - gemm::float_key_lo(d.a, p0) + 1;
  launch_flops(attn_f_bytes(nk, hd, keys, n, nn), attn_ops(nn, hd, p0, n, w));
  run(d.prof, k, 3, l.gws, l.lws);
  if (l.form != gemm::FloatForm::Split) return;
  cl_kernel kc = kernel("ops", l.defs, "attn_fa_gc");
  set_args(kc, 0, fa_part_, nn, pp, MM, from(o_, row * 4), w, nlo, nhi);
  size_t g2[3] = {(size_t)hd, (size_t)nn, (size_t)n};
  run(d.prof, kc, 3, g2, nullptr);
}

// attn_ps on the int8 copy: head dims over 4 sub-groups of 4 q heads (8 tokens a work-group, as before 2026-10-22:
// 870 -> 619 ms per layer at 13,921 tokens then)
void float_i8_prompt(const Layer& L, const FloatAttnLayer& d, int r0, int n, int p0) {
  const int hd = d.a.hd, hpg = d.a.hpg(), tpw = hpg == 16 ? 2 : 8, lsz = 16 * (hpg / 4) * tpw * 4;
  cl_kernel k = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + " -DHPG=" +
                                  std::to_string(hpg) + " -DHS=2 -DTPW=" + std::to_string(tpw) +
                                  " -DPNS=4 -DPHG=4 -DPTT=1" + sb_opt(hd),
                       "attn_ps");
  int pp = p0, cap = d.a.cap, nn = d.a.nh, TT = n, w = d.a.window;
  const size_t row = (size_t)r0 * nn;
  set_args(k, 0, from(qi_, row * hd), from(qsc_, row * (hd / 64) * 4), L.kq, L.ksc, L.vq, L.vsc, cap, nn, pp, TT,
           from(o_, row * hd * 4), w);
  size_t gws[2] = {(size_t)(n + tpw - 1) / tpw * lsz, (size_t)d.a.nkv}, lws[2] = {(size_t)lsz, 1};
  run(d.prof, k, 2, gws, lws);
}
