// A part of class Engine (zero/engine.h), included inside the class body through zero/gemm/layer.h: the attention
// strategy's Engine side (the prompt-attention tuning plan's step A, 2026-12-05). The plan (gemm::AttnPlan,
// zero/gemm/attn_plan.h) is built once an engine from its GPU kind's entry and the switches (ARC_ATTN_PLAN, and the
// older ones it aliases); the Qwen models' route functions read it: layer_attn / qsa_attention / qsa_float_attention
// (engine_qwen.h), attn_decode_rows (engine.h), the XMX forms' set-up (zero/gemm/switches.h attnx_* / attnfx_*).
// Today's values everywhere, so the same kernels, options and launches as before. Qwen3 dense's and
// Nemotron-H's float attention (attn_float.h) and Inkling's (ink_attn) do not read it.

// (built again when the q heads per kv head change: load_hparams' shape check reads it before a split's tp_setup, and
//  ARC_TP_ATT_QSPLIT=1 gives a shard fewer q heads per kv head than the model's: Qwen4 over 3, 4 of its 8. Planned for
//  8, attn_fa's 8 q heads a sub-group left that shard's 4 heads with no sub-group at all (4 / 8 = 0 launched), and
//  the attention output was never written: KL 0.26 against one GPU. One plan an engine otherwise, as before)
mutable std::mutex attn_mu_;
mutable std::atomic<int> attn_hpg_{-1};
mutable gemm::AttnPlan attn_plan_;
const gemm::AttnPlan& attn_plan() const {
  const int hpg = hp.n_head_kv > 0 ? hp.n_head / hp.n_head_kv : 1;
  if (attn_hpg_.load(std::memory_order_acquire) == hpg) return attn_plan_;
  std::lock_guard<std::mutex> lock(attn_mu_);
  if (attn_hpg_.load(std::memory_order_relaxed) == hpg) return attn_plan_;
  {
    gemm::AttnIn in;
    in.kind = gemm_kind(), in.dpas = cl_.xmx, in.integrated = zrt::integrated();
    in.hpg = hpg;
    in.slm = plan_dev_ ? (int)std::min<uint32_t>(zrt::slm_bytes(plan_dev_->dev), 1u << 30) : 0;
    in.hd = hp.head_dim, in.fx_hd = hp.inkling ? 256 : hp.head_dim, in.inkling = hp.inkling;
    in.xmx16 = (cl_.xmx && !cl_.sg8) || (attn_xemu() && !attn_xemu8());
    in.xmx8 = (cl_.xmx && cl_.sg8) || attn_xemu8();
    in.qwen4 = q4_forms(), in.flash_next = mode_kind() == gemm::ModeKind::FlashNext;
    in.qwen3 = hp.qwen3, in.rope_norm = hp.rope_norm, in.gate = hp.attn_gate;
    in.rope_halves = hp.rope_halves;
    in.fx_sized = hp.arch == "nanbeige";
    for (const gemm::AttnLayer& a : hp.attn_layers)
      in.nope = in.nope || !a.rope, in.window = in.window || a.window > 0, in.ring = in.ring || a.ring;
    const gemm::AttnEnv env = gemm::attn_env_read();
    std::string notes;
    attn_plan_ = gemm::plan_attention(in, env, &notes);
    // (the plan's line said once a process for each q heads per kv head: the engines of a split read the same switches,
    //  but a shard of ARC_TP_ATT_QSPLIT=1 may plan for fewer q heads than the model, and its notes differ; the first
    //  line as before, a later ratio's with it)
    static std::mutex said_mu;
    static std::vector<int> said_hpg;
    bool first = false, again = false;
    {
      std::lock_guard<std::mutex> said_lock(said_mu);
      if (std::find(said_hpg.begin(), said_hpg.end(), hpg) == said_hpg.end()) {
        first = said_hpg.empty(), again = !first;
        said_hpg.push_back(hpg);
      }
    }
    if (first || again) {
      const std::string at = again ? " (a shard of " + std::to_string(hpg) + " q heads a kv head)" : "";
      if (!env.plan.empty())
        zlog::eprintf("inferzero: ARC_ATTN_PLAN=%s%s%s%s\n", env.plan.c_str(), at.c_str(), notes.empty() ? "" : ": ", notes.c_str());
      else if (!notes.empty())
        zlog::eprintf("inferzero: attention plan%s: %s\n", at.c_str(), notes.c_str());
    }
    if (first) {
      // (the older switches, aliases of ARC_ATTN_PLAN's keys: one line each, they keep working)
      if (env.qwen_ps_set) zlog::eprintf("inferzero: ARC_QWEN_PS is an alias of ARC_ATTN_PLAN's ps keys (ps,pns=,phg=,ptt=,ptpw=,from=)\n");
      if (env.fx_wg_set) zlog::eprintf("inferzero: ARC_ATTN_FX_WG is an alias of ARC_ATTN_PLAN's keys nt=,nh=\n");
      if (env.fa_gq_set) zlog::eprintf("inferzero: ARC_ATTN_FA_GQ is an alias of ARC_ATTN_PLAN's key gq=\n");
    }
  }
  attn_hpg_.store(hpg, std::memory_order_release);
  return attn_plan_;
}
// attn_q8's work-group: 16 x its sub-groups a token x its tokens (512 by default; attn_tpw, attn_nsp)
int attn_lsz() const { return 16 * attn_nsp() * attn_tpw(); }
// The driver's limit for a hand-set work-group, read from the built kernel (the plan's 512 cap for the 256-register
// builds is the backstop, zero/gemm/attn_plan.h): a key past it goes back to the kind's default with one line, said
// once a process, instead of a refused launch ending the run (2026-12-05)
void attn_wg_drop(const char* key, const char* kern, int lsz, uint32_t limit) const {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> g(mu);
  if (said.insert(kern).second) {
    if (limit)
      zlog::eprintf("inferzero: ARC_ATTN_PLAN: %s left out: %s's work-group %d is past the driver's limit for it (%u)\n",
                    key, kern, lsz, limit);
    else
      zlog::eprintf("inferzero: ARC_ATTN_PLAN: %s left out: the driver refused %s's work-group %d\n", key, kern, lsz);
  }
}
// A cache with several scales a row (the precise KV8 one) runs attn_q8 at 2 q heads a sub-group (Flash Next 3,
// attn_hs) and then at 32 / nsp tokens a work-group (attn_tpw): an hs or tpw set by hand that it does not take is
// said, once a process (2026-12-23: tpw= without hs=1 or hs=2 was dropped without a word)
void attn_sb_note() const {
  const gemm::AttnPlan& ap = attn_plan();
  if (kv8_sb(hp.head_dim) <= 1 || ap.hs <= 2 || !(ap.hs_set || ap.tpw_set)) return;
  const int hs = attn_hs();
  if (ap.hs == hs && !ap.tpw_set) return;
  static std::atomic<bool> said{false};
  if (said.exchange(true)) return;
  const std::string a =
      ap.hs_set && ap.hs != hs ? "hs=" + std::to_string(ap.hs) + " taken as " + std::to_string(hs) : std::string();
  const std::string b =
      ap.tpw_set ? "tpw=" + std::to_string(ap.tpw) + " left out (it is read with hs=1 or hs=2)" : std::string();
  zlog::eprintf("inferzero: ARC_ATTN_PLAN: %s%s%s: this cache has %d scales a row, where attn_q8 takes %d q heads "
                "a sub-group\n", a.c_str(), a.empty() || b.empty() ? "" : ", ", b.c_str(), kv8_sb(hp.head_dim), hs);
}
// attn_q8 (and its sparse masks' form) built with the plan's tokens a work-group: opts(tpw) gives its build options.
// A tpw whose work-group the built kernel cannot take goes back to the default, 32 / nsp (512 work-items)
// (the plan's k4: K's tile read as uint4; buf: the tile in two buffers)
std::string attn_q8_forms() const {
  const gemm::AttnPlan& ap = attn_plan();
  return std::string(ap.k4 ? " -DQ8_K4" : "") + (ap.buf2 ? " -DDOUBLE_BUF" : "");
}
template <class F> cl_kernel attn_q8_kernel(F opts0) {
  const std::string k4 = attn_q8_forms();
  auto opts = [&](int tpw) { return opts0(tpw) + k4; };
  cl_kernel k = kernel("ops", opts(attn_tpw()), "attn_q8");
  attn_sb_note();
  uint32_t lim = 0;
  if (kernel_group_fits(k, (uint32_t)attn_lsz(), &lim)) return k;
  attn_wg_drop(("tpw=" + std::to_string(attn_tpw())).c_str(), "attn_q8", attn_lsz(), lim);
  attn_plan_.tpw = 32 / attn_nsp();
  return kernel("ops", opts(attn_tpw()), "attn_q8");
}
// attn_ps's work-group (16 x its head groups x tokens a sub-group's share x dim groups) and kernel; nullptr when the
// built kernel cannot take it: the ps keys go back to off (pns 0) and the chunk takes the route after it
int attn_ps_lsz() const {
  const gemm::AttnPlan& ap = attn_plan();
  return 16 * (hp.n_head / hp.n_head_kv / ap.ps_phg) * (ap.ps_tpw / ap.ps_ptt) * ap.ps_pns;
}
cl_kernel attn_ps_kernel(int hd) {
  const gemm::AttnPlan& ap = attn_plan();
  const int hpg = hp.n_head / hp.n_head_kv, lsz = attn_ps_lsz();
  cl_kernel k = kernel("ops", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) +
                                  " -DHS=" + std::to_string(attn_hs()) + " -DTPW=" + std::to_string(ap.ps_tpw) +
                                  " -DPNS=" + std::to_string(ap.ps_pns) + " -DPHG=" + std::to_string(ap.ps_phg) +
                                  " -DPTT=" + std::to_string(ap.ps_ptt) + sb_opt(hd) + v4r_opt(), "attn_ps");
  uint32_t lim = 0;
  if (kernel_group_fits(k, (uint32_t)lsz, &lim)) return k;
  attn_wg_drop("the ps keys", "attn_ps", lsz, lim);
  attn_plan_.ps_pns = 0;
  return nullptr;
}
bool attn_q8x_on_ = false;  // (k_attn_q8_ is the XMX form: attnx_init built it, its check passed)
// the head dims attn_q8, its XMX form and attn_fx are built for: the model's where its rows are (Qwen3 dense, the
// sized prep), else 256
int attn_hd() const {
  return hp.qwen3 || attn_plan().prep == gemm::AttnPrep::Sized ? hp.head_dim : 256;
}
// some layer sees a sliding window (attn_fx -DFX_WIN)
bool attn_windowed() const {
  return std::any_of(hp.attn_layers.begin(), hp.attn_layers.end(),
                     [](const gemm::AttnLayer& a) { return a.window > 0; });
}
// attn_q8's build options for the current head counts (the load's k_attn_q8_ and attn_q8_defs_, attnx_init's XMX form)
std::string attn_q8_opts(int tpw) const {
  const bool sized = attn_plan().prep == gemm::AttnPrep::Sized;
  return "-cl-intel-256-GRF-per-thread -DHPG=" + std::to_string(hp.n_head / hp.n_head_kv) + " -DHS=" +
         std::to_string(attn_hs()) + " -DTPW=" + std::to_string(tpw) + sb_opt(256) +
         (hp.qwen3 || sized ? " -DHD=" + std::to_string(hp.head_dim) : std::string()) + v4r_opt();
}
// The q heads a KV head that k_attn_q8_ and k_attn_fx_ were built for, at the load (0 before). A split's MTP layer on
// GPU 0 runs with the model's whole head counts (MtpDims, zero/mgpu/engine_tp_shard.h: Qwen4 35B 16 q / 2 KV heads
// against a quarter's 4 / 1), so those kernels do not fit it: attn_fx's grid then covered KV heads 2 and 3 of a cache
// of 2, a read past it (#131: a page fault on GPU 0 of four Pro B50s with --mtp), and attn_q8 left heads 8-15 out.
// Such a layer's prompt chunks without masks take attn_q8 built for its own: k_attn_q8_mtp_, built at the load with
// the layer (engine_load.h; a build that fails there leaves the split without MTP, one line), its tokens a work-group
// attn_q8_mtp_tpw_
int attn_built_hpg_ = 0;
cl_kernel k_attn_q8_mtp_ = nullptr;
int attn_q8_mtp_tpw_ = 0;
bool attn_hpg_differs() const { return attn_built_hpg_ > 0 && hp.n_head / hp.n_head_kv != attn_built_hpg_; }
// attn_q8 on DP4a for the current head counts, the form the XMX ones are checked against, and its tokens a
// work-group: the plan's, or 32 / nsp where the driver does not take that group. Unlike attn_q8_kernel it leaves the
// plan's tpw alone, which the load's kernels were built with
cl_kernel attn_own_q8(int& tpw) {
  const std::string k4 = attn_q8_forms();
  tpw = attn_tpw();
  cl_kernel k = kernel("ops", attn_q8_opts(tpw) + k4, "attn_q8");
  uint32_t lim = 0;
  if (kernel_group_fits(k, (uint32_t)(16 * attn_nsp() * tpw), &lim)) return k;
  tpw = 32 / attn_nsp();
  return kernel("ops", attn_q8_opts(tpw) + k4, "attn_q8");
}

static gemm::Route attn_catalog_route(gemm::AttnRoute r) {
  switch (r) {
    case gemm::AttnRoute::Q8: return gemm::Route::AttnQ8;
    case gemm::AttnRoute::Q8x: return gemm::Route::AttnQ8x;
    case gemm::AttnRoute::Ps: return gemm::Route::AttnPs;
    case gemm::AttnRoute::Fx: return gemm::Route::AttnFx;
    case gemm::AttnRoute::Fxq: return gemm::Route::AttnFxq;
    case gemm::AttnRoute::Fa: return gemm::Route::AttnFa;
    default: return gemm::Route::AttnDec;
  }
}
// a layer's attention (Hparams::attn_layers; a layer it does not list: full, with RoPE)
gemm::AttnLayer attn_layer(int il) const {
  return il >= 0 && il < (int)hp.attn_layers.size() ? hp.attn_layers[il] : gemm::AttnLayer{};
}
// a layer's K / V rows for a context of c: c, or its ring's, the window and a prompt chunk (a chunk's first query
// still sees its whole window while the chunk's keys are written), 16-aligned for the int8 blocks, at most c
int att_cap(const gemm::AttnLayer& a, int c) const {
  return a.ring ? std::min(c, (a.window + max_chunk + 15) / 16 * 16) : c;
}
// the rows a pass takes the decode attention for, row by row as single tokens: 8, or 16 with Qwen4's KV8 f16 ring
// (kv8_ring: one token reads its last kv8_win() keys from the f16 ring, the rest from int8). DFlash2 verifies 16
// rows: through attn_q8 they read every key from int8, and drafted text left plain decoding's (Qwen4 story prompt:
// at token 36, 2026-12-22). attn_prep writes the f32 q rows the ring's reads take for up to 16 rows
int dec_rows_max() const { return kv8_ring() > 0 ? 16 : 8; }
// The route of one layer's attention over T rows from position p0 (layer_attn's order): the float attention where
// the model keeps float K / V (Qwen4 / Flash Next precise); the sparse masks' attn_q8 -DQSA (layer_attn takes
// attn_fxq there where the plan's qfx asks for it and its check passed) / attn_decode -DQSA; up to
// dec_rows_max() rows the decode; a prompt chunk by the plan (attn_prompt_route)
gemm::AttnRoute attn_route(bool sparse, int T, int p0) const {
  if (!opt.attn_int8) return gemm::AttnRoute::Fa;
  if (sparse) return T > dec_rows_max() ? gemm::AttnRoute::Q8 : gemm::AttnRoute::Dec;
  if (T <= dec_rows_max()) return gemm::AttnRoute::Dec;
  return gemm::attn_prompt_route(attn_plan(), T, p0, k_attn_fx_ != nullptr, attn_q8x_on_);
}
// ARC_GEMM_PLAN=1: the attention's line, once a distinct plan an engine, with its catalog entry (a route the kind's
// catalog lacks is said, as the GEMMs' check mode does)
void attn_note(gemm::AttnRoute r, int T, const char* why) {
  if (!plan_on()) return;
  const gemm::Shape s = gemm::shape_of(T);
  const gemm::Route cr = attn_catalog_route(r);
  const gemm::Entry* e = gemm_catalog().find(cr, gemm::OpKind::Attn, s);
  const std::string par = gemm::attn_plan_text(attn_plan(), r);
  const std::string key = std::string("attention|") + gemm::route_name(cr) + "|" + gemm::shape_name(s) + "|" + why + "|" + par;
  if (!gemm_plans_.insert(key).second) return;
  if (!e)
    LOG_WRN("gemm-layer: route %s for %s rows (attention) is not in GPU kind %s's catalog\n", gemm::route_name(cr),
            gemm::shape_name(s), gemm::kind_name(gemm_kind()));
  LOG_INF("gemm-layer plan: attention | hpg %d hd %d | T %s -> %s (%s) | %s | entry: %s\n", hp.n_head / hp.n_head_kv,
          hp.head_dim, gemm::shape_name(s), gemm::route_name(cr), why, par.c_str(), e ? e->kernels : "none");
}
