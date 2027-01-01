// Taken over from inferzero-140V (MarkusSecundus, Apache License 2.0; NOTICE), written for the Arc 140V. Changed here:
// the products' rows are our 32-bit floats, any model with Qwen's DeltaNet may take it, the state's decay is kept apart
// from its halves, and a kernel that spills is refused.
// The DeltaNet of a prompt chunk on the matrix units, in blocks of 16 tokens and 16-bit floats (zero/kernels/gdn_xm.cl;
// ARC_GDN_XM), in place of gdn_conv, gdn_recur (or gdn_ahead.cl's three) and gated_norm_quant. A part of class Engine
// (zero/engine.h), included inside the class body, not a header of its own.
//
// Two launches: the gates, then the convolution inside the recurrence, its rows never in memory. The state is read and
// written as gdn_recur keeps it, 32-bit floats: only inside a chunk is it held in halves, times a 32-bit float a head
// that takes the blocks' decays, so that a decay rounds nothing. So saved chats, checkpoints, slots and a draft's
// replay read what they always read, and one token's gdn_recur goes on from it.
//
// conv_out_ holds the blocks' decays and gates, o_ the outputs as halves; then, where ssm_out runs in H8 in one pass,
// conv_out_ the rows of its input as floats, which the rotation reads (H8Src). Otherwise (two passes, Balanced and
// Precise; a weight or a chunk H8 does not take) the norm leaves the int8 rows gated_norm_quant leaves, a scale per 32
// values, with their residual's in two passes.

  bool gx_asked() const {
    const char* e = getenv("ARC_GDN_XM");  // (read at each layer: runz --batch-cases compares its settings)
    if (e && *e) return atoi(e) != 0;
    // (the models whose KL holds; not where Precise is asked for: Qwen4's prose 0.0078 -> 0.0090 there. Not the 35B,
    //  qwen35moe: 0.0111 -> 0.0157 on a code text, over 0.015. Nor Qwen4 in Fast: tool calls 214 -> 198 of 240)
    const int m = mode_asked();
    return (hp.arch == "qwen35" || (hp.qwen4 && m != 0)) && m != 1 && !gdn_chunk_on() && gemm_defaults().gdn_xm;
  }
  std::string gx_nv() const { return " -DNV=" + std::to_string(hp.ssm_nv); }
  cl_kernel gx_fuse_kernel() {
    return kernel("gdnxm", "-cl-intel-256-GRF-per-thread -DGX_FUSE" + gx_nv(), "gx_fuse");
  }
  // rows: the norm's int8 rows, for a product that does not read the floats
  std::string gx_norm_defs(bool rows) const {
    return "-DGX_NORM" + gx_nv() + (hp.hc ? " -DGATE_SIGMOID" : "") +
           (rows ? " -DGX_INT8" + (q2mm_ ? q2_defs_ : "") : "");
  }
  // The kernels of a form, built before its first chunk: a recurrence this driver builds without a spill (its inline
  // assembly changes registers in place: a value brought back from memory would be an old copy) and whose work-group it
  // takes. Else today's kernels run. Asked once a form
  std::map<std::string, bool> gx_ok_;
  bool gx_built(bool rows) {
    const std::string norm = gx_norm_defs(rows);
    if (const auto it = gx_ok_.find(norm); it != gx_ok_.end()) return it->second;
    std::string why;
    try {
      cl_kernel k = gx_fuse_kernel();
      if (kernel_spill(k)) why = "the kernel spills";
      else if (!kernel_group_fits(k, hp.ssm_nv / hp.ssm_nk * 128))
        why = "the driver refuses its work-group";
      kernel("gdnxm", "-DGX_GATES" + gx_nv(), "gx_gates");
      if (kernel_spill(kernel("gdnxm", norm, "gx_norm"))) why = "the norm's kernel spills";
    } catch (const std::exception& e) {
      why = e.what();
    }
    if (why.empty())
      zlog::eprintf("inferzero: ARC_GDN_XM: prompt chunks' DeltaNet in blocks of 16 tokens%s\n",
                    !rows ? "" : q2mm_ ? ", int8 rows of two passes" : ", int8 rows");
    else zlog::eprintf("inferzero: ARC_GDN_XM: today's DeltaNet kept: %s\n", why.c_str());
    return gx_ok_[norm] = why.empty();
  }
  // The norm and the rotation of its rows for ssm_out in one launch (gx_norm_rot), bit for bit the two: where h8_act
  // would rotate the norm's floats in one plane and the rows' plain order, in blocks of 1,024
  std::string gx_rot_defs() const {
    static const bool d = getenv("ARC_H8_D") && atoi(getenv("ARC_H8_D")) != 0;
    return "-cl-intel-256-GRF-per-thread " + gx_norm_defs(false) + " -DGX_ROT -DHB=1024" + (d ? " -DH8_D" : "");
  }
  // (the kernel for this chunk, or null: the two launches)
  cl_kernel gx_rot_kernel(const Layer& L, int Mp) {
    const int K = hp.ssm_nv * 128;
    if (!gx_floats(L, Mp) || h8_q2() || L.ssm_out.K != K || h8_block(K) != 1024 || Mp % 4) return nullptr;
    {
      XwRole xr(this, L.ssm_out.role);  // (the input in the order of the product that reads it)
      if (xw_pack_a(Mp, K) || !xw_wgla_defs(Mp, K).empty()) return nullptr;
    }
    const std::string defs = gx_rot_defs();
    auto it = gx_ok_.find(defs);
    if (it == gx_ok_.end()) {
      std::string why;
      try {
        cl_kernel k = kernel("gdnxm", defs, "gx_norm_rot");
        if (kernel_spill(k)) why = "the kernel spills";
        else if (!kernel_group_fits(k, K / 1024 * 16)) why = "the driver refuses its work-group";
      } catch (const std::exception& ex) {
        why = ex.what();
      }
      if (why.empty())
        zlog::eprintf("inferzero: ARC_GDN_XM: the DeltaNet's norm rotates its rows itself\n");
      else zlog::eprintf("inferzero: ARC_GDN_XM: the norm and the rotation stay apart: %s\n", why.c_str());
      it = gx_ok_.emplace(defs, why.empty()).first;
    }
    return it->second ? kernel("gdnxm", defs, "gx_norm_rot") : nullptr;
  }
  // why this model, GPU or setup keeps today's kernels for every chunk (null: it takes the blocks)
  const char* gx_refused() const {
    return !cl_.xmx || cl_.sg8                       ? "for 16-lane XMX"
           : tp_on()                                 ? "not for a tensor split (a shard's heads)"
           : !gdn_fuse_                              ? "ARC_GDN_FUSE=0"
           : max_chunk % 16                          ? "the prompt chunk is no multiple of 16"
           : hp.gdn_steps != 1 || hp.gdn_gate_first  ? "another DeltaNet than Qwen's"
           : hp.ssm_d_state != 128 || hp.ssm_nk != 16 || (hp.ssm_nv != 32 && hp.ssm_nv != 48) ||
                     hp.conv_dim() != (32 + hp.ssm_nv) * 128 || hp.ssm_d_inner != hp.ssm_nv * 128
               ? "heads of another shape"
               : nullptr;
  }
  // (ssm_out reads the norm's floats: H8 in one pass, one scale a token)
  bool gx_floats(const Layer& L, int Mp) const { return !q2mm_ && h8_row() && h8_takes(L.ssm_out, Mp); }
  bool gx_on(const Layer& L, int T, int Mp) {
    if (!gx_asked() || T <= 8 || spec_ || !batch_.empty()) return false;
    if (const char* no = gx_refused()) {
      static std::once_flag said;
      if (getenv("ARC_GDN_XM"))
        std::call_once(said, [&] { zlog::eprintf("inferzero: ARC_GDN_XM: today's DeltaNet kept: %s\n", no); });
      return false;
    }
    return gx_built(!gx_floats(L, Mp));
  }
  void gx_run(Layer& L, int T, int Mp, cl_mem qkv, cl_mem z, cl_mem ab, float eps_l2, int a_out) {
    const int tiles = (T + 15) / 16, C = hp.conv_dim(), nv = hp.ssm_nv;
    const float eps = hp.eps;
    cl_mem g = from(conv_out_, (size_t)tiles * 16 * C * 2);
    {
      cl_kernel k = kernel("gdnxm", "-DGX_GATES" + gx_nv(), "gx_gates");
      set_args(k, 0, ab, L.dt_bias, L.ssm_a, g, T, tiles);
      size_t gws[2] = {16, (size_t)tiles}, lws[2] = {16, 1};
      run("gdn_gates", k, 2, gws, lws);
    }
    cl_kernel k = gx_fuse_kernel();
    set_args(k, 0, qkv, L.conv_state, L.conv_w, g, L.S, o_, L.S, T, tiles, eps_l2);
    size_t g1 = (size_t)nv * 128, l1 = (size_t)nv / hp.ssm_nk * 128;
    launch_bytes((uint64_t)T * (C * 4 + nv * 128 * 2) + 2ull * nv * 128 * 128 * 4);
    run("gdn_recur", k, 1, &g1, &l1);
    {
      cl_kernel k = k_conv_upd_c_;
      set_args(k, 0, qkv, L.conv_state, C, T);
      size_t g1 = ((size_t)C + 255) / 256 * 256, l1 = 256;
      run("conv_state_update", k, 1, &g1, &l1);
    }
    if (kv_only_) return;  // (a prompt chunk's last layer: its states are written)
    const bool rows = !gx_floats(L, Mp);
    const auto out = [&] {
      if (hp.streams()) tp_out_hc("gemm_ssm_out", L.ssm_out, Mp, a_out);
      else tp_out("gemm_ssm_out", L.ssm_out, Mp, a_out);
    };
    if (cl_kernel k = gx_rot_kernel(L, Mp)) {
      H8Share sh(this);  // (the rotated rows are this product's alone)
      set_args(k, 0, o_, z, L.ssm_norm, h8_aq_, h8_asc_, T, tiles, eps);
      size_t gws[2] = {(size_t)nv * 2, (size_t)Mp / 4}, lws[2] = {(size_t)nv * 2, 1};
      launch_bytes((uint64_t)T * nv * 128 * 7);
      run("gated_norm_rot", k, 2, gws, lws);
      h8_pre_live_ = true, h8_pre_M_ = Mp, h8_pre_K_ = nv * 128;
      out();
      return;
    }
    {
      cl_kernel k = kernel("gdnxm", gx_norm_defs(rows), "gx_norm");
      if (rows) {
        h8_pre_live_ = false, h8_last_K_ = -1;  // (aq_ gets new rows: a rotation made before is no longer theirs)
        set_args(k, 0, o_, z, L.ssm_norm, aq_, asc_, absum_, Mp, T, tiles, eps);
      } else {
        set_args(k, 0, o_, z, L.ssm_norm, conv_out_, T, tiles, eps);
      }
      size_t gws[2] = {(size_t)nv * 16, (size_t)Mp / 16}, lws[2] = {16, 1};
      launch_bytes((uint64_t)T * nv * 128 * 10);
      run("gated_norm", k, 2, gws, lws);
    }
    std::optional<H8Src> src;
    if (!rows) src.emplace(this, conv_out_);
    out();
  }
