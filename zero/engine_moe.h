// Mixture-of-experts FFN (qwen35moe, Flash Next): routing, per-tile kernels, moe_rg, decode + GEMM.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // Mixture-of-experts FFN (qwen35moe): x += sigmoid(g . h) * shared(h) + sum_k w_k * expert_k(h), h = norm(x), over
  // the top n_expert_used experts of the router softmax (weights renormalized over the selection). The (token,
  // expert) pairs are grouped by expert into slots; tiles of up to `tm` slots of one expert are the GEMM rows.
  void layer_moe(Layer& L, int T, int Mp) {
    zrt::note_layer = L.il;
    zrt::note_T = T;
    const int E = hp.n_embd, F = hp.n_ff_exp, Fs = hp.n_ff_shexp, NR = hp.router_rows(), NU = hp.n_expert_used;
    const int Fp = hp.n_ff_exp_pad;  // (the experts' h rows and down input width: Flash Next 640 padded to 768)
    // (Inkling 2, I1.7 step 4: ink_layer has quantized the MoE input into aq_ / asc_ and computed the f32 router into
    //  ink_rl_ (stride NE); no shared expert; the combine goes into ink_mo_. engine_inkling.h)
    const bool ink = hp.inkling;
    // (experts in a latent space, Hparams::n_embd_exp: as Inkling 2's, their input quantized and
    //  the router's f32 logits made by the caller, in rl_ (stride NE); the shared expert the caller's too; the sum of
    //  the experts into lat_)
    const bool lat = hp.n_embd_exp > 0;
    // (ARC_MOE_SEG's third step: the launches up to the experts' gate / up ran in its first step, and the gate / up
    //  in its second; only the plan and the kernels' options are made again here, zero/engine_moe_seg.h)
    const bool pre = moe_seg_part_ != 2;
    // (ARC_ZE_UNORDERED=1, #135: the router and the shared expert's gate / up in one launch group, zrt::LaunchGroup:
    //  each reads rows finished before the group (hco_ for the precise mode's f32 router, aq_ for the GEMVs) and writes
    //  its own buffer, or its own columns of big_ (gate and up, rows 2 * Fs apart). One token: the f32 router with the
    //  stacked router / gate / up GEMV (rgu), or the router, gate and up GEMVs apart; 2-8 rows (the MTP verify): the
    //  three apart. Each a single GEMV launch (one_gemv) of a weight a group may hold (group_w: not in host memory, no
    //  ARC_OUTCH column); not DeepSeek-V4.1 or a split's empty shared-expert shards; one GPU only (grouping()); without
    //  ARC_ZE_UNORDERED nothing changes. Opened before the f32 router, else after the router's input norm below, which
    //  writes aq_. Ended after gate / up)
    const bool rt_stack = T == 1 && L.rgu.raw;
    const bool rt_grp = pre && T <= 8 && T == cur_T_ && !ink && !lat && !hp.ds41 && Fs > 0 && one_gemv(T) &&
                        (rt_stack ? L.router_bf16 && group_w(L.rgu)
                                  : group_w(L.gate_sh) && group_w(L.up_sh) && (L.router_bf16 || group_w(L.router)));
    std::optional<zrt::LaunchGroup> lg_rt;
    // (ARC_MOE_ROUTE_EPI: one token's routing in the router's launch, gemm/strategies/gemv.h MRouteEpi: softmax models
    //  with a shared expert here, Inkling's router in ink_layer; the routing below otherwise. Disarmed on every exit.
    //  Not for latent experts: their router ran before this, router_f32 armed it there)
    struct MRouteArm {
      MRouteEpi& m;
      ~MRouteArm() { m = {}; }
    } mr_arm{mroute_};
    if (pre && T == 1 && moe_route_epi_on() && !ink && !lat && !hp.ds41 && !gc_rl_ && Fs > 0) mroute_arm(L);
    auto rt_open = [&] {
      if (rt_grp && !lg_rt) lg_rt.emplace(std::initializer_list<cl_mem>{hco_, aq_, asc_, absum_, tabs_});
    };
    // (opened before the f32 router only on the HC models, whose block input (hco_, aq_) the mixer made: no norm
    //  below then. A BF16 router with a plain norm would open after that norm, at rt_open below, #230 review)
    if (L.router_bf16 && hp.hc) rt_open();
    if (ink || lat || !pre) {
    } else if (L.router_bf16) {  // (Flash Next's precise mode: the router in f32 on the mixer's f32 block input, hco_)
      // (prompt chunks: 4 rows x 4 tokens per sub-group, 4K prompt 744 -> 229 ms; single tokens one row each, enough
      //  sub-groups to keep the reads going: 4 rows gave only 68 of them)
      // (the f32 strategy's gemv_bf16 at any rows, zero/gemm/strategies/f32.h)
      gemm::F32In a;
      a.in = hco_, a.ld_in = E, a.K = E, a.w = L.router_bf16, a.wtype = L.router_w32 ? (int)GGML_F32 : (int)GGML_BF16;
      a.N = NR, a.C = rl_, a.ldc = NR, a.T = T, a.Mp = Mp, a.tiles_from = INT_MAX;
      linear_f32("gemm_router", a);
      mroute_.armed = false;  // (taken or not: the shared expert's launches below are not the router's)
    } else if (!hp.hc && !hp.ds41) {  // (DeepSeek-V4.1: ds_collapse wrote the input, f32 in hco_ and int8 in aq_)
      rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, 1);
    }
    rt_open();  // (the router's group, above: after its input norm)
    // router + shared expert gate/up (prompt chunks fuse silu(gate) * up into the up GEMM); one token: one GEMV
    // over the stacked rows when the layer has them (router logits at rgu_out_[0], gate / up in rgu_gu_)
    // (two passes: no fused epilogue; DeepSeek-V4.1: none either, its SwiGLU is clamped in swiglu_quant)
    const int fused = cur_T_ > 8 && !q2mm_ && !h8_q2() && !hp.ds41 ? 1 : 0;  // (ARC_H8_Q2: two passes, no fused epilogue)
    // (the shared expert's gate / up: a kept chunk's in its set in ARC_MOE_SEG's third step)
    cl_mem rl = ink ? ink_rl_ : rl_, gu = !pre && moe_set_ ? moe_set_->big : big_;
    const int ldl = ink || lat ? hp.n_expert : NR;  // (the router rows' stride: f32 logits, no gate column)
    if (ink || lat || !pre) {
      // (done above; Inkling: ink_layer; latent experts: their caller; ARC_MOE_SEG's third step: in its first)
    } else if (tp_sh_split_ && Fs == 0) {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
      mroute_.armed = false;
    } else if (T == 1 && L.rgu.raw && L.router_bf16 && L.gu_sh.raw) {
      // (the router ran in f32 above: the stack's gate / up rows alone. Until 2026-12-24 this launch computed the int8
      //  router's rows too, a quarter of them, and nothing read them)
      linear("gemm_router_sh", L.gu_sh, Mp, rgu_gu_, 0, 0, 0, true);
      gu = rgu_gu_;
    } else if (T == 1 && L.rgu.raw) {
      linear("gemm_router_sh", L.rgu, Mp, rgu_out_, 0, 0, 0, true);
      mroute_.armed = false;
      rl = L.router_bf16 ? rl_ : rgu_out_;
      gu = rgu_gu_;
    } else if (!fused && !L.router_bf16 && plan_mt_stack(L.rgu, Mp)) {
      // (ARC_MT_STACK=1, opt-in: router + shared-expert gate / up of a 2-8 row pass in one gemv_mt launch over
      //  L.rgu's stacked rows, decode.cl -DMT_SPLIT; bit-identical, padded rows [NR, NRP) unstored)
      const int NRP = rgu_rows();
      const MtSplitScope ms(*this, {big_, 2 * Fs, big_, 2 * Fs, NR, NRP, NRP + 2 * Fs});
      linear("gemm_router_sh", L.rgu, Mp, rl_, NR, 0, 0, true);
    } else if (!fused && L.router_bf16 && plan_mt_stack(L.gu_sh, Mp)) {
      // (same pass with a BF16/F32 router already computed above: shared-expert gate / up in one gemv_mt launch)
      linear("gemm_gu_sh", L.gu_sh, Mp, big_, 2 * Fs, 0, 0, true);
    } else if (fused) {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
      mroute_.armed = false;
      if (!moe_xs_on(L, T)) {  // (else all of the shared expert after the routed ones, expert_xm.h moe_xs)
        linear("gemm_gate_sh", L.gate_sh, Mp, big_, Fs, 0, 0, true);
        linear("gemm_up_sh", L.up_sh, Mp, big_, Fs, 0, 2, true);
      }
    } else {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
      mroute_.armed = false;
      linear("gemm_gate_sh", L.gate_sh, Mp, big_, 2 * Fs, 0, 0, true);
      linear("gemm_up_sh", L.up_sh, Mp, big_, 2 * Fs, Fs, 0, true);
    }
    lg_rt.reset();  // (the router's group, above)
    if (gc_rl_) gc_route_set(rl, T, ldl);  // (tools/gemm_check.cpp: routings of its own, zero/gemm_check.h; null otherwise)
    // (ARC_XPREDICT: the next layer's router on this layer's input, engine_stream.h xpredict_*. The queue is in
    //  order, so the routing read below waits for it wherever it sits before that read: ~25 us a layer on the laptop)
    if (T == 1) xpredict_launch(L, Mp);
    // routing, then the slots grouped by expert and their tiles
    // (the experts' plan, zero/gemm/strategies/expert.h: the routes of gate / up and down, their tiles, rows and
    //  kernels' options, by today's rules (moved from here unchanged, 2026-12-05); the routes below only read it)
    const gemm::Plan ep = plan_experts(L, T);
    const gemm::ExpertParams& ex = ep.ex;
    // (a launch over `ne` of the token's NU experts, the expert cache's split below: fewer than NU take the plain row
    //  forms, ExpertParams::gu_rows_part; the whole layer keeps the plan's)
    gemm::ExpertParams ex_part = ex;
    ex_part.gu_rows = ex.gu_rows_part, ex_part.gu_rl = ex.gu_rl_part, ex_part.dn_rl = ex.dn_rl_part;
    ex_part.dn_rows = std::min(ex.dn_rows, ex.dn_rows_part);
    auto ex_for = [&](int ne) -> const gemm::ExpertParams& { return ne < NU || xs_warm_ ? ex_part : ex; };
    const bool q2f = ex.q2f, q2g = ex.q2g;
    const int tm = ex.tm, n = ex.n;
    // (ARC_MOE_XM: a layer whose records are turned runs expert_xm.h's kernels in every pass: xm a chunk's, tiles of 64
    //  slots, xm1 a small pass's, tiles of up to 8)
    const bool xt = xm_turned(L), xm = xt && T > 8, xm1 = xt && T <= 8;
    const std::string defs = "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) +
                             " -DNU=" + std::to_string(NU) + " -DTM=" + std::to_string(tm) +
                             (Fp != F ? " -DFV=" + std::to_string(F) : std::string()) +
                             (hp.ds41 ? " -DROUTE_DS -DRSCALE=" + flt_def(ds_.wscale) : std::string()) +
                             (ink ? ink_route_defs() : std::string()) +
                             (lat ? lat_route_defs() : std::string());
    // (the scans' options: the tiles of the kernels that follow)
    const std::string sdefs = xt ? "-DNE=" + std::to_string(hp.n_expert) + " -DNU=" + std::to_string(NU) +
                                       " -DTM=" + std::to_string(xm ? 64 : 8)
                                 : defs;
    // (ARC_MOE_ROUTE_ROWS=0: moe_route, moe_scan and moe_scatter, as before. Tiles of up to 8 slots only: moe_rg's 16
    //  and moe_gemm read the scan's tstart. Not on a split model, which masks between the three)
    static const bool rows_on = !getenv("ARC_MOE_ROUTE_ROWS") || atoi(getenv("ARC_MOE_ROUTE_ROWS")) != 0;
    const bool route_rows = rows_on && T >= 2 && T <= 8 && (xt || tm <= 8) && !q2g && ex.rg_tm == 16 && !tp_moe();
    if (pre) xm_in_ = false;
    if (!pre || mroute_.ran) {  // (routed: an earlier step, or in the router's launch)
    } else if (T == 1 && !q2g && xt) {  // (ARC_MOE_XM: with the experts' input beside it, expert_xm.h)
      moe_xm_route1(rl);
    } else if (T == 1 && !q2g) {  // one token: its NU experts are the tiles
      cl_kernel k = kernel("moe", defs, "moe_route1");
      set_args(k, 0, rl, sgate_, mtiles_, stok_, swt_, minv_);
      if (hp.ds41) set_args(k, 6, dsl_[L.il].ebias);
      if (ink) set_args(k, 6, ink_esc_dn(L.il), ink_ebias(L.il));  // (-DESCALE then -DROUTE_SIG's bias)
      if (lat) set_args(k, 6, L.ebias);
      size_t g1 = 16, l1 = 16;
      run("moe_route", k, 1, &g1, &l1);
      if (tp_moe()) tp_moe_tiles1();  // (multi-GPU: this GPU's experts' tiles only, zero/mgpu/engine_tp_shard.h)
    } else if (route_rows) {  // (a verification pass: routing, slots and tiles in one launch)
      cl_kernel k = kernel("moe", sdefs + " -DRT=" + std::to_string(T), "moe_route_rows");
      set_args(k, 0, ink ? ink_rl_ : rl_, ldl, mids_, mwts_, sgate_, mtiles_, stok_, swt_, minv_);
      if (hp.ds41) set_args(k, 9, dsl_[L.il].ebias);
      if (ink) set_args(k, 9, ink_esc_dn(L.il), ink_ebias(L.il));
      if (lat) set_args(k, 9, L.ebias);
      size_t g1 = (size_t)16 * T, l1 = g1;
      run("moe_route", k, 1, &g1, &l1);
    } else {
      {
        cl_kernel k = kernel("moe", defs, "moe_route");
        set_args(k, 0, ink ? ink_rl_ : rl_, ldl, T, mids_, mwts_, sgate_, mcount_);
        if (hp.ds41) set_args(k, 7, dsl_[L.il].ebias);
        if (ink) set_args(k, 7, ink_esc_dn(L.il), ink_ebias(L.il));
        if (lat) set_args(k, 7, L.ebias);
        size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
        run("moe_route", k, 2, gws, lws);
      }
      if (tp_moe()) tp_moe_mask();  // (multi-GPU: the other GPUs' experts get no slots)
      {
        // (ARC_MOE_RG_TM: moe_rg's XMX form's tiles of 32 / 64 slots too, in the same launch; expert.h moe_rg)
        const bool tm2 = ex.rg_tm != 16;
        cl_kernel k = kernel("moe", sdefs + (tm2 ? " -DTM2=" + std::to_string(ex.rg_tm) : std::string()), "moe_scan");
        set_args(k, 0, mcount_, moffs_, mcursor_, mtiles_, mtstart_);
        if (tm2) set_args(k, 5, mtiles2_, mtstart2_);
        size_t g1 = hp.n_expert, l1 = hp.n_expert;
        run("moe_scan", k, 1, &g1, &l1);
      }
      if (tp_moe()) {
        tp_moe_scatter(n);
      } else {
        cl_kernel k = kernel("moe", defs, "moe_scatter");
        set_args(k, 0, mids_, mwts_, n, mcursor_, stok_, swt_, minv_);
        size_t g1 = ((size_t)n + 255) / 256 * 256, l1 = 256;
        run("moe_scatter", k, 1, &g1, &l1);
      }
    }
    // (--prof only: each expert's slots in this chunk, from moe_scan's offsets (it clears the counts), for the expert
    //  kernels' bytes and operations (prof_x, expert.h). One read a layer in profiled runs; nothing else reads it.
    //  Not on a split model, whose masked experts' slots the last offset would count)
    if (pre) prof_cnt_.clear();  // (ARC_MOE_SEG's third step: the chunk's own, put back by MoeUse)
    if (pre && profile && !(T == 1 && !q2g) && !tp_moe()) {
      std::vector<int> off(route_rows ? n : hp.n_expert);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, route_rows ? mids_ : moffs_, CL_TRUE, 0, off.size() * 4, off.data(), 0,
                                   nullptr, nullptr));
      prof_cnt_.assign(hp.n_expert, 0);
      if (route_rows)
        for (int e : off) ++prof_cnt_[e];
      else for (int e = 0; e < hp.n_expert; ++e) prof_cnt_[e] = (e + 1 < hp.n_expert ? off[e + 1] : n) - off[e];
    }
    // (ARC_DUMP_ROUTES=file: append the experts every token chose in this layer, for expert-cache studies:
    //  int32 layer, int32 tokens, then tokens x NU int32 expert ids)
    static FILE* routes = getenv("ARC_DUMP_ROUTES") ? fopen(getenv("ARC_DUMP_ROUTES"), "ab") : nullptr;
    if (routes && pre) {
      std::vector<int> ids((size_t)T * NU);
      if (T == 1) {
        std::vector<int> tl(1 + 3 * NU);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
        for (int k = 0; k < NU; ++k) ids[k] = tl[1 + 3 * k];
      } else {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, ids.size() * 4, ids.data(), 0, nullptr, nullptr));
      }
      const int hdr[2] = {L.il, T};
      fwrite(hdr, 4, 2, routes);
      fwrite(ids.data(), 4, ids.size(), routes);
      fflush(routes);
    }
    // (ARC_CHECK_ROUTES=1, a debug check, 2026-12-04: every layer's routing read back on the host, each expert id
    //  in [0, n_expert) and each weight finite, and before the gate / up kernels each routed expert's cache address
    //  set; a bad one stops the run here with the layer and the token, not as a GPU fault in the expert kernels.
    //  One wait per check; the results unchanged)
    static const bool check_routes = getenv("ARC_CHECK_ROUTES") && atoi(getenv("ARC_CHECK_ROUTES")) != 0;
    std::vector<int> chk_ids;
    if (check_routes && !tp_moe() && pre) {
      std::vector<float> w((size_t)T * NU);
      chk_ids.resize((size_t)T * NU);
      if (T == 1 && !q2g) {
        std::vector<int> tl(1 + 3 * NU);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, swt_, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
        if (tl[0] != NU) throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ": " +
                                                  std::to_string(tl[0]) + " tiles, not " + std::to_string(NU));
        for (int k = 0; k < NU; ++k) chk_ids[k] = tl[1 + 3 * k];
      } else {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, chk_ids.size() * 4, chk_ids.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mwts_, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
      }
      for (size_t j = 0; j < chk_ids.size(); ++j)
        if (chk_ids[j] < 0 || chk_ids[j] >= hp.n_expert || !std::isfinite(w[j]))
          throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ", token " +
                                   std::to_string(j / NU) + " of " + std::to_string(T) + " at position " +
                                   std::to_string(pos) + ": expert id " + std::to_string(chk_ids[j]) + ", weight " +
                                   std::to_string(w[j]));
    }
    if (hp.moe_std && T == 1) {  // (weight bytes read: the token's NU experts, gate + up + down)
      // (multi-GPU: this GPU's share of them on average, its part of the experts)
      const double share = tp_moe() ? (double)(tpe_.second - tpe_.first) / hp.n_expert : 1.0;
      const int Ex = hp.exp_embd();
      for (int i = hp.expert_gate() ? 0 : 1; i < 3; ++i)
        rd_bytes += (uint64_t)(share * NU * (i == 2 ? Ex : F) * ((i == 2 ? F : Ex) / 256) *
                               gguf_sb_bytes(L.ex_type[i]));
    }
    // the per-tile kernels' expert table: the layer's row in host memory, or its copy on the GPU for the missed experts
    // of a split token (ARC_XSPLIT_TAB below)
    cl_mem xtab_l = xc_ ? xc_->xtab[L.il] : nullptr;
    auto quant_h = [&] {
      if (xm) return moe_xm_quant(T);
      if (xm1) return;  // (xm_dn1 makes its own input)
      if (ex.dn_qin) return;  // (one token: moe_down_q quantizes h itself, -DDN_QIN, zero/gemm/strategies/expert.h)
      // (ex.q2dn_mins: the per-16 sums too, msum_, the residual's slots_ x Fp / 16 shorts on, for the down's min term)
      cl_kernel k = kernel("moe", defs + (q2_ && q2mm_ ? " -DQ2M=" + std::to_string(q2m_hq_) + " -DQ2MS=" + std::to_string(q2m_sc_ / 4)
                                             : std::string()) +
                                      // (the gate-less experts' activation)
                                      (hp.ffn_relu2 ? hp.relu2_plain ? " -DMOE_RELU2=2" : " -DMOE_RELU2" : "") +
                                      (ex.q2dn_mins ? " -DMSUM=" + std::to_string((size_t)slots_ * (Fp / 16))
                                                    : std::string()),
                       "moe_quant");
      int FF = Fp;
      set_args(k, 0, mh_, FF, slots_, mhq_, mhsc_);
      if (ex.q2dn_mins) set_args(k, 5, msum_);
      size_t gws[2] = {(size_t)16 * Fp / 256, (size_t)n}, lws[2] = {16, 1};
      run("moe_quant", k, 2, gws, lws);
    };
    // One token whose experts are partly not cached: the cached ones' gate / up and down run while stream_layer reads
    // the others from the SSD, then the others' (the same kernels on per-slot rows: bit-identical). The victims of
    // the reads are never experts of this layer, so the running kernels' experts stay put. Flash Next (22 % cached,
    // 84.5 % hits): 6.6 -> 7.3 tok/s. ARC_XSPLIT=0: all after the reads (the default on Alchemist since 2026-12-10).
    const bool xsplit = xe2_xsplit();  // (its default per GPU kind: zero/gemm/switches.h, off on Alchemist)
    cl_mem tiles = mtiles_;
    std::vector<int> tl1;
    // (a batched step of 2 Flash Next slots split the same way: the same tok/s, 2026-10-27: not kept)
    // (multi-GPU: off. With experts missing, a split model's logits changed from run to run with it (35B over 2 GPUs,
    //  ARC_TP_SIM, 2 GiB caches: up to 1.1 apart from step 7 on), never without it or with ARC_XVERIFY's syncs; the
    //  cause is not found yet, QUEUE F30)
    // (ARC_XALL=1: with every expert in the cache, XCache::all_in, checked at each token's first MoE layer, a token's
    //  layers neither read their experts' ids nor call ensure(): ~40 host waits a 35B token fewer, the same kernels
    //  reading the same addresses. On by default on every GPU since 2026-12-03 (discrete cards only before):
    //  xe2_xall, zero/gemm/switches.h; not multi-GPU)
    // (2026-12-12: passes of 2-8 rows too, a verification pass or batched slots: 40 reads a pass on a 35B before.
    //  8 rows is ensure()'s own line between generation and a prompt's chunk, whose prefetch and LRU order need it.
    //  They share xall_prev_il_ with the one-row passes, and that holds: every pass runs its MoE layers in rising
    //  order from the model's first, so its first index is never above the last one seen and all_in() is asked again,
    //  whichever slots or rows it has. Only the MTP block's pass starts higher (il = n_layer), and right after a main
    //  pass it keeps that pass's answer: once every expert is cached, only shrink() takes one out, and it clears
    //  all_in_ok. Nothing later in the layer reads the ids on the host: stream_ids_ is stream_layer's own, and the
    //  split's and ARC_XPREDICT's timers run for one row only)
    const bool xall = xe2_xall();
    // (a pinned layer, the MTP head from a file of its own: every expert resident, its table row fixed, no ensure())
    bool skip_x = xc_ && xc_->pinned(L.il);
    if (!skip_x && xall && xc_ && T <= 8 && !ex.use_gemm && !ex.use_gemm_gu && hp.moe_std && !tp_moe()) {
      // (a token's first MoE layer: the layer index going down, or for Inkling a new forward, since its loop runs
      //  layers 6-17 three times a token; I1.7 step 2)
      if (hp.inkling ? ink_seq_ != ink_seq_xall_ : L.il <= xall_prev_il_) {
        if (xc_->xhost()) xhost_token_start();
        xc_->all_in();
      }
      xall_prev_il_ = L.il;
      ink_seq_xall_ = ink_seq_;
      skip_x = xc_->all_in_ok;
      if (skip_x) xc_->skip_layer(L.il, T * NU);  // (each row's experts: which rows share one is not read)
      if (skip_x && T == 1 && xc_->xhost()) xhost_record(L.il, NU);
    }
    // (ARC_MOE_ADDR: the table from the GPU's memory, or this token's experts as the kernels' arguments; expert.h)
    if (skip_x && T <= 8 && (moe_addr() & 1) && !xc_->xhost() && !ex.use_gemm && L.il >= 0 && L.il < xc_->NL)
      xtab_l = xtab_near(L.il);
    // (pre: ARC_MOE_SEG's third step reads no list of its own, so stream_tl_ would be another layer's)
    bool xd_on = (moe_addr() & 2) && xc_ && !skip_x && pre && T == 1 && NU <= 8 && hp.moe_std && !ex.use_gemm &&
                 !tp_moe() && !xm_turned(L);
    std::vector<std::pair<int, int>> xmiss;  // (ARC_XCPU: the misses (expert, slot) the CPU computes, zero/cpu/engine_xcpu.h)
    bool hits_early = false;  // (the split's hits queued right after the routing read, below)
    gap_on_ = false;  // (set by the split path's read below; not left over from a layer that threw)
    if (skip_x) {
    // (2026-12-10, #123 / #165: the branch also without the split where ARC_XCPU takes the layer: its read, the CPU's
    //  misses and the GPU's experts in one list, one launch for gate / up and one for down, as ARC_XSPLIT=0 runs them.
    //  The split (the hits' kernels first) only with xsplit; XCPU no longer needs it, so a GPU kind can turn the split
    //  off and keep the CPU's experts)
    } else if (xc_ && T == 1 && !ex.use_gemm && hp.moe_std && (xsplit || xcpu_layer_ok(L)) && !q2g &&
               (!tp_moe() || xsplit_tp())) {
      tl1.resize(1 + 3 * (size_t)NU);
      const bool xcpu = xcpu_layer_ok(L);
      const auto tr = hclk::now();
      if (xcpu)  // (with the CPU's inputs, one wait: zero/cpu/engine_xcpu.h)
        xcpu_read_tiles(Mp, tl1, q2f && xcpu_q2());  // (two-pass mode: the residual's too, audit 2026-11-20 A2)
      else {
        const zrt::Why why("MoE routing read");  // (ARC_LAUNCH_STATS: its wait by cause)
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl1.size() * 4, tl1.data(), 0, nullptr, nullptr));
      }
      // (the read waited for the queue: from here the GPU has no kernel queued until this layer's first expert kernel,
      //  gap_end below; the split path's reads and gaps in expert_stats, engine_stream.h)
      gap_t0_ = hclk::now();
      gap_on_ = true;
      split_read_ms_ += std::chrono::duration<double, std::milli>(gap_t0_ - tr).count();
      ++split_reads_;
      xpredict_after_read(L, tl1);  // (ARC_XPREDICT: its stats, and the next layer's prediction for its read-ahead)
      xt_hit_h_.assign(1, 0);
      xt_miss_h_.assign(1, 0);
      if (xcpu) {  // (the background fills of this layer from earlier tokens: cached from here on, xcache.h fill_commit_at)
        const auto tf = std::chrono::steady_clock::now();
        // (a layer at or below the last one: the next token; Inkling: a new forward, I1.7 step 2)
        if (hp.inkling ? ink_seq_ != ink_seq_xcpu_ : L.il <= xcpu_prev_il_) ++xcpu_tok_;
        xcpu_prev_il_ = L.il;
        ink_seq_xcpu_ = ink_seq_;
        xc_->fill_commit_at(L.il, xcpu_tok_);
        xcpu_fill_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
      }
      for (int t = 0; t < tl1[0] && t < NU; ++t) {
        const int e = tl1[1 + 3 * t];
        const bool hit = xc_->cached(L.il, e);
        // (ARC_XCPU: a miss whose record is in the RAM tier goes to the CPU; one that is not is read and copied as
        //  before, which puts it in the tier for the next time)
        if (xcpu && !hit && (xc_->st.ram_src(L.il, e) || xcpu_gguf_test(L))) {
          xmiss.emplace_back(e, tl1[2 + 3 * t]);
          continue;
        }
        auto& v = hit ? xt_hit_h_ : xt_miss_h_;
        v.insert(v.end(), tl1.begin() + 1 + 3 * t, tl1.begin() + 4 + 3 * t);
        ++v[0];
      }
      if (!xsplit && !xmiss.empty() && xt_hit_h_[0] > 0) {
        // (without the split: every GPU expert in one list, one launch after ensure; the hits first, then the misses,
        //  so ensure sees them in the split's order: the same cache state after it, the same experts on the CPU later)
        std::vector<int> all(xt_hit_h_);
        all.insert(all.end(), xt_miss_h_.begin() + 1, xt_miss_h_.end());
        all[0] += xt_miss_h_[0];
        xt_miss_h_.swap(all);
        xt_hit_h_.assign(1, 0);
      }
      xd_on = xd_on && expert_args_fit(xt_hit_h_) && expert_args_fit(xt_miss_h_);  // (else the lists are copied)
      const int nh = xt_hit_h_[0], ng = xt_miss_h_[0];
      // (2026-11-22, #57: the two lists through host memory of their own, copied without a wait. Each blocking write
      //  waited twice (clrt.h's shared bounce buffer), four host waits a split layer: with ARC_XCPU=1 on a B60, ~2 s of
      //  128 tokens. Safe without one: the routing read above has just waited for the queue, so no earlier copy can
      //  still read this memory, and the next write to it comes after the next layer's read. The same lists, the same
      //  results bit for bit; ARC_XLIST_SYNC=1: the blocking writes as before)
      auto write_lists = [&] {
        const size_t nb = (1 + 3 * (size_t)NU) * 4;
        if (!xt_hit_) {
          xt_hit_ = buf(nb);
          xt_miss_ = buf(nb);
        }
        static const bool list_sync = getenv("ARC_XLIST_SYNC") && atoi(getenv("ARC_XLIST_SYNC")) != 0;
        if (xd_on) return;  // (the kernels take the lists as arguments)
        if (list_sync) {
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_hit_, CL_TRUE, 0, xt_hit_h_.size() * 4, xt_hit_h_.data(), 0,
                                        nullptr, nullptr));
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_miss_, CL_TRUE, 0, xt_miss_h_.size() * 4, xt_miss_h_.data(), 0,
                                        nullptr, nullptr));
          return;
        }
        // (host memory the copies read from after this returns: two halves used in turn, so a second write before the
        //  queue has drained (no caller does one today: each comes after the routing read's wait) still leaves the
        //  first copy's bytes alone. zrt::imm() flushes a recorded batch first (ARC_BATCH), so the copies stay in order
        //  with the kernels that read xt_hit_ / xt_miss_. Freed with the engine's host memory, host_ptrs_)
        if (!xt_lists_h_) {
          xt_lists_h_ = (uint8_t*)zrt::host_alloc(4 * nb);
          host_ptrs_.push_back(xt_lists_h_);
        }
        uint8_t* const h = xt_lists_h_ + (xt_lists_half_ ^= 1) * 2 * nb;
        memcpy(h, xt_hit_h_.data(), xt_hit_h_.size() * 4);
        memcpy(h + nb, xt_miss_h_.data(), xt_miss_h_.size() * 4);
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_hit_->ptr, h, xt_hit_h_.size() * 4, nullptr, 0, nullptr));
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_miss_->ptr, h + nb, xt_miss_h_.size() * 4, nullptr, 0,
                                               nullptr));
      };
      // (2026-12-10, #123: with ARC_XCPU the hits first also when the CPU takes every miss (ng 0). Before, such a
      //  layer queued its hits only after ensure, the misses' table and the checks: Andr010's B580 had the GPU idle
      //  8.86 ms a token after XCPU's routing reads, 1.93 without. The same kernels on the same rows: bit for bit)
      if (nh > 0 && (ng > 0 || !xmiss.empty())) {
        xc_->hits_launch(L.il, xt_hit_h_);  // (what shrink() keeps if one of these launches runs out of memory)
        write_lists();
        gap_end(0);  // (the hits' kernels before the misses' reads, or the CPU's)
        experts("moe_gateup", ep, gemm::Route::ExpertSmall, [&] {
          mm_expert_small_gu(L, ex_for(nh), T, Mp, xt_hit_, xtab_l, nullptr, nullptr, 0, xd_on ? &xt_hit_h_ : nullptr);
        });
        quant_h();
        experts("moe_down", ep, gemm::Route::ExpertSmall, [&] {
          mm_expert_small_dn(L, ex_for(nh), T, xt_hit_, xtab_l, xd_on ? &xt_hit_h_ : nullptr);
        });
        // (flush any recorded batch so the hits' kernels start executing on the GPU while ensure() reads/copies misses)
        if (XCache::copy_overlap_on()) zrt::flush(zrt::D());
        tiles = xt_miss_;
        hits_early = true;
      } else if (!xmiss.empty() && ng > 0) {  // (the GPU's experts: the copied misses alone, or all of them unsplit)
        write_lists();
        tiles = xt_miss_;
      }
    }
    // (decode + GEMM decodes every expert of a group: the layer's experts all resident first)
    // (ARC_XCPU: the GPU's experts, hits and the misses not in the RAM tier, through ensure; the CPU's are not copied)
    // (none left for the launches below when the hits went first and the CPU takes every miss)
    const bool xgpu = xmiss.empty() || (hits_early ? xt_miss_h_[0] : xt_hit_h_[0] + xt_miss_h_[0]) > 0;
    if (!xmiss.empty()) {
      std::vector<int> ids;
      for (const auto* v : {&xt_hit_h_, &xt_miss_h_})
        for (int t = 0; t < (*v)[0]; ++t) ids.push_back((*v)[1 + 3 * t]);
      if (!ids.empty()) xc_->ensure(L.il, ids.data(), ids.size(), false, false);
    } else if (xc_ && !skip_x && pre) {  // (ARC_MOE_SEG: every expert cached, ensured in its first step)
      stream_layer(L, T, ex.use_gemm_gu, tl1.empty() ? nullptr : tl1.data());
    }
    // ---- (2026-11-19, issue #56) a split token's missed experts read their table from the GPU. Their entries are
    //      written by the host in ensure() just after the cached experts' kernels read that same row of host memory;
    //      on an A770 the missed experts' kernels then read wrong addresses (the 35B's text corrupted, logits changing
    //      from run to run, ARC_XSPLIT=0 right; skipzx-lab). Here the finished row is copied into a GPU buffer,
    //      which the missed experts' kernels read instead: the same addresses, the same results bit for bit; one
    //      host wait more a split layer. ARC_XSPLIT_TAB=1: this; 2: only that wait (the row in host memory, a test);
    //      0: as before. Default 1 on every GPU since 2026-11-21: first only on Alchemist, but a Panther Lake B390 under
    //      Linux showed the same race (issue #74: Flash Next with a cold cache, KL against f32 0.88 mean / 10.3 max,
    //      10 of 13 top tokens; with 1: 0.0075 / 0.026, 13 of 13, as ARC_XSPLIT=0). Nothing in it is Alchemist's: the
    //      read is the same on every GPU. (Also no longer computed from the first engine's GPU for all of a split)
    // (ARC_MOE_ADDR bit 2: each launch below takes its addresses itself, after ensure(): no table to race with)
    const std::vector<int>* const xd =
        !xd_on ? nullptr : tiles == xt_miss_ && xt_miss_ ? &xt_miss_h_ : tl1.empty() ? &stream_tl_ : &tl1;
    if (tiles == xt_miss_ && xt_miss_ && xgpu && !xd_on) {  // (no GPU misses left: no kernel reads the table)
      static const int xs_tab = getenv("ARC_XSPLIT_TAB") ? atoi(getenv("ARC_XSPLIT_TAB")) : 1;
      if (xs_tab == 1) {
        const size_t nb = (size_t)hp.n_expert * 8;
        if (!xt_tab_) xt_tab_ = buf(nb);
        // (design-step-waits step 1, 2026-12-03: the row copied into pinned host staging, a slot per layer, and an
        //  appended copy from it, as write_lists does, instead of the blocking write's two waits. A slot is written
        //  again only at its layer's next split, after that layer's routing read has waited for the queue, so the
        //  copy has run by then; zrt::imm() keeps it in order with the kernels around it. The same bytes: bit for bit.
        //  ARC_XLIST_SYNC=1: the blocking write as before)
        static const bool tab_sync = getenv("ARC_XLIST_SYNC") && atoi(getenv("ARC_XLIST_SYNC")) != 0;
        const uint64_t* row = xc_->xaddr + (size_t)L.il * hp.n_expert;
        if (tab_sync || L.il < 0 || L.il >= xc_->NL) {
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_tab_, CL_TRUE, 0, nb, row, 0, nullptr, nullptr));
        } else {
          if (!xt_tab_h_) {
            xt_tab_h_ = (uint8_t*)zrt::host_alloc((size_t)xc_->NL * nb);
            host_ptrs_.push_back(xt_tab_h_);
          }
          uint8_t* const h = xt_tab_h_ + (size_t)L.il * nb;
          memcpy(h, row, nb);
          zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (as clEnqueueWriteBuffer counts it)
          const zrt::WhyDefault why_("write");
          try {
            ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_tab_->ptr, h, nb, nullptr, 0, nullptr));
          } catch (...) {  // (the queue drained before the error goes on: no copy left reading the slot)
            try { zrt::sync(); } catch (...) {}
            throw;
          }
        }
        xc_->gpu_row(L.il, xt_tab_->ptr);  // (shrink() corrects it too, if a launch below runs out of memory)
        xtab_l = xt_tab_;
      } else if (xs_tab == 2) {
        zrt::sync();
      }
    }
    // (ARC_CHECK_ROUTES: each routed expert resident and its table entry its own slot's address; a pinned layer's row
    //  is fixed, and a miss the CPU computes (ARC_XCPU) has no GPU copy)
    if (!chk_ids.empty() && xc_ && L.il >= 0 && L.il < xc_->NL && !xc_->pinned(L.il)) {
      zrt::sync();
      const size_t r0 = (size_t)L.il * hp.n_expert;
      for (size_t j = 0; j < chk_ids.size(); ++j) {
        const int e = chk_ids[j];
        bool cpu = false;
        for (const auto& m : xmiss) cpu = cpu || m.first == e;
        const int s = xc_->where[r0 + e];
        const void* rm = s < 0 && xc_->xh_busy(r0 + e) ? xc_->st.ram_src(L.il, e) : nullptr;
        const uint64_t want = s >= 0 ? (uint64_t)xc_->pools[xc_->pool_of[L.il]].addr[s] : (uint64_t)rm;
        if (!cpu && ((s < 0 && !rm) || xc_->xaddr[r0 + e] != want))
          throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ", token " +
                                   std::to_string(j / NU) + " at position " + std::to_string(pos) + ": expert " +
                                   std::to_string(e) + (s < 0 && !rm ? " not resident" : " with a stale table entry") +
                                   " before its kernels");
      }
    }
    // (a split layer's first expert kernel: all hits (1), or misses read first, on the GPU or the CPU (2))
    if (gap_on_) gap_end(xt_miss_h_[0] == 0 && xmiss.empty() ? 1 : 2);
    // (the experts the launches below cover: the split's misses or hits alone, else the whole layer)
    const gemm::ExpertParams& exs = ex_for(tiles == xt_miss_ ? xt_miss_h_[0] : tiles == xt_hit_ ? xt_hit_h_[0] : NU);
    // (ARC_MOE_SEG's first step ends here: the chunk's MoE rows kept for its gate / up in the second step)
    if (moe_seg_part_ == 1) {
      if (ex.gu != gemm::Route::ExpertGemm)
        throw std::logic_error("layer_moe: ARC_MOE_SEG's chunk not on decode + GEMM");
      moe_seg_keep(L, Mp, fused);
      return;
    }
    // (ARC_MOE_GU_SWQ: the shared expert's swiglu_quant in the gate / up launch, expert.h swq_plan)
    const SwqOut swq = pre && xgpu && !ink && !lat && !xt ? swq_plan(exs, ex.gu, T, Mp, Fs, fused) : SwqOut{};
    bool swq_ran = false;  // (the gate / up launch took it: its build can fail, then swiglu_quant below)
    // (the experts' gate / up and down through the shared layer, on the plan's routes: zero/gemm/strategies/expert.h)
    if (pre) experts("moe_gateup", ep, ex.gu, [&] {
      if (xm) {
        moe_xm_gu(L, T, Mp);
      } else if (xm1) {
        moe_xm_gu1(L, T, tiles, xtab_l);
      } else if (ex.gu == gemm::Route::ExpertRg) {
        moe_rg(L, 0, Mp, ex);
      } else if (ex.gu == gemm::Route::ExpertGemm) {
        moe_gemm(L, 0, Mp, ex);
      } else if (ex.gu == gemm::Route::ExpertSmall) {
        // (ARC_XCPU: none when the CPU takes all of the layer's experts)
        if (xgpu) swq_ran = mm_expert_small_gu(L, exs, T, Mp, tiles, xtab_l, &swq, gu, Fs, xd);
      } else {
        mm_expert_tile_gu(L, ex, Mp, defs);
      }
    });
    if (xgpu) quant_h();
    std::optional<zrt::LaunchGroup> lg_dn;  // (the two downs' group, below)
    // shared expert down: its quantized input replaces the FFN input in aq_ (the expert GEMM above has read it)
    if (xm && fused && moe_xs_on(L, T)) {
      moe_xs(L, T);
    } else if (!ink && !lat && Fs > 0) {  // (Inkling: no shared expert; empty shared-expert shards skip the whole path)
      int a32 = 1;
      if (!swq_ran) {
        const cl_kernel k = few_rows(k_swiglu_few_, k_swiglu_, T);
        set_args(k, 0, gu, Fs, Mp, T, aq_, asc_, absum_, a32, fused);
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        if (wide_rows(T)) run_rows_wide("swiglu_quant", k, Fs, T);
        else run("swiglu_quant", k, 2, gws, lws);
      }
      // (ARC_MOE_GU_SWQ: the gate / up launch wrote the shared down's input past the FFN input; read there)
      struct SwqIn {
        Engine& e;
        cl_mem a, s, b;
        SwqIn(Engine& e, const SwqOut& q, bool ran) : e(e), a(e.aq_), s(e.asc_), b(e.absum_) {
          if (ran) e.aq_ = e.from(a, q.oa), e.asc_ = e.from(s, q.os), e.absum_ = e.from(b, q.ob);
        }
        ~SwqIn() { e.aq_ = a, e.asc_ = s, e.absum_ = b; }
      } swq_in(*this, swq, swq_ran);
      // (ARC_ZE_UNORDERED=1, #135: the shared expert's down (aq_ -> msh_) and the routed experts' down (mh_ / mhq_
      //  -> my_) in one launch group: both inputs are written above (swiglu_quant, moe_quant), and the down routes
      //  taken here launch one kernel (ExpertSmall, ExpertTile; moe_rg / moe_gemm stay out). Up to 8 rows: a prompt
      //  chunk's down may rotate big_ for H8 (h8_swi_ok). The shared down a single GEMV launch (one_gemv: with the
      //  two-pass activations at 2-8 rows its second pass adds into msh_ after the first, an order the group would
      //  drop; ARC_ZE_GROUP_CHECK found it on Qwen4's MTP verify). Ended after moe_down)
      const bool dn_one = xt ? false : ex.dn == gemm::Route::ExpertSmall ? xgpu : ex.dn == gemm::Route::ExpertTile;
      if (T <= 8 && T == cur_T_ && moe_seg_part_ == 0 && dn_one && one_gemv(T) && group_w(L.down_sh))
        lg_dn.emplace(std::initializer_list<cl_mem>{aq_, asc_, absum_, mh_, mhq_, mhsc_, msum_, swt_, tiles, mtiles_,
                                                    tabs_, xtab_l});
      linear("gemm_down_sh", L.down_sh, Mp, msh_, E, 0, 0, true);
    }
    experts("moe_down", ep, ex.dn, [&] {
      if (xm) {
        moe_xm_dn(L);
      } else if (xm1) {
        moe_xm_dn1(L, T, tiles, xtab_l);
      } else if (ex.dn == gemm::Route::ExpertRg) {
        moe_rg(L, 2, Mp, ex);
      } else if (ex.dn == gemm::Route::ExpertGemm) {
        moe_gemm(L, 2, Mp, ex);
      } else if (ex.dn == gemm::Route::ExpertSmall) {
        if (xgpu) mm_expert_small_dn(L, exs, T, tiles, xtab_l, xd);
      } else {
        mm_expert_tile_dn(L, ex, defs);
      }
    });
    lg_dn.reset();
    // (ARC_XCPU_Q2=0: one pass on the CPU; the CPU's slots copied into my_ ahead of moe_combine)
    if (!xmiss.empty()) experts("moe_cpu", gemm::Route::ExpertCpu, [&] { xcpu_run(L, xmiss, Mp, q2f && xcpu_q2()); });
    if (tp_moe()) {
      tp_moe_combine(T);  // (this GPU's experts + the shared expert on GPU 0, summed over the GPUs)
    } else if (xm) {
      moe_xm_combine(T);
    } else if (ink && ink_defer_combine_) {
      // (Inkling, one token, I2 step 1: ink_layer sums my_ with its FFN conv and residual in one launch, ink_moe_out)
    } else {
      // (Flash Next, DeepSeek-V4.1: the block output alone, combined into the streams after)
      // (the output read as zero by the kernel itself (z), not zeroed by a launch before it: a launch less a MoE layer,
      //  bit for bit (2026-12-03; a zero_k each layer before, design-step-waits.md step 1))
      const int z = hp.one_mixer ? 2 : ink || lat ? 3 : (hp.hc || hp.ds41) ? 1 : 0;
      int Ex = hp.exp_embd();
      // (Inkling: the experts' sum alone into ink_mo_; it is also the shared expert's input, read as 0 (z bit 2) times
      //  the zero gate, so no stale buffer enters the sum)
      const cl_mem own = ink ? ink_mo_ : hp.one_mixer ? x_ : lat ? lat_ : nullptr;  // (the experts' sum alone)
      const cl_mem dst = own ? own : hp.hc || hp.ds41 ? hco_ : x_, sh_b = own ? own : msh_;
      const uint64_t rw_rows = (uint64_t)NU + 1 + ((z & 1) ? 0 : 1) + ((z & 2) ? 0 : 1);
      launch_bytes((uint64_t)T * ((uint64_t)Ex * rw_rows + NU + 1) * 4);
      if (moe_combine_vec() && Ex % 4 == 0) {
        moe_combine_log();
        const std::string cdefs = "-DMOE_COMBINE_ONLY -DNU=" + std::to_string(NU);
        const bool vec = T >= 8;
        cl_kernel k = kernel("moe", cdefs, vec ? "moe_combine_vec" : "moe_combine_vec1");
        set_args(k, 0, dst, sh_b, sgate_, my_, minv_, Ex, z);
        const size_t nx = vec ? (size_t)(Ex / 4) : (size_t)Ex;
        const size_t lx = vec ? 256 : 64;
        size_t gws[2] = {((nx + lx - 1) / lx) * lx, (size_t)T}, lws[2] = {lx, 1};
        run("moe_combine", k, 2, gws, lws);
      } else {
        cl_kernel k = kernel("moe", defs, "moe_combine");
        set_args(k, 0, dst, sh_b, sgate_, my_, minv_, Ex, z);
        size_t gws[2] = {((size_t)Ex + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};  // (moe_combine checks c < N)
        run("moe_combine", k, 2, gws, lws);
      }
    }
    if (!xmiss.empty()) {  // (the CPU's experts into the cache in the background, for the next tokens)
      const auto tf = std::chrono::steady_clock::now();
      std::vector<int> ids;
      for (auto& m : xmiss) ids.push_back(m.first);
      xc_->fill(L.il, ids.data(), ids.size(), xcpu_tok_);
      xcpu_fill_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
    }
    // (debug, ARC_DBG_MOE=layer: that layer's shared-expert output, its gate and the FFN output of the last row)
    static const int dbg_moe = getenv("ARC_DBG_MOE") ? atoi(getenv("ARC_DBG_MOE")) : -1;
    if (L.il == dbg_moe && hp.hc && T > 1) {
      std::vector<float> a(E), b(E), g(1);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, msh_, CL_TRUE, (size_t)(T - 1) * E * 4, E * 4, a.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, sgate_, CL_TRUE, (size_t)(T - 1) * 4, 4, g.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, hco_, CL_TRUE, (size_t)(T - 1) * E * 4, E * 4, b.data(), 0, nullptr, nullptr));
      FILE* f = fopen("moe_dbg_gpu.bin", "wb");
      fwrite(a.data(), 4, E, f); fwrite(g.data(), 4, 1, f); fwrite(b.data(), 4, E, f);
      fclose(f);
    }
  }

  // ARC_XSPLIT_TP=1 (2026-11-19, a test): the split above on a split model too. It was turned off there for logits that
  // changed from run to run (QUEUE F30), much like issue #56's on an A770, whose cause was the missed experts reading
  // their table row in host memory just after the hits' kernels read it (ARC_XSPLIT_TAB); this tests whether the
  // table's GPU copy settles F30 as well, before the split comes back for split models
  static bool xsplit_tp() {
    static const bool on = getenv("ARC_XSPLIT_TP") && atoi(getenv("ARC_XSPLIT_TP")) != 0;
    return on;
  }
