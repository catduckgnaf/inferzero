// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from (the
// class is the same text), not a header of its own: the activation buffers and the memory plan (alloc_buffers).

  void alloc_buffers() {
    struct FewRows {  // (EngineOptions::xs_ff, as long as the buffers are made)
      Hparams& h;
      int f, p;
      ~FewRows() { h.n_ff_exp = f, h.n_ff_exp_pad = p; }
    } few_rows{hp, hp.n_ff_exp, hp.n_ff_exp_pad};
    if (opt.xs_ff > 0) hp.n_ff_exp = hp.n_ff_exp_pad = opt.xs_ff;
    const size_t Mx = max_chunk, M = opt.xs_worker ? std::min(64, max_chunk) : max_chunk;  // (Mx: the experts' rows)
    // (GPU 0 of a split with --mtp: the MTP layer runs on the model's whole head / FFN counts, so its scratch is that large)
    const int nh_a = std::max(hp.n_head, mtp_g_nh_), nkv_a = std::max(hp.n_head_kv, mtp_g_nkv_), ff_a = std::max(hp.n_ff, mtp_g_ff_);
    const int maxK = aq_max_k();
    const int ldq = hp.ds41 ? 2 * hp.n_ff_shexp : nh_a * hp.head_dim * 2 + 2 * nkv_a * hp.head_dim;
    const int big_w = std::max({hp.conv_dim(), 2 * ff_a, ldq,
                                hp.mamba2 ? mamba_p() : 0, hp.one_mixer ? hp.n_ff_shexp : 0});
    x_ = buf(M * hp.hce() * 4);
    const size_t aq_n = opt.xs_worker ? std::max(M * maxK, Mx * hp.exp_embd()) : M * maxK;  // (its values)
    aq_ = buf(aq_n * (q2mm_ ? 2 : 1) + h8f_off_ * 4);  // (h8f_off_: H8R's float copy, zero/engine_h8.h)
    x16_reserve(M, maxK);  // (the f16 XMX GEMM's activations, when it is on: zero/gemm/switches.h)
    h8_reserve(M, maxK);   // (the H8 GEMM's rotated activations and staged scales, ARC_H8=1: zero/engine_h8.h)
    if (hp.hc_lin) hco_ = buf(M * hp.n_embd * 4);
    if ((hp.hc_lin || hp.one_mixer) && hp.moe) {
      hcm_ = buf(M * hp.n_embd * 4);
    }
    if (hp.hc) {
      hc_xn_ = buf(M * hp.hce() * 4);
      hc_gate_ = buf(M * hp.hce() * 4);
      hc_lo_ = buf(M * (size_t)std::max(layers_[0].hc_down[0].N, out_hc_down_.N) * 4);
      hco_ = buf(M * hp.n_embd * 4);
      if (has_ple()) {
        ple_emb_ = buf(M * hp.n_embd * 4);
        hc_bak_ = buf(conv_bytes() - ple_hist_off());
        ple_sv_ = buf((size_t)(1 + kMaxDrafts) * hp.hce() * 4);
        ple_host_.resize(M * hp.n_embd);
        if (!opt.dry) {  // the PLE conv history inside the PLE layer's recurrent state (see conv_bytes)
          cl_buffer_region r{ple_hist_off(), (size_t)ple_hist() * hp.hce() * 4};
          cl_int err;
          ple_hist_ = clCreateSubBuffer(layers_[ple_local()].conv_state, CL_MEM_READ_WRITE,
                                        CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
          CL_CHECK(err);
          mems_.push_back(ple_hist_);
        }
      }
    }
    // (QSA: Flash Next's and the QSA 27B's indexer buffers. Inside the Flash Next block before 2026-11-21, so a dense
    //  model's indexer GEMM wrote through a buffer never made: the QSA 27B's KL 3.26 with every block selected)
    if (stage_qsa_count() > 0) {
      qsa_ixo_ = buf(M * (size_t)(1 + hp.qsa_heads) * hp.qsa_dim * 4);
      qsa_qx_ = buf(M * (size_t)hp.qsa_heads * hp.qsa_dim * 4);
      if (hp.qsa_ln) qsa_hw_ = buf(M * (size_t)hp.qsa_heads * 4);
      qsa_sc_ = buf((size_t)256 * qsa_blocks(ctx) * 4 + 64);
      qsa_mask_ = buf(M * (size_t)qsa_mask_words(ctx) * 4 + 64);
      if (qsa_par_from() > 0) qsa_ph_ = buf((size_t)8 * 5 * 256 * 4);
      if (attn_plan().qsl) qsa_tl_ = buf((size_t)8 * qsa_tls(ctx) * 4);
      // (verification tails backup, see qsa_spec_save: QSA 27B, and a Flash Next / Qwen4 stage without its PLE
      //  layer when drafting, whose tails hc_bak_ does not hold because the PLE layer sits on another stage)
      if (hp.qsa_own || (hp.hc && !has_ple() && (opt.mtp || copy_on()))) {
        const size_t g0 = gpu_bytes;
        qsa_bak_ = buf(qsa_bak_bytes());
        if (!hp.qsa_own) {
          const size_t rb = gpu_bytes - g0;
          mem_mtp_ += rb;
          mem_mtp_rb_ += rb;
        }
      }
    }
    asc_ = buf(aq_n / 32 * 4 * (q2mm_ ? 2 : 1));
    if (hp.moe) asct_ = buf(M * (hp.n_embd / 32) * 4);
    absum_ = buf(M * (maxK / 16) * 2 * (q2mm_ ? 2 : 1));
    if (head2_) {  // (16 rows, the norm's row stride, of each pass)
      head2_aq_ = buf(head2_oaq_ * 2);
      head2_asc_ = buf(head2_osc_ * 2);
      head2_absum_ = buf(head2_oab_ * 2);
    }
    big_ = buf(M * big_w * 4);
    // MoE: the expert activations / outputs (mh_ [slots][F], my_ [slots][E] f32) share memory with buffers that are
    // only used inside the attention / DeltaNet part of a layer (z_; conv_out_, o_, qrope_): never live at the same time
    // (Qwen3.6 35B, 2048-token chunks: 167 MB, ~18K tokens of context)
    const size_t z_bytes = std::max<size_t>(M * hp.ssm_d_inner * 4, 64);
    const int nhd = hp.ds41 ? 16 : nh_a * hp.head_dim;  // (DeepSeek-V4.1: no Qwen attention buffers)
    const size_t cv_bytes = (std::max<size_t>(M * hp.conv_dim() * 4, 64) + 4095) / 4096 * 4096,
                 o_bytes = (M * std::max(hp.ssm_d_inner, nhd) * 4 + 4095) / 4096 * 4096,
                 qr_bytes = M * nhd * 4;
    const bool share = hp.moe;
    auto sub = [&](cl_mem parent, size_t off, size_t bytes) -> cl_mem {
      if (opt.dry) return nullptr;
      cl_int err;
      cl_buffer_region r{off, bytes};
      cl_mem m = clCreateSubBuffer(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
      CL_CHECK(err);
      mems_.push_back(m);
      return m;
    };
    if (share) {
      const size_t S = Mx * hp.n_expert_used, hb = S * hp.n_ff_exp_pad * 4, yb = S * hp.exp_embd() * 4;
      cl_mem a = buf(std::max(z_bytes, hb));
      z_ = sub(a, 0, z_bytes);
      mh_ = sub(a, 0, hb);
      cl_mem b = buf(std::max(cv_bytes + o_bytes + qr_bytes, yb));
      moe_yb_ = b, moe_yb_bytes_ = std::max(cv_bytes + o_bytes + qr_bytes, yb);  // (Inkling's attention rows share it)
      conv_out_ = sub(b, 0, cv_bytes);
      o_ = sub(b, cv_bytes, o_bytes);
      qrope_ = sub(b, cv_bytes + o_bytes, qr_bytes);
      my_ = sub(b, 0, yb);
    } else {
      z_ = buf(z_bytes);
    }
    if (has_qz_) {
      const size_t C = hp.conv_dim(), Di = hp.ssm_d_inner, nab = hp.gdn_nab();
      qz_out_ = buf((C + Di + nab + 64) * 4);
      if (!opt.dry) {
        cl_int err;
        cl_buffer_region rz{C * 4, Di * 4}, ra{(C + Di) * 4, (nab + 64) * 4};
        qz_z_ = clCreateSubBuffer(qz_out_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rz, &err);
        CL_CHECK(err);
        mems_.push_back(qz_z_);
        qz_ab_ = clCreateSubBuffer(qz_out_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &ra, &err);
        CL_CHECK(err);
        mems_.push_back(qz_ab_);
      }
    }
    if (!share) {
      conv_out_ = buf(std::max<size_t>(M * hp.conv_dim() * 4, 64));
      o_ = buf(M * std::max(hp.ssm_d_inner, nhd) * 4);
      qrope_ = buf(M * nhd * 4);
    }
    gb_ = buf(std::max<size_t>(M * hp.gdn_nab() * 4, 64));
    qi_ = buf(M * nhd);
    if (frows_) qf_ = buf(M * nh_a * hp.head_dim * 4);  // (the f32 queries of attn_fa_g)
    qsc_ = buf(M * nh_a * (hp.head_dim / 64) * 4);  // q scales per 64-dim block
    if (hp.streams() && !opt.attn_int8) fa_part_ = buf((size_t)8 * nh_a * 64 * (hp.head_dim + 2) * 4);
    // (attn_prep_g with the table: Qwen3 dense, Nanbeige4.3's float form)
    if (float_attn_model() && hp.n_rot > 0) rope_tab_ = buf(M * (hp.head_dim / 2) * 8);
    // decode key-split partials: up to 4 rows x splits (small splits only while splits * sub-groups < 512)
    apart_ = hp.ds41 ? buf(64) : buf((size_t)4 * std::max(ctx / 256 + 1, 512) * nh_a * (hp.head_dim + 2) * 4);
    // rows of a speculative verification pass or a batched pass over the slots
    // (DFlash2's head writes block - 1 draft rows whatever the drafts kept)
    batch_rows_ = std::min(16, std::max({1 + max_drafts(), opt.slots, 1, dfl_ ? dfl_B_ : 1}));
    logits_ = buf(std::max<size_t>(64, (size_t)n_logits() * 4 * batch_rows_));  // (a layer split's earlier stage: no head)
    if (logits_) logits_->dry_read_ok = true;  // (runz --spill-dry reads them, not looking: no line, zero/clrt.h)
    if (hp.moe) {
      const size_t M = Mx, S = M * hp.n_expert_used, F = hp.n_ff_exp_pad, NE = hp.n_expert;
      slots_ = (int)S;
      rl_ = buf(M * hp.router_rows() * 4);
      if (has_rgu_) {  // stacked router + shared gate / up output; the gate / up part as its own (aligned) buffer
        rgu_out_ = buf((size_t)(rgu_rows() + 2 * hp.n_ff_shexp) * 4);
        if (!opt.dry) {
          cl_buffer_region reg{(size_t)rgu_rows() * 4, (size_t)2 * hp.n_ff_shexp * 4};
          cl_int err;
          rgu_gu_ = clCreateSubBuffer(rgu_out_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
          CL_CHECK(err);
          mems_.push_back(rgu_gu_);
        }
      }
      mids_ = buf(S * 4);
      mwts_ = buf(S * 4);
      sgate_ = buf(M * 4);
      mcount_ = buf(NE * 4);
      moffs_ = buf((NE + 1) * 4);
      mcursor_ = buf(NE * 4);
      mtiles_ = buf((1 + 3 * (S / 16 + NE + S)) * 4);  // enough for 1-slot tiles too
      stok_ = buf(S * 4);
      swt_ = buf(S * 4);
      minv_ = buf(S * 4);
      if (!share) {
        mh_ = buf(S * F * 4);
        my_ = buf(S * hp.exp_embd() * 4);
      }
      mhq_ = buf(S * F * (q2_ ? 2 : 1));
      // (a block of 32 values' scales S floats apart, whatever the rows: a stage that runs its own slice of the split experts
      //  needs the slice's whole width here, not xs_ff's; too small, moe_quant wrote past it, 2026-12-29)
      const size_t Fs = opt.xs_ff > 0 && !opt.xs_worker ? (size_t)few_rows.p : F;
      mhsc_ = buf(S * (Fs / 32) * 4 * (q2_ ? 2 : 1));
      if (q2_) {  // (two-pass mode: the down input's residual at these offsets; the up projection apart from the gate)
        q2m_hq_ = S * F;
        q2m_sc_ = S * (F / 32) * 4;
        mh2_ = buf(hp.expert_gate() ? S * F * 4 : 64);
        // (the per-16 sums of ARC_MOE_Q2_DOWN, S x F / 8 bytes: 4 MiB at 4,096-token chunks of 8 experts and F 512;
        //  only where that path can run, the switch or the kind's default on: no VRAM for it otherwise)
        const char* q2dn_e = getenv("ARC_MOE_Q2_DOWN");
        // (the mins' form only: ARC_MOE_Q2_DOWN's bit 1, =1 or =3; a value out of 1-3 as =1, as expert.h reads it)
        const int q2dn_m = q2dn_e ? (atoi(q2dn_e) >= 1 && atoi(q2dn_e) <= 3 ? atoi(q2dn_e) : atoi(q2dn_e) != 0)
                                  : gemm_defaults().moe_q2_down;
        if (q2dn_m & 1) msum_ = buf(S * (F / 16) * 2 * 2);
      }
      // (the shared expert's output; Inkling 2 has none and sums its experts into ink_mo_ (engine_moe.h): 64 bytes,
      //  not ~9 KB a chunk token, 2026-12-02)
      msh_ = buf(hp.inkling || hp.n_embd_exp > 0 ? 64 : M * hp.n_embd * 4);  // (and latent experts': into lat_)
      // (whole rows of n_embd: a tensor split sums it as such, tp_moe_combine_latent)
      if (hp.n_embd_exp > 0) lat_ = buf((M * hp.n_embd_exp + hp.n_embd - 1) / hp.n_embd * hp.n_embd * 4);
      mtstart_ = buf((NE + 1) * 4);
      // (moe_rg's XMX form in tiles of 32 / 64 slots, ARC_MOE_RG_TM: their own tile list from moe_scan -DTM2; only then,
      //  (1 + 3 x (S / 32 + NE)) x 4 bytes: ~6 KiB at 16K slots)
      if (hp.moe_std && moe_rg_tm_want() != 16) {
        mtiles2_ = buf((1 + 3 * (S / moe_rg_tm_want() + NE)) * 4);
        mtstart2_ = buf((NE + 1) * 4);
      }
      fill(mcount_, NE * 4);
      if (moe_gemm_ok()) {
        static const int g_env = getenv("ARC_MOE_G") ? atoi(getenv("ARC_MOE_G")) : 64;
        moe_group_ = std::clamp(g_env, 1, (int)NE);
        while (NE % moe_group_) --moe_group_;
        const size_t G = moe_group_, E_exp = hp.exp_embd(), rows = std::max(F, E_exp);
        moe_wq_ = buf(G * F * E_exp);
        // (ARC_INK_MOE_GEMM's NVFP4 in the Q8_16 form: 16 header words a row and superblock, not 10)
        const size_t hw = ink_moe_gemm_on() && hp.inkling ? 16 : 10;
        moe_wh_ = buf(w8_bytes_h((int)(G * rows), (int)(F * E_exp / rows)) / 10 * hw);
        if (moe_one_asked()) {  // (ARC_MOE_ONE's activation rows: a chunk's inputs or its slots', two passes' both)
          const size_t rows1 = std::max((size_t)M, (size_t)S), bytes1 = std::max((size_t)M * E_exp, (size_t)S * F);
          moe1_r2_ = bytes1;
          moe1_aq_ = buf(bytes1 * (q2_ ? 2 : 1));
          moe1_sc_ = buf(rows1 * 4);
          if (moe_one_res()) moe1_wr_ = buf(G * F * E_exp / 2);  // (4 bits a value)
        }
        if (moe_gemm_pad_on() && !opt.dry) {
          static std::once_flag said;
          std::call_once(said, [] {
            zlog::eprintf("inferzero: padded experts' gate / up through decode + GEMM for prompt chunks (ARC_MOE_GEMM_PAD=0: per tile)\n");
          });
        }
      } else if (moe_gemm_pad_on() && getenv("ARC_MOE_GEMM_PAD") && !opt.dry) {  // (asked for by name: say why not)
        zlog::eprintf("inferzero: ARC_MOE_GEMM_PAD=1: this model's expert types do not take decode + GEMM; per tile as before\n");
      } else if (!opt.dry) {
        const std::string line = moe_per_tile_line();
        if (!line.empty() && first_for_device(("moe_per_tile " + line).c_str())) zlog::eprintf("%s", line.c_str());
      }
    }
    if (dfl_) dfl_buffers();
    if (has_mtp) {
      const size_t mb = mtp_block_ ? M : 1;  // (DFlash alone: no MTP block rows)
      const size_t hw = mtp_hw();  // (Flash Next: hc streams a row)
      const size_t xb = mb * (hp.hc_lin ? (size_t)hp.hce() : hw) * 4;  // (its layer's residual rows)
      mtp_x_ = buf(xb);
      if (hp.hc_lin) fill(mtp_x_, xb);  // (NemoChonk: only the first of a row's streams is written)
      mtp_e_ = buf(mb * hp.n_embd * 4);
      hfin_ = buf((mb + 1) * hw * 4);
      cl_buffer_region reg{hw * 4, mb * hw * 4};
      if (!opt.dry) {
        cl_int err;
        hfin1_ = clCreateSubBuffer(hfin_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
        CL_CHECK(err);
        mems_.push_back(hfin1_);
      }
      hlast_ = buf(hw * 4);
      hpend_ = buf((size_t)max_drafts() * hw * 4);  // (hidden states of the accepted drafts)
      hver_ = buf((size_t)(1 + max_drafts()) * hw * 4);
      mtp_h_ = buf(hw * 4);
      fill(hlast_, hw * 4);
      mtp_logits_host_.resize(hp.n_vocab);
    }
    for (int r = 0; r < kRoles; ++r)
      if (stage_need_q_[r]) {
        stage_q_[r] = buf(stage_have_q_[r] = stage_need_q_[r]);
        stage_h_[r] = buf(stage_have_h_[r] = stage_need_h_[r]);
      }
    h8_w2_reserve();  // (ARC_H8_W2's residual planes: zero/engine_h8.h)
    if (hp.ds41) alloc_ds41();
    if (hp.inkling) alloc_inkling();
    // (DeepSeek-V4.1: with ARC_DS_LM only, zero/engine_ds41.h; not Inkling; lm_late: once the cache's size is known)
    if (lm_stream_alloc() && !lm_late()) alloc_lm_stream();
    fill(x_, M * hp.hce() * 4);
    logits_host_.resize(n_logits());
    if (has_mtp || copy_on() || opt.mtp) spec_logits_host_.resize((size_t)n_logits() * (1 + max_drafts()));
    x_host_.resize(M * hp.hce());
  }
  // the layer-major residual stream (x_all_) is made: a model whose prompts can go layer by layer (engine.h forward).
  // Not Inkling 2, which never takes that path: 2026-12-02, its x_all_ was ~9 KB a chunk token plus a segment of up
  // to 16,384 rows (~150 MB at a server's context) never used (ARC_DUMP_BUFS)
  // (nor in the server where prompts go chunk by chunk, zero/engine_prompt.h: 0.14-0.59 GiB it held and never used)
  bool lm_stream_alloc() const {
    if (lm_off_) return false;
    if (opt.prompt_layers >= 0 && stream_ && w8_resident && (opt.prompt_layers == 0 || !prompt_order_choice()))
      return false;
    return lm_prompts() && !hp.inkling && (!hp.ds41 || ds_lm_on());
  }
  // tokens per layer-major prompt segment (Flash Next: 8192, its residual rows are 4 streams wide)
  int lm_seg_for(int c) const {  // (small_plan_: plan_tight)
    const int top = hp.ds41 ? ds_lm_seg() : hp.streams() ? 8192 : small_plan_ ? small_seg_ : 16384;
    return std::max(max_chunk, std::min(c, top) / max_chunk * max_chunk);
  }
  // Prompts longer than a chunk go layer by layer (forward_layer_major) with just-in-time or streamed weights, and,
  // since 2026-11-14, on a dense split model with resident weights when ARC_TP_OVERLAP=1 (or ARC_TP_LM=1, layer by
  // layer without the overlap, to measure the two apart): the overlap hides the sums behind the next chunk only in
  // layer-major passes, so with resident weights (chunk by chunk) it never switched on (manoreken2's 4 B60s, the 27B
  // at 64K: 1,169 tok/s without it, 1,172 with it, issue #4). The same kernels on the same chunks in the same order
  // per layer (a chunk's attention and DeltaNet read the earlier chunks' KV and state of that layer, written before
  // it either way): the logits stay the same bit for bit. MoE splits (their combine sums) and Flash Next's PLE stay
  // as they were.
  bool lm_resident_tp() const {
    if (opt.tp_size <= 1 || !w8_resident || stream_ || hp.moe || hp.ds41) return false;
    static const bool on = (getenv("ARC_TP_OVERLAP") && atoi(getenv("ARC_TP_OVERLAP")) != 0) ||
                           (getenv("ARC_TP_LM") && atoi(getenv("ARC_TP_LM")) != 0);
    return on;
  }
  bool lm_prompts() const { return !w8_resident || stream_ || lm_resident_tp(); }

