// A part of class Engine (zero/engine.h), included inside the class body, not a header of its own: Inkling 2
// (GGUF inkling2 / inkling2_loop, docs/inkling2.md step I1.5). The graph is llama.cpp master's (src/models/inkling2.cpp,
// inkling2-loop.cpp), the f32 reference tools/ref_inkling2.h; this follows it step by step. Correctness first:
//  - the dense matrices through the engine's int8 matmuls (BF16 requantized to Q8_0, as for every model); those whose
//    shapes the GEMM does not take (sinks: 24 rows; the controllers' rank-64 inputs) and the F32 router in f32;
//  - the experts on their raw GGUF rows by ink_expert_mv (NVFP4 per 16 exactly; BF16), not yet the MoE kernels;
//  - attention in f32 over an f16 K / V cache per cache slot (llama's slots: the 24 physical layers, then the loop's
//    later passes, 48 for Inkling 2 Mini), with each slot's short-convolution state;
//  - one sequence: --slots N runs one slot (with a line, engine.h); the MTP / DFlash2 drafters and the tensor split
//    are refused at load (load_hparams_inkling); the tensor and layer splits run it (zero/mgpu/). DSpark drafts
//    (--dspark FILE,
//    engine_dspark.h), and the GPU and host snapshots work (ink_snapshot / ink_snapshot_host); the disk copy of the
//    prompt cache and saved sessions do not (saved_size 0, engine_sessions.h).
// Hooks outside this file, each under hp.inkling: load_hparams (engine_setup.h), build_kernels / load_weights
// (engine_load.h), alloc_buffers (engine_alloc.h), forward / run_layer / head_rows / reset / snapshot / restore /
// max_chunk (engine.h), ctx_bytes (engine_slots.h), and ops_inkling.cl in KernelParts::kOps (clrt.h).

  struct InkHp {
    bool loop = false;
    int start = 0, end = 0, passes = 1, rank = 0, nrel = 0, ext = 0, swa = 0, nc = 0, block = 0, nv = 0, nslot = 0;
    float qk_clip = 0, rel_clip = 0, log_floor = 1, log_alpha = 0, wscale = 1, situ_b = 1, situ_lb = 0;
  } ink_;
  // a matrix: the engine's int8 matmul (w) or, for shapes the GEMM does not take, f32 rows (f)
  struct InkMat {
    GpuWeight w;
    cl_mem f = nullptr;
    int N = 0, K = 0;
  };
  struct InkLayer {  // per physical layer
    bool glob = false;
    int nq = 0, ext = 0, nu = 0;
    InkMat q, k, v, o, gate, rel, sink, kcp, vcp, router;
    cl_mem res_q = nullptr, ffn_res_q = nullptr, an = nullptr, inorm[3] = {nullptr, nullptr, nullptr}, fn = nullptr;
    cl_mem q_clip = nullptr, rel_clip = nullptr, rel_bias = nullptr, k_conv = nullptr, v_conv = nullptr;
    cl_mem bias_x = nullptr;  // (rel_bias as ink_attn_x reads it, with the plan's tile=3: gemm/strategies/ink_attn.h)
    cl_mem post_conv = nullptr, ffn_conv = nullptr, probs_b = nullptr, gu_scale = nullptr, dn_scale = nullptr;
    cl_mem gu = nullptr, dn = nullptr;  // (the experts' raw rows)
    uint32_t gu_type = 0, dn_type = 0;
    uint64_t gu_rb = 0, dn_rb = 0;
    // a loop core layer's controllers (q, k, v, ffn) and its message queries
    cl_mem msg_q = nullptr;
    InkMat ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    // (2026-11-24, the user's goal of under 600 launches a token: the projections of one input as one stack of rows,
    //  ink_stack_load: q, gate, rel, then k and v on a sliding layer; stk the whole stack, stk3 its first n3 rows (q,
    //  gate, rel: a visit whose k / v read other inputs). Each matrix a view of it, stored once. so[] the parts' first
    //  rows (q, gate, rel, k, v), -1 for a part not in it)
    InkMat stk, stk3;
    int n3 = 0, so[5] = {-1, -1, -1, -1, -1};
    cl_mem sv[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};  // (the parts' rows in ink_stk_out_, one token's)
  };
  cl_mem ink_stk_out_ = nullptr;  // (one token's stacked projections: q, gate, rel, k, v rows, views in InkLayer::sv)
  struct InkSlot {  // per cache slot
    int ip = 0, cap = 0;
    bool held = true;  // (a layer split's stage: its layer is on this GPU; the others have no K / V, cap 0)
    cl_mem kc = nullptr, vc = nullptr, conv[4] = {nullptr, nullptr, nullptr, nullptr};  // (conv: K, V, attn out, ffn out)
    cl_mem save[4] = {nullptr, nullptr, nullptr, nullptr};  // (DSpark: a verification's conv inputs, engine_dspark.h)
  };
  cl_mem ink_conv_arena_ = nullptr;   // (every slot's conv states, sub-buffers: ink_conv_off_ bytes into it)
  std::vector<size_t> ink_conv_off_;
  cl_mem moe_yb_ = nullptr;  // (alloc_buffers' buffer of my_ and Qwen's attention rows; Inkling's attention rows too)
  size_t moe_yb_bytes_ = 0;
  mutable bool ink_chunk_said_ = false;  // (ink_chunk_igpu's line, once an engine)
  cl_mem ink_sub(cl_mem parent, size_t off, size_t bytes) {
    if (opt.dry) return nullptr;
    cl_int err;
    cl_buffer_region r{off, bytes};
    cl_mem m = clCreateSubBuffer(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
    CL_CHECK(err);
    mems_.push_back(m);
    return m;
  }
  std::vector<InkLayer> inkl_;
  std::vector<InkSlot> inks_;
  // the chunk's buffers (rows of max_chunk)
  cl_mem ink_cur_ = nullptr, ink_in_[3] = {nullptr, nullptr, nullptr}, ink_q_ = nullptr, ink_k0_ = nullptr, ink_v0_ = nullptr;
  cl_mem ink_kc_ = nullptr, ink_vc_ = nullptr, ink_r_ = nullptr, ink_s_ = nullptr, ink_g_ = nullptr, ink_kd_ = nullptr;
  cl_mem ink_vd_ = nullptr, ink_att_ = nullptr, ink_ao_ = nullptr, ink_tmp_ = nullptr, ink_xm_ = nullptr, ink_mix_ = nullptr;
  cl_mem ink_mixs_ = nullptr;                // (ink_mix_sums' sums, ink_mix)
  cl_mem ink_aq2_ = nullptr, ink_asc2_ = nullptr, ink_absum2_ = nullptr;  // (one token's second int8 rows, up to 2E)
  // (another input's int8 rows swapped into aq_ / asc_ / absum_ for the products that read them, and swapped back
  //  when the scope ends, also when a launch throws: else the engine keeps the one-token buffers and the next prompt
  //  writes past them; #187 review)
  struct InkRowsIn {
    Engine& e;
    cl_mem &q, &c, &b;
    InkRowsIn(Engine& e_, cl_mem& q_, cl_mem& c_, cl_mem& b_) : e(e_), q(q_), c(c_), b(b_) { swap(); }
    ~InkRowsIn() { swap(); }
    void swap() { std::swap(e.aq_, q), std::swap(e.asc_, c), std::swap(e.absum_, b); }
  };
  cl_mem ink_aq3_ = nullptr, ink_asc3_ = nullptr, ink_absum3_ = nullptr;  // (and third: ink_control3)
  cl_mem ink_cg2_ = nullptr, ink_cg3_ = nullptr, ink_lo2_ = nullptr, ink_lo3_ = nullptr;  // (ink_control3's 1, 2)
  static constexpr int kInkQ2Rows = 16;      // (one token's padded rows)
  static constexpr int kInkMixRows = 8;      // (the rows ink_mix takes in two launches)
  cl_mem ink_msgs_ = nullptr, ink_cg_ = nullptr, ink_lo_ = nullptr, ink_gain_ = nullptr, ink_fgt_ = nullptr;
  cl_mem ink_rl_ = nullptr, ink_ids_ = nullptr, ink_w_ = nullptr, ink_gu_ = nullptr, ink_act_ = nullptr, ink_de_ = nullptr;
  cl_mem ink_mo_ = nullptr, ink_blocks_ = nullptr, ink_bank_ = nullptr, ink_bank_out_ = nullptr, ink_prelude_ = nullptr;
  // (the loop without copies, ink_forward: block b's view of ink_blocks_; the stream as a later pass's first layer
  //  starts, when not ink_cur_; the block whose old value moves to the bank at its overwrite (-2 moved, -1 none);
  //  the stream / bank-output swaps this forward)
  std::vector<cl_mem> ink_blockv_;
  cl_mem ink_sin_ = nullptr;
  int ink_chain_nb_ = -1, ink_swaps_ = 0;
  cl_mem ink_kv_ = nullptr, ink_dummy_ = nullptr;
  int ink_maxb_ = 0;  // (blocks the chunk buffer holds)

  // ---- I1.7 step 4: Inkling's MoE through the engine's shared path (layer_moe, engine_moe.h), under hp.inkling.
  // ink_layer quantizes its ffn_norm output (ink_xm_, f32) into aq_ / asc_ (quant_rows) and computes the f32 router
  // into ink_rl_ (stride NE); layer_moe then routes with moe.cl -DROUTE_SIG, runs the experts with -DMOE_SITU and the
  // gate-up scales, and combines into ink_mo_ (zeroed first) instead of adding into x_. ink_fast_moe_ stays false until
  // step 5 gives the physical layers their expert fields (layers_[il].ex_*) and the streamed path; until then
  // ink_layer keeps I1.5's exact experts
  bool ink_fast_moe_ = false;
  bool ink_defer_combine_ = false;  // (I2 step 1: layer_moe leaves the one token's combine to ink_moe_out)
  cl_mem ink_ones_ = nullptr, ink_zeros_ = nullptr;
  cl_mem ink_esc_gu(int il) const { return inkl_[il].gu_scale ? inkl_[il].gu_scale : ink_ones_; }
  cl_mem ink_esc_dn(int il) const { return inkl_[il].dn_scale ? inkl_[il].dn_scale : ink_ones_; }
  cl_mem ink_ebias(int il) const { return inkl_[il].probs_b ? inkl_[il].probs_b : ink_zeros_; }
  // the routing and expert kernels' extra build options for Inkling (moe.cl and the gate / up kernels)
  std::string ink_route_defs() const {
    // (expert_weights_scale 0 or 1: none, as ink_route)
    const float ws = ink_.wscale != 0.0f ? ink_.wscale : 1.0f;
    return " -DROUTE_SIG -DESCALE -DRSCALE=" + flt_def(ws);
  }
  std::string ink_situ_defs() const {
    return " -DMOE_SITU -DSITU_B=" + flt_def(ink_.situ_b) + " -DSITU_LB=" + flt_def(ink_.situ_lb);
  }

  int ink_layer_phys(int il) const {
    return il < hp.n_layer ? il : ink_.start + (il - hp.n_layer) % (ink_.end - ink_.start);
  }

  void load_hparams_inkling() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      const int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("inkling2: missing hparam " + k);
      return (int)v;
    };
    auto Fl = [&](const std::string& k, double def) { return (float)f_.get_float(a + "." + k, def); };
    // (a per-layer array, or one value for every layer; llama reads them per layer)
    auto per = [&](const std::string& k, int il) {
      if (const auto* v = f_.get_ints(a + "." + k)) {
        if (il >= (int)v->size()) throw std::runtime_error("inkling2: " + k + " has too few layers");
        return (int)(*v)[il];
      }
      return I(k);
    };
    hp.inkling = true;
    hp.full_attn_interval = 1;  // (no DeltaNet layers)
    hp.n_layer = I("block_count");
    hp.n_embd = I("embedding_length");
    hp.head_dim = I("attention.key_length");
    hp.eps = Fl("attention.layer_norm_rms_epsilon", 1e-6);
    hp.n_expert = I("expert_count");
    hp.n_ff_exp = I("expert_feed_forward_length");
    hp.n_ff = hp.n_ff_exp;
    hp.n_vocab = I("vocab_size");  // (the embedding and head rows; the tokens: vocab_size_unpadded)
    hp.softcap = Fl("final_logit_softcapping", 0.0);
    InkHp& k = ink_;
    k.nv = I("vocab_size_unpadded");
    k.nrel = I("attention.relative_length");
    k.ext = I("attention.relative_extent");
    k.swa = I("attention.sliding_window");
    k.nc = I("shortconv.l_cache");
    k.block = I("attn_res.block_size");
    k.qk_clip = Fl("attention.qk_clip", 0);
    k.rel_clip = Fl("attention.relative_clip", 0);
    k.log_floor = (float)I("attention.log_scale_floor");
    k.log_alpha = Fl("attention.log_scale_alpha", 0);
    k.wscale = Fl("expert_weights_scale", 0);
    k.situ_b = Fl("activation.situ_beta", 1);
    k.situ_lb = Fl("activation.situ_linear_beta", 0);
    k.loop = a == "inkling2_loop";
    k.start = k.loop ? I("loop.start") : hp.n_layer;
    k.end = k.loop ? I("loop.end") : hp.n_layer;
    k.passes = k.loop ? I("loop.count") : 1;
    k.rank = k.loop ? I("loop.gate_rank") : 0;
    k.nslot = hp.n_layer + (k.passes - 1) * (k.end - k.start);
    hp.n_swa = k.swa;
    const auto* pat = f_.get_ints(a + ".attention.sliding_window_pattern");
    if (!pat || (int)pat->size() != hp.n_layer) throw std::runtime_error("inkling2: no sliding_window_pattern per layer");
    hp.swa.assign(hp.n_layer, 0);
    hp.kv_heads.assign(hp.n_layer, 0);
    inkl_.assign(hp.n_layer, InkLayer());
    for (int il = 0; il < hp.n_layer; ++il) {
      hp.swa[il] = (*pat)[il] != 0;
      hp.kv_heads[il] = per("attention.head_count_kv", il);
      inkl_[il].glob = !hp.swa[il];
      inkl_[il].nu = per("expert_used_count", il);
      const int h = per("attention.head_count", il);
      if (il == 0) hp.n_head = h, hp.n_head_kv = hp.kv_heads[0];
      if (h != hp.n_head || hp.kv_heads[il] != hp.n_head_kv)
        throw std::runtime_error("inkling2: head counts that differ by layer are not supported yet");
      if (inkl_[il].nu < 1 || inkl_[il].nu > hp.n_expert || inkl_[il].nu > 64)
        throw std::runtime_error("inkling2: unsupported expert_used_count");
      hp.n_expert_used = std::max(hp.n_expert_used, inkl_[il].nu);
    }
    // (the checks llama.cpp makes, and this engine's limits: the kernels' head size, the bias table in local memory,
    //  the router in one work-group, the mix's states)
    if (hp.head_dim != 128 || hp.n_head % hp.n_head_kv || k.nrel < 1 || k.swa < 1 || k.ext < 1 || k.nc < 2 || k.nc > 64 ||
        k.block < 1 || k.log_floor < 1 || k.nv < 1 || k.nv > hp.n_vocab || hp.n_expert > 256 || hp.n_embd % 256)
      throw std::runtime_error("inkling2: unsupported dimensions (head size 128, the embedding a multiple of 256, at most "
                               "256 experts)");
    // (the token embedding, read by embed() on the host: the loaders of the other models set it with their shapes;
    //  2026-11-23, the first run of the tiny file: unset here, embed() read through a null pointer)
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[0] != (uint64_t)hp.n_embd || tok_embd_->dims[1] != (uint64_t)hp.n_vocab)
      throw std::runtime_error("inkling2: token_embd.weight is not n_embd x vocab_size in the GGUF");
    if (std::max(k.swa, k.ext) > 1024) throw std::runtime_error("inkling2: a relative-bias table over 1024 rows");
    if (k.nrel > 256) throw std::runtime_error("inkling2: more than 256 relative buckets (ink_rows' work-group)");
    if (hp.n_ff_exp % 64) throw std::runtime_error("inkling2: an expert FFN width not a multiple of 64 (NVFP4 blocks)");
    if (k.loop && (k.passes < 2 || k.rank < 1 || k.start < 1 || k.start >= k.end || k.end > hp.n_layer ||
                   k.start % k.block || k.end % k.block))
      throw std::runtime_error("inkling2: invalid loop core");
    if (opt.mtp || !opt.dflash.empty())
      throw std::runtime_error("Inkling 2: the MTP / DFlash2 drafters are not supported (--slots: one slot, engine.h)");
    for (const GgufTensor& t : f_.tensors)
      if (t.name.size() > 12 && t.name.compare(t.name.size() - 12, 12, ".input_scale") == 0)
        throw std::runtime_error("Inkling 2: activation scales (" + t.name + ") are not supported");
    // (I1.7 step 5: the experts streamed as the 35B-A3B's, the default; ARC_INK_RESIDENT=1 keeps I1.5's exact path,
    //  every expert raw on the GPU, the accuracy reference (step 7). Streamed, Inkling is a standard MoE to the engine:
    //  hp.moe / moe_std set stream_ (engine.h), the MoE buffers (engine_alloc.h) and the expert file (engine_stream.h);
    //  no shared expert, F unpadded. The engine's MoE path takes one expert count a token, so it must be every layer's)
    static const bool resident = getenv("ARC_INK_RESIDENT") && atoi(getenv("ARC_INK_RESIDENT")) != 0;
    ink_streamed_ = !resident && opt.stream_experts && !getenv("ARC_ZERO_NO_STREAM");
    if (ink_streamed_) {
      for (int il = 0; il < hp.n_layer; ++il)
        if (inkl_[il].nu != hp.n_expert_used)
          throw std::runtime_error("Inkling 2: streamed experts need one expert_used_count in every layer (ARC_INK_RESIDENT=1 "
                                   "runs the exact path)");
      hp.moe = hp.moe_std = true;
      // (the experts' h rows and the down projection's input in whole superblocks, as Flash Next's 640 in 768: Inkling 2
      //  Mini's 1152 in 1280, the tiny file's 128 in 256. The expert file pads the down rows with zero blocks
      //  (padded_k), moe_quant quantizes whole superblocks; the padding's terms are exactly zero)
      hp.n_ff_exp_pad = (hp.n_ff_exp + 255) / 256 * 256;
      hp.n_ff_shexp = 0;
    }
    // (the layer split, 2026-12-18: streamed experts only, as the tensor split's tp_setup)
    if (opt.pp_size > 1 && !ink_streamed_)
      throw std::runtime_error("--split layer: Inkling 2 splits with its experts streamed (the default); "
                               "ARC_INK_RESIDENT=1 and ARC_ZERO_NO_STREAM run on one GPU");
  }
  bool ink_streamed_ = false;

  // a matrix [N][K]: the engine's matmul where the GEMM takes its shape and it is not kept f32, else f32 rows.
  // llama's build_lora_mm multiplies a 2D weight's output by its <name>.scale: not supported here yet (refused)
  InkMat ink_mat(const std::string& name, int N, int K, bool f32 = false) {
    InkMat m;
    m.N = N, m.K = K;
    const std::string sn = name.substr(0, name.size() - 7) + ".scale";
    if (f_.find(sn)) throw std::runtime_error("Inkling 2: weight scales on 2D weights (" + sn + ") are not supported yet");
    const GgufTensor& t = T(name);  // (this shard's part on a split, by its rules: zero/mgpu/tp_rules.h)
    if (t.dims.size() != 2 || (int)t.dims[0] != K || (int)t.dims[1] != N)
      throw std::runtime_error("unexpected tensor shape: " + name + " (" + std::to_string(N) + " x " + std::to_string(K) + ")");
    if (f32 || N % 16 || K % 256) {
      m.f = load_vec(name, N * K);
    } else {
      m.w = load_w(name);
      expect(m.w, N, K, name);
    }
    return m;
  }
  // (2026-11-24, the user's goal of under 600 launches a token) the projections that read the attention's input as
  // one stack of rows, as load_gdn_in stacks Qwen's qkv and z: q and gate, then rel, then k and v on a sliding layer
  // (a global layer's k and v read their own normed inputs), each only where it is a GEMM matrix (not f32 rows) of the
  // first one's type with whole 64-row groups. Their GGUF blocks copied as they are (a float matrix as load_w's Q8_0
  // rows): each matrix a view of the stack, stored once, so no more memory. A generated token then runs one GEMV over
  // it (ink_layer), a row's sum as its own matrix's. Returns false (nothing loaded) where q and gate do not stack
  bool ink_stack_load(InkLayer& L, const std::string& p) {
    const InkHp& k = ink_;
    const int E = hp.n_embd, H = hp.n_head, D = hp.head_dim, KG = hp.n_head_kv * D;
    static const bool off = getenv("ARC_INK_STACK") && atoi(getenv("ARC_INK_STACK")) == 0;  // (A/B: the matrices apart)
    if (off || E % 256) return false;
    struct Part { const char* name; int N; InkMat* m; };
    const Part parts[5] = {{"attn_q.weight", H * D, &L.q}, {"attn_gate.weight", H * D, &L.gate},
                           {"attn_rel.weight", k.nrel * H, &L.rel}, {"attn_k.weight", KG, &L.k}, {"attn_v.weight", KG, &L.v}};
    std::vector<GgufTensor> q8(5);
    std::vector<HostRows> keep(5);
    const GgufTensor* t[5] = {};
    uint32_t type = 0;
    bool in[5] = {};
    for (int i = 0; i < 5; ++i) {
      if (i >= 3 && L.glob) break;
      const GgufTensor& g = T(p + parts[i].name);
      if (g.dims.size() != 2 || (int)g.dims[0] != E || (int)g.dims[1] != parts[i].N)
        throw std::runtime_error("unexpected tensor shape: " + p + parts[i].name);
      if (f_.find(p + std::string(parts[i].name).substr(0, strlen(parts[i].name) - 7) + ".scale")) continue;
      t[i] = float_type(g.type) ? &as_q8(g, q8[i], keep[i]) : &mat(g);
      if (i == 0) type = t[i]->type;
      in[i] = t[i]->type == type && parts[i].N % 64 == 0 && gguf_sb_bytes(type) > 0;
      if (i == 1 && !(in[0] && in[1])) return false;
    }
    if (in[3] != in[4]) in[3] = in[4] = false;  // (k and v both or neither: one visit takes them together)
    size_t bytes = 0;
    int N = 0;
    for (int i = 0; i < 5; ++i)
      if (in[i]) bytes += t[i]->nbytes, L.so[i] = N, N += parts[i].N;
    const HostRows cat = host_rows(bytes, [&] {
      std::vector<uint8_t> c(bytes);
      size_t off_b = 0;
      for (int i = 0; i < 5; ++i)
        if (in[i]) memcpy(c.data() + off_b, t[i]->data, t[i]->nbytes), off_b += t[i]->nbytes;
      return c;
    });
    L.stk.N = N, L.stk.K = E;
    L.stk.w.type = type, L.stk.w.N = N, L.stk.w.K = E, L.stk.w.role = kRoles - 1;
    L.stk.w.raw = upload_padded(type, cat.data(), cat.size(), E % 512 == 0, &L.stk.w.iq3t);
    L.stk.w.host = up_host_;
    const size_t sbr = (size_t)E / 256 * raw_padded_sb_bytes(type);
    auto view = [&](int row0, int n) -> cl_mem {
      if (!L.stk.w.raw) return nullptr;  // (dry load)
      cl_buffer_region reg{(size_t)row0 * sbr, (size_t)n * sbr + kRawSlack};  // (the slack upload_padded leaves)
      cl_int err;
      cl_mem m = clCreateSubBuffer(L.stk.w.raw, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
      CL_CHECK(err);
      mems_.push_back(m);
      host_view_note(m, L.stk.w.raw, row0);  // (a stack in host memory: the CPU's rows of it; stk3's one token too)
      return m;
    };
    for (int i = 0; i < 5; ++i) {
      if (!in[i]) continue;
      const cl_mem v = view(L.so[i], parts[i].N);
      InkMat& m = *parts[i].m;
      m.N = parts[i].N, m.K = E;
      m.w = make_weight(type, t[i]->data, t[i]->nbytes, parts[i].N, E, weight_role(p + parts[i].name), &v);
      m.w.iq3t = L.stk.w.iq3t;  // (a view of the stack: its layout)
      m.w.host = L.stk.w.host;  // (and its memory)
    }
    // (q, gate and rel: the stack's first rows when rel is in it, else q and gate)
    L.n3 = in[2] ? L.so[2] + parts[2].N : L.so[1] + parts[1].N;
    if (L.n3 < N) {
      const cl_mem v3 = view(0, L.n3);
      L.stk3.N = L.n3, L.stk3.K = E;
      L.stk3.w = L.stk.w;
      L.stk3.w.N = L.n3;
      L.stk3.w.raw = v3;
      L.stk3.w.g1k[0] = L.stk3.w.g1k[1] = L.stk3.w.guk = nullptr;  // (its own GEMV, chosen at its first launch)
    } else {
      L.stk3 = L.stk;
    }
    return true;
  }

  void load_weights_inkling() {
    const InkHp& k = ink_;
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head, HKV = hp.n_head_kv, KG = HKV * D, F = hp.n_ff_exp, NE = hp.n_expert;
    layers_.resize(hp.n_layer);  // (the engine's own per-layer state stays unused but for il)
    for (int il = 0; il < hp.n_layer; ++il) {
      layers_[il].il = il;
      if (!ink_holds(il)) continue;  // (a layer split's stage: its own layers' weights only)
      InkLayer& L = inkl_[il];
      const std::string p = "blk." + std::to_string(il) + ".";
      L.ext = L.glob ? k.ext : k.swa;
      // (the stack first: the matrices it holds are views of it; the others apart, as before)
      ink_stack_load(L, p);  // (L.so[i] >= 0: part i is in the stack; a dry load's views are null, so not by raw)
      if (L.so[0] < 0) L.q = ink_mat(p + "attn_q.weight", H * D, E);
      if (L.so[3] < 0) L.k = ink_mat(p + "attn_k.weight", KG, E);
      if (L.so[4] < 0) L.v = ink_mat(p + "attn_v.weight", KG, E);
      L.o = ink_mat(p + "attn_output.weight", E, H * D);
      if (L.so[1] < 0) L.gate = ink_mat(p + "attn_gate.weight", H * D, E);
      if (L.so[2] < 0) L.rel = ink_mat(p + "attn_rel.weight", k.nrel * H, E);
      L.sink = ink_mat(p + "attn_sink_proj.weight", H, E);
      if (L.glob) {
        L.kcp = ink_mat(p + "attn_k_conv_proj.weight", k.nc * HKV, E);
        L.vcp = ink_mat(p + "attn_v_conv_proj.weight", k.nc * HKV, E);
        for (int j = 0; j < 3; ++j) L.inorm[j] = load_vec(p + "attn_" + "qkv"[j] + "_inp_norm.weight", E);
      } else {
        L.an = load_vec(p + "attn_norm.weight", E);
      }
      if (il > 0) {  // (its queries from the tensor's size, as llama.cpp and the reference: 1 or 3)
        const uint64_t n = f_.get(p + "attn_res_query.weight").nelements();
        L.nq = (int)(n / E);
        if (n % E || (L.nq != 1 && L.nq != 3) || (L.nq == 3 && !L.glob))
          throw std::runtime_error("unexpected tensor shape: " + p + "attn_res_query.weight");
        L.res_q = load_vec(p + "attn_res_query.weight", L.nq * E);
      }
      L.ffn_res_q = load_vec(p + "ffn_res_query.weight", E);
      L.fn = load_vec(p + "ffn_norm.weight", E);
      L.q_clip = load_vec(p + "attn_q_clip.weight", H * D);
      L.rel_clip = load_vec(p + "attn_rel_clip.weight", H * k.nrel);
      L.rel_bias = load_vec(p + "attn_rel_bias.weight", L.ext * k.nrel);
      if (ink_x_planned()) L.bias_x = ink_x_bias(p + "attn_rel_bias.weight", L.ext);
      L.k_conv = load_vec(p + "attn_k_conv.weight", KG * k.nc);
      L.v_conv = load_vec(p + "attn_v_conv.weight", KG * k.nc);
      L.post_conv = load_vec(p + "attn_post_conv.weight", E * k.nc);
      L.ffn_conv = load_vec(p + "ffn_post_conv.weight", E * k.nc);
      L.router = ink_mat(p + "ffn_gate_inp.weight", NE, E, true);
      if (f_.find(p + "exp_probs_b.bias")) L.probs_b = load_vec(p + "exp_probs_b.bias", NE);
      if (f_.find(p + "ffn_gate_up_exps.scale")) L.gu_scale = load_vec(p + "ffn_gate_up_exps.scale", NE);
      if (f_.find(p + "ffn_down_exps.scale")) L.dn_scale = load_vec(p + "ffn_down_exps.scale", NE);
      // the experts' raw rows ([K][N][NE]: expert e's row n at (e N + n) row_bytes)
      auto experts = [&](const std::string& name, int N, int K, cl_mem& raw, uint32_t& type, uint64_t& rb) {
        const GgufTensor& t = f_.get(name);
        if (t.dims.size() != 3 || (int)t.dims[0] != K || (int)t.dims[1] != N || (int)t.dims[2] != NE)
          throw std::runtime_error("unexpected expert tensor " + name);
        type = t.type;
        // (ggml-org's IQ4_NL file, 2026-11-24 (#83): IQ4_NL experts in layers 0-19, Q8_0 in 20-23. The streamed path,
        //  the default, takes IQ4_NL as every MoE model's experts (the shared MoE kernels); ARC_INK_RESIDENT=1's exact
        //  experts (ink_expert_mv) read NVFP4, BF16, Q8_0 and F32 only)
        // (2026-11-24: streamed, every type the shared MoE path takes (is_w8_type: the K-quants, IQ4_XS / IQ4_NL, the
        //  IQ2 / IQ3 types, Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0, MXFP4 / NVFP4), the float ones as Q8_0 records: the Q4
        //  files most users run (Q4_K_M, UD-Q4_K_XL, IQ4_XS) were refused)
        const bool exact_ok = type == GGML_NVFP4 || type == GGML_BF16 || type == GGML_Q8_0 || type == GGML_F32;
        const bool streamed_ok = is_w8_type(type) || ExpertStore::is_float_type(type);
        if (ink_streamed_ ? !streamed_ok : !exact_ok)
          throw std::runtime_error("Inkling 2: expert type " + std::string(ggml_type_name(type)) + " (" + name + ") not supported" +
                                   (ink_streamed_ ? std::string(" (streamed experts: the K-quants, IQ types, Q4_0 to Q8_0, MXFP4 / "
                                                                "NVFP4, BF16 / F16 / F32)")
                                                  : std::string(" with ARC_INK_RESIDENT=1 (NVFP4, BF16, Q8_0, F32; every "
                                                                "quantized type streamed, the default)")));
        rb = t.nbytes / ((uint64_t)NE * N);
        // (streamed, I1.7 step 5: no raw copy on the GPU; the expert file's records instead. Their bytes for the
        //  plan, as load_moe counts them; a float type's records are Q8_0, ExpertStore::rec_type)
        if (ink_streamed_) {
          const uint32_t rt = ExpertStore::is_float_type(type) ? (uint32_t)GGML_Q8_0 : type;
          stream_bytes_ += (uint64_t)N * NE * (padded_k(K) / 256) * raw_padded_sb_bytes(rt);
          return;
        }
        // (resident only: a package's experts are in its expert file, listed here without data; streamed they are read
        //  from there)
        if (!t.data) throw std::runtime_error("Inkling 2: " + name + " has no data in this file (a package: not with ARC_INK_RESIDENT=1)");
        raw = buf(t.nbytes, t.data);
      };
      experts(p + "ffn_gate_up_exps.weight", 2 * F, E, L.gu, L.gu_type, L.gu_rb);
      experts(p + "ffn_down_exps.weight", E, F, L.dn, L.dn_type, L.dn_rb);
      // (I1.7 step 5: the engine's layer entry for layer_moe, streamed: the records' types (gate, up, down), as
      //  ExpertStore lays them out from the fused gate_up tensor; the experts' addresses come from the cache's table)
      if (ink_streamed_) {
        auto rt = [](uint32_t t) { return ExpertStore::is_float_type(t) ? (uint32_t)GGML_Q8_0 : t; };
        layers_[il].ex_type[0] = layers_[il].ex_type[1] = rt(L.gu_type);
        layers_[il].ex_type[2] = rt(L.dn_type);
      }
      if (k.loop && il >= k.start && il < k.end) {
        L.msg_q = load_vec(p + "loop_msg_query.weight", 4 * E);
        static const char* kc[4] = {"q", "k", "v", "ffn"};
        for (int c = 0; c < 4; ++c) {
          const std::string lp = p + "loop_" + kc[c] + "_ctrl_";
          L.ctrl_down[c] = ink_mat(lp + "down.weight", k.rank, 2 * E);
          L.ctrl_gain[c] = ink_mat(lp + "gain.weight", E, k.rank);
          L.ctrl_forget[c] = ink_mat(lp + "forget.weight", E, k.rank);
        }
      }
      clFinish(cl_.queue);
    }
    if (f_.find("output.scale")) throw std::runtime_error("Inkling 2: a scale on the output head is not supported yet");
    ink_tok_norm_ = load_vec("token_embd_norm.weight", E);
    ink_out_res_q_ = load_vec("output_res_query.weight", E);
    static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    ink_kv_ = buf(16, kv);
    // (split: this shard's vocabulary rows, tpv_)
    const int head_rows = tp_on() ? (int)(tpv_.second - tpv_.first) : hp.n_vocab;
    if (pp_last() && lm_head_.N != head_rows)
      throw std::runtime_error("inkling2: the output head's rows differ from vocab_size");
    ink_fast_moe_ = ink_streamed_;  // (I1.7 step 5: streamed experts through layer_moe; else I1.5's exact experts)
    // the cache slots: K / V (f16) at the slot's capacity, the conv states (zeroed by ink_reset)
    inks_.assign(k.nslot, InkSlot());
    const int swa_cap = swa_ring_cap(ctx, max_chunk, 0);
    // (the conv states as sub-buffers of one arena, 256-byte aligned, I2 step 6: DSpark's verification moves all of
    //  them on in one launch, ink_conv_commit. The same buffers to the kernels as before)
    const int ch[4] = {KG, KG, E, E};
    ink_conv_off_.assign((size_t)k.nslot * 4, 0);
    size_t off = 0;
    for (int s = 0; s < k.nslot; ++s)
      for (int c = 0; c < 4; ++c) {
        ink_conv_off_[(size_t)s * 4 + c] = off;
        off += ((size_t)ch[c] * (k.nc - 1) * 4 + 255) / 256 * 256;
      }
    ink_conv_arena_ = buf(off);
    for (int s = 0; s < k.nslot; ++s) {
      InkSlot& S = inks_[s];
      S.ip = ink_layer_phys(s);
      S.held = ink_holds(S.ip);
      for (int c = 0; c < 4; ++c) S.conv[c] = ink_sub(ink_conv_arena_, ink_conv_off_[(size_t)s * 4 + c], (size_t)ch[c] * (k.nc - 1) * 4);
      if (!S.held) continue;  // (a layer split: another GPU's layer, no K / V here)
      S.cap = inkl_[S.ip].glob ? ctx : swa_cap;
      S.kc = buf((size_t)S.cap * KG * 2);
      S.vc = buf((size_t)S.cap * KG * 2);
      // (ink_attn_x multiplies whole spans of 16 keys, those past the last row's at weight 0: no NaN may lie there)
      if (ink_x_planned()) fill(S.kc, (size_t)S.cap * KG * 2), fill(S.vc, (size_t)S.cap * KG * 2);
    }
    ink_reset();
    if (!opt.dspark.empty()) load_dspark(opt.dspark);  // (I2 step 6: zero/engine_dspark.h)
  }
  cl_mem ink_tok_norm_ = nullptr, ink_out_res_q_ = nullptr;

  // GPU bytes of a c-token context: the slots' K / V (the global layers' slots hold c positions, the sliding ones a
  // ring), by the formulas of load_weights_inkling
  size_t ink_ctx_cache_bytes(int c) const {
    size_t n = 0;
    const int swa_cap = swa_ring_cap(c, max_chunk, 0);
    for (int s = 0; s < ink_.nslot; ++s)
      if (ink_holds(ink_layer_phys(s)))  // (a layer split's stage: its own layers' slots)
        n += (size_t)(inkl_[ink_layer_phys(s)].glob ? c : swa_cap) * hp.n_head_kv * hp.head_dim * 2 * 2;
    return n;
  }

  // (I2 step 3, 2026-11-24) the prompt chunk by GPU kind (docs/inkling2.md, I2 step 3): iGPUs 512; discrete cards by
  // memory, 8,192 from 30 GiB (the Pro B70 / B65's 32), 4,096 from 22 GiB (the B60's 24), else 2,048 (the A770's 16, the
  // B580's 12); then the expert cache's room first: halved (not below 2,048) while the file's tensors and the chunk's
  // buffers would take over 92 % of the card, so a larger chunk never pushes experts out of the cache. --chunk decides
  // when given. The row bytes: alloc_inkling's buffers of a row and the shared MoE ones (aq_, mh_, my_: NU slots a row);
  // an estimate, counted the same way on every card
  uint64_t ink_row_bytes() const {
    const uint64_t E = hp.n_embd, HD = (uint64_t)hp.n_head * hp.head_dim, KG = (uint64_t)hp.n_head_kv * hp.head_dim,
                   F = hp.n_ff_exp, NU = hp.n_expert_used;
    const uint64_t maxb = (hp.n_layer + std::max(ink_.block, 1) - 1) / std::max(ink_.block, 1) + 1;
    uint64_t fl = (21 + 2 * maxb) * E + 3 * HD + 4 * KG + (uint64_t)ink_.nrel * hp.n_head + hp.n_head + hp.n_expert;
    if (!ink_streamed_) fl += NU * (3 * F + E);  // (the exact path's ink_gu_ / ink_act_ / ink_de_)
    fl += NU * (2 * F + E);                      // (the shared MoE path's slots)
    return fl * 4 + 2 * E;                       // (+ the int8 activations)
  }
  int ink_chunk_default() const {
    if (zrt::integrated()) return ink_chunk_igpu();
    const uint64_t mem = zrt::D().global_mem;
    int c = mem >= (30ull << 30) ? 8192 : mem >= (22ull << 30) ? 4096 : 2048;
    uint64_t w = 0;
    for (const GgufTensor& t : f_.tensors) w += t.nbytes;
    while (c > 2048 && (double)(w + (uint64_t)c * ink_row_bytes()) > 0.92 * (double)mem) c /= 2;
    return c;
  }
  // An integrated GPU's chunk (2026-12-02, by default; ARC_INK_CHUNK_AUTO=0: 512 as before): 4,096, with the prompt's
  // experts through the decode + GEMM path (ink_moe_gemm_on, chunks from ARC_INK_MOE_GEMM_MIN rows): each expert decoded
  // once a chunk, not every 16 tokens. The laptop's 125H (32 GB), Inkling 2 Mini UD-IQ4_XS, against chunk 512 per tile:
  // pp4096 122 -> 189 tok/s, pp16384 91 -> 118-130; every expert still in the cache there (at 8192 85 %, and slower).
  // 4,096 on every iGPU whatever its memory (the user: "just make it 4096, we'll ask users to test"): on a smaller one
  // the experts the chunk's buffers leave no room for are read from the RAM tier. Never longer than the context needs
  // (the smallest power of two from 512 that holds it). --chunk N still sets it outright. The start line says the chunk.
  // (from fix/ink-chunk-igpu-r, opt-in there, 11-29, sized to keep every expert in the cache; its per-tile path alone
  //  gained nothing from bigger chunks)
  int ink_chunk_igpu() const {
    static const int env = getenv("ARC_INK_CHUNK_AUTO") ? (atoi(getenv("ARC_INK_CHUNK_AUTO")) != 0 ? 1 : 0) : -1;
    if (env == 0) return 512;
    int c = 4096;
    while (c > 512 && ctx > 0 && c / 2 >= ctx) c /= 2;
    // (once an engine, not for a dry plan: a server that loads again with another context says its chunk again; the
    //  Researcher's review of the merge, 2026-12-02, a process-wide flag said only the first engine's)
    if (!opt.dry && !ink_chunk_said_ && (ink_chunk_said_ = true))
      zlog::eprintf("inferzero: Inkling 2 on an integrated GPU: chunk %d, the prompt's experts through decode + GEMM from "
                    "1,024 rows (%s; ARC_INK_CHUNK_AUTO=0: 512 per tile)\n",
                    c, c < 4096 ? "the context's length" : "~0.5 MB a chunk token more than at 512");
    return c;
  }

  void alloc_inkling() {
    const size_t M = max_chunk;
    const InkHp& k = ink_;
    const int E = hp.n_embd, HD = hp.n_head * hp.head_dim, KG = hp.n_head_kv * hp.head_dim, F = hp.n_ff_exp;
    const int NU = hp.n_expert_used, NE = hp.n_expert;
    auto f = [&](size_t per_row) { return buf(M * per_row * 4); };
    ink_cur_ = f(E);
    for (int j = 0; j < 3; ++j) ink_in_[j] = f(E);
    // (2026-12-02: the attention's rows (q, gate, the output, k / v as projected and convolved, the relative weights)
    //  live only from the projections to the o projection, ink_layer; the experts' outputs my_ only from the expert
    //  GEMMs to their combine (layer_moe's moe_combine or ink_moe_out, later in the same ink_layer). Never at the same
    //  time, so the attention's rows sit in my_'s buffer (moe_yb_, alloc_buffers; Qwen's conv_out_ / o_ / qrope_ there
    //  are not Inkling's): ~55 KB a chunk token less, the same values. Separate buffers where it is too small)
    const size_t a_rows[8] = {(size_t)HD, (size_t)HD, (size_t)HD, (size_t)KG, (size_t)KG, (size_t)KG, (size_t)KG,
                              (size_t)k.nrel * hp.n_head};
    size_t a_off[8], a_end = 0;
    for (int i = 0; i < 8; ++i) a_off[i] = a_end, a_end += (M * a_rows[i] * 4 + 255) / 256 * 256;
    cl_mem* a_dst[8] = {&ink_q_, &ink_g_, &ink_att_, &ink_k0_, &ink_v0_, &ink_kc_, &ink_vc_, &ink_r_};
    static const bool no_share = getenv("ARC_INK_ATTN_OWN") && atoi(getenv("ARC_INK_ATTN_OWN")) != 0;  // (A/B)
    // (on the size, not the pointer: a dry plan's buf() returns no buffer, and the plan must count the sharing as the
    //  real load makes it; ink_sub returns nullptr when dry. The Researcher's review of be74cfd2)
    const bool shared = moe_yb_bytes_ > 0 && a_end <= moe_yb_bytes_ && !no_share;
    for (int i = 0; i < 8; ++i) *a_dst[i] = shared ? ink_sub(moe_yb_, a_off[i], M * a_rows[i] * 4) : f(a_rows[i]);
    ink_s_ = f(hp.n_head);
    {  // (the stacked projections' one-token output and each layer's views of it, ink_stack_load)
      size_t nmax = 0;
      for (const InkLayer& L : inkl_) nmax = std::max(nmax, (size_t)L.stk.N);
      if (nmax) {
        ink_stk_out_ = buf(nmax * 4);
        const int pn[5] = {HD, HD, k.nrel * hp.n_head, KG, KG};
        for (InkLayer& L : inkl_)
          for (int i = 0; i < 5; ++i)
            if (L.so[i] >= 0) L.sv[i] = ink_sub(ink_stk_out_, (size_t)L.so[i] * 4, (size_t)pn[i] * 4);
      }
    }
    ink_attn_dec_alloc();  // (ARC_INK_ATTN_DEC=1: its parts and counters, once)
    ink_kd_ = f((size_t)k.nc * hp.n_head_kv); ink_vd_ = f((size_t)k.nc * hp.n_head_kv);
    ink_ao_ = f(E); ink_tmp_ = f(std::max(E, KG)); ink_xm_ = f(E); ink_mo_ = f(E);
    ink_mix_ = f(3 * (size_t)E);
    ink_mixs_ = buf(kInkMixRows * 5 * 16 * 4);  // (ink_mix_sums: up to 16 states + 4 queries x 16 a row)
    {  // (one token's padded rows, K up to 2E: the deferred norms' second input, ink_control3's inputs 1 and 2)
      const size_t R = kInkQ2Rows, K2 = 2 * (size_t)E;
      ink_aq2_ = buf(R * K2), ink_asc2_ = buf(R * (K2 / 32) * 4), ink_absum2_ = buf(R * (K2 / 16) * 2);
      ink_aq3_ = buf(R * K2), ink_asc3_ = buf(R * (K2 / 32) * 4), ink_absum3_ = buf(R * (K2 / 16) * 2);
      ink_cg2_ = buf(R * K2 * 4), ink_cg3_ = buf(R * K2 * 4);
      ink_lo2_ = buf(R * std::max(k.rank, 1) * 4), ink_lo3_ = buf(R * std::max(k.rank, 1) * 4);
    }
    ink_msgs_ = f(4 * (size_t)E);
    ink_cg_ = f(2 * (size_t)E);
    ink_lo_ = f(std::max(k.rank, 1));
    ink_gain_ = f(E); ink_fgt_ = f(E);
    ink_rl_ = f(NE);
    ink_ids_ = f(NU); ink_w_ = f(NU);
    // (the exact path's expert rows: one row's worth when streamed, where layer_moe's buffers serve; I2 step 3, ~35 %
    //  of a chunk row on the real model)
    auto fx = [&](size_t per_row) { return ink_streamed_ ? buf(per_row * 4) : f(per_row); };
    ink_gu_ = fx((size_t)NU * 2 * F); ink_act_ = fx((size_t)NU * F); ink_de_ = fx((size_t)NU * E);
    // the blocks: one per attn_res block of the layers before the output (the prelude's, a pass's, the epilogue's)
    ink_maxb_ = (hp.n_layer + k.block - 1) / k.block + 1;
    if (ink_maxb_ + 1 > 16) throw std::runtime_error("inkling2: more residual blocks than the mix holds (16)");
    ink_blocks_ = f((size_t)ink_maxb_ * E);
    ink_bank_ = f((size_t)ink_maxb_ * E);
    ink_bank_out_ = f(E);
    ink_prelude_ = f(E);
    ink_blockv_.assign(ink_maxb_, nullptr);
    for (int b = 0; b < ink_maxb_; ++b) ink_blockv_[b] = ink_sub(ink_blocks_, (size_t)b * M * E * 4, M * E * 4);
    ink_swaps_ = 0, ink_sin_ = nullptr, ink_chain_nb_ = -1;
    ink_dummy_ = buf(64);
    if (dsp_) dsp_alloc();  // (DSpark: its buffers and caches, zero/engine_dspark.h)
    // (I1.7 step 4: the shared MoE kernels' tables where a layer's file has none: the gate-up / down scales 1, the
    //  selection bias 0; NE floats each)
    {
      std::vector<float> one((size_t)NE, 1.0f), zero((size_t)NE, 0.0f);
      ink_ones_ = buf((size_t)NE * 4, one.data());  // (with their data: a dry run (--ctx auto, the model list) allocates nothing)
      ink_zeros_ = buf((size_t)NE * 4, zero.data());
    }
  }

  // the conv states to zero (a new sequence; llama.cpp's recurrent state starts at zero)
  void ink_reset() {
    const int E = hp.n_embd, KG = hp.n_head_kv * hp.head_dim;
    const int ch[4] = {KG, KG, E, E};
    for (auto& S : inks_)
      for (int c = 0; c < 4; ++c)
        if (S.conv[c]) fill(S.conv[c], (size_t)ch[c] * (ink_.nc - 1) * 4);
    dsp_cn_ = 0;  // (DSpark: its context starts again with the sequence)
  }

  // ---- snapshots (the server's prefix cache, Engine::snapshot / restore)
  // A snapshot at position p holds the conv arena and the drafter's feature row (GPU copies, ~4 MB on Inkling 2
  // Mini), and the sliding rings' window before p: the 40 sliding slots' K / V and the drafter's sliding layers,
  // positions [p - W, p). The global slots keep every position, as Qwen's caches. The window is copied to host
  // memory only when a pass is about to overwrite it (ink_ring_guard; ~168 MB on Inkling 2 Mini at a window of
  // 1,024): a turn whose answer and next prompt stay within the rings' spare chunk never copies it
  // rings (Engine::att_guard)
  size_t ink_conv_bytes() const {  // (the arena's bytes, by load_weights_inkling's layout)
    const int E = hp.n_embd, KG = hp.n_head_kv * hp.head_dim, ch[4] = {KG, KG, E, E};
    size_t n = 0;
    for (int c = 0; c < 4; ++c) n += ((size_t)ch[c] * (ink_.nc - 1) * 4 + 255) / 256 * 256;
    return n * ink_.nslot;
  }
  int ink_window() const { return std::max(hp.n_swa, dsp_ ? dsp_win_ : 0); }
  int ink_ring_cap() const {  // (the smallest sliding ring: the target's slots, the drafter's layers)
    int c = ctx;
    for (const auto& S : inks_)
      if (S.held && !inkl_[S.ip].glob) c = std::min(c, S.cap);
    for (const auto& L : dsp_l_)
      if (L.local) c = std::min(c, L.cap);
    return c;
  }
  int ink_ring_lo(int p) const { return std::max(0, p - ink_window()); }
  // the rings still hold [p - W, p) of this sequence
  bool ink_ring_intact(int p) const {
    const int lo = ink_ring_lo(p);
    if (lo >= p) return true;
    if (swa_lo_ > 0 && lo < swa_lo_) return false;  // (below it the slots hold an abandoned sequence: ink_restore)
    return written_hi_ - ink_ring_cap() <= lo;
  }
  struct InkSeg {
    cl_mem b;
    size_t off, n;
  };
  std::vector<InkSeg> ink_ring_segs(int p) const {
    std::vector<InkSeg> v;
    const int lo = ink_ring_lo(p), n = p - lo;
    if (n <= 0) return v;
    // (the caches are per KV head, [nkv][cap][D] (ops_inkling.cl ink_kv_store): a window is one run a head, two
    //  where it wraps)
    const size_t rb = (size_t)hp.head_dim * 2;
    auto add = [&](cl_mem b, int cap, int nkv) {
      const int a = lo % cap, n1 = std::min(n, cap - a);
      for (int h = 0; h < nkv; ++h) {
        const size_t base = (size_t)h * cap * rb;
        v.push_back({b, base + (size_t)a * rb, (size_t)n1 * rb});
        if (n1 < n) v.push_back({b, base, (size_t)(n - n1) * rb});
      }
    };
    for (const auto& S : inks_)
      if (S.held && !inkl_[S.ip].glob) { add(S.kc, S.cap, hp.n_head_kv); add(S.vc, S.cap, hp.n_head_kv); }
    for (const auto& L : dsp_l_)
      if (L.local) { add(L.kc, L.cap, dsp_HKV_); add(L.vc, L.cap, dsp_HKV_); }
    return v;
  }
  void ink_ring_read(int p, std::vector<std::vector<uint8_t>>& out) {
    const auto segs = ink_ring_segs(p);
    out.resize(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) {
      out[i].resize(segs[i].n);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, segs[i].b, CL_FALSE, segs[i].off, segs[i].n, out[i].data(), 0, nullptr, nullptr));
    }
    clFinish(cl_.queue);
  }
  bool ink_ring_write(int p, const std::vector<std::vector<uint8_t>>& in) {
    const auto segs = ink_ring_segs(p);
    if (segs.size() != in.size()) return false;
    for (size_t i = 0; i < segs.size(); ++i)  // (every size first: nothing written when one does not match)
      if (segs[i].n != in[i].size()) return false;
    for (size_t i = 0; i < segs.size(); ++i)
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, segs[i].b, CL_FALSE, segs[i].off, segs[i].n, in[i].data(), 0, nullptr, nullptr));
    clFinish(cl_.queue);
    return true;
  }
  // before a pass writes [pos, pos + T): a snapshot whose window those writes would overwrite gets its copy now
  void ink_ring_guard(int T) {
    const int cap = ink_ring_cap();
    for (Snap& s : snaps_) {
      if (s.pos < 0 || !s.ring_want || s.ring_ok) continue;
      if (pos + T - 1 - cap < ink_ring_lo(s.pos)) continue;  // (not reached yet)
      s.ring_want = false;
      if (!ink_ring_intact(s.pos)) continue;  // (gone)
      ink_ring_read(s.pos, s.ring);
      s.ring_ok = true;
    }
  }
  void ink_snapshot(Snap& s) {
    const size_t cb = ink_conv_bytes(), fb = (size_t)hp.n_embd * 4;
    if (s.conv.empty()) s.conv = {buf(cb), buf(fb)};
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, ink_conv_arena_, s.conv[0], 0, 0, cb, 0, nullptr, nullptr));
    if (dsp_feat_) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, dsp_feat_, s.conv[1], 0, 0, fb, 0, nullptr, nullptr));
    s.pos = pos;
    s.ink_dcn = dsp_cn_;
    s.ring.clear();
    s.ring_ok = false;
    s.ring_want = ink_ring_intact(pos);  // (a sequence restored below its rings' copy: none to take)
  }
  // the state back to s (its window from the host copy, or still in the rings); false and nothing changed otherwise
  bool ink_restore(Snap& s) {
    if (s.ring_ok) {
      if (!ink_ring_write(s.pos, s.ring)) return false;
      written_hi_ = s.pos;  // (the ring slots past it hold the abandoned positions: never taken as this sequence's)
      swa_lo_ = ink_ring_lo(s.pos);  // (the rings hold [p - W, p) of this sequence now: the floor is there, lower or higher than before)
    } else if (!s.ring_want || !ink_ring_intact(s.pos)) {
      return false;
    }
    const size_t cb = ink_conv_bytes(), fb = (size_t)hp.n_embd * 4;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, s.conv[0], ink_conv_arena_, 0, 0, cb, 0, nullptr, nullptr));
    if (dsp_feat_) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, s.conv[1], dsp_feat_, 0, 0, fb, 0, nullptr, nullptr));
    pos = s.pos;
    dsp_cn_ = s.ink_dcn;
    last_drafts_.clear();
    return true;
  }
  // the host snapshot (the system prompt's end): everything in host memory at once
  void ink_snapshot_host() {
    hsnap_ = HostSnap();
    hsnap_.S = {read_buf(ink_conv_arena_, ink_conv_bytes())};
    if (dsp_feat_) hsnap_.S.push_back(read_buf(dsp_feat_, (size_t)hp.n_embd * 4));
    hsnap_.ring.clear();
    if (!ink_ring_intact(pos)) return;  // (no window to copy: no host snapshot)
    ink_ring_read(pos, hsnap_.ring);
    hsnap_.ink_dcn = dsp_cn_;
    hsnap_.pos = pos;
  }
  bool ink_restore_host() {
    if (hsnap_.S.size() != (dsp_feat_ ? 2u : 1u) || !ink_ring_write(hsnap_.pos, hsnap_.ring)) return false;
    written_hi_ = hsnap_.pos;
    swa_lo_ = ink_ring_lo(hsnap_.pos);  // (as ink_restore)
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ink_conv_arena_, CL_TRUE, 0, hsnap_.S[0].size(), hsnap_.S[0].data(), 0, nullptr, nullptr));
    if (dsp_feat_)
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_feat_, CL_TRUE, 0, hsnap_.S[1].size(), hsnap_.S[1].data(), 0, nullptr, nullptr));
    pos = hsnap_.pos;
    dsp_cn_ = hsnap_.ink_dcn;
    last_drafts_.clear();
    return true;
  }

  // ---- launches
  // (loc: the caller's line for ARC_GEMM_PLAN=1, zero/gemm_plan.h)
  void ink_run1(const char* name, cl_kernel kk, size_t n,  // (element-wise kernels: any size, bounds-checked)
                const std::source_location loc = std::source_location::current()) {
    size_t gws[1] = {(n + 63) / 64 * 64}, lws[1] = {64};
    run(name, kk, 1, gws, lws, loc);
  }
  void ink_rung(const char* name, cl_kernel kk, size_t groups, size_t ls,  // (one work-group per row / token)
                const std::source_location loc = std::source_location::current()) {
    size_t gws[1] = {groups * ls}, lws[1] = {ls};
    run(name, kk, 1, gws, lws, loc);
  }
  cl_kernel ink_k(const char* name, const std::string& more = "") {
    return kernel("ops", "-DINK_LS=256 -DINK_D=" + std::to_string(hp.head_dim) + " -DINK_EXT=1024" + more, name);
  }
  // The norms' and ink_mix_sums / _out's kernels for T rows: with few barriers (ops_inkling.cl -DINK_E) for up to
  // kInkMixRows rows where the GPU kind's ink_sums or ARC_INK_SUMS=1 says so, bit for bit; =0: as before. A prompt
  // chunk has the threads busy with other rows while one waits, and gained nothing (a 245K's iGPU: 0.4 % slower)
  cl_kernel ink_ks(const char* name, int T) {
    static const int v = getenv("ARC_INK_SUMS") ? atoi(getenv("ARC_INK_SUMS")) : -1;
    const bool on = T <= kInkMixRows && (v >= 0 ? v != 0 : gemm_defaults().ink_sums) && hp.n_embd % 256 == 0;
    return ink_k(name, on ? " -DINK_E=" + std::to_string(hp.n_embd) : std::string());
  }
  // ink_mm_f32_sg's options: ARC_INK_F32_AHEAD=1 / 0, else the GPU kind's (GpuDefaults::ink_f32_ahead), bit for bit
  const char* ink_f32_defs() const {
    static const int v = getenv("ARC_INK_F32_AHEAD") ? atoi(getenv("ARC_INK_F32_AHEAD")) : -1;
    return (v >= 0 ? v != 0 : gemm_defaults().ink_f32_ahead) ? " -DINK_F32_AHEAD" : "";
  }
  // ARC_INK_SG: a prompt chunk's small steps with one 16-lane sub-group a row (ops_inkling.cl -DINK_SGF), the same
  // values bit for bit. A sum of 1 the row clips and the K / V store (ink_rows_kv_sg), 2 the controllers' gates
  // (ink_ctrl_fused_sg); 0 none. The default: the GPU kind's ink_sg (zero/gemm/kind_defaults.h)
  int ink_sg_steps() const {
    static const int v = getenv("ARC_INK_SG") ? atoi(getenv("ARC_INK_SG")) : -1;
    return v >= 0 ? v : gemm_defaults().ink_sg;
  }
  // (one sub-group a row: rows rounded up to whole work-groups of 8, the spare ones return at once)
  void ink_run_sg(const char* name, cl_kernel kk, size_t rows,
                  const std::source_location loc = std::source_location::current()) {
    size_t gws[1] = {(rows + 7) / 8 * 128}, lws[1] = {128};
    run(name, kk, 1, gws, lws, loc);
  }
  // y[T][N] = M x[T][K]
  // (I2 step 1, 2026-11-24: reuse = x is the input the last quantized ink_mm took, unchanged since, with the same K:
  //  its aq_ / asc_ rows are reused instead of quantizing x again. The same int8 rows and scales: bit for bit. The
  //  caller says so; ink_q_x_ / ink_q_k_ only guard against a reuse after another input was quantized)
  cl_mem ink_q_x_ = nullptr;
  int ink_q_k_ = 0;
  void ink_mm(const char* name, const InkMat& m, cl_mem x, cl_mem y, int T, int Mp, bool reuse = false) {
    if (m.f) {
      // (I2 step 2: one sub-group an output where K is long enough to share: ink_mm_f32_sg; ARC_INK_F32SG=0 the
      //  one work-item an output of before. Another sum order: KL-checked)
      static const int f32sg_env = getenv("ARC_INK_F32SG") ? atoi(getenv("ARC_INK_F32SG")) : -1;
      const int f32sg = f32sg_env >= 0 ? f32sg_env : gemm_defaults().ink_f32sg;
      const bool sg = f32sg != 0;
      // (2, 2026-12-15, the default on the kinds that measured it, GpuDefaults::ink_f32sg: prompt chunks of more than 8
      //  rows through the shared layer's f32 strategy, as Qwen's MoE router (engine_moe.h): gemv_bf16 at 4 rows x 4
      //  tokens a sub-group. The sinks and the router; one token and the drafts' rows keep ink_mm_f32_sg. Another sum
      //  order: KL-checked)
      if (f32sg == 2 && T > 8 && m.K >= 256) {
        gemm::F32In a;
        a.in = x, a.ld_in = m.K, a.K = m.K, a.w = m.f, a.wtype = GGML_F32, a.N = m.N, a.C = y, a.ldc = m.N;
        a.T = T, a.Mp = Mp, a.tiles_from = INT_MAX;
        linear_f32(name, a);
        return;
      }
      linear_f32(name, [&] {
        if (sg && m.K >= 256) {
          // (the router's one token with the experts' routing in its epilogue: ink_layer, gemv.h MRouteEpi)
          const bool mr = mroute_.armed && T == 1;
          cl_kernel ks = ink_k("ink_mm_f32_sg", ink_f32_defs() + (mr ? " -DMROUTE" + mroute_.defs : std::string()));
          set_args(ks, 0, m.f, x, y, m.N, m.K, T);
          if (mr) mroute_args(ks, 6, mroute_.il);
          size_t gws[1] = {((size_t)m.N * T * 16 + 63) / 64 * 64}, lws[1] = {64};
          run(name, ks, 1, gws, lws);
          return;
        }
        cl_kernel kk = ink_k("ink_mm_f32");
        set_args(kk, 0, m.f, x, y, m.N, m.K, T);
        ink_run1(name, kk, (size_t)m.N * T);
      });
      return;
    }
    const int a32 = 1;  // (per-32 scales: the activations of a reference check)
    if (!(reuse && ink_q_x_ == x && ink_q_k_ == m.K)) quant_rows(x, m.K, Mp, T, a32);
    ink_q_x_ = x, ink_q_k_ = m.K;
    linear(name, m.w, Mp, y, m.N, 0, 0, a32 != 0);
  }
  void ink_rmsnorm(cl_mem x, int xstride, cl_mem w, cl_mem out, int T) {
    cl_kernel kk = ink_k("ink_rmsnorm");
    int E = hp.n_embd;
    float eps = hp.eps;
    set_args(kk, 0, x, xstride, w, out, E, eps);
    ink_rung("ink_rmsnorm", kk, T, 256);
  }
  // (I2 step 1: the norm and the next GEMM's quantization of its rows in one launch; out's rows then count as
  //  quantized for ink_mm's reuse. ARC_INK_FUSE=0: the two launches)
  void ink_rmsnorm_q(cl_mem x, int xstride, cl_mem w, cl_mem out, int T, int Mp) {
    static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
    const int E = hp.n_embd;
    if (unfused || E % 256) {
      ink_rmsnorm(x, xstride, w, out, T);
      quant_rows(out, E, Mp, T, 1);
    } else {
      cl_kernel kk = ink_ks("ink_rmsnorm_quant", T);
      int EE = E, xs = xstride, MM = Mp, TT = T, a32 = 1;
      float eps = hp.eps;
      set_args(kk, 0, x, xs, w, out, EE, eps, MM, TT, aq_, asc_, absum_, a32);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      run("ink_rmsnorm_quant", kk, 2, gws, lws);
      h8_last_K_ = -1;  // (as quant_rows)
    }
    ink_q_x_ = out, ink_q_k_ = E;
  }
  void ink_add(cl_mem a, cl_mem b, cl_mem out, int n) {
    cl_kernel kk = ink_k("ink_add");
    set_args(kk, 0, a, b, out, n);
    ink_run1("ink_add", kk, n);
  }
  void ink_copy(cl_mem src, size_t src_off, cl_mem dst, size_t dst_off, size_t bytes) {
    // (a copy kernel, not clEnqueueCopyBuffer: no cut of the immediate list at every block's first layer and loop pass,
    //  so the step's kernels stay in fewer segments; the same words, bit for bit; design-step-waits.md step 1)
    const zrt::WhyDefault why_("Inkling: ink_copy");  // (ARC_LAUNCH_STATS: its cut by cause, if one falls back)
    copy_k(src, src_off, dst, dst_off, bytes);
  }
  // out[t][j] = the mix of the blocks (nb of them, each M x E apart in `blocks`) and cur with q's nq queries
  // (sep: 0 out as [T][nq][E]; 1 query j into outs[j]; 2 the one query into outs[0..2], ops_inkling.cl)
  void ink_mix(cl_mem blocks, int nb, cl_mem cur, cl_mem q, int nq, cl_mem out, int T, int sep = 0,
               cl_mem out1 = nullptr, cl_mem out2 = nullptr) {
    int64_t bs = (int64_t)max_chunk * hp.n_embd;
    int E = hp.n_embd, sp = sep;
    // (2026-12-12, skipzx-lab, #171: a few rows in two launches on every GPU, ink_mix_sums / ink_mix_out
    //  (ops_inkling.cl): the same values bit for bit; generation +4.4 % on the 125H, +11 % on an A770)
    if (T <= kInkMixRows) {
      const int S = nb + 1, R = S + nq * S;
      cl_kernel ks = ink_ks("ink_mix_sums", T);
      set_args(ks, 0, blocks ? blocks : ink_dummy_, nb, bs, cur, q, nq, E, ink_mixs_);
      size_t gws[2] = {(size_t)R * 256, (size_t)T}, lws[2] = {256, 1};
      run("ink_mix_sums", ks, 2, gws, lws);
      cl_kernel ko = ink_ks("ink_mix_out", T);
      set_args(ko, 0, blocks ? blocks : ink_dummy_, nb, bs, cur, nq, out, E, out1 ? out1 : ink_dummy_,
               out2 ? out2 : ink_dummy_, sp, ink_mixs_);
      size_t gwo[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lwo[2] = {256, 1};
      run("ink_mix_out", ko, 2, gwo, lwo);
      return;
    }
    // (the sums of several states behind one barrier, ink_mix_batch, the same values; ARC_INK_MIX_BATCH=1 / 0, unset
    //  the kind's, gemm::GpuDefaults::ink_mix_batch)
    static const int be = getenv("ARC_INK_MIX_BATCH") ? (atoi(getenv("ARC_INK_MIX_BATCH")) != 0 ? 1 : 0) : -1;
    const bool batch = be >= 0 ? be == 1 : gemm_defaults().ink_mix_batch;
    cl_kernel kk = ink_k(batch && nq <= 4 ? "ink_mix_batch" : "ink_mix");
    set_args(kk, 0, blocks ? blocks : ink_dummy_, nb, bs, cur, q, nq, out, E, out1 ? out1 : ink_dummy_,
             out2 ? out2 : ink_dummy_, sp);
    ink_rung("ink_mix", kk, T, 256);
  }
  void ink_take(cl_mem src, int nq, int j, cl_mem out, int T) {
    cl_kernel kk = ink_k("ink_take");
    int E = hp.n_embd;
    set_args(kk, 0, src, nq, j, out, E, T);
    ink_run1("ink_take", kk, (size_t)E * T);
  }
  // llama's convolve over the chunk with the slot's state, then the state moved on (out != cur)
  // (add: then add = add + out, ink_add's step; one token in the same launch)
  // (save: DSpark's verification pass, I2 step 6: the inputs kept there and the state left as it was;
  //  ink_conv_commit moves it on by the accepted rows after the pass)
  void ink_conv(cl_mem cur, cl_mem w, cl_mem dyn, cl_mem state, cl_mem out, int C, int T, cl_mem add = nullptr,
                cl_mem save = nullptr) {
    cl_kernel kk = ink_k("ink_conv");
    int has = dyn ? 1 : 0, nh = hp.n_head_kv, NC = ink_.nc;
    float sc = 1.0f / std::sqrt((float)((dyn ? 2 : 1) * NC + 1));
    static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
    if (save) {
      int hs = 1;
      set_args(kk, 0, cur, w, dyn ? dyn : ink_dummy_, has, nh, state, out, C, T, NC, sc, save, hs);
      ink_run1("ink_conv", kk, (size_t)C * T);
      if (add) ink_add(add, out, add, C * T);
      return;
    }
    if (T == 1 && !unfused) {  // (I2 step 1: one token, the conv and its state's move in one launch)
      cl_kernel k1 = ink_k("ink_conv1");
      int ha = add ? 1 : 0;
      set_args(k1, 0, cur, w, dyn ? dyn : ink_dummy_, has, nh, state, out, C, NC, sc, add ? add : ink_dummy_, ha);
      ink_run1("ink_conv1", k1, C);
      return;
    }
    int hs0 = 0;
    set_args(kk, 0, cur, w, dyn ? dyn : ink_dummy_, has, nh, state, out, C, T, NC, sc, ink_dummy_, hs0);
    ink_run1("ink_conv", kk, (size_t)C * T);
    cl_kernel ks = ink_k("ink_conv_state");
    set_args(ks, 0, cur, state, C, T, NC);
    ink_run1("ink_conv_state", ks, C);
    if (add) ink_add(add, out, add, C * T);
  }
  // a block's first layer (2026-12-03): the conv into out, the new stream, and the stream as the layer started (sin)
  // pushed to its block (keep), after the block's old value is moved to chain (the loop's bank) when chain is given.
  // One launch where the copies were three (ink_conv1k / ink_convk); DSpark's verification pass (save) by the copies
  // and ink_conv. The same words either way
  void ink_conv_push(cl_mem cur, cl_mem w, cl_mem state, cl_mem out, int C, int T, cl_mem sin, cl_mem keep,
                     cl_mem chain, cl_mem save) {
    if (save) {
      if (chain) ink_copy(keep, 0, chain, 0, (size_t)C * T * 4);
      ink_copy(sin, 0, keep, 0, (size_t)C * T * 4);
      ink_conv(cur, w, nullptr, state, out, C, T, nullptr, save);
      return;
    }
    int has = 0, nh = hp.n_head_kv, NC = ink_.nc, mode = chain ? 2 : 1;
    float sc = 1.0f / std::sqrt((float)(NC + 1));
    static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
    cl_mem ch = chain ? chain : ink_dummy_;
    if (T == 1 && !unfused) {
      cl_kernel k1 = ink_k("ink_conv1k");
      set_args(k1, 0, cur, w, ink_dummy_, has, nh, state, out, C, NC, sc, sin, keep, ch, mode);
      ink_run1("ink_conv1", k1, C);  // (the same profile name: --prof compares them directly)
      return;
    }
    cl_kernel kk = ink_k("ink_convk");
    set_args(kk, 0, cur, w, ink_dummy_, has, nh, state, out, C, T, NC, sc, sin, keep, ch, mode);
    ink_run1("ink_conv", kk, (size_t)C * T);
    cl_kernel ks = ink_k("ink_conv_state");
    set_args(ks, 0, cur, state, C, T, NC);
    ink_run1("ink_conv_state", ks, C);
  }
  // (2026-12-14: one token's controllers of inputs 0, 1 and 2 (separate x) in two launches where they were six: the
  //  norms and quantizations (ink_rms2_quant3) into their own cg / int8 rows, the three ctrl_down GEMVs with aq_ /
  //  asc_ / absum_ pointing at each input's rows in turn, then gain, forget and apply of all three (ink_ctrl_fused3).
  //  Each value as ink_control's. False where that form does not apply: the caller runs ink_control three times)
  bool ink_control3(const InkLayer& L, cl_mem const x[3], int T, int Mp) {
    const int E = hp.n_embd;
    static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
    if (unfused || T != 1 || Mp > kInkQ2Rows || (2 * E) % 256) return false;
    if (x[0] == x[1] || x[1] == x[2] || x[0] == x[2]) return false;
    const int KR = L.ctrl_gain[0].K;
    for (int c = 0; c < 3; ++c)
      if (L.ctrl_down[c].f || !L.ctrl_gain[c].f || !L.ctrl_forget[c].f || L.ctrl_gain[c].K != KR ||
          L.ctrl_forget[c].K != KR)
        return false;
    cl_mem cg[3] = {ink_cg_, ink_cg2_, ink_cg3_}, lo[3] = {ink_lo_, ink_lo2_, ink_lo3_};
    cl_mem* sets[3] = {&ink_aq2_, &ink_aq3_, nullptr};  // (inputs 1 and 2's rows, swapped into aq_ in turn)
    cl_mem* scs[3] = {&ink_asc2_, &ink_asc3_, nullptr};
    cl_mem* sbs[3] = {&ink_absum2_, &ink_absum3_, nullptr};
    {
      cl_kernel k3 = ink_ks("ink_rms2_quant3", T);
      int mst = 4 * E, xs = E, EE = E, MM = Mp, TT = T, a32 = 1;
      set_args(k3, 0, x[0], x[1], x[2], ink_msgs_, mst, cg[0], cg[1], cg[2], aq_, asc_, absum_, ink_aq2_, ink_asc2_,
               ink_absum2_, ink_aq3_, ink_asc3_, ink_absum3_, xs, EE, MM, TT, a32);
      size_t gws[2] = {256, (size_t)(3 * Mp)}, lws[2] = {256, 1};
      run("ink_rms2_quant", k3, 2, gws, lws);  // (the same profile name: --prof compares them directly)
    }
    // (2026-12-14: the three ctrl_down GEMVs in one launch, gemv_g3: each its own rows and output, bit for bit; Q8_0's
    //  64 rows are 4 work-groups a launch. Else one after another, aq_ pointing at each input's rows in turn)
    const GpuWeight* dw[3] = {&L.ctrl_down[0].w, &L.ctrl_down[1].w, &L.ctrl_down[2].w};
    cl_mem daq[3] = {aq_, ink_aq2_, ink_aq3_}, dsc[3] = {asc_, ink_asc2_, ink_asc3_},
           dab[3] = {absum_, ink_absum2_, ink_absum3_};
    if (!gemv_g3("ink_ctrl_down", dw, daq, dsc, dab, lo, Mp))
      for (int c = 0; c < 3; ++c) {
        std::optional<InkRowsIn> rows;
        if (c > 0) rows.emplace(*this, *sets[c - 1], *scs[c - 1], *sbs[c - 1]);
        ink_q_x_ = cg[c], ink_q_k_ = 2 * E;
        ink_mm("ink_ctrl_down", L.ctrl_down[c], cg[c], lo[c], T, Mp, true);
      }
    ink_q_x_ = cg[0], ink_q_k_ = 2 * E;  // (aq_ holds input 0's rows again)
    cl_kernel kf = ink_k("ink_ctrl_fused3");
    int mst = 4 * E, EE = E, KK = KR;
    set_args(kf, 0, x[0], x[1], x[2], L.ctrl_forget[0].f, L.ctrl_gain[0].f, L.ctrl_forget[1].f, L.ctrl_gain[1].f,
             L.ctrl_forget[2].f, L.ctrl_gain[2].f, lo[0], lo[1], lo[2], ink_msgs_, mst, EE, KK);
    ink_run1("ink_ctrl_fused", kf, (size_t)3 * E);  // (the same profile name)
    return true;
  }
  // The controller tile's rows and outputs a work-item (ink_ctrl_fused_t): the kind's (GpuDefaults::ink_ctrl_rt / _re),
  // or ARC_INK_CTRL_TILE=RTxRE (2026-12-15, for sweeps). Every value gives the same output bit for bit: each output is
  // one work-item's two sums over k in the same order. Local memory holds (16 RT + 32 RE) x 65 floats, so 16 RT + 32 RE
  // <= 252 (64 KiB); RT 1-16, RE 1-4. A value past those goes back to the kind's, with a note
  std::pair<int, int> ink_ctrl_tile_{0, 0};  // (this engine's, read once: each GPU kind has its own)
  std::pair<int, int> ink_ctrl_tile() {
    if (ink_ctrl_tile_.first) return ink_ctrl_tile_;
    const gemm::GpuDefaults& d = gemm_defaults();
    ink_ctrl_tile_ = {d.ink_ctrl_rt, d.ink_ctrl_re};
    const char* e = getenv("ARC_INK_CTRL_TILE");
    int rt = 0, re = 0;
    if (!e || sscanf(e, "%dx%d", &rt, &re) != 2) return ink_ctrl_tile_;
    if (rt < 1 || rt > 16 || re < 1 || re > 4 || 16 * rt + 32 * re > 252)
      LOG_WRN("inferzero: ARC_INK_CTRL_TILE=%s: rows 1-16, outputs 1-4 and 16 rows + 32 outputs <= 252 (local "
              "memory); %dx%d taken\n", e, ink_ctrl_tile_.first, ink_ctrl_tile_.second);
    else
      ink_ctrl_tile_ = {rt, re};
    return ink_ctrl_tile_;
  }
  // the controller of input c (0..3: q, k, v, ffn) on x: x - tanh(forget) x + tanh(gain) message
  void ink_control(const InkLayer& L, cl_mem x, int c, int T, int Mp) {
    const int E = hp.n_embd;
    int moff = c * E, mst = 4 * E, EE = E, TT = T, xs = E;
    static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;  // (A/B: the launches of before)
    if (!unfused && !L.ctrl_down[c].f && (2 * E) % 256 == 0) {
      // (I2 step 1: ink_rms2 and ctrl_down's quantization in one launch)
      cl_kernel k2 = ink_ks("ink_rms2_quant", T);
      int MM = Mp, a32 = 1;
      set_args(k2, 0, x, xs, ink_msgs_, moff, mst, ink_cg_, EE, MM, TT, aq_, asc_, absum_, a32);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      run("ink_rms2_quant", k2, 2, gws, lws);
      ink_q_x_ = ink_cg_, ink_q_k_ = 2 * E;
      ink_mm("ink_ctrl_down", L.ctrl_down[c], ink_cg_, ink_lo_, T, Mp, true);
    } else {
      cl_kernel k2 = ink_k("ink_rms2");
      set_args(k2, 0, x, xs, ink_msgs_, moff, mst, ink_cg_, EE);
      ink_rung("ink_rms2", k2, T, 256);
      ink_mm("ink_ctrl_down", L.ctrl_down[c], ink_cg_, ink_lo_, T, Mp);
    }
    if (!unfused && L.ctrl_gain[c].f && L.ctrl_forget[c].f && L.ctrl_gain[c].K == L.ctrl_forget[c].K) {
      // (I2 step 1: gain, forget and apply in one launch where both are f32, the rank-64 matrices)
      int KR = L.ctrl_gain[c].K;
      // (2026-11-29: prompt chunks (more than 8 rows) through the tiled form, ink_ctrl_fused_t: the same values bit for
      //  bit, the weights and lo rows staged in local memory. ARC_INK_CTRL_TILE: on by default on an integrated GPU,
      //  2026-12-01 (the laptop's 125H, Inkling 2 Mini UD-IQ4_XS: golden base / short bit for bit; the controller 986 ->
      //  272 ms of a 512-token prompt's GPU time, pp512 102 -> 120 tok/s); =0 off; =1 on discrete cards too, not
      //  measured there yet)
      static const int tile_env = getenv("ARC_INK_CTRL_TILE") ? (atoi(getenv("ARC_INK_CTRL_TILE")) != 0 ? 1 : 0) : -1;
      const bool tile = tile_env == 1 || (tile_env < 0 && (zrt::integrated() || ink_disc4()));  // (gemm/switches.h)
      if ((ink_sg_steps() & 2) && T > 8 && KR % 16 == 0 && E % 128 == 0) {
        constexpr int rows = 16;  // (ICS_T: the rows a sub-group takes)
        // (32-byte registers: 256 of them, at 128 it spills 896-1,344 bytes a thread; ocloc 26.40)
        cl_kernel kg = ink_k("ink_ctrl_fused_sg", std::string(xe2_ ? "" : " -cl-intel-256-GRF-per-thread") +
                                                      " -DINK_SGF -DINK_NREL=" + std::to_string(ink_.nrel) +
                                                      " -DICS_T=" + std::to_string(rows));
        set_args(kg, 0, x, L.ctrl_forget[c].f, L.ctrl_gain[c].f, ink_lo_, ink_msgs_, moff, mst, EE, KR, TT);
        size_t gws[2] = {(size_t)E, (size_t)(T + rows - 1) / rows}, lws[2] = {128, 1};
        run("ink_ctrl_fused", kg, 2, gws, lws);  // (the same profile name: --prof compares them directly)
        return;
      }
      if (tile && T > 8 && KR <= 64) {
        const auto [rt, re] = ink_ctrl_tile();
        cl_kernel kt = ink_k("ink_ctrl_fused_t", " -DICT_RT=" + std::to_string(rt) + " -DICT_RE=" + std::to_string(re));
        set_args(kt, 0, x, L.ctrl_forget[c].f, L.ctrl_gain[c].f, ink_lo_, ink_msgs_, moff, mst, EE, KR, TT);
        // (each work-item re outputs x rt rows: ICT_RE / ICT_RT in ops_inkling.cl)
        const size_t ge = (size_t)16 * re, gt = (size_t)16 * rt;
        size_t gws[2] = {((size_t)E + ge - 1) / ge * 16, ((size_t)T + gt - 1) / gt * 16}, lws[2] = {16, 16};
        run("ink_ctrl_fused", kt, 2, gws, lws);  // (the same profile name: --prof compares them directly)
        return;
      }
      cl_kernel kf = ink_k("ink_ctrl_fused");
      set_args(kf, 0, x, L.ctrl_forget[c].f, L.ctrl_gain[c].f, ink_lo_, ink_msgs_, moff, mst, EE, KR, TT);
      ink_run1("ink_ctrl_fused", kf, (size_t)E * T);
      return;
    }
    ink_mm("ink_ctrl_gain", L.ctrl_gain[c], ink_lo_, ink_gain_, T, Mp);
    ink_mm("ink_ctrl_forget", L.ctrl_forget[c], ink_lo_, ink_fgt_, T, Mp);
    cl_kernel ka = ink_k("ink_ctrl_apply");
    set_args(ka, 0, x, ink_fgt_, ink_gain_, ink_msgs_, moff, mst, EE, TT);
    ink_run1("ink_ctrl_apply", ka, (size_t)E * T);
  }

  // one layer in cache slot `slot` (llama's build_layer); msgs: a later loop pass (ink_msgs_ holds its messages);
  // ink_cur_ the stream in and out, nb the blocks (ink_blocks_), pushed to at a block's first layer
  // (ARC_INK_DUMP=DIR, debugging: a layer's stages of its first run as DIR/<stage>_<layer>.bin, f32, the names of
  //  ref_forward's REF_INK_DUMP, tools/ref_inkling2.h)
  void ink_dump(const char* stage, int ip, cl_mem b, size_t n, int T) {
    static const char* dir = getenv("ARC_INK_DUMP");
    if (!dir) return;
    std::string fn;
    for (int kk = 0;; ++kk) {  // (each run its own file: _0 the first, a loop's later passes _1, _2)
      fn = std::string(dir) + "/" + stage + "_" + std::to_string(ip) + "_e" + std::to_string(T) + "p" + std::to_string(pos) + "_" + std::to_string(kk) + ".bin";
      FILE* f = fopen(fn.c_str(), "rb");
      if (!f) break;
      fclose(f);
    }
    std::vector<float> v(n);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, b, CL_TRUE, 0, n * 4, v.data(), 0, nullptr, nullptr));
    if (FILE* f = fopen(fn.c_str(), "wb")) { fwrite(v.data(), 4, n, f); fclose(f); }
  }
  // (ARC_INK_ATTN_DEC, 2026-11-24: ink_attn's decode form, ops_inkling.cl ink_attn_dec, for up to 8 rows
  //  (a token, DSpark's 8-row verification): the keys in chunks over many work-groups, one a KV head serving its query
  //  heads, each with the bias of its own distances; ink_attn_merge, a launch of its own since 2026-12-13 (#125),
  //  merges the chunks. skipzx-lab's B60 (#45): ink_attn 37.6 % of generation's GPU time, 24 work-groups a token.
  //  Another order of sums than ink_attn: KL-checked, not bit for bit. Two launches a layer visit. A start line says
  //  it is on)
  //  (128 registers, the default, the user's: one sub-group a query head, ~34 live floats a lane; built -DIAD_G = H /
  //   HKV. Its buffers made once at load, ink_attn_dec_alloc: no allocation in the forward, so no mem_gen change)
  // (on by default on an integrated GPU, 2026-12-01: the laptop's 125H, Inkling 2 Mini UD-IQ4_XS, generation after a
  //  4,096-token prompt 7.0 / 7.8 -> 9.2 / 9.6 tok/s, after 16,384 5.2 -> 8.1; against f32 token by token over 480
  //  positions KL mean 0.00346 -> 0.00397, max 0.051 -> 0.084, the same top token without near-ties 98.3 -> 98.5 %.
  //  =0 off)
  // (on every GPU kind since 2026-12-02: Alchemist (two A770s, #117) and B-series (a Pro B70, tg128 17.3 -> 39.6 alone),
  //  switches.h)
  cl_mem ink_apart_ = nullptr;
  cl_kernel ink_adk_ = nullptr;
  static int ink_attn_dec_env() {  // (-1 unset, 0 off, 1 on)
    static const int v = getenv("ARC_INK_ATTN_DEC") ? (atoi(getenv("ARC_INK_ATTN_DEC")) != 0 ? 1 : 0) : -1;
    return v;
  }
  bool ink_attn_dec_want() const {
    return ink_attn_dec_env() != 0;
  }
  mutable bool ink_attn_dec_said_ = false;  // (the line once: the flag first, no lock in the per-layer path)
  bool ink_attn_dec_on(int T) const {
    const bool on = ink_attn_dec_want() && ink_apart_;
    if (on && !ink_attn_dec_said_ && (ink_attn_dec_said_ = true) && first_for_device("ink_attn_dec"))
      zlog::eprintf("inferzero: Inkling 2: the decode attention for rows of up to 8: the keys split over many work-groups, "
                    "a sub-group a query head, 128 registers (%s)\n",
                    ink_attn_dec_env() == 1 ? "ARC_INK_ATTN_DEC=1" : "every GPU; ARC_INK_ATTN_DEC=0 off");
    return on && T <= 8;
  }
  // (at alloc_inkling: the chunks' parts, 8 rows x H x 64 chunks x (D + 2) floats, 6.4 MB on Inkling 2 Mini, and the
  //  counters, 8 x HKV, zero; only where it is on and the shapes it is written for)
  void ink_attn_dec_alloc() {
    const int H = hp.n_head, HKV = hp.n_head_kv, D = hp.head_dim;
    if (!ink_attn_dec_want() || D != 128 || H % HKV || H / HKV > 4) return;
    const size_t pb = (size_t)8 * H * 64 * (D + 2) * 4;
    ink_apart_ = buf(pb * (ink_attn_pp() ? 2 : 1));
    if (ink_attn_pp())  // (the two halves, used by turns)
      for (int i = 0; i < 2; ++i) ink_apart_h_[i] = ink_sub(ink_apart_, pb * (size_t)i, pb);
  }
  // (ARC_INK_ATTN_DEC_PP=1, a test, 2026-11-24, after skipzx-lab's KL max (#45): the parts in two halves used by turns,
  //  so a launch never writes the lines the previous visit's merge read (a stale L1 line, if that is the bug; the
  //  Researcher's suggestion). The same values; 12.8 MB for Inkling 2 Mini instead of 6.4)
  static bool ink_attn_pp() {
    static const bool on = getenv("ARC_INK_ATTN_DEC_PP") && atoi(getenv("ARC_INK_ATTN_DEC_PP")) != 0;
    return on;
  }
  // (ARC_INK_ATTN_DEC_SG=16 / 32, 2026-12-02: ink_attn_dec's sub-group lanes. 32 by default on Panther Lake's Xe3 iGPUs
  //  (the user: "make sure to use simd32 for xe3 igpu"; their owners measure the speed), 16 elsewhere. 32 sums the dot's
  //  lanes in another order: KL-checked against 16 on the laptop's 125H, which takes 32-lane sub-groups too)
  static int ink_attn_dec_sg() {
    static const int e = getenv("ARC_INK_ATTN_DEC_SG") ? atoi(getenv("ARC_INK_ATTN_DEC_SG")) : 0;
    return e == 32 || e == 16 ? e : zrt::panther_lake() ? 32 : 16;
  }
  cl_mem ink_apart_h_[2] = {nullptr, nullptr};
  int ink_apart_turn_ = 0;
  void ink_attn_dec(const InkLayer& L, const InkSlot& S, int T, int p0, int win, int cap) {
    const int H = hp.n_head, HKV = hp.n_head_kv, G = H / HKV, ext = L.ext, nrel = ink_.nrel;
    // (the chunk: at most 64 a (row, KV head), at least 64 keys, a multiple of 16; the longest row's keys decide)
    const int len = win > 0 ? std::min(win, p0 + T) : p0 + T;
    // (ARC_INK_ATTN_DEC_CK=N, a test, 2026-11-24, after skipzx-lab's KL max over the limit (#45): N keys a chunk
    //  instead (at least 16; the chunks still at most 64, so a short N grows back), 0 one chunk a row: then no merge
    //  across work-groups, so a KL run tells the chunks' merge from the attention inside a chunk)
    static const int ck_env = getenv("ARC_INK_ATTN_DEC_CK") ? std::max(0, atoi(getenv("ARC_INK_ATTN_DEC_CK"))) : -1;
    int ck = std::max(64, ((len + 63) / 64 + 15) / 16 * 16);
    if (ck_env == 0) ck = std::max(len, 1);
    else if (ck_env > 0) ck = std::max(ck, std::max(16, ck_env));
    const int nch = std::max(1, (len + ck - 1) / ck);
    // (built once a model (a member: kernel() keeps it until the engine goes): ink_k's options with the query heads a KV
    //  head)
    // (ARC_INK_ATTN_DEC_KB=N, 2026-12-02: the keys' K / V rows loaded N at a time before their steps (ops_inkling.cl
    //  IAD_KB), the same sums in the same order: bit for bit at 1 / 2 / 4 / 8. Default 4: the laptop's 125H, Inkling 2
    //  Mini UD-IQ4_XS, ink_attn_dec a token 1 -> 4: after 512 11.5 -> 8.5-8.9 ms, 4,096 29.2 -> 19.7, 16,384 45.0 -> 32.1;
    //  8 spills (2,656 bytes) and is slower. =1 a key at a time as before)
    // (3 on Alchemist: GpuDefaults::ink_dec_kb, zero/gemm/kind_defaults.h)
    static const int kb_set = getenv("ARC_INK_ATTN_DEC_KB") ? std::clamp(atoi(getenv("ARC_INK_ATTN_DEC_KB")), 1, 8) : 0;
    const int kb_env = kb_set ? kb_set : gemm_defaults().ink_dec_kb;
    const int sg = ink_attn_dec_sg();
    if (!ink_adk_)
      ink_adk_ = kernel("ops", "-DINK_LS=256 -DINK_D=" + std::to_string(hp.head_dim) + " -DINK_EXT=1024 -DIAD_G=" +
                             std::to_string(G) + " -DIAD_KB=" + std::to_string(kb_env) + " -DIAD_SG=" + std::to_string(sg),
                         "ink_attn_dec");
    int EX = ext, NR = nrel, HH = H, HK = HKV, P0 = p0, W = win, CP = cap, CK = ck, NCH = nch;
    cl_kernel kk = ink_adk_;
    cl_mem parts = ink_apart_;
    if (ink_apart_h_[0]) parts = ink_apart_h_[ink_apart_turn_], ink_apart_turn_ ^= 1;  // (ARC_INK_ATTN_DEC_PP=1)
    set_args(kk, 0, ink_q_, ink_r_, ink_s_, S.kc, S.vc, L.rel_bias, EX, NR, HH, HK, P0, W, CP, CK, NCH, parts);
    int tn = std::max(1, std::min(ck, ext));  // (the bias table: a chunk's keys have at most this many distances)
    CL_CHECK(clSetKernelArg(kk, 16, (size_t)G * tn * sizeof(float), nullptr));
    set_args(kk, 17, tn);
    // (an explicit local size: the kernel's sub-groups are laid out per query head, AGENTS.md's rule)
    size_t g[2] = {(size_t)sg * G * nch, (size_t)T * HKV}, l[2] = {(size_t)sg * G, 1};
    {  // (--prof's bytes, logging only: ink_attn's count (each kv head's half K and V of the positions in range, the
       //  rows' q / r / sink / gate floats read, the output written) and the chunks' parts, written once and read once
       //  by the merge: T x H x nch x (D + 2) floats each way)
      const int KG = HKV * hp.head_dim, D = hp.head_dim;
      const int lo = win ? std::max(0, p0 - win + 1) : 0, npos = p0 + T - lo;
      launch_bytes((uint64_t)std::max(0, npos) * KG * 2 * 2 + (uint64_t)T * H * ((uint64_t)D + nrel + 2 + D) * 4 +
                   2ull * T * H * nch * (D + 2) * 4);
    }
    run("ink_attn_dec", kk, 2, g, l);
    // (the chunks' merge in a launch of its own, #125)
    cl_kernel km = ink_k("ink_attn_merge");
    int n = T * H * hp.head_dim;
    set_args(km, 0, parts, ink_g_, ink_att_, NCH, n);
    ink_run1("ink_attn_merge", km, (size_t)n);
  }
  void ink_layer(int slot, int T, int Mp, bool msgs, int& nb) {
    const InkSlot& S = inks_[slot];
    const int ip = S.ip;
    const InkLayer& L = inkl_[ip];
    const InkHp& k = ink_;
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head, HKV = hp.n_head_kv, KG = HKV * D;
    const size_t rowE = (size_t)E * 4;
    // (the stream as the layer starts: ink_sin_ in a later pass's first layer, the prelude's block, without restoring it)
    cl_mem const cur_in = ink_sin_ ? ink_sin_ : ink_cur_;
    // the attention inputs: a mix (one query, SWA; three, global) of the blocks and the stream, from layer 1 on
    cl_mem in[3] = {cur_in, cur_in, cur_in};
    if (L.res_q) {
      // (I2 step 1: the mix writes the rows the layer reads, where ink_take copied them out of ink_mix_ before)
      if (L.nq == 1 && !msgs) {
        ink_mix(ink_blocks_, nb, cur_in, L.res_q, 1, ink_in_[0], T);  // ([T][1][E] is [T][E])
        in[0] = in[1] = in[2] = ink_in_[0];
      } else {
        ink_mix(ink_blocks_, nb, cur_in, L.res_q, L.nq, ink_in_[0], T, L.nq == 1 ? 2 : 1, ink_in_[1], ink_in_[2]);
        for (int j = 0; j < 3; ++j) in[j] = ink_in_[j];
      }
    } else if (msgs) {  // (layer 0 is never a loop layer: the loop core starts after a block)
      for (int j = 0; j < 3; ++j) {
        ink_copy(cur_in, 0, ink_in_[j], 0, rowE * T);
        in[j] = ink_in_[j];
      }
    }
    if (msgs && !ink_control3(L, in, T, Mp))
      for (int j = 0; j < 3; ++j) ink_control(L, in[j], j, T, Mp);
    // (I2 step 1: in[0]'s norm last, with its quantization for the q / rel / sink / gate GEMMs in the same launch)
    // (2026-11-24, the user's goal of under 600 launches a token: in[1]'s and in[2]'s norms likewise, each with its
    //  quantization in one launch, ink_rmsnorm_q, right before the k / kcp and the v / vcp GEMMs that take it; they
    //  quantized it again before: -56 launches a token on Inkling 2 Mini (24 later-pass and 4 global visits x 2). The
    //  same norm and the same int8 rows, bit for bit. UNTESTED HERE)
    cl_mem src12[3] = {nullptr, nullptr, nullptr}, nw12[3] = {nullptr, nullptr, nullptr};  // (in[1], in[2]: norm later)
    // (deferred only where its source is not ink_in_[0], which in[0]'s norm overwrites in place: a global layer whose
    //  mix has one query has in[0] = in[1] = in[2] = ink_in_[0], and those are normed at once, before in[0]'s, as
    //  before; the Researcher's review of 2e63603)
    auto defer = [&](int j, cl_mem w) {
      if (in[j] == ink_in_[0]) ink_rmsnorm(in[j], E, w, ink_in_[j], T);
      else src12[j] = in[j], nw12[j] = w;
    };
    // (2026-12-14: where in[1] and in[2] are both deferred, one token: the three norms in one launch,
    //  ink_rmsnorm_quant3, in[1]'s and in[2]'s int8 rows into buffers of their own (aq_ / asc_ / absum_ point at them
    //  for k / kcp and v / vcp, then back). Each row as ink_rmsnorm_q's)
    bool q3 = false;
    static const bool unfused3 = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
    auto norm0 = [&](cl_mem w0) {
      if (!(src12[1] && src12[2] && !unfused3 && T == 1 && Mp <= kInkQ2Rows && E % 256 == 0)) {
        ink_rmsnorm_q(in[0], E, w0, ink_in_[0], T, Mp);
        return;
      }
      cl_kernel kk = ink_ks("ink_rmsnorm_quant3", T);
      int xs = E, EE = E, MM = Mp, TT = T, a32 = 1;
      float eps = hp.eps;
      set_args(kk, 0, in[0], w0, ink_in_[0], aq_, asc_, absum_, src12[1], nw12[1], ink_in_[1], ink_aq2_, ink_asc2_,
               ink_absum2_, src12[2], nw12[2], ink_in_[2], ink_aq3_, ink_asc3_, ink_absum3_, xs, EE, eps, MM, TT, a32);
      size_t gws[2] = {256, (size_t)(3 * Mp)}, lws[2] = {256, 1};
      run("ink_rmsnorm_quant", kk, 2, gws, lws);  // (the same profile name: --prof compares them directly)
      ink_q_x_ = ink_in_[0], ink_q_k_ = E;
      src12[1] = src12[2] = nullptr, q3 = true;
    };
    if (!L.glob) {
      if (msgs) {
        for (int j = 1; j < 3; ++j) defer(j, L.an);
        norm0(L.an);
        for (int j = 0; j < 3; ++j) in[j] = ink_in_[j];
      } else {
        ink_rmsnorm_q(in[0], E, L.an, ink_in_[0], T, Mp);
        in[0] = in[1] = in[2] = ink_in_[0];
      }
    } else {
      for (int j = 1; j < 3; ++j) defer(j, L.inorm[j]);
      norm0(L.inorm[0]);
      for (int j = 0; j < 3; ++j) in[j] = ink_in_[j];
    }
    // the projections; K and V through their convolutions (global: the input-dependent taps)
    // (I2 step 1: grouped by input, each input quantized once: in[0] for q / rel / sink / gate, in[1] for k / kcp,
    //  in[2] for v / vcp; a sliding layer outside the loop has one input for all. Independent outputs: the order of
    //  the launches changes no sum)
    // (2026-11-24, the user's goal of under 600 launches a token: one token runs one GEMV over the layer's stack,
    //  ink_stack_load: q, gate, rel, and k and v where they read the same input (a sliding layer outside the loop's
    //  later passes), the layer's q / gate / rel / k / v buffers then its output's views for this visit. Each row's sum
    //  as its own matrix's. ARC_INK_STACK=0 at load: the matrices apart, the launches as before. UNTESTED HERE)
    struct Back {  // (the chunk buffers back after this visit)
      cl_mem *a[5], v[5];
      ~Back() { for (int i = 0; i < 5; ++i) *a[i] = v[i]; }
    } back{{&ink_q_, &ink_g_, &ink_r_, &ink_k0_, &ink_v0_}, {ink_q_, ink_g_, ink_r_, ink_k0_, ink_v0_}};
    bool stk_q = false, stk_r = false, stk_kv = false;
    std::optional<H8Share> h8s;  // (ARC_H8_DENSE: products of the same rows rotate them once, engine_h8.h)
    if (h8p_) h8s.emplace(this);
    // (one token: the products of the attention inputs in one launch group, zrt::LaunchGroup: they read in[0..2]'s
    //  rows, normed and quantized before it, and each writes its own output; side by side with ARC_ZE_UNORDERED=1.
    //  Ended before a deferred norm, which writes the rows they read)
    std::optional<zrt::LaunchGroup> lg;
    if (T == 1)
      lg.emplace(std::initializer_list<cl_mem>{in[0], in[1], in[2], aq_, asc_, absum_, ink_aq2_, ink_asc2_,
                                              ink_absum2_, tabs_, ink_aq3_, ink_asc3_, ink_absum3_});
    if (T == 1 && L.so[0] >= 0 && ink_stk_out_) {
      const bool all = L.so[3] >= 0 && in[1] == in[0] && in[2] == in[0];
      ink_mm("ink_qkv_stack", all ? L.stk : L.stk3, in[0], ink_stk_out_, T, Mp, true);  // (quantized by ink_rmsnorm_q)
      ink_q_ = L.sv[0], ink_g_ = L.sv[1], stk_q = true;
      if (L.so[2] >= 0) ink_r_ = L.sv[2], stk_r = true;
      if (all) ink_k0_ = L.sv[3], ink_v0_ = L.sv[4], stk_kv = true;
    }
    if (!stk_q) ink_mm("ink_q", L.q, in[0], ink_q_, T, Mp, true);  // (quantized by ink_rmsnorm_q)
    if (!stk_r) ink_mm("ink_rel", L.rel, in[0], ink_r_, T, Mp, true);
    ink_mm("ink_sink", L.sink, in[0], ink_s_, T, Mp, true);
    if (!stk_q) ink_mm("ink_gate", L.gate, in[0], ink_g_, T, Mp, true);
    // (the deferred norms after every GEMV of in[0], the stack's included: their quantization replaces in[0]'s;
    //  a visit whose k / v were in the stack defers none)
    if (q3) {
      {
        InkRowsIn rows(*this, ink_aq2_, ink_asc2_, ink_absum2_);
        ink_q_x_ = ink_in_[1], ink_q_k_ = E;
        if (!stk_kv) ink_mm("ink_k", L.k, in[1], ink_k0_, T, Mp, true);
        if (L.glob) ink_mm("ink_kcp", L.kcp, in[1], ink_kd_, T, Mp, true);
      }
      {
        InkRowsIn rows(*this, ink_aq3_, ink_asc3_, ink_absum3_);
        ink_q_x_ = ink_in_[2], ink_q_k_ = E;
        if (!stk_kv) ink_mm("ink_v", L.v, in[2], ink_v0_, T, Mp, true);
        if (L.glob) ink_mm("ink_vcp", L.vcp, in[2], ink_vd_, T, Mp, true);
      }
      ink_q_x_ = ink_in_[0], ink_q_k_ = E;  // (aq_ holds in[0]'s rows again)
    } else {
      // (the group ends at a deferred norm, which writes the rows it reads; without one, k / v read in[0]'s rows and
      //  stay in it)
      if (src12[1]) lg.reset(), ink_rmsnorm_q(src12[1], E, nw12[1], ink_in_[1], T, Mp);  // (in[1] for k / kcp)
      if (!stk_kv) ink_mm("ink_k", L.k, in[1], ink_k0_, T, Mp, true);
      if (L.glob) ink_mm("ink_kcp", L.kcp, in[1], ink_kd_, T, Mp, true);
      if (src12[2]) lg.reset(), ink_rmsnorm_q(src12[2], E, nw12[2], ink_in_[2], T, Mp);  // (in[2] for v / vcp)
      if (!stk_kv) ink_mm("ink_v", L.v, in[2], ink_v0_, T, Mp, true);
      if (L.glob) ink_mm("ink_vcp", L.vcp, in[2], ink_vd_, T, Mp, true);
    }
    lg.reset();
    h8s.reset();
    static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
    if (T == 1 && !unfused && !dsp_save(S, 0) && !dsp_save(S, 1)) {
      // (one token: K's and V's convolutions in one launch, ink_conv1x2, each as its own ink_conv1: 48 fewer a token)
      cl_kernel k2 = ink_k("ink_conv1x2");
      int has = L.glob ? 1 : 0, nh = hp.n_head_kv, NC = ink_.nc, C = KG;
      float sc = 1.0f / std::sqrt((float)((L.glob ? 2 : 1) * NC + 1));
      set_args(k2, 0, ink_k0_, L.k_conv, L.glob ? ink_kd_ : ink_dummy_, S.conv[0], ink_kc_, ink_v0_, L.v_conv,
               L.glob ? ink_vd_ : ink_dummy_, S.conv[1], ink_vc_, has, nh, C, NC, sc);
      ink_run1("ink_conv1", k2, (size_t)2 * C);  // (the same profile name: --prof compares them directly)
    } else {
      ink_conv(ink_k0_, L.k_conv, L.glob ? ink_kd_ : nullptr, S.conv[0], ink_kc_, KG, T, nullptr, dsp_save(S, 0));
      ink_conv(ink_v0_, L.v_conv, L.glob ? ink_vd_ : nullptr, S.conv[1], ink_vc_, KG, T, nullptr, dsp_save(S, 1));
    }
    // clips (q, r: per-head scales; global: the log-length factor), K's clip, V's RMS norm
    if (!unfused) {
      // (I2 step 1: the four row passes below and the cache store in one launch, ink_rows_kv)
      const auto pow2x16 = [](int n) { return n % 16 == 0 && n <= 256 && (n / 16 & (n / 16 - 1)) == 0; };
      const bool sg = (ink_sg_steps() & 1) && T > 8 && pow2x16(D) && pow2x16(k.nrel);
      cl_kernel kr = sg ? ink_k("ink_rows_kv_sg", " -DINK_SGF -DINK_NREL=" + std::to_string(k.nrel))
                        : ink_k("ink_rows_kv");
      int HH = H, HK = HKV, DD = D, NR = k.nrel, gt = L.glob ? 1 : 0, p0 = pos, cap = S.cap, TT = T;
      float qt = k.qk_clip, rt = k.rel_clip, al = k.log_alpha, lf = k.log_floor, eps = hp.eps;
      set_args(kr, 0, ink_q_, ink_r_, ink_kc_, ink_vc_, HH, HK, DD, NR, L.q_clip, L.rel_clip, qt, rt, gt, al, lf, p0, eps,
               S.kc, S.vc, cap, TT);
      if (sg)
        ink_run_sg("ink_rows_kv", kr, (size_t)T * (2 * H + 2 * HKV));
      else
        ink_rung("ink_rows_kv", kr, (size_t)T * (2 * H + 2 * HKV), 256);
    } else {
      cl_kernel kr = ink_k("ink_rows");
      const int gt = L.glob ? 1 : 0;  // (llama: tau on q and r of the global layers, whatever alpha's sign)
      auto rows = [&](cl_mem x, int nrow, int n, cl_mem sc, float thr, int tau, int mode) {
        int nr = nrow, nn = n, hs = sc ? 1 : 0, p0 = pos, md = mode, ut = tau;
        float th = thr, al = k.log_alpha, lf = k.log_floor, eps = hp.eps;
        set_args(kr, 0, x, nr, nn, sc ? sc : ink_dummy_, hs, th, ut, al, lf, p0, md, eps);
        ink_rung("ink_rows", kr, (size_t)T * nrow, 256);
      };
      rows(ink_q_, H, D, L.q_clip, k.qk_clip, gt, 0);
      rows(ink_r_, H, k.nrel, L.rel_clip, k.rel_clip, gt, 0);
      rows(ink_kc_, HKV, D, nullptr, k.qk_clip, 0, 0);
      rows(ink_vc_, HKV, D, nullptr, 0.0f, 0, 1);
    }
    ink_dump("q", ip, ink_q_, (size_t)T * H * D, T);
    ink_dump("r", ip, ink_r_, (size_t)T * H * k.nrel, T);
    ink_dump("kc", ip, ink_kc_, (size_t)T * KG, T);
    ink_dump("vc", ip, ink_vc_, (size_t)T * KG, T);
    {  // the slot's cache, then the attention over it (gated)
      int p0 = pos, cap = S.cap;
      if (unfused) {  // (fused: ink_rows_kv stored them)
        cl_kernel ks = ink_k("ink_kv_store");
        int kg = KG, TT = T;
        set_args(ks, 0, ink_kc_, ink_vc_, S.kc, S.vc, kg, TT, p0, cap);
        ink_run1("ink_kv_store", ks, (size_t)KG * T);
      }
      int ext = L.ext, nrel = k.nrel, HH = H, HK = HKV, win = L.glob ? 0 : k.swa;
      if (ink_attn_dec_on(T)) {
        ink_attn_dec(L, S, T, p0, win, cap);
      } else {
        {  // (--prof's bytes: the half K and V of the positions in range, each kv head's once (the window's on a sliding
           //  layer, from 0 on a global one), the rows' q / r / sink / gate floats read, the output floats written; the
           //  same for ink_attn_pp, the one launch below either way)
          const int lo = win ? std::max(0, p0 - win + 1) : 0, npos = p0 + T - lo;
          launch_bytes((uint64_t)std::max(0, npos) * KG * 2 * 2 + (uint64_t)T * H * ((uint64_t)D + nrel + 2 + D) * 4);
        }
        // (ARC_INK_ATTN_PP, 2026-11-29: chunks of more than 8 rows through ink_attn_pp, one sub-group a (row, query head),
        //  the bias of each key's distance where it is used; zero/kernels/ops_inkling.cl. KL-checked, not bit for bit.
        //  ARC_INK_ATTN_PP_TT: rows a work-group, default 4)
        // (on by default on an integrated GPU, 2026-12-01: the laptop's 125H, Inkling 2 Mini UD-IQ4_XS, pp512 102.5 ->
        //  128.7 tok/s, pp4096 60.0 -> 109.0; against f32 over 480 prompt tokens KL mean 0.00370 -> 0.00447, max 0.149 ->
        //  0.268 (both at position 126, where the per-tile experts' error is too), the same top token without near-ties
        //  98.1 % both. =0 off; =1 on discrete cards too, not measured there yet)
        static const int attn_pp_env = getenv("ARC_INK_ATTN_PP") ? (atoi(getenv("ARC_INK_ATTN_PP")) != 0 ? 1 : 0) : -1;
        const bool attn_pp = attn_pp_env == 1 || (attn_pp_env < 0 && (zrt::integrated() || ink_disc4()));
        const int G = H / HKV;
        static const int pp_tt_env = getenv("ARC_INK_ATTN_PP_TT") ? atoi(getenv("ARC_INK_ATTN_PP_TT")) : 4;
        // (the attention plan's q heads a sub-group, ARC_ATTN_PLAN=gq=3: their K / V loads shared, bit for bit)
        //  (and its rows a sub-group, rows=2 / 3: a work-group's rows are then a multiple of them)
        const int pp_nh = attn_plan().ink_gq, pp_nr = attn_plan().ink_rows, pp_sgr = G / pp_nh;
        const int pp_tt = std::clamp((pp_tt_env + pp_nr - 1) / pp_nr, 1, std::max(1, 16 / pp_sgr)) * pp_nr;
        if (attn_pp && T > 8 && D == 128 && nrel <= 32 && pp_sgr * pp_tt <= 16 * pp_nr) {
          if (!ink_attn_pp_said_ && (ink_attn_pp_said_ = true))
            zlog::eprintf("inferzero: Inkling 2: the prompt attention one sub-group for %s and %s, %d rows a "
                          "work-group%s (%s)\n", pp_nr == 1 ? "a row" : (std::to_string(pp_nr) + " rows").c_str(),
                          pp_nh == 1 ? "a head" : (std::to_string(pp_nh) + " heads").c_str(), pp_tt,
                          ink_x_planned() ? ", where not on XMX"
                          : attn_plan().ink_tile == 0 ? "" : attn_plan().ink_tile == 1 ? ", 16 keys a tile"
                                                           : ", 16 keys a tile, V fetched ahead",
                          attn_pp_env == 1 ? "ARC_INK_ATTN_PP=1"
                                           : (std::string(ink_kind()) + "; ARC_INK_ATTN_PP=0 off").c_str());
          std::string pd;
          if (pp_nh > 1) pd += " -DIAP_NH=" + std::to_string(pp_nh);
          if (pp_nr > 1) pd += " -DIAP_NR=" + std::to_string(pp_nr);
          if (attn_plan().ink_kb != 2) pd += " -DIAP_KB=" + std::to_string(attn_plan().ink_kb);
          if (attn_plan().ink_grf256) pd += " -cl-intel-256-GRF-per-thread";
          if (attn_plan().ink_tile >= 2 && !attn_plan().ink_x8) pd += " -DIAT_PF";
          cl_kernel kp = ink_k(attn_plan().ink_tile > 0 ? "ink_attn_pt" : "ink_attn_pp", pd);
          const auto pp_run = [&](const char* name, int TN) {
            int tt = pp_tt;
            set_args(kp, 0, ink_q_, ink_r_, ink_s_, ink_g_, S.kc, S.vc, L.rel_bias, ext, nrel, ink_att_, HH, HK, p0,
                     win, cap, TN, tt);
            ink_rung(name, kp, (size_t)HKV * ((TN + pp_tt - 1) / pp_tt), (size_t)16 * pp_sgr * pp_tt / pp_nr);
          };
          if (ink_x_takes(L, S, T, p0, win, cap, pp_run)) ink_x_run("ink_attn", L, S, T, p0, win, cap);
          else pp_run("ink_attn", T);
        } else {
          cl_kernel ka = ink_k("ink_attn");
          set_args(ka, 0, ink_q_, ink_r_, ink_s_, ink_g_, S.kc, S.vc, L.rel_bias, ext, nrel, ink_att_, HH, HK, p0, win, cap);
          ink_rung("ink_attn", ka, (size_t)T * H, (size_t)D);
        }
      }
    }
    ink_dump("att", ip, ink_att_, (size_t)T * H * D, T);
    // a block's first layer: the stream before it joins the blocks, the attention output starts a new one; else the
    // output is added to the stream (in the conv's launch, ink_conv's add)
    const bool bstart = ip % k.block == 0;
    // (2026-12-14: one token outside a block's first layer, the conv and its add in ink_o's epilogue, decode.cl
    //  -DINK_CONV, where the GEMV runs its plain form: one launch and one wait fewer, the same values; else ink_conv1)
    // (on Alchemist, GpuDefaults::ink_o_conv; ARC_INK_O_CONV=1 / 0 on / off on any GPU, ARC_INK_FUSE=0 off)
    static const bool o_conv_on = [&] {
      const char* v = getenv("ARC_INK_O_CONV");
      const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
      return !unfused && (v ? atoi(v) != 0 : gemm_defaults().ink_o_conv);
    }();
    if (T == 1 && !bstart && o_conv_on && !dsp_save(S, 2) && !ink_sin_) {
      ink_epi_ = {};
      ink_epi_.armed = true;
      ink_epi_.cw = L.post_conv, ink_epi_.state = S.conv[2], ink_epi_.out = ink_tmp_, ink_epi_.add = ink_cur_;
      ink_epi_.NC = ink_.nc, ink_epi_.C_rows = E, ink_epi_.scale = 1.0f / std::sqrt((float)(ink_.nc + 1));
    }
    // (split: the shards' partial outputs summed into ink_ao_ before its conv, which reads the whole row; the conv
    //  then runs on its own, not in the GEMV's epilogue)
    if (tp_on()) {
      ink_epi_ = {};
      if (!tp_part_) tp_part_ = buf((size_t)max_chunk * E * 4);
      ink_mm("ink_o", L.o, ink_att_, tp_part_, T, Mp);
      tp_sum_into(ink_ao_, T, true);
    } else {
      ink_mm("ink_o", L.o, ink_att_, ink_ao_, T, Mp);
    }
    const bool o_conv = ink_epi_.ran;
    ink_epi_ = {};
    if (bstart) {
      // (2026-12-03: the stream pushed to block nb and the conv's output made the stream in the conv's launch, where
      //  two copies followed it; a later pass's bank block moved out before its first overwrite, ink_chain_nb_)
      const bool chain = nb == ink_chain_nb_;
      ink_conv_push(ink_ao_, L.post_conv, S.conv[2], ink_cur_, E, T, cur_in, ink_blockv_[nb], chain ? ink_bank_ : nullptr,
                    dsp_save(S, 2));
      if (chain) ink_chain_nb_ = -2;  // (the bank is in ink_bank_ from here on)
      ink_sin_ = nullptr;
      ink_dump("ao", ip, ink_cur_, (size_t)T * E, T);
      ++nb;
    } else {
      if (ink_sin_) throw std::logic_error("inkling2: the stream's start outside a block's first layer");
      if (!o_conv) ink_conv(ink_ao_, L.post_conv, nullptr, S.conv[2], ink_tmp_, E, T, ink_cur_, dsp_save(S, 2));
      ink_dump("ao", ip, ink_tmp_, (size_t)T * E, T);
    }
    // the MoE: its input a mix over the blocks (with the new one) and the stream, the controller, ffn_norm
    ink_mix(ink_blocks_, nb, ink_cur_, L.ffn_res_q, 1, ink_xm_, T);
    if (msgs) ink_control(L, ink_xm_, 3, T, Mp);
    // (I2 step 1: on the streamed path the norm also quantizes its rows for the experts, layer_moe's aq_ / asc_; the
    //  router between them is f32 and leaves them alone)
    if (ink_fast_moe_) ink_rmsnorm_q(ink_xm_, E, L.fn, ink_xm_, T, Mp);
    else ink_rmsnorm(ink_xm_, E, L.fn, ink_xm_, T);
    ink_dump("xm", ip, ink_xm_, (size_t)T * E, T);
    // (ARC_MOE_ROUTE_EPI: one token's routing in the router's launch; layer_moe below then skips moe_route)
    if (ink_fast_moe_ && T == 1 && !gc_rl_) {
      mroute_arm(layers_[ip], ink_route_defs());
      mroute_.il = layers_[ip].il;
    }
    ink_mm("ink_router", L.router, ink_xm_, ink_rl_, T, Mp);
    mroute_.armed = false;
    ink_dump("rl", ip, ink_rl_, (size_t)T * hp.n_expert, T);
    if (ink_fast_moe_) {
      // (I1.7 step 4: the engine's shared MoE path, streamed experts and all: the input quantized per 32 into aq_ /
      //  asc_ as every model's, the router's f32 logits in ink_rl_; layer_moe writes ink_mo_)
      // (aq_ / asc_ hold ink_xm_'s rows: ink_rmsnorm_q above)
      static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
      ink_defer_combine_ = T == 1 && !unfused && !tp_moe();
      layer_moe(layers_[ip], T, Mp);
    } else {
      cl_kernel kr = ink_k("ink_route");
      int hb = L.probs_b ? 1 : 0, NE = hp.n_expert, NU = L.nu;
      float ws = k.wscale;
      set_args(kr, 0, ink_rl_, L.probs_b ? L.probs_b : ink_dummy_, hb, NE, NU, ws, ink_ids_, ink_w_);
      ink_rung("ink_route", kr, T, 256);
      const int F = hp.n_ff_exp, rows = T * NU;
      cl_kernel km = ink_k("ink_expert_mv");
      int ty = (int)L.gu_type, N2 = 2 * F, EE = E, xd = NU, R = rows;
      uint64_t rb = L.gu_rb;
      set_args(km, 0, L.gu, ty, rb, N2, EE, ink_ids_, ink_xm_, xd, ink_gu_, R, ink_kv_);
      ink_run1("ink_expert_gu", km, (size_t)rows * 2 * F);
      cl_kernel kt = ink_k("ink_situ");
      int hs = L.gu_scale ? 1 : 0, FF = F;
      float b = k.situ_b, lb = k.situ_lb;
      set_args(kt, 0, ink_gu_, ink_ids_, L.gu_scale ? L.gu_scale : ink_dummy_, hs, ink_act_, FF, R, b, lb);
      ink_run1("ink_situ", kt, (size_t)rows * F);
      int ty2 = (int)L.dn_type, one = 1;
      uint64_t rb2 = L.dn_rb;
      set_args(km, 0, L.dn, ty2, rb2, EE, FF, ink_ids_, ink_act_, one, ink_de_, R, ink_kv_);
      ink_run1("ink_expert_dn", km, (size_t)rows * E);
      cl_kernel kx = ink_k("ink_expert_sum");
      int hd = L.dn_scale ? 1 : 0, TT = T;
      set_args(kx, 0, ink_de_, ink_ids_, ink_w_, L.dn_scale ? L.dn_scale : ink_dummy_, hd, ink_mo_, EE, NU, TT);
      ink_run1("ink_expert_sum", kx, (size_t)E * T);
    }
    if (ink_defer_combine_) {
      // (I2 step 1: moe_combine's sum for the one token, the FFN conv and the residual in one launch)
      ink_defer_combine_ = false;
      cl_kernel ko = ink_k("ink_moe_out");
      int EE = E, NC = k.nc, NU = hp.n_expert_used;
      float sc = 1.0f / std::sqrt((float)(NC + 1));
      set_args(ko, 0, my_, minv_, sgate_, ink_mo_, L.ffn_conv, S.conv[3], ink_tmp_, ink_cur_, EE, NC, sc, NU);
      ink_run1("ink_moe_out", ko, E);
      ink_dump("mo", ip, ink_mo_, (size_t)T * E, T);
    } else {
      ink_dump("mo", ip, ink_mo_, (size_t)T * E, T);
      ink_conv(ink_mo_, L.ffn_conv, nullptr, S.conv[3], ink_tmp_, E, T, ink_cur_, dsp_save(S, 3));
    }
    ink_dump("out", ip, ink_cur_, (size_t)T * E, T);
  }

  // ---- the layer split (zero/mgpu/engine_pp.h, --split layer; 2026-12-18): a GPU holds whole layers, and a token's
  //  visits (ink_visits: the layers before the loop core, the core `passes` times, the layers after it) run in
  //  segments, each a call on the GPU that holds its layers (PpEngine's schedule; pp_seg_lo_ / pp_seg_hi_). A cut
  //  inside the core sends the stream back and forth once a pass. Between two segments goes the state the next visits
  //  read (the hand-off, a row of ink_pp_width floats a token): the stream, the residual blocks so far, the prelude
  //  while a later pass still starts from it, and inside a later pass the bank and its output. On a split the loop
  //  takes its copies (no buffer swaps), which give the same words as the swaps (2026-12-03)
 public:
  // the physical layers in the order a token visits them
  static std::vector<int> ink_visits(int n_layer, int start, int end, int passes) {
    std::vector<int> v;
    for (int il = 0; il < std::min(start, n_layer); ++il) v.push_back(il);
    for (int pass = 0; pass < (start < end ? passes : 0); ++pass)
      for (int ip = start; ip < end; ++ip) v.push_back(ip);
    for (int il = std::max(end, start); il < n_layer; ++il) v.push_back(il);
    return v;
  }
  // floats a token of the hand-off before visit v (PpEngine sizes its rows by it)
  int ink_pp_width(int v) const { return hp.n_embd * ink_cut_at(v).parts(); }

 private:
  bool ink_holds(int il) const { return il >= pp_lo() && il < pp_hi(); }
  struct InkCut {
    int nb = 0, nbank = 0, ntap = 0;  // (ntap: DSpark's taps already taken, its first ntap, for the last stage)
    bool prelude = false, bank = false;
    int parts() const { return 1 + nb + (prelude ? 1 : 0) + (bank ? 1 + nbank : 0) + ntap; }
  };
  // what is live before visit v (v = the visit count: after the last), by ink_forward's copies form
  InkCut ink_cut_at(int v) const {
    const InkHp& k = ink_;
    InkCut c;
    const int L = k.end - k.start;
    const bool loop = k.start < k.end;
    const int ve = k.start + (loop ? k.passes * L : 0);  // (the first visit after the core)
    int np = 0, cb = 0;
    for (int il = 0; il < k.start; ++il) np += il % k.block == 0;
    for (int ip = k.start; ip < k.end; ++ip) cb += ip % k.block == 0;
    const std::vector<int> order = ink_visits(hp.n_layer, k.start, k.end, k.passes);
    for (int u = 0; u < v && u < (int)order.size(); ++u) {
      if (loop && u > k.start && u < ve && (u - k.start) % L == 0) c.nb = np;  // (a later pass starts again from np)
      c.nb += order[u] % k.block == 0;
    }
    c.prelude = loop && v > k.start && v <= k.start + (k.passes - 1) * L;
    c.bank = loop && v > k.start + L && v < ve && (v - k.start) % L != 0;
    c.nbank = c.bank ? cb - 1 : 0;
    for (int t : dsp_taps_) c.ntap += t < v;  // (ascending: the stream as visit t starts, engine_dspark.h)
    return c;
  }
  // the hand-off's parts before visit v, in a row's order: (buffer, the byte offset of its row 0)
  std::vector<std::pair<cl_mem, size_t>> ink_pp_parts(const InkCut& c) const {
    const size_t blockB = (size_t)max_chunk * hp.n_embd * 4;
    std::vector<std::pair<cl_mem, size_t>> p{{ink_cur_, 0}};
    if (c.prelude) p.push_back({ink_prelude_, 0});
    if (c.bank) p.push_back({ink_bank_out_, 0});
    for (int b = 0; b < c.nb; ++b) p.push_back({ink_blocks_, (size_t)b * blockB});
    for (int b = 0; b < c.nbank; ++b) p.push_back({ink_bank_, (size_t)b * blockB});
    for (int j = 0; j < c.ntap; ++j) p.push_back({dsp_tapsub_[j], 0});
    return p;
  }
  // rows [t0, t0 + T) of the call's hand-off before visit v: from pp_in_ into the buffers (load) or out to pp_out_
  void ink_pp_io(int v, int t0, int T, bool load) {
    const InkCut c = ink_cut_at(v);
    const size_t E = hp.n_embd, W = E * c.parts();
    const auto parts = ink_pp_parts(c);
    std::vector<float> tmp((size_t)T * E);
    for (size_t i = 0; i < parts.size(); ++i) {
      if (load) {
        for (int t = 0; t < T; ++t)
          std::copy(pp_in_ + (t0 + t) * W + i * E, pp_in_ + (t0 + t) * W + (i + 1) * E, tmp.begin() + (size_t)t * E);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, parts[i].first, CL_TRUE, parts[i].second, tmp.size() * 4, tmp.data(),
                                      0, nullptr, nullptr));
      } else {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, parts[i].first, CL_TRUE, parts[i].second, tmp.size() * 4, tmp.data(), 0,
                                     nullptr, nullptr));
        for (int t = 0; t < T; ++t)
          std::copy(tmp.begin() + (size_t)t * E, tmp.begin() + (size_t)(t + 1) * E,
                    pp_out_->data() + (t0 + t) * W + i * E);
      }
    }
  }
  int ink_pp_t0_ = 0;  // (the chunk's first row of the call: pp_load / pp_save, engine.h)

  // The whole chunk (run_layer's first layer runs it; x_ holds the embeddings, and on return the output mix's rows,
  // which head() then normalizes with output_norm and multiplies by the head)
  // (the execution order of the physical layers for this forward, the position in it, the layer after the current
  //  one, and the forward count: I1.7 step 2, read by engine_stream.h / engine_moe.h for Inkling only)
  std::vector<int> ink_order_;
  size_t ink_pos_ = 0;
  int ink_next_il_ = -1;
  uint64_t ink_seq_ = 0, ink_seq_xall_ = 0, ink_seq_xcpu_ = 0;
  void ink_forward(int T, int Mp) {
    const InkHp& k = ink_;
    ink_order_ = ink_visits(hp.n_layer, k.start, k.end, k.passes);
    const int V = (int)ink_order_.size();
    // (a layer split's segment: the visits [v0, v1) of this call; one GPU: all of them. A stage's later segments of the
    //  same forward find the rings guarded and the forward counted by its first)
    const int v0 = std::max(0, pp_seg_lo_), v1 = std::min(pp_seg_hi_, V);
    const auto in = [&](int v) { return v >= v0 && v < v1; };
    if (pp_seg_first_) ink_ring_guard(T);  // (a snapshot's window copied before this pass overwrites it)
    const int E = hp.n_embd;
    const size_t rowE = (size_t)E * 4, blockB = (size_t)max_chunk * rowE;
    // (a forward that stopped midway (an exception) may have left the loop's stream swapped, or its start set)
    if (ink_swaps_ & 1) std::swap(ink_cur_, ink_bank_out_);
    ink_swaps_ = 0, ink_sin_ = nullptr, ink_chain_nb_ = -1;
    // (a picture's rows, embed() or forward_embd, go in as the encoder gives them: only tokens take the token norm)
    for (int t = 0; v0 == 0 && t < T;) {
      const bool raw = !raw_rows_.empty() && raw_rows_[t];
      int n = 1;
      while (t + n < T && (!raw_rows_.empty() && raw_rows_[t + n]) == raw) ++n;
      if (raw) ink_copy(x_, t * rowE, ink_cur_, t * rowE, n * rowE);
      else ink_rmsnorm(from(x_, t * rowE), E, ink_tok_norm_, from(ink_cur_, t * rowE), n);
      t += n;
    }
    raw_rows_.clear();
    // (I1.7 step 2: the expert cache follows the execution order, not the layer index. ink_next_il_ is the physical
    //  layer that runs after the one about to run (-1 after the last, and after a segment's last: another GPU's): the
    //  prefetch reads its missing experts, and after layer end - 1 of an earlier pass that is layer start, not end.
    //  ink_seq_ counts the forward calls, so the MoE path's token boundary does not come from a layer index going
    //  down, which the loop does three times a token)
    if (pp_seg_first_) ++ink_seq_;
    int nb = 0;
    if (v0 > 0) {  // (a later segment: the hand-off of the one before, rows ink_pp_t0_ on of the call)
      ink_pp_io(v0, ink_pp_t0_, T, true);
      nb = ink_cut_at(v0).nb;
    }
    auto run_layer_at = [&](int v, int slot, bool msgs) {
      ink_pos_ = v;
      if (dsp_) dsp_tap((int)ink_pos_, T);  // (DSpark's taps: the stream as this visit starts, engine_dspark.h)
      ink_next_il_ = v + 1 < v1 ? ink_order_[v + 1] : -1;
      ++ink_pos_;
      ink_layer(slot, T, Mp, msgs, nb);
    };
    int v = 0;  // (the visit about to run)
    for (int il = 0; il < k.start; ++il, ++v)
      if (in(v)) run_layer_at(v, il, false);
    if (k.start < k.end) {
      const int np = in(v) ? nb : ink_cut_at(v).nb;
      // (2026-12-03: the loop without copies where its shape allows, Inkling 2 Mini's (start 6, end 18, block 6, three
      //  passes). The prelude's stream is block np, pushed by the core's first layer, a block start, in every pass: a
      //  later pass reads it there (ink_sin_). The previous pass's output stays in its buffer, the bank's output: the
      //  stream and ink_bank_out_ swap (an even number of times a forward, so they end where they began). The bank's
      //  one block is read in the blocks until the pass's second block start overwrites it, which moves it to
      //  ink_bank_ first (ink_chain_nb_). Otherwise, with DSpark (its taps read ink_cur_) and on a layer split (its
      //  hand-off names buffers), the copies of before. The same words: 23 launches a token fewer than the copies,
      //  design-step-waits.md step 1's follow-up)
      int cb = 0;
      for (int ip = k.start; ip < k.end; ++ip) cb += ip % k.block == 0;
      const bool direct =
          !dsp_ && opt.pp_size <= 1 && k.start % k.block == 0 && cb >= 1 && cb <= 2 && (k.passes - 1) % 2 == 0;
      if (!direct && in(v)) ink_copy(ink_cur_, 0, ink_prelude_, 0, rowE * T);
      for (int pass = 0; pass < k.passes; ++pass) {
        // (the bank: the previous pass's blocks after the first core one, and its output; a segment that starts
        //  inside a later pass has them from the hand-off)
        const int nbank = pass > 0 ? (in(v) ? nb - (np + 1) : cb - 1) : 0;
        if (pass > 0 && in(v)) {
          if (direct) {
            std::swap(ink_cur_, ink_bank_out_);
            ++ink_swaps_;
            ink_sin_ = ink_blockv_[np];
            ink_chain_nb_ = nbank ? np + 1 : -1;
          } else {
            for (int b = 0; b < nbank; ++b) ink_copy(ink_blocks_, (size_t)(np + 1 + b) * blockB, ink_bank_, (size_t)b * blockB, rowE * T);
            ink_copy(ink_cur_, 0, ink_bank_out_, 0, rowE * T);
            ink_copy(ink_prelude_, 0, ink_cur_, 0, rowE * T);
          }
          nb = np;
        }
        for (int ip = k.start; ip < k.end; ++ip, ++v) {
          if (!in(v)) continue;
          const int slot = pass == 0 ? ip : hp.n_layer + (pass - 1) * (k.end - k.start) + (ip - k.start);
          cl_mem bank = !nbank ? nullptr : direct && ink_chain_nb_ != -2 ? ink_blockv_[np + 1] : ink_bank_;
          if (pass > 0) ink_mix(bank, nbank, ink_bank_out_, inkl_[ip].msg_q, 4, ink_msgs_, T);
          run_layer_at(v, slot, pass > 0);
        }
        ink_chain_nb_ = -1;
      }
      if (ink_swaps_ & 1) throw std::logic_error("inkling2: the stream left in the bank's output buffer");
    }
    for (int il = std::max(k.end, k.start); il < hp.n_layer; ++il, ++v)
      if (in(v)) run_layer_at(v, il, false);
    ink_next_il_ = -1;
    if (v1 < V) {  // (a segment before the last: its hand-off to the next GPU's, pp_save)
      if (nb != ink_cut_at(v1).nb) throw std::logic_error("inkling2: the layer split's hand-off has the wrong blocks");
      return;
    }
    // the output's mix, into x_ (head(): output_norm, the head, the softcap)
    ink_mix(ink_blocks_, nb, ink_cur_, ink_out_res_q_, 1, x_, T);
    ink_dump("fin", 99, x_, (size_t)T * E, T);
    if (dsp_) dsp_after_forward(T);  // (DSpark: the last tap, the head's input; outside verification the context)
    written_hi_ = std::max(written_hi_, pos + T);  // (the rings' slots written: ink_ring_intact)
  }

  // the tokens' count (vocab_size_unpadded): the logits that are tokens, the head's first rows (runz --kl-ref)
 public:
  int ink_vocab() const { return ink_.nv; }
 private:

  // the logits past the vocabulary to -inf (rows of nl)
  // (split: this shard's vocabulary rows start at tpv_.first, the rows past the tokens by their global index)
  void ink_mask_logits(int rows, int nl) {
    const int nv = std::clamp(ink_.nv - (tp_on() ? (int)tpv_.first : 0), 0, nl);
    if (nl <= nv) return;
    cl_kernel kk = ink_k("ink_mask_logits");
    int n = nl, nvv = nv, r = rows;
    set_args(kk, 0, logits_, n, nvv, r);
    ink_run1("ink_mask_logits", kk, (size_t)(nl - nv) * rows);
  }
