// Nemotron-H with experts (Nemotron 3 Nano, Nemotron-Labs Cascade 3; GGUF architecture nemotron_h_moe), part of the
// Engine class: one residual stream, x += mixer(RMS norm(x)), each layer one mixer (Hparams::one_mixer): Mamba-2,
// attention without positions, norms or gate (layer_float_attn), or the experts beside a shared expert, both with
// a plain squared ReLU and no gate matrix.
//
// The width: 2,688 is no multiple of 256, which the shared products read a row in. The residual is kept 2,816 wide, the
// last 128 values zeros: the matrices padded with zero columns and rows (load_w), the norms' weights with zeros. An RMS
// norm divides by the padded width, so its weights are times sqrt(r) and its eps times r, r = 2,688 / 2,816: the same
// values. llama.cpp's graph (src/models/nemotron-h.cpp) is the reference; tools/ref_nemotron.h follows it in f32.

  void load_hparams_nemotron() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    auto per_layer = [&](const std::string& k, int il) {  // (a value a layer, or one for all)
      const auto* v = f_.get_ints(a + "." + k);
      return v ? il < (int)v->size() ? (int)(*v)[il] : 0 : (int)f_.get_int(a + "." + k, 0);
    };
    const int blocks = I("block_count"), nextn = (int)f_.get_int(a + ".nextn_predict_layers", 0);
    if (blocks <= 0 || blocks > 4096 || nextn < 0 || nextn >= blocks)
      throw std::runtime_error("invalid block_count / nextn_predict_layers in the GGUF");
    hp.n_layer = blocks - nextn;
    const int E = I("embedding_length");
    if (E <= 0 || E % 32) throw std::runtime_error("unsupported Nemotron-H width " + std::to_string(E));
    hp.n_embd = padded_k(E);
    hp.n_embd_file = hp.n_embd == E ? 0 : E;
    const float eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-5);
    hp.eps = eps * ((float)E / (float)hp.n_embd);
    hp.one_mixer = true;
    hp.rec_layers.assign(blocks, 0);
    hp.ffn_kind.assign(blocks, 0);
    int first_att = -1;
    for (int il = 0; il < blocks; ++il) {
      const int nkv = per_layer("attention.head_count_kv", il), ff = per_layer("feed_forward_length", il);
      const std::string p = "blk." + std::to_string(il) + ".";
      if (ff > 0) {
        hp.ffn_kind[il] = f_.find(p + "ffn_gate_inp.weight") ? 2 : 1;
        if (hp.ffn_kind[il] == 1) hp.n_ff = std::max(hp.n_ff, padded_k(ff));
        continue;
      }
      hp.rec_layers[il] = nkv == 0;
      if (nkv == 0) continue;
      const int nh = per_layer("attention.head_count", il);
      if ((hp.n_head_kv && nkv != hp.n_head_kv) || (hp.n_head && nh != hp.n_head))
        throw std::runtime_error("Nemotron-H: attention layers of different sizes are not supported");
      hp.n_head_kv = nkv, hp.n_head = nh;
      if (first_att < 0) first_att = il;
    }
    if (first_att < 0 || first_att >= hp.n_layer)
      throw std::runtime_error("Nemotron-H: no attention layer in the GGUF");
    hp.full_attn_interval = first_att + 1;  // (the shared code's index of an attention layer; recurrent(): rec_layers)
    // Mamba-2
    hp.mamba2 = true;
    hp.mamba_eps = eps;
    hp.ssm_d_state = I("ssm.state_size");
    hp.ssm_nk = I("ssm.group_count");
    hp.ssm_nv = I("ssm.time_step_rank");
    hp.ssm_d_inner = I("ssm.inner_size");
    hp.conv_k = I("ssm.conv_kernel");
    // the attention
    hp.head_dim = I("attention.key_length");
    hp.qk_norm = false;
    hp.attn_gate = gemm::AttnGate::None;
    kf16_ = true;  // (the float attention's K rows: float_attn_model)
    hp.n_rot = 0;
    hp.rope_norm = true;  // (the sized prep, for heads of other than 256 values; no rotation at n_rot 0)
    // the FFNs
    hp.ffn_relu2 = hp.relu2_plain = true;
    hp.moe = hp.moe_std = std::find(hp.ffn_kind.begin(), hp.ffn_kind.end(), 2) != hp.ffn_kind.end();
    if (hp.moe) {
      const int il = (int)(std::find(hp.ffn_kind.begin(), hp.ffn_kind.end(), 2) - hp.ffn_kind.begin());
      const std::string p = "blk." + std::to_string(il) + ".";
      const GgufTensor& up = f_.get(p + "ffn_up_exps.weight");
      const GgufTensor& sh = f_.get(p + "ffn_up_shexp.weight");
      if (up.dims.size() != 3 || sh.dims.size() != 2) throw std::runtime_error("unexpected expert tensor " + up.name);
      hp.n_expert = I("expert_count");
      hp.n_expert_used = per_layer("expert_used_count", il);
      hp.n_ff_exp = (int)up.dims[1];
      hp.n_ff_exp_pad = padded_k(hp.n_ff_exp);
      hp.n_ff_shexp = padded_k((int)sh.dims[1]);
      hp.n_embd_exp = hp.n_embd;  // (the experts on the residual's own width, by the latent experts' path)
      hp.expert_scale = (float)f_.get_float(a + ".expert_weights_scale", 1.0);
      if (hp.expert_scale == 0.0f) hp.expert_scale = 1.0f;
      if (hp.n_expert < 16 || hp.n_expert > 512 || hp.n_expert % 16 || hp.n_expert_used < 1 || hp.n_expert_used > 16 ||
          I("expert_gating_func", 2) != 2 || f_.get_int(a + ".expert_weights_norm", 0) == 0 ||
          f_.get_int(a + ".moe_latent_size", 0) > 0)
        throw std::runtime_error("Nemotron-H: unsupported expert dimensions or router");
    }
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || tok_embd_->dims[0] != (uint64_t)E)
      throw std::runtime_error("invalid token_embd.weight in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    const int G = hp.ssm_nk, H = hp.ssm_nv, Di = hp.ssm_d_inner, gv = G > 0 ? Di / G : 0;
    if (hp.head_dim != 128 || hp.n_head <= 0 || hp.n_head % hp.n_head_kv || (hp.n_head * hp.head_dim) % 256 ||
        I("attention.value_length", hp.head_dim) != hp.head_dim || hp.ssm_d_state != 128 || hp.conv_k != 4 || G <= 0 ||
        H <= 0 || H % G || Di % 256 || Di % H || Di % G || (Di / H) % 16 || (gv != 128 && gv % 256))
      throw std::runtime_error("unsupported Nemotron-H dimensions");
    if (const int nsp = attn_nsp(); nsp & (nsp - 1))
      throw std::runtime_error("unsupported Nemotron-H attention: " + std::to_string(hp.n_head / hp.n_head_kv) +
                               " q heads per kv head");
  }
  // sqrt(r): an RMS norm's weights over the padded width (above)
  float norm_scale() const { return hp.n_embd_file ? std::sqrt((float)hp.n_embd_file / (float)hp.n_embd) : 1.0f; }
  // a norm's weights over the residual, padded with zeros
  cl_mem load_norm_pad(const std::string& name) {
    const GgufTensor& t = f_.get(name);
    const int E = hp.n_embd_file ? hp.n_embd_file : hp.n_embd;
    if (t.nelements() != (uint64_t)E) throw std::runtime_error("unexpected tensor shape: " + name);
    std::vector<float> v(hp.n_embd, 0.0f);
    if (!opt.dry) dequant_row(t.type, t.data, E, v.data());
    for (float& x : v) x *= norm_scale();
    return buf(v.size() * 4, v.data());
  }
  // the rows a matrix of N rows gets: the residual's and the shared expert's widths padded
  int padded_rows(int N) const {
    const bool sh = hp.n_ff_shexp > 0 && N % 256 && padded_k(N) == hp.n_ff_shexp;
    return hp.n_embd_file && (N == hp.n_embd_file || sh) ? padded_k(N) : N;
  }
  // t's rows padded to whole superblocks, in `keep` (float types as f32): the output head. (The whole matrix at once;
  //  a float head of a model with a padded width would take N x K floats of RAM here: no model known has both)
  GgufTensor padded_tensor(const GgufTensor& t, std::vector<uint8_t>& keep) {
    const int K = (int)t.dims[0], N = (int)t.dims[1], Kp = padded_k(K);
    GgufTensor r = t;
    r.dims[0] = (uint64_t)Kp;
    if (float_type(t.type)) r.type = GGML_F32;
    int blk = 0, bytes = 0;
    ggml_block_info(r.type, blk, bytes);
    if (K % blk || Kp % blk || (blk >= 256 && K % 256)) throw std::runtime_error("unsupported row length: " + t.name);
    const size_t rb = (size_t)Kp / blk * bytes;
    r.nbytes = (uint64_t)N * rb;
    if (opt.dry) return r;
    keep.assign((size_t)N * rb, 0);
    if (float_type(t.type)) {
      for (int i = 0; i < N; ++i)
        dequant_row(t.type, t.data + (size_t)i * (t.nbytes / N), K, (float*)(keep.data() + (size_t)i * rb));
    } else {
      pad_small_block_rows(t.type, t.data, N, K, keep.data());
    }
    r.data = keep.data();
    return r;
  }

  // ---- Mamba-2
  int mamba_p() const { return 2 * hp.ssm_d_inner + 2 * hp.ssm_nk * hp.ssm_d_state + hp.ssm_nv; }  // (ssm_in's rows)
  void load_mamba(Layer& L, const std::string& p) {
    const int Di = hp.ssm_d_inner, C = hp.conv_dim(), H = hp.ssm_nv;
    L.wq = load_w(p + "ssm_in.weight");
    expect(L.wq, mamba_p(), hp.n_embd, p + "ssm_in.weight");
    L.ssm_out = load_w(p + "ssm_out.weight");
    expect(L.ssm_out, hp.n_embd, Di, p + "ssm_out.weight");
    L.conv_w = load_vec(p + "ssm_conv1d.weight", 4 * C);
    L.conv_b = load_vec(p + "ssm_conv1d.bias", C);
    L.dt_bias = load_vec(p + "ssm_dt.bias", H);
    L.ssm_a = load_vec(p + "ssm_a", H);
    L.ssm_d = load_vec(p + "ssm_d", H);
    L.ssm_norm = load_vec(p + "ssm_norm.weight", Di);
    L.conv_state = buf(conv_bytes());
    L.S = buf(state_bytes());
    if (opt.mtp || copy_on()) {  // (what a verification pass keeps for verify_done)
      const size_t g0 = gpu_bytes, rows = 1 + kMaxDrafts;
      L.S_next = buf(state_bytes());
      L.conv_pre = buf(conv_bytes());
      L.xin = buf(rows * C * 4);
      L.qkvin = buf(rows * mamba_p() * 4);
      mem_mtp_ += gpu_bytes - g0;
    }
  }
  // the conv's history after T rows of `in` (ssm_in's)
  void mamba_hist(cl_mem in, cl_mem conv_state, int T) {
    const int C = hp.conv_dim();
    set_args(k_mb_hist_, 0, in, mamba_p(), hp.ssm_d_inner, conv_state, C, T);
    size_t g = ((size_t)C + 255) / 256 * 256, l = 256;
    run("mamba_conv_hist", k_mb_hist_, 1, &g, &l);
  }
  // the state S after T rows of `in` and the conv's rows cv, into Sout; the heads' outputs into y
  void mamba_recur(Layer& L, cl_mem in, cl_mem cv, int T, cl_mem y, cl_mem Sout) {
    const int Di = hp.ssm_d_inner, C = hp.conv_dim(), dto = Di + C;
    set_args(k_mb_recur_, 0, in, mamba_p(), dto, cv, C, Di, hp.ssm_nv, L.dt_bias, L.ssm_a, L.ssm_d, L.S, T, y, Sout);
    size_t g = (size_t)Di, l = 64;
    run("mamba_recur", k_mb_recur_, 1, &g, &l);
  }
  // verify_done: the states after the first `rows` tokens of the verification pass, from the states before it (the
  // same kernels on the same rows: the values the pass computed there); the caller swaps S and S_next
  void mamba_replay(Layer& L, int rows) {
    mamba_recur(L, L.qkvin, L.xin, rows, o_, L.S_next);
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.conv_pre, L.conv_state, 0, 0, conv_bytes(), 0, nullptr, nullptr));
    mamba_hist(L.qkvin, L.conv_state, rows);
  }
  void layer_mamba2(Layer& L, int T, int Mp) {
    const int Di = hp.ssm_d_inner, C = hp.conv_dim(), H = hp.ssm_nv, G = hp.ssm_nk, P = mamba_p();
    if (!k_mb_recur_) {
      k_mb_conv_ = kernel("ops", "", "mamba_conv");
      k_mb_conv1_ = kernel("ops", "-DMB_HIST", "mamba_conv");
      k_mb_hist_ = kernel("ops", "", "mamba_conv_hist");
      k_mb_recur_ = kernel("ops", "-cl-intel-256-GRF-per-thread -DMB_DV=" + std::to_string(Di / H) + " -DMB_G=" +
                                      std::to_string(G), "mamba_recur");
      k_mb_norm_ = kernel("ops", h8f_defs_ + " -DMB_GV=" + std::to_string(Di / G), "mamba_norm_quant");
    }
    rmsnorm_quant(x_, 0, L.attn_norm, hp.n_embd, Mp, T, act32_for(false));
    linear("gemm_ssm_in", L.wq, Mp, big_, P, 0, 0, act32_for(false));
    // (a batched pass: each sequence on its rows and its slot's states)
    auto seq = [&](int r0, int Tq) {
      cl_mem in = from(big_, (size_t)r0 * P * 4), cv = from(conv_out_, (size_t)r0 * C * 4),
             y = from(o_, (size_t)r0 * Di * 4);
      // (one token: the conv updates its history itself; a verification pass keeps the history from before it)
      const bool one = Tq == 1 && !spec_;
      cl_kernel kc = one ? k_mb_conv1_ : k_mb_conv_;
      set_args(kc, 0, in, P, Di, L.conv_state, L.conv_w, L.conv_b, C, Tq, cv);
      size_t gws[2] = {(size_t)C / 128 * 16, (size_t)Tq}, lws[2] = {64, 1};
      while (gws[0] % lws[0]) lws[0] /= 2;
      run("mamba_conv", kc, 2, gws, lws);
      if (spec_) {  // (a verification pass: what mamba_replay needs)
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.conv_state, L.conv_pre, 0, 0, conv_bytes(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, in, L.qkvin, 0, 0, (size_t)Tq * P * 4, 0, nullptr, nullptr));
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, cv, L.xin, 0, 0, (size_t)Tq * C * 4, 0, nullptr, nullptr));
      }
      if (!one) mamba_hist(in, L.conv_state, Tq);
      mamba_recur(L, in, cv, Tq, y, spec_ ? L.S_next : L.S);
    };
    if (batch_.empty()) seq(0, T);
    else
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        seq(q.row, q.n);
      }
    if (kv_only_) return;  // (a prompt chunk's last layer: its states are written)
    const int a_out = act32_for(true);
    float eps = hp.mamba_eps;
    set_args(k_mb_norm_, 0, o_, big_, P, L.ssm_norm, Di, Mp, T, eps, aq_, asc_, absum_, a_out);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    run("mamba_norm_quant", k_mb_norm_, 2, gws, lws);
    h8_last_K_ = -1;
    tp_out("gemm_ssm_out", L.ssm_out, Mp, a_out);
  }
  cl_kernel k_mb_conv_ = nullptr, k_mb_conv1_ = nullptr, k_mb_hist_ = nullptr,
            k_mb_recur_ = nullptr, k_mb_norm_ = nullptr;

  // ---- the layers
  void load_moe_plain(Layer& L, const std::string& p) {
    load_router_f32(L, p);
    L.up_sh = load_w(p + "ffn_up_shexp.weight");
    L.down_sh = load_w(p + "ffn_down_shexp.weight");
    expect(L.up_sh, hp.n_ff_shexp, hp.n_embd, p + "ffn_up_shexp.weight");
    expect(L.down_sh, hp.n_embd, hp.n_ff_shexp, p + "ffn_down_shexp.weight");
    load_experts(L, p);
  }
  void layer_one_mixer(Layer& L, int T, int Mp) {
    if (hp.recurrent(L.il)) {
      layer_mamba2(L, T, Mp);
    } else if (L.ffn == 1) {
      rmsnorm_quant(x_, 0, L.attn_norm, hp.n_embd, Mp, T, 1);
      ffn_relu2(L.up, L.down, T, Mp, "gemm_up", "gemm_down");
    } else if (L.ffn == 2) {
      // (the normed rows in f32 too, for the router, and quantized again for the experts: the shared expert's
      //  activations take their place in aq_)
      int r0 = 0, E = hp.n_embd, wh = 1, a32 = 1;
      float eps = hp.eps;
      set_args(k_rmsnorm_, 0, x_, r0, L.attn_norm, E, Mp, T, eps, aq_, asc_, absum_, hcm_, wh, a32);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      run("rmsnorm_quant", k_rmsnorm_, 2, gws, lws);
      h8_last_K_ = -1;
      router_f32(L, T, Mp);
      if (!shexp_beside(L, T, Mp)) {
        ffn_relu2(L.up_sh, L.down_sh, T, Mp, "gemm_up_sh", "gemm_down_sh");
        quant_rows(hcm_, E, Mp, T, 1);
      }
      layer_moe(L, T, Mp);  // (x_ += the experts' sum)
    } else {
      layer_attn(L, T, Mp);
    }
    if (dbg_rows) dbg_row(T - 1);
    if (dfl_) dfl_capture(L.il, T, Mp);
  }
