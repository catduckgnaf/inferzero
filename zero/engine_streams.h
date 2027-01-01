// Residual streams read and written through small matrices (Hparams::hc_lin, NemoChonk), part of the Engine class. x_
// holds hc_n rows of n_embd a token, as Flash Next's. A layer part's input: the streams' sum with a weight each, RMS-
// normed, f32 in hco_ (or another buffer) and quantized in aq_ / asc_ / absum_; its output, left in hco_ as Flash
// Next's blocks leave theirs, goes back as streams = mix x streams + write x r. The parts themselves are the shared
// layers (layer_gdn, layer_attn, the experts), which take a prepared input wherever Hparams::streams() holds.

  struct Lend;  // (ARC_HYBRID=1, zero/mgpu/engine_lend.h: owned by PpEngine)
  Lend* lend_ = nullptr;
  bool lend_takes(const GpuWeight& w, int T, int Mp) const;
  void lend_run(const GpuWeight& w, int T, cl_mem out0, cl_mem out1 = nullptr);
  uint64_t lend_beside(const GpuWeight& up, int T, int Mp);
  bool lend_beside_get(uint64_t s, const GpuWeight& up, int T);
  struct Exchange;  // (what Lend and ExpertSplit share: the time limit, the failure, the events)
  // (ARC_EXPERT_SPLIT=1, zero/mgpu/engine_lend_experts.h: the routed experts in slices on a layer split's GPUs)
  struct ExpertSplit;
  ExpertSplit* xs_ = nullptr;
  int xs_stage_ = 0;
  cl_mem xs_tab_ = nullptr;  // (a worker's: the slice's table and an expert's down offset, while one runs)
  int xs_dn_ = 0;
  bool xs_moe(Layer& L, int T, int Mp, int tm, bool q2f);
  void xs_run(int il, cl_mem xt, int F, int up_bytes, int T, int Mp, cl_mem dst, int tm, bool q2f);
  cl_mem xtab_of(const Layer& L) const { return xs_tab_ ? xs_tab_ : xc_->xtab[L.il]; }
  std::array<float, 3> out_hcl_ = {};  // (the head's read)
  cl_mem hcm_ = nullptr;  // (the experts' input rows, f32: read before the layer's first part writes, used after it)
  std::vector<float> small_f32(const std::string& name, size_t n) {
    const GgufTensor& t = f_.get(name);
    if (t.nelements() != n) throw std::runtime_error("unexpected tensor shape: " + name);
    std::vector<float> v(n);
    dequant_row(t.type, t.data, (int)n, v.data());
    return v;
  }
  std::array<float, 3> load_stream_read(const std::string& name) {
    const auto v = small_f32(name, 3);
    return {v[0], v[1], v[2]};
  }
  void load_streams(Layer& L, const std::string& p) {
    const char* part[2] = {"hc_attn", "hc_ffn"};
    for (int b = 0; b < (L.ffn ? 2 : 1); ++b) {
      L.hcl_read[b] = load_stream_read(p + part[b] + "_read.weight");
      const auto m = small_f32(p + part[b] + "_mix.weight", 9), w = small_f32(p + part[b] + "_write.weight", 3);
      std::copy(m.begin(), m.end(), L.hcl_write[b].begin());
      std::copy(w.begin(), w.end(), L.hcl_write[b].begin() + 9);
    }
    L.attn_norm = load_vec(p + "attn_norm.weight", hp.n_embd);
    if (L.ffn) L.post_norm = load_vec(p + "ffn_norm.weight", hp.n_embd);
    if (L.ffn == 2) {
      L.hcl_read[2] = load_stream_read(p + "hc_moe_read.weight");
      L.moe_norm = load_vec(p + "ffn_pre_exp_norm.weight", hp.n_embd);
    }
  }
  // rows r0 .. r0 + T - 1 of the streams read with r and normed with w: f32 into dst, quantized into aq_ (act32: -1 the
  // f32 rows alone)
  void stream_read(const std::array<float, 3>& r, cl_mem w, int r0, int T, int Mp, int act32, cl_mem dst) {
    static const char* defs[2] = {"", "-DSTREAM_F32"};
    cl_kernel k = kernel("ops", defs[act32 < 0], "stream_read");
    struct alignas(16) F4 { float v[4]; } rd = {{r[0], r[1], r[2], 0.0f}};
    int E = hp.n_embd, a32 = std::max(act32, 0);
    float eps = hp.eps;
    set_args(k, 0, x_, r0, rd, w, E, Mp, T, eps, dst, aq_, asc_, absum_, a32);
    // (a 1-8 token pass where GpuDefaults::stream_row_wg is on: one work-group of 256 a valid row, each lane 1/256 of
    //  the row's squares, as a prompt's rows. As sub-groups of their own, run_rows_wide, each read the whole row of all
    //  three streams: 25 us a launch on a B50, 101 of them a token of NemoChonk. Not bit for bit, the sum's order.
    //  ARC_STREAM_WIDE=1 / 0: the sub-groups / the one work-group on any kind)
    static const int e = getenv("ARC_STREAM_WIDE") ? atoi(getenv("ARC_STREAM_WIDE")) : -1;
    const bool few = wide_rows(T), wide = few && (e >= 0 ? e != 0 : !gemm_defaults().stream_row_wg);
    size_t gws[2] = {256, (size_t)(few ? T : Mp)}, lws[2] = {256, 1};
    if (wide) run_rows_wide("stream_read", k, E, T);
    else run("stream_read", k, 2, gws, lws);
    h8_last_K_ = -1;
  }
  static constexpr std::array<float, 3> kFirstStream = {1.0f, 0.0f, 0.0f};
  // the drafter's layer (its MTP file has no streams): one residual, held in the first of the three, the others zero.
  // The experts read the row the attention reads, before it adds to it, through a norm of their own
  void load_streams_mtp(Layer& L, const std::string& p) {
    L.ffn = 2;
    for (int b = 0; b < 3; ++b) L.hcl_read[b] = kFirstStream;
    for (int b = 0; b < 2; ++b) L.hcl_write[b] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0};  // (mix: identity; write: s0)
    L.attn_norm = load_vec(p + "attn_norm.weight", hp.n_embd);
    L.post_norm = load_vec(p + "ffn_norm.weight", hp.n_embd);
    L.moe_norm = load_vec(p + "ffn_pre_exp_norm.weight", hp.n_embd);
  }
  // rows r0 .. r0 + n - 1 of the main model's residual x_ through the output norm, f32 into dst: what the drafters
  // read of a row (NemoChonk: the head's read of the streams)
  void out_norm_rows(const char* name, int r0, int n, int Mp, cl_mem dst) {
    if (hp.hc_lin) return stream_read(out_hcl_, out_norm_, r0, n, Mp, -1, dst);
    float eps = hp.eps;
    int E = hp.n_embd, wh = 1, a32 = 1;
    set_args(k_rmsnorm_, 0, x_, r0, out_norm_, E, Mp, n, eps, aq_, asc_, absum_, dst, wh, a32);
    size_t gws[2] = {256, (size_t)n}, lws[2] = {256, 1};
    run(name, k_rmsnorm_, 2, gws, lws);
  }
  // the streams after a layer part, whose output rows are in hco_
  void stream_write(const std::array<float, 12>& mw, int T) {
    cl_kernel k = kernel("ops", "", "stream_write");
    struct alignas(64) F16 { float v[16]; } a = {};
    std::copy(mw.begin(), mw.end(), a.v);
    int E = hp.n_embd;
    set_args(k, 0, x_, hco_, a, E);
    size_t gws[2] = {(size_t)E / 8, (size_t)T}, lws[2] = {256, 1};
    while (gws[0] % lws[0]) lws[0] /= 2;  // (the group must divide the row: 128 at a width of 3,072)
    run("stream_write", k, 2, gws, lws);
  }
  // The same two for hc_n streams whose weights are a row's own (kernels/ops.cl -DSTREAM_W): rows of hc_n read, hc_n
  // write and hc_n x hc_n mix weights in rw, ldw floats apart (0: one row for all)
  std::string stream_w_defs() const { return "-DSTREAM_W=" + std::to_string(hp.hc_n); }
  void stream_read_rows(const char* name, cl_mem rw, int ldw, cl_mem w, int r0, int T, int Mp, cl_mem dst) {
    cl_kernel k = kernel("ops", stream_w_defs(), "stream_read");
    int E = hp.n_embd, a32 = 1;
    float eps = hp.eps;
    set_args(k, 0, x_, r0, rw, ldw, w, E, Mp, T, eps, dst, aq_, asc_, absum_, a32);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    run(name, k, 2, gws, lws);
    h8_last_K_ = -1;
  }
  // part: the rows' weights made in the same launch (-DSTREAM_MIXP) from their products' partial sums, ns slices a row,
  // and stored in rw
  struct StreamMix {
    cl_mem part = nullptr, base = nullptr, scale = nullptr;
    int ns = 0, iters = 0;
    float ep = 0.0f;
  };
  void stream_write_rows(const char* name, cl_mem out, cl_mem rw, int ldw, int T, const StreamMix* mix = nullptr) {
    cl_kernel k = kernel("ops", stream_w_defs() + (mix ? " -DSTREAM_MIXP" : ""), "stream_write");
    int E = hp.n_embd;
    set_args(k, 0, x_, out, rw, ldw, E);
    if (mix) {
      int ns = mix->ns, xw = hp.hce(), it = mix->iters;
      float eps = hp.eps, ep = mix->ep;
      set_args(k, 5, mix->part, ns, xw, mix->base, mix->scale, eps, ep, it);
    }
    size_t gws[2] = {(size_t)E / 8, (size_t)T}, lws[2] = {256, 1};
    while (gws[0] % lws[0]) lws[0] /= 2;
    run(name, k, 2, gws, lws);
  }
  // (kv_only_: the drafter's upkeep, whose attention writes its K / V and stops; nothing reads the rest of the layer)
  void layer_streams(Layer& L, int T, int Mp) {
    if (L.ffn == 2 && !kv_only_)
      stream_read(L.hcl_read[2], L.moe_norm, 0, T, Mp, -1, hcm_);  // (before the first part writes)
    stream_read(L.hcl_read[0], L.attn_norm, 0, T, Mp, act32_for(false), hco_);
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else layer_attn(L, T, Mp);
    if (kv_only_) return;  // (TailStop)
    stream_write(L.hcl_write[0], T);
    if (dbg_rows) dbg_row(T - 1);
    if (L.ffn) {
      stream_read(L.hcl_read[1], L.post_norm, 0, T, Mp, 1, hco_);
      if (L.ffn == 2) layer_moe_latent(L, T, Mp);
      else ffn_relu2(L.up, L.down, T, Mp, "gemm_up", "gemm_down");
      stream_write(L.hcl_write[1], T);
    }
    if (dbg_rows) dbg_row(T - 1);
  }
  // hco_ = relu2(aq_ * up^T) * down^T (Hparams::ffn_relu2): the dense FFN, and the shared expert
  void ffn_relu2(const GpuWeight& up, const GpuWeight& down, int T, int Mp, const char* nu, const char* nd) {
    const int F = up.N;
    if (lend_takes(up, T, Mp)) lend_run(up, T, big_);
    else linear(nu, up, Mp, big_, F, 0, 0, 1);
    relu2_down(down, F, T, Mp, nd);
  }
  // ...its second half: big_'s F columns squared where positive, quantized into aq_, and the down product
  void relu2_down(const GpuWeight& down, int F, int T, int Mp, const char* nd) {
    if (!k_relu2_) k_relu2_ = kernel("ops", hp.relu2_plain ? "-DSWI_RELU2=2" : "-DSWI_RELU2", "swiglu_quant");
    int fused = 1, a32 = 1;
    set_args(k_relu2_, 0, big_, F, Mp, T, aq_, asc_, absum_, a32, fused);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    if (wide_rows(T)) run_rows_wide("swiglu_quant", k_relu2_, F, T);
    else run("swiglu_quant", k_relu2_, 2, gws, lws);
    h8_last_K_ = -1;
    if (lend_takes(down, T, Mp)) return lend_run(down, T, hco_);
    if (hp.one_mixer) tp_out(nd, down, Mp, 1);  // (into the residual)
    else tp_out_hc(nd, down, Mp, 1);
  }
  cl_kernel k_relu2_ = nullptr;
  // their weights: the router's f32 rows (fast mode: BF16) and its bias, the shared expert, the latent matrices
  void load_router_f32(Layer& L, const std::string& p) {
    const int E = hp.n_embd, Ef = hp.n_embd_file ? hp.n_embd_file : E, NE = hp.n_expert;
    const GgufTensor& r = f_.get(p + "ffn_gate_inp.weight");
    if (r.nelements() != (uint64_t)NE * Ef) throw std::runtime_error("unexpected MoE router shape");
    std::vector<float> v(opt.dry ? 0 : (size_t)NE * E);
    if (!opt.dry)
      for (int e = 0; e < NE; ++e) dequant_row(r.type, r.data + (size_t)e * (r.nbytes / NE), Ef, &v[(size_t)e * E]);
    L.router_w32 = fn_precise();
    if (L.router_w32) {
      L.router_bf16 = buf((size_t)NE * E * 4, v.data());
    } else {
      std::vector<uint16_t> bf(v.size());
      for (size_t i = 0; i < v.size(); ++i) bf[i] = bf16_round(v[i]);
      L.router_bf16 = buf((size_t)NE * E * 2, bf.data());
    }
    L.ebias = load_vec(p + "exp_probs_b.bias", NE);
  }
  void load_moe_latent(Layer& L, const std::string& p) {
    const int E = hp.n_embd, EL = hp.n_embd_exp, Fs = hp.n_ff_shexp;
    load_router_f32(L, p);
    L.up_sh = load_w(p + "ffn_up_shexp.weight");
    L.down_sh = load_w(p + "ffn_down_shexp.weight");
    L.lat_dn = load_w(p + "ffn_latent_down.weight");
    L.lat_up = load_w(p + "ffn_latent_up.weight");
    L.routed_norm = load_vec(p + "ffn_routed_norm.weight", EL);
    expect(L.up_sh, Fs, E, p + "ffn_up_shexp.weight");
    expect(L.down_sh, E, Fs, p + "ffn_down_shexp.weight");
    expect(L.lat_dn, EL, E, p + "ffn_latent_down.weight");
    expect(L.lat_up, E, EL, p + "ffn_latent_up.weight");
    load_experts(L, p);
  }
  static uint16_t bf16_round(float x) {  // (to the nearest, ties to even)
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
  }
  // the router's logits of the rows in hcm_, f32, into rl_
  // (the sigmoid router with a bias and a scale: the options of moe.cl's routing kernels for latent experts)
  std::string lat_route_defs() const { return " -DROUTE_SIG -DRSCALE=" + flt_def(hp.expert_scale); }
  void router_f32(const Layer& L, int T, int Mp) {
    const int E = hp.n_embd, NE = hp.n_expert;
    gemm::F32In a;
    a.in = hcm_, a.ld_in = E, a.K = E, a.w = L.router_bf16, a.wtype = L.router_w32 ? (int)GGML_F32 : (int)GGML_BF16;
    a.N = NE, a.C = rl_, a.ldc = NE, a.T = T, a.Mp = Mp, a.tiles_from = INT_MAX;
    // (ARC_MOE_ROUTE_EPI: one token's routing in this launch; layer_moe then skips moe_route)
    if (T == 1 && !gc_rl_) {
      mroute_arm(L, lat_route_defs());
      mroute_.bias = L.ebias;
    }
    linear_f32("gemm_router", a);
    mroute_.armed = false;
  }
  // Up to 8 rows: the shared expert with its activations past the FFN input in the same buffers (views, as
  // ARC_MOE_GU_SWQ's), so the experts read the input as rmsnorm_quant wrote it and quant_rows' launch is saved: only
  // for a layer whose experts and shared expert read the same rows (layer_one_mixer; not NemoChonk's). False
  // where they do not fit before the two-pass residuals (or the buffers' ends), or with H8's float copy: nothing run
  bool shexp_beside(Layer& L, int T, int Mp) {
    const size_t E = hp.n_embd, F = L.up_sh.N, M = Mp;
    if (T > 8 || !h8f_defs_.empty()) return false;
    auto up = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t oa = up(M * E), os = up(M * (E / 32) * 4), ob = up(M * (E / 16) * 2);
    const size_t ra = q2mm_ ? q2_aq_ : aq_->size, rs = q2mm_ ? q2_sc_ : asc_->size, rb = q2mm_ ? q2_ab_ : absum_->size;
    if (oa + M * F > ra || os + M * (F / 32) * 4 > rs || ob + M * (F / 16) * 2 > rb) return false;
    struct Beside {
      Engine& e;
      cl_mem a, s, b;
      ~Beside() { e.aq_ = a, e.asc_ = s, e.absum_ = b; }
    } keep{*this, aq_, asc_, absum_};
    cl_mem va = from(aq_, oa), vs = from(asc_, os), vb = from(absum_, ob);
    // (the up product reads the input; ffn_relu2's activations and its down product take the views)
    linear("gemm_up_sh", L.up_sh, Mp, big_, (int)F, 0, 0, 1);
    aq_ = va, asc_ = vs, absum_ = vb;
    relu2_down(L.down_sh, (int)F, T, Mp, "gemm_down_sh");
    return true;
  }
  // The experts in their latent space beside the shared expert: hco_ = shared(h) + up(rmsnorm(sum)). In: h quantized in
  // aq_, the experts' input rows in hcm_. layer_moe runs the experts on the latent rows, as it does Inkling 2's: their
  // input in aq_, the router's logits in rl_, the sum into lat_
  void layer_moe_latent(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, EL = hp.n_embd_exp;
    const uint64_t ls = lend_beside(L.up_sh, T, Mp);  // (ARC_HYBRID=1: on another GPU meanwhile)
    if (!ls) ffn_relu2(L.up_sh, L.down_sh, T, Mp, "gemm_up_sh", "gemm_down_sh");
    router_f32(L, T, Mp);
    quant_rows(hcm_, E, Mp, T, 1);  // (not shexp_beside: hcm_ is a read of the streams of its own, not the shared
                                    //  expert's input)
    linear("gemm_lat_down", L.lat_dn, Mp, lat_, EL, 0, 0, 1);
    quant_rows(lat_, EL, Mp, T, 1);
    layer_moe(L, T, Mp);
    if (ls && !lend_beside_get(ls, L.up_sh, T)) {  // (its GPU failed: here, the input read again)
      stream_read(L.hcl_read[1], L.post_norm, 0, T, Mp, 1, hco_);
      ffn_relu2(L.up_sh, L.down_sh, T, Mp, "gemm_up_sh", "gemm_down_sh");
    }
    rmsnorm_quant(lat_, 0, L.routed_norm, EL, Mp, T, 1);
    tp_out_to("gemm_lat_up", L.lat_up, Mp, 1, hco_, true);
  }
