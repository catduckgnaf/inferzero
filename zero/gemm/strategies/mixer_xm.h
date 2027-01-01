// Qwen4's hyper-connection mixers in 16-bit floats on 16-lane XMX (zero/kernels/hc_xm.cl; ARC_HC_XM, fast mode),
// instead of hc_mix's int8 form; from inferzero-140V (NOTICE), changed. A part of class Engine (zero/engine.h),
// included inside the class body, not a header of its own.
//
// At load every layer's down (Q8_0) and up (the file's Q6_K) rows are laid 16 side by side (hx_turn); no other kernel
// reads such rows, so hx_turn decides once, after the XMX check and once every kernel has built, and a pass of any
// length takes the kernels here afterwards. The output's mixer and the MTP block's keep hc_mix.
//
// A prompt chunk (over 8 rows): from its first layer to its last the residual streams lie in x_ (or the chunk's view of
// it) as halves in tiles of 16 tokens, in the buffer's first half; the streams' 1 / rms follow in its second half.
// Whoever reads the streams as floats comes after hx_leave (the n-gram block, the end of the layers). hc_gate_, which
// the int8 form fills with gates, holds the small arrays between these kernels.

  bool hx_turned_ = false;             // the layers' mixers are laid out for these kernels, and for no others
  cl_mem hx_w_[2][2] = {};             // a chunk's staged rows: [attention / FFN mixer][down / up]
  const void* hx_own_[2] = {};         // (whose they are: a layer's chunks after the first find them made)
  std::set<cl_mem> hx_live_;           // the streams that are in halves now
  bool hx_due_ = false;                // (a chunk's block output still to be added: by the next hx_down, or hx_flush)
  int hx_gi_ = 0;                      // (which of the two hx_g the last hx_lo wrote)
  bool hx_pend_ = false;               // (a small pass's block output still to be added: hco_, weights in hc_lo_)
  cl_mem hx1_b_ = nullptr;
  int hx_n() const { return hp.hc_lr + 16; }  // (down's outputs: the low rank, the 4 inject logits, zeros)
  cl_kernel hx_kernel(const char* name, const std::string& defs, bool big = true) {
    return kernel("hxm", (big ? "-cl-intel-256-GRF-per-thread " : "") + defs, name);
  }
  std::string hx1_defs(int T) const {
    return " -DTR=" + std::to_string(T) + (hx1_slice(T) == 512 ? "" : " -DSL=" + std::to_string(hx1_slice(T)));
  }
  // The values of a slice of the down projection's sums (-DSL), a thread for 16 of its rows: 256 where the GPU has the
  // threads for all of those at once (128 registers: one row to four), else 512
  int hx1_slice(int T) const {
    const size_t items = (size_t)(hx_n() / 16) * (hp.hce() / 256);
    return T <= 4 && xm_groups() * 64 >= items ? 256 : 512;
  }
  // hx1_up's outputs a work-group where it quantizes the block's input itself (-DHX_QEND, one row to four), 0: a launch
  // of its own does (hx1_quant). A group's threads are all four streams' of those outputs, and there are as many groups
  // as the cores hold one each, in powers of two: 16 of 128 on 20 cores, 8 of 256 on 8
  int hx1_qend(int T) const {
    if (T > 4) return 0;
    int n = 256;
    while (n > 64 && (size_t)hp.n_embd / n * 2 <= xm_groups()) n /= 2;
    return n;
  }
  std::string hx1_qdefs(int T) const {
    const int n = hx1_qend(T);
    return n ? " -DHX_QEND=" + std::to_string(n) : "";
  }
  // (hx_down with the block before's output still to add)
  std::string hx_pend_defs() const {
    return "-DHX_DOWN -DHX_PEND -DHX_YB=" + std::to_string(hp.n_embd * 4 - 1);
  }
  bool hx_on(int T) const { return hx_turned_ && T > 8; }
  // hc_gate_'s parts: down's sums [T][4][272] halves, the up projection's input [T][256] halves, the streams' weights
  // [T][4] floats (the last block's and the next one's), the block's input [T][E] halves
  cl_mem hx_p() { return hc_gate_; }
  cl_mem hx_a() { return from(hc_gate_, (size_t)max_chunk * 4 * hx_n() * 2); }
  cl_mem hx_g(int i) {
    return from(hc_gate_, (size_t)max_chunk * ((4 * hx_n() + hp.hc_lr) * 2 + (i ? 16 + hp.n_embd * 2 : 0)));
  }
  cl_mem hx_m() { return from(hc_gate_, (size_t)max_chunk * ((4 * hx_n() + hp.hc_lr) * 2 + 16)); }
  // the streams' 1 / rms [T][4] floats
  cl_mem hx_rinv() { return from(x_, (size_t)max_chunk * hp.hce() * 2); }

  // x_'s float rows into tiles
  void hx_enter(int T) {
    const size_t tiles = ((size_t)T + 63) / 64 * 4;
    cl_kernel k = hx_kernel("hx_in", "-DHX_CONV");
    set_args(k, 0, x_, hc_gate_, T);
    size_t gws[2] = {64, tiles}, lws[2] = {16, 1};
    run("hc_conv", k, 2, gws, lws);
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hc_gate_, x_, 0, 0, tiles * 16 * hp.hce() * 2, 0, nullptr, nullptr));
    hx_live_.insert(x_), hx_due_ = false;
  }
  // and back
  void hx_leave(int T) {
    hx_flush(T);
    if (!hx_live_.erase(x_)) return;
    const size_t tiles = ((size_t)T + 15) / 16;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hc_gate_, 0, 0, tiles * 16 * hp.hce() * 2, 0, nullptr, nullptr));
    cl_kernel k = hx_kernel("hx_out", "-DHX_CONV");
    int r0 = 0;
    set_args(k, 0, x_, hc_gate_, r0, T, r0);
    size_t gws[2] = {64, tiles}, lws[2] = {16, 1};
    run("hc_conv", k, 2, gws, lws);
  }
  // the streams += their weights times the block's output (hco_, floats): by the next mixer of these rows where it
  // follows at once (hx_down -DHX_PEND; the same bits), else here (hx_flush)
  void hx_flush(int T) {
    if (!hx_due_) return;
    cl_kernel k = hx_kernel("hx_add", "-DHX_ADD");
    set_args(k, 0, x_, hco_, hx_g(hx_gi_));
    size_t gws[2] = {64, ((size_t)T + 15) / 16}, lws[2] = {16, 1};
    launch_bytes((uint64_t)T * hp.hce() * 4 + (uint64_t)T * hp.n_embd * 4);
    run("hc_combine", k, 2, gws, lws);
    hx_due_ = false;
  }
  // a chunk's mixer in front of block b (0 the attention's, 1 the FFN's): its input quantized into aq_ / asc_ / absum_
  void hx_mix(Layer& L, int b, int T, int Mp) {
    const GpuWeight &down = L.hc_down[b], &up = L.hc_up[b];
    if (hx_own_[b] != &L) {
      cl_kernel k = hx_kernel("hx_stage_down", "-DHX_STAGET");
      set_args(k, 0, down.raw, L.hc_norm[b], hx_w_[b][0]);
      size_t gws[2] = {(size_t)hx_n(), (size_t)hp.hce() / 256}, lws[2] = {16, 1};
      run("hc_stage", k, 2, gws, lws);
      cl_kernel u = hx_kernel("hx_stage_up", "-DHX_STAGET");
      set_args(u, 0, up.raw, hx_w_[b][1]);
      size_t g1 = hp.hce(), l1 = 16;
      run("hc_stage", u, 1, &g1, &l1);
      hx_own_[b] = &L;
    }
    int tiles = (T + 63) / 64, MM = Mp;
    {
      cl_kernel k = hx_kernel("hx_down", hx_due_ ? hx_pend_defs() : "-DHX_DOWN");
      float eps = hp.eps;
      set_args(k, 0, x_, hx_w_[b][0], hx_p(), hco_, hx_g(hx_gi_), hx_rinv(), eps);
      size_t ld = hp.hc_lr / 4, gd = (size_t)tiles * hp.hc_n * ld;  // (LR / 64 threads a group)
      launch_bytes((uint64_t)T * (hp.hce() * 2 + (hx_due_ ? hp.hce() * 2 + hp.hce() * 4 : 0)) +
                       (uint64_t)hx_n() * hp.hce() * 2,
                   2ull * T * hx_n() * hp.hce(), false);
      run("hc_down", k, 1, &gd, &ld);
      hx_due_ = false, hx_gi_ ^= 1;
    }
    {
      cl_kernel k = hx_kernel("hx_lo", "-DHX_LO");
      set_args(k, 0, hx_p(), hx_rinv(), hx_a(), hx_g(hx_gi_), T);
      size_t gws[2] = {16, (size_t)tiles * 4}, lws[2] = {16, 1};
      run("hc_lo", k, 2, gws, lws);
    }
    {
      cl_kernel k = hx_kernel("hx_up", "-DHX_UP");
      set_args(k, 0, x_, hx_w_[b][1], hx_a(), hx_rinv(), L.hc_norm[b], hx_m(), tiles);
      launch_bytes((uint64_t)T * (hp.hce() * 2 + hp.n_embd * 2) + (uint64_t)hp.hce() * hp.hc_lr * 2,
                   2ull * T * hp.hc_lr * hp.hce(), false);
      size_t g1 = xm_groups() * 512, l1 = 512;
      run("hc_up", k, 1, &g1, &l1);
    }
    {
      cl_kernel k = hx_kernel("hx_quant", "-DHX_QUANT", false);
      set_args(k, 0, hx_m(), aq_, asc_, absum_, MM, T);
      size_t gws[2] = {(size_t)16 * hp.n_embd / 128, ((size_t)Mp + 15) / 16}, lws[2] = {16, 1};
      run("hc_quant", k, 2, gws, lws);
    }
    h8_pre_live_ = false, h8_last_K_ = -1;
  }

  // ---- a pass of 1 - 8 rows: the mixer in front of block b, with the block output before it still to add (hx_pend_)
  void hx1_mix(Layer& L, int b, int T, int Mp) {
    const size_t KS = hp.hce() / 256, P = 8 * KS * hx_n() * 4, S = (8 * KS * 4 + 63) / 64 * 64, G = 8 * 4 * 4;
    cl_mem p = hx1_b_, sq = from(hx1_b_, P), gw = from(hx1_b_, P + S), mp = from(hx1_b_, P + S + (G + 63) / 64 * 64);
    const bool big = T > 4;
    const size_t l = big ? 512 : 1024;
    size_t g1 = xm_groups() * l, l1 = l;
    int add = hx_pend_ ? 1 : 0;
    float eps = hp.eps;
    {
      cl_kernel k = hx_kernel("hx1_down", "-DHX1_DOWN" + hx1_defs(T), big);
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_down[b].raw, p, sq, gw, add);
      launch_bytes((uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)T * (hp.hce() * 4 + hp.n_embd * 4));
      run("hc_down1", k, 1, &g1, &l1);
    }
    const int qend = hx1_qend(T);
    int MM = Mp;
    {
      cl_kernel k = hx_kernel("hx1_up", "-DHX1_UP" + hx1_defs(T) + hx1_qdefs(T), big);
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_up[b].raw, p, sq, gw, mp, eps, add);
      if (qend) set_args(k, 11, hco_, aq_, asc_, absum_, MM);
      launch_bytes((uint64_t)hp.hce() * 216 + (uint64_t)T * hp.hce() * 12);
      // (a thread makes 16 outputs and no more: as many groups as all of them take)
      size_t lu = qend ? (size_t)qend * hp.hc_n : l;
      size_t gu = qend ? (size_t)hp.hce() : std::max(g1, ((size_t)hp.hce() + l - 1) / l * l);
      run("hc_up1", k, 1, &gu, &lu);
    }
    if (!qend) {
      cl_kernel k = hx_kernel("hx1_quant", "-DHX1_QUANT", false);
      set_args(k, 0, mp, hco_, aq_, asc_, absum_, MM, T);
      const size_t lq = hp.n_embd / 8;
      size_t gws[2] = {lq, (size_t)Mp}, lws[2] = {lq, 1};
      run("quant", k, 2, gws, lws);
    }
    rd_bytes += (uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)hp.hce() * 216;
    hx_pend_ = false;
    h8_pre_live_ = false, h8_last_K_ = -1;
  }
  void hx1_flush(int T) {
    if (hx_pend_) hc_combine(hx_n(), T);
    hx_pend_ = false;
  }
  void hx1_layer(Layer& L, int T, int Mp) {
    if (&L == &layers_.front()) hx_pend_ = false;  // (a cancelled pass may have left its mark)
    if (L.il == hp.ple_layer) hx1_flush(T), ple_block(L, T, Mp);
    hx1_mix(L, 0, T, Mp);
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else layer_attn(L, T, Mp);
    hx_pend_ = true;
    hx1_mix(L, 1, T, Mp);
    layer_moe(L, T, Mp);
    hx_pend_ = true;
    if (&L == &layers_.back()) hx1_flush(T);
  }
  // a layer of a pass of any length (run_layer)
  void hx_layer(Layer& L, int T, int Mp) {
    hc_pend_ld_ = -1;
    if (T <= 8) return hx1_layer(L, T, Mp);
    if (&L == &layers_.front()) hx_live_.erase(x_), hx_due_ = false;  // (a cancelled pass may have left its marks)
    if (L.il == hp.ple_layer) hx_leave(T), ple_block(L, T, Mp);
    if (!hx_live_.count(x_)) hx_enter(T);
    hx_mix(L, 0, T, Mp);
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else layer_attn(L, T, Mp);
    hx_due_ = true;
    hx_mix(L, 1, T, Mp);
    layer_moe(L, T, Mp);
    hx_due_ = true;
    if (!hc_lfuse_seq_) hx_flush(T);  // (another chunk's layer runs next, in the same output and weight rows)
    if (&L == &layers_.back()) hx_leave(T);
  }

  // ---- at load: the projections' rows 16 side by side
  // (rb: a row's bytes, a multiple of 4)
  void hx_turn_rows(uint32_t* o, const uint8_t* in, size_t rb, int rows) const {
    const size_t nd = rb / 4;
#pragma omp parallel for
    for (int g = 0; g < rows / 16; ++g)
      for (int r = 0; r < 16; ++r) {
        const uint32_t* p = (const uint32_t*)(in + (size_t)(g * 16 + r) * rb);
        uint32_t* q = o + (size_t)g * nd * 16 + r;
        for (size_t x = 0; x < nd; ++x) q[x * 16] = p[x];
      }
  }
  const GgufTensor* hx_up_file(const Layer& L, int b) const {
    return f_.find("blk." + std::to_string(L.il) + (b ? ".hc_ffn_up.weight" : ".hc_attn_up.weight"));
  }
  bool hx_rows_ok(const Layer& L, int b) const {
    const GpuWeight &d = L.hc_down[b], &u = L.hc_up[b];
    const GgufTensor* t = hx_up_file(L, b);
    return d.type == GGML_Q8_0 && d.N == hx_n() && d.raw && !d.wq && !d.host && u.raw && !u.wq && !u.host && t &&
           t->type == GGML_Q6_K && t->data && t->nbytes == (size_t)hp.hce() * 210;
  }
  void hx_turn() {
    const char* e = getenv("ARC_HC_XM");
    if (!hp.hc || opt.dry || opt.no_weights || !(e && *e ? atoi(e) != 0 : gemm_defaults().hc_xm)) return;
    const char* why = nullptr;
    if (!hp.qwen4 || hp.n_embd != 2048 || hp.hc_n != 4 || hp.hc_lr != 256 || hc_lr_pad() != 256)
      why = "Qwen4's mixers only";
    else if (fn_precise() || q2mm_) why = "fast mode only";
    else if (!xmx_ || !cl_.xmx || cl_.sg8) why = "it needs 16-lane XMX that passed its check";
    else if (!zrt::cores64()) why = "it needs cores of 64 threads";
    else if (tp_on() || opt.pp_size > 1) why = "not on a split model";
    else if (moe_seg_env()) why = "not with ARC_MOE_SEG";
    else if (dfl_ || !opt.dflash.empty()) why = "not with DFlash2";
    else if (opt.slots > 8) why = "not with more than 8 chats at once";
    else if (dbg_rows) why = "not with the debug rows";
    else if (max_chunk % 64) why = "it needs prompt chunks of a multiple of 64 tokens";
    else if (!act32_for(false)) why = "it needs input scales a block of 32";
    for (const Layer& L : layers_) {
      if (why) break;
      // (they read the block's input as floats, which a chunk's mixer does not write)
      if (L.router_bf16 || L.ab_f32 || L.ix_w) why = "a layer reads the mixers' output as floats";
      else if (!hx_rows_ok(L, 0) || !hx_rows_ok(L, 1)) why = "its rows are not Q8_0 (down) and the file's Q6_K (up)";
    }
    if (why) {
      if (e && *e) LOG_WRN("inferzero: ARC_HC_XM: not taken (%s)\n", why);
      return;
    }
    const size_t nd = (size_t)hx_n() * (hp.hce() / 256) * 272, nu = (size_t)hp.hce() * 216, W = hp.hce();
    const size_t KS = W / 256, P = 8 * KS * hx_n() * 4, S = (8 * KS * 4 + 63) / 64 * 64;
    const bool was = zrt::oom_throws;
    zrt::oom_throws = true;    // (no room: the int8 mixers, not the end of the load)
    std::vector<cl_mem> made;  // (the staged rows' four, the small passes', each layer's two up projections)
    try {  // (every kernel and buffer first: once a row is turned there is no way back)
      const auto need = [&](const char* name, const std::string& defs, bool big = true) {
        if (kernel_spill(hx_kernel(name, defs, big))) throw std::runtime_error(std::string(name) + " spills");
      };
      for (const char* k : {"hx_in", "hx_out"}) need(k, "-DHX_CONV");
      need("hx_add", "-DHX_ADD"), need("hx_down", "-DHX_DOWN"), need("hx_down", hx_pend_defs());
      need("hx_lo", "-DHX_LO"), need("hx_up", "-DHX_UP");
      need("hx_quant", "-DHX_QUANT", false);
      for (const char* k : {"hx_stage_down", "hx_stage_up"}) need(k, "-DHX_STAGET");
      for (int T = 1; T <= 8; ++T)
        need("hx1_down", "-DHX1_DOWN" + hx1_defs(T), T > 4),
            need("hx1_up", "-DHX1_UP" + hx1_defs(T) + hx1_qdefs(T), T > 4);
      need("hx1_quant", "-DHX1_QUANT", false);
      const auto room = [&](size_t n) { made.push_back(buf(n)); };
      for (int b = 0; b < 2; ++b) room((size_t)hx_n() * W * 2 + 4096), room(W * hp.hc_lr * 2 + 4096);
      room(P + S + 8 * 4 * 4 + 8 * W * 4 + 192);
      for (size_t i = 0; i < 2 * layers_.size(); ++i) room(nu + kRawSlack);
    } catch (const std::exception& x) {
      zrt::oom_throws = was;
      for (cl_mem m : made) free_buf(m);
      LOG_WRN("inferzero: the mixers in 16-bit floats left out, the int8 ones instead: %s\n", x.what());
      return;
    }
    zrt::oom_throws = was;
    for (int b = 0; b < 2; ++b) hx_w_[b][0] = made[2 * b], hx_w_[b][1] = made[2 * b + 1];
    hx1_b_ = made[4];
    size_t next = 5;
    std::vector<uint8_t> a(std::max(nd, nu));
    std::vector<uint32_t> o(std::max(nd, nu) / 4);
    for (Layer& L : layers_)
      for (int b = 0; b < 2; ++b) {
        GpuWeight &d = L.hc_down[b], &u = L.hc_up[b];
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, d.raw, CL_TRUE, 0, nd, a.data(), 0, nullptr, nullptr));
        // (a row of 32 blocks of 256: the same turn, as a block's 68 dwords follow each other)
        hx_turn_rows(o.data(), a.data(), W / 256 * 272, hx_n());
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, d.raw, CL_TRUE, 0, nd, o.data(), 0, nullptr, nullptr));
        // (up from the file's Q6_K, 210 bytes for 256 values, padded to 216)
        const GgufTensor& t = *hx_up_file(L, b);
        for (size_t n = 0; n < W; ++n)
          memcpy(&a[n * 216], t.data + n * 210, 210), memset(&a[n * 216 + 210], 0, 6);
        hx_turn_rows(o.data(), a.data(), 216, (int)W);
        free_buf(u.raw);
        u.raw = made[next++];
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
      }
    hx_turned_ = true;
    LOG_INF("inferzero: the mixers in 16-bit floats, their rows turned (ARC_HC_XM)\n");
  }
