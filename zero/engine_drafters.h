// Speculative decoding: the Gemma 4 assistant drafter, the DFlash2 block drafter, the MTP block, verification.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // ---------------------------------------------------------------- Gemma 4 assistant drafter
  // One drafter step for token `tok` at position P (the same position for every chained draft, as in llama.cpp and
  // transformers) with main-model hidden state `hsrc` (after the output norm): logits -> logits_, the next hidden
  // state -> d_h_. The attention of each drafter layer reads the main model's cache up to position P - 1.
  void gemma_draft_step(int tok, cl_mem hsrc, int P) {
    const int Em = hp.n_embd, E = d_E_, saved_T = cur_T_;
    cur_T_ = 1;
    const size_t rb = tok_embd_->nbytes / hp.n_vocab;
    dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tok * rb, Em, x_host_.data());
    const float sc = std::sqrt((float)Em);
    for (int i = 0; i < Em; ++i) x_host_[i] *= sc;
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, d_cat_, CL_TRUE, 0, (size_t)Em * 4, x_host_.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hsrc, d_cat_, 0, (size_t)Em * 4, (size_t)Em * 4, 0, nullptr, nullptr));
    quant_rows(d_cat_, 2 * Em, 16, 1, 1);
    linear("draft", d_pre_, 16, d_x_, E, 0, 0, true);
    for (auto& D : dl_) gemma_draft_layer(D, P);
    rmsnorm_quant(d_x_, 0, d_norm_, E, 16, 1, 1);
    linear("draft", d_lm_, 16, logits_, hp.n_vocab, 0, 0, true);
    linear("draft", d_post_, 16, d_h_, Em, 0, 0, true);
    cur_T_ = saved_T;
  }
  void gemma_draft_layer(DraftLayer& D, int P) {
    const int E = d_E_, F = d_F_, nh = d_nh_, hd = D.hd;
    Layer& TL = layers_[(D.swa ? hp.n_layer - 2 : hp.n_layer - 1) - pp_lo()];
    const int nkv = TL.nkv, hpg = nh / nkv;
    rmsnorm_quant(d_x_, 0, D.attn_norm, E, 16, 1, 1);
    linear("draft", D.wq, 16, big_, nh * hd, 0, 0, true);
    {
      cl_kernel k = kernel("ops", "-DHD=" + std::to_string(hd) + sb_opt(hd), "attn_prep_g");
      float eps = hp.eps, base = D.swa ? d_base_swa_ : d_base_, qscale = 1.0f;
      int ld = nh * hd, nn = nh, nk = nkv, hv = 0, uff = D.rope_ff ? 1 : 0, TT = 1, p0 = P, cap = TL.cap;
      cl_mem no_table = nullptr;  // the angles are computed in the kernel
      set_args(k, 0, big_, ld, nn, nk, hv, D.q_norm, D.q_norm, TT, p0, eps, base, D.rope_ff ? D.rope_ff : D.q_norm, uff,
               qscale, qi_, qsc_, TL.kq, TL.ksc, TL.vq, TL.vsc, cap, no_table);
      int f16 = 0;
      set_args(k, 22, f16, qsc_, qsc_, qsc_);
      size_t gws[2] = {(size_t)nh * 16, 1}, lws[2] = {16, 1};  // q heads only: the cache is the main model's
      run("draft", k, 2, gws, lws);
    }
    // keys P - n_swa + 1 .. P - 1 (sliding) or 0 .. P - 1 (global): query row at P - 1 with a window one shorter
    attn_decode_rows("draft", TL, TL.cap, nkv, hpg, hd, P - 1, 1, D.swa ? d_swa_ - 1 : 0, nh);
    quant_rows(o_, nh * hd, 16, 1, 1);
    linear("draft", D.wo, 16, big_, E, 0, 0, true);
    draft_add_norm(D.post_attn, 1.0f);
    rmsnorm_quant(d_x_, 0, D.ffn_norm, E, 16, 1, 1);
    linear("draft", D.gate, 16, big_, 2 * F, 0, 0, true);
    linear("draft", D.up, 16, big_, 2 * F, F, 0, true);
    {
      int gelu = 1, FF = F, MM = 16, TT = 1, a32 = 1, fused = 0;
      set_args(k_swiglu_, 0, big_, FF, MM, TT, aq_, asc_, absum_, a32, fused, gelu);
      size_t gws[2] = {256, 16}, lws[2] = {256, 1};
      run("draft", k_swiglu_, 2, gws, lws);
    }
    linear("draft", D.down, 16, big_, E, 0, 0, true);
    draft_add_norm(D.post_ffw, D.out_scale);
  }
  // d_x_ = (d_x_ + rmsnorm(big_) * w) * s (one row)
  void draft_add_norm(cl_mem w, float s) {
    if (!k_add_norm_) k_add_norm_ = kernel("ops", "", "add_rmsnorm");
    int E = d_E_;
    float eps = hp.eps, sc = s;
    set_args(k_add_norm_, 0, d_x_, big_, w, E, eps, sc);
    size_t gws[2] = {256, 1}, lws[2] = {256, 1};
    run("draft", k_add_norm_, 2, gws, lws);
  }
  std::vector<int> gemma_draft(int tok, int max_drafts) {
    struct Q2Off { bool& f; bool was; ~Q2Off() { f = was; } } q2_keep{q2_off_, q2_off_};  // (the drafter: one pass)
    q2_off_ = true;
    std::vector<int> drafts;
    cl_mem h = hlast_;
    int t = tok;
    for (;;) {
      gemma_draft_step(t, h, pos);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)hp.n_vocab * 4, mtp_logits_host_.data(), 0,
                                   nullptr, nullptr));
      const int d = (int)logit_scan::first_max(mtp_logits_host_.data(), mtp_logits_host_.size());
      drafts.push_back(d);
      if ((int)drafts.size() >= max_drafts) break;
      const double z = logit_scan::exp_sum(mtp_logits_host_.data(), mtp_logits_host_.size(), mtp_logits_host_[d]);
      if (1.0 / z < opt.mtp_min_p) break;  // not confident: verify fewer drafts
      t = d;
      h = d_h_;
    }
    collect_profile();
    return drafts;
  }


  // ---------------------------------------------------------------- DFlash2 block drafter (z-lab/dflash model.py)
  // Context: the target's hidden states after the layers dfl_tl_ (concatenated, fc, hidden_norm) give every
  // committed position a K / V entry per drafter layer (ring of dfl_R_ positions; attention looks back dfl_win_). A
  // draft is one pass over a block of dfl_B_ rows [token, mask...] at positions pos..: 5 layers (pre-norm attention and
  // MLP, each wrapped in a two-tap grouped dynamic causal conv, keys = context + block, non-causal), the target's
  // output head, then the candidate selector (top-k per position, a greedy path through bilinear codebook scores).
  // DSpark drafters in the same GGUF form (llama.cpp's arch dflash with markov_w1 / _w2: Spark-X2.6's, 2026-12-24) run
  // the same pass with what their file has: no convs, heads of 256 dims without q / k norms, a sigmoid gate a head,
  // a gelu FFN, each target layer's features normed before fc, one context window for the whole block (its first
  // row's), a draft from the token's own row too, and in the selector's place a Markov step: the row's logits + w2
  // w1[previous token], with a confidence for each draft (dfl_select)
 public:
  bool dfl_ = false;
  bool dfl_dspark() const { return dfl_ && dfl_markov_; }
  const char* dfl_name() const { return dfl_markov_ ? "DSpark" : "DFlash2"; }
  int dfl_top_k() const { return dfl_topk_; }  // (a tensor split's exchange buffer: TpEngine)
  // A layer split (zero/mgpu/engine_pp.h, 2026-12-21): the drafter, its head and its rings on the last stage (GPU 0,
  // the output head's); every stage captures the features of its own target layers, with their fc columns only, into
  // its accumulator (dfl_capture: acc += fc_l x_l, the first target layer's written, the others added). After a stage's
  // call its accumulator's rows go to the next stage's (dfl_hand_out / dfl_hand_in, through host memory), which adds
  // its own layers to them as one GPU's later layers do: the last stage's context is one GPU's, bit for bit.
  // (acc rows v * max_chunk + r: the rows this call wrote or took, passed on after it)
  int dfl_rows_lo_ = INT_MAX, dfl_rows_hi_ = 0;
  size_t dfl_window_len() const { return dfl_ ? (size_t)dfl_win_ : 0; }  // (the context rows a draft looks back on)
  void dfl_hand_out(Engine& to) {
    const int lo = dfl_rows_lo_, hi = dfl_rows_hi_, M = max_chunk;
    dfl_rows_lo_ = INT_MAX, dfl_rows_hi_ = 0;
    to.dfl_hand_lo_ = to.dfl_hand_hi_ = 0;
    if (!dfl_ || !to.dfl_ || hi <= lo) return;
    if (to.max_chunk != M) {  // (the rows' layout differs: the next stage drafts without these layers' features)
      static bool told = false;
      if (!told) {
        told = true;
        LOG_WRN("DFlash2: the stages' chunk sizes differ (%d, %d): the drafter's features are not passed on, so its "
                "drafts are accepted less often\n", M, to.max_chunk);
      }
      return;
    }
    const size_t E = hp.n_embd;
    to.dfl_hand_.resize((size_t)(hi - lo) * E);
    for (int a = lo; a < hi;) {
      const int v = a / M, b = std::min(hi, (v + 1) * M);
      if (v >= (int)dfl_acc_.size()) break;
      const size_t off = (size_t)(a - v * M) * E * 4, nb = (size_t)(b - a) * E * 4;
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dfl_acc_[v], CL_TRUE, off, nb,
                                   to.dfl_hand_.data() + (size_t)(a - lo) * E, 0, nullptr, nullptr));
      a = b;
    }
    to.dfl_hand_lo_ = lo, to.dfl_hand_hi_ = hi;
  }
  void dfl_hand_in() {
    const int lo = dfl_hand_lo_, hi = dfl_hand_hi_, M = max_chunk;
    dfl_hand_lo_ = dfl_hand_hi_ = 0;
    if (!dfl_ || hi <= lo) return;
    const size_t E = hp.n_embd;
    for (int a = lo; a < hi;) {
      const int v = a / M, b = std::min(hi, (v + 1) * M);
      if (v >= (int)dfl_acc_.size()) break;
      const size_t off = (size_t)(a - v * M) * E * 4, nb = (size_t)(b - a) * E * 4;
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dfl_acc_[v], CL_TRUE, off, nb,
                                    dfl_hand_.data() + (size_t)(a - lo) * E, 0, nullptr, nullptr));
      a = b;
    }
    dfl_rows_lo_ = std::min(dfl_rows_lo_, lo), dfl_rows_hi_ = std::max(dfl_rows_hi_, hi);  // (passed on in turn)
  }
 private:
  std::vector<float> dfl_hand_;
  int dfl_hand_lo_ = 0, dfl_hand_hi_ = 0;
  // a target layer's fc on this stage: where its capture runs (one GPU: every one)
  bool dfl_fc_here(size_t i) const {
    const int il = dfl_tl_[i], at = dfl_mixed(il) ? il + 1 : il;
    return at >= pp_lo() && at < pp_hi();
  }
  struct DflLayer {
    GpuWeight q, k, v, o, gate, up, down, akp, mkp;
    cl_mem in_norm = nullptr, post_norm = nullptr, qn = nullptr, kn = nullptr, abase = nullptr, mbase = nullptr,
           rk = nullptr, rv = nullptr;
    // (the convs' base kernels' second sides, dfl_base_sides: the conv after the attention / the MLP)
    cl_mem abase1 = nullptr, mbase1 = nullptr;
    GpuWeight hg;  // (DSpark: the output's gate, a value a head; empty: none)
  };
  std::vector<DflLayer> dfl_l_;
  std::vector<GpuWeight> dfl_fc_;  // fc columns of each target layer (E x E)
  GpuWeight dfl_hproj_;
  cl_mem dfl_hnorm_ = nullptr, dfl_norm_ = nullptr;
  cl_mem dfl_fcn_ = nullptr;  // (DSpark: the norms' weights of the target layers' features before fc, [targets][E])
  std::vector<int> dfl_tl_;
  bool dfl_causal_ = false;   // (the drafter's is_causal: a block row reads the block rows up to its own)
  bool dfl_markov_ = false;   // (DSpark: the Markov step in the selector's place; dfl_pred_q_ = w1, dfl_succ_q_ = w2)
  bool dfl_gelu_ = false;     // (the FFN's gate through gelu, in the target's form, not silu)
  int dfl_hd_ = 128;          // (dims a head: 128 or 256)
  int dfl_row0_ = 1;          // (the block's first row that gives a draft: 0 with DSpark's sample_from_anchor)
  std::vector<float> dfl_conf_;  // (DSpark's confidence head: E + rank weights and the bias; empty: none)
  int dfl_nd() const { return dfl_B_ - dfl_row0_; }  // (the most drafts a block gives)
  // the build options of the drafter's own kernels (ops_dflash.cl); empty for DFlash2, whose kernels stay as built
  std::string dfl_defs() const {
    return (dfl_hd_ != 128 ? " -DDFL_HD=" + std::to_string(dfl_hd_) : std::string()) +
           (dfl_markov_ ? " -DDFL_NO_QKNORM -DDFL_BLOCK_WIN" : "");
  }
  int dfl_B_ = 8, dfl_K_ = 2, dfl_G_ = 16, dfl_mask_ = 0, dfl_topk_ = 16, dfl_rank_ = 256, dfl_win_ = 2048, dfl_R_ = 4096;
  int dfl_nh_ = 32, dfl_nkv_ = 8, dfl_F_ = 0, dfl_cap_lo_ = 0, dfl_cap_base_ = 0, dfl_cap_end_ = 0;
  float dfl_theta_ = 1e7f, dfl_eps_ = 1e-6f;
  std::vector<cl_mem> dfl_acc_;  // fc accumulators of the captured chunks
  cl_mem dfl_x_ = nullptr, dfl_h_ = nullptr, dfl_t_ = nullptr, dfl_dyn_ = nullptr, dfl_q_ = nullptr, dfl_k_ = nullptr,
         dfl_v_ = nullptr, dfl_o_ = nullptr, dfl_gu_ = nullptr, dfl_hp_ = nullptr, dfl_ck_ = nullptr, dfl_cv_ = nullptr,
         dfl_g_ = nullptr;
  // the selector codebooks (host) from the mapped drafter file: bf16 (safetensors) or Q8_0 rows (a GGUF drafter)
  plat::FileMap dfl_fm_;  // (the safetensors file mapped, src/platform.h)
  const uint8_t* dfl_base_ = nullptr;
  const uint16_t *dfl_pred_ = nullptr, *dfl_succ_ = nullptr;
  const uint8_t *dfl_pred_q_ = nullptr, *dfl_succ_q_ = nullptr;  // (GGUF rows of rank values, dfl_cb_row)
  uint32_t dfl_cb_type_ = 0;  // (their type: Q8_0, or a Q4_K_M file's K-quant, f16 ...; dfl_cb_rb_ bytes a row)
  size_t dfl_cb_rb_ = 0;
  std::unique_ptr<GgufFile> dfl_gf_;  // (a GGUF drafter, mapped while the engine lives: the codebooks are read from it)
  std::vector<float> dfl_lg_, dfl_hph_;
  uint64_t dfl_steps_ = 0;

  struct StTensor { std::string dtype; std::vector<int64_t> shape; const uint8_t* data = nullptr; size_t n = 0; };
  std::map<std::string, StTensor> dfl_st_;
  // (the mapping stays open while the engine lives: the selector's codebooks are read from it; release_all closes it)
  void dfl_close() {
    dfl_fm_.close();
    dfl_base_ = nullptr;
    dfl_pred_ = dfl_succ_ = nullptr;
    dfl_pred_q_ = dfl_succ_q_ = nullptr;
    dfl_st_.clear();
    dfl_gf_.reset();
  }
  // a drafter whose read failed (engine_load.h): its state and the buffers made since mems_ held m0 released
  void dfl_drop(size_t m0) {
    while (mems_.size() > m0) {
      cl_mem m = mems_.back();
      free_buf(m);
    }
    dfl_l_.clear();
    dfl_fc_.clear();
    dfl_tl_.clear();
    dfl_hproj_ = GpuWeight{};
    dfl_hnorm_ = dfl_norm_ = dfl_fcn_ = nullptr;
    dfl_conf_.clear();
    dfl_close();
    dfl_ = false;
    opt.dflash.clear();
  }
  // a codebook's row for token tok (rank values), from either file's form
  void dfl_cb_row(bool succ, int tok, float* out) const {
    const int rk = dfl_rank_;
    if (dfl_pred_q_) {
      dequant_row(dfl_cb_type_, (succ ? dfl_succ_q_ : dfl_pred_q_) + (size_t)tok * dfl_cb_rb_, rk, out);
      return;
    }
    const uint16_t* b = (succ ? dfl_succ_ : dfl_pred_) + (size_t)tok * rk;
    for (int r = 0; r < rk; ++r) out[r] = bf16_to_f32(b[r]);
  }
  void dfl_open(const std::string& file) {
    if (!dfl_fm_.open(file.c_str())) throw std::runtime_error("cannot open " + file);
    uint64_t size = 0;
    if (!dfl_fm_.size(size) || size < 8) throw std::runtime_error("DFlash: " + file + " is not a safetensors file");
    dfl_base_ = dfl_fm_.map() == 0 ? dfl_fm_.data() : nullptr;
    if (!dfl_base_) throw std::runtime_error("cannot map " + file);
    // (a damaged file: its header length and every tensor's byte range within the file, never read past it)
    uint64_t hn = 0;
    memcpy(&hn, dfl_base_, 8);
    if (hn > size - 8) throw std::runtime_error("DFlash: " + file + " is truncated (header)");
    const uint64_t data0 = 8 + hn, room = size - data0;
    const Json h = Json::parse(std::string((const char*)dfl_base_ + 8, (size_t)hn));
    for (const auto& [name, t] : h.entries()) {
      if (name == "__metadata__") continue;
      StTensor st;
      st.dtype = t["dtype"].str();
      for (const auto& d : t["shape"].items()) st.shape.push_back(d.as_int());
      const int64_t o0 = t["data_offsets"][0].as_int(), o1 = t["data_offsets"][1].as_int();
      if (o0 < 0 || o1 < o0 || (uint64_t)o1 > room) throw std::runtime_error("DFlash: tensor " + name + " lies outside " + file);
      st.data = dfl_base_ + data0 + (size_t)o0;
      st.n = (size_t)(o1 - o0);
      dfl_st_[name] = st;
    }
  }
  const StTensor& dfl_t(const std::string& n) {
    auto it = dfl_st_.find(n);
    if (it == dfl_st_.end() || it->second.dtype != "BF16") throw std::runtime_error("DFlash: missing bf16 tensor " + n);
    uint64_t ne = 1;  // (its shape must fit its bytes: the readers index by the shape)
    for (int64_t d : it->second.shape) {
      if (d < 0 || (d && ne > UINT64_MAX / 4 / (uint64_t)d)) throw std::runtime_error("DFlash: bad shape of " + n);
      ne *= (uint64_t)d;
    }
    if (ne * 2 > it->second.n) throw std::runtime_error("DFlash: tensor " + n + " is shorter than its shape");
    return it->second;
  }
  std::vector<float> dfl_f32(const StTensor& t, size_t off = 0, size_t n = 0) {
    if (!n) n = t.n / 2;
    std::vector<float> v(n);
    const uint16_t* b = (const uint16_t*)t.data + off;
#pragma omp parallel for if (n > 65536)
    for (int64_t i = 0; i < (int64_t)n; ++i) v[i] = bf16_to_f32(b[i]);
    return v;
  }
  // A conv's base kernel as its two sides, [K][E] floats each: the reference's base_kernel is [2][K][E], side 0 for
  // the conv before the attention / the MLP and side 1 for the one after (z-lab/dflash model.py). Until 2026-12-23
  // both convs read side 0 (chaples55 found it on a GGUF drafter, PR #249). A tensor with one side gives both.
  void dfl_base_sides(const std::vector<float>& v, const std::string& name, cl_mem& s0, cl_mem& s1) {
    const size_t ke = (size_t)dfl_K_ * (hp.n_embd_file ? hp.n_embd_file : hp.n_embd);  // (rows of the file's width)
    if (v.size() != ke && v.size() != 2 * ke) throw std::runtime_error("DFlash: unexpected base kernel " + name);
    s0 = dfl_vec_pad(std::vector<float>(v.begin(), v.begin() + ke), name, false);
    s1 = v.size() == 2 * ke ? dfl_vec_pad(std::vector<float>(v.begin() + ke, v.end()), name, false) : s0;
  }
  cl_mem dfl_vec(const std::string& n) {
    const auto v = dfl_f32(dfl_t(n));
    return buf(v.size() * 4, v.data());
  }
  // rows over the residual, padded with zeros where the model's width is (Hparams::n_embd_file); norm: an RMS norm's
  // weights, scaled for the padded mean (norm_scale; dfl_eps_e its eps)
  cl_mem dfl_vec_e(const std::string& n, bool norm) {
    return dfl_vec_pad(dfl_f32(dfl_t(n)), n, norm);
  }
  cl_mem dfl_vec_e(const GgufFile& d, const std::string& n, bool norm) {  // (the GGUF drafter's)
    const GgufTensor& t = d.get(n);
    std::vector<float> v(t.nelements());
    dequant_row(t.type, t.data, (int)v.size(), v.data());
    return dfl_vec_pad(v, n, norm);
  }
  cl_mem dfl_vec_pad(const std::vector<float>& v, const std::string& n, bool norm) {
    if (!hp.n_embd_file) return buf(v.size() * 4, v.data());
    const size_t Ef = hp.n_embd_file, E = hp.n_embd;
    if (v.size() % Ef) throw std::runtime_error("DFlash: " + n + " is not rows of the model's width");
    std::vector<float> p(v.size() / Ef * E, 0.0f);
    for (size_t i = 0; i < v.size(); ++i) p[i / Ef * E + i % Ef] = v[i] * (norm ? norm_scale() : 1.0f);
    return buf(p.size() * 4, p.data());
  }
  float dfl_eps_e() const { return dfl_eps_ * norm_scale() * norm_scale(); }
  // a bf16 matrix [N][K] (columns k0 .. k0 + K of rows of Kfull) as a Q4_0 weight. A width that is the file's residual
  // is padded with zeros to the model's; groups: the rows are that many runs, one row a channel group (the conv's
  // kernels), each run padded
  GpuWeight dfl_w(const std::string& n, int k0 = 0, int Kc = 0, int groups = 0) {
    const StTensor& t = dfl_t(n);
    if (t.shape.size() != 2 || t.shape[0] > INT_MAX || t.shape[1] > INT_MAX || k0 < 0 || (Kc ? (int64_t)k0 + Kc : 0) > t.shape[1])
      throw std::runtime_error("DFlash: " + n + " is not a matrix of the expected width");
    const int Nf = (int)t.shape[0], Kf = (int)t.shape[1], Kn = Kc ? Kc : Kf, Ef = hp.n_embd_file;
    const int K = Ef && Kn == Ef ? hp.n_embd : Kn;
    const int run = groups ? Nf / groups : Nf;  // (rows a run, and with their padding)
    const int runp = !Ef ? run : groups ? hp.n_embd / dfl_G_ : run == Ef ? hp.n_embd : run;
    if (groups && (Nf % groups || run != (Ef ? Ef : hp.n_embd) / dfl_G_))
      throw std::runtime_error("DFlash: unexpected layer shape");
    const int N = groups ? groups * runp : runp;
    // Q4_0: the drafter's weights are read for every draft block; at half the bytes of Q8_0 its layers take ~45 %
    // less time (27B code: 539 -> 296 ms per answer, 16.9 -> 17.2 tok/s; 35B 160 -> 105 ms), the drafts are taken
    // as often (27B code 84.5 vs 85.4 %, 35B equal) and the drafter needs 0.84 GiB less (27B; Q8_0 before 17 Oct)
    const HostRows q = host_rows(matrix_bytes(GGML_Q4_0, N, K), [&] {
      std::vector<float> v((size_t)N * K);
      const uint16_t* b = (const uint16_t*)t.data;
#pragma omp parallel for
      for (int r = 0; r < Nf; ++r) {
        float* o = &v[(size_t)(r / run * runp + r % run) * K];
        for (int c = 0; c < Kn; ++c) o[c] = bf16_to_f32(b[(size_t)r * Kf + k0 + c]);
      }
      return quantize_rows_q4_0(v.data(), N, K);
    });
    return make_weight(GGML_Q4_0, q.data(), q.size(), N, K);
  }
  // the drafter's shape, from either file: what dflash_draft and its kernels take (a block of 2-16 rows, the batch's
  // 16, engine_alloc.h batch_rows_; dfl_attn keeps up to win - 1 context + the block's scores in local memory, 4160)
  void dfl_check_config() {
    const int E = hp.n_embd;
    if (dfl_B_ < 2 || dfl_B_ > 16 || dfl_K_ != (dfl_markov_ ? 0 : 2) || dfl_G_ < 1 || E % dfl_G_ || dfl_F_ <= 0 ||
        dfl_F_ % 256 || dfl_win_ < 1 ||
        dfl_win_ + 64 > dfl_R_ || dfl_win_ - 1 + dfl_B_ > 4096 + 64 || dfl_tl_.empty() ||
        dfl_nh_ <= 0 || dfl_nkv_ <= 0 || dfl_nh_ % dfl_nkv_ || dfl_nh_ * dfl_hd_ > 8192 || dfl_nh_ * dfl_hd_ % 256 ||
        dfl_topk_ < 1 || dfl_topk_ > 64 || dfl_mask_ < 0 || dfl_mask_ >= hp.n_vocab ||
        dfl_rank_ < 1 || dfl_rank_ > 1024)  // (dflash_draft: the selector's rows on the stack, float ph[1024])
      throw std::runtime_error("DFlash: unsupported drafter configuration");
    for (int l : dfl_tl_)
      if (l < 0 || l >= hp.n_layer) throw std::runtime_error("DFlash: target layer out of range");
  }
  // a drafter layer's context ring (K and V of dfl_R_ positions), after its weights, which it checks
  void dfl_layer_rings(DflLayer& D) {
    const int E = hp.n_embd;
    const size_t rb = (size_t)dfl_R_ * dfl_nkv_ * dfl_hd_ * 4;
    D.rk = buf(rb);
    D.rv = buf(rb);
    fill(D.rk, rb);
    fill(D.rv, rb);
    if (D.q.N != dfl_nh_ * dfl_hd_ || D.k.N != dfl_nkv_ * dfl_hd_ || D.v.N != D.k.N ||
        D.akp.N != 2 * dfl_K_ * (E / dfl_G_) || D.gate.N != dfl_F_)
      throw std::runtime_error("DFlash: unexpected layer shape");
    clFinish(cl_.queue);
  }
  // A DFlash2 drafter: z-lab's safetensors (a directory or its model.safetensors) or the GGUF form (arch dflash with
  // the selector's tensors, llama.cpp's DFlash2 variant: Muse Glimmer's dflash-*.gguf). One graph and one set of
  // structures for both. A drafter that cannot be read leaves the model running without it (engine_load.h)
  void load_dflash(std::string path) {
    namespace fs = std::filesystem;
    if (fs::is_directory(path)) path = (fs::path(path) / "model.safetensors").string();
    std::string ext = fs::path(path).extension().string();
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
    const int nl = ext == ".gguf" ? load_dflash_gguf(path) : load_dflash_st(path);
    has_mtp = dfl_ = true;
    if (opt.tp_rank > 0) {
      zlog::eprintf("%s drafter: GPU %d runs the head over its vocabulary rows (the drafter on GPU 0)\n",
                    dfl_name(), opt.tp_rank);
      return;
    }
    if (!pp_last()) {  // (a layer split's earlier stage: the features of its target layers, passed on)
      int here = 0;
      for (size_t i = 0; i < dfl_tl_.size(); ++i) here += dfl_fc_here(i) ? 1 : 0;
      zlog::eprintf("%s drafter: layers %d-%d capture %d of its %zu target layers\n", dfl_name(), pp_lo(), pp_hi() - 1,
                    here, dfl_tl_.size());
      return;
    }
    zlog::eprintf("%s drafter: %d layers, block %d%s, %zu target layers, %s\n", dfl_name(), nl, dfl_B_,
                  dfl_causal_ ? " (causal)" : "", dfl_tl_.size(), path.c_str());
  }
  // a matrix of the GGUF drafter, stored as the model's own weights are (make_weight, the file's type)
  // (a float matrix, BF16 / F16 / F32, requantized to Q8_0 rows as load_w makes them: AtomicChat's Glimmer drafter
  //  has 13 of its 81 tensors in BF16, refused before 2026-12-22, #122)
  // (ARC_DFL_Q4=1, opt-in: to Q4_0 rows, as dfl_w makes the safetensors form's: 18 bytes where Q8_0 has 34, read at
  //  every draft block. Only which drafts are made can change, not the answers. fq: the type asked for, Q8_0 for
  //  DSpark's gates, 16 rows whose bytes do not matter)
  static uint32_t dfl_float_as() {
    static const bool q4 = getenv("ARC_DFL_Q4") && atoi(getenv("ARC_DFL_Q4")) != 0;
    return q4 ? GGML_Q4_0 : GGML_Q8_0;
  }
  GpuWeight dfl_gw(const GgufTensor& t, uint32_t fq = dfl_float_as()) {
    mat(t);
    const int N = (int)t.dims[1], K = (int)t.dims[0];
    if (float_type(t.type)) {
      if (K % 32) throw std::runtime_error("DFlash: " + t.name + ": float rows not whole Q8_0 / Q4_0 blocks");
      note_requant(t.type);
      const HostRows q = host_rows(matrix_bytes(fq, N, K), [&] {
        return requant_rows(fq, t.type, t.data, t.nbytes / (size_t)N, N, K);
      });
      return make_weight(fq, q.data(), q.size(), N, K);
    }
    return make_weight(t.type, t.data, t.nbytes, N, K);
  }
  // a matrix of the GGUF drafter on a model of a padded width, by dfl_w's rules: the residual's width padded with zeros
  // in its columns and its rows (groups: the rows are that many runs, one row a channel group, each run padded).
  // A load on paper (opt.dry) reads no rows: padded_tensor leaves r.data at the file's shorter rows then
  GpuWeight dfl_gw_pad(const GgufTensor& t, int groups = 0, uint32_t fq = dfl_float_as()) {
    const int Ef = hp.n_embd_file;
    if (!Ef) return dfl_gw(t, fq);
    mat(t);
    const int N = (int)t.dims[1], K = (int)t.dims[0];
    const int run = groups ? N / groups : N, runp = groups ? hp.n_embd / dfl_G_ : run == Ef ? hp.n_embd : run;
    if (groups && (N % groups || run != Ef / dfl_G_)) throw std::runtime_error("DFlash: unexpected layer shape");
    std::vector<uint8_t> cols, rows;
    GgufTensor r = K % 256 ? padded_tensor(t, cols) : t;
    if (runp != run) {
      const size_t rb = r.nbytes / (size_t)N, nr = (size_t)N / run;
      if (!opt.dry) {
        rows.assign(nr * runp * rb, 0);
        for (size_t i = 0; i < nr; ++i) memcpy(&rows[i * runp * rb], r.data + i * run * rb, (size_t)run * rb);
        r.data = rows.data();
      }
      r.dims[1] = nr * runp;
      r.nbytes = nr * runp * rb;
    }
    return dfl_gw(r, fq);
  }
  // the GGUF form; returns its layer count. Names (llama.cpp's): fc, enc.output_norm (z-lab's hidden_norm),
  // output_norm, selector_hidden / _predecessor / _successor, blk.N.attn_q / k / v / output, _q_norm / _k_norm,
  // attn_norm / ffn_norm (input / post-attention norms), ffn_gate / up / down, attn_ / ffn_conv_proj and _conv_base.
  // A DSpark drafter's: fc_norm, markov_w1 / _w2, conf_proj, blk.N.attn_gate; no selector, convs or q / k norms
  int load_dflash_gguf(const std::string& path) {
    dfl_gf_ = std::make_unique<GgufFile>(path);
    const GgufFile& d = *dfl_gf_;
    auto I = [&](const char* k, int64_t def = -1) { return (int)d.get_int(std::string("dflash.") + k, def); };
    const int E = hp.n_embd, Ef = hp.n_embd_file ? hp.n_embd_file : E;  // (Ef: the file's width, padded below)
    dfl_markov_ = d.find("markov_w1.weight") != nullptr;
    // (Inkling 2's DSpark drafter has markov_w1 too, but another graph (joint_proj, no fc): zero/engine_dspark.h)
    auto has = [&](const char* n) { return d.find(n) != nullptr; };
    const bool form = dfl_markov_ ? has("markov_w2.weight") && has("fc.weight") && has("blk.0.attn_gate.weight")
                                  : has("selector_hidden.weight") && has("selector_predecessor.weight") &&
                                        has("selector_successor.weight");
    if (d.get_str("general.architecture") != "dflash" || !form)
      throw std::runtime_error("DFlash: " + path + " is not a DFlash2 or DSpark drafter this engine reads (arch dflash "
                               "with the selector's tensors, or with markov_w1 / markov_w2, fc and a gate a head)");
    dfl_hd_ = I("attention.key_length");
    if (I("embedding_length") != Ef || dfl_hd_ != (dfl_markov_ ? 256 : 128) ||
        I("attention.value_length", dfl_hd_) != dfl_hd_)
      throw std::runtime_error("DFlash: drafter does not match this model");
    const int nl = I("block_count");
    dfl_B_ = I("block_size", 8);
    dfl_K_ = dfl_markov_ ? 0 : I("conv_kernel_size", 2);
    dfl_G_ = I("conv_group_size", 16);
    dfl_mask_ = (int)d.get_int("tokenizer.ggml.mask_token_id", d.get_int("dflash.mask_token_id", -1));
    // (DSpark: the Markov step over the row's 64 largest logits, not the whole vocabulary: w2 is read on the CPU)
    dfl_topk_ = dfl_markov_ ? 64 : I("selector_top_k", 16);
    dfl_rank_ = I("selector_rank", 256);
    if (dfl_markov_) {
      const GgufTensor& w1 = d.get("markov_w1.weight");
      dfl_rank_ = w1.dims.size() == 2 && w1.dims[0] <= 1024 ? (int)w1.dims[0] : 0;
      dfl_row0_ = d.get_int("dflash.sample_from_anchor", 1) != 0 ? 0 : 1;
      dfl_gelu_ = d.get_str("dflash.hidden_activation", "gelu").rfind("gelu", 0) == 0;
      dfl_R_ = 1024;  // (its window is 512 where DFlash2's are 2,048: a quarter of the rings' memory)
    }
    // (a GGUF's dflash.target_layers count the hidden states from the embeddings as 0, so l is the output of layer
    //  l - 1; the safetensors config's target_layer_ids are the layers themselves. Muse Glimmer's 52 layers: the
    //  reference's ids 1 13 25 37 49, its GGUF's 2 14 26 38 50. Read one layer late until 2026-12-23; chaples55, #249)
    if (const auto* tl = d.get_ints("dflash.target_layers"))
      for (int64_t l : *tl) dfl_tl_.push_back((int)(l - 1));
    dfl_nh_ = I("attention.head_count");
    dfl_nkv_ = I("attention.head_count_kv");
    dfl_F_ = I("feed_forward_length");
    const int64_t sw = d.get_int("dflash.attention.sliding_window", 2048);
    dfl_win_ = sw > 0 ? (int)std::min<int64_t>(sw, dfl_R_ - 64) : std::min(2048, dfl_R_ - 64);
    dfl_causal_ = d.get_int("dflash.attention.causal", d.get_int("dflash.is_causal", 0)) != 0;
    dfl_eps_ = (float)d.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    dfl_theta_ = (float)d.get_float("dflash.rope.freq_base", 1e7);
    const auto* pat = d.get_ints("dflash.attention.sliding_window_pattern");
    // (a layer the pattern gives full attention, the last one of oneiron-dev's Qwen3.5 9B drafter: over the window's
    //  positions too, all the context ring holds. The same up to that length; past it only the drafts can differ, which
    //  the model checks. A file without the pattern is taken as windowed)
    if (nl < 1 || nl > 64 || (pat && (int)pat->size() < nl))
      throw std::runtime_error("DFlash: unsupported drafter configuration");
    dfl_check_config();
    if (opt.tp_rank > 0) {  // (a tensor split's other shards: the drafts' final norm, then the head over their rows)
      dfl_norm_ = dfl_vec_e(d, "output_norm.weight", true);
      return nl;
    }
    // fc: [Ef x Ef * targets], one weight per target layer's columns (whole rows of the file's blocks: E % 256)
    const GgufTensor& fc = mat(d.get("fc.weight"));
    const size_t nt = dfl_tl_.size();
    if (fc.dims[0] != (uint64_t)Ef * nt || fc.dims[1] != (uint64_t)Ef || E % 256 || fc.nbytes % (size_t)Ef)
      throw std::runtime_error("DFlash: fc.weight is not " + std::to_string(Ef) + " x " + std::to_string(Ef * nt));
    // (a float fc as Q8_0 or Q4_0 rows first, as dfl_gw makes them; each target's columns are then whole blocks)
    std::vector<uint8_t> fcq;
    const bool fcf = float_type(fc.type);
    if (fcf) {
      note_requant(fc.type);
      fcq = requant_rows(dfl_float_as(), fc.type, fc.data, fc.nbytes / (size_t)Ef, Ef, (int)(Ef * nt));
    }
    const uint32_t fct = fcf ? dfl_float_as() : fc.type;
    const uint8_t* fcd = fcf ? fcq.data() : fc.data;
    const size_t rb = (fcf ? fcq.size() : (size_t)fc.nbytes) / (size_t)Ef;
    if (rb % nt) throw std::runtime_error("DFlash: fc.weight's rows do not split into its target layers");
    const size_t cb = rb / nt;
    if (d.find("fc_norm.weight")) {
      if (d.get("fc_norm.weight").nelements() != nt * E) throw std::runtime_error("DFlash: unexpected fc_norm.weight");
      dfl_fcn_ = f32_from(d, "fc_norm.weight");
    }
    for (size_t i = 0; i < nt; ++i) {
      if (!dfl_fc_here(i)) {  // (a layer split: another stage's target layer)
        dfl_fc_.push_back(GpuWeight{});
        continue;
      }
      std::vector<uint8_t> q((size_t)Ef * cb);
      for (int r = 0; r < Ef; ++r) memcpy(&q[(size_t)r * cb], fcd + (size_t)r * rb + i * cb, cb);
      GgufTensor one = fc;
      one.type = fct, one.dims = {(uint64_t)Ef, (uint64_t)Ef}, one.data = q.data(), one.nbytes = q.size();
      dfl_fc_.push_back(dfl_gw_pad(one));
    }
    if (!pp_last()) return nl;  // (a layer split's earlier stage: its features only)
    dfl_hnorm_ = dfl_vec_e(d, "enc.output_norm.weight", true);
    dfl_norm_ = dfl_vec_e(d, "output_norm.weight", true);
    if (!dfl_markov_) dfl_hproj_ = dfl_gw_pad(d.get("selector_hidden.weight"));
    // (the codebooks: a row of rank values per vocabulary entry, read on the CPU where they lie in the mapping; Q8_0
    //  in the Q8_0 file, a K-quant in a Q4_K_M one (#261: refused before), any type dequant_row reads in whole blocks)
    // (DSpark's Markov matrices are the same: w1 a row for the previous token, w2 one for each candidate)
    const GgufTensor* cbk[2] = {&d.get(dfl_markov_ ? "markov_w1.weight" : "selector_predecessor.weight"),
                                &d.get(dfl_markov_ ? "markov_w2.weight" : "selector_successor.weight")};
    const uint32_t ct = cbk[0]->type;
    const bool ct_ok = ct == GGML_Q8_0 || ct == GGML_Q4_0 || ct == GGML_Q4_K || ct == GGML_Q5_K || ct == GGML_Q6_K ||
                       ct == GGML_F16 || ct == GGML_BF16 || ct == GGML_F32;
    int cblk = 1, cbytes = 0;
    if (ct_ok) ggml_block_info(ct, cblk, cbytes);
    const size_t crb = ct_ok && dfl_rank_ % cblk == 0 ? (size_t)(dfl_rank_ / cblk) * cbytes : 0;
    for (const GgufTensor* t : cbk)
      if (!crb || t->type != ct || t->dims.size() != 2 || t->dims[0] != (uint64_t)dfl_rank_ ||
          t->dims[1] < (uint64_t)hp.n_vocab || !t->data || t->nbytes < t->dims[1] * crb)
        throw std::runtime_error("DFlash: " + t->name + " is not rows of the rank (" + std::to_string(dfl_rank_) +
                                 ", Q8_0, Q4_0, Q4_K-Q6_K, f16, bf16 or f32) over the model's vocabulary (" +
                                 std::to_string(hp.n_vocab) + ")");
    dfl_pred_q_ = cbk[0]->data;
    dfl_succ_q_ = cbk[1]->data;
    dfl_cb_type_ = ct;
    dfl_cb_rb_ = crb;
    if (!dfl_markov_ && (dfl_hproj_.N != dfl_rank_ || dfl_hproj_.K != E))
      throw std::runtime_error("DFlash: unexpected selector_hidden");
    auto host = [&](const std::string& n) {
      const GgufTensor& t = d.get(n);
      std::vector<float> v(t.nelements());
      dequant_row(t.type, t.data, (int)v.size(), v.data());
      return v;
    };
    if (dfl_markov_ && d.find("conf_proj.weight")) {
      dfl_conf_ = host("conf_proj.weight");
      if (dfl_conf_.size() != (size_t)E + dfl_rank_) throw std::runtime_error("DFlash: unexpected conf_proj");
      dfl_conf_.push_back(d.find("conf_proj.bias") ? host("conf_proj.bias").at(0) : 0.0f);
    }
    dfl_l_.resize(nl);
    for (int l = 0; l < nl; ++l) {
      DflLayer& D = dfl_l_[l];
      const std::string p = "blk." + std::to_string(l) + ".";
      D.q = dfl_gw_pad(d.get(p + "attn_q.weight"));
      D.k = dfl_gw_pad(d.get(p + "attn_k.weight"));
      D.v = dfl_gw_pad(d.get(p + "attn_v.weight"));
      D.o = dfl_gw_pad(d.get(p + "attn_output.weight"));
      D.gate = dfl_gw_pad(d.get(p + "ffn_gate.weight"));
      D.up = dfl_gw_pad(d.get(p + "ffn_up.weight"));
      D.down = dfl_gw_pad(d.get(p + "ffn_down.weight"));
      D.in_norm = dfl_vec_e(d, p + "attn_norm.weight", true);
      D.post_norm = dfl_vec_e(d, p + "ffn_norm.weight", true);
      if (dfl_markov_) {
        D.hg = dfl_gw_pad(d.get(p + "attn_gate.weight"), 0, GGML_Q8_0);
        if (D.hg.N != dfl_nh_ || D.hg.K != E) throw std::runtime_error("DFlash: unexpected " + p + "attn_gate.weight");
        if (d.find(p + "attn_q_norm.weight") || d.find(p + "attn_conv_proj.weight"))
          throw std::runtime_error("DFlash: a DSpark drafter with q / k norms or convs is not supported");
        D.qn = D.kn = dfl_norm_;  // (the kernels' argument, not read: DFL_NO_QKNORM)
      } else {
        D.akp = dfl_gw_pad(d.get(p + "attn_conv_proj.weight"), 2 * dfl_K_);
        D.mkp = dfl_gw_pad(d.get(p + "ffn_conv_proj.weight"), 2 * dfl_K_);
        D.qn = f32_from(d, p + "attn_q_norm.weight");
        D.kn = f32_from(d, p + "attn_k_norm.weight");
        dfl_base_sides(host(p + "attn_conv_base"), p + "attn_conv_base", D.abase, D.abase1);
        dfl_base_sides(host(p + "ffn_conv_base"), p + "ffn_conv_base", D.mbase, D.mbase1);
      }
      const int QW = dfl_nh_ * dfl_hd_;
      if (D.q.K != E || D.o.N != E || D.o.K != QW || D.up.N != dfl_F_ || D.down.N != E || D.down.K != dfl_F_ ||
          D.mkp.N != D.akp.N)
        throw std::runtime_error("DFlash: " + path + ": unexpected layer shape in " + p);
      dfl_layer_rings(D);
    }
    return nl;
  }
  // z-lab's safetensors form: config.json next to the weights (bf16, stored here as Q4_0); returns its layer count
  int load_dflash_st(const std::string& path) {
    namespace fs = std::filesystem;
    const std::string cfgp = (fs::path(path).parent_path() / "config.json").string();
    std::ifstream cf(cfgp, std::ios::binary);  // (not read_file, which ends the process on a missing file)
    if (!cf) throw std::runtime_error("cannot open " + cfgp);
    const Json cfg = Json::parse(std::string(std::istreambuf_iterator<char>(cf), {}));
    const Json& dc = cfg["dflash_config"];
    const int E = hp.n_embd_file ? hp.n_embd_file : hp.n_embd;  // (the file's width; dfl_w and dfl_vec_e pad)
    if (cfg["hidden_size"].as_int() != E || cfg["head_dim"].as_int() != 128 || !dc.is_object())
      throw std::runtime_error("DFlash: drafter does not match this model");
    dfl_B_ = (int)(dc["block_size"].is_number() ? dc["block_size"].as_int(8) : cfg["block_size"].as_int(8));
    dfl_K_ = (int)dc["conv_kernel_size"].as_int(2);
    dfl_G_ = (int)dc["conv_group_size"].as_int(16);
    dfl_mask_ = (int)dc["mask_token_id"].as_int(0);
    dfl_topk_ = (int)dc["selector_top_k"].as_int(16);
    dfl_rank_ = (int)dc["selector_rank"].as_int(256);
    for (const auto& x : dc["target_layer_ids"].items()) dfl_tl_.push_back((int)x.as_int());
    dfl_nh_ = (int)cfg["num_attention_heads"].as_int();
    dfl_nkv_ = (int)cfg["num_key_value_heads"].as_int();
    dfl_F_ = (int)cfg["intermediate_size"].as_int();
    dfl_win_ = (int)cfg["sliding_window"].as_int(2048);
    dfl_causal_ = cfg["is_causal"].as_bool(false);
    dfl_eps_ = (float)cfg["rms_norm_eps"].as_number(1e-6);
    dfl_theta_ = (float)cfg["rope_parameters"]["rope_theta"].as_number(1e7);
    dfl_check_config();
    dfl_open(path);
    const int nl = (int)cfg["num_hidden_layers"].as_int();
    if (opt.tp_rank > 0) {  // (a tensor split's other shards: the drafts' final norm, then the head over their rows)
      dfl_norm_ = dfl_vec_e("norm.weight", true);
      return nl;
    }
    for (size_t i = 0; i < dfl_tl_.size(); ++i)
      dfl_fc_.push_back(dfl_fc_here(i) ? dfl_w("fc.weight", (int)i * E, E) : GpuWeight{});
    if (!pp_last()) return nl;  // (a layer split's earlier stage: its features only)
    dfl_hnorm_ = dfl_vec_e("hidden_norm.weight", true);
    dfl_norm_ = dfl_vec_e("norm.weight", true);
    dfl_hproj_ = dfl_w("candidate_selector.hidden_projection.weight");
    // (the codebooks are read at token * rank: a row per vocabulary entry, rank columns)
    for (const char* cb : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}) {
      const StTensor& t = dfl_t(cb);
      if (t.shape.size() != 2 || t.shape[0] < hp.n_vocab || t.shape[1] != dfl_rank_)
        throw std::runtime_error(std::string("DFlash: ") + cb + " does not match the model's vocabulary and the rank");
    }
    dfl_pred_ = (const uint16_t*)dfl_t("candidate_selector.predecessor_codebook").data;
    dfl_succ_ = (const uint16_t*)dfl_t("candidate_selector.successor_codebook").data;
    dfl_l_.resize(nl);
    for (int l = 0; l < nl; ++l) {
      DflLayer& D = dfl_l_[l];
      const std::string p = "layers." + std::to_string(l) + ".";
      D.q = dfl_w(p + "self_attn.q_proj.weight");
      D.k = dfl_w(p + "self_attn.k_proj.weight");
      D.v = dfl_w(p + "self_attn.v_proj.weight");
      D.o = dfl_w(p + "self_attn.o_proj.weight");
      D.gate = dfl_w(p + "mlp.gate_proj.weight");
      D.up = dfl_w(p + "mlp.up_proj.weight");
      D.down = dfl_w(p + "mlp.down_proj.weight");
      D.akp = dfl_w(p + "attention_conv.kernel_projection.weight", 0, 0, 2 * dfl_K_);
      D.mkp = dfl_w(p + "mlp_conv.kernel_projection.weight", 0, 0, 2 * dfl_K_);
      D.in_norm = dfl_vec_e(p + "input_layernorm.weight", true);
      D.post_norm = dfl_vec_e(p + "post_attention_layernorm.weight", true);
      D.qn = dfl_vec(p + "self_attn.q_norm.weight");
      D.kn = dfl_vec(p + "self_attn.k_norm.weight");
      dfl_base_sides(dfl_f32(dfl_t(p + "attention_conv.base_kernel")), p + "attention_conv.base_kernel", D.abase,
                     D.abase1);
      dfl_base_sides(dfl_f32(dfl_t(p + "mlp_conv.base_kernel")), p + "mlp_conv.base_kernel", D.mbase, D.mbase1);
      dfl_layer_rings(D);
    }
    return nl;
  }
  void dfl_buffers() {
    const int E = hp.n_embd, M = max_chunk;
    const size_t R = 16;  // block rows (padded)
    const int nv = (dfl_win_ + M - 1) / M + 1;  // chunks overlapping the last dfl_win_ positions of a prompt
    if (opt.tp_rank > 0) {  // (a tensor split's other shards: the draft rows from GPU 0 and their head's logits)
      dfl_x_ = buf(R * E * 4);
      dfl_lg_.resize((size_t)dfl_nd() * n_logits());
      return;
    }
    for (int i = 0; i < nv; ++i) dfl_acc_.push_back(buf((size_t)M * E * 4));
    if (!pp_last()) return;  // (a layer split's earlier stage: the accumulator alone)
    dfl_x_ = buf(R * E * 4);
    dfl_h_ = buf(R * E * 4);
    dfl_t_ = buf(R * E * 4);
    const size_t QW = (size_t)dfl_nh_ * dfl_hd_, KW = (size_t)dfl_nkv_ * dfl_hd_;
    if (dfl_K_ > 0) dfl_dyn_ = buf(R * 2 * dfl_K_ * (E / dfl_G_) * 4);
    if (dfl_markov_) dfl_g_ = buf(R * dfl_nh_ * 4);
    dfl_q_ = buf(R * QW * 4);
    dfl_o_ = buf(R * QW * 4);
    dfl_k_ = buf(R * KW * 4);
    dfl_v_ = buf(R * KW * 4);
    dfl_gu_ = buf(R * 2 * dfl_F_ * 4);
    if (!dfl_markov_) dfl_hp_ = buf(R * dfl_rank_ * 4);
    dfl_ck_ = buf((size_t)M * KW * 4);
    dfl_cv_ = buf((size_t)M * KW * 4);
    dfl_lg_.resize((size_t)dfl_nd() * hp.n_vocab);
    dfl_hph_.resize((size_t)dfl_nd() * (dfl_markov_ ? E : dfl_rank_));  // (DSpark: the rows the confidence reads)
  }
  // the positions whose features this pass keeps: the last dfl_win_ of [p0, p0 + n); later (dfl_later): none
  void dfl_window(int p0, int n, bool later = false) {
    if (later) {
      dfl_cap_lo_ = INT_MAX, dfl_cap_base_ = dfl_cap_end_ = 0;
      return;
    }
    dfl_cap_lo_ = std::max(p0, p0 + n - dfl_win_);
    dfl_cap_base_ = p0 + (dfl_cap_lo_ - p0) / max_chunk * max_chunk;
    dfl_cap_end_ = p0 + n;
  }
  // what the drafter reads of a model with several residual streams: the next layer's attention input, the model's own
  // learned mix of them (Qwen4), or their mean after the target layer (Flash Next, where the mix is not measured;
  // ARC_DFL_MIX=1 / 0 sets either). Qwen4 precise, 200 tokens of code / prose, tokens a pass: the mean 2.41 / 1.94, the
  // mix 3.77 / 2.47 (2026-12-13). The model's last layer has no next one: its mean
  bool dfl_mixed(int il) const {
    static const char* const e = getenv("ARC_DFL_MIX");
    return (e ? atoi(e) != 0 : q4_forms()) && hp.hc && il + 1 < hp.n_layer;
  }
  // after target layer il: its rows' contribution to fc (the chunk at `pos`, when it overlaps the window).
  // mixed: hco_ holds the next layer's attention input, else the layer's output is read
  void dfl_capture(int il, int T, int Mp, bool mixed = false) {
    const auto it = std::find(dfl_tl_.begin(), dfl_tl_.end(), il);
    if (it != dfl_tl_.end() && mixed != dfl_mixed(il)) return;  // (taken at the other place)
    if (it == dfl_tl_.end() || pos + T <= dfl_cap_lo_ || pos < dfl_cap_base_) return;
    const int v = (pos - dfl_cap_base_) / max_chunk, li = (int)(it - dfl_tl_.begin());
    if (v >= (int)dfl_acc_.size() || li >= (int)dfl_fc_.size() || dfl_fc_[li].N == 0) return;  // (another GPU's)
    // (a prompt in passes of 8 rows, see forward: each pass at its rows of the chunk's accumulator)
    const int r = pos - dfl_cap_base_ - v * max_chunk;
    dfl_rows_lo_ = std::min(dfl_rows_lo_, v * max_chunk + r);
    dfl_rows_hi_ = std::max(dfl_rows_hi_, v * max_chunk + r + T);
    const int a32 = act32_for(false), E = hp.n_embd;
    if (hp.hc && !mixed) hc_mean(T);
    // (the mixed rows: the next block reads the mixer's int8 rows in aq_ after this, and from 9 rows the mixer leaves
    //  them in its own form (the mean's fused quantization), not quant_rows': this capture's rows go to hc_gate_, free
    //  until the next PLE block or mixer, as the mixer's own residual rows do. Before 2026-12-22 they went over aq_,
    //  and a model with DFlash2 loaded computed its prompt and 16-row verification differently from plain decoding
    //  (Qwen4 story prompt: every block from layer 20's on, the logits up to 1.06 apart, the text the same))
    struct Rows {
      Engine& e;
      cl_mem a, s, b;
      bool on = false;
      ~Rows() { if (on) e.aq_ = a, e.asc_ = s, e.absum_ = b; }  // (h8_last_K_ stays -1: H8's rows are made again)
    } rows{*this, aq_, asc_, absum_};
    if (hp.hc && mixed && T > 8) {
      const size_t M = max_chunk, al = 256, sa = q2mm_ ? q2_aq_ : 0, ss = q2mm_ ? q2_sc_ : 0, sb = q2mm_ ? q2_ab_ : 0;
      const size_t os = (sa + M * E + al - 1) / al * al, ob = (os + ss + M * (E / 32) * 4 + al - 1) / al * al;
      if (ob + sb + M * (E / 16) * 2 <= M * (size_t)hp.hce() * 4) {
        rows.on = true;
        aq_ = hc_gate_, asc_ = from(hc_gate_, os), absum_ = from(hc_gate_, ob);
      }
    }
    if (dfl_fcn_) {  // (DSpark: this target layer's features normed first, its row of fc_norm)
      float eps = dfl_eps_;
      int rr = 0, EE = E, MM = Mp, TT = T, wh = 0, aa = a32;
      set_args(k_rmsnorm_, 0, hp.hc ? hco_ : x_, rr, from(dfl_fcn_, (size_t)li * E * 4), EE, MM, TT, eps, aq_, asc_,
               absum_, big_, wh, aa);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      run("dfl_fc", k_rmsnorm_, 2, gws, lws);
      h8_last_K_ = -1;  // (new rows in aq_, as quant_rows says)
    } else {
      quant_rows(hp.hc ? hco_ : x_, E, Mp, T, a32);
    }
    linear("dfl_fc", dfl_fc_[li], Mp, from(dfl_acc_[v], (size_t)r * E * 4), E, 0, li > 0 ? 1 : 0, a32);
  }
  // the context K / V of rows r0 .. r0 + n of accumulator v (positions p0 ..) into every drafter layer's ring
  void dfl_commit(int v, int r0, int n, int p0, cl_mem src = nullptr) {
    if (n <= 0 || !pp_last() || opt.tp_rank > 0) return;  // (a split: the drafter's rings on GPU 0 alone)
    if (!src) src = dfl_acc_[v];
    const int saved = cur_T_, E = hp.n_embd, KW = dfl_nkv_ * dfl_hd_;
    for (int c0 = 0; c0 < n; c0 += max_chunk) {
      const int T = std::min(max_chunk, n - c0), Mp = T >= 128 ? std::min((T + 127) / 128 * 128, max_chunk) : (T + 15) / 16 * 16;
      cur_T_ = T;
      const int a32 = act32_for(false);
      {
        float eps = dfl_eps_e();
        int rr = r0 + c0, EE = E, MM = Mp, TT = T, wh = 0, aa = a32;
        set_args(k_rmsnorm_, 0, src, rr, dfl_hnorm_, EE, MM, TT, eps, aq_, asc_, absum_, big_, wh, aa);
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("dfl_ctx", k_rmsnorm_, 2, gws, lws);
      }
      float eps = dfl_eps_, ts = std::pow(dfl_theta_, -2.0f / dfl_hd_);
      int pp = p0 + c0, kw = KW, R = dfl_R_;
      for (auto& D : dfl_l_) {
        linear("dfl_ctx", D.k, Mp, dfl_ck_, KW, 0, 0, a32);
        linear("dfl_ctx", D.v, Mp, dfl_cv_, KW, 0, 0, a32);
        {
          cl_kernel k = kernel("ops", dfl_defs(), "dfl_norm_rope");
          set_args(k, 0, dfl_ck_, kw, D.kn, eps, pp, ts);
          size_t gws[2] = {(size_t)16 * dfl_nkv_, (size_t)T}, lws[2] = {16, 1};
          run("dfl_ctx", k, 2, gws, lws);
        }
        {
          cl_kernel k = kernel("ops", "", "dfl_kv_store");
          set_args(k, 0, dfl_ck_, dfl_cv_, kw, pp, R, D.rk, D.rv);
          size_t gws[2] = {(size_t)KW, (size_t)T};
          run("dfl_ctx", k, 2, gws, nullptr);
        }
      }
    }
    cur_T_ = saved;
  }
  // after a prompt: the context of its kept positions (the chunks of the window)
  void dfl_commit_prompt(int p0) {
    (void)p0;
    for (int v = 0; v < (int)dfl_acc_.size(); ++v) {
      const int c0 = dfl_cap_base_ + v * max_chunk, a = std::max(c0, dfl_cap_lo_), b = std::min(c0 + max_chunk, dfl_cap_end_);
      if (b > a) dfl_commit(v, a - c0, b - a, a);
    }
    dfl_cap_lo_ = dfl_cap_end_ = 0;
  }
  void dfl_conv(cl_mem x, cl_mem base, int half_, cl_mem out, int rows) {
    cl_kernel k = kernel("ops", "", "dfl_conv");
    int ldd = 2 * dfl_K_ * (hp.n_embd / dfl_G_), h = half_, E = hp.n_embd, G = dfl_G_, K = dfl_K_;
    set_args(k, 0, x, dfl_dyn_, ldd, h, base, E, G, K, out);
    size_t gws[2] = {(size_t)E, (size_t)rows};
    run("dfl", k, 2, gws, nullptr);
  }
  void dfl_norm(cl_mem x, int r0, cl_mem w, int rows, cl_mem hout) {
    float eps = dfl_eps_e();
    int rr = r0, E = hp.n_embd, M = 16, TT = rows, wh = hout ? 1 : 0, a32 = 1;
    set_args(k_rmsnorm_, 0, x, rr, w, E, M, TT, eps, aq_, asc_, absum_, hout ? hout : big_, wh, a32);
    size_t gws[2] = {256, (size_t)rows}, lws[2] = {256, 1};
    run("dfl", k_rmsnorm_, 2, gws, lws);
  }
  void dfl_add(cl_mem x, cl_mem y, int rows) {
    cl_kernel k = kernel("ops", "", "dfl_add");
    int E = hp.n_embd;
    set_args(k, 0, x, y, E);
    size_t gws[2] = {(size_t)E, (size_t)rows};
    run("dfl", k, 2, gws, nullptr);
  }
  // With both drafters: DFlash2 while its drafts are taken (recent accepted drafts per pass >= ARC_DFL_MIN, default 2),
  // else the MTP block, with a DFlash2 pass after 8 steps to see whether that changed (code: DFlash2 takes ~6 of 7
  // drafts; Indonesian prose ~1, where the MTP block does better). Dense models: each probe that does not bring
  // DFlash2 back doubles the wait, up to ARC_DFL_GAPMAX (32) steps, as their 8-row DFlash2 pass costs more than an MTP
  // pass (27B, Indonesian prose: 6.2 -> 6.5 tok/s; runs of 8 / 32 / 64 / no probes 5.6-6.3 / 6.55 / 6.4-6.5 /
  // 6.5-6.6); a probe that does resets it to 8. MoE models probe every 8 steps (35B: 22.5 vs 21.4-21.9 with 32).
  bool dfl_used_ = false, dfl_probe_ = false;
  double dfl_ema_ = 4.0;
  int dfl_wait_ = 0, dfl_gap_ = 8;
  static double dfl_min_acc() {
    static const double m = getenv("ARC_DFL_MIN") ? atof(getenv("ARC_DFL_MIN")) : 2.0;
    return m;
  }
  bool dfl_pick() {
    static const int gap_env = getenv("ARC_DFL_GAPMAX") ? atoi(getenv("ARC_DFL_GAPMAX")) : 0;
    const int gap_max = gap_env > 0 ? gap_env : hp.moe ? 8 : 32;
    if (dfl_ema_ >= dfl_min_acc()) return true;
    if (++dfl_wait_ >= std::min(dfl_gap_, gap_max)) {
      dfl_wait_ = 0;
      dfl_probe_ = true;
      return true;
    }
    return false;
  }
 public:
  bool last_draft_dflash() const { return dfl_used_; }  // the drafts of the last mtp_draft came from DFlash2
 private:
  // One of the drafter's products over its block's B rows (Mp 16; act32 rows, scales in columns of 16, quant_store16).
  // Weights decoded just in time (no resident W8 form, w.wq null) with more than 8 rows: two passes of the many-row
  // GEMV over rows 0-7 and 8-15, through views of the activations and the output, instead of the W8 tile, which
  // decoded every matrix of the drafter on every pass. The laptop's Muse Glimmer, 96 tokens of prose: decode_w8 33.8 of
  // 58.8 s, ~1 s of drafting a step against a 272 ms verification (2026-12-21). The drafts' rows only: the
  // verification, which settles the tokens, is not touched
  // (ARC_DFL_GEMV: unset / 1 one pass of the 9-16-row many-row GEMV, each weight read once (mt16_, 2026-12-21);
  //  2 two passes of 8 rows, each reading the weights; 0 the W8 tile)
  static int dfl_gemv_form() {
    static const int v = getenv("ARC_DFL_GEMV") ? std::clamp(atoi(getenv("ARC_DFL_GEMV")), 0, 2) : 1;
    return v;
  }
  static bool dfl_gemv_split() { return dfl_gemv_form() != 0; }
  // (the drafter's products and head over 9-16 rows on the many-row GEMV, plan_dense; the drafts only, not bit for
  //  bit with 8-row passes, the verification untouched)
  bool mt16_ = false;
  struct Mt16 {
    Engine& e;
    bool was;
    explicit Mt16(Engine& en, bool on) : e(en), was(en.mt16_) { e.mt16_ = on; }
    ~Mt16() { e.mt16_ = was; }
  };
  // (the drafter's attention split over the keys, dfl_attn_t: on by default since 2026-12-21; =0 dfl_attn)
  static bool dfl_attn_tiled() {
    static const bool on = !getenv("ARC_DFL_ATTN") || atoi(getenv("ARC_DFL_ATTN")) != 0;
    return on;
  }
  void dfl_linear(const GpuWeight& w, cl_mem C, int ldc, int c_off, int B) {
    if (B <= 8 || w.wq || !dfl_gemv_split()) {
      linear("dfl_mm", w, 16, C, ldc, c_off, 0, true);
      return;
    }
    if (dfl_gemv_form() == 1) {  // (one pass over the 16 rows: each weight read once)
      const Mt16 m16(*this, true);
      linear("dfl_mm", w, 16, C, ldc, c_off, 0, true);
      return;
    }
    const cl_mem aq0 = aq_, asc0 = asc_, ab0 = absum_;
    const int saved = cur_T_;
    for (int h = 0; h < B; h += 8) {
      cur_T_ = std::min(8, B - h);
      aq_ = from(aq0, (size_t)h * w.K), asc_ = from(asc0, (size_t)h * 4), absum_ = from(ab0, (size_t)h * 2);
      linear("dfl_mm", w, 16, from(C, (size_t)h * ldc * 4), ldc, c_off, 0, true);
    }
    aq_ = aq0, asc_ = asc0, absum_ = ab0, cur_T_ = saved;
  }
  std::vector<int> dflash_draft(int tok, int max_drafts) {
    const int E = hp.n_embd, B = dfl_B_, saved = cur_T_, start = pos, F = dfl_F_;
    const int QW = dfl_nh_ * dfl_hd_, KW = dfl_nkv_ * dfl_hd_, ldd = 2 * dfl_K_ * (E / dfl_G_);
    const bool conv = dfl_K_ > 0;  // (DFlash2's; DSpark's layers read the normed rows as they are)
    const std::string defs = dfl_defs();
    const size_t xo = (size_t)dfl_row0_ * E * 4;  // (the first draft row's bytes in dfl_x_)
    const bool split = tp_on() && tp_;  // (a tensor split: the block on GPU 0, its draft rows to every shard)
    const OnePass one_pass(*this, dfl_one_pass());
    if (split && opt.tp_rank != 0) {
      const int nh = std::min(dfl_nd(), std::max(1, max_drafts));
      dfl_xs_.resize((size_t)nh * E);
      tp_bcast0(dfl_xs_.data(), nh * E);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dfl_x_, CL_TRUE, xo, (size_t)nh * E * 4, dfl_xs_.data(), 0, nullptr,
                                    nullptr));
      return dflash_head(tok, max_drafts, split);
    }
    cur_T_ = B;
    {
      const size_t rb = tok_embd_->nbytes / hp.n_vocab;
      for (int r = 0; r < B; ++r) {
        const int t = r == 0 ? tok : dfl_mask_;
        const int Ef = hp.n_embd_file ? hp.n_embd_file : E;  // (the file's width, the rest zeros)
        dequant_row(tok_embd_->type, tok_embd_->data + (size_t)t * rb, Ef, &x_host_[(size_t)r * E]);
        std::fill_n(&x_host_[(size_t)r * E + Ef], E - Ef, 0.0f);
      }
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dfl_x_, CL_TRUE, 0, (size_t)B * E * 4, x_host_.data(), 0, nullptr, nullptr));
    }
    float eps = dfl_eps_, ts = std::pow(dfl_theta_, -2.0f / dfl_hd_);
    for (auto& D : dfl_l_) {
      // attention, wrapped in the conv: prepare (input), finish (output) with the second half of its dynamic kernel
      dfl_norm(dfl_x_, 0, D.in_norm, B, conv ? dfl_h_ : nullptr);
      if (conv) {
        dfl_linear(D.akp, dfl_dyn_, ldd, 0, B);
        dfl_conv(dfl_h_, D.abase, 0, dfl_t_, B);
        quant_rows(dfl_t_, E, 16, B, 1);
      }
      if (D.hg.N) dfl_linear(D.hg, dfl_g_, dfl_nh_, 0, B);
      dfl_linear(D.q, dfl_q_, QW, 0, B);
      dfl_linear(D.k, dfl_k_, KW, 0, B);
      dfl_linear(D.v, dfl_v_, KW, 0, B);
      {
        cl_kernel k = kernel("ops", defs, "dfl_norm_rope");
        int ld = QW, p0 = start;
        set_args(k, 0, dfl_q_, ld, D.qn, eps, p0, ts);
        size_t gws[2] = {(size_t)16 * dfl_nh_, (size_t)B}, lws[2] = {16, 1};
        run("dfl", k, 2, gws, lws);
        int ldk = KW;
        set_args(k, 0, dfl_k_, ldk, D.kn, eps, p0, ts);
        size_t g2[2] = {(size_t)16 * dfl_nkv_, (size_t)B};
        run("dfl", k, 2, g2, lws);
      }
      // (both kernels: the window within the context ring, win + 64 <= R, and dfl_attn's 4160 scores, win - 1 + B,
      //  checked once at load, dfl_check_config: a drafter outside them is dropped there with one line)
      if (dfl_attn_tiled() && dfl_nh_ % dfl_nkv_ == 0 && dfl_nh_ / dfl_nkv_ <= 8) {  // (ops_dflash.cl dfl_attn_t)
        // (a head of 256 dims fills the registers four of 64 would: one query head a work-group there)
        const int hg = dfl_hd_ == 128 ? dfl_nh_ / dfl_nkv_ : 1;
        cl_kernel k = kernel("ops", "-DDFT_G=" + std::to_string(hg) + defs, "dfl_attn_t");
        int R = dfl_R_, st = start, rows = B, win = dfl_win_, nh = dfl_nh_, nkv = dfl_nkv_;
        int causal = dfl_causal_ ? 1 : 0;
        set_args(k, 0, dfl_q_, dfl_k_, dfl_v_, D.rk, D.rv, R, st, rows, win, nh, nkv, dfl_o_, causal);
        size_t gws[2] = {128, (size_t)B * (nh / hg)}, lws[2] = {128, 1};  // (a work-group a block row and hg heads)
        run("dfl_attn", k, 2, gws, lws);
      } else {
        cl_kernel k = kernel("ops", defs, "dfl_attn");
        int R = dfl_R_, st = start, rows = B, win = dfl_win_, nh = dfl_nh_, nkv = dfl_nkv_;
        int causal = dfl_causal_ ? 1 : 0;
        set_args(k, 0, dfl_q_, dfl_k_, dfl_v_, D.rk, D.rv, R, st, rows, win, nh, nkv, dfl_o_, causal);
        size_t gws[2] = {(size_t)dfl_hd_, (size_t)B * dfl_nh_}, lws[2] = {(size_t)dfl_hd_, 1};
        run("dfl_attn", k, 2, gws, lws);
      }
      if (D.hg.N) {  // (DSpark: each head's output times its gate, quantized; the target's own kernel for it)
        cl_kernel k = kernel("ops", " -DGATE_HD=" + std::to_string(dfl_hd_) + " -DGATE_HEAD", "attn_gate_quant");
        int ldg = dfl_nh_, K = QW, MM = 16, TT = B, a32 = 1;
        set_args(k, 0, dfl_o_, dfl_g_, ldg, K, MM, TT, aq_, asc_, absum_, a32);
        size_t gws[2] = {256, 16}, lws[2] = {256, 1};
        run("dfl", k, 2, gws, lws);
        h8_last_K_ = -1;  // (new rows in aq_, as quant_rows says)
      } else {
        quant_rows(dfl_o_, QW, 16, B, 1);
      }
      dfl_linear(D.o, dfl_t_, E, 0, B);
      if (conv) dfl_conv(dfl_t_, D.abase1, 1, dfl_h_, B);
      dfl_add(dfl_x_, conv ? dfl_h_ : dfl_t_, B);
      // MLP, wrapped the same way
      dfl_norm(dfl_x_, 0, D.post_norm, B, conv ? dfl_h_ : nullptr);
      if (conv) {
        dfl_linear(D.mkp, dfl_dyn_, ldd, 0, B);
        dfl_conv(dfl_h_, D.mbase, 0, dfl_t_, B);
        quant_rows(dfl_t_, E, 16, B, 1);
      }
      dfl_linear(D.gate, dfl_gu_, 2 * F, 0, B);
      dfl_linear(D.up, dfl_gu_, 2 * F, F, B);
      {
        int FF = F, MM = 16, TT = B, a32 = 1, fused = 0, gelu = dfl_gelu_ ? 1 : 0;
        set_args(k_swiglu_, 0, dfl_gu_, FF, MM, TT, aq_, asc_, absum_, a32, fused, gelu);
        run_rows_quant("dfl", F, B, 16);
      }
      dfl_linear(D.down, dfl_t_, E, 0, B);
      if (conv) dfl_conv(dfl_t_, D.mbase1, 1, dfl_h_, B);
      dfl_add(dfl_x_, conv ? dfl_h_ : dfl_t_, B);
    }
    cur_T_ = saved;
    if (split) {
      const int nh = std::min(dfl_nd(), std::max(1, max_drafts));
      dfl_xs_.resize((size_t)nh * E);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dfl_x_, CL_TRUE, xo, (size_t)nh * E * 4, dfl_xs_.data(), 0, nullptr,
                                   nullptr));
      tp_bcast0(dfl_xs_.data(), nh * E);
    }
    return dflash_head(tok, max_drafts, split);
  }
  // (the drafter's products in one int8 pass where the model runs two, Qwen4's precise modes: a draft is a guess, and
  //  the model checks each one in its own passes. ARC_DFL_ONE=0: the model's passes)
  static bool dfl_one_pass() {
    static const bool on = !getenv("ARC_DFL_ONE") || atoi(getenv("ARC_DFL_ONE")) != 0;
    return on;
  }
  struct OnePass {
    Engine& e;
    bool two;
    std::string defs;
    explicit OnePass(Engine& en, bool on) : e(en), two(en.q2mm_), defs(en.q2_defs_) {
      if (on) e.q2mm_ = false, e.q2_defs_.clear();
    }
    ~OnePass() { e.q2mm_ = two, e.q2_defs_ = defs; }
  };
  static constexpr int kDflSum = 256;  // (tokens a row whose exponentials are summed where the GPU finds the best)
  static bool dfl_topk_gpu() {
    static const bool on = !getenv("ARC_DFL_TOPK") || atoi(getenv("ARC_DFL_TOPK")) != 0;
    return on;
  }
  // the drafts' rows dfl_row0_ .. B-1 (dfl_x_): final norm, the target's head, the selector's projection, the selector
  std::vector<int> dflash_head(int tok, int max_drafts, bool split) {
    const int saved = cur_T_, nd = dfl_nd();
    // (a model with a logit softcap: a copy of the head's description, so the cap stays out of its GEMVs (head_defs);
    //  the drafts' logits as llama.cpp's DFlash2 has them, the scale and cap its drafter's own keys. In passes of up
    //  to 8 rows, the head GEMVs' most: a block of 16 has 15 draft rows, whose GEMM would decode the whole head into
    //  staging buffers sized for the layers)
    // (only the rows that can become drafts, max_drafts of the B - 1: Glimmer's 7 of 15, one pass of the head instead
    //  of two; with the 9-16-row GEMV one pass in any case)
    // (a tensor split: the head over this shard's vocabulary rows, nl of them, the selector's projection on GPU 0)
    // (the drafts' own head where ARC_MTP_VOCAB loaded one, draft_head_, one GPU: its N common tokens' rows, mapped
    //  back through draft_ids_, in place of the whole vocabulary, as the MTP drafts read it since 2026-11-21. Without
    //  a softcap in its GEMV, as head_nocap. The selector's probabilities then come from the N rows' sums; a token
    //  outside them is never drafted, the verification reads every row: the text is unchanged. Andr010-lang's B60,
    //  Muse Glimmer, #239: the whole head, 759 MB, read for every pass)
    const GpuWeight head_nocap = lm_head_.unplanned();
    const bool dh = draft_head_on() && !split;
    const GpuWeight& hw = dh ? draft_head_ : hp.softcap > 0.0f ? head_nocap : lm_head_;
    const int nh = std::min(nd, std::max(1, max_drafts)), nl = dh ? draft_head_.N : n_logits();
    const bool one = dfl_gemv_form() == 1 && !hw.wq, sel = dfl_hproj_.N > 0;
    const bool conf = !dfl_conf_.empty();  // (DSpark on GPU 0: its confidence reads the normed rows)
    const size_t E4 = (size_t)hp.n_embd * 4;
    {
      const Mt16 m16(*this, one);
      for (int r0 = 0; r0 < nh; r0 += one ? 16 : 8) {
        const int n = std::min(one ? 16 : 8, nh - r0);
        cur_T_ = n;
        dfl_norm(dfl_x_, dfl_row0_ + r0, dfl_norm_, n, conf ? from(dfl_h_, r0 * E4) : nullptr);
        const cl_mem lg = r0 ? from(logits_, (size_t)r0 * nl * 4) : logits_;
        linear("dfl_head", hw, 16, lg, nl, 0, 0, true);
        if (sel)
          linear("dfl", dfl_hproj_, 16, r0 ? from(dfl_hp_, (size_t)r0 * dfl_rank_ * 4) : dfl_hp_, dfl_rank_, 0, 0, true);
      }
    }
    // (the candidates found on the GPU, engine_compact.h, instead of nh whole rows read and searched here: 7 rows of
    //  Qwen4's are 7 MB a step. The sums of exponentials then come from each row's best kDflSum tokens: they only
    //  decide where the drafts stop, dfl_select's min_p. ARC_DFL_TOPK=0: the whole rows)
    std::vector<CompactRow> crow;
    if (dfl_topk_gpu() && !split && !dh && compact_ok()) {
      deferred_ = true, deferred_gen_ = logits_gen_;
      compact_logits(nh, 24.0f, (uint32_t)std::max(dfl_topk_, kDflSum), {}, crow);
      deferred_ = false;
      for (const CompactRow& r : crow)
        if (!r.complete || (int)r.cand.size() < dfl_topk_) {  // (a flat row or a NaN: the whole rows)
          crow.clear();
          break;
        }
    }
    if (crow.empty())
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)nh * nl * 4, dfl_lg_.data(), 0, nullptr,
                                   nullptr));
    if (sel)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dfl_hp_, CL_TRUE, 0, (size_t)nh * dfl_rank_ * 4, dfl_hph_.data(), 0,
                                   nullptr, nullptr));
    if (conf)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dfl_h_, CL_TRUE, 0, nh * E4, dfl_hph_.data(), 0, nullptr, nullptr));
    cur_T_ = saved;
    // each draft row's top-K candidates (logit, token), its largest logit and its sum of exponentials over the
    // vocabulary (this GPU's rows of it on a tensor split)
    // (the top-K in one pass instead of nth_element over the whole vocabulary per position, ~2 ms each on the host:
    //  code answers 35B 48.4 -> 52.7, 27B 16.9 -> 18.3 tok/s with the same drafts)
    const int K = std::min(dfl_topk_, nl);
    std::vector<std::vector<std::pair<float, int>>> cand((size_t)nh);
    std::vector<float> mx((size_t)nh);
    std::vector<double> z((size_t)nh);
    std::vector<int> idx((size_t)nl);
    for (int t = 0; t < nh; ++t) {
      if (!crow.empty()) {
        auto& cd = crow[t].cand;  // (by token; the best K by value, the lower token first on equal ones, as top_k)
        std::partial_sort(cd.begin(), cd.begin() + K, cd.end(), [](const auto& x, const auto& y) {
          return x.second != y.second ? x.second > y.second : x.first < y.first;
        });
        for (int k = 0; k < K; ++k) cand[t].push_back({cd[k].second, cd[k].first});
        mx[t] = cd[0].second;
        for (const auto& c : cd) z[t] += std::exp((double)c.second - mx[t]);
        continue;
      }
      const float* l = &dfl_lg_[(size_t)t * nl];
      logit_scan::top_k(l, nl, K, idx.data());
      float m = l[idx[0]];
      for (int k = 0; k < K; ++k)
        cand[t].push_back({l[idx[k]], dh ? draft_ids_[idx[k]] : idx[k]}), m = std::max(m, l[idx[k]]);
      mx[t] = m;
      z[t] = logit_scan::exp_sum(l, nl, m);
    }
    if (split) return dfl_select_split(tok, nh, cand, mx, z);
    std::vector<int> out = dfl_select(tok, nh, cand, mx.data(), z.data());
    ++dfl_steps_;
    collect_profile();
    return out;
  }
  // The candidate selector: for each draft row, its candidates' score = logit + <pred[prev] * h, succ[cand]>, a greedy
  // path. Drafts are kept while the drafter's own probability of the chosen path stays >= ARC_DFL_P (each draft
  // verified costs more rows in the main model's pass: an unlikely tail is cheaper not to check). mx / z: each row's
  // largest logit and sum of exponentials over the whole vocabulary.
  // DSpark: score = logit + <w1[prev], w2[cand]>, and the drafter's own confidence (the probability that the model
  // takes the draft, sigmoid of its confidence head on the row and w1[prev]) in the place of that probability
  std::vector<int> dfl_select(int tok, int nh, const std::vector<std::vector<std::pair<float, int>>>& cand,
                              const float* mx, const double* z) {
    static const double env_p = getenv("ARC_DFL_P") ? atof(getenv("ARC_DFL_P")) : -1;
    // (0.3: code 11.4 -> 11.6, prose up; Qwen4's by GPU kind)
    const double min_p = env_p >= 0 ? env_p : hp.qwen4 ? gemm_defaults().dfl_min_p : 0.3;
    std::vector<int> out;
    int prev = tok;
    const int rk = dfl_rank_;
    double path_p = 1.0;
    for (int t = 0; t < nh && !cand[t].empty(); ++t) {
      const float* h = &dfl_hph_[(size_t)t * (dfl_markov_ ? hp.n_embd : rk)];
      float ph[1024], sv[1024];
      dfl_cb_row(false, prev, ph);
      double conf = 0.0;
      if (!dfl_conf_.empty()) {
        const size_t E = hp.n_embd;
        double s = dfl_conf_[E + rk];
        for (size_t e = 0; e < E; ++e) s += (double)dfl_conf_[e] * h[e];
        for (int r = 0; r < rk; ++r) s += (double)dfl_conf_[E + r] * ph[r];
        conf = 1.0 / (1.0 + std::exp(-s));
      }
      if (!dfl_markov_)
        for (int r = 0; r < rk; ++r) ph[r] *= h[r];
      double best = -1e300;
      int bt = cand[t][0].second;
      float lb = cand[t][0].first;
      for (const auto& [v, c] : cand[t]) {
        double sc = v;
        dfl_cb_row(true, c, sv);
        for (int r = 0; r < rk; ++r) sc += ph[r] * sv[r];
        if (sc > best) best = sc, bt = c, lb = v;
      }
      if (min_p > 0) {
        path_p *= !dfl_conf_.empty() ? conf : std::exp((double)lb - mx[t]) / z[t];
        if (t > 0 && path_p < min_p) break;  // (the first draft always goes)
      }
      out.push_back(bt);
      prev = bt;
    }
    return out;
  }
  // A tensor split (2026-12-21): every shard's top-K of its vocabulary rows (as token ids), its largest logit and sum
  // of exponentials to all; GPU 0 joins them (each row's K largest, the lower id first on equal values; the sums
  // rebased to the largest of all), runs the selector, and sends the drafts to every shard, which all verify the same
  // rows
  std::vector<float> dfl_xs_;
  std::vector<int> dfl_select_split(int tok, int nh, const std::vector<std::vector<std::pair<float, int>>>& cand,
                                    const std::vector<float>& mx, const std::vector<double>& z) {
    const int K = std::min(dfl_topk_, hp.n_vocab), n = opt.tp_size, W = 2 * K + 2, vs = (int)tpv_.first;
    std::vector<float> mine((size_t)nh * W, 0.0f), all((size_t)n * nh * W);
    for (int t = 0; t < nh; ++t) {
      float* p = &mine[(size_t)t * W];
      for (int k = 0; k < K; ++k) {
        const int g = k < (int)cand[t].size() ? vs + cand[t][k].second : -1;
        memcpy(&p[k], &g, 4);
        p[K + k] = k < (int)cand[t].size() ? cand[t][k].first : -INFINITY;
      }
      p[2 * K] = mx[t], p[2 * K + 1] = (float)z[t];
    }
    tp_allgather(mine.data(), nh * W, all.data());
    std::vector<float> res((size_t)nh + 1, 0.0f);
    if (opt.tp_rank == 0) {
      std::vector<std::vector<std::pair<float, int>>> jc((size_t)nh);
      std::vector<float> jm((size_t)nh, -INFINITY);
      std::vector<double> jz((size_t)nh, 0.0);
      for (int t = 0; t < nh; ++t) {
        for (int sh = 0; sh < n; ++sh) jm[t] = std::max(jm[t], all[((size_t)sh * nh + t) * W + 2 * K]);
        for (int sh = 0; sh < n; ++sh) {
          const float* p = &all[((size_t)sh * nh + t) * W];
          jz[t] += (double)p[2 * K + 1] * std::exp((double)p[2 * K] - jm[t]);
          for (int k = 0; k < K; ++k) {
            int g;
            memcpy(&g, &p[k], 4);
            if (g >= 0) jc[t].push_back({p[K + k], g});
          }
        }
        std::sort(jc[t].begin(), jc[t].end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
          return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        if ((int)jc[t].size() > K) jc[t].resize(K);
      }
      const std::vector<int> d = dfl_select(tok, nh, jc, jm.data(), jz.data());
      res[0] = (float)d.size();
      for (size_t i = 0; i < d.size(); ++i) res[1 + i] = (float)d[i];  // (ids below 2^24: exact as floats)
    }
    tp_bcast0(res.data(), nh + 1);
    std::vector<int> out;
    for (int i = 0; i < (int)res[0]; ++i) out.push_back((int)res[1 + i]);
    ++dfl_steps_;
    collect_profile();
    return out;
  }

  // ---------------------------------------------------------------- MTP block
  // Runs the nextn block over n rows at positions p0..: inputs [enorm(embedding(toks[r])) | hnorm(h row r)] with h
  // rows from `hsrc` (main-model hidden states after the output norm, one position earlier), then eh_proj, one
  // gated-attention layer and the FFN (own KV cache). With `logits`, the shared head on the last row -> logits_.
  void mtp_rows(const int* toks, cl_mem hsrc, int n, int p0, bool logits, cl_mem hout = nullptr) {
    MtpDims mtp_dims(*this);  // (a split: GPU 0's whole-shape layer; see engine_tp_shard.h)
    const PartScope part(*this, kDraft);
    if (hp.hc) return mtp_rows_hc(toks, hsrc, n, p0, logits, hout);
    const int E = hp.n_embd;
    const int Mp = n >= 128 ? std::min((n + 127) / 128 * 128, max_chunk) : (n + 15) / 16 * 16;
    const int saved_T = cur_T_, saved_pos = pos;
    cl_mem saved_x = x_;
    cur_T_ = n;
    const size_t row_bytes = tok_embd_->nbytes / hp.n_vocab;
#pragma omp parallel for if (n > 64)
    for (int t = 0; t < n; ++t) {
      if (toks[t] < 0 || toks[t] >= hp.n_vocab) {
        std::fill_n(&x_host_[(size_t)t * E], E, 0.0f);
        continue;
      }
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)toks[t] * row_bytes, E, &x_host_[(size_t)t * E]);
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, mtp_e_, CL_TRUE, 0, (size_t)n * E * 4, x_host_.data(), 0, nullptr, nullptr));
    {
      float eps = hp.eps;
      int EE = E, F2 = 2 * E, MM = Mp, TT = n, a32 = 1, fused = 1, gelu = 0;
      set_args(k_mtp_concat_, 0, mtp_e_, hsrc, enorm_, hnorm_, EE, eps, big_);
      size_t gws[2] = {256, (size_t)n}, lws[2] = {256, 1};
      run("mtp_concat", k_mtp_concat_, 2, gws, lws);
      set_args(k_swiglu_, 0, big_, F2, MM, TT, aq_, asc_, absum_, a32, fused, gelu);  // quantization only
      size_t g2[2] = {256, (size_t)Mp};
      run("mtp_concat", k_swiglu_, 2, g2, lws);
    }
    x_ = mtp_x_;
    pos = p0;
    linear("mtp_eh_proj", eh_proj_, Mp, x_, hp.hc_lin ? hp.hce() : E, 0, 0, true);
    if (hp.hc_lin) {  // (NemoChonk: its residual in the first stream, load_streams_mtp)
      layer_streams(mtp_, n, Mp);
    } else {
      layer_attn(mtp_, n, Mp);
      if (hp.moe) layer_moe(mtp_, n, Mp);
      else layer_ffn(mtp_, n, Mp);
    }
    if (logits) {  // (only the drafts ask for logits here: the reduced head when ARC_MTP_VOCAB is on)
      head_rows(n - 1, 1, shnorm_, hout, use_draft_head() ? &draft_head_ : nullptr);
    }
    x_ = saved_x;
    pos = saved_pos;
    cur_T_ = saved_T;
  }
  // Qwen3.8 Flash Next's MTP head (QUEUE F34; llama.cpp qwen4exp graph_mtp): h rows are the main model's residual
  // streams (hc * E, before its head mixer). Per row r and stream s: eh_proj([rmsnorm(e_r) * enorm | rmsnorm(h_r,s) *
  // hnorm_s]) = stream s of the MTP layer's residual row r (the (r, s) pairs as rows of one matmul: hc * E side by side
  // is the residual's own layout); then the layer as run_layer's Flash Next branch without PLE (its own KV / QSA state
  // at positions p0..); hout = the last row's streams (the next draft's h); with `logits`, the head's own mixer of
  // the last row and the model's lm_head -> logits_.
  void mtp_rows_hc(const int* toks, cl_mem hsrc, int n, int p0, bool logits, cl_mem hout) {
    const int E = hp.n_embd, HC = hp.hc_n;
    const size_t W4 = (size_t)hp.hce() * 4;
    const int P = std::max(1, max_chunk / HC);  // (rows per piece: each is hc rows of the eh_proj matmul)
    if (n > P) {
      for (int o = 0; o < n; o += P) {
        const int k = std::min(P, n - o);
        mtp_rows_hc(toks + o, from(hsrc, (size_t)o * W4), k, p0 + o, logits && o + k == n, hout);
      }
      return;
    }
    const int R = n * HC;
    auto pad = [&](int t) { return t >= 128 ? std::min((t + 127) / 128 * 128, max_chunk) : (t + 15) / 16 * 16; };
    const int Mp = pad(n), MpR = pad(R);
    const int saved_T = cur_T_, saved_pos = pos;
    cl_mem saved_x = x_;
    const size_t row_bytes = tok_embd_->nbytes / hp.n_vocab;
#pragma omp parallel for if (n > 64)
    for (int t = 0; t < n; ++t) {
      if (toks[t] < 0 || toks[t] >= hp.n_vocab) {
        std::fill_n(&x_host_[(size_t)t * E], E, 0.0f);
        continue;
      }
      dequant_row(tok_embd_->type, tok_embd_->data + (size_t)toks[t] * row_bytes, E, &x_host_[(size_t)t * E]);
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, mtp_e_, CL_TRUE, 0, (size_t)n * E * 4, x_host_.data(), 0, nullptr, nullptr));
    {
      cl_kernel kc = kernel("ops", "", "mtp_concat_hc");
      float eps = hp.eps;
      int EE = E, hc = HC, F2 = 2 * E, MM = MpR, TT = R, a32 = 1, fused = 1, gelu = 0;
      set_args(kc, 0, mtp_e_, hsrc, enorm_, hnorm_, EE, hc, eps, big_);
      size_t gws[2] = {256, (size_t)R}, lws[2] = {256, 1};
      run("mtp_concat", kc, 2, gws, lws);
      set_args(k_swiglu_, 0, big_, F2, MM, TT, aq_, asc_, absum_, a32, fused, gelu);  // quantization only
      size_t g2[2] = {256, (size_t)MpR};
      run("mtp_concat", k_swiglu_, 2, g2, lws);
    }
    x_ = mtp_x_;
    pos = p0;
    cur_T_ = R;
    linear("mtp_eh_proj", eh_proj_, MpR, x_, E, 0, 0, true);  // (row r * hc + s -> stream s of residual row r)
    cur_T_ = n;
    Layer& L = mtp_;
    hc_mix(L.hc_norm[0], L.hc_down[0], L.hc_up[0], n, Mp, act32_for(false), 0);
    layer_attn(L, n, Mp);
    hc_combine(L.hc_down[0].N, n);
    hc_mix(L.hc_norm[1], L.hc_down[1], L.hc_up[1], n, Mp, 1, 0);
    layer_moe(L, n, Mp);
    hc_combine(L.hc_down[1].N, n);
    if (hout) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hout, (size_t)(n - 1) * W4, 0, W4, 0, nullptr, nullptr));
    if (logits) {
      cur_T_ = 1;
      hc_mix(mtp_hc_norm_, mtp_hc_down_, mtp_hc_up_, 1, 16, 1, n - 1);
      if (use_draft_head()) linear("lm_head_draft", draft_head_, 16, logits_, draft_head_.N, 0, 0, true);
      else linear("lm_head", lm_head_, 16, logits_, n_logits(), 0, 0, true);
    }
    x_ = saved_x;
    pos = saved_pos;
    cur_T_ = saved_T;
  }
  // Keeps the MTP KV cache in step with a main-model chunk at positions p0..p0+T-1 (x_ holds its final residual
  // stream): row r pairs token r with the hidden state of position p0+r-1. Leaves hlast_ = hidden of the last row.
  void mtp_prefill(const int* toks, int T, int Mp, int p0) {
    if (p0 == 0) mtp_tier_.reset();
    const int tail = std::min(T, 32);
    if (tail > 0) note_mtp_vocab_tokens(toks + T - tail, tail, mtp_tier_);
    if (hp.hc) {  // (Flash Next: the rows' residual streams as they are, hc * E floats a row)
      const size_t W4 = mtp_hw() * 4;
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, 0, W4, 0, nullptr, nullptr));
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hfin_, 0, W4, (size_t)T * W4, 0, nullptr, nullptr));
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hfin_, hlast_, (size_t)T * W4, 0, W4, 0, nullptr, nullptr));
      mtp_rows(toks, hfin_, T, p0, false);
      return;
    }
    const size_t E4 = (size_t)hp.n_embd * 4;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, 0, E4, 0, nullptr, nullptr));
    out_norm_rows("mtp_concat", 0, T, Mp, hfin1_);
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hfin_, hlast_, (size_t)T * E4, 0, E4, 0, nullptr, nullptr));
    mtp_rows(toks, hfin_, T, p0, false);
  }
  // The rows of accepted drafts (their MTP KV entries, now with the main model's hidden states) are processed
  // lazily, together with the next draft.
  void flush_mtp_pending() {
    if (pend_toks_.empty()) return;
    const std::vector<int> t = pend_toks_;
    pend_toks_.clear();
    mtp_rows(t.data(), hpend_, (int)t.size(), pos - (int)t.size(), false);
  }

 public:
  // ---------------------------------------------------------------- D1: drafting over a reduced vocabulary
  // ARC_MTP_VOCAB=N (2026-11-21, opt-in; QUEUE D1, the idea from FR-Spec, Zhao et al., ACL 2025; no code taken): the
  // MTP block's drafts read only N rows of the output head, the most frequent tokens of the model's vocabulary
  // (scripts/draft-vocab, draft_vocab_name, tools/make_draft_vocab.ps1) and every control token, gathered
  // at load into a head of their own (draft_head_, N / V of lm_head's bytes). Every draft of the full head ran all
  // 248,320 rows: half of a Windows A770's drafting time (hansong80, #45), 23.7 % of the laptop's MTP GPU time.
  // Verification keeps the whole vocabulary: a draft is kept only when the model's own pass picks the same token, so
  // the text is plain's; a token outside the N is just never drafted (fewer drafts accepted, never a different text).
  // The confidence test for a further draft (opt.mtp_min_p) then reads the probability within the N. Qwen's MTP block
  // and Flash Next's, DFlash2's head too since 2026-12-22 (dflash_head; Muse Glimmer's list vocab-202048.txt); not
  // Gemma's drafter, not a split model's shards
  GpuWeight draft_head_;        // (empty when off)
  std::vector<int> draft_ids_;  // (row i of draft_head_ is token draft_ids_[i], ascending)
  std::vector<uint8_t> draft_trig_;
  MtpVocabTierState mtp_tier_;
  static int mtp_vocab_tier_env() {
    static const int v = getenv("ARC_MTP_VOCAB_TIER") ? std::max(0, atoi(getenv("ARC_MTP_VOCAB_TIER"))) : 0;
    return v;
  }
  bool use_draft_head() const { return draft_head_on() && mtp_tier_.hold <= 0; }
  void note_mtp_vocab_tokens(const int* toks, int n, MtpVocabTierState& st) {
    if (!draft_head_on()) return;
    mtp_vocab_tier_note(toks, n, draft_trig_, mtp_vocab_tier_hold(mtp_vocab_tier_env()), st);
  }
  // (the variable's value, -1 when unset)
  static int mtp_vocab_var() {
    static const int n = getenv("ARC_MTP_VOCAB") ? std::max(0, atoi(getenv("ARC_MTP_VOCAB"))) : -1;
    return n;
  }
  // (this engine's: EngineOptions::mtp_vocab when a model-list variant set it, else the environment's, else the
  //  GPU kind's, gemm::GpuDefaults::mtp_vocab: 65536 on the B-series since 2026-12-19; 0 the full head)
  // (NemoChonk: only when asked for, until it is measured there: its list has no answers of the model's own yet)
  int mtp_vocab_env() const {
    return opt.mtp_vocab >= 0 ? opt.mtp_vocab : mtp_vocab_var() >= 0 ? mtp_vocab_var()
           : hp.hc_lin ? 0 : gemm_defaults().mtp_vocab;
  }
  // the ranked list's file name: the vocabulary's size, and the tokenizer's name where another model of ours has the
  // same size with other tokens (262,144: Gemma 4's, and NemoChonk's tekken-num3). A name of plain characters only: it
  // comes from the model's file and becomes part of a path
  std::string draft_vocab_name(int V) const {
    std::string pre = V == 262144 ? f_.get_str("tokenizer.ggml.pre", "unknown") : std::string();
    for (char& c : pre)
      if (!isalnum((unsigned char)c) && c != '-' && c != '_') c = '_';
    return "vocab-" + std::to_string(V) + (pre.empty() ? "" : "-" + pre) + ".txt";
  }
  // the ranked list next to the package (zero/kernels/../../scripts, kernels/../scripts) or in the folder run from
  std::vector<int> draft_vocab_file(int V) const {
    namespace fs = std::filesystem;
    const std::string name = draft_vocab_name(V);
    const fs::path kd(opt.kernel_dir);
    std::vector<int> ids;
    for (const fs::path& p : {kd / ".." / ".." / "scripts" / "draft-vocab" / name, kd / ".." / "scripts" / "draft-vocab" / name,
                              fs::current_path() / "scripts" / "draft-vocab" / name}) {
      std::ifstream f(p);
      if (!f) continue;
      for (std::string l; std::getline(f, l);) {
        if (l.empty() || l[0] == '#') continue;
        const int id = atoi(l.c_str());
        if (id >= 0 && id < V) ids.push_back(id);
      }
      break;
    }
    return ids;
  }
  // (from load_head: the head's raw rows on the host, the type they were uploaded in)
  void load_draft_head(uint32_t type, const uint8_t* data, size_t nbytes, int full_vocab = 0) {
    if (tp_on()) return;  // (a split drafts from each shard's slice of the main head, mtp_draft_split)
    const int V = full_vocab > 0 ? full_vocab : lm_head_.N;
    if (!opt.mtp || hp.gemma || V <= 0 || draft_head_on()) return;
    const int want = mtp_vocab_env();
    if (want <= 0) {  // (the full head drafts)
      if (!opt.dry && mtp_vocab_tier_env() > 0)
        LOG_INF("inferzero: ARC_MTP_VOCAB_TIER=%d: ignored (full head already active)\n", mtp_vocab_tier_env());
      return;
    }
    const int N = std::min(V, (want + 63) / 64 * 64);  // (whole groups of 64 rows: the GEMV's row groups)
    std::vector<char> in(V, 0);
    std::vector<int> ids;
    auto take = [&](int id) {
      if (id >= 0 && id < V && !in[id] && (int)ids.size() < N) in[id] = 1, ids.push_back(id);
    };
    // (the control and user-defined tokens first: the end of a turn, <think>, the tool-call tags must stay draftable)
    if (const auto* ty = f_.get_ints("tokenizer.ggml.token_type"))
      for (int i = 0; i < (int)ty->size() && i < V; ++i)
        if ((*ty)[i] == 3 || (*ty)[i] == 4) take(i);
    const std::vector<int> ranked = draft_vocab_file(V);
    if (ranked.empty()) {
      // (a warning only when asked for: the GPU kind's default meets models of other vocabularies at every load)
      if (opt.mtp_vocab >= 0 || mtp_vocab_var() >= 0)
        LOG_WRN("ARC_MTP_VOCAB=%d: no scripts/draft-vocab/%s for this vocabulary: the full head drafts\n", want,
                draft_vocab_name(V).c_str());
      else
        LOG_INF("MTP drafts from the full head: no scripts/draft-vocab/%s for this vocabulary (the GPU "
                "kind's default ARC_MTP_VOCAB=%d applies to Qwen's)\n", draft_vocab_name(V).c_str(), want);
      return;
    }
    for (int id : ranked) take(id);
    for (int id = 0; id < V && (int)ids.size() < N; ++id) take(id);  // (past the list: the lowest ids, BPE's first merges)
    std::sort(ids.begin(), ids.end());  // (so the first of equal logits is the lowest id, as in the full head)
    const size_t rb = nbytes / (size_t)V;
    const HostRows sub = host_rows((size_t)N * rb, [&] {
      std::vector<uint8_t> s((size_t)N * rb);
      for (int i = 0; i < N; ++i) memcpy(s.data() + (size_t)i * rb, data + (size_t)ids[i] * rb, rb);
      return s;
    });
    draft_head_.N = N;
    draft_head_.K = lm_head_.K;
    draft_head_.type = type;
    draft_head_.raw = upload_padded(type, sub.data(), sub.size());
    draft_head_.host = up_host_;
    draft_ids_ = ids;
    if (const int raw = mtp_vocab_tier_env(); raw > 0 && !opt.dry) {
      int n_trig = 0;
      const bool spm = f_.get_str("tokenizer.ggml.model") == "gemma4";
      draft_trig_ = build_mtp_vocab_triggers(V, in, f_.get_strs("tokenizer.ggml.tokens"), spm, &n_trig);
      LOG_INF("inferzero: ARC_MTP_VOCAB_TIER=%d: full-head fallback on non-ASCII (%d trigger tokens, "
              "hold %d rounds)\n", raw, n_trig, mtp_vocab_tier_hold(raw));
    }
    zlog::eprintf("inferzero: drafts from %d of the %d tokens (ARC_MTP_VOCAB; %d listed, %.0f MB of the head), "
                  "verification from all\n", N, V, (int)ranked.size(), sub.size() / 1e6);
  }
  bool draft_head_on() const { return draft_head_.N > 0; }

  // ---------------------------------------------------------------- MTP speculative decoding (has_mtp)
  // Drafts per verification pass: Qwen's DeltaNet keeps state copies after tokens 0 and 1 (two drafts); Gemma has
  // no recurrent state, a rejected draft only moves the position back.
  // (Qwen: one DeltaNet state copy per draft, allocated for --mtp-drafts; Gemma's drafter keeps no state)
  static constexpr int kMaxDrafts = 7;  // (Qwen3.8's MTP block is trained for 7)
  // default MTP drafts per step (later ones chained while the block is confident, opt.mtp_min_p). With the
  // token-outer verification GEMVs (16 Oct night), code answers: 27B 3 -> 7 drafts 12.6 -> 14.7 tok/s, 35B 3 -> 5
  // 34.2 -> 38.6; Indonesian prose equal (27B 7.0, 35B 23.4 / 23.1). 9B 2, 4B 3 (not re-measured); Gemma's drafter 2.
  // (Qwen3.8 Flash Next's MTP head, QUEUE F34, laptop, 128 code tokens: plain 6.65, 1 / 2 / 3 / 5 drafts 7.02 / 7.57 /
  //  7.84 / 7.06 tok/s; a verification pass reads every row's experts, from the SSD here: 3. NemoChonk's: 3, the
  //  depth it was trained for)
  int mtp_block_drafts() const {
    return hp.gemma ? (hp.moe ? 3 : 2) : hp.streams() ? 3 : hp.moe ? 5
           : hp.n_embd >= 5120 ? 7 : hp.n_embd <= 2560 ? 3 : 2;
  }
  // (Gemma 4's drafter: 3, also on a layer split's earlier stages, which verify what the last one drafted: opt.mtp is
  //  set there only when the last stage has the drafter, PpEngine::stage_options. Copy drafting alone: --mtp-drafts)
  int max_drafts() const {
    return gemma_mtp_ || (hp.gemma && opt.mtp && !pp_last()) ? 3 : std::clamp(opt.mtp_drafts, 2, kMaxDrafts);
  }
  // The MTP block's KV rows of the pending accepted drafts and of `tok`, as its own drafts would write them, when
  // another drafter (DFlash2, copy drafting) drafts this step: the block attends to every position once it drafts again
  // (without the rows: stale memory)
  void mtp_sync_rows(int tok) {
    const size_t E4 = mtp_hw() * 4;  // (h rows: Flash Next hc * E)
    std::vector<int> toks = pend_toks_;
    const int np = (int)toks.size();
    if (np) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hpend_, hfin_, 0, 0, np * E4, 0, nullptr, nullptr));
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, np * E4, E4, 0, nullptr, nullptr));
    toks.push_back(tok);
    pend_toks_.clear();
    note_mtp_vocab_tokens(toks.data(), (int)toks.size(), mtp_tier_);
    mtp_rows(toks.data(), hfin_, np + 1, pos - np, false);
  }
  // copy drafting (R1): the context s = hist + [tok]; the most recent earlier place where s's last n tokens (n from
  // ARC_COPY_NGRAM, default 8, down to ARC_COPY_MIN, default 4) appear, and up to max_drafts of the tokens after it.
  // A pass over the context from its end per n (~0.1 ms each at 100K tokens); nothing found: empty
  // (--copy-draft or ARC_COPY_DRAFT=1, either one: no option turns the variable's on off; unset it for that)
  bool copy_on() const {
    static const bool e = getenv("ARC_COPY_DRAFT") && atoi(getenv("ARC_COPY_DRAFT")) != 0;
    return opt.copy_draft || e;
  }
  static std::vector<int> copy_lookup(const std::vector<int>& h, int tok, int max_drafts) {
    // (the 4B, 256 tokens, MTP 42.0 tok/s on a code edit, 29.4 on a summary: longest first from 8 down to 4 58.5 /
    //  30.2, from 4 to 2 56.8 / 28.7 (the summary's 2-token matches 27 % right); 3 to 2 51.6 / 28.1)
    static const int ng = getenv("ARC_COPY_NGRAM") ? std::clamp(atoi(getenv("ARC_COPY_NGRAM")), 1, 16) : 8;
    static const int nmin = getenv("ARC_COPY_MIN") ? std::clamp(atoi(getenv("ARC_COPY_MIN")), 1, ng) : std::min(ng, 4);
    const int L = (int)h.size() + 1;  // (s[L - 1] = tok)
    auto s = [&](int i) { return i == L - 1 ? tok : h[i]; };
    for (int n = std::min(ng, L - 1); n >= nmin; --n) {
      // j: the last token of an earlier match (j < L - 1), the drafts s[j + 1 ..]
      for (int j = L - 2; j >= n - 1; --j) {
        int k = 0;
        while (k < n && s(j - k) == s(L - 1 - k)) ++k;
        if (k < n) continue;
        std::vector<int> d;
        for (int i = j + 1; i < L && (int)d.size() < max_drafts; ++i) d.push_back(s(i));
        return d;
      }
    }
    return {};
  }
  bool copy_used_ = false;
  bool last_draft_copy() const { return copy_used_; }  // the drafts of the last mtp_draft were copied (R1)
  // Split draft step (--gpus N --mtp). GPU 0 alone holds the MTP layer: it runs it over the pending rows and `tok`,
  // then publishes the last output row (n_embd floats), head-mixed for hyper-connection models. Every shard runs its
  // own vocabulary slice over that row, and mtp_global_argmax picks one token, the same on every shard. The next draft
  // repeats with that token. A second draft is made only above opt.mtp_min_p: each shard publishes its slice's max and
  // sum of exponentials, GPU 0 combines them (the global softmax of the chosen token) and publishes stop or continue,
  // so no shard decides alone.
  // `tok` is the next token (sampled, not yet processed; it goes to position pos). Returns up to `max_drafts` greedy
  // drafts of the MTP block for the tokens after it: the second one is chained on the block's own output and only
  // made when the first has probability >= opt.mtp_min_p.
  // hist: the tokens before `tok` (positions 0 .. pos - 1, the accepted drafts included). With opt.copy_draft, when the
  // last tokens up to `tok` appeared earlier in it, the tokens that followed there are the drafts (copy drafting, R1)
  std::vector<int> mtp_draft(int tok, int max_drafts, const std::vector<int>* hist = nullptr) {
    // (copy drafting on a tensor split mirrors on every shard (PR #140); a layer split does not (#161): its last
    //  stage drafts alone, the earlier ones hold no MTP block or drafter buffer to run; they see the drafts in
    //  verify(), which does mirror)
    TpMirror tp_mirror_(tp_front_ != nullptr, this, [&](Engine& tp_e_) { tp_e_.mtp_draft(tok, max_drafts, hist); },
                        TpMirror::kNone, 0);
    const PartScope part(*this, kDraft);
    copy_used_ = false;
    if (dsp_) return dsp_draft(tok, max_drafts);  // (Inkling 2's DSpark drafter, zero/engine_dspark.h)
    if (hist && copy_on()) {
      const int md = std::clamp(max_drafts, 1, std::min(this->max_drafts(), std::max(1, ctx - pos - 1)));
      std::vector<int> cd = copy_lookup(*hist, tok, md);
      if (!cd.empty()) {
        dfl_used_ = false;
        copy_used_ = true;
        // Each shard syncs its own MTP rows before a later MTP draft.
        if (mtp_block_) mtp_sync_rows(tok);
        return cd;
      }
    }
    // No drafter loaded (--copy-draft without --mtp: copy drafting alone; it fell through to the MTP block's null buffers,
    // a crash at the first request, issue #127, 2026-12-10): no drafts, the caller decodes the token alone. Not on a
    // split: GPUs 1.. have no MTP layer (has_mtp false) and must reach mtp_draft_split with GPU 0 (its collectives)
    if (!has_mtp && !tp_on()) return {};
    dfl_used_ = dfl_ && (!mtp_block_ || dfl_pick());
    if (dfl_ && tp_on() && tp_) {  // (a tensor split: GPU 0's choice, which alone holds the MTP block, on every shard)
      float u = dfl_used_ ? 1.0f : 0.0f;
      tp_bcast0(&u, 1);
      dfl_used_ = u != 0.0f;
    }
    if (dfl_used_) {
      if (mtp_block_) mtp_sync_rows(tok);
      max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, std::min(kMaxDrafts, dfl_nd())));
      if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
      return dflash_draft(tok, max_drafts);
    }
    if (gemma_mtp_) {
      max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, this->max_drafts()));
      if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
      return gemma_draft(tok, max_drafts);
    }
    if (tp_on() && tp_) {  // (a split: the MTP layer is on GPU 0 or MTP is off; copy drafting above is the same on every shard)
      if (!mtp_split_on_) return {};
      return mtp_draft_split(tok, max_drafts);
    }
    const size_t E4 = mtp_hw() * 4;  // (h rows: Flash Next hc * E)
    std::vector<int> toks = pend_toks_;
    const int np = (int)toks.size();
    if (np) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hpend_, hfin_, 0, 0, np * E4, 0, nullptr, nullptr));
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, np * E4, E4, 0, nullptr, nullptr));
    toks.push_back(tok);
    pend_toks_.clear();
    note_mtp_vocab_tokens(toks.data(), (int)toks.size(), mtp_tier_);
    max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, kMaxDrafts));
    if (dfl_) max_drafts = std::min(max_drafts, mtp_block_drafts());  // (with DFlash2 the drafts setting is its 7)
    if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
    std::vector<int> drafts;
    const bool dh = use_draft_head();
    mtp_rows(toks.data(), hfin_, np + 1, pos - np, true, max_drafts > 1 ? mtp_h_ : nullptr);
    // (ARC_MTP_VOCAB: the reduced head's N logits, row i the token draft_ids_[i])
    const size_t nl = dh ? (size_t)draft_head_.N : (size_t)hp.n_vocab;
    for (int k = 0;; ++k) {
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, nl * 4, mtp_logits_host_.data(), 0, nullptr, nullptr));
      // (the first of equal values is the lowest id: draft_ids_ is ascending too)
      const size_t at = logit_scan::first_max(mtp_logits_host_.data(), nl);
      const float mx = mtp_logits_host_[at];
      const int local_id = dh ? draft_ids_[at] : (int)at;
      const int d = tp_on() ? mtp_global_argmax(mx, local_id, dh) : local_id;
      drafts.push_back(d);
      if ((int)drafts.size() >= max_drafts) break;
      const double z = logit_scan::exp_sum(mtp_logits_host_.data(), nl, mx);
      // A vocab-sharded head has only a local softmax denominator; making this decision
      // per shard can desynchronize the next draft collective. Keep all TP ranks in lockstep.
      if (!tp_on() && 1.0 / z < opt.mtp_min_p) break;  // not confident: verify one draft only
      mtp_rows(&d, mtp_h_, 1, pos + 1 + k, true, mtp_h_);
    }
    collect_profile();
    // Emit rank-local draft IDs for the first 300 MTP steps. The GPU test harness compares these logs across tensor
    // shards, and one GPU's with ref_forward's (REF_MTP); keep the drafter itself free of cross-shard traffic.
    if (mtp_trace_on()) {
      static int mtp_debug_trace_steps = 0;
      if (mtp_debug_trace_steps < 300) {
        std::string ids;
        for (int id : drafts) {
          if (!ids.empty()) ids += ',';
          ids += std::to_string(id);
        }
        zlog::eprintf("MTP_DRAFT_IDS rank=%d step=%d ids=%s\n", opt.tp_rank, mtp_debug_trace_steps, ids.c_str());
      }
      ++mtp_debug_trace_steps;
    }
    return drafts;
  }
  // Main-model pass over [tok, drafts...] at positions pos, pos+1, ... Returns the logits of every row (row i
  // predicts the token after row i's token). The DeltaNet states after each draft-free prefix are kept so that
  // verify_done() can drop rejected drafts.
  // (a layer split, #161: the mirrored call runs this on every stage -- the rows of the stage before as forward
  //  takes them, this stage's rows saved for the next one; the last stage alone reads the head's rows)
  const std::vector<float>& verify(int tok, const std::vector<int>& drafts) {
    TP_MIRROR_ROWS(verify(tok, drafts), TpMirror::kSpecLogits, 1 + (int)drafts.size());
    const PartScope part(*this, kVerify);
    deferred_ = false;  // (engine_compact.h)
    if (dsp_) return dsp_verify(tok, drafts);
    const int T = 1 + (int)drafts.size();
    if (drafts.empty() || (int)drafts.size() > max_drafts()) throw std::runtime_error("verify: too many drafts");
    if (pos + T > ctx) throw std::runtime_error("context overflow");
    if (!pp_last()) pp_out_->assign((size_t)T * hp.hce(), 0.0f);  // (a stage before the last: its rows, not logits)
    if (has_mtp) flush_mtp_pending();
    std::vector<int> toks{tok};
    toks.insert(toks.end(), drafts.begin(), drafts.end());
    last_drafts_ = drafts;
    vrows_ = false;
    if (hp.hc && hp.ple_layer >= 0) hc_spec_save(tok);  // (before embed: it advances the token ids)
    else if (hp.qsa_own) qsa_spec_save();               // (the QSA 27B: its tails, engine_qwen.h)
    ring_guard(T);  // (Gemma: a snapshot's rings' window, see Engine::forward)
    if (pp_first()) embed(toks.data(), T, 16);
    else {  // (a layer split's later stage: the stage before's rows, as forward)
      pp_enter(toks.data(), 0, T, 16);
      if (has_ple()) ple_embed_tokens(toks.data(), T);
    }
    if (dfl_) dfl_window(pos, T);
    spec_ = !hp.gemma;  // (a layer split's stage without the drafter too)
    for (auto& L : layers_) run_layer(L, T, 16);
    fail_point();
    spec_ = false;
    pos += T;
    if (!pp_last()) {  // (an earlier stage: its rows to the next one, no head)
      pp_save(0, T, x_);
      if (pos > written_hi_) written_hi_ = pos;
      collect_profile();
      static const std::vector<float> none;
      return none;
    }
    head_rows(0, T, out_norm_, has_mtp ? hver_ : nullptr);
    if (!skip_logits_read())  // (engine_compact.h)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)n_logits() * T * 4, spec_logits_host_.data(),
                                   0, nullptr, nullptr));
    if (pos > written_hi_) written_hi_ = pos;
    collect_profile();
    return host_rows(spec_logits_host_);
  }
  // The first `accepted` drafts of the last verify() turned out right; the rest are dropped.
  void verify_done(int accepted) {
    TP_MIRROR(verify_done(accepted), TpMirror::kNone, 0);
    const PartScope part(*this, kSettle);
    if (dsp_) return dsp_verify_done(accepted);
    const size_t E4 = mtp_hw() * 4;  // (h rows: Flash Next hc * E)
    const cl_mem dfl_src = vrows_ ? dfl_vrows_ : nullptr;  // (a batched pass: the slot's own copy of its rows)
    vrows_ = false;
    const int nd = (int)last_drafts_.size();
    accepted = std::clamp(accepted, 0, nd);
    if (!gemma_mtp_)
      for (auto& L : layers_) {
        if (!hp.recurrent(L.il)) continue;
        if (hp.mamba2) {
          if (accepted < nd) mamba_replay(L, accepted + 1);
        } else if (accepted < nd) {
          // the states after token `accepted`: the same recurrence over the pass's first accepted + 1 tokens, from the
          // states before it (same kernel, same inputs: the values the pass computed there)
          const int C = hp.conv_dim(), nk = hp.ssm_nk, nv = hp.ssm_nv, rows = accepted + 1;
          // (ARC_GDN_SPEC_FUSE=1: the pass left the raw [alpha | beta] rows in L.abin and the history before it in
          //  L.conv_pre, so the replay makes the gates itself (-DFUSE_GATES) and the rebuild reads that history
          //  (-DCONV_SRC) instead of the copy back)
          const bool sf = gdn_spec_fuse_on();
          cl_kernel kr = sf && gdn_fuse_ ? k_gdn_recur_g_ : k_gdn_recur_;
          set_args(kr, 0, L.xin, C, L.abin, nk, nv, L.S, rows, o_, L.S_next);
          if (sf && gdn_fuse_) set_args(kr, 9, L.dt_bias, L.ssm_a);
          size_t g1 = (size_t)nv * hp.gdn_vd(), l1 = 64;  // (as layer_gdn's: a work-item a value of a head)
          run("gdn_recur", kr, 1, &g1, &l1);
          if (sf) {
            if (!k_conv_upd_src_) k_conv_upd_src_ = kernel("ops", "-DCONV_SRC", "conv_state_update");
            size_t g2 = ((size_t)C + 255) / 256 * 256, l2 = 256;
            set_args(k_conv_upd_src_, 0, L.qkvin, L.conv_state, C, rows, L.conv_pre);
            run("conv_state_update", k_conv_upd_src_, 1, &g2, &l2);
          } else {
            CL_CHECK(clEnqueueCopyBuffer(cl_.queue, L.conv_pre, L.conv_state, 0, 0, (size_t)3 * C * 4, 0, nullptr,
                                         nullptr));
            size_t g2 = ((size_t)C + 255) / 256 * 256, l2 = 256;
            set_args(k_conv_upd_, 0, L.qkvin, L.conv_state, C, rows);
            run("conv_state_update", k_conv_upd_, 1, &g2, &l2);
          }
        }
        std::swap(L.S, L.S_next);
      }
    if (hp.hc && hp.ple_layer >= 0 && accepted < nd) hc_rollback(accepted + 1);
    else if (hp.qsa_own && accepted < nd) qsa_rollback(accepted + 1);
    if (accepted < nd) pos -= nd - accepted;
    if (!has_mtp) {
      last_drafts_.clear();
      return;
    }
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hver_, hlast_, accepted * E4, 0, E4, 0, nullptr, nullptr));
    if (gemma_mtp_) {  // the drafter keeps no state of its own
      last_drafts_.clear();
      return;
    }
    if (dfl_) {  // DFlash: the context of the token and the accepted drafts (rows 0 .. accepted of the pass)
      dfl_commit(0, 0, accepted + 1, pos - accepted - 1, dfl_src);
      if (dfl_used_) dfl_ema_ = 0.75 * dfl_ema_ + 0.25 * accepted;
      if (dfl_used_ && dfl_probe_) {
        dfl_gap_ = dfl_ema_ >= dfl_min_acc() ? 8 : std::min(2 * dfl_gap_, 1 << 16);
        dfl_probe_ = false;
      }
      if (!mtp_block_) {
        last_drafts_.clear();
        return;
      }
    }
    // accepted draft i sits at position pos - accepted + i; its MTP row pairs it with the hidden state of the row before
    pend_toks_.assign(last_drafts_.begin(), last_drafts_.begin() + accepted);
    if (accepted) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hver_, hpend_, 0, 0, accepted * E4, 0, nullptr, nullptr));
    last_drafts_.clear();
  }
