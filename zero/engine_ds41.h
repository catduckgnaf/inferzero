// DeepSeek-V4.1-Flash (deepseek41): hyperparameters, weights, state and the layer (docs/deepseek41-spec.md).
// A part of class Engine (zero/engine.h), included inside the class body: not a header of its own.
//
// What it reuses: the int8 GEMMs (matmul) for every projection, the MoE path of engine_moe.h for the routed and shared
// experts (expert streaming included) with the router in f32 (gemv_bf16 on the f32 FFN input in hco_), a
// sqrt(softplus) routing with the selection bias (moe.cl -DROUTE_DS) and clamped SwiGLU (-DSWI_CLAMP).
// New (zero/kernels/ops_ds41.cl): the hyper-connection mixes with Sinkhorn, collapse / expand of the 4 streams,
// Engram, the window + compressed-row attention with sinks, the compressor, the indexer and its top-k.
// First version: f32 caches and plain kernels, checked against tools/ref_forward; the server's snapshots (ds_save) and
// saved conversations (ds_save_state); over several GPUs since 2026-11-14 (the routed experts split, the rest whole:
// zero/mgpu/engine_tp_shard.h); not yet slots, drafters or images for this architecture.

  struct DsHp {
    int QL = 0, G = 0, OL = 0, W = 0, IH = 0, ID = 0, TOPK = 0, HC = 4, MIX = 24, iters = 20;
    int cand_src = -1, cand_k = 0, cand_bs = 1;
    int ngram = 0, hpn = 0, PD = 0, ncol = 0, pad_c = 0;
    float hc_eps = 1e-6f, clamp = 0.0f, wscale = 1.0f;
    double base0 = 1e4, base1 = 1.6e5, yfac = 1, yorig = 65536, bfast = 32, bslow = 1;
    std::vector<int> ratio, kv_src, ix_src, ple_layers;
    std::vector<int64_t> mult, offs, primes, tmap;
  } ds_;
  struct DsLayer {
    int rt = 0, kvs = -1, ixs = -1, eng = -1;  // compress ratio; its KV source and index source layers; Engram index
    bool kv_own = false, ix_own = false;
    GpuWeight q_a, q_b, kv, out_b, comp_kv, comp_gate, ix_k, ix_qb, ix_proj, eng_kv;
    std::vector<GpuWeight> out_a;  // (one per output group: rows g*OL .. of attn_output_a)
    cl_mem q_a_norm = nullptr, kv_norm = nullptr, sinks = nullptr, hc_fn[2] = {}, hc_base[2] = {}, hc_scale[2] = {},
           comp_norm = nullptr, ix_knorm = nullptr, eng_gate = nullptr, ebias = nullptr;
    cl_mem ring = nullptr;                         // window keys [W][D] (slot p % W)
    cl_mem cc = nullptr, ic = nullptr, pend = nullptr;  // KV source: compressed rows [cap][D], index keys [cap][ID],
    int cap = 0;                                   // the pending tokens' values / scores [rt - 1][2][D]
  };
  std::vector<DsLayer> dsl_;
  static constexpr int kDsPad = 8;  // (rope table rows before the chunk: the compressor's groups that started there)
  cl_mem ds_rt_[2] = {}, ds_mixA_ = nullptr, ds_mixF_ = nullptr, ds_qa_ = nullptr, ds_q_ = nullptr, ds_kv_ = nullptr,
         ds_cv_ = nullptr, ds_cg_ = nullptr, ds_lat_ = nullptr, ds_lat2_ = nullptr, ds_ik_ = nullptr, ds_iq_ = nullptr,
         ds_iw_ = nullptr, ds_sc_ = nullptr, ds_bsc_ = nullptr, ds_sel_ = nullptr, ds_nsel_ = nullptr,
         ds_bsel_ = nullptr, ds_nbsel_ = nullptr, ds_cand_ = nullptr, ds_att_ = nullptr, ds_oa_ = nullptr,
         ds_f_ = nullptr, ds_ekv_ = nullptr, ds_eng_[2] = {}, ds_kvh_ = nullptr;
  int ds_sc_q_ = 1, ds_nbmax_ = 1;  // (indexer scores: queries per pass; blocks of the candidate map)
  std::vector<int> ds_hist_;        // (the token ids before the current position, newest first, for the Engram hash)
  std::vector<float> ds_eng_host_;

  // K1's rest (QUEUE row "Faster weight decoding"; ARC_DS_LM, opt-in): prompts longer than a chunk go layer by layer
  // (forward_layer_major), so each matrix and each streamed expert is read once per segment instead of once per
  // 1,024-token chunk. ARC_DS_LM=1: segments of 4,096 tokens; =N: N tokens (a multiple of the chunk); unset or 0:
  // chunk by chunk as before. What a chunk carries from one layer to the next has a copy per chunk of the segment
  // (DsChunkBufs): the RoPE tables and Engram rows (ds_prepare, at the chunk's position), the FFN site's mix (the next
  // layer's attention input and the head read it), the indexer's selection (the layers that share an index source) and
  // the candidate map. Within a layer the chunks run in order, so the window rings, the compressor's pending rows and
  // the compressed caches see the same writes as chunk by chunk: the logits stay the same bit for bit.
  // Its memory: the segment's residual streams (hc_n x n_embd floats a row, 4 x 5,120: ~400 MB at 4,096 + one chunk on the real
  // model) and the per-chunk copies, counted in ctx_buf_bytes.
  static int ds_lm_env() {
    static const int v = getenv("ARC_DS_LM") ? atoi(getenv("ARC_DS_LM")) : 0;
    return v;
  }
  bool ds_lm_on() const { return hp.ds41 && ds_lm_env() > 0; }
  int ds_lm_seg() const { return ds_lm_env() == 1 ? 4096 : std::max(ds_lm_env(), 1); }
  struct DsChunkBufs {
    cl_mem rt[2] = {}, eng[2] = {}, mixF = nullptr, sel = nullptr, nsel = nullptr, cand = nullptr;
  };
  std::vector<DsChunkBufs> ds_cb_;  // (ARC_DS_LM: one set a chunk view of the segment; [0] the buffers of before)
  int ds_cb_cur_ = 0;
  size_t ds_chunk_bytes(size_t nb) const {  // (one set of DsChunkBufs, nb: blocks of the candidate map)
    const size_t M = max_chunk;
    return 2 * (M + kDsPad) * (hp.n_rot / 2) * 8 + ds_.ple_layers.size() * M * ds_.ncol * ds_.PD * 4 +
           M * ds_.MIX * 4 + M * std::max(1, ds_.TOPK) * 4 + M * 4 + (M * nb + 3) / 4 * 4;
  }
  DsChunkBufs ds_cb_now() const {
    DsChunkBufs b;
    b.rt[0] = ds_rt_[0], b.rt[1] = ds_rt_[1], b.eng[0] = ds_eng_[0], b.eng[1] = ds_eng_[1];
    b.mixF = ds_mixF_, b.sel = ds_sel_, b.nsel = ds_nsel_, b.cand = ds_cand_;
    return b;
  }
  void ds_use_chunk(int c) {
    if (ds_cb_.empty() || c == ds_cb_cur_) return;
    const DsChunkBufs& b = ds_cb_.at(c);
    ds_rt_[0] = b.rt[0], ds_rt_[1] = b.rt[1], ds_eng_[0] = b.eng[0], ds_eng_[1] = b.eng[1];
    ds_mixF_ = b.mixF, ds_sel_ = b.sel, ds_nsel_ = b.nsel, ds_cand_ = b.cand;
    ds_cb_cur_ = c;
  }
  // after a pass: the last chunk's FFN mix where the head and logits_at() read it, the buffers of before back
  void ds_lm_end(int last, int Mp) {
    if (ds_cb_.empty()) return;
    if (last > 0 && Mp > 0)
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, ds_cb_.at(last).mixF, ds_cb_[0].mixF, 0, 0, (size_t)Mp * ds_.MIX * 4, 0,
                                   nullptr, nullptr));
    ds_use_chunk(0);
  }

  // the clamped SwiGLU's define (empty for every other model)
  std::string ds_swi_defs() const { return hp.ds41 && ds_.clamp > 0 ? " -DSWI_CLAMP=" + flt_def(ds_.clamp) : std::string(); }
  static std::string flt_def(float v) {
    char b[48];
    snprintf(b, sizeof b, "%.9gf", v);
    std::string s = b;
    if (s.find_first_of(".e") == std::string::npos) s.insert(s.size() - 1, ".0");
    return s;
  }

  void load_hparams_ds41() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      const int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    auto Fl = [&](const std::string& k, double def) { return f_.get_float(a + "." + k, def); };
    auto ints = [&](const std::string& k) {
      const std::vector<int64_t>* v = f_.get_ints(a + "." + k);
      if (!v) throw std::runtime_error("missing hparam " + k);
      return *v;
    };
    if (!f_.table_missing.empty()) throw std::runtime_error(f_.table_missing);  // (before anything is loaded)
    hp.ds41 = hp.moe = hp.moe_std = true;
    hp.full_attn_interval = 1;  // (no recurrent layers)
    hp.n_layer = I("block_count");
    hp.n_embd = I("embedding_length");
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    hp.head_dim = I("attention.key_length");
    hp.n_rot = I("rope.dimension_count");
    hp.eps = (float)Fl("attention.layer_norm_rms_epsilon", 1e-20);
    hp.rope_base = (float)Fl("rope.freq_base", 1e4);
    hp.hc_n = I("hyper_connection.count");
    hp.n_expert = I("expert_count");
    hp.n_expert_used = I("expert_used_count");
    hp.n_ff_exp = I("expert_feed_forward_length");
    hp.n_ff_shexp = hp.n_ff_exp * I("expert_shared_count", 1);
    hp.n_ff_exp_pad = padded_k(hp.n_ff_exp);
    DsHp& d = ds_;
    d.QL = I("attention.q_lora_rank");
    d.G = I("attention.output_group_count");
    d.OL = I("attention.output_lora_rank");
    d.W = I("attention.sliding_window");
    d.IH = I("attention.indexer.head_count");
    d.ID = I("attention.indexer.key_length");
    d.TOPK = I("attention.indexer.top_k");
    d.HC = hp.hc_n;
    d.MIX = (2 + d.HC) * d.HC;
    d.iters = I("hyper_connection.sinkhorn_iterations", 20);
    d.hc_eps = (float)Fl("hyper_connection.epsilon", 1e-6);
    d.wscale = (float)Fl("expert_weights_scale", 1.0);
    d.base0 = Fl("rope.freq_base", 1e4);
    d.base1 = Fl("attention.compress_rope_freq_base", 1.6e5);
    d.yfac = Fl("rope.scaling.factor", 1);
    d.yorig = I("rope.scaling.original_context_length", 65536);
    d.bfast = Fl("rope.scaling.yarn_beta_fast", 32);
    d.bslow = Fl("rope.scaling.yarn_beta_slow", 1);
    const auto cr = ints("attention.compress_ratios");
    if ((int)cr.size() < hp.n_layer) throw std::runtime_error("deepseek41: compress_ratios shorter than block_count");
    for (int il = 0; il < hp.n_layer; ++il) d.ratio.push_back((int)cr[il]);  // (the trailing entries: the drafter's layers)
    for (int64_t v : ints("attention.kv_source_layers")) d.kv_src.push_back((int)v);
    for (int64_t v : ints("attention.indexer.source_layers")) d.ix_src.push_back((int)v);
    d.cand_src = (int)f_.get_int(a + ".attention.indexer.candidate_source_layer", -1);
    d.cand_k = I("attention.indexer.candidate_top_k_blocks", 0);
    d.cand_bs = I("attention.indexer.candidate_block_size", 1);
    for (int64_t v : ints("ple.layers")) d.ple_layers.push_back((int)v);
    d.ngram = I("ple.ngram_size");
    d.hpn = I("ple.heads_per_ngram");
    d.PD = I("embedding_length_per_layer_input");
    d.ncol = (d.ngram - 1) * d.hpn;
    d.mult = ints("ple.layer_multipliers");
    d.offs = ints("ple.head_offsets");
    d.primes = ints("ple.head_vocab_sizes");
    d.tmap = ints("engram.token_map");
    const int pad_id = I("engram.pad_token_id", 2);
    d.pad_c = pad_id < (int)d.tmap.size() ? (int)d.tmap[pad_id] : 0;
    if (const auto* ce = f_.get_floats(a + ".swiglu_clamp_exp")) {
      d.clamp = ce->empty() ? 0.0f : (float)(*ce)[0];
      for (double v : *ce)
        if ((float)v != d.clamp) throw std::runtime_error("deepseek41: per-layer SwiGLU clamps that differ");
    }
    if (const auto* cs = f_.get_floats(a + ".swiglu_clamp_shexp"))
      for (double v : *cs)
        if ((float)v != d.clamp) throw std::runtime_error("deepseek41: a shared-expert SwiGLU clamp unlike the experts'");
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[0] != (uint64_t)hp.n_embd) throw std::runtime_error("deepseek41: bad token_embd");
    hp.n_vocab = (int)tok_embd_->dims[1];
    // (the kernels' assumptions: ops_ds41.cl ds_attn holds 512-wide heads in 16 lanes, ds_mix 4 streams, the GEMMs K % 256)
    if (hp.head_dim != 512 || hp.n_head_kv != 1 || hp.n_rot != 64 || d.HC != 4 || hp.n_embd % 256 || d.QL % 256 ||
        hp.n_head % d.G || (hp.n_head / d.G * hp.head_dim) % 256 || (d.G * d.OL) % 256 || d.OL % 16 || d.ID != 128 ||
        d.IH % 16 || d.IH * d.ID % 256 || d.TOPK > 2048 || d.cand_k > 2048 || d.cand_bs < 1 || hp.n_expert % 16 ||
        hp.n_expert_used > 16 || hp.n_ff_exp % 256 || d.W < 1 || (d.ncol * d.PD) % 256 || d.ngram > 8 ||
        (int)d.mult.size() < d.ngram * (int)d.ple_layers.size() || (int)d.offs.size() < d.ncol * (int)d.ple_layers.size() ||
        (int)d.primes.size() < d.ncol * (int)d.ple_layers.size() || d.ple_layers.size() > 2)
      throw std::runtime_error("unsupported DeepSeek-V4.1 dimensions");
    // per layer: KV source and index source (the most recent at or before it), Engram
    dsl_.assign(hp.n_layer, {});
    auto has = [](const std::vector<int>& v, int il) { return std::find(v.begin(), v.end(), il) != v.end(); };
    for (int il = 0; il < hp.n_layer; ++il) {
      DsLayer& L = dsl_[il];
      L.rt = d.ratio[il];
      if (L.rt < 0 || L.rt > 2) throw std::runtime_error("deepseek41: compress ratio " + std::to_string(L.rt));
      L.kv_own = L.rt > 0 && has(d.kv_src, il);
      L.ix_own = L.rt > 0 && has(d.ix_src, il);
      if (L.rt)
        for (int s : d.kv_src) if (s <= il) L.kvs = s;
      if (L.rt)
        for (int s : d.ix_src) if (s <= il) L.ixs = s;
      if (L.rt && (L.kvs < 0 || L.ixs < 0 || d.ratio[L.kvs] != L.rt || dsl_[L.ixs].kvs != L.kvs))
        throw std::runtime_error("deepseek41: layer " + std::to_string(il) + " without its KV / index source");
      for (size_t e = 0; e < d.ple_layers.size(); ++e)
        if (d.ple_layers[e] == il) L.eng = (int)e;
    }
    if (d.cand_k > 0 && (d.cand_src < 0 || d.cand_src >= hp.n_layer || !dsl_[d.cand_src].ix_own))
      throw std::runtime_error("deepseek41: the candidate source layer is not an index layer");
    // (multi-GPU: the routed experts split over the GPUs, the rest whole on each, zero/mgpu/engine_tp_shard.h tp_setup)
    if (opt.slots > 1 || opt.mtp || !opt.dflash.empty())
      throw std::runtime_error("DeepSeek-V4.1: slots and drafters are not supported yet");
  }

  void load_weights_ds41() {
    layers_.resize(hp.n_layer);
    const DsHp& d = ds_;
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head, GK = H / d.G * D;
    for (int il = 0; il < hp.n_layer; ++il) {
      Layer& L = layers_[il];
      DsLayer& S = dsl_[il];
      L.il = il;
      const std::string p = "blk." + std::to_string(il) + ".";
      L.attn_norm = load_vec(p + "attn_norm.weight", E);
      L.post_norm = load_vec(p + "ffn_norm.weight", E);
      S.q_a = load_w(p + "attn_q_a.weight");
      S.q_a_norm = load_vec(p + "attn_q_a_norm.weight", d.QL);
      S.q_b = load_w(p + "attn_q_b.weight");
      S.kv = load_w(p + "attn_kv.weight");
      S.kv_norm = load_vec(p + "attn_kv_a_norm.weight", D);
      S.sinks = load_vec(p + "attn_sinks.weight", H);
      expect(S.q_a, d.QL, E, p + "attn_q_a.weight");
      expect(S.q_b, H * D, d.QL, p + "attn_q_b.weight");
      expect(S.kv, D, E, p + "attn_kv.weight");
      {  // the grouped output LoRA: one matrix per group of its rows
        const GgufTensor& t = f_.get(p + "attn_output_a.weight");
        if (t.nelements() != (uint64_t)GK * d.G * d.OL || t.dims[0] != (uint64_t)GK)
          throw std::runtime_error("unexpected tensor shape: " + t.name);
        const size_t rb = t.nbytes / ((size_t)d.G * d.OL);
        for (int g = 0; g < d.G; ++g) {
          const uint8_t* src = t.data + (size_t)g * d.OL * rb;
          if (t.type == GGML_F32 || t.type == GGML_F16 || t.type == GGML_BF16) {
            const HostRows q8 = host_rows(matrix_bytes(GGML_Q8_0, d.OL, GK), [&] {
              std::vector<float> v((size_t)d.OL * GK);
              dequant_row(t.type, src, (int)v.size(), v.data());
              return quantize_rows_q8_0(v.data(), d.OL, GK);
            });
            S.out_a.push_back(make_weight(GGML_Q8_0, q8.data(), q8.size(), d.OL, GK));
          } else {
            S.out_a.push_back(make_weight(t.type, src, (size_t)d.OL * rb, d.OL, GK));
          }
        }
      }
      S.out_b = load_w(p + "attn_output_b.weight");
      expect(S.out_b, E, d.G * d.OL, p + "attn_output_b.weight");
      for (int b = 0; b < 2; ++b) {
        const std::string q = p + (b ? "hc_ffn" : "hc_attn");
        S.hc_fn[b] = load_vec(q + "_fn.weight", d.MIX * d.HC * E);
        S.hc_base[b] = load_vec(q + "_base.weight", d.MIX);
        S.hc_scale[b] = load_vec(q + "_scale.weight", 3);
      }
      S.ebias = load_vec(p + "exp_probs_b.bias", hp.n_expert);
      if (S.kv_own) {
        S.comp_kv = load_w(p + "attn_compressor_kv.weight");
        expect(S.comp_kv, D, E, p + "attn_compressor_kv.weight");
        if (S.rt > 1) {
          S.comp_gate = load_w(p + "attn_compressor_gate.weight");
          expect(S.comp_gate, D, E, p + "attn_compressor_gate.weight");
        }
        S.comp_norm = load_vec(p + "attn_compressor_norm.weight", D);
        S.ix_k = load_w(p + "indexer.attn_k.weight");
        expect(S.ix_k, d.ID, D, p + "indexer.attn_k.weight");
        S.ix_knorm = load_vec(p + "indexer.k_norm.weight", d.ID);
        S.cap = ctx / S.rt + 2;
        S.cc = buf((size_t)S.cap * ds_key_bytes());
        S.ic = buf((size_t)S.cap * d.ID * ds_kvb());
        S.pend = buf(ds_pend_bytes(S));
      }
      if (S.ix_own) {
        S.ix_qb = load_w(p + "indexer.attn_q_b.weight");
        expect(S.ix_qb, d.IH * d.ID, d.QL, p + "indexer.attn_q_b.weight");
        S.ix_proj = load_w(p + "indexer.proj.weight");
        expect(S.ix_proj, d.IH, E, p + "indexer.proj.weight");
      }
      if (S.eng >= 0) {
        S.eng_kv = load_w(p + "engram_kv.weight");
        expect(S.eng_kv, (d.HC + 1) * E, d.ncol * d.PD, p + "engram_kv.weight");
        S.eng_gate = load_vec(p + "engram_gate.weight", d.HC * E);
      }
      S.ring = buf((size_t)d.W * ds_key_bytes());
      load_moe(L, p);
      clFinish(cl_.queue);
    }
    ple_table_ = &f_.get(GgufFile::kTable);
    if (!f_.table_path().empty() && !opt.dry) LOG_INF("Engram table: %s\n", f_.table_path().c_str());
    if (!f_.table_doubt.empty() && !opt.dry) LOG_WRN("%s\n", f_.table_doubt.c_str());
    plat::mapped_rows_at_random(ple_table_->data, ple_table_->nbytes);
    if ((int)ple_table_->dims[0] != d.PD) throw std::runtime_error("unexpected Engram table shape");
    for (size_t e = 0; e < d.ple_layers.size(); ++e)
      for (int c = 0; c < d.ncol; ++c)
        if (d.primes[e * d.ncol + c] < 2 || d.offs[e * d.ncol + c] < 0 ||
            (uint64_t)(d.offs[e * d.ncol + c] + d.primes[e * d.ncol + c]) > ple_table_->dims[1])
          throw std::runtime_error("Engram hash columns past the table");
  }

  // GPU bytes of a c-token context, by the same formulas as the allocations (ctx_bytes / ctx_buf_bytes, --ctx auto):
  // the KV-source layers' compressed rows and index keys (load_weights_ds41: cap = c / rt + 2 rows of D and ID
  // values), and the indexer's score buffers (alloc_ds41: rows = c / min_rt + 64). The window rings, pending rows and
  // the chunk's buffers do not grow with c. (Before 2026-11-14 the Qwen formula counted 40 layers x 1,032 bytes per
  // position, 10.1 GiB at 262K against ~1.0 GiB, and the Qwen apart_ buffer, which DeepSeek does not have.)
  size_t ds_ctx_cache_bytes(int c) const {
    size_t n = 0;
    for (const DsLayer& S : dsl_)
      if (S.kv_own) n += (size_t)(c / S.rt + 2) * (ds_key_bytes() + (size_t)ds_.ID * ds_kvb());
    return n;
  }
  size_t ds_ctx_buf_bytes(int c) const {
    const size_t M = max_chunk;
    int min_rt = 2;
    for (const DsLayer& L : dsl_) if (L.rt) min_rt = std::min(min_rt, L.rt);
    const size_t rows = (size_t)c / min_rt + 64;
    const size_t q = std::max<size_t>(1, std::min<size_t>(M, ((size_t)64 << 20) / rows));
    const size_t nb = (rows + ds_.cand_bs - 1) / ds_.cand_bs;
    size_t n = q * rows * 4 + q * nb * 4 + (M * nb + 3) / 4 * 4;  // ds_sc_, ds_bsc_, ds_cand_
    if (ds_lm_on()) {  // (ARC_DS_LM: the segment's residual streams and a set of DsChunkBufs a further chunk view)
      const size_t seg = lm_seg_for(c), views = (seg + M) / M;
      n += (seg + M) * hp.hce() * 4 + (views - 1) * ds_chunk_bytes(nb);
    }
    return n;
  }

  void alloc_ds41() {
    const DsHp& d = ds_;
    const size_t M = max_chunk;
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head;
    if (!hco_) hco_ = buf(M * E * 4);
    for (int i = 0; i < 2; ++i) ds_rt_[i] = buf((M + kDsPad) * (hp.n_rot / 2) * 8);
    ds_mixA_ = buf(M * d.MIX * 4);
    const float one[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    ds_first_ = buf(sizeof one, one);
    ds_mixF_ = buf(M * d.MIX * 4);
    ds_qa_ = buf(M * d.QL * 4);
    ds_q_ = buf(M * H * D * 4);
    ds_kv_ = buf(M * D * 4);
    ds_kvh_ = buf(M * ds_key_bytes());  // (the chunk's keys as the caches hold them)
    ds_cv_ = buf(M * D * 4);
    ds_cg_ = buf(M * D * 4);
    ds_lat_ = buf((M + 16) * D * 4);
    ds_lat2_ = buf((M + 16) * D * 4);
    ds_ik_ = buf((M + 16) * d.ID * 4);
    ds_iq_ = buf(M * d.IH * d.ID * 4);
    ds_iw_ = buf(M * d.IH * 4);
    // (indexer scores: queries per pass so that a pass's scores stay within 64M floats)
    int min_rt = 2;
    for (const DsLayer& L : dsl_) if (L.rt) min_rt = std::min(min_rt, L.rt);
    const size_t rows = (size_t)ctx / min_rt + 64;
    ds_sc_q_ = (int)std::max<size_t>(1, std::min<size_t>(M, ((size_t)64 << 20) / rows));
    ds_sc_ = buf((size_t)ds_sc_q_ * rows * 4);
    ds_nbmax_ = (int)((rows + d.cand_bs - 1) / d.cand_bs);
    ds_bsc_ = buf((size_t)ds_sc_q_ * ds_nbmax_ * 4);
    ds_sel_ = buf(M * std::max(1, d.TOPK) * 4);
    ds_nsel_ = buf(M * 4);
    ds_bsel_ = buf(M * std::max(1, d.cand_k) * 4);
    ds_nbsel_ = buf(M * 4);
    ds_cand_ = buf((M * ds_nbmax_ + 3) / 4 * 4);
    ds_att_ = buf(M * H * D * 4);
    ds_oa_ = buf(M * d.G * d.OL * 4);
    ds_f_ = buf(M * E * 4);
    ds_ekv_ = buf(M * (d.HC + 1) * E * 4);
    for (size_t e = 0; e < d.ple_layers.size(); ++e) ds_eng_[e] = buf(M * d.ncol * d.PD * 4);
    ds_eng_host_.resize(M * d.ncol * d.PD);
    ds_cb_.clear();
    ds_cb_cur_ = 0;
    if (ds_lm_on() && lm_prompts()) {  // (ARC_DS_LM: as many sets as alloc_buffers makes chunk views of x_all_)
      const size_t views = ((size_t)lm_seg_for(ctx) + M) / M;
      ds_cb_.push_back(ds_cb_now());
      for (size_t v = 1; v < views; ++v) {
        DsChunkBufs b;
        for (int i = 0; i < 2; ++i) b.rt[i] = buf((M + kDsPad) * (hp.n_rot / 2) * 8);
        for (size_t e = 0; e < d.ple_layers.size(); ++e) b.eng[e] = buf(M * d.ncol * d.PD * 4);
        b.mixF = buf(M * d.MIX * 4);
        b.sel = buf(M * std::max(1, d.TOPK) * 4);
        b.nsel = buf(M * 4);
        b.cand = buf((M * ds_nbmax_ + 3) / 4 * 4);
        ds_cb_.push_back(b);
      }
    }
  }

  // Per chunk (from embed): the RoPE tables of positions pos - kDsPad .. pos + T - 1 (window layers plain, compressed
  // layers with YaRN's frequency interpolation), and the Engram rows of the chunk's tokens.
  void ds_prepare(const int* tokens, int T) {
    const DsHp& d = ds_;
    const int R = hp.n_rot, n = T + kDsPad;
    for (int ty = 0; ty < 2; ++ty) {
      const double theta = ty ? d.base1 : d.base0;
      std::vector<double> f(R / 2);
      for (int i = 0; i < R / 2; ++i) f[i] = std::pow(theta, -2.0 * i / R);
      if (ty) {
        auto cd = [&](double r) { return R * std::log(d.yorig / (2 * 3.14159265358979323846 * r)) / (2 * std::log(theta)); };
        const double lo = std::max(std::floor(cd(d.bfast)), 0.0), hi = std::min(std::ceil(cd(d.bslow)), (double)R - 1);
        for (int i = 0; i < R / 2; ++i) {
          const double ramp = std::clamp((i - lo) / std::max(hi - lo, 1e-3), 0.0, 1.0);
          f[i] = f[i] / d.yfac * ramp + f[i] * (1 - ramp);
        }
      }
      std::vector<float> tab((size_t)n * R);
      for (int r = 0; r < n; ++r) {
        const double p = (double)pos - kDsPad + r;
        for (int i = 0; i < R / 2; ++i) {
          tab[(size_t)r * R + 2 * i] = (float)std::cos(p * f[i]);
          tab[(size_t)r * R + 2 * i + 1] = (float)std::sin(p * f[i]);
        }
      }
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ds_rt_[ty], CL_TRUE, 0, tab.size() * 4, tab.data(), 0, nullptr, nullptr));
    }
    // Engram: per token, its compressed id and those of the ngram - 1 before it (missing or out of range: the pad id)
    const int ng = d.ngram, nc = d.ncol, PD = d.PD;
    const size_t prb = ple_table_->nbytes / ple_table_->dims[1];
    std::vector<const uint8_t*> a((size_t)T * nc);  // (the rows, asked for in one list before they are read)
    for (size_t e = 0; e < d.ple_layers.size(); ++e) {
      for (int t = 0; t < T; ++t) {
        uint64_t tk[8];
        // (as llama.cpp's engram_hash, the DeepSeek reference: once a shift is blocked, by the sequence start or a dead
        //  token (outside the map, or mapped below 0), every longer one is the pad too. The same rows as before on any
        //  text without a dead token inside it; audit 2026-11-18)
        bool blocked = false;
        for (int k = 0; k < ng; ++k) {
          const int j = t - k;
          const int id = j >= 0 ? tokens[j] : (-j - 1 < (int)ds_hist_.size() ? ds_hist_[-j - 1] : -1);
          const bool dead = id < 0 || id >= (int)d.tmap.size() || d.tmap[id] < 0;
          blocked = blocked || dead;
          tk[k] = (uint64_t)(blocked ? d.pad_c : d.tmap[id]);
        }
        uint64_t r = tk[0] * (uint64_t)d.mult[e * ng];
        for (int o = 1; o < ng; ++o) {
          r ^= tk[o] * (uint64_t)d.mult[e * ng + o];
          for (int h = 0; h < d.hpn; ++h) {
            const int col = (o - 1) * d.hpn + h;
            const uint64_t row = r % (uint64_t)d.primes[e * nc + col] + (uint64_t)d.offs[e * nc + col];
            a[(size_t)t * nc + col] = ple_table_->data + row * prb;
          }
        }
      }
      plat::prefetch_rows(a, prb);
#pragma omp parallel for if (T > 16)
      for (int t = 0; t < T; ++t)
        for (int c = 0; c < nc; ++c)
          dequant_row(ple_table_->type, a[(size_t)t * nc + c], PD, &ds_eng_host_[((size_t)t * nc + c) * PD]);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ds_eng_[e], CL_TRUE, 0, (size_t)T * nc * PD * 4, ds_eng_host_.data(), 0,
                                    nullptr, nullptr));
    }
    // the history after the chunk (newest first)
    std::vector<int> h;
    for (int k = 0; k < ng - 1; ++k) {
      const int j = T - 1 - k;
      h.push_back(j >= 0 ? tokens[j] : (-j - 1 < (int)ds_hist_.size() ? ds_hist_[-j - 1] : -1));
    }
    ds_hist_ = h;
  }

  // A snapshot of what a step leaves besides the position-indexed compressed rows and index keys (rows below
  // pos / ratio stay as they are until a later pass at those positions writes them again, which the server's dropping
  // of later snapshots on a restore covers, as for a KV cache): every layer's window ring, every KV source's pending
  // compressor rows, the Engram token history.
  void ds_save(std::vector<std::vector<uint8_t>>& v, std::vector<int>& h) {
    clFinish(cl_.queue);
    v.clear();
    for (DsLayer& L : dsl_) {
      v.push_back(read_buf(L.ring, (size_t)ds_.W * ds_key_bytes()));
      if (L.kv_own) v.push_back(read_buf(L.pend, ds_pend_bytes(L)));
    }
    h = ds_hist_;
  }
  void ds_load(const std::vector<std::vector<uint8_t>>& v, const std::vector<int>& h) {
    size_t k = 0;
    for (DsLayer& L : dsl_) {
      write_buf(L.ring, v.at(k++));
      if (L.kv_own) write_buf(L.pend, v.at(k++));
    }
    ds_hist_ = h;
  }
  // The key caches in f16 (the window ring and the chunk's keys, the compressed rows, the index keys: half the
  // memory, ~325 MB at 128K of context on the real model; its reference simulates fp8 / fp4 there); ARC_DS_KV32=1: f32
  static bool ds_kv32() {
    static const bool v = getenv("ARC_DS_KV32") && atoi(getenv("ARC_DS_KV32")) != 0;
    return v;
  }
  static int ds_kvb() { return ds_kv32() ? 4 : 2; }
  // ARC_DS_KV8=1: the attention's key rows (the window rings, the chunk's keys, the compressed rows) in int8 with a
  // scale per 128 values, 528 bytes a row for 1,024; the indexer's keys stay f16. The shared float attention alone
  // reads them, so with ARC_FA_SETS=2 only. Off: not measured
  bool ds_kv8() const {
    static const bool on = getenv("ARC_DS_KV8") && atoi(getenv("ARC_DS_KV8")) != 0;
    if (!on) return false;
    const gemm::FloatAttn a{hp.n_head, hp.n_head_kv, hp.head_dim, ds_.W, ds_.W, true};
    const bool ok = !ds_kv32() && !ds_attn1() && fa_sets_env() == 2 && hp.head_dim == 512 &&
                    float_sets_ok(a, 1) && float_sets_ok(a, 16);
    static std::atomic<bool> said{false};
    if (!ok && !said.exchange(true))
      LOG_WRN("ARC_DS_KV8=1 needs ARC_FA_SETS=2 and heads of 512: the key rows stay as they were\n");
    return ok;
  }
  size_t ds_key_bytes() const { return gemm::float_set_row_bytes(hp.head_dim, !ds_kv32(), ds_kv8()); }  // (a key row)
  static bool ds_attn1() {
    static const bool v = getenv("ARC_DS_ATTN1") && atoi(getenv("ARC_DS_ATTN1")) != 0;
    return v;
  }
  static std::string ds_kv_defs() { return ds_kv32() ? std::string() : std::string(" -DDS_KVH"); }
  size_t ds_pend_bytes(const DsLayer& L) const { return (size_t)2 * hp.head_dim * 4 * std::max(1, L.rt - 1); }

  // A saved conversation (save_state / load_state, format version 3): header [magic, 3, layers, embd, vocab, the
  // model's DeepSeek shape (window, KV sources' ratios), pos, the Engram history], the snapshots [count, then per
  // snapshot: pos, its history], the host snapshot's [pos, history]; then the device ranges (every layer's ring, every
  // KV source's compressed rows and index keys below the highest saved position, its pending rows), then the
  // snapshots' and the host snapshot's copies (ds_save's vectors, in order).
  int ds_shape_code() const {  // (unsigned arithmetic: it wraps on 40 layers; stored as its 32 bits)
    uint32_t c = (uint32_t)ds_.W * 31u + (uint32_t)ds_.ID;
    for (const DsLayer& L : dsl_) c = c * 7u + (L.kv_own ? 3u + (uint32_t)L.rt : 0u);
    // (f16 caches: another code, so a file saved with f32 caches does not load into them; f32: as before 2026-11-12)
    return (int)(ds_kv8() ? c * 5u + 3u : ds_kvb() == 4 ? c : c * 5u + 2u);
  }
  int ds_saved_hi() const {
    int hi = pos;
    for (const Snap& s : snaps_) hi = std::max(hi, s.pos);
    return std::max(hi, hsnap_.pos);
  }
  std::vector<Seg> ds_segs(int hi) {
    std::vector<Seg> v;
    for (DsLayer& L : dsl_) {
      v.push_back({L.ring, 0, (size_t)ds_.W * ds_key_bytes()});
      if (!L.kv_own) continue;
      const size_t n = (size_t)(hi / L.rt);
      v.push_back({L.cc, 0, n * ds_key_bytes()});
      v.push_back({L.ic, 0, n * ds_.ID * ds_kvb()});
      v.push_back({L.pend, 0, ds_pend_bytes(L)});
    }
    return v;
  }
  std::vector<int32_t> ds_header(bool host_snapshot) const {
    std::vector<int32_t> h = {kStateMagic, 3, hp.n_layer, hp.n_embd, hp.n_vocab, ds_shape_code(), pos,
                              (int)ds_hist_.size()};
    h.insert(h.end(), ds_hist_.begin(), ds_hist_.end());
    h.push_back((int)snaps_.size());
    for (const Snap& s : snaps_) {
      h.push_back(s.pos);
      h.push_back(s.pos >= 0 ? (int)s.dsh.size() : 0);
      if (s.pos >= 0) h.insert(h.end(), s.dsh.begin(), s.dsh.end());
    }
    const bool hs = host_snapshot && hsnap_.pos >= 0;
    h.push_back(hs ? hsnap_.pos : -1);
    h.push_back(hs ? (int)hsnap_.dsh.size() : 0);
    if (hs) h.insert(h.end(), hsnap_.dsh.begin(), hsnap_.dsh.end());
    return h;
  }
  size_t ds_saved_size() {
    size_t n = ds_header(true).size() * 4;
    for (const Seg& s : ds_segs(ds_saved_hi())) n += s.n;
    for (const Snap& s : snaps_)
      if (s.pos >= 0)
        for (const auto& v : s.ds) n += v.size();
    if (hsnap_.pos >= 0)
      for (const auto& v : hsnap_.ds) n += v.size();
    return n;
  }
  bool ds_save_state(const Sink& out, bool host_snapshot) {
    clFinish(cl_.queue);
    const std::vector<int32_t> h = ds_header(host_snapshot);
    const int hi = std::max({pos, host_snapshot ? hsnap_.pos : -1, [&] { int m = -1; for (const Snap& s : snaps_) m = std::max(m, s.pos); return m; }()});
    bool ok = out(h.data(), h.size() * 4) && segs_out(ds_segs(hi), out);
    for (const Snap& s : snaps_)
      if (s.pos >= 0)
        for (const auto& v : s.ds) ok = ok && out(v.data(), v.size());
    if (host_snapshot && hsnap_.pos >= 0)
      for (const auto& v : hsnap_.ds) ok = ok && out(v.data(), v.size());
    return ok;
  }
  // (reset() and the snapshot drops have run: load_state)
  bool ds_load_state(FILE* f) {
    auto fail = [&] {
      reset();
      for (int i = 0; i < (int)snaps_.size(); ++i) drop_snapshot(i);
      drop_host_snapshot();
      return false;
    };
    const int nh = ds_.ngram - 1;
    auto hist = [&](std::vector<int>& hv) {  // (a history: its count, then the ids; -1 = none)
      int32_t c = -1;
      if (!get(f, &c, 4) || c < 0 || c > nh) return false;
      hv.assign(c, -1);
      if (c && !get(f, hv.data(), (size_t)c * 4)) return false;
      for (int id : hv)
        if (id < -1 || id >= hp.n_vocab) return false;
      return true;
    };
    int32_t h[7];
    if (!get(f, h, sizeof h) || h[0] != kStateMagic || h[1] != 3 || h[2] != hp.n_layer || h[3] != hp.n_embd ||
        h[4] != hp.n_vocab || h[5] != ds_shape_code() || h[6] < 0 || h[6] > ctx)
      return false;
    std::vector<int> hcur;
    if (!hist(hcur)) return false;
    int32_t ns = 0;
    if (!get(f, &ns, 4) || ns < 0 || ns > 8) return false;
    snaps_.assign(ns, Snap());
    int hi = h[6];
    for (Snap& s : snaps_) {
      int32_t sp = -1;
      if (!get(f, &sp, 4) || sp < -1 || sp > ctx) return fail();
      if (!hist(s.dsh)) return fail();
      s.pos = sp;
      hi = std::max(hi, sp);
    }
    int32_t hpos = -1;
    if (!get(f, &hpos, 4) || hpos < -1 || hpos > ctx) return fail();
    std::vector<int> hh;
    if (!hist(hh)) return fail();
    hi = std::max(hi, (int)hpos);
    if (!segs_in(ds_segs(hi), f)) return fail();
    // the snapshots' copies: sizes as ds_save makes them on this model
    std::vector<size_t> sizes;
    for (const DsLayer& L : dsl_) {
      sizes.push_back((size_t)ds_.W * ds_key_bytes());
      if (L.kv_own) sizes.push_back(ds_pend_bytes(L));
    }
    auto copies = [&](std::vector<std::vector<uint8_t>>& v) {
      v.clear();
      for (size_t n : sizes) {
        v.emplace_back(n);
        if (!get(f, v.back().data(), n)) return false;
      }
      return true;
    };
    for (Snap& s : snaps_)
      if (s.pos >= 0 && !copies(s.ds)) return fail();
    if (hpos >= 0) {
      if (!copies(hsnap_.ds)) return fail();
      hsnap_.dsh = hh;
      hsnap_.pos = hpos;
    }
    ds_hist_ = hcur;
    pos = h[6];
    return true;
  }

  StreamMix ds_late_;  // (a site's mix left to its ds_expand: up to 8 rows)
  // (two kernels, 16 work-groups a token: ops_ds41.cl ds_mix_part / ds_mix_fin. Up to 8 rows make the mix where it is
  //  first read, in the streams' write after the site)
  void ds_mix(cl_mem fn, cl_mem base, cl_mem scale, int T, cl_mem out) {
    ds_late_ = {};
    int hcd = hp.hce(), it = ds_.iters, TT = T;
    float eps = hp.eps, he = ds_.hc_eps;
    if (!ds_mixp_) ds_mixp_ = buf((size_t)max_chunk * 16 * (ds_.MIX + 1) * 4);
    // (ARC_DS_MIXF=1: a prompt chunk's 24 products a row through the shared f32 strategy, on XMX where the kind has it
    //  (ARC_F32_XMX), then the norm and the weights in one launch: the sums in another order, KL-checked; off)
    static const bool mixf = getenv("ARC_DS_MIXF") && atoi(getenv("ARC_DS_MIXF")) != 0;
    if (mixf && T > 8) {
      gemm::F32In a;
      a.in = x_, a.ld_in = a.K = hcd, a.w = fn, a.wtype = GGML_F32, a.N = ds_.MIX, a.C = ds_mixp_, a.ldc = ds_.MIX;
      a.T = T, a.Mp = T, a.tiles_from = INT_MAX;
      linear_f32("ds_mix", a);
      cl_kernel k = kernel("ops", stream_w_defs(), "stream_mix");
      set_args(k, 0, x_, hcd, ds_mixp_, base, scale, eps, he, it, out);
      size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
      run("ds_mix", k, 2, gws, lws);
      return;
    }
    cl_kernel k1 = kernel("ops", "", "ds_mix_part");
    set_args(k1, 0, x_, hcd, fn, ds_mixp_);
    size_t g1[2] = {256 * 16, (size_t)T}, l1[2] = {256, 1};
    run("ds_mix", k1, 2, g1, l1);
    if (T <= 8) {
      ds_late_.part = ds_mixp_, ds_late_.base = base, ds_late_.scale = scale, ds_late_.ns = 16, ds_late_.iters = it;
      ds_late_.ep = he;
      return;
    }
    cl_kernel k2 = kernel("ops", stream_w_defs(), "ds_mix_fin");
    set_args(k2, 0, ds_mixp_, hcd, TT, base, scale, eps, he, it, out);
    size_t g2 = (size_t)(T + 63) / 64 * 64, l2 = 64;
    run("ds_mix", k2, 1, &g2, &l2);
  }
  cl_mem ds_mixp_ = nullptr;  // (ds_mix_part's sums: [max_chunk][16][25])
  cl_mem ds_apart_ = nullptr;  // (ds_attn_split's partials: [8 rows][heads][8][D + 2])
  // collapse + norm of rows r0 .. r0 + n - 1 (mix rows alike): f32 into hco_, quantized into aq_ (Mp rows)
  cl_mem ds_first_ = nullptr;  // (layer 0's attention reads stream 0 alone: one row of weights 1, 0, 0, 0)
  void ds_collapse(cl_mem mix, int first, cl_mem normw, int r0, int n, int Mp) {
    stream_read_rows("ds_collapse", first ? ds_first_ : mix, first ? 0 : ds_.MIX, normw, r0, n, Mp, hco_);
  }
  void ds_expand(cl_mem f, cl_mem mix, int T) {
    stream_write_rows("ds_expand", f, mix, ds_.MIX, T, ds_late_.part ? &ds_late_ : nullptr);
    ds_late_ = {};
  }
  // (drow0: the first destination row: a cache's next rows without a view per position; to_kv: dst is a key cache,
  //  f16 or f32 as ds_kv_defs says; key_row: the attention's, ds_kv8 too)
  void ds_norm_rope(cl_mem src, cl_mem dst, int K, int nrows, cl_mem w, int ty, int rpp, int pmul, int poff, float sign,
                    int drow0 = 0, bool to_kv = false, bool key_row = false) {
    if (nrows <= 0) return;
    // (audit 2026-11-12 #6: the kernel holds a row in float v[32] per lane, 16 lanes, in pairs: K / 16 values a lane,
    //  at most 32 and even. Callers pass 512 and 128, both checked at load; this keeps a new caller from overflowing)
    if (K <= 0 || K > 512 || K % 32) throw std::logic_error("ds_norm_rope: rows of " + std::to_string(K) + " (must be <= 512, a multiple of 32)");
    const std::string dst_kv = key_row && ds_kv8() ? " -DDS_DST_I8" : " -DDS_DST_KV";
    cl_kernel k = kernel("ops", to_kv ? ds_kv_defs() + dst_kv : std::string(), "ds_norm_rope");
    int d0 = drow0, KK = K, un = w ? 1 : src == dst && !to_kv ? 2 : 0, R = hp.n_rot, rp = rpp, pm = pmul, po = poff;
    float eps = hp.eps, sg = sign;
    set_args(k, 0, src, dst, d0, KK, w ? w : src, un, eps, ds_rt_[ty], R, rp, pm, po, sg);
    size_t gws[2] = {16, (size_t)nrows}, lws[2] = {16, 1};
    run("ds_rope", k, 2, gws, lws);
  }
  // a matmul over n rows of aq_ (n may differ from the chunk's: the compressed rows)
  void ds_matmul_rows(const char* name, const GpuWeight& w, int n, cl_mem C, int ldc) {
    const int saved = cur_T_;
    cur_T_ = n;
    linear(name, w, (n + 15) / 16 * 16, C, ldc, 0, 0, true);
    cur_T_ = saved;
  }

  void ds_layer(Layer& L0, int T, int Mp) {
    DsLayer& L = dsl_[L0.il];
    const DsHp& d = ds_;
    const int E = hp.n_embd, D = hp.head_dim, H = hp.n_head, il = L0.il, ty = L.rt ? 1 : 0;
    // Engram before the block
    if (L.eng >= 0) {
      quant_rows(ds_eng_[L.eng], d.ncol * d.PD, Mp, T, 1);
      linear("ds_engram_kv", L.eng_kv, Mp, ds_ekv_, (d.HC + 1) * E, 0, 0, true);
      cl_kernel k = kernel("ops", "", "ds_engram");
      float eps = hp.eps;
      int EE = E;
      set_args(k, 0, x_, ds_ekv_, L.eng_gate, EE, eps);
      size_t gws[2] = {256, (size_t)T * d.HC}, lws[2] = {256, 1};
      run("ds_engram", k, 2, gws, lws);
    }
    // attention site
    ds_mix(L.hc_fn[0], L.hc_base[0], L.hc_scale[0], T, ds_mixA_);
    ds_collapse(ds_mixF_, il == 0 ? 1 : 0, L0.attn_norm, 0, T, Mp);
    linear("ds_q_a", L.q_a, Mp, ds_qa_, d.QL, 0, 0, true);
    linear("ds_kv", L.kv, Mp, ds_kv_, D, 0, 0, true);
    if (L.kv_own) {
      linear("ds_comp_kv", L.comp_kv, Mp, ds_cv_, D, 0, 0, true);
      if (L.rt > 1) linear("ds_comp_gate", L.comp_gate, Mp, ds_cg_, D, 0, 0, true);
    }
    if (L.ix_own) linear("ds_ix_proj", L.ix_proj, Mp, ds_iw_, d.IH, 0, 0, true);
    rmsnorm_quant(ds_qa_, 0, L.q_a_norm, d.QL, Mp, T, 1);
    linear("ds_q_b", L.q_b, Mp, ds_q_, H * D, 0, 0, true);
    if (L.ix_own) linear("ds_ix_q_b", L.ix_qb, Mp, ds_iq_, d.IH * d.ID, 0, 0, true);
    // (to_slot: one token's key into its window slot now. The key it replaces is W positions back, out of the window)
    const bool to_slot = T == 1 && !ds_attn1();
    {
      cl_kernel k = kernel("ops", ds_kv_defs() + (ds_kv8() ? " -DDS_DST_I8" : " -DDS_DST_KV") + " -DDS_ROPE_QK",
                           "ds_rope_qk");
      int d0 = to_slot ? pos % d.W : 0, KK = D, R = hp.n_rot, po = kDsPad, nk = T, HH = H;
      float eps = hp.eps;
      set_args(k, 0, ds_kv_, to_slot ? L.ring : ds_kvh_, d0, KK, L.kv_norm, eps, ds_rt_[ty], R, po, nk, ds_q_, HH);
      size_t gws[2] = {16, (size_t)T * (H + 1)}, lws[2] = {16, 1};
      run("ds_rope", k, 2, gws, lws);
    }
    // the compressor: the groups completed in this chunk become compressed rows n0 .. n1 - 1 of this layer's caches
    if (L.kv_own) {
      const int rt = L.rt, n0 = pos / rt, n1 = (pos + T) / rt, nn = n1 - n0;
      if (n1 > L.cap) throw std::runtime_error("deepseek41: compressed cache full");
      if (nn > 0) {
        {
          cl_kernel k = kernel("ops", "", "ds_compress");
          int DD = D, r = rt, p0 = pos, a = n0;
          set_args(k, 0, ds_cv_, ds_cg_, L.pend, DD, r, p0, a, ds_lat_);
          size_t gws[2] = {(size_t)D, (size_t)nn};
          run("ds_compress", k, 2, gws, nullptr);
        }
        // normed latent (f32 into ds_lat2_, int8 for the index key's GEMM)
        {
          const int Mn = (nn + 15) / 16 * 16, saved = cur_T_;
          cur_T_ = nn;
          float eps = hp.eps;
          int r0 = 0, K = D, MM = Mn, NN = nn, wh = 1, a32 = 1;
          set_args(k_rmsnorm_, 0, ds_lat_, r0, L.comp_norm, K, MM, NN, eps, aq_, asc_, absum_, ds_lat2_, wh, a32);
          size_t gws[2] = {256, (size_t)Mn}, lws[2] = {256, 1};
          run("rmsnorm_quant", k_rmsnorm_, 2, gws, lws);
          cur_T_ = saved;
        }
        ds_matmul_rows("ds_ix_k", L.ix_k, nn, ds_ik_, d.ID);
        const int po = n0 * rt - pos + kDsPad;
        ds_norm_rope(ds_ik_, L.ic, d.ID, nn, L.ix_knorm, 1, 1, rt, po, 1.0f, n0, true);
        ds_norm_rope(ds_lat2_, L.cc, D, nn, nullptr, 1, 1, rt, po, 1.0f, n0, true, true);
      }
      if (rt > 1 && (pos + T) % rt) {  // the tokens of the group not complete yet
        cl_kernel k = kernel("ops", "", "ds_pend_store");
        int DD = D, r = rt, p0 = pos, b = n1;
        set_args(k, 0, ds_cv_, ds_cg_, L.pend, DD, r, p0, b);
        size_t gws[2] = {(size_t)D, (size_t)((pos + T) % rt)};
        run("ds_pend", k, 2, gws, nullptr);
      }
    }
    // the indexer: per query, the top-k of the visible compressed rows of its KV source
    if (L.ix_own && !kv_only_) {
      const DsLayer& K = dsl_[L.kvs];
      const int rt = L.rt, nrows = (pos + T) / rt, ld = (nrows + 63) / 64 * 64;
      const bool is_cand = il == d.cand_src && d.cand_k > 0;
      const bool use_cand = !is_cand && d.cand_src >= 0 && il > d.cand_src && d.cand_k > 0 && L.kvs == dsl_[d.cand_src].kvs;
      ds_norm_rope(ds_iq_, ds_iq_, d.ID, T * d.IH, nullptr, ty, d.IH, 1, kDsPad, 1.0f);
      if (is_cand) zero_k(ds_cand_, ((size_t)T * ds_nbmax_ + 3) / 4 * 4, "DS4.1 candidates: fill");  // (a kernel: no wait)
      for (int q0 = 0; q0 < T; q0 += ds_sc_q_) {
        const int Tq = std::min(ds_sc_q_, T - q0);
        if (nrows > 0) {
          // (ds_ix_scores16: a lane per row, the key read once for all heads; ARC_DS_IX1=1: one work-item per score)
          static const bool ix1 = getenv("ARC_DS_IX1") && atoi(getenv("ARC_DS_IX1")) != 0;
          const bool ix16 = !ix1 && d.IH <= 32 && d.ID % 16 == 0;
          cl_kernel k = ix16 ? kernel("ops", ds_kv_defs() + " -DDS_IH=" + std::to_string(d.IH), "ds_ix_scores16")
                             : kernel("ops", ds_kv_defs(), "ds_ix_scores");
          int ih = d.IH, id = d.ID, nr = nrows, p0 = pos, r = rt, tq = q0, l2 = ld, uc = use_cand ? 1 : 0,
              nb = ds_nbmax_, bs = d.cand_bs;
          set_args(k, 0, ds_iq_, ds_iw_, K.ic, ih, id, nr, p0, r, tq, ds_sc_, l2, ds_cand_, uc, nb, bs);
          size_t gws[2] = {(size_t)ld, (size_t)Tq}, lws[2] = {64, 1};
          run(ix16 ? "ds_ix_scores16" : "ds_ix_scores", k, 2, gws, lws);
        }
        auto topk = [&](cl_mem sc, int ldsc, int kk, int bs_div, cl_mem sel, cl_mem nsel, int ldsel) {
          cl_kernel k = kernel("ops", "", "ds_topk");
          int l2 = ldsc, n = 0, k2 = kk, p0 = pos, r = rt, tq = q0, pq = 1, bd = bs_div, ls = ldsel;
          set_args(k, 0, sc, l2, n, k2, p0, r, tq, pq, bd, sel, nsel, ls);
          size_t gws[2] = {256, (size_t)Tq}, lws[2] = {256, 1};
          run("ds_topk", k, 2, gws, lws);
        };
        if (is_cand && nrows > 0) {
          {
            cl_kernel k = kernel("ops", "", "ds_block_max");
            int l2 = ld, p0 = pos, r = rt, tq = q0, bs = d.cand_bs, nb = ds_nbmax_;
            set_args(k, 0, ds_sc_, l2, p0, r, tq, bs, ds_bsc_, nb);
            size_t gws[2] = {(size_t)ds_nbmax_, (size_t)Tq};
            run("ds_block_max", k, 2, gws, nullptr);
          }
          topk(ds_bsc_, ds_nbmax_, d.cand_k, d.cand_bs, ds_bsel_, ds_nbsel_, d.cand_k);
          {
            cl_kernel k = kernel("ops", "", "ds_cand_map");
            int ls = d.cand_k, tq = q0, nb = ds_nbmax_;
            set_args(k, 0, ds_bsel_, ds_nbsel_, ls, tq, ds_cand_, nb);
            size_t gws[2] = {(size_t)d.cand_k, (size_t)Tq};
            run("ds_cand_map", k, 2, gws, nullptr);
          }
        }
        if (nrows > 0) topk(ds_sc_, ld, d.TOPK, 0, ds_sel_, ds_nsel_, d.TOPK);
        else zero_k(ds_nsel_, (size_t)T * 4);  // (a kernel: no wait)
      }
    }
    // attention over the window and the selected compressed rows
    // (1-8 rows: the keys of each (row, head) split over 8 sub-groups, combined after: ds_attn_split / ds_attn_comb;
    //  ARC_DS_ATTN1=1: ds_attn, one sub-group per (row, head), for every pass; prompt chunks: float_sets)
    const bool attn1 = ds_attn1();
    constexpr int kRows = 8, S = 8;  // (rows of the split path, splits per (row, head))
    // (heads per work-group: the 64 heads share one KV head, so a work-group of several heads of a row keeps its key
    //  reads on one Xe core; ARC_DS_ATTN_HPW=n, default 16; the same arithmetic per head at any n)
    static const int hpw0 = getenv("ARC_DS_ATTN_HPW") ? atoi(getenv("ARC_DS_ATTN_HPW")) : 16;
    int hpw = std::clamp(hpw0, 1, 32);  // (at most 512 work-items)
    while (H % hpw) --hpw;
    const DsLayer* Kv = L.rt ? &dsl_[L.kvs] : nullptr;
    FloatSets fs;
    fs.a = {H, hp.n_head_kv, D, d.W, d.W, ds_kvb() == 2};
    fs.keys = {d.W + (L.rt ? d.TOPK : 0), ds_kv8()};
    fs.rows = ds_kvh_, fs.rows_from = to_slot ? pos + 1 : pos, fs.ring = L.ring, fs.more = Kv ? Kv->cc : nullptr;
    if (kv_only_) {  // (a prompt chunk's last layer: its keys into the window, the compressed rows are written)
      if (!to_slot) float_ring_store(fs, pos, T);
      return;
    }
    if (!attn1 && float_sets_ok(fs.a, T)) {  // (ARC_FA_SETS: the shared float attention)
      fs.q = ds_q_;
      fs.sel = ds_sel_, fs.nsel = ds_nsel_, fs.ldsel = std::max(1, d.TOPK), fs.sinks = L.sinks;
      fs.tab = ds_rt_[ty], fs.nrot = hp.n_rot, fs.toff = kDsPad, fs.groups = d.G;
      float_sets(fs, T, Mp, pos, ds_att_);
    } else if (T <= kRows && !attn1) {
      if (!ds_apart_) ds_apart_ = buf((size_t)kRows * H * S * (D + 2) * 4);
      const DsLayer* K = L.rt ? &dsl_[L.kvs] : nullptr;
      {
        cl_kernel k = kernel("ops", ds_kv_defs(), "ds_attn_split");
        int W = d.W, us = L.rt ? 1 : 0, ls = std::max(1, d.TOPK), p0 = pos, HH = H, SS = S, pn = fs.rows_from;
        set_args(k, 0, ds_q_, ds_kvh_, L.ring, W, K ? K->cc : L.ring, ds_sel_, ds_nsel_, us, ls, L.sinks, p0, pn, HH,
                 SS, ds_apart_);
        size_t gws[3] = {(size_t)16 * H, (size_t)T, (size_t)S}, lws[3] = {(size_t)16 * hpw, 1, 1};
        run("ds_attn", k, 3, gws, lws);
      }
      {
        cl_kernel k = kernel("ops", ds_kv_defs(), "ds_attn_comb");
        int SS = S, R = hp.n_rot, po = kDsPad, HH = H, hpg = H / d.G, MM = Mp;
        set_args(k, 0, ds_apart_, SS, ds_rt_[ty], R, po, HH, hpg, MM, ds_att_);
        size_t gws[2] = {(size_t)16 * H, (size_t)T}, lws[2] = {16, 1};
        run("ds_attn", k, 2, gws, lws);
      }
    } else {
      cl_kernel k = kernel("ops", ds_kv_defs(), "ds_attn");
      const DsLayer* K = L.rt ? &dsl_[L.kvs] : nullptr;
      int W = d.W, us = L.rt ? 1 : 0, ls = std::max(1, d.TOPK), R = hp.n_rot, po = kDsPad, p0 = pos, HH = H,
          hpg = H / d.G, MM = Mp;
      set_args(k, 0, ds_q_, ds_kvh_, L.ring, W, K ? K->cc : L.ring, ds_sel_, ds_nsel_, us, ls, L.sinks, ds_rt_[ty], R, po,
               p0, HH, hpg, MM, ds_att_);
      size_t gws[2] = {(size_t)16 * H, (size_t)T}, lws[2] = {(size_t)16 * hpw, 1};
      run("ds_attn", k, 2, gws, lws);
    }
    if (!to_slot) float_ring_store(fs, pos, T);
    // grouped output LoRA, then the output projection
    {
      const int GK = H / d.G * D;
      // (the groups' int8 rows side by side in the activation buffers, aq_max_k covers all heads; not where a second
      //  copy of the rows follows them there: two int8 passes, H8's float rows)
      const bool one = !q2mm_ && h8f_defs_.empty() && GK % 256 == 0;
      if (one) {
        cl_kernel k = kernel("ops", "", "quant_groups");
        int F = GK, MM = Mp, TT = T;
        set_args(k, 0, ds_att_, F, MM, TT, aq_, asc_, absum_);
        size_t gws[3] = {256, (size_t)Mp, (size_t)d.G}, lws[3] = {256, 1, 1};
        run("quant", k, 3, gws, lws);
      }
      struct Rows {
        Engine& e;
        cl_mem a, s, b;
        ~Rows() { e.aq_ = a, e.asc_ = s, e.absum_ = b, e.h8_last_K_ = -1; }
      };
      for (int g = 0; g < d.G; ++g) {
        const Rows back{*this, aq_, asc_, absum_};
        const size_t at = (size_t)g * Mp * GK;
        if (one) aq_ = from(aq_, at), asc_ = from(asc_, at / 32 * 4), absum_ = from(absum_, at / 16 * 2);
        else quant_rows(from(ds_att_, at * 4), GK, Mp, T, 1);
        h8_last_K_ = -1;
        linear("ds_out_a", L.out_a[g], Mp, ds_oa_, d.G * d.OL, g * d.OL, 0, true);
      }
      quant_rows(ds_oa_, d.G * d.OL, Mp, T, 1);
      linear("ds_out_b", L.out_b, Mp, ds_f_, E, 0, 0, true);
    }
    ds_expand(ds_f_, ds_mixA_, T);
    if (dbg_rows) dbg_row(T - 1);
    // FFN site: its mixes from the post-attention streams, its input collapsed with the attention site's pre
    ds_mix(L.hc_fn[1], L.hc_base[1], L.hc_scale[1], T, ds_mixF_);
    ds_collapse(ds_mixA_, 0, L0.post_norm, 0, T, Mp);
    layer_moe(L0, T, Mp);
    ds_expand(hco_, ds_mixF_, T);
    if (dbg_rows) dbg_row(T - 1);
  }
