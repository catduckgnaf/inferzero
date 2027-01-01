// Nanbeige4.3 (GGUF architecture nanbeige), part of the Engine class: the model described in Hparams, run by the shared
// layers (layer_attn, layer_ffn) with no code of its own. A dense transformer whose layers run more than once:
//  - block_count layers in the file (22), run num_loops times (2) one after the other: n_layer (44) layers for the
//    engine, layer il with the weights of layer il % loop_layers (Hparams::loop_layers, share_loop_weights: the same
//    GPU buffers) and K / V caches of its own;
//  - between two runs the residual stream is RMS-normed in place with the output norm's weights (Hparams::loop_norm,
//    unless skip_loop_final_norm);
//  - attention: q, k and v alone, no norms of q and k (Hparams::qk_norm), no output gate (gemm::AttnGate::None); RoPE
//    on consecutive pairs over the whole 128-dim head (rope_norm); a SwiGLU FFN.
// Its modes (ARC_FN_PRECISE) are rows of gemm/modes.h: by default its prompt products run in H8 where the GPU kind has
// it; 1 runs two int8 passes a product, without H8. In both, q and K are rotated
// per head before their int8 rounding (ARC_KV_V8R=2, engine_setup.h). Two slower forms, each alone or both, by
// switch only: ARC_NB_FLOAT=1 (or --attn-f32) the float attention on f16 K / V (layer_float_attn),
// ARC_NB_Q2=1 two int8 passes a product (zero/gemm/accuracy.h).
// llama.cpp's graph (src/models/nanbeige.cpp) and the model's modeling_nanbeige.py are the references;
// tools/ref_nanbeige.h follows them in f32 for the KL. From PR #250 (chaples55).

  void load_hparams_nanbeige() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    const int nl = I("block_count"), loops = I("num_loops", 1);
    if (nl <= 0 || nl > 4096 || loops <= 0 || (int64_t)nl * loops > 4096)
      throw std::runtime_error("invalid block_count / num_loops in the GGUF");
    hp.n_layer = nl * loops;
    if (loops > 1) hp.loop_layers = nl;
    hp.loop_norm = loops > 1 && f_.get_int(a + ".skip_loop_final_norm", 0) == 0;
    hp.n_embd = I("embedding_length");
    hp.n_ff = I("feed_forward_length");
    hp.n_head = I("attention.head_count");
    hp.n_head_kv = I("attention.head_count_kv");
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0)
      throw std::runtime_error("invalid model dimensions in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)  // (embed() reads n_embd values a row: a narrower one is read past)
      throw std::runtime_error("token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    hp.head_dim = I("attention.key_length", hp.n_embd / hp.n_head);
    hp.n_rot = I("rope.dimension_count", hp.head_dim);
    hp.full_attn_interval = 1;  // (recurrent() is false for every layer)
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-5);
    // (no default: the model's base is 1.2e8, llama.cpp's for a file without the key 10000, and either could be wrong)
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base", 0.0);
    if (!(hp.rope_base > 0)) throw std::runtime_error("missing hparam rope.freq_base");
    hp.rope_norm = true;
    hp.qk_norm = false;
    hp.attn_gate = gemm::AttnGate::None;
    // (a form of its own, as Qwen3 dense's: the int8 attention's switches do not apply)
    hp.float_attn = env01("ARC_NB_FLOAT") > 0 || !opt.attn_int8;
    kf16_ = hp.float_attn;
    opt.attn_int8 = true;
    if (!opt.dry && hp.float_attn && first_for_device("nanbeige-float"))
      LOG_INF("inferzero: Nanbeige4.3 with the float attention (f16 K / V: ARC_NB_FLOAT=1 or --attn-f32)\n");
    if (!opt.dry && env01("ARC_NB_Q2") > 0 && first_for_device("nanbeige-q2"))
      LOG_INF("inferzero: Nanbeige4.3 with two int8 passes a product (ARC_NB_Q2=1)\n");
    // (the sized prep and the int8 attention are checked at 128- and 256-dim heads, tests/test_fa.cpp)
    if ((hp.head_dim != 128 && hp.head_dim != 256) || hp.n_rot != hp.head_dim ||
        I("attention.value_length", hp.head_dim) != hp.head_dim || hp.n_embd % 256 || hp.n_ff % 256 ||
        hp.n_head % hp.n_head_kv || (hp.n_head * hp.head_dim) % 256)
      throw std::runtime_error("unsupported Nanbeige dimensions");
  }

  // Fewer launches a layer (docs/design-shared-gemm.md 3.7), the same values bit for bit; ARC_DENSE_FOLD=0: every
  // product on its own:
  //  - q, k and v as one stack of rows (q and k alone where v has another type), and gate and up (load_attn,
  //    load_weights). With H8, whose rotation and fused forms want them apart, the prompt's products read views of the
  //    stack (Layer::wqs, gus) and up to 8 rows run it whole: stored once;
  //  - up to 8 rows: the attention's merge also quantizes the row for the output product (attn_decode_rows).
  // One token 14 -> 10 launches a layer, a prompt chunk without H8 13 -> 10.
  // Spark-X2.6 too, whose file has q, k and v in one matrix: the gate a head joins them for up to 8 rows where it has
  // their type (Q8_0, Q6_K, half of Q5_K_M's layers), and the merge gates the row. One token 13 -> 11, or 10
  bool dense_fold() const { return (hp.arch == "nanbeige" || hp.arch == "spark2_5") && env01("ARC_DENSE_FOLD") != 0; }
  // the stack alone, for every product; else, with H8, the stack and its views (load_w_stack's parts)
  bool dense_stack() const { return dense_fold() && !h8_; }
  // a pass of up to 8 rows takes the stack `s` in place of its parts (not from host memory, whose GEMVs run in pieces
  // of one matrix, nor with ARC_OUTCH's column a matrix)
  bool takes_stack(const GpuWeight& s, int T) const {
    return s.raw && !s.host && T <= 8 && cur_T_ <= 8 && outch_ < 0;
  }

  // Layer L's weights from the layer S that ran them before (Hparams::loop_layers): the same GPU buffers, each with its
  // chosen kernels; L keeps its own number, caches and attention form (load_attn's caches: alloc_kv)
  static void share_loop_weights(Layer& L, const Layer& S) {
    for (GpuWeight Layer::* w : {&Layer::wq, &Layer::wk, &Layer::wv, &Layer::wg, &Layer::wo, &Layer::gate, &Layer::up,
                                 &Layer::down, &Layer::wqs, &Layer::gus}) {
      L.*w = S.*w;
      (L.*w).first = (S.*w).own();
    }
    for (cl_mem Layer::* v : {&Layer::attn_norm, &Layer::post_norm, &Layer::q_norm, &Layer::k_norm,
                              &Layer::attn_out_norm, &Layer::ffn_out_norm})
      L.*v = S.*v;
  }
  // after a layer that ends a run of the file's layers with another to come: the residual stream normed in place
  bool loop_ends(int il) const { return hp.loop_norm && (il + 1) % hp.loop_layers == 0 && il + 1 < hp.n_layer; }
  void loop_norm(int T) {
    tpo_rows();
    if (!k_loop_norm_) k_loop_norm_ = kernel("ops", "", "ink_rmsnorm");
    int E = hp.n_embd;
    float eps = hp.eps;
    set_args(k_loop_norm_, 0, x_, E, out_norm_, x_, E, eps);
    size_t g = (size_t)T * 256, l = 256;
    run("loop_norm", k_loop_norm_, 1, &g, &l);
  }
  cl_kernel k_loop_norm_ = nullptr;
