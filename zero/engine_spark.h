// Spark-X2.6 (GGUF architecture spark2_5), part of the Engine class: the model described in Hparams, run by the shared
// layers (layer_attn, layer_ffn) with no code of its own. A dense transformer:
//  - attention: q, k and v in one matrix (attn_qkv, its rows q | k | v), as projected (no norms of q and k); 4 q heads
//    a kv head, 256-dim heads;
//  - three layers with a sliding window of 512 keys, kept in a ring, to one full layer (sliding_window_pattern). RoPE
//    on NEOX's halves (Hparams::rope_halves): the whole head at base 10,000 in the window layers, the first 64 dims at
//    base 5,000,000 in the full ones (gemm::AttnLayer::rope_base / n_rot);
//  - one sigmoid gate a head on the attention's output (gemm::AttnGate::Head, attn_gate's 16 rows);
//  - an FFN gated through the exact gelu (erf, Hparams::gelu_erf); the embeddings are the output head.
// The model's own modeling_spark.py is the reference; tools/ref_spark.h follows it in f32 for the KL.

  void load_hparams_spark() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    hp.n_layer = I("block_count");
    if (hp.n_layer <= 0 || hp.n_layer > 4096) throw std::runtime_error("invalid block_count in the GGUF");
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
    hp.head_dim = I("attention.key_length");
    hp.n_rot = I("rope.dimension_count", hp.head_dim / 4);
    hp.full_attn_interval = 1;  // (recurrent() is false for every layer)
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base", 5e6);
    hp.rope_halves = true;
    hp.qk_norm = false;
    hp.attn_gate = gemm::AttnGate::Head;
    hp.geglu = true;
    hp.gelu_erf = true;
    // (each layer's window and RoPE from the pattern: 1 a sliding layer, 0 a full one)
    const int win = I("attention.sliding_window", 0), rot_swa = I("rope.dimension_count_swa", hp.head_dim);
    const float base_swa = (float)f_.get_float(a + ".rope.freq_base_swa", 1e4);
    const auto* pat = f_.get_ints(a + ".attention.sliding_window_pattern");
    if (!pat || (int)pat->size() != hp.n_layer)
      throw std::runtime_error("missing or short sliding_window_pattern in the GGUF");
    hp.attn_layers.assign(hp.n_layer, gemm::AttnLayer{});
    for (int il = 0; il < hp.n_layer; ++il)
      if ((*pat)[il] != 0) hp.attn_layers[il] = gemm::AttnLayer{win, true, true, base_swa, rot_swa};
    const bool any_swa = std::any_of(pat->begin(), pat->end(), [](int64_t v) { return v != 0; });
    // (attn_prep -DROPE_HALVES: the pairs' lanes are n_rot / 32 apart, so n_rot is 32 times a power of two)
    auto rot_ok = [&](int n) { return n >= 32 && n <= hp.head_dim && (n & (n - 1)) == 0; };
    const GgufTensor *qkv = f_.find("blk.0.attn_qkv.weight"), *gate = f_.find("blk.0.attn_gate.weight");
    if (hp.head_dim != 256 || !rot_ok(hp.n_rot) || !rot_ok(rot_swa) ||
        I("attention.value_length", hp.head_dim) != hp.head_dim || hp.n_embd % 256 || hp.n_ff % 256 ||
        hp.n_head % hp.n_head_kv || hp.n_head % 16 || (any_swa && win <= 0) || !qkv || qkv->dims.size() != 2 ||
        (int64_t)qkv->dims[1] != (int64_t)(hp.n_head + 2 * hp.n_head_kv) * hp.head_dim || !gate ||
        gate->dims.size() != 2 || (int64_t)gate->dims[1] != hp.n_head)
      throw std::runtime_error("unsupported Spark-X dimensions or tensors");
  }
