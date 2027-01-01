// Muse Glimmer 1.5 (GGUF architecture muse-glimmer), part of the Engine class: the model described in Hparams, run by
// the shared layers (layer_attn, layer_ffn) with no code of its own. A dense transformer:
//  - the embeddings RMS-normed without weights before the first layer (Hparams::embd_norm);
//  - attention: q, k, v and an output gate from the same normed rows, the gate a matrix of its own (AttnGate::Own, each
//    product with its own quant type); q and k RMS-normed per head; RoPE on consecutive pairs (rope_norm), only on the
//    sliding-window layers: those keep their keys in a ring (attn_layers: window, ring and RoPE; G2 / G4), the full
//    layers have no positions at all; 16 q heads a kv head, 128-dim heads;
//  - the attention's and the FFN's outputs RMS-normed at eps 1e-8 with their own weights before the residual add
//    (post_norms); a SwiGLU FFN;
//  - the head: output_norm, the output matrix, times logit_scale, a tanh softcap.
// llama.cpp's graph (src/models/muse-glimmer.cpp) is the reference; tools/ref_glimmer.h follows it in f32 for the KL.

  void load_hparams_glimmer() {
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
    hp.head_dim = I("attention.key_length");
    hp.n_rot = I("rope.dimension_count", hp.head_dim);  // (the file has none: the whole head turns)
    hp.full_attn_interval = 1;  // (recurrent() is false for every layer)
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-5);
    // (only the sliding layers turn, at llama.cpp's freq_base_swa: the file's freq_base when it has none)
    hp.rope_base = (float)f_.get_float(a + ".rope.freq_base_swa", f_.get_float(a + ".rope.freq_base", 500000.0));
    hp.rope_norm = true;
    hp.attn_gate = gemm::AttnGate::Own;
    hp.embd_norm = true;
    hp.post_norms = true;
    hp.post_eps = 1e-8f;  // (llama.cpp's post norms: a fixed eps, not the file's)
    hp.softcap = (float)f_.get_float(a + ".final_logit_softcapping", 0.0);
    hp.logit_scale = (float)f_.get_float(a + ".logit_scale", 1.0);
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0)
      throw std::runtime_error("invalid model dimensions in the GGUF");
    if (tok_embd_->dims[0] != (uint64_t)hp.n_embd)  // (embed() reads n_embd values a row: a narrower one is read past)
      throw std::runtime_error("token_embd.weight is not n_embd wide in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    // (each layer's window, ring and RoPE from the pattern: 1 a sliding layer, its keys in a ring of the window and a
    //  chunk (att_cap), with RoPE; 0 a full layer without RoPE)
    const int win = I("attention.sliding_window", 0);
    const auto* pat = f_.get_ints(a + ".attention.sliding_window_pattern");
    if (!pat || (int)pat->size() != hp.n_layer)
      throw std::runtime_error("missing or short sliding_window_pattern in the GGUF");
    hp.attn_layers.assign(hp.n_layer, gemm::AttnLayer{});
    for (int il = 0; il < hp.n_layer; ++il)
      if ((*pat)[il] != 0) hp.attn_layers[il] = gemm::AttnLayer{win, true, true};
      else hp.attn_layers[il].rope = false;
    const bool any_swa = std::any_of(pat->begin(), pat->end(), [](int64_t v) { return v != 0; });
    // (the sized prep and the int8 attention are checked at 128- and 256-dim heads, tests/test_fa.cpp)
    if ((hp.head_dim != 128 && hp.head_dim != 256) || hp.n_rot != hp.head_dim ||
        I("attention.value_length", hp.head_dim) != hp.head_dim || hp.n_embd % 256 || hp.n_ff % 256 ||
        hp.n_head % hp.n_head_kv || (hp.n_head * hp.head_dim) % 256 || (any_swa && win <= 0) ||
        !f_.find("blk.0.attn_gate.weight") || !f_.find("blk.0.post_attention_norm.weight") ||
        !f_.find("blk.0.post_ffw_norm.weight"))
      throw std::runtime_error("unsupported Muse Glimmer dimensions or tensors");
  }
