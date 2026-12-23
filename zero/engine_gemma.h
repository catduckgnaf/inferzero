// What Gemma 4's layers have of their own. The shared layers run them (engine_qwen.h layer_float_attn, layer_ffn); here
// are its attention's description, the 26B's experts beside the dense FFN, and E2B / E4B's per-layer embeddings.
// A part of class Engine (zero/engine.h), included inside the class body: not a header of its own.

  // ---------------------------------------------------------------- Gemma 4 layers
  // the sliding layers: a window over a ring, a RoPE base and table of their own, an image's rows see each other; the
  // global ones: frequency factors, and E2B / E4B's prompt chunks on the int8 copy (g4_att8_)
  FloatAttnLayer gemma_attn(const Layer& L) const {
    FloatAttnLayer d;
    d.a = {hp.n_head, L.nkv, L.hd, L.cap, L.swa ? hp.n_swa : 0, kf16_, vf32_};
    d.prof = L.swa ? "attn_swa" : "attn_global";
    d.v_mode = L.has_v ? 1 : 0;
    d.rope_base = L.swa ? hp.rope_base_swa : hp.rope_base;
    d.rope_tab = L.swa ? 0 : 1;
    d.rope_ff = L.rope_ff;
    d.writes_kv = L.kv_src < 0;
    d.i8 = L.i8;
    d.i8_prompt = g4_att8_ && !L.swa && L.hd == 512;
    return d;
  }

  // 26B-A4B (llama.cpp gemma4), after the dense FFN's product in big_: big_ = rmsnorm(mlp) * post_ffw_norm_1 +
  // rmsnorm(experts(rmsnorm(x) * pre_ffw_norm_2)) * post_ffw_norm_2, the router on rmsnorm(x) * scale / sqrt(E)
  void gemma_experts(Layer& L, int T, int Mp) {
    const int E = hp.n_embd;
    float eps = hp.eps;
    int EE = E, MM = Mp, TT = T, r0 = 0, wh = 1, a32 = 1;
    size_t rgws[2] = {256, (size_t)Mp}, rlws[2] = {256, 1};
    set_args(k_rmsnorm_, 0, big_, r0, L.post_ffw1, EE, MM, TT, eps, aq_, asc_, absum_, gmlp_, wh, a32);
    run("rmsnorm_quant", k_rmsnorm_, 2, rgws, rlws);
    layer_moe(L, T, Mp);  // (the experts' sum into gmoe_)
    set_args(k_rmsnorm_, 0, gmoe_, r0, L.post_ffw2, EE, MM, TT, eps, aq_, asc_, absum_, big_, wh, a32);
    run("rmsnorm_quant", k_rmsnorm_, 2, rgws, rlws);
    cl_kernel k = kernel("ops", "", "dfl_add");
    set_args(k, 0, big_, gmlp_, EE);
    size_t gws[2] = {(size_t)E, (size_t)T};
    run("ffn_add", k, 2, gws, nullptr);
  }

  // E2B / E4B, the end of a layer: the FFN's output (big_) into x_, then the per-layer embedding block,
  // x_ += rmsnorm(proj(gelu(inp_gate(x_)) * ple[il])) * w, and the layer's output scale
  void gemma_ple_out(Layer& L, int T, int Mp) {
    const int E = hp.n_embd;
    const int a_p = act32_for(false);
    if (T <= 8) {
      add_norm_quant(L.ffn_out_norm, T, Mp, 1.0f, L.ffn_out_norm, false, a_p);
    } else {
      add_rmsnorm(L.ffn_out_norm, T, 1.0f);
      quant_rows(x_, E, Mp, T, a_p);
    }
    linear("gemm_ple_gate", L.ple_gate, Mp, ple_g_, hp.n_ple, 0, 0, a_p);
    {
      if (!k_ple_gate_) k_ple_gate_ = kernel("ops", "", "ple_gate_quant");
      int il = L.il, nl = hp.n_layer, MM = Mp, TT = T, a32 = a_p;
      set_args(k_ple_gate_, 0, ple_g_, ple_, il, nl, MM, TT, aq_, asc_, absum_, a32);
      size_t gws[2] = {16, (size_t)Mp}, lws[2] = {16, 1};
      run("ple", k_ple_gate_, 2, gws, lws);
    }
    linear("gemm_ple_proj", L.ple_proj, Mp, big_, E, 0, 0, a_p);
    post_norm_add(L.ple_post, T, Mp, L.out_scale, next_attn_norm(L), &attn_in_ready_);
  }
