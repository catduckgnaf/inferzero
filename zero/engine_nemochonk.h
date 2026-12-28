// NemoChonk (Mistral 5 Nano; GGUF architecture nemochonk), part of the Engine class: the model described in Hparams,
// run by the shared layers with no code of its own:
//  - three residual streams, read and written through small matrices (hc_lin: zero/engine_streams.h);
//  - recurrent layers: the DeltaNet with three updates a token (gdn_steps), values of 64 dims a head, its gate before
//    its norm (gdn_gate_first);
//  - attention layers: 16 q heads of 256 dims on one kv head, no positions, no q / k norms, no gate (AttnGate::None);
//    past indexer.top_k keys the trained sparse attention, one key a position (qsa_ln);
//  - the FFN by layer (ffn_kind): none, dense or experts, all with the squared ReLU (ffn_relu2); the experts without a
//    gate matrix, in a latent space (n_embd_exp), the shared expert beside them.
// llama.cpp's graph (src/models/nemochonk.cpp) is the reference; tools/ref_nemochonk.h follows it in f32 for the KL.

  void load_hparams_nemochonk() {
    const std::string a = hp.arch;
    auto I = [&](const std::string& k, int64_t def = -1) {
      int64_t v = f_.get_int(a + "." + k, def);
      if (v < 0) throw std::runtime_error("missing hparam " + k);
      return (int)v;
    };
    // (a key with a value a layer, or one for all)
    auto per_layer = [&](const std::string& k, int il) {
      const auto* v = f_.get_ints(a + "." + k);
      return v ? il < (int)v->size() ? (int)(*v)[il] : 0 : (int)f_.get_int(a + "." + k, 0);
    };
    const int blocks = I("block_count"), nextn = (int)f_.get_int(a + ".nextn_predict_layers", 0);
    if (blocks <= 0 || blocks > 4096 || nextn < 0 || nextn >= blocks)
      throw std::runtime_error("invalid block_count / nextn_predict_layers in the GGUF");
    hp.n_layer = blocks - nextn;
    hp.n_embd = I("embedding_length");
    hp.eps = (float)f_.get_float(a + ".attention.layer_norm_rms_epsilon", 1e-5);
    // the streams
    hp.hc_lin = true;
    hp.draft_chats = 1;  // (#283: B60 + 4x B50, one conversation 43 tok/s drafted, 29 plain; two to six 36-41, 47-51)
    hp.hc_n = I("hyper_connection.count");
    // (its drafter's unsure drafts cost more than they give: 0.9 against 0.5, a B60 and four B50s, 3 drafts a step,
    //  code 62.7 -> 65.6 tok/s and prose 50.6 -> 51.9, 2026-12-28)
    hp.mtp_min_p = 0.9f;
    // the layers
    hp.rec_layers.assign(blocks, 0);
    hp.ffn_kind.assign(blocks, 0);
    int first_att = -1;
    for (int il = 0; il < blocks; ++il) {
      const int nkv = per_layer("attention.head_count_kv", il), fe = per_layer("expert_feed_forward_length", il),
                ff = per_layer("feed_forward_length", il), nu = per_layer("expert_used_count", il);
      hp.rec_layers[il] = nkv == 0;
      if (nkv > 0 && first_att < 0) first_att = il;
      if ((nkv > 0 && hp.n_head_kv > 0 && nkv != hp.n_head_kv) || (fe > 0 && hp.n_ff_exp > 0 && fe != hp.n_ff_exp) ||
          (fe == 0 && ff > 0 && hp.n_ff > 0 && ff != hp.n_ff) ||
          (fe > 0 && hp.n_expert_used > 0 && nu != hp.n_expert_used))
        throw std::runtime_error("NemoChonk: layers of different sizes are not supported");
      hp.ffn_kind[il] = fe > 0 ? 2 : ff > 0 ? 1 : 0;
      if (nkv > 0) hp.n_head_kv = nkv;
      if (fe > 0) hp.n_ff_exp = fe, hp.n_expert_used = nu;
      else if (ff > 0) hp.n_ff = ff;
    }
    if (first_att < 0 || first_att >= hp.n_layer) throw std::runtime_error("NemoChonk: no attention layer in the GGUF");
    hp.full_attn_interval = first_att + 1;  // (the shared code's index of an attention layer; recurrent(): rec_layers)
    // the DeltaNet
    hp.ssm_d_state = I("ssm.state_size");
    hp.ssm_nk = I("ssm.group_count");
    hp.ssm_nv = I("ssm.time_step_rank");
    hp.ssm_d_inner = I("ssm.inner_size");
    hp.conv_k = I("ssm.conv_kernel");
    hp.gdn_steps = 3;
    hp.gdn_gate_first = true;
    hp.gdn_l2_eps = 1e-6f;
    hp.gdn_decay_min = (float)f_.get_float(a + ".ssm.decay_min", 0.0);
    // the attention
    hp.n_head = I("attention.head_count");
    hp.head_dim = I("attention.key_length");
    hp.qk_norm = false;
    hp.attn_gate = gemm::AttnGate::None;
    hp.n_rot = 0;
    // the indexer
    hp.qsa_ln = true;
    hp.qsa_eps = (float)f_.get_float(a + ".attention.layer_norm_epsilon", 1e-6);
    hp.qsa_heads = I("attention.indexer.head_count");
    hp.qsa_dim = I("attention.indexer.key_length");
    hp.qsa_topk = I("attention.indexer.top_k");
    hp.qsa_ratio.assign(blocks, 0);
    for (int il = 0; il < blocks; ++il)
      if (!hp.rec_layers[il] && f_.find("blk." + std::to_string(il) + ".indexer.attn_k.weight"))
        hp.qsa_ratio[il] = 1, ++hp.n_qsa;
    if (mtp_ext_) {  // (the drafter's layer, from its own file, adopt_mtp_file: attention with the indexer, experts)
      hp.rec_layers.push_back(0);
      hp.ffn_kind.push_back(2);
      const bool ix = f_.find("blk." + std::to_string(blocks) + ".indexer.attn_k.weight") != nullptr;
      hp.qsa_ratio.push_back(ix);
      hp.n_qsa += ix;
    }
    qsa_topk_env();
    if (hp.n_qsa && qsa_env() == 0) {
      hp.qsa_off = true;
      qsa_say("NemoChonk with full attention (ARC_QSA=0; unset: its trained sparse attention)");
    }
    // the FFNs
    hp.ffn_relu2 = true;
    hp.moe = hp.moe_std = hp.n_ff_exp > 0;
    if (hp.moe) {
      hp.n_expert = I("expert_count");
      hp.n_embd_exp = I("moe_latent_size");
      hp.n_ff_exp_pad = padded_k(hp.n_ff_exp);
      hp.expert_scale = (float)f_.get_float(a + ".expert_weights_scale", 1.0);
      if (hp.expert_scale == 0.0f) hp.expert_scale = 1.0f;
      for (int il = 0; il < blocks; ++il)
        if (hp.ffn_kind[il] == 2) {
          hp.n_ff_shexp = (int)f_.get("blk." + std::to_string(il) + ".ffn_up_shexp.weight").dims[1];
          break;
        }
      if (hp.n_expert < 16 || hp.n_expert > 512 || hp.n_expert % 16 || hp.n_expert_used < 1 || hp.n_expert_used > 16 ||
          hp.n_embd_exp % 256 || hp.n_ff_exp % 256 || hp.n_ff_shexp <= 0 || hp.n_ff_shexp % 256 ||
          I("expert_gating_func", 2) != 2 || f_.get_int(a + ".expert_weights_norm", 0) == 0 ||
          f_.get_str(a + ".router_bias_space", "") == "logit")
        throw std::runtime_error("NemoChonk: unsupported expert dimensions or router");
    }
    tok_embd_ = &f_.get("token_embd.weight");
    if (tok_embd_->dims.size() < 2 || tok_embd_->dims[1] <= 0 || tok_embd_->dims[0] != (uint64_t)hp.n_embd)
      throw std::runtime_error("invalid token_embd.weight in the GGUF");
    hp.n_vocab = (int)tok_embd_->dims[1];
    if (hp.hc_n != 3 || hp.n_embd <= 0 || hp.n_embd % 256 || hp.n_ff % 256 || hp.head_dim != 256 || hp.n_head <= 0 ||
        hp.n_head % hp.n_head_kv || I("attention.value_length", hp.head_dim) != hp.head_dim || hp.ssm_d_state != 128 ||
        hp.conv_k != 4 || hp.ssm_nk <= 0 || hp.ssm_nk != hp.ssm_nv || hp.gdn_vd() != 64 || hp.ssm_d_inner % 256 ||
        hp.conv_dim() % 128 ||
        (hp.n_qsa && (hp.qsa_dim != 128 || hp.qsa_heads < 1 || hp.qsa_heads > 16 || hp.qsa_topk <= 0)))
      throw std::runtime_error("unsupported NemoChonk dimensions");
    if (const int nsp = attn_nsp(); nsp & (nsp - 1))
      throw std::runtime_error("unsupported NemoChonk attention: " + std::to_string(hp.n_head / hp.n_head_kv) +
                               " q heads per kv head");
  }
