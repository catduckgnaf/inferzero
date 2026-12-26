// A part of class Engine (zero/engine.h), included inside the class body: long prompts layer by layer in the server
// (docs/design-server-layer-prompts.md): which order a model with streamed experts takes, the segment's buffer, and the
// prompt checkpoints gathered from inside a segment. The pass itself is forward_layer_major (zero/engine.h).

 public:
  // The order of a model's long prompts in the server, for one with streamed experts and its other weights on the GPU
  // (EngineOptions::prompt_layers): chunk by chunk the experts that are not cached are read again for every chunk,
  // layer by layer once a segment. Not Inkling 2's or DeepSeek-V4.1's (passes of their own), not a
  // layer split (its stages run one after the other inside a call, where a cancel waits for all of them). With several
  // conversation slots only when asked for: a request that arrives during a segment waits for its end (the laptop's
  // Qwen4: 18.9 s to its first token, 2.6 s chunk by chunk)
  bool prompt_order_choice() const {
    return (opt.slots <= 1 || opt.prompt_layers == 1) && prompt_order_model();
  }
  bool prompt_order_model() const {
    return stream_ && w8_resident && !hp.inkling && !hp.ds41 && opt.pp_size <= 1;
  }
  // tokens a call of the server's prompt loop may have: a segment, or one chunk. Chosen once after the load: an expert
  // cache that shrinks later (out of device memory) changes nothing, as the buffer is there or not
  int prompt_seg() const {
    return opt.prompt_layers > 0 && !by_chunk_ && prompt_order_choice() && !x_views_.empty() ? lm_seg_ : max_chunk;
  }
  int prompt_seg_len() const { return x_views_.empty() ? max_chunk : lm_seg_; }  // (forward's own, whoever calls)
  // (a tensor split, whose shards size their caches each on its own: chunk by chunk when one of them made no buffer;
  //  the server asks them all once they are loaded. With shares on both sides of the limit the others keep a buffer
  //  they do not use, 0.14-0.59 GiB: accepted, as equal cards land on the same side)
  bool prompt_segments() const { return prompt_seg() > max_chunk; }
  void prompt_by_chunk() { by_chunk_ = true; }
  // the choice in words, for the server's line after the load (empty: a model it does not concern)
  std::string prompt_order_note() const {
    if (opt.prompt_layers < 0 || !stream_ || !w8_resident) return std::string();
    const int s = prompt_seg();
    char held[96] = "";
    if (lm_share_ >= 0)
      snprintf(held, sizeof held, "the expert cache has room for %.0f %% of the experts, the limit is %.0f %%",
               100 * lm_share_, 100 * kLayersShare);
    if (s > max_chunk)
      return "layer by layer, segments of up to " + std::to_string(s) + " tokens (" +
             (opt.prompt_layers == 1 ? "ARC_PROMPT_LAYERS=1" : held) + ")";
    const char* why = opt.prompt_layers == 0      ? "ARC_PROMPT_LAYERS=0"
                      : !prompt_order_model()     ? "the only order for this model or split"
                      : !prompt_order_choice()    ? "--slots: a segment would hold up the other conversations"
                      : lm_off_                   ? held
                      : by_chunk_                 ? "another GPU of the split holds enough of its experts"
                                                  : "the context is no longer than a chunk";
    return "chunk by chunk, " + std::to_string(max_chunk) + " tokens (" + why + ")";
  }

  // The prompt checkpoints inside the next forward(), at these positions (ascending, each a chunk's end): a call's end
  // is the caller's own (ckpt_take). They join the slot's checkpoints when the whole call is done: a cancel or an error
  // in between leaves none of them
  void ckpt_inside(const std::vector<int>& at) {
    TP_MIRROR(ckpt_inside(at), TpMirror::kNone, 0);
    ck_want_ = at;
  }
  // whether a call of n tokens goes layer by layer in segments (forward_layer_major); piece: a pipelined call's
  // (ARC_PP_PIPE), 0 for any other
  bool by_segments(int n, int piece = 0) const {
    return lm_prompts() && !x_views_.empty() && n > (piece ? std::min(piece, max_chunk) : max_chunk) && !hp.inkling &&
           (!hp.ds41 || ds_lm_on());
  }
  // and whether the places ckpt_inside() names in it are taken: DeltaNet models (CkptGather). Not in a pipelined call:
  // its stages are at different places until it ends, so its checkpoints are the caller's own, at its end
  bool ckpt_inside_ok(int n) const {
    return hp.ssm_d_state > 0 && !qsa_tail_buf_ && by_segments(n) && !(pp_front_ && pp_pipe_piece() > 0);
  }
  // a checkpoint's bytes on this GPU, known before one is taken (snapshot_host's parts)
  size_t ckpt_one_bytes() const {
    if (hp.inkling) {  // (ink_snapshot_host: the conv arena, the drafter's feature row, a full window of every ring)
      size_t n = ink_conv_bytes() + (dsp_ ? (size_t)hp.n_embd * 4 : 0);
      const size_t w = (size_t)ink_window() * hp.head_dim * 2 * 2;  // (K and V, f16)
      for (const auto& S : inks_) if (S.held && !inkl_[S.ip].glob) n += w * hp.n_head_kv;
      for (const auto& L : dsp_l_) if (L.local) n += w * dsp_HKV_;
      return n;
    }
    size_t n = qsa_tail_buf_ ? qsa_tail_buf_->size : 0;
    for (const auto& L : layers_)
      if (hp.recurrent(L.il)) n += state_bytes() + conv_bytes();
    if (att_rings()) n += att_take_bytes();  // (the shared attention's rings: their window, engine_rings.h)
    return n + (has_mtp ? mtp_hw() * 4 : 0);
  }
  // (runz --ckpt-check: the checkpoints moved out, and the first difference between two of them, empty when equal)
  auto ckpt_move_out() { return std::exchange(ckpts_, {}); }
  template <class HS>
  static std::string ckpt_diff(const HS& a, const HS& b) {
    if (a.pos != b.pos) return "position " + std::to_string(a.pos) + " against " + std::to_string(b.pos);
    if (a.S.size() != b.S.size()) return "the number of states";
    for (size_t i = 0; i < a.S.size(); ++i)
      if (a.S[i] != b.S[i]) {
        const size_t n = std::min(a.S[i].size(), b.S[i].size());
        size_t o = 0;
        while (o < n && a.S[i][o] == b.S[i][o]) ++o;
        return std::string(i % 2 ? "conv state" : "state") + " of recurrent layer " + std::to_string(i / 2) +
               ", byte " +
               std::to_string(o) + " of " + std::to_string(n);
      }
    if (a.qtail != b.qtail) return "the QSA tails";
    return a.h != b.h ? "the MTP row" : std::string();
  }

 private:
  // The largest share of the experts in the cache at which prompts go layer by layer by themselves: the fewer are
  // cached, the more are read again for every chunk. Measured on Qwen4: the laptop at 26 % takes 35.9 s instead of
  // 40.7, at ~90 % 34.9 instead of 34.5 (2026-12-12); two B580s gain 14-94 % (#123, 2026-12-11; their shares, 38
  // and 42 %, are from their logs of the week before). Nothing between 42 and 87 % is measured: the limit is next to
  // the gains
  static constexpr double kLayersShare = 0.5;
  double lm_share_ = -1;   // (this GPU's share, where it decides)
  bool by_chunk_ = false;  // (no segments)
  bool lm_off_ = false;    // (and their buffer is not made, which left the experts their room)
  // the buffer waits for the expert cache's size (size_expert_cache): above the limit none is made
  // (the plan calculator's dry load, opt.plan: as the load, on the cache it only plans, plan_expert_cache)
  bool lm_late() const {
    return opt.prompt_layers == 2 && prompt_order_choice() && (opt.dry ? opt.plan && stream_ : xc_ != nullptr);
  }
  // the residual stream of a layer-major segment (+ one chunk of padding rows) and its per-chunk views
  void alloc_lm_stream() {
    lm_seg_ = lm_seg_for(ctx);
    const size_t rows = (size_t)lm_seg_ + max_chunk;
    x_all_ = buf(rows * hp.hce() * 4);
    cl_mem ple_all = has_ple() ? buf(rows * hp.n_embd * 4) : nullptr;
    moe_seg_alloc();  // (ARC_MOE_SEG: the chunks' MoE rows kept between its steps, zero/engine_moe_seg.h)
    if (opt.dry) return;
    auto view = [&](cl_mem all, size_t r0, size_t width, std::vector<cl_mem>& to) {
      cl_buffer_region reg{r0 * width * 4, (size_t)max_chunk * width * 4};
      cl_int err;
      to.push_back(clCreateSubBuffer(all, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err));
      mems_.push_back(to.back());
      CL_CHECK(err);
    };
    for (size_t r0 = 0; r0 + max_chunk <= rows; r0 += max_chunk) {
      view(x_all_, r0, hp.hce(), x_views_);
      if (ple_all) view(ple_all, r0, hp.n_embd, ple_views_);
    }
  }

  // ---- checkpoints from inside a segment. Layer by layer no position has every layer's state at once, but each
  // recurrent layer's state after chunk c is the one chunk by chunk leaves there. So a checkpoint is gathered as the
  // layers run: after layer L's chunk c its state goes to host memory (copies in the list's order). The staging has
  // two halves used in turn: layer L's is read once layer L + 1 is launched, while the GPU runs that one. Three parts
  // are not where the layer leaves them:
  //  - QSA's tails lie in another layer's record (qsa_host): copied when their own layer ran, put in at the end;
  //  - the PLE layer's last two token ids are written for the whole segment at its start: taken from the prompt;
  //  - the MTP block runs after all layers: its row and its QSA tail are read between its chunks.
  std::vector<int> ck_want_;
  uint8_t* ck_stage_ = nullptr;  // (host USM for two layers' copies, kept; freed with host_ptrs_)
  size_t ck_stage_n_ = 0;        // (bytes of one half)
  bool ck_busy_[2] = {};         // (a half's copies are on the GPU's list, not waited for yet)
  struct CkptGather {
    Engine& e;
    std::vector<HostSnap> recs;
    std::vector<int> chunk;  // (the chunk each record ends)
    std::vector<std::vector<std::vector<uint8_t>>> tails;  // (record, QSA layer: its tail)
    int half = 0;  // (the half this layer's copies go to)
    size_t used = 0;
    struct Part { uint8_t* from; std::vector<uint8_t>* to; };
    std::vector<Part> parts[2];
    CkptGather(Engine& en, int pos0, int n) : e(en) {
      if (e.hp.ssm_d_state <= 0 || e.qsa_tail_buf_) return;
      for (int p : e.ck_want_)
        if (p > pos0 && p < pos0 + n && (p - pos0) % e.max_chunk == 0) {
          chunk.push_back((p - pos0) / e.max_chunk - 1);
          recs.emplace_back();
          recs.back().pos = p;
        }
      if (recs.empty()) return;
      tails.resize(recs.size(), std::vector<std::vector<uint8_t>>(e.qsa_n_));
      const size_t need = recs.size() * (e.state_bytes() + e.conv_bytes() + 4096);
      if (e.ck_busy_[0] || e.ck_busy_[1]) {  // (a call left in the middle, cancelled: its copies are waited for)
        clFinish(e.cl_.queue);
        e.ck_busy_[0] = e.ck_busy_[1] = false;
      }
      if (need > e.ck_stage_n_) {
        e.ck_stage_ = (uint8_t*)zrt::host_alloc(2 * need);
        e.host_ptrs_.push_back(e.ck_stage_);
        e.ck_stage_n_ = need;
      }
      // (reserved: the parts point at the records' vectors)
      size_t nr = 0;
      for (const auto& L : e.layers_) nr += e.hp.recurrent(L.il) ? 2 : 0;
      for (auto& r : recs) r.S.reserve(nr);
    }
    int rec_of(int c) const {
      for (size_t i = 0; i < chunk.size(); ++i)
        if (chunk[i] == c) return (int)i;
      return -1;
    }
    void copy(cl_mem b, size_t n, std::vector<uint8_t>& to) {
      uint8_t* h = e.ck_stage_ + half * e.ck_stage_n_ + used;
      ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), h, b->ptr, n, nullptr, 0, nullptr));
      used += n;
      parts[half].push_back({h, &to});
      to.resize(n);
    }
    void after_layer(Layer& L, int c) {
      const int r = recs.empty() ? -1 : rec_of(c);
      if (r < 0) return;
      const zrt::WhyDefault why("prompt checkpoint");
      if (e.hp.recurrent(L.il))
        for (auto [b, n] : {std::pair{L.S, e.state_bytes()}, std::pair{L.conv_state, e.conv_bytes()}}) {
          recs[r].S.emplace_back();
          copy(b, n, recs[r].S.back());
        }
      if (L.qtail) copy(L.qtail, L.qtail->size, tails[r][L.qsa_i]);
    }
    // the layer is launched: the one before it is read, while the GPU runs this one
    void layer_done() {
      if (recs.empty()) return;
      if (!parts[half].empty()) {
        ze_event_handle_t ev = zrt::copy_event(4 + half);
        ZE_CHECK(zeEventHostReset(ev));
        ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), ev, 0, nullptr));  // (after every copy before it)
        e.ck_busy_[half] = true;
      }
      half ^= 1;
      used = 0;
      read_half(half);
    }
    void read_half(int h) {
      if (parts[h].empty()) return;
      zrt::event_wait(zrt::copy_event(4 + h));
      e.ck_busy_[h] = false;
      for (const Part& p : parts[h]) memcpy(p.to->data(), p.from, p.to->size());
      parts[h].clear();
    }
    void after_mtp(int c) {
      const int r = recs.empty() ? -1 : rec_of(c);
      if (r < 0 || !e.has_mtp) return;
      recs[r].h = e.read_buf(e.hlast_, e.mtp_hw() * 4);
      if (e.mtp_block_ && e.mtp_.qtail) tails[r][e.mtp_.qsa_i] = e.read_buf(e.mtp_.qtail, e.mtp_.qtail->size);
    }
    // every layer and the MTP row are in: the checkpoints are the slot's
    void finish(const int* tokens, int pos0) {
      if (recs.empty()) return;
      read_half(half ^ 1);  // (the last layer's)
      const int qh = e.qsa_host();
      size_t host = 0;  // (layer qh's conv state among the record's: state, conv state per recurrent layer)
      for (int i = 0; i < qh; ++i) host += e.hp.recurrent(e.layers_[i].il) ? 2 : 0;
      for (size_t r = 0; r < recs.size(); ++r) {
        if (qh >= 0) {
          std::vector<uint8_t>& conv = recs[r].S[host + 1];
          for (size_t q = 0; q < tails[r].size(); ++q)
            std::copy(tails[r][q].begin(), tails[r][q].end(), conv.begin() + e.qsa_tail_off((int)q));
          if (e.has_ple()) {
            const int k = recs[r].pos - pos0;
            const int32_t v[2] = {tokens[k - 1] + 1, tokens[k - 2] + 1};
            memcpy(conv.data() + e.ple_tok_off(), v, sizeof v);
          }
        }
        while (!e.ckpts_.empty() && e.ckpts_.back().pos >= recs[r].pos) e.ckpts_.pop_back();
        e.ckpts_.push_back(std::move(recs[r]));
      }
      e.ckpt_count_ram();
    }
  };

