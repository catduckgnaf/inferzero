// The experts' gate / up decoded once per layer-major segment, not once per chunk (ARC_MOE_SEG=1, opt-in, 2026-12-19).
// A part of class Engine (zero/engine.h), included inside the class body after engine_moe.h: not a header of its own.
//
// A layer-major prompt (forward_layer_major) runs each layer for every chunk of its segment. With the experts on
// decode + GEMM (moe_gemm) each chunk decoded every group of the layer's experts again: a Pro B70's 16K prompt of
// Qwen4 spent 564 ms of 3,708 in decode_w8, 4 times its 4K prompt's (#122). Here a MoE layer runs in three steps:
//   1. every chunk up to its experts (the mixers, attention or DeltaNet, the router, the shared expert's gate / up,
//      the routing), its MoE rows kept (each chunk but the last in a set of its own, MoeSet; the last in place);
//   2. per group of experts, one decode of gate and that group's tiles for every chunk, then the same for up;
//   3. every chunk's rest: the down projection (still decoded per chunk), the shared expert's down, the combine.
// Each chunk's kernels read the same rows and the same decoded weights as before, so the results are the same bit for
// bit. The down projection stays per chunk: its output (slots x n_embd f32, 256 MiB a 4K chunk of Qwen4) would have to
// be kept for every chunk, which the user turned down (low VRAM first, 2026-12-19).
// Taken where: Flash Next / Qwen4 (hp.hc), one GPU, gate / up on decode + GEMM, and the experts all on the GPU (no
// expert cache, or every expert in it, XCache::all_in): a cache whose slots could change between the steps is never
// used. Each chunk's step 1 leaves the layer's expert table with dummies for the experts that chunk does not use, so
// step 2 first sets every expert's own record again (XCache::real_row). ARC_XCHECK=1 checks that no slot of the layer
// moved between the first and the last step and that the table did not change during steps 2 and 3.
// Memory: a set per chunk of a segment but its last: the MoE input, the shared expert's gate / up, the routing, the
// gate / up rows (mh_); ~90 MiB a 4K chunk of Qwen4, more in the two-pass mode. Made with the segment's buffer
// (alloc_lm_stream), counted in the load's GPU buffers; the start line says how much.

  // a chunk's MoE rows kept between the steps
  struct MoeSet {
    cl_mem aq = nullptr, asc = nullptr, absum = nullptr, big = nullptr, lo = nullptr;
    cl_mem sgate = nullptr, mtiles = nullptr, mtstart = nullptr, stok = nullptr, swt = nullptr, minv = nullptr;
    cl_mem mtiles2 = nullptr, mtstart2 = nullptr, mh = nullptr, mh2 = nullptr;
    size_t aq2 = 0, sc2 = 0;  // (the two-pass mode's residual rows: their offsets in aq / asc)
    std::vector<int> prof;    // (--prof: the chunk's slots per expert, prof_cnt_)
  };
  std::vector<MoeSet> moe_sets_;
  int moe_seg_part_ = 0;           // (run_layer / layer_moe: 0 the whole layer, 1 up to the experts, 2 the rest)
  MoeSet* moe_set_ = nullptr;      // (steps 1 and 3: the chunk's set; null: the last chunk's rows, in place)
  const MoeSet* moe_b_ = nullptr;  // (step 2: the chunk whose tiles run, for its residual offsets in moe_gemm)

  static bool moe_seg_env() {
    static const bool v = getenv("ARC_MOE_SEG") && atoi(getenv("ARC_MOE_SEG")) != 0;
    return v;
  }
  static bool moe_seg_xcheck() {  // (ARC_XCHECK, a debug check: the slots and the table, moe_seg_layer)
    static const bool v = getenv("ARC_XCHECK") != nullptr;
    return v;
  }
  // a layer of a segment that took the steps: every expert cached still (shrink() clears it)
  // (not with a partial cache: a later chunk's ensure() or the deep prefetch moves a layer's experts while an earlier
  //  chunk's tiles wait for step 2; measured on the laptop, 2026-12-19: the logits changed from run to run)
  bool moe_seg_cache_ok() const { return !xc_ || xc_->all_in_ok; }
  // the sets, with the segment's buffer: one per chunk of a segment but the last
  void moe_seg_alloc() {
    if (!moe_seg_env() || !moe_sets_.empty()) return;
    const int n = lm_seg_ / max_chunk - 1;
    const char* why = !hp.hc                ? "not Flash Next / Qwen4"
                      : !moe_gemm_ok()      ? "the experts not on decode + GEMM"
                      : tp_on()             ? "a split model"
                      : n < 1               ? "segments of one chunk"
                                            : nullptr;
    if (why) {
      zlog::eprintf("inferzero: ARC_MOE_SEG=1: not taken (%s)\n", why);
      return;
    }
    const size_t M = max_chunk, E = hp.n_embd, S = M * hp.n_expert_used, Fp = hp.n_ff_exp_pad, NE = hp.n_expert,
                 Fs = hp.n_ff_shexp, LD = std::max(layers_[0].hc_down[0].N, out_hc_down_.N);
    const uint64_t b0 = gpu_bytes;
    moe_sets_.resize(n);
    for (MoeSet& s : moe_sets_) {
      s.aq = buf(M * E * (q2mm_ ? 2 : 1));
      s.asc = buf(M * (E / 32) * 4 * (q2mm_ ? 2 : 1));
      s.aq2 = q2mm_ ? M * E : 0, s.sc2 = q2mm_ ? M * (E / 32) * 4 : 0;
      s.absum = buf(M * (E / 16) * 2);
      s.big = buf(std::max<size_t>(M * 2 * Fs * 4, 64));
      s.lo = buf(M * LD * 4);
      s.sgate = buf(M * 4);
      s.mtiles = buf((1 + 3 * (S / 16 + NE + S)) * 4);
      s.mtstart = buf((NE + 1) * 4);
      s.stok = buf(S * 4);
      s.swt = buf(S * 4);
      s.minv = buf(S * 4);
      // (the engine's own conditions, not its buffers: the memory plan's dry pass has none, yet counts these)
      if (hp.moe_std && moe_rg_tm_want() != 16) {
        s.mtiles2 = buf((1 + 3 * (S / moe_rg_tm_want() + NE)) * 4);
        s.mtstart2 = buf((NE + 1) * 4);
      }
      s.mh = buf(S * Fp * 4);
      if (q2_) s.mh2 = buf(S * Fp * 4);
    }
    zlog::eprintf("inferzero: ARC_MOE_SEG=1: the experts' gate / up decoded once per segment of %d chunks, %.0f MiB "
                  "for the chunks' MoE rows\n", n + 1, (gpu_bytes - b0) / 1048576.0);
  }
  // a segment of nch chunks takes the three steps? (the expert cache asked once: every expert in it)
  bool moe_seg_try(int nch) {
    if (moe_sets_.empty() || !moe_sets_[0].aq || nch < 2 || (int)moe_sets_.size() < nch - 1 || dbg_rows || gc_rl_)
      return false;
    if (xc_ && !xc_->all_in()) {
      static bool said = false;
      if (!said) {
        said = true;
        zlog::eprintf("inferzero: ARC_MOE_SEG=1: not taken in a segment (the expert cache does not hold every "
                      "expert)\n");
      }
      return false;
    }
    return true;
  }
  // step 1's end, in layer_moe: the chunk's MoE rows into its set (the last chunk keeps them in place)
  void moe_seg_keep(const Layer& L, int Mp, int fused) {
    if (!moe_set_) return;
    MoeSet& s = *moe_set_;
    const size_t E = hp.n_embd, Fs = hp.n_ff_shexp, P = Mp;
    auto cp = [&](cl_mem from, size_t off, cl_mem to, size_t to_off, size_t n) {
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, from, to, off, to_off, n, 0, nullptr, nullptr));
    };
    cp(aq_, 0, s.aq, 0, P * E);  // (the int8 rows, their per-32 scales (or per 256) and per-16 sums)
    cp(asc_, 0, s.asc, 0, P * (E / 32) * 4);
    cp(absum_, 0, s.absum, 0, P * (E / 16) * 2);
    if (q2mm_) {  // (the two-pass mode's residual rows)
      cp(aq_, q2_aq_, s.aq, s.aq2, P * E);
      cp(asc_, q2_sc_, s.asc, s.sc2, P * (E / 32) * 4);
    }
    if (Fs > 0) cp(big_, 0, s.big, 0, P * (fused ? Fs : 2 * Fs) * 4);  // (the shared expert's gate / up)
    cp(hc_lo_, 0, s.lo, 0, P * L.hc_down[1].N * 4);  // (the FFN mixer's outputs, for the combine)
    const size_t S = (size_t)slots_, NE = hp.n_expert;
    cp(sgate_, 0, s.sgate, 0, P * 4);
    cp(mtiles_, 0, s.mtiles, 0, (1 + 3 * (S / 16 + NE + S)) * 4);
    cp(mtstart_, 0, s.mtstart, 0, (NE + 1) * 4);
    for (auto [a, b] : {std::pair{stok_, s.stok}, std::pair{swt_, s.swt}, std::pair{minv_, s.minv}})
      cp(a, 0, b, 0, S * 4);
    if (s.mtiles2) {
      cp(mtiles2_, 0, s.mtiles2, 0, (1 + 3 * (S / moe_rg_tm_want() + NE)) * 4);
      cp(mtstart2_, 0, s.mtstart2, 0, (NE + 1) * 4);
    }
    s.prof = prof_cnt_;
  }
  // a kept chunk's rows in the engine's place, for its tiles (step 2) or its rest (step 3); null: the last chunk's,
  // already there. Put back at the end, also on an exception
  struct MoeUse {
    Engine& e;
    const MoeSet* s;
    std::vector<std::pair<cl_mem*, cl_mem>> was;
    std::vector<int> prof;
    MoeUse(Engine& en, const MoeSet* set, bool tiles) : e(en), s(set) {
      if (!s) return;
      auto put = [&](cl_mem& m, cl_mem v) {
        if (!v) return;
        was.emplace_back(&m, m);
        m = v;
      };
      if (tiles) put(e.aq_, s->aq), put(e.asc_, s->asc), put(e.absum_, s->absum);
      else put(e.hc_lo_, s->lo);
      put(e.sgate_, s->sgate), put(e.mtiles_, s->mtiles), put(e.mtstart_, s->mtstart), put(e.stok_, s->stok);
      put(e.swt_, s->swt), put(e.minv_, s->minv), put(e.mtiles2_, s->mtiles2), put(e.mtstart2_, s->mtstart2);
      put(e.mh_, s->mh), put(e.mh2_, s->mh2);
      prof.swap(e.prof_cnt_);
      e.prof_cnt_ = s->prof;
      if (tiles) e.moe_b_ = s;
    }
    ~MoeUse() {
      if (!s) return;
      for (auto it = was.rbegin(); it != was.rend(); ++it) *it->first = it->second;
      e.prof_cnt_.swap(prof);
      e.moe_b_ = nullptr;
    }
    MoeUse(const MoeUse&) = delete;
    MoeUse& operator=(const MoeUse&) = delete;
  };
  struct MoeChunk {
    int c = 0, T = 0, Mp = 0;
    MoeSet* set = nullptr;
    gemm::Plan ep;
  };
  // step 2: per group of experts, gate's decode once and its tiles for every chunk; then up's
  void moe_seg_gu(Layer& L, std::vector<MoeChunk>& js) {
    const gemm::ExpertParams& x0 = js[0].ep.ex;
    // (after step 1 the layer's table row holds the LAST chunk's dummies: ensure() points the experts a prompt chunk
    //  does not use at a dummy record (dummy_rest, xcache.h ensure), and the kernels read the row (host memory) when
    //  they run. Restored here to every expert's own record before any decode of the steps: else an expert only an
    //  earlier chunk uses was decoded from another expert's bytes (the laptop, 2026-12-19: the logits followed the
    //  cache's slot order). Every expert is cached here (moe_seg_cache_ok), and no kernel of this layer read the row
    //  since step 1. XCache::real_row only writes the row: no LRU order or hit count changes)
    if (xc_) {
      const int n = xc_->real_row(L.il);
      if (n < 0) throw std::logic_error("ARC_MOE_SEG: layer " + std::to_string(L.il) + ": an expert not cached");
      xc_->skip_layer(L.il, 0);  // (the steps read every chunk's experts: shrink() keeps the whole layer's)
      if (moe_seg_xcheck() && n > 0)  // (how many entries were dummies)
        zlog::eprintf("ARC_XCHECK: ARC_MOE_SEG: layer %d, %d dummy table entries restored\n", L.il, n);
    }
    experts("moe_gateup", js[0].ep, gemm::Route::ExpertGemm, [&] {
      for (int i = 0; i < 2; ++i) {
        for (int e0 = 0; e0 < hp.n_expert; e0 += moe_group_) {
          moe_gemm(L, 0, js[0].Mp, x0, i, e0, 1);
          for (MoeChunk& j : js) {
            const MoeUse use(*this, j.set, true);
            cur_T_ = j.T;
            moe_gemm(L, 0, j.Mp, j.ep.ex, i, e0, 2);
          }
        }
        if (x0.q2gemm && i == 1)  // (the two-pass mode's silu(gate) x up, after both passes: per chunk)
          for (MoeChunk& j : js) {
            const MoeUse use(*this, j.set, true);
            cur_T_ = j.T;
            moe_gemm(L, 0, j.Mp, j.ep.ex, 1, -1, 4);
          }
      }
    });
  }
  // a MoE layer of a segment in the three steps. enter(c): chunk c's rows, positions and views in place, its Mp
  // returned; after(c): what follows the chunk's layer (the prompt checkpoints' copy of its recurrent state, written in
  // step 1). A chunk whose gate / up is not on decode + GEMM in the same form as the first one's (a short last chunk
  // planned otherwise) runs its whole layer in step 1, as before
  template <class Enter, class After>
  void moe_seg_layer(Layer& L, int nch, Enter&& enter, After&& after) {
    struct Back {
      Engine& e;
      ~Back() { e.moe_seg_part_ = 0, e.moe_set_ = nullptr; }
    } back{*this};
    const bool xrow = moe_seg_xcheck() && xc_ && L.il >= 0 && L.il < xc_->NL;
    // (the layer's slots once the first chunk's step 1 has made its experts resident; host side, set at enqueue)
    std::vector<int> where0;
    std::vector<uint64_t> xa0;  // (the table row as moe_seg_gu restored it)
    auto xrow_of = [&] {
      const uint64_t* r = xc_->xaddr + (size_t)L.il * hp.n_expert;
      return std::vector<uint64_t>(r, r + hp.n_expert);
    };
    auto slots = [&] {
      return std::vector<int>(xc_->where.begin() + (size_t)L.il * hp.n_expert,
                              xc_->where.begin() + (size_t)(L.il + 1) * hp.n_expert);
    };
    std::vector<MoeChunk> js;
    for (int c = 0; c < nch; ++c) {
      const int Mp = enter(c);
      gemm::Plan ep = plan_experts(L, cur_T_);
      const gemm::ExpertParams& x = ep.ex;
      const bool join = x.gu == gemm::Route::ExpertGemm && !x.w8_inline &&
                        (js.empty() || (x.nv_fold == js[0].ep.ex.nv_fold && x.q2gemm == js[0].ep.ex.q2gemm));
      moe_seg_part_ = join ? 1 : 0;
      moe_set_ = join && c + 1 < nch ? &moe_sets_[c] : nullptr;
      run_layer(L, cur_T_, Mp);
      after(c);
      if (join && xrow && js.empty()) where0 = slots();
      if (join) js.push_back({c, cur_T_, Mp, moe_set_, std::move(ep)});
    }
    moe_seg_part_ = 0, moe_set_ = nullptr;
    if (js.empty()) return;
    moe_seg_gu(L, js);
    if (xrow) xa0 = xrow_of();
    for (MoeChunk& j : js) {
      const int Mp = enter(j.c);
      const MoeUse use(*this, j.set, false);
      moe_seg_part_ = 2, moe_set_ = j.set;
      run_layer(L, cur_T_, Mp);
    }
    if (xrow && slots() != where0)
      throw std::runtime_error("ARC_XCHECK: layer " + std::to_string(L.il) +
                               ": an expert's slot changed between ARC_MOE_SEG's steps");
    if (xrow && xrow_of() != xa0)
      throw std::runtime_error("ARC_XCHECK: layer " + std::to_string(L.il) +
                               ": the expert table changed during ARC_MOE_SEG's steps 2 / 3");
  }
