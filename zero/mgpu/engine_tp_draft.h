// The tensor split's MTP draft step: GPU 0 runs the block and each shard applies its vocabulary slice.
  std::vector<float> mtp_row_scratch_;
  static bool mtp_trace_on() {  // (ARC_MTP_TRACE=1: the split drafter's placement and draft-id lines)
    static const bool e = getenv("ARC_MTP_TRACE") && atoi(getenv("ARC_MTP_TRACE")) != 0;
    return e;
  }
  std::vector<int> mtp_draft_split(int tok, int max_drafts) {
    const int r = opt.tp_rank, E = hp.n_embd;
    const size_t W4 = mtp_hw() * 4;
    std::vector<int> toks;
    int np = 0;
    if (r == 0) {  // (the pending accepted drafts' rows and tok's, as the one-GPU path)
      toks = pend_toks_;
      np = (int)toks.size();
      if (np) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hpend_, hfin_, 0, 0, np * W4, 0, nullptr, nullptr));
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hlast_, hfin_, 0, np * W4, W4, 0, nullptr, nullptr));
      toks.push_back(tok);
      pend_toks_.clear();
    }
    max_drafts = std::clamp(max_drafts, 1, std::clamp(opt.mtp_drafts, 1, kMaxDrafts));
    if (pos + 1 + max_drafts > ctx) max_drafts = std::max(1, ctx - pos - 1);
    std::vector<int> drafts;
    const size_t nl = (size_t)n_logits();
    mtp_logits_host_.resize(nl);
    mtp_row_scratch_.resize((size_t)E);
    for (int k = 0;; ++k) {
      if (r == 0) {
        if (k == 0) mtp_rows(toks.data(), hfin_, np + 1, pos - np, true, mtp_h_);
        else mtp_rows(&drafts.back(), mtp_h_, 1, pos + 1 + (k - 1), true, mtp_h_);
        const cl_mem row = hp.hc ? hco_ : mtp_x_;
        const size_t at = hp.hc ? 0 : (size_t)(k == 0 ? np : 0) * W4;
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, row, CL_TRUE, at, (size_t)E * 4, mtp_row_scratch_.data(), 0, nullptr,
                                     nullptr));
      }
      mtp_row_exchange(r == 0);  // (GPU 0's row to every shard, a barrier each side)
      if (r != 0) {
        if (hp.hc) {
          const int saved_T = cur_T_;
          cur_T_ = 1;
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, hco_, CL_TRUE, 0, (size_t)E * 4, mtp_row_scratch_.data(), 0, nullptr,
                                        nullptr));
          // (head_rows' last steps: GPU 0's row is past its head mixer)
          quant_rows(hco_, E, 16, 1, 1);
          linear("lm_head", lm_head_, 16, logits_, n_logits(), 0, 0, true);
          cur_T_ = saved_T;
        } else {
          if (tp_pend_.on) tp_settle();  // (ARC_TP_ADD_NORM: a held sum into x_ added first)
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, x_, CL_TRUE, 0, W4, mtp_row_scratch_.data(), 0, nullptr, nullptr));
          head_rows(0, 1, shnorm_, nullptr);
        }
      }
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, nl * 4, mtp_logits_host_.data(), 0, nullptr, nullptr));
      const size_t at = logit_scan::first_max(mtp_logits_host_.data(), nl);  // (of equal values the lowest id here)
      const float mx = mtp_logits_host_[at];
      const int d = mtp_global_argmax(mx, (int)at, false);
      drafts.push_back(d);
      if ((int)drafts.size() >= max_drafts) break;
      // (not confident: one draft only)
      if (mtp_stop_agree(mx, logit_scan::exp_sum(mtp_logits_host_.data(), nl, mx))) break;
    }
    collect_profile();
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

  // The tensor split's DSpark draft step (Inkling 2, Engine::dsp_draft in zero/engine_dspark.h), on every shard at
  // once. GPU 0 holds the block and its context (dsp_block_here): it runs the block and sends its 7 mask rows and the
  // feature row to every shard. Each shard runs the head over its vocabulary share and the Markov chain's gates (the
  // same inputs everywhere), so only the candidates and the drafts cross between GPUs, through host memory. One GPU's
  // form of the chain: each row's top-K base logits get F's correction and the best is the draft. Here the shards'
  // top-K lists are joined (the K largest of them all, the lower token first on equal values), each candidate is scored
  // by the GPU holding its row (dsp_score, dsp_select's sum), and the draft is the best score (the earlier candidate
  // on a tie, as dsp_select). The drafts are one GPU's but where its dsp_topk lost a candidate (a lane holding more
  // than 8 of a row's K) or the logits differ in their last bits; verification keeps the greedy text either way.
  std::vector<float> dsp_xh_;  // (host rows: the block's mask rows and its feature row, the candidates, the scores)
  std::vector<int> dsp_draft_split(int tok, int max_drafts) {
    const int E = hp.n_embd, nd = dsp_B_ - 1, R = dsp_R_, r = opt.tp_rank, n = opt.tp_size, nl = n_logits();
    const int vs = dsp_vs(), K = std::min(dsp_topk(), ink_.nv), md = max_drafts, saved = cur_T_;
    // the block on GPU 0; its mask rows and feature row to every shard
    dsp_xh_.resize(std::max((size_t)(nd + 1) * E, (size_t)n * 2 * md * K));
    if (r == 0) {
      dsp_block(tok);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsp_hmask_, CL_TRUE, 0, (size_t)nd * E * 4, dsp_xh_.data(), 0, nullptr,
                                   nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsp_feat_, CL_TRUE, 0, (size_t)E * 4, dsp_xh_.data() + (size_t)nd * E, 0,
                                   nullptr, nullptr));
    }
    tp_bcast0(dsp_xh_.data(), (nd + 1) * E);
    if (r != 0) {
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_hmask_, CL_TRUE, 0, (size_t)nd * E * 4, dsp_xh_.data(), 0, nullptr,
                                    nullptr));
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_feat_, CL_TRUE, 0, (size_t)E * 4, dsp_xh_.data() + (size_t)nd * E, 0,
                                    nullptr, nullptr));
    }
    // the head over this share and each row's top-K of it (its token rows only: ink_.nv in all)
    cur_T_ = nd;
    quant_rows(dsp_hmask_, E, 16, nd, 1);
    linear("dsp_head", lm_head_, 16, dsp_logits_, nl, 0, 0, true);
    {
      cl_kernel kt = ink_k("dsp_topk");
      int NL = nl, NV = std::clamp(ink_.nv - vs, 0, nl), KK = K;
      float cp = hp.softcap;
      set_args(kt, 0, dsp_logits_, NL, NV, cp, KK, dsp_cidx_, dsp_cval_);
      ink_rung("dsp_topk", kt, md, 256);
    }
    const int MK = md * K;
    std::vector<int> ci((size_t)MK);
    std::vector<float> mine((size_t)2 * MK);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsp_cidx_, CL_TRUE, 0, (size_t)MK * 4, ci.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsp_cval_, CL_TRUE, 0, (size_t)MK * 4, mine.data() + MK, 0, nullptr,
                                 nullptr));
    for (int j = 0; j < MK; ++j) {
      const int g = ci[j] < 0 ? -1 : vs + ci[j];  // (the token's id)
      memcpy(&mine[j], &g, 4);
    }
    tp_allgather(mine.data(), 2 * MK, dsp_xh_.data());
    // each row's list: the K largest of every shard's, the lower id first on equal values
    std::vector<std::vector<std::pair<float, int>>> cand((size_t)md);
    std::vector<int> li((size_t)MK, -1);
    std::vector<float> lv((size_t)MK, 0.0f);
    for (int i = 0; i < md; ++i) {
      auto& c = cand[i];
      for (int s = 0; s < n; ++s)
        for (int k = 0; k < K; ++k) {
          const float* p = dsp_xh_.data() + (size_t)s * 2 * MK;
          int g;
          memcpy(&g, &p[i * K + k], 4);
          if (g >= 0) c.push_back({p[MK + i * K + k], g});
        }
      std::sort(c.begin(), c.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
      });
      if ((int)c.size() > K) c.resize(K);
      for (int j = 0; j < (int)c.size(); ++j) {
        const int g = c[j].second;
        li[i * K + j] = g >= vs && g < vs + nl ? g - vs : -1;  // (this GPU's row of it, or another GPU's)
        lv[i * K + j] = c[j].first;
      }
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_cidx_, CL_TRUE, 0, (size_t)MK * 4, li.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_cval_, CL_TRUE, 0, (size_t)MK * 4, lv.data(), 0, nullptr, nullptr));
    // the chain, row by row: the gates on every shard, the candidates scored where their rows are, the best of all
    cl_kernel kc = ink_k("dsp_cat"), kg = ink_k("dsp_gate"), ks = ink_k("dsp_score");
    fill(dsp_state_, (size_t)R * 4);
    dsp_w1_put(tok);
    std::vector<float> sc((size_t)K);
    std::vector<int> drafts;
    for (int i = 0; i < md; ++i) {
      int RR = R, EE = E, row = i, KK = K;
      set_args(kc, 0, dsp_z_, dsp_state_, dsp_w1row_, dsp_hrow_[i + 1], dsp_feat_, RR, EE);
      ink_run1("dsp_cat", kc, (size_t)2 * (R + E));
      dsp_mv("dsp_joint", dsp_joint_, dsp_z_, dsp_g_, 3 * R, 2 * (R + E));
      set_args(kg, 0, dsp_g_, dsp_joint_b_, dsp_state_, dsp_lat_, RR);
      ink_run1("dsp_gate", kg, R);
      set_args(ks, 0, dsp_cidx_, dsp_cval_, row, KK, dsp_Fh_, RR, dsp_fb_, dsp_lat_, dsp_score_);
      ink_run1("dsp_score", ks, K);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, dsp_score_, CL_TRUE, 0, (size_t)K * 4, sc.data(), 0, nullptr, nullptr));
      tp_allgather(sc.data(), K, dsp_xh_.data());
      int best = -1;
      float bv = -INFINITY;
      for (int j = 0; j < (int)cand[i].size(); ++j) {
        float v = -INFINITY;
        for (int s = 0; s < n; ++s) v = std::max(v, dsp_xh_[(size_t)s * K + j]);
        if (best < 0 || v > bv) best = j, bv = v;
      }
      const int d = best < 0 ? 0 : cand[i][best].second;
      drafts.push_back(d);
      if (i + 1 < md) dsp_w1_put(d);
    }
    cur_T_ = saved;
    if (r == 0) dsp_dump(drafts, nullptr);
    dsp_oracle(drafts);
    collect_profile();
    return drafts;
  }
  // markov_w1[t] into dsp_w1row_ as one GPU's chain reads it (dsp_w1_gather's f16 rows), from the mapped drafter file
  void dsp_w1_put(int t) {
    const int R = dsp_R_;
    const size_t w1b = dsp_w1_->nbytes / dsp_w1_->dims[1];
    dequant_row(dsp_w1_->type, dsp_w1_->data + (size_t)t * w1b, R, dsp_w1_host_.data());
    for (float& x : dsp_w1_host_) x = fp16_to_f32(f32_to_fp16(x));
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_w1row_, CL_TRUE, 0, (size_t)R * 4, dsp_w1_host_.data(), 0, nullptr,
                                  nullptr));
  }
