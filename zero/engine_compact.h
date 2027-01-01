// A part of class Engine (zero/engine.h), included inside the class body: a generated token's logits compacted on the
// GPU for the host's sampler (docs/design-step-waits.md step 5). A caller sets defer_logits around one forward() /
// verify(): the head's rows stay in logits_ (no read), then compact_logits() runs lg_max / lg_compact (ops.cl) and
// reads per row the tokens whose raw logit is >= the row's max - delta, the raw logits of the tokens it names
// (the sampler's touched ones) and the row's cut: tools/sampler.h sample_sparse() samples from that exactly as from
// the full row, or says it needs the full row, which full_row() reads while no head has written logits_ since.
// Not on a split model (its rows are gathered from the GPUs) or where a row is not n_vocab logits.
 public:
  struct CompactRow {
    int V = 0;
    float cut = 0.0f;
    bool complete = false;                     // (no NaN in the row, every candidate read)
    std::vector<std::pair<int, float>> cand;   // (token, raw logit), token ascending, every raw logit >= cut
    std::vector<std::pair<int, float>> extra;  // (token, raw logit) of the tokens asked for, as asked (ascending)
  };
  bool defer_logits = false;  // (the caller's, around one forward / verify)
  bool compact_ok() const {
    static const bool off = getenv("ARC_LOGITS_FULL") && atoi(getenv("ARC_LOGITS_FULL")) != 0;
    return !off && !opt.dry && tp_front_ == nullptr && pp_front_ == nullptr && pp_first() && pp_last() &&
           n_logits() == hp.n_vocab && logits_ != nullptr;
  }
  // rows [0, rows) of the deferred head: per row the candidates >= max - delta and the raw logits of `extra`
  // (ascending, each in [0, n_vocab)); max and delta over the tokens not in extra (the sampler's touched ones, whose
  // values it changes). delta: dmax when need is 0, else the smallest quarter step that holds `need` such logits, at
  // most dmax (ops.cl lg_compact). One read sized from the last counts, a second one when a row has more.
  void compact_logits(int rows, float dmax, uint32_t need, const std::vector<int>& extra, std::vector<CompactRow>& out) {
    if (!deferred_ || logits_gen_ != deferred_gen_ || rows < 1 || (size_t)rows * hp.n_vocab * 4 > logits_->size)
      throw std::runtime_error("compact_logits: no deferred head rows");  // (again on the same rows: allowed)
    const uint32_t V = (uint32_t)hp.n_vocab, R = (uint32_t)rows, ne = (uint32_t)extra.size();
    const uint32_t G = (uint32_t)std::min<int>(64, std::max<int>(1, ((int)V + 2047) / 2048)), chunk = (V + G - 1) / G;
    const uint32_t ne_cap = (ne + 1023) / 1024 * 1024;  // (the staging and the buffer grow in steps)
    const size_t out_words = (size_t)R * 4 + (size_t)R * ne_cap + (size_t)R * kCompactCap * 2;
    if (!lg_part_ || lg_part_->size < (size_t)R * G * 2 * 4) { free_buf(lg_part_); lg_part_ = buf((size_t)R * G * 2 * 4); }
    if (!lg_out_ || lg_out_->size < out_words * 4) { free_buf(lg_out_); lg_out_ = buf(out_words * 4); }
    if (!lg_hist_ || lg_hist_->size < (size_t)R * 256 * 4) { free_buf(lg_hist_); lg_hist_ = buf((size_t)R * 256 * 4); }
    if (ne && (!lg_extra_ || lg_extra_->size < (size_t)ne_cap * 4)) { free_buf(lg_extra_); lg_extra_ = buf((size_t)ne_cap * 4); }
    const uint32_t mwords = (V + 31) / 32;
    if (ne) {
      lg_extra_host_.assign(ne_cap, 0);
      std::copy(extra.begin(), extra.end(), lg_extra_host_.begin());
      write_nowait(nw_lgx_, lg_extra_, 0, lg_extra_host_.data(), (size_t)ne_cap * 4);
      // (the same tokens as a bit mask: out of the row's max and the histogram)
      if (!lg_mask_) lg_mask_ = buf((size_t)mwords * 4);
      lg_mask_host_.assign(mwords, 0u);
      for (int t : extra) lg_mask_host_[(uint32_t)t >> 5] |= 1u << ((uint32_t)t & 31);
      write_nowait(nw_lgm_, lg_mask_, 0, lg_mask_host_.data(), (size_t)mwords * 4);
    }
    const uint32_t use_mask = ne ? 1u : 0u;
    cl_mem mk = ne ? lg_mask_ : lg_part_;  // (no mask: any buffer, not read)
    if (!k_lgmax_) k_lgmax_ = kernel("ops", "", "lg_max");
    if (!k_lgcmp_) k_lgcmp_ = kernel("ops", "", "lg_compact");
    if (!k_lghist_) k_lghist_ = kernel("ops", "", "lg_hist");
    const uint32_t ld = V, cap = kCompactCap;
    size_t gws[2] = {(size_t)G * 256, R}, lws[2] = {256, 1};
    set_args(k_lgmax_, 0, logits_, V, ld, chunk, lg_part_, lg_out_, lg_hist_, mk, use_mask);
    run("lg_max", k_lgmax_, 2, gws, lws);
    if (need) {  // (need 0: the cut is max - dmax, no histogram)
      set_args(k_lghist_, 0, logits_, V, ld, chunk, lg_part_, lg_hist_, mk, use_mask);
      run("lg_hist", k_lghist_, 2, gws, lws);
    }
    cl_mem ex = ne ? lg_extra_ : lg_part_;  // (no extra: any buffer, not read)
    set_args(k_lgcmp_, 0, logits_, V, ld, chunk, lg_part_, lg_hist_, need, dmax, ex, ne, lg_out_, R, cap);
    run("lg_compact", k_lgcmp_, 2, gws, lws);
    // the read: every row's header and extras, and the first `want` slots of every row
    const uint32_t want = std::min<uint32_t>(cap, std::max<uint32_t>(256, 2 * lg_last_count_ + 256));
    const size_t P0 = (size_t)R * 4 + (size_t)R * ne;
    lg_host_.resize(P0 + (size_t)R * cap * 2);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, lg_out_, CL_TRUE, 0, (P0 + (size_t)R * want * 2) * 4, lg_host_.data(), 0,
                                 nullptr, nullptr));
    uint32_t most = 0;
    for (uint32_t r = 0; r < R; ++r) most = std::max(most, std::min(lg_host_[(size_t)r * 4], cap));
    if (most > want)  // (a row with more candidates than read: the rest of the slots, once)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, lg_out_, CL_TRUE, (P0 + (size_t)R * want * 2) * 4,
                                   (size_t)R * (most - want) * 2 * 4, lg_host_.data() + P0 + (size_t)R * want * 2, 0,
                                   nullptr, nullptr));
    lg_last_count_ = most;
    out.resize(R);
    for (uint32_t r = 0; r < R; ++r) {
      CompactRow& o = out[r];
      const uint32_t n = lg_host_[(size_t)r * 4];
      o.V = (int)V;
      std::memcpy(&o.cut, &lg_host_[(size_t)r * 4 + 1], 4);
      o.complete = lg_host_[(size_t)r * 4 + 2] == 0 && n <= cap;
      o.cand.clear();
      if (o.complete) {
        o.cand.reserve(n);
        for (uint32_t s = 0; s < n; ++s) {
          const uint32_t* p = &lg_host_[P0 + ((size_t)s * R + r) * 2];
          float v;
          std::memcpy(&v, p + 1, 4);
          o.cand.push_back({(int)p[0], v});
        }
        std::sort(o.cand.begin(), o.cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      }
      o.extra.resize(ne);
      for (uint32_t e = 0; e < ne; ++e) {
        o.extra[e].first = extra[e];
        std::memcpy(&o.extra[e].second, &lg_host_[(size_t)R * 4 + (size_t)r * ne + e], 4);
      }
    }
    compact_gen_ = logits_gen_;
  }
  // The last one-token head's greedy token, from its own launch (decode.cl -DHEAD_AMAX, docs/design-step-waits.md
  // step 5, way 7: no launch of its own, an 8-byte read instead of the row): the first row holding the row's maximum,
  // as max_element over the vocabulary. false: no such head since (another head, the CPU's head in host memory, a
  // two-pass or split head) or a NaN in the row; the caller then reads the row
  bool head_argmax(int& tok) {
    if (!am_head_ || am_off_ || !am_buf_ || am_gen_ != logits_gen_) return false;
    uint64_t key = 0;
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, am_buf_, CL_TRUE, (size_t)am_last_ * 8, 8, &key, 0, nullptr, nullptr));
    if (key == 0 || (key >> 32) == 0xFFFFFFFFull) return false;
    tok = (int)(0xFFFFFFFFu - (uint32_t)key);
    if (tok < 0 || tok >= amax_vocab()) return false;
    if (!am_checked_) {  // (once, at first use: this row against max_element, then the synthetic rows)
      am_checked_ = true;
      std::vector<float> row((size_t)amax_vocab());
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, row.size() * 4, row.data(), 0, nullptr, nullptr));
      const int want = (int)(std::max_element(row.begin(), row.end()) - row.begin());
      std::string why;
      if (want != tok) why = "row 0: token " + std::to_string(tok) + ", max_element " + std::to_string(want);
      else why = amax_selfcheck();
      if (!why.empty()) {
        am_off_ = true;
        LOG_WRN("the output head's own argmax differs from max_element (%s): the logits are read instead\n", why.c_str());
        return false;
      }
      LOG_DBG("the output head's own argmax: its self-check passed\n");
    }
    return true;
  }
  // (the head's key on synthetic rows: ties in different work-groups, negatives, -0 / +0, -inf, a row of -inf only;
  //  each against max_element. "" when all equal, else the first that differs. runz --sample-check runs it too)
  std::string amax_selfcheck() {
    const float ni = -std::numeric_limits<float>::infinity();
    const int n = 4096;
    std::vector<std::vector<float>> rows;
    rows.push_back(std::vector<float>(n, ni));  // (all -inf: the first row)
    {
      std::vector<float> r(n, -3.0f);  // (negatives, the maximum tied across work-groups)
      r[17] = r[3000] = r[4095] = -1.25f;
      rows.push_back(r);
    }
    {
      std::vector<float> r(n, -2.0f);  // (+0 before -0: max_element keeps the first)
      r[50] = 0.0f, r[1100] = -0.0f;
      rows.push_back(r);
    }
    {
      std::vector<float> r(n, -2.0f);  // (-0 before +0)
      r[60] = -0.0f, r[2100] = 0.0f;
      rows.push_back(r);
    }
    {
      std::vector<float> r(n, ni);  // (-inf around one finite negative, at the end)
      r[n - 1] = -1e30f;
      rows.push_back(r);
    }
    {
      std::vector<float> r(n, 1.0f);  // (every value equal: the first row)
      rows.push_back(r);
    }
    {
      std::vector<float> r(n);  // (positives, ties past 1024 apart: the same work-item's grid stride)
      for (int i = 0; i < n; ++i) r[i] = (float)(i % 97) * 0.5f - 20.0f;
      r[5] = r[5 + 1024] = r[5 + 2048] = 99.0f;
      rows.push_back(r);
    }
    cl_kernel k = kernel("decode", "-DQT=14 -DGROWS=2 -DHEAD_AMAX=1", "amax_probe");
    for (size_t c = 0; c < rows.size(); ++c) {
      cl_mem v = buf((size_t)n * 4, rows[c].data());
      const uint64_t z = 0;
      cl_mem o = buf(8, &z);
      set_args(k, 0, v, n, o);
      const size_t gws = 1024, lws = 256;  // (4 work-groups, 4 values each: ties land in different ones)
      run("amax_probe", k, 1, &gws, &lws);
      uint64_t key = 0;
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, o, CL_TRUE, 0, 8, &key, 0, nullptr, nullptr));
      free_buf(v);
      free_buf(o);
      const int got = key ? (int)(0xFFFFFFFFu - (uint32_t)key) : -1;
      const int want = (int)(std::max_element(rows[c].begin(), rows[c].end()) - rows[c].begin());
      if (got != want)
        return "synthetic row " + std::to_string(c) + ": token " + std::to_string(got) + ", max_element " + std::to_string(want);
    }
    return std::string();
  }
  // the last forward / verify left its rows deferred (defer_logits was set and its path has a deferred read)
  bool compact_pending() const { return deferred_ && logits_gen_ == deferred_gen_; }
  // row r of the head compact_logits() read, in full: false when a head has written logits_ since
  bool full_row(int r, std::vector<float>& dst) {
    if (logits_gen_ != compact_gen_ || r < 0 || (size_t)(r + 1) * hp.n_vocab * 4 > logits_->size) return false;
    dst.resize(hp.n_vocab);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, (size_t)r * hp.n_vocab * 4, (size_t)hp.n_vocab * 4,
                                 dst.data(), 0, nullptr, nullptr));
    return true;
  }

 private:
  static constexpr uint32_t kCompactCap = 16384;  // (candidates read at most per row: 128 KB; more: the full row)
  uint64_t logits_gen_ = 0, deferred_gen_ = 0, compact_gen_ = ~0ull;  // (heads written to logits_: linear() counts)
  bool deferred_ = false;
  cl_mem lg_part_ = nullptr, lg_out_ = nullptr, lg_extra_ = nullptr, lg_hist_ = nullptr, lg_mask_ = nullptr;
  cl_kernel k_lgmax_ = nullptr, k_lgcmp_ = nullptr, k_lghist_ = nullptr;
  NwStage nw_lgx_, nw_lgm_;
  std::vector<int> lg_extra_host_;
  std::vector<uint32_t> lg_mask_host_;
  std::vector<uint32_t> lg_host_;
  uint32_t lg_last_count_ = 0;
  // (the head's argmax, head_argmax: two 8-byte slots, a token's head maximizing into one and zeroing the other; the
  //  slot of the last such head and its head count)
  cl_mem am_buf_ = nullptr;
  int am_slot_ = 0, am_last_ = 0;
  uint64_t am_gen_ = ~0ull;
  bool am_head_ = false;  // (lm_head's one-token kernel built with -DHEAD_AMAX: matmul1)
  bool am_checked_ = false, am_off_ = false;  // (head_argmax's self-check done; failed: the row read instead)
  // (the device's 64-bit atomics at run time (CL_DEVICE_EXTENSIONS, zero/clrt.h i64max), not the compiler's: without
  //  them the head is built without -DHEAD_AMAX and greedy reads go through lg_max as before, with one line)
  bool amax_wanted() const {
    if (!compact_ok() || q2mm_ || head2_) return false;
    if (!cl_.i64max) {
      static std::atomic<bool> said{false};
      if (!said.exchange(true))
        LOG_INF("the output head's own argmax: no 64-bit atomics on this GPU (cl_khr_int64_extended_atomics), the "
                "greedy token is found by a kernel of its own\n");
      return false;
    }
    return true;
  }
  int amax_vocab() const { return hp.inkling ? ink_vocab() : hp.n_vocab; }
  void amax_args(cl_kernel k) {
    if (!am_head_) return;
    if (!am_buf_) {
      const uint64_t z[2] = {0, 0};
      am_buf_ = buf(16, z);
    }
    set_args(k, 11, am_buf_, am_slot_);  // (after gemv / gemv_v's 11 arguments: HEAD_AMAX_ARG)
  }
  void amax_done() {
    if (!am_head_) return;
    am_last_ = am_slot_;
    am_slot_ ^= 1;
    am_gen_ = logits_gen_;
  }
  // what forward() / verify() return: nothing when their head was deferred (the host's rows are an older step's: a
  // caller that reads them instead of compact_logits() fails on an empty vector rather than sampling a stale row)
  const std::vector<float>& host_rows(const std::vector<float>& v) const {
    static const std::vector<float> none;
    return compact_pending() ? none : v;
  }
  // a head's read site: false (no read) when the caller deferred it; the rows are then compact_logits()'s
  bool skip_logits_read() {
    if (!defer_logits) return false;
    deferred_ = true;
    deferred_gen_ = logits_gen_;
    return true;
  }
