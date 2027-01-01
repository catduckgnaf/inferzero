// The residual's outlier channel kept exact (ARC_OUTCH=1, opt-in, off by default). Part of the Engine class.
//
// One channel of a Qwen3.5 / 3.6 / 3.8 residual is ~70 x the rms of the others (the 27B's 3994). The int8 activations
// take one scale per 32 values (H8: one a row after its rotation), so that value's neighbours are rounded by its
// size. On: the norm writes the channel's value to outch_kept_ and rounds the row as if it were 0 (ops.cl
// rmsnorm_quant -DOUTCH), and every product that reads the row adds value x the weight's column (outch_add). The
// forms that put an epilogue or a rotation into one of these launches are off while it is on.
// Dense Qwen models on one GPU, without drafting: elsewhere the switch says so and changes nothing.

  int outch_ = -1;  // (the channel; -1: off)
  cl_mem outch_kept_ = nullptr;
  cl_kernel k_outch_ = nullptr;

  // The channel: the smallest |output_norm| weight, where three things hold, else today's path: it is below half
  // the median, below 0.85 of the next smallest, and at least a tenth of the layers' norms have their smallest weight
  // at the same channel (by chance one in n_embd would). Measured, 2026-12-14, as median / next / layers' norms: the
  // 27B 0.36 / 0.77 / 46 of 130, the 9B 0.36 / 0.78 / 12 of 66, the 4B 0.22 / 0.62 / 19 of 66, the 35B 0.28 / 0.53 /
  // 41 of 82; Inkling 2 Mini 0.01 / 0.70 / 0 of 44, which the first two alone would take. Before build_kernels:
  // rmsnorm_quant is built for it
  void outch_find() {
    static const bool on = getenv("ARC_OUTCH") && atoi(getenv("ARC_OUTCH")) == 1;
    if (!on || opt.dry) return;
    const bool dense = hp.arch == "qwen35" && !hp.moe && !hp.hc;
    if (!dense || tp_on() || opt.pp_begin > 0 || opt.pp_end >= 0 || opt.mtp || !opt.dflash.empty() || hp.n_embd % 256) {
      LOG_WRN("inferzero: ARC_OUTCH=1: only for the dense Qwen3.5 / 3.6 / 3.8 models on one GPU without drafting: "
              "off\n");
      return;
    }
    const GgufTensor& t = T("output_norm.weight");
    if (t.nelements() != (uint64_t)hp.n_embd) return;
    // (|weights| of a norm: the channel of the smallest, the smallest, the next, the median)
    struct Low { int ch = 0; float v = 0, next = 0, mid = 0; };
    auto low = [&](const GgufTensor& n) {
      std::vector<float> w((size_t)hp.n_embd);
      dequant_row(n.type, n.data, hp.n_embd, w.data());
      for (float& x : w) x = std::fabs(x);
      Low l;
      l.ch = (int)(std::min_element(w.begin(), w.end()) - w.begin());
      std::sort(w.begin(), w.end());
      l.v = w[0], l.next = w[1], l.mid = w[w.size() / 2];
      return l;
    };
    const Low o = low(t);
    int norms = 0, same = 0;
    for (int i = 0; i < hp.n_layer; ++i)
      for (const char* n : {".attn_norm.weight", ".post_attention_norm.weight", ".ffn_norm.weight"})
        if (const GgufTensor* x = f_.find("blk." + std::to_string(i) + n); x && x->nelements() == (uint64_t)hp.n_embd)
          ++norms, same += low(*x).ch == o.ch;
    const bool take = o.v < 0.5f * o.mid && o.v < 0.85f * o.next && same * 10 >= norms && norms > 0;
    zlog::eprintf("inferzero: ARC_OUTCH=1: channel %d, |output_norm| %.2f of the median, %.2f of the next smallest, "
                  "the smallest in %d of %d layer norms: %s\n", o.ch, o.v / o.mid, o.v / o.next, same, norms,
                  take ? "kept exact" : "no outlier, off");
    if (take) outch_ = o.ch;
  }

  // column outch_ of the named matrices' rows, one after another, as the GGUF has them; N: the product's rows (its
  // padding rows 0)
  void outch_col(GpuWeight& w, const std::vector<std::string>& names) {
    if (!w.N) return;
    if (w.K != hp.n_embd) throw std::runtime_error("ARC_OUTCH: " + names[0] + " does not read the residual");
    std::vector<float> col((size_t)w.N, 0.0f);
    size_t r0 = 0;
    for (const std::string& n : names) {
      const GgufTensor& t = mat(T(n));
      const int rows = (int)t.dims[1];
      if ((int)t.dims[0] != w.K || r0 + rows > col.size())
        throw std::runtime_error("ARC_OUTCH: unexpected tensor shape: " + n);
      // (only the superblock of 256 values that holds the channel is decoded: every type's blocks divide it)
      const size_t rb = t.nbytes / (size_t)rows, sb = rb / (size_t)(w.K / 256);
#pragma omp parallel for
      for (int r = 0; r < rows; ++r) {
        float v[256];
        dequant_row(t.type, t.data + (size_t)r * rb + (size_t)(outch_ / 256) * sb, 256, v);
        col[r0 + (size_t)r] = v[outch_ % 256];
      }
      r0 += (size_t)rows;
    }
    w.outch = buf(col.size() * 4, col.data());
  }

  // after load_weights and alloc_buffers
  void outch_init() {
    if (outch_ < 0) return;
    for (size_t i = 0; i < layers_.size(); ++i) {
      Layer& L = layers_[i];
      const std::string p = "blk." + std::to_string(i) + ".";
      const std::string q = p + "attn_qkv.weight", z = p + "attn_gate.weight", a = p + "ssm_alpha.weight",
                        b = p + "ssm_beta.weight";
      outch_col(L.qkv, {q});
      outch_col(L.z, {z});
      outch_col(L.ab, {a, b});
      if (L.qz.raw) outch_col(L.qz, L.qz_ab ? std::vector<std::string>{q, z, a, b} : std::vector<std::string>{q, z});
      const std::string wq = p + "attn_q.weight", wk = p + "attn_k.weight", wv = p + "attn_v.weight";
      outch_col(L.wq, L.wk.N   ? std::vector<std::string>{wq}
                      : L.wv.N ? std::vector<std::string>{wq, wk}
                               : std::vector<std::string>{wq, wk, wv});
      outch_col(L.wk, {wk});
      outch_col(L.wv, {wv});
      const std::string g = p + "ffn_gate.weight", u = p + "ffn_up.weight";
      outch_col(L.gate, L.up.N ? std::vector<std::string>{g} : std::vector<std::string>{g, u});
      outch_col(L.up, {u});
    }
    outch_col(lm_head_, {f_.find("output.weight") ? "output.weight" : "token_embd.weight"});
    outch_kept_ = buf((size_t)(max_chunk + 16) * 4);
    set_last_arg(k_rmsnorm_, outch_kept_);
    k_outch_ = kernel("ops", "", "outch_add");
  }

  // a product's part that its int8 rows left out: C[m][n] += kept[m] * column[n], after linear's launch
  void outch_add(const GpuWeight& w, cl_mem C, int ldc, int c_off, int acc) {
    if (acc > 1) throw std::logic_error("ARC_OUTCH: a product with a fused epilogue");
    const int N = w.N;
    set_args(k_outch_, 0, C, ldc, c_off, w.outch, outch_kept_, N);
    size_t gws[2] = {(size_t)N, (size_t)cur_T_};
    run("outch_add", k_outch_, 2, gws, nullptr);
  }
