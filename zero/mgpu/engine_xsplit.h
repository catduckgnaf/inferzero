// ARC_EXPERT_SPLIT=1 (opt-in): a layer split's experts cut over all its GPUs. Every GPU holds the same slice of every expert
// of every layer: some of its hidden rows, whole superblocks of 256, the up projection's rows and the down projection's columns
// of them. No expert is held twice, so the memory is the same in all. A layer's GPU routes, hands the quantized latent rows and
// the routing's lists to a worker a GPU, and adds the workers' sums up in the GPUs' order (not bit for bit: another order of
// sums than a whole expert's). A worker is a small engine of its own with its own command list, so it serves the stages of a
// prompt that run at once (ARC_PP_PIPE=1) beside its GPU's own stage. For latent experts without a gate in MXFP4 (NemoChonk).
#pragma once

struct Engine::ExpertSplit {
  using Clock = std::chrono::steady_clock;
  static bool on() {
    static const bool v = getenv("ARC_EXPERT_SPLIT") && atoi(getenv("ARC_EXPERT_SPLIT")) != 0;
    return v;
  }
  static constexpr int kParts = 8;  // [aq][asc][tiles][stok][swt][inv][sgate][tstart]
  static constexpr int kEv = 64;
  // (ARC_SPLIT_ASYNC=1, a reply: the stage's GPU runs its own slice on its own queue, and what follows is queued behind
  //  an event that the last worker signals: the stage's thread goes on at once. Jobs in a ring: the next layer's may be
  //  posted while this one runs; its input is written behind this one's sum, so the host buffers are free by then)
  static bool async_on() {
    static const bool v = getenv("ARC_SPLIT_ASYNC") && atoi(getenv("ARC_SPLIT_ASYNC")) != 0;
    return v;
  }
  static bool yield_on() {
    static const bool v = getenv("ARC_SPLIT_YIELD") && atoi(getenv("ARC_SPLIT_YIELD")) != 0;
    return v;
  }
  void yield_stage(int r) {
    if (!yield_on()) return;
    const Worker& w = *workers[r];
    const bool cp = copies();
    auto has_other = [&]() {
      for (size_t s = 0; s < slots.size(); ++s) {
        if ((int)s == r) continue;
        const uint64_t q = slots[s]->seq.load(std::memory_order_acquire);
        const uint64_t d = std::max(w.done[s].load(std::memory_order_acquire),
                                    cp ? w.ran[s].load(std::memory_order_acquire) : uint64_t(0));
        if (q > d) return true;
      }
      return false;
    };
    if (!has_other()) return;
    zrt::sync();
    while (has_other() && !failed.load(std::memory_order_relaxed) && !quit.load(std::memory_order_relaxed))
      _mm_pause();
  }
  struct Job {
    int il = 0, T = 0, Mp = 0, sh = -1;
    ze_event_handle_t ready = nullptr, open = nullptr;  // (open: the stage's queue goes on, nullptr: its thread waits)
    std::atomic<int> left{0};
  };
  static constexpr uint64_t kRing = 8;
  // a stage's hand-off: one job at a time, its input and the workers' sums in host memory
  struct Slot {
    Job ring[kRing];
    ze_event_pool_handle_t open_pool = nullptr;
    std::vector<ze_event_handle_t> opens;
    std::atomic<uint64_t> seq{0};
    int il = 0, T = 0, Mp = 0, sh = -1;  // (sh: the stage whose GPU runs this layer's shared expert beside, ARC_HYBRID)
    ze_event_handle_t ready = nullptr;
    char* in = nullptr;
    float* out = nullptr;  // [worker][chunk x EL]
    cl_mem in_m = nullptr, out_m = nullptr;  // (as the stage's GPU's)
    uint64_t ev_n = 0;
  };
  struct Worker {
    zrt::Dev* dev = nullptr;
    std::unique_ptr<Engine> e;
    int sb = 0, f0 = 0, up = 0;             // (its superblocks of hidden rows, the first of them, an expert's up bytes)
    std::vector<cl_mem> w, tab;             // [layer] (the last one the drafter's, a file of its own)
    std::vector<cl_mem> in_m, out_m;        // [stage]
    cl_mem block = nullptr, view[kParts] = {};  // (a small job's input in one copy)
    std::vector<std::atomic<uint64_t>> done;    // [stage]
    std::thread th;
    Hybrid::Gate gate;
    // (copies(): a chunk's input and sums moved by threads of their own on the copy engine, in buffers a stage, while the
    //  kernels of another stage's chunk run)
    std::vector<std::array<cl_mem, kParts>> bin;  // [stage]
    std::vector<cl_mem> bout;
    std::vector<std::atomic<uint64_t>> fed, ran;
    std::thread in_th, out_th;
  };
  // (ARC_SPLIT_COPY=1)
  static bool copies() {
    static const bool v = getenv("ARC_SPLIT_COPY") && atoi(getenv("ARC_SPLIT_COPY")) != 0;
    return v;
  }
  static ze_command_list_handle_t copy_list(const zrt::Dev& d) {
    uint32_t ng = 0;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, nullptr));
    std::vector<ze_command_queue_group_properties_t> gp(ng);
    for (auto& g : gp) g.stype = ZE_STYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(d.dev, &ng, gp.data()));
    int ord = -1;
    for (uint32_t i = 0; i < ng && ord < 0; ++i)
      if ((gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
          !(gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
        ord = (int)i;
    if (ord < 0) throw std::runtime_error("ARC_SPLIT_COPY: no copy engine");
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)ord, 0, 2 /* in order */, 2 /* asynchronous */, 0};
    ze_command_list_handle_t l = nullptr;
    ZE_CHECK(zeCommandListCreateImmediate(zrt::ctx_of(d), d.dev, &qd, &l));
    return l;
  }
  // a mover's thread: in (the input, once it has come) or out (the sums, once the kernels are done)
  void mover(int r, bool in) {
    Worker& w = *workers[r];
    ze_command_list_handle_t l = nullptr;
    std::vector<uint64_t> seen(slots.size(), 0);
    auto idle = Clock::now();
    for (long spins = 0;; ++spins) {
      if (quit.load(std::memory_order_relaxed)) break;
      for (size_t g = 0; g < slots.size(); ++g) {
        const uint64_t q = in ? slots[g]->seq.load(std::memory_order_acquire) : w.ran[g].load(std::memory_order_acquire);
        if (q == seen[g]) continue;
        seen[g] = q;
        const Slot& s = *slots[g];
        const int T = s.T, Mp = s.Mp;
        if (T <= 8) continue;
        try {
          if (!failed && !l) l = copy_list(*w.dev);
          if (!failed && in) {
            await(s);
            for (int i = 0; i < kParts; ++i)
              ZE_CHECK(zeCommandListAppendMemoryCopy(l, w.bin[g][i]->ptr, w.in_m[g]->ptr + at_b[i], bytes(i, T, Mp), nullptr, 0,
                                                     nullptr));
          } else if (!failed) {
            ZE_CHECK(zeCommandListAppendMemoryCopy(l, w.out_m[g]->ptr + (size_t)r * M * EL * 4, w.bout[g]->ptr,
                                                   (size_t)T * EL * 4, nullptr, 0, nullptr));
          }
          if (l) ZE_CHECK(zeCommandListHostSynchronize(l, UINT64_MAX));
        } catch (const std::exception& x) {
          fail(x.what());
        }
        (in ? w.fed[g] : w.done[g]).store(q, std::memory_order_release);
        idle = Clock::now();
      }
      _mm_pause();
      if (spins % 256 == 0 && Clock::now() - idle > std::chrono::milliseconds(20))
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (l) zeCommandListDestroy(l);
  }
  template <class J>
  void await(const J& s) {
    const auto t0 = Clock::now();
    for (long n = 1;; ++n) {
      const ze_result_t x = zeEventHostSynchronize(s.ready, 0);
      if (x == ZE_RESULT_SUCCESS) return;
      if (x != ZE_RESULT_NOT_READY) ZE_CHECK(x);
      if (quit || failed) throw std::runtime_error("stopped");
      if (n % 4096 == 0 && Clock::now() - t0 > std::chrono::seconds(120))
        throw std::runtime_error("the input did not come within 120 s");
      _mm_pause();
    }
  }
  std::vector<std::unique_ptr<Slot>> slots;
  std::vector<std::unique_ptr<Worker>> workers;  // [stage's GPU]
  int EL = 0, NU = 0, NE = 0, M = 0;
  bool mtp = false;  // (the drafter's experts too)
  size_t at_s[kParts] = {}, at_b[kParts] = {};  // (the parts' places: up to 8 rows, a chunk)
  ze_event_pool_handle_t pool = nullptr;
  std::vector<ze_event_handle_t> evs;  // [stage x kEv]
  std::atomic<bool> quit{false}, failed{false};
  std::string why;
  std::mutex why_mu;

  // (ARC_EXPERT_SPLIT_LOG=1: where a prompt's chunks spend their time; it waits for the GPU between the parts)
  static bool log_on() {
    static const bool v = getenv("ARC_EXPERT_SPLIT_LOG") && atoi(getenv("ARC_EXPERT_SPLIT_LOG")) != 0;
    return v;
  }
  struct Times { double a = 0, b = 0, c = 0, d = 0; long n = 0; };
  std::vector<Times> rw, rs;  // (the same of a reply, no waits added)
  std::vector<Times> tw, ts;  // [worker]: input's wait, copies in, kernels, copy out; [stage]: hand-over, workers, sum
  static double lap(Clock::time_point& t) {
    const auto n = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(n - t).count();
    t = n;
    return ms;
  }
  // (a chunk's sums added on n CPU threads, the stage's GPU reads one, not one a GPU; ARC_EXPERT_SPLIT_HSUM=n, 0 the GPU)
  static int hsum() {
    static const int v = getenv("ARC_EXPERT_SPLIT_HSUM") ? std::clamp(atoi(getenv("ARC_EXPERT_SPLIT_HSUM")), 0, 16) : 6;
    return v;
  }
  void host_sum(Slot& s, int T) const {
    const int W = (int)workers.size(), P = hsum();
    const size_t st = (size_t)M * EL, n = (size_t)T * EL;
    const auto part = [&](int p) {
      constexpr size_t B = 4096;  // (a block of all the parts at a time, in the first cache)
      for (size_t i = n * p / P, e = n * (p + 1) / P; i < e; i += B)
        for (int r = 1; r < W; ++r) {
          float* __restrict x = s.out + i;
          const float* __restrict y = s.out + r * st + i;
          for (size_t j = 0, m = std::min(B, e - i); j < m; ++j) x[j] += y[j];
        }
    };
    std::vector<std::thread> th;
    for (int p = 1; p < P; ++p) th.emplace_back(part, p);
    part(0);
    for (std::thread& t : th) t.join();
  }

  void log_small() {
    if (!log_on() || !rs.size()) return;
    double n = 0, a = 0, b = 0, c = 0;
    for (Times& t : rs) n += t.n, a += t.a, b += t.b, c += t.c, t = Times();
    if (n < 1) return;
    std::string w;
    for (Times& t : rw) {
      char s[80];
      snprintf(s, sizeof s, " | %.0f %.0f %.0f", 1e3 * t.a / std::max(1L, t.n), 1e3 * t.b / std::max(1L, t.n),
               1e3 * t.c / std::max(1L, t.n));
      w += s, t = Times();
    }
    zlog::eprintf("inferzero: ARC_EXPERT_SPLIT, a reply's layers: %.0f, us each: hand-over %.0f, waiting %.0f, sum "
                  "%.0f; a worker's input wait, queueing, kernels:%s\n", n, 1e3 * a / n, 1e3 * b / n, 1e3 * c / n, w.c_str());
  }
  void log_times() {
    if (!log_on()) return;
    for (size_t r = 0; r < workers.size(); ++r)
      zlog::eprintf("inferzero: ARC_EXPERT_SPLIT: worker %zu: %ld chunk layers, ms: input %.0f, copies in %.0f, "
                    "kernels %.0f, copy out %.0f | stage %zu: %ld, hand-over %.0f, workers %.0f, sum %.0f\n",
                    r, tw[r].n, tw[r].a, tw[r].b, tw[r].c, tw[r].d, r, ts[r].n, ts[r].a, ts[r].b, ts[r].c);
  }

  size_t bytes(int i, int T, int Mp) const {
    const size_t n = (size_t)T * NU, tl = T <= 8 ? n : n / 16 + NE + 1;
    const size_t b[kParts] = {(size_t)T * EL, (size_t)Mp * (EL / 32) * 4, (1 + 3 * tl) * 4, n * 4, n * 4, n * 4, (size_t)T * 4,
                              T <= 8 ? 0 : (size_t)(NE + 1) * 4};
    return b[i];
  }
  static void copy(cl_mem s, cl_mem d, size_t so, size_t dof, size_t n) {
    CL_CHECK(clEnqueueCopyBuffer(nullptr, s, d, so, dof, n, 0, nullptr, nullptr));  // (the list is the thread's device's: clrt.h)
  }
  // a second Dev of a stage's GPU, with a command list of its own
  static zrt::Dev* twin(zrt::Dev& a) {
    zrt::Dev* d = new zrt::Dev{};  // (kept until the process ends, as the GPUs' own)
    d->dev = a.dev, d->index = a.index, d->global_mem = a.global_mem, d->integ = a.integ, d->batch_def = a.batch_def;
    d->batch_gpu = a.batch_gpu, d->unord = a.unord, d->zctx = a.zctx, d->zdrv = a.zdrv, d->zctx_iso = a.zctx_iso;
    d->cl_unordered = a.cl_unordered;
    memcpy(d->pci, a.pci, sizeof d->pci);
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)a.q_ord, (uint32_t)a.q_idx,
                               d->cl_unordered ? 0u : 2u /* in order */, 2 /* asynchronous */,
                               getenv("ARC_SPLIT_PRIO") && (atoi(getenv("ARC_SPLIT_PRIO")) & 2) ? 2u /* high */ : 0u};
    ZE_CHECK(zeCommandListCreateImmediate(zrt::ctx_of(*d), d->dev, &qd, &d->cl));
    return d;
  }

  ExpertSplit(const std::string& path, const EngineOptions& o, const std::vector<Engine*>& es, const std::vector<zrt::Dev*>& devs) {
    const Hparams& hp = es[0]->hp;
    const int S = (int)es.size(), Fx = hp.n_ff_exp, fs = Fx / 256;
    EL = hp.n_embd_exp, NU = hp.n_expert_used, NE = hp.n_expert, M = es[0]->max_chunk;
    if (EL <= 0 || hp.expert_gate() || hp.n_ff_exp_pad != Fx || Fx % 256 || EL % 256)
      throw std::runtime_error("latent experts without a gate only");
    int l0 = -1;
    for (int l = 0; l < hp.n_layer; ++l) {
      if (!hp.moe_layer(l)) continue;
      if (l0 < 0) l0 = l;
      for (const char* n : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
        const GgufTensor& t = es[0]->T("blk." + std::to_string(l) + "." + n);
        if (t.type != GGML_MXFP4 || !t.data) throw std::runtime_error("MXFP4 experts only");
      }
    }
    if (l0 < 0) throw std::runtime_error("no experts");
    // the superblocks a GPU: ARC_EXPERT_SPLIT_SB in the order of the GPUs (GPU 0 the last stage), else even, the rest to the
    // last stages
    std::vector<int> sb(S, 0);
    int left = fs;
    if (const char* v = getenv("ARC_EXPERT_SPLIT_SB")) {
      std::vector<int> g;
      for (const char* p = v; *p;) {
        char* q = nullptr;
        g.push_back((int)strtol(p, &q, 10));
        if (q == p) break;
        p = *q ? q + 1 : q;
      }
      if ((int)g.size() != S) throw std::runtime_error("ARC_EXPERT_SPLIT_SB: one number a GPU");
      for (int r = 0; r < S; ++r) sb[r] = std::max(0, g[(r + 1) % S]), left -= sb[r];
      if (left != 0) throw std::runtime_error("ARC_EXPERT_SPLIT_SB: they must add up to " + std::to_string(fs));
    } else {
      for (int r = S - 1; left > 0; r = (r + S - 1) % S) ++sb[r], --left;
    }
    struct Back { zrt::Dev* s; ~Back() { zrt::cur = s; } } back{zrt::cur};
    for (int i = 0; i < kParts; ++i) {
      at_s[i] = i ? at_s[i - 1] + (bytes(i - 1, 8, 16) + 255) / 256 * 256 : 0;
      at_b[i] = i ? at_b[i - 1] + (bytes(i - 1, M, M) + 4095) / 4096 * 4096 : 0;
    }
    const size_t in_b = at_b[kParts - 1] + bytes(kParts - 1, M, M), out_b = (size_t)S * M * EL * 4;
    for (int s = 0; s < S; ++s) {
      auto sl = std::make_unique<Slot>();
      zrt::cur = devs[s];
      sl->in = (char*)zrt::host_alloc(in_b), sl->out = (float*)zrt::host_alloc(out_b);
      sl->in_m = zrt::wrap(sl->in, in_b), sl->out_m = zrt::wrap(sl->out, out_b);
      slots.push_back(std::move(sl));
    }
    for (int r = 0, f0 = 0; r < S; f0 += sb[r], ++r) {
      auto w = std::make_unique<Worker>();
      w->dev = twin(*devs[r]);
      w->sb = sb[r], w->f0 = f0;
      w->w.assign(hp.n_layer + 1, nullptr), w->tab.assign(hp.n_layer + 1, nullptr);
      w->done = std::vector<std::atomic<uint64_t>>(S);
      zrt::cur = w->dev;
      // (an engine of one MoE layer for its kernels and scratch buffers: no context to speak of, a token cache)
      EngineOptions wo = o;
      wo.pp_begin = l0, wo.pp_end = l0 + 1, wo.pp_size = 2;
      wo.mtp = wo.mtp_block = false, wo.mtp_model.clear(), wo.mtp_vocab = 0, wo.dflash.clear();
      wo.ctx = 512, wo.slots = 1, wo.npu = 0, wo.stream_reserve = 0;
      wo.expert_cache_gb = 0.25, wo.expert_cache_pct = 0, wo.expert_ram_gb = 0;
      wo.xs_ff = std::max(1, sb[r]) * 256, wo.xs_worker = true;
      w->e = std::make_unique<Engine>(path, wo);
      if (w->e->max_chunk != M) throw std::runtime_error("the workers' chunk differs");
      for (int s = 0; s < S; ++s)
        w->in_m.push_back(zrt::wrap(slots[s]->in, in_b)), w->out_m.push_back(zrt::wrap(slots[s]->out, out_b));
      w->block = w->e->buf(at_s[kParts - 1] + 256);
      for (int i = 0; i + 1 < kParts; ++i) w->view[i] = w->e->from(w->block, at_s[i]);
      workers.push_back(std::move(w));
    }
    mtp = es[S - 1]->mtp_ext_ && !es[S - 1]->mtp_own_;
    load(es[0], es[S - 1], hp, Fx);
    std::vector<ze_device_handle_t> ds;
    for (zrt::Dev* d : devs) ds.push_back(d->dev);
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, (uint32_t)(S * kEv)};
    ZE_CHECK(zeEventPoolCreate(zrt::ctx, &pd, (uint32_t)ds.size(), ds.data(), &pool));
    for (uint32_t i = 0; i < (uint32_t)(S * kEv); ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* signal: host scope */, 0x4 /* wait: host scope */};
      ze_event_handle_t e = nullptr;
      ZE_CHECK(zeEventCreate(pool, &ed, &e));
      evs.push_back(e);
    }
    tw.resize(S), ts.resize(S), rw.resize(S), rs.resize(S);
    if (copies())
      for (auto& w : workers) {
        zrt::cur = w->dev;
        w->bin.resize(S), w->bout.resize(S);
        for (int s = 0; s < S; ++s) {
          for (int i = 0; i < kParts; ++i) w->bin[s][i] = w->e->buf(bytes(i, M, M) + 64);
          w->bout[s] = w->e->buf((size_t)M * EL * 4);
        }
      }
    for (int r = 0; r < S; ++r) {
      workers[r]->fed = std::vector<std::atomic<uint64_t>>(S), workers[r]->ran = std::vector<std::atomic<uint64_t>>(S);
      if (!copies()) continue;
      workers[r]->in_th = std::thread([this, r] { mover(r, true); });
      workers[r]->out_th = std::thread([this, r] { mover(r, false); });
    }
    if (async_on())
      for (int r = 0; r < S; ++r)
        for (cl_mem t : workers[r]->tab)
          if (t) devs[r]->mems.insert(t);  // (xs_moe: the stage's own slice)
    for (int r = 0; r < S; ++r) workers[r]->th = std::thread([this, r] { work(r); });
    for (int r = 0; r < S; ++r)
      zlog::eprintf("inferzero: ARC_EXPERT_SPLIT: GPU %d hidden rows %d-%d of %d of every expert, %.2f GiB with its worker\n",
                    (r + 1) % S, workers[r]->f0 * 256, (workers[r]->f0 + workers[r]->sb) * 256, Fx,
                    workers[r]->e->gpu_bytes / 1073741824.0);
  }
  // the slices, a layer at a time for all the GPUs: the file is read once
  void load(Engine* ef, Engine* el, const Hparams& hp, int Fx) {
    const int S = (int)workers.size(), fs = Fx / 256, ks = EL / 256;
    std::vector<std::vector<uint8_t>> h(S);
    // (ARC_EXPERT_SPLIT_CACHE=file: the cut slices kept there, for these superblocks a GPU, made at the first load. For tests)
    const char* const bad = "ARC_EXPERT_SPLIT_CACHE: the file is too short or cannot be written";
    const char* cp = getenv("ARC_EXPERT_SPLIT_CACHE");
    std::string cf;
    if (cp && *cp) {
      cf = cp;
      for (const auto& w : workers) cf += "." + std::to_string(w->sb);
    }
    FILE* rd = cf.empty() ? nullptr : fopen(cf.c_str(), "rb");
    FILE* wr = cf.empty() || rd ? nullptr : fopen((cf + ".part").c_str(), "wb");
    struct Close { FILE *&r, *&w; ~Close() { if (r) fclose(r); if (w) fclose(w); } } close_files{rd, wr};
    if (rd) zlog::eprintf("inferzero: ARC_EXPERT_SPLIT: slices from %s\n", cf.c_str());
    FILE *const rd0 = rd, *const wr0 = wr;
    for (int l = 0; l < hp.n_layer + (mtp ? 1 : 0); ++l) {
      const bool dr = l == hp.n_layer;
      if (!dr && !hp.moe_layer(l)) continue;
      Engine* const e0 = dr ? el : ef;
      FILE *const rd = dr ? nullptr : rd0, *const wr = dr ? nullptr : wr0;  // (the drafter's: cut at every load)
      const std::string p = "blk." + std::to_string(l) + ".";
      const GgufTensor &u = e0->T(p + "ffn_up_exps.weight"), &d = e0->T(p + "ffn_down_exps.weight");
      const size_t bb = gguf_sb_bytes(u.type), bp = raw_padded_sb_bytes(u.type);
      std::vector<size_t> xb(S);
      for (int r = 0; r < S; ++r) {
        Worker& w = *workers[r];
        w.up = (int)((size_t)w.sb * 256 * ks * bp);
        xb[r] = (w.up + (size_t)EL * w.sb * bp + 4095) / 4096 * 4096;
        h[r].resize(xb[r] * NE);
      }
      std::vector<std::thread> th;
      std::atomic<int> next{0};
      if (rd)
        for (int r = 0; r < S; ++r)
          if (fread(h[r].data(), 1, h[r].size(), rd) != h[r].size()) throw std::runtime_error(bad);
      for (int t = 0; !rd && t < 16; ++t)
        th.emplace_back([&] {
          for (int x; (x = next++) < NE;) {
            const uint8_t* us = u.data + (size_t)x * Fx * ks * bb;
            const uint8_t* ds = d.data + (size_t)x * EL * fs * bb;
            for (int r = 0; r < S; ++r) {
              const Worker& w = *workers[r];
              uint8_t* o = h[r].data() + xb[r] * x;
              const uint8_t* q = us + (size_t)w.f0 * 256 * ks * bb;
              for (size_t i = 0; i < (size_t)w.sb * 256 * ks; ++i) gpu_raw_sb(u.type, q + i * bb, o + i * bp);
              for (int m = 0; m < EL; ++m)
                for (int i = 0; i < w.sb; ++i)
                  gpu_raw_sb(d.type, ds + ((size_t)m * fs + w.f0 + i) * bb, o + w.up + ((size_t)m * w.sb + i) * bp);
            }
          }
        });
      for (std::thread& t : th) t.join();
      for (int r = 0; wr && r < S; ++r)
        if (fwrite(h[r].data(), 1, h[r].size(), wr) != h[r].size()) throw std::runtime_error(bad);
      for (int r = 0; r < S; ++r) {
        Worker& w = *workers[r];
        if (!w.sb) continue;
        zrt::cur = w.dev;
        w.w[l] = w.e->buf(h[r].size(), h[r].data());
        std::vector<uint64_t> a(NE);
        for (int x = 0; x < NE; ++x) a[x] = (uint64_t)(uintptr_t)w.w[l]->ptr + xb[r] * x;
        w.tab[l] = w.e->buf(a.size() * 8, a.data());
      }
    }
    if (wr) {
      const bool ok = fclose(wr) == 0;
      wr = nullptr;
      if (!ok || rename((cf + ".part").c_str(), cf.c_str()) != 0) throw std::runtime_error(bad);
    }
  }
  void fail(const char* w) {
    std::lock_guard<std::mutex> lk(why_mu);
    if (!failed.load()) why = w;
    failed = true;
  }
  void work(int r) {
    Worker& w = *workers[r];
    zrt::cur = w.dev;
    std::vector<uint64_t> seen(slots.size(), 0);
    auto idle = Clock::now();
    for (long spins = 0;; ++spins) {
      if (quit.load(std::memory_order_relaxed)) return;
      bool any = false;
      for (size_t s = 0; s < slots.size(); ++s) {
        if (slots[s]->seq.load(std::memory_order_acquire) == seen[s]) continue;
        const uint64_t q = seen[s] + 1;
        Job& j = slots[s]->ring[q % kRing];
        const bool ce = j.T > 8 && copies();
        if (ce && w.fed[s].load(std::memory_order_acquire) != q) continue;
        any = true;
        seen[s] = q;
        if (!failed.load() && !(j.open && r == (int)s)) {
          try {
            job(w, j, (int)s, r);
          } catch (const std::exception& x) {
            fail(x.what());
          } catch (...) {
            fail("unknown error");
          }
        }
        ze_event_handle_t const op = j.open;
        const bool last = op && r != (int)s && j.left.fetch_sub(1, std::memory_order_acq_rel) == 1;
        (ce ? w.ran[s] : w.done[s]).store(q, std::memory_order_release);
        if (last) zeEventHostSignal(op);  // (after a failure too: the stage's queue must not wait for ever)
        idle = Clock::now();
      }
      if (any) continue;
      _mm_pause();  // (a token's layers come every half ms: spin; nothing for 20 ms: sleep)
      if (spins % 256 == 0 && Clock::now() - idle > std::chrono::milliseconds(20))
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  void job(Worker& w, const Job& s, int stage, int r) {
    const int T = s.T, Mp = s.Mp;
    const auto t0 = Clock::now();
    // (ARC_SPLIT_WAIT=1, a reply: queued behind the gate at once. Not on the stage's own GPU nor on the one that runs this
    //  layer's shared expert, whose other queue must go first)
    struct Open { Hybrid::Gate& g; ~Open() { g.open(); } } opened{w.gate};
    const bool gw = T <= 8 && r != stage && r != s.sh && Hybrid::Gate::on() && ++w.gate.jobs > 256;
    if (gw) w.gate.shut();
    const bool ce = T > 8 && copies();  // (its input is on the GPU already, mover)
    const auto arrive = [&] { await(s); };
    if (!gw && !ce) arrive();
    const bool lg = log_on() && T > 8, ls = log_on() && T <= 8;
    auto t1 = Clock::now();
    if (ls) rw[r].a += std::chrono::duration<double, std::milli>(t1 - t0).count(), ++rw[r].n;
    if (lg) tw[r].a += std::chrono::duration<double, std::milli>(t1 - t0).count(), ++tw[r].n;
    Engine& e = *w.e;
    const size_t out = (size_t)r * M * EL * 4;
    e.cur_T_ = T;
    e.h8_last_K_ = -1;
    if (T <= 8) {
      // (one copy of the packed block; the kernels read its parts, the last one writes the sums to host memory)
      copy(w.in_m[stage], w.block, 0, 0, at_s[6] + bytes(6, T, Mp));
      struct Views {
        cl_mem* p[7];
        cl_mem was[7];
        ~Views() { for (int i = 0; i < 7; ++i) *p[i] = was[i]; }
      } v{{&e.aq_, &e.asc_, &e.mtiles_, &e.stok_, &e.swt_, &e.minv_, &e.sgate_}, {}};
      for (int i = 0; i < 7; ++i) v.was[i] = *v.p[i], *v.p[i] = w.view[i];
      e.xs_run(s.il, w.tab[s.il], w.sb * 256, w.up, T, Mp, e.from(w.out_m[stage], out));
    } else if (ce) {
      struct Views {
        cl_mem* p[kParts];
        cl_mem was[kParts];
        ~Views() { for (int i = 0; i < kParts; ++i) *p[i] = was[i]; }
      } v{{&e.aq_, &e.asc_, &e.mtiles_, &e.stok_, &e.swt_, &e.minv_, &e.sgate_, &e.mtstart_}, {}};
      for (int i = 0; i < kParts; ++i) v.was[i] = *v.p[i], *v.p[i] = w.bin[stage][i];
      e.xs_run(s.il, w.tab[s.il], w.sb * 256, w.up, T, Mp, w.bout[stage]);
    } else {
      const cl_mem to[kParts] = {e.aq_, e.asc_, e.mtiles_, e.stok_, e.swt_, e.minv_, e.sgate_, e.mtstart_};
      for (int i = 0; i < kParts; ++i) copy(w.in_m[stage], to[i], at_b[i], 0, bytes(i, T, Mp));
      if (lg) zrt::sync(), tw[r].b += lap(t1);
      e.xs_run(s.il, w.tab[s.il], w.sb * 256, w.up, T, Mp, e.lat_);
      if (lg) zrt::sync(), tw[r].c += lap(t1);
      copy(e.lat_, w.out_m[stage], 0, out, (size_t)T * EL * 4);
    }
    if (ls) rw[r].b += lap(t1);
    if (gw) {
      arrive();
      w.gate.open();
      if (ls) rw[r].a += lap(t1);
    }
    zrt::sync();
    if (ls) rw[r].c += lap(t1);
    if (lg) tw[r].d += lap(t1);
    if (e.profile) e.collect_profile_pub();
  }
  ~ExpertSplit() {
    quit = true;
    for (auto& w : workers)
      for (std::thread* t : {&w->th, &w->in_th, &w->out_th})
        if (t->joinable()) t->join();
    zrt::Dev* const cur = zrt::cur;
    for (auto& w : workers) zrt::cur = w->dev, w->e.reset();
    zrt::cur = cur;
    for (auto& s : slots) {
      for (ze_event_handle_t e : s->opens) zeEventDestroy(e);
      if (s->open_pool) zeEventPoolDestroy(s->open_pool);
    }
    for (ze_event_handle_t e : evs) zeEventDestroy(e);
    if (pool) zeEventPoolDestroy(pool);
  }
};

// a slice of a layer's experts, F hidden rows found through xt: the routing's lists and the quantized latent rows in place, the
// weighted experts' sum into dst, on the routes the plan gives this many rows
inline void Engine::xs_run(int il, cl_mem xt, int F, int up_bytes, int T, int Mp, cl_mem dst) {
  if (F <= 0) {
    fill(dst, (size_t)T * hp.n_embd_exp * 4);
    return;
  }
  struct Slice {  // (the slice's widths, table and offsets, as long as this runs)
    Engine& e;
    int f, p;
    ~Slice() { e.hp.n_ff_exp = f, e.hp.n_ff_exp_pad = p, e.xs_tab_ = nullptr; }
  } slice{*this, hp.n_ff_exp, hp.n_ff_exp_pad};
  hp.n_ff_exp = hp.n_ff_exp_pad = F;
  xs_tab_ = xt, xs_dn_ = up_bytes;
  // (its scratch buffers hold this many rows of this width: a launch past one of them overwrites what lies behind it)
  const size_t n = (size_t)T * hp.n_expert_used, S = (size_t)slots_;
  if (n > S || mh_->size < n * F * 4 || mhq_->size < n * F || mhsc_->size < S * (F / 32) * 4 ||
      my_->size < n * hp.n_embd_exp * 4 || dst->size < (size_t)T * hp.n_embd_exp * 4)
    throw std::runtime_error("ARC_EXPERT_SPLIT: scratch too small for " + std::to_string(T) + " rows of " + std::to_string(F));
  Layer L;
  L.il = il;
  L.ex_type[0] = L.ex_type[1] = L.ex_type[2] = GGML_MXFP4;
  zrt::note_layer = il;
  zrt::note_T = T;
  const gemm::Plan ep = plan_experts(L, T);
  const gemm::ExpertParams& x = ep.ex;
  if (x.rg_tm != 16) throw std::runtime_error("ARC_EXPERT_SPLIT: not with ARC_MOE_RG_TM");
  const auto part = [&](gemm::Route rt, int i) {
    if (rt == gemm::Route::ExpertRg) moe_rg(L, i, Mp, x);
    else if (rt == gemm::Route::ExpertGemm) moe_gemm(L, i, Mp, x);
    else if (rt != gemm::Route::ExpertSmall) throw std::runtime_error("ARC_EXPERT_SPLIT: an unexpected route");
    else if (i == 0) mm_expert_small_gu(L, x, T, Mp, mtiles_, xt);
    else mm_expert_small_dn(L, x, T, mtiles_, xt);
  };
  part(x.gu, 0);
  if (!x.dn_qin) {
    cl_kernel k = kernel("moe", "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) + " -DNU=" +
                                    std::to_string(hp.n_expert_used) + " -DTM=" + std::to_string(x.tm) + lat_route_defs() +
                                    (hp.ffn_relu2 ? hp.relu2_plain ? " -DMOE_RELU2=2" : " -DMOE_RELU2" : ""),
                         "moe_quant");
    int FF = F;
    set_args(k, 0, mh_, FF, slots_, mhq_, mhsc_);
    size_t gws[2] = {(size_t)16 * F / 256, (size_t)x.n}, lws[2] = {16, 1};
    run("moe_quant", k, 2, gws, lws);
  }
  part(x.dn, 2);
  const bool vec = T >= 8;
  cl_kernel k = kernel("moe", "-DMOE_COMBINE_ONLY -DNU=" + std::to_string(hp.n_expert_used), vec ? "moe_combine_vec" : "moe_combine_vec1");
  int Ex = hp.n_embd_exp, z = 3;
  set_args(k, 0, dst, my_, sgate_, my_, minv_, Ex, z);
  const size_t nx = vec ? Ex / 4 : Ex, lx = vec ? 256 : 64;
  size_t gws[2] = {(nx + lx - 1) / lx * lx, (size_t)T}, lws[2] = {lx, 1};
  run("moe_combine", k, 2, gws, lws);
}
// a latent layer's experts over all the GPUs (routed, its rows quantized in aq_), their sum into lat_; false: not split
inline void Engine::xs_yield() { if (xs_) xs_->yield_stage(xs_stage_); }
inline bool Engine::xs_moe(Layer& L, int T, int Mp) {
  if (xs_ && xs_->failed) {
    std::lock_guard<std::mutex> lk(xs_->why_mu);
    throw std::runtime_error("ARC_EXPERT_SPLIT: a GPU's part failed: " + xs_->why);
  }
  if (!xs_ || L.il < 0 || L.il >= hp.n_layer + (xs_->mtp ? 1 : 0)) return false;
  ExpertSplit& x = *xs_;
  ExpertSplit::Slot& s = *x.slots[xs_stage_];
  const bool lg = ExpertSplit::log_on() && T > 8;
  ExpertSplit::Times& tm = x.ts[xs_stage_];
  const bool ls = ExpertSplit::log_on() && T <= 8;
  ExpertSplit::Times& ta = x.rs[xs_stage_];
  if (lg) zrt::sync();
  auto t0 = ExpertSplit::Clock::now();
  s.ready = x.evs[(size_t)xs_stage_ * ExpertSplit::kEv + s.ev_n++ % ExpertSplit::kEv];
  if (T <= 8) {  // (packed into host memory in one launch)
    cl_kernel k = kernel("ops", "", "expert_pack");
    int at[7], n[4];
    for (int i = 0; i < 7; ++i) at[i] = (int)(x.at_s[i] / 4);
    for (int i = 0; i < 4; ++i) n[i] = (int)(x.bytes(i, T, Mp) / 4);
    int TT = T;
    set_args(k, 0, s.in_m, aq_, asc_, mtiles_, stok_, swt_, minv_, sgate_, n[0], at[1], n[1], at[2], n[2], at[3], at[4], at[5],
             n[3], at[6], TT);
    size_t gws = ((size_t)n[0] + n[1] + n[2] + 3 * n[3] + T + 63) / 64 * 64, lws = 64;
    run("moe_route", k, 1, &gws, &lws);
  } else {
    const cl_mem f[ExpertSplit::kParts] = {aq_, asc_, mtiles_, stok_, swt_, minv_, sgate_, mtstart_};
    for (int i = 0; i < ExpertSplit::kParts; ++i) ExpertSplit::copy(f[i], s.in_m, 0, x.at_b[i], x.bytes(i, T, Mp));
  }
  ZE_CHECK(zeEventHostReset(s.ready));
  ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), s.ready, 0, nullptr));
  if (lg) zrt::sync(), tm.a += ExpertSplit::lap(t0), ++tm.n;
  if (ls) ta.a += ExpertSplit::lap(t0), ++ta.n;
  s.il = L.il, s.T = T, s.Mp = Mp, s.sh = hyb_ && L.il < hp.n_layer ? hyb_->sh_who[L.il] : -1;
  const uint64_t q = s.seq.load(std::memory_order_relaxed) + 1;
  for (auto& w : x.workers)  // (its place in the ring is free)
    while (q > ExpertSplit::kRing && w->done[xs_stage_].load(std::memory_order_acquire) < q - ExpertSplit::kRing + 1) _mm_pause();
  ExpertSplit::Job& j = s.ring[q % ExpertSplit::kRing];
  j.il = s.il, j.T = T, j.Mp = Mp, j.sh = s.sh, j.ready = s.ready, j.open = nullptr;
  const int W = (int)x.workers.size();
  if (T <= 8 && ExpertSplit::async_on() && W > 1 && !profile) {
    if (!s.open_pool) {
      ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, 2 * (uint32_t)ExpertSplit::kRing};
      ZE_CHECK(zeEventPoolCreate(zrt::C(), &pd, 1, &zrt::D().dev, &s.open_pool));
      for (uint32_t i = 0; i < 2 * (uint32_t)ExpertSplit::kRing; ++i) {
        ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* host scope */, 0x4};
        ze_event_handle_t e = nullptr;
        ZE_CHECK(zeEventCreate(s.open_pool, &ed, &e));
        s.opens.push_back(e);
      }
    }
    if (getenv("ARC_SPLIT_CHECK")) {  // (a debug stop: what its own slice would read, looked at by the CPU; no expert kernel)
      const ExpertSplit::Worker& c = *x.workers[xs_stage_];
      std::vector<int> tl(1 + 3 * 8);
      std::vector<uint64_t> tb(hp.n_expert);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, c.tab[L.il], CL_TRUE, 0, tb.size() * 8, tb.data(), 0, nullptr, nullptr));
      const uint64_t w0 = (uint64_t)(uintptr_t)c.w[L.il]->ptr;
      zlog::eprintf("ARC_SPLIT_CHECK: layer %d, %d rows: %d tiles, experts %d %d %d; table %llx .. %llx, slices %llx + %llx; "
                    "stage tables %p in mems %d, worker's %p; aq %p mh %p my %p mhq %p mtiles %p lat %p out %p; kernels indirect\n",
                    L.il, T, tl[0], tl[1], tl[4], tl[7], (unsigned long long)tb[0], (unsigned long long)tb.back(),
                    (unsigned long long)w0, (unsigned long long)c.w[L.il]->size, (void*)(tabs_ ? tabs_->ptr : nullptr),
                    (int)zrt::D().mems.count(tabs_), (void*)c.e->tabs_->ptr, (void*)aq_->ptr, (void*)mh_->ptr, (void*)my_->ptr,
                    (void*)mhq_->ptr, (void*)mtiles_->ptr, (void*)lat_->ptr, (void*)s.out_m->ptr);
      const uint64_t seek[] = {0xe9078d8db000, 0xe922d6c6f000, 0xe9224604e000, 0xe907ccb68000, 0xe902be5fa000};
      const auto look = [&](const char* what, size_t r, size_t l, const ZMem* m) {
        if (!m || !m->ptr) return;
        const uint64_t p0 = (uint64_t)(uintptr_t)m->ptr & 0xffffffffffffull;
        for (uint64_t f : seek)
          if (f >= p0 && f < p0 + m->size)
            zlog::eprintf("ARC_SPLIT_CHECK: %llx is in %s of worker %zu, layer %zu: %llx + %zx\n", (unsigned long long)f, what, r, l,
                          (unsigned long long)p0, m->size);
      };
      for (size_t r = 0; r < x.workers.size(); ++r) {
        uint64_t lo = ~0ull, hi = 0;
        for (size_t l = 0; l < x.workers[r]->w.size(); ++l) {
          const ZMem* m = x.workers[r]->w[l];
          look("the slices", r, l, m);
          if (m) lo = std::min(lo, (uint64_t)(uintptr_t)m->ptr), hi = std::max(hi, (uint64_t)(uintptr_t)m->ptr + m->size);
        }
        zlog::eprintf("ARC_SPLIT_CHECK: worker %zu slices %llx .. %llx\n", r, (unsigned long long)lo, (unsigned long long)hi);
        size_t k = 0;
        for (const ZMem* m : x.workers[r]->dev->mems) look("a buffer (worker's list)", r, k++, m);
      }
      for (int g = 0; g < (int)x.workers.size(); ++g) {
        size_t k = 0;
        for (const ZMem* m : zrt::devs[g]->mems) look("a buffer (GPU's list)", (size_t)g, k++, m);
      }
      throw std::runtime_error("ARC_SPLIT_CHECK: stopped before the experts");
    }
    ze_event_handle_t op = s.opens[q % s.opens.size()];
    ZE_CHECK(zeEventHostReset(op));
    j.left.store(W - 1, std::memory_order_relaxed);
    j.open = op;
    s.seq.store(q, std::memory_order_release);
    // (its own slice by this engine's kernels, from the rows and lists where they are; its own small buffers hold 8 rows of
    //  any slice. Of the worker only the table, known to this list too: a buffer another list made is no argument here)
    const ExpertSplit::Worker& w = *x.workers[xs_stage_];
    xs_run(L.il, w.tab[L.il], w.sb * 256, w.up, T, Mp, from(s.out_m, (size_t)xs_stage_ * x.M * x.EL * 4));
    ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &op));
    cl_kernel k = kernel("ops", "", "expert_sum");
    int WW = W, stride = x.M * x.EL, EE = x.EL;
    set_args(k, 0, lat_, s.out_m, WW, stride, EE);
    size_t gws[2] = {(size_t)EE, (size_t)T};
    run("moe_combine", k, 2, gws, nullptr);
    return true;
  }
  s.seq.store(q, std::memory_order_release);
  for (auto& w : x.workers)
    for (long n = 1; w->done[xs_stage_].load(std::memory_order_acquire) < q; ++n) {
      _mm_pause();
      if (T > 8 && n % 1024 == 0) std::this_thread::yield();
    }
  if (x.failed) {
    std::lock_guard<std::mutex> lk(x.why_mu);
    throw std::runtime_error("ARC_EXPERT_SPLIT: a GPU's part failed: " + x.why);
  }
  if (lg) tm.b += ExpertSplit::lap(t0);
  if (ls) ta.b += ExpertSplit::lap(t0);
  if (T > 8 && ExpertSplit::hsum() > 0) {
    x.host_sum(s, T);
    ExpertSplit::copy(s.out_m, lat_, 0, 0, (size_t)T * x.EL * 4);
    zrt::sync();  // (the workers write their next sums there)
    if (lg) tm.c += ExpertSplit::lap(t0);
    return true;
  }
  cl_kernel k = kernel("ops", "", "expert_sum");
  int WW = W, stride = x.M * x.EL, EE = x.EL;
  set_args(k, 0, lat_, s.out_m, WW, stride, EE);
  size_t gws[2] = {(size_t)EE, (size_t)T};
  run("moe_combine", k, 2, gws, nullptr);
  if (lg) zrt::sync(), tm.c += ExpertSplit::lap(t0);
  if (ls) ta.c += ExpertSplit::lap(t0);
  return true;
}
