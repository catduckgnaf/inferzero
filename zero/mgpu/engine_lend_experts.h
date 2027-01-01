// The layer split's routed experts in slices (ARC_EXPERT_SPLIT=1, opt-in, issue #341). In a layer split the GPU that
// owns a layer runs its routed experts alone. Here every GPU holds the same slice of every expert of every layer: some
// of its hidden rows in whole superblocks of 256, the up projection's rows and the down projection's columns of them
// (lend_rules.h, How::Slices). No expert is held twice, and no stage holds experts of its own. A layer's GPU routes,
// puts the quantized latent rows and the routing's lists into host memory, a worker on every GPU runs its slice with the
// kernels a whole expert takes, and the layer's GPU adds the workers' sums in the GPUs' order.
//
// Not bit for bit: an expert's sum over its hidden rows is added in another order than one GPU adds it. The order is
// fixed, so the same run gives the same text twice. ARC_HYBRID=1 keeps its promise of the same bits because this has a
// switch of its own; the two share the exchange (Engine::Exchange, engine_lend.h): the time limit (ARC_TP_TIMEOUT), the
// first failure, the events, the wait for a job's input.
//
// What it costs: a worker is a small engine of its own on its GPU, with a command list of its own, so that it serves the
// stages of a prompt that run at once (ARC_PP_PIPE=1) beside its GPU's own stage. Its jobs then queue behind that
// stage's kernels: replies are faster, long prompts with ARC_PP_PIPE=1 slower (#341: 13 to 24 % at 60K tokens).
//
// No way back at run time: the stages hold no experts, so a worker that throws, or gives no answer within the limit,
// fails the request and every one after it, and the model has to be loaded again. What can be known before the load
// (the model's experts, the GPUs' drivers) is checked there, with one line and a load as without the switch.
// The first version: latent experts without a gate in MXFP4 (NemoChonk's).
// ARC_EXPERT_SPLIT_SHARES=a,b,...: GPU g's share of the hidden rows (default: by the GPUs' memory; 0: it holds none).
// ARC_EXPERT_SPLIT_LOG=1: where the time goes, a line a run (it waits for the GPU between a chunk's parts).
#pragma once
#include <mutex>

struct Engine::ExpertSplit : Engine::Exchange {
  static bool on() {
    static const bool v = getenv("ARC_EXPERT_SPLIT") && atoi(getenv("ARC_EXPERT_SPLIT")) != 0;
    return v;
  }
  static bool log_on() {
    static const bool v = getenv("ARC_EXPERT_SPLIT_LOG") && atoi(getenv("ARC_EXPERT_SPLIT_LOG")) != 0;
    return v;
  }
  static constexpr int kParts = 8;  // [aq][asc][tiles][stok][swt][inv][sgate][tstart]
  static constexpr int kEv = 64;    // (a stage's events, as a ring)
  static constexpr int kSumThreads = 6;  // (a chunk's sums are added by the CPU: the stage's GPU reads one sum, not one a GPU)
  // (a worker engine beside its slices: its layer's weights, buffers and kernels. A dry load counts 2.1 GiB for it,
  //  an expert cache it never fills among them, so the plan takes this)
  static constexpr size_t kWorkerBytes = (size_t)1 << 30;  // (0.83-0.90 GiB measured at chunks of 2,048)

  // ---- before the load: no GPU work, only the file's header
  struct Plan {
    bool on = false;
    std::string why;         // (why not, for the one line)
    lend_rules::Experts x;   // (every layer's: they are all alike)
    int l0 = -1, block = 0;  // (the first layer with routed experts; a superblock's bytes on the GPU)
    std::vector<int> layers;
    std::vector<int> sb;          // [stage]: its GPU's superblocks of hidden rows
    std::vector<size_t> reserve;  // [stage]: its GPU's slices and worker, in bytes
  };
  // GPU g's share by the stage it runs (stage r is on GPU (r + 1) % S, PpEngine::gpu_of)
  // (def: the shares by stage where none are given: the GPUs' memory, so a larger card takes the odd superblocks)
  static std::vector<double> shares(int S, const std::vector<double>& def) {
    std::vector<double> sh(S, 1.0), v;
    const char* s = getenv("ARC_EXPERT_SPLIT_SHARES");
    if (!s) return (int)def.size() == S ? def : sh;
    for (const char* p = s; *p;) {
      char* q = nullptr;
      v.push_back(strtod(p, &q));
      if (q == p || (*q && *q != ',')) throw std::runtime_error("ARC_EXPERT_SPLIT_SHARES: numbers with commas between them");
      p = *q ? q + 1 : q;
    }
    if ((int)v.size() != S) throw std::runtime_error("ARC_EXPERT_SPLIT_SHARES: one share a GPU");
    for (int r = 0; r < S; ++r) {
      const double x = v[(r + 1) % S];
      if (!std::isfinite(x) || x < 0) throw std::runtime_error("ARC_EXPERT_SPLIT_SHARES: shares from 0 up");
      sh[r] = x;
    }
    return sh;
  }
  // whether this model's experts go into slices on S GPUs, and what each GPU then holds (probe() adds what only an
  // engine knows)
  static Plan plan(const std::string& path, int S, const std::vector<double>& def = {}) {
    Plan p;
    if (!on()) return p;
    try {
      if (S < 2 || S > 32) throw std::runtime_error("it takes 2 to 32 GPUs");
      GgufFile g(path);
      const std::string a = g.get_str("general.architecture");
      const int latent = (int)g.get_int(a + ".moe_latent_size", 0);
      for (int l = 0; l < 1024; ++l) {  // (by the tensors' names: a model's block count has more than one key)
        const std::string b = "blk." + std::to_string(l) + ".";
        const GgufTensor *u = g.find(b + "ffn_up_exps.weight"), *d = g.find(b + "ffn_down_exps.weight");
        if (!u && !d) continue;
        lend_rules::Experts x;
        if (u && d && u->dims.size() == 3 && d->dims.size() == 3) {
          x.latent = (int)u->dims[0] == latent ? latent : 0;
          x.hidden = (int)u->dims[1], x.count = (int)u->dims[2];
          if ((int)d->dims[0] != x.hidden || (int)d->dims[1] != x.latent || (int)d->dims[2] != x.count) x.hidden = 0;
          x.gate = g.find(b + "ffn_gate_exps.weight") != nullptr;
          x.mxfp4 = u->type == GGML_MXFP4 && d->type == GGML_MXFP4;
        }
        if (x.count < 1 || x.hidden < 1)
          throw std::runtime_error("experts in another form than an up and a down matrix by expert: not yet");
        for (const char* n : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
          const lend_rules::Rule* rule = lend_rules::find(b + n);
          if (!rule || rule->how != lend_rules::How::Slices) throw std::runtime_error("no rule for its experts");
        }
        if (const char* w = lend_rules::slices_why(x)) throw std::runtime_error(w);
        if (p.layers.empty()) p.x = x, p.l0 = l;
        else if (x.latent != p.x.latent || x.hidden != p.x.hidden || x.count != p.x.count)
          throw std::runtime_error("layers whose experts differ in size: not yet");
        p.layers.push_back(l);
      }
      if (p.layers.empty()) throw std::runtime_error(lend_rules::slices_why({}));
      p.sb = lend_rules::slices(p.x.hidden / 256, shares(S, def));
      if (p.sb.empty()) throw std::runtime_error("ARC_EXPERT_SPLIT_SHARES: a share above 0");
      p.block = raw_padded_sb_bytes(GGML_MXFP4);
      for (int r = 0; r < S; ++r)
        p.reserve.push_back(lend_rules::slice_bytes(p.x, p.sb[r], p.block) * p.layers.size() + kWorkerBytes);
      p.on = true;
    } catch (const std::exception& e) {
      p = Plan();
      p.why = e.what();
    }
    return p;
  }
  // A dry load of a worker on the current GPU: whether one can be made for this model and these options
  static void probe(const std::string& path, const EngineOptions& o, Plan& p) {
    if (!p.on) return;
    try {
      int big = 0;
      for (int r = 1; r < (int)p.sb.size(); ++r)
        if (p.sb[r] > p.sb[big]) big = r;
      EngineOptions wo = worker_options(o, p, big);
      wo.dry = true;
      const Engine e(path, wo);  // (throws where a worker cannot be made)
    } catch (const std::exception& x) {
      p = Plan();
      p.why = x.what();
    }
  }
  // a GPU's worker: an engine of one layer with routed experts for its kernels and scratch buffers, no context to
  // speak of, a few cache slots for the table's sake
  static EngineOptions worker_options(const EngineOptions& o, const Plan& p, int r) {
    EngineOptions wo = o;
    wo.pp_begin = p.l0, wo.pp_end = p.l0 + 1, wo.pp_size = 2;
    wo.mtp = wo.mtp_block = false, wo.mtp_model.clear(), wo.mtp_vocab = 0, wo.dflash.clear();
    wo.ctx = 512, wo.slots = 1, wo.npu = 0, wo.stream_reserve = 0;
    wo.expert_cache_gb = 0.25, wo.expert_cache_pct = 0, wo.expert_ram_gb = 0, wo.expert_ram_auto = false;
    wo.xs_stage = false, wo.xs_reserve = 0;
    wo.xs_ff = std::max(1, p.sb[r]) * 256, wo.xs_worker = true;
    return wo;
  }
  // a stage's options: no experts of its own (a few cache slots), its GPU's slices and worker counted in its plan.
  // The last stage keeps whole scratch buffers: it may hold an MTP block's experts
  static void stage_options(EngineOptions& so, const Plan& p, int r, int S) {
    so.xs_stage = true, so.xs_reserve = p.reserve[r];
    so.expert_cache_gb = 0.25, so.expert_cache_pct = 0, so.expert_ram_gb = 0, so.expert_ram_auto = false;
    if (r + 1 < S) so.xs_ff = 256;
  }

  // ---- the exchange
  // a stage's hand-off: one job at a time, its input and the workers' sums in host memory
  struct Slot {
    std::atomic<uint64_t> seq{0};
    int il = 0, T = 0, Mp = 0;  // (the job: written before seq)
    int tm = 0;                 // (the stage's plan of it: the slots a tile and the fused two-pass form; a worker
    bool q2f = false;           //  whose plan differs would read the lists wrongly, so it checks)
    ze_event_handle_t ready = nullptr;  // (signalled by the stage's last copy of the input)
    char* in = nullptr;
    float* out = nullptr;                    // [worker][chunk x EL]
    cl_mem in_m = nullptr, out_m = nullptr;  // (as the stage's GPU's)
    uint64_t ev_n = 0;
  };
  struct Worker {
    zrt::Dev* dev = nullptr;
    std::unique_ptr<Engine> e;
    int sb = 0, f0 = 0, up = 0;      // (its superblocks of hidden rows, the first of them, an expert's up bytes)
    std::vector<cl_mem> w, tab;      // [layer]
    std::vector<cl_mem> in_m, out_m;  // [stage] (the stages' host buffers, as this GPU's)
    cl_mem block = nullptr, view[kParts] = {};  // (a small job's input in one copy)
    std::vector<std::atomic<uint64_t>> done;    // [stage]
    std::thread th;
  };
  std::vector<std::unique_ptr<Slot>> slots;      // [stage]
  std::vector<std::unique_ptr<Worker>> workers;  // [stage's GPU]
  int EL = 0, NU = 0, NE = 0, M = 0;
  bool two = false;  // (two-pass activations, Precise mode: the residual's rows and scales go over as well)
  size_t at_2[2] = {};  // (their places in a stage's host buffer, behind the eight parts)
  // one copy of a packed block; else the parts one by one (two passes: the kernels find the residual by an offset
  // of the engine's own buffers)
  bool packed(int T) const { return T <= 8 && !two; }
  size_t at_s[kParts] = {}, at_b[kParts] = {};  // (the parts' places: up to 8 rows, a chunk)
  std::atomic<bool> live{false};
  double load_s = 0;

  struct Times {
    double a = 0, b = 0, c = 0, d = 0;
    long n = 0;
  };
  std::vector<Times> tw, ts;  // [worker]: input's wait, copies in, kernels, copy out; [stage]: hand-over, workers, sum
  std::vector<Times> rw, rs;  // (the same of a reply's passes, no waits added)
  static double lap(Clock::time_point& t) {
    const auto n = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(n - t).count();
    t = n;
    return ms;
  }
  void log_small() {
    if (!log_on() || rs.empty()) return;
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
    zlog::eprintf("inferzero: ARC_EXPERT_SPLIT=1, a reply's layers: %.0f, us each: hand-over %.0f, waiting %.0f, sum "
                  "%.0f; a worker's input wait, queueing, kernels:%s\n", n, 1e3 * a / n, 1e3 * b / n, 1e3 * c / n,
                  w.c_str());
  }
  void log_times() {
    if (!log_on()) return;
    for (size_t r = 0; r < workers.size(); ++r)
      zlog::eprintf("inferzero: ARC_EXPERT_SPLIT=1: worker %zu: %ld chunk layers, ms: input %.0f, copies in %.0f, "
                    "kernels %.0f, copy out %.0f | stage %zu: %ld, hand-over %.0f, workers %.0f, sum %.0f\n",
                    r, tw[r].n, tw[r].a, tw[r].b, tw[r].c, tw[r].d, r, ts[r].n, ts[r].a, ts[r].b, ts[r].c);
  }
  // (tests: ARC_EXPERT_SPLIT_FAULT_TEST=throw / hang, one worker's part once, after the load)
  const char* fault_once() const {
    static const char* const m = getenv("ARC_EXPERT_SPLIT_FAULT_TEST");
    static std::atomic<bool> fired{false};
    return m && live && !fired.exchange(true) ? m : nullptr;
  }
  static bool fault_hung() {  // (the forced hang leaves its loop on quit)
    const char* m = getenv("ARC_EXPERT_SPLIT_FAULT_TEST");
    return m && !strcmp(m, "hang");
  }

  size_t bytes(int i, int T, int Mp) const {
    const size_t n = (size_t)T * NU, tl = T <= 8 ? n : n / 16 + NE + 1;
    const size_t b[kParts] = {(size_t)T * EL, (size_t)Mp * (EL / 32) * 4, (1 + 3 * tl) * 4, n * 4, n * 4, n * 4,
                              (size_t)T * 4, T <= 8 ? 0 : (size_t)(NE + 1) * 4};
    return b[i];
  }
  // a chunk's sums added by the CPU into worker 0's, in the GPUs' order
  void host_sum(Slot& s, int T) const {
    const int W = (int)workers.size(), P = kSumThreads;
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
  // a second Dev of a stage's GPU, with a command list of its own
  static zrt::Dev* twin(zrt::Dev& a) {
    zrt::Dev* d = new zrt::Dev{};  // (kept until the process ends, as the GPUs' own)
    d->dev = a.dev, d->index = a.index, d->global_mem = a.global_mem, d->integ = a.integ, d->batch_def = a.batch_def;
    d->batch_gpu = a.batch_gpu, d->unord = a.unord, d->zctx = a.zctx, d->zdrv = a.zdrv, d->zctx_iso = a.zctx_iso;
    d->cl_unordered = a.cl_unordered;
    memcpy(d->pci, a.pci, sizeof d->pci);
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)a.q_ord, (uint32_t)a.q_idx,
                               d->cl_unordered ? 0u : 2u /* in order */, 2 /* asynchronous */, 0};
    ZE_CHECK(zeCommandListCreateImmediate(zrt::ctx_of(*d), d->dev, &qd, &d->cl));
    return d;
  }
  // why these GPUs cannot share the experts, or null (before the stages load: after it there is no way back)
  static const char* devs_why(const std::vector<zrt::Dev*>& devs) {
    for (zrt::Dev* d : devs) {
      if (d->zctx_iso) return "ARC_PP_XRAM=1: the GPUs share no host memory";
      if (zrt::ctx_of(*d) != zrt::ctx) return "the GPUs are on different drivers: no shared host memory";
    }
    return nullptr;
  }

  // ---- load
  // es: the split's engines in layer order; devs[r]: the GPU of stage r
  ExpertSplit(const std::string& path, const EngineOptions& o, const Plan& p, const std::vector<Engine*>& es,
              const std::vector<zrt::Dev*>& devs) {
    const Hparams& hp = es[0]->hp;
    const int S = (int)es.size(), Fx = hp.n_ff_exp;
    EL = hp.n_embd_exp, NU = hp.n_expert_used, NE = hp.n_expert, M = es[0]->max_chunk;
    if (const char* w = devs_why(devs)) throw std::runtime_error(w);
    if (!p.on || (int)p.sb.size() != S || EL != p.x.latent || Fx != p.x.hidden || NE != p.x.count ||
        hp.expert_gate() || hp.n_ff_exp_pad != Fx)
      throw std::runtime_error("the model's experts are not as its file's header said");
    for (Engine* e : es) M = std::max(M, e->max_chunk);  // (unlike cards may take prompt chunks of different sizes)
    struct Back {
      zrt::Dev* s;
      ~Back() { zrt::cur = s; }
    } back{zrt::cur};
    for (int i = 0; i < kParts; ++i) {
      at_s[i] = i ? at_s[i - 1] + (bytes(i - 1, 8, 16) + 255) / 256 * 256 : 0;
      at_b[i] = i ? at_b[i - 1] + (bytes(i - 1, M, M) + 4095) / 4096 * 4096 : 0;
    }
    two = es[0]->q2mm_;
    for (Engine* e : es)
      if (e->q2mm_ != two) throw std::runtime_error("the stages differ in their activation passes");
    at_2[0] = at_b[kParts - 1] + (bytes(kParts - 1, M, M) + 4095) / 4096 * 4096;
    at_2[1] = at_2[0] + (bytes(0, M, M) + 4095) / 4096 * 4096;
    const size_t in_b = at_2[1] + bytes(1, M, M), out_b = (size_t)S * M * EL * 4;
    for (int s = 0; s < S; ++s) {
      auto sl = std::make_unique<Slot>();
      zrt::cur = devs[s];
      sl->in = (char*)zrt::host_alloc(in_b), sl->out = (float*)zrt::host_alloc(out_b);
      sl->in_m = zrt::wrap(sl->in, in_b), sl->out_m = zrt::wrap(sl->out, out_b);
      slots.push_back(std::move(sl));
    }
    try {
      for (int r = 0, f0 = 0; r < S; f0 += p.sb[r], ++r) {
        auto w = std::make_unique<Worker>();
        w->dev = twin(*devs[r]);
        w->sb = p.sb[r], w->f0 = f0;
        w->w.assign(hp.n_layer, nullptr), w->tab.assign(hp.n_layer, nullptr);
        w->done = std::vector<std::atomic<uint64_t>>(S);
        zrt::cur = w->dev;
        EngineOptions wo = worker_options(o, p, r);
        wo.chunk = M;  // (it serves every stage: the largest chunk of them)
        w->e = std::make_unique<Engine>(path, wo);
        if (w->e->q2mm_ != two) throw std::runtime_error("a worker's activation passes differ from the stages'");
        if (w->e->max_chunk != M)
          throw std::runtime_error("a worker's chunk is " + std::to_string(w->e->max_chunk) + ", not " +
                                   std::to_string(M));
        for (int s = 0; s < S; ++s)
          w->in_m.push_back(zrt::wrap(slots[s]->in, in_b)), w->out_m.push_back(zrt::wrap(slots[s]->out, out_b));
        w->block = w->e->buf(at_s[kParts - 1] + 256);
        for (int i = 0; i + 1 < kParts; ++i) w->view[i] = w->e->from(w->block, at_s[i]);
        workers.push_back(std::move(w));
      }
      const auto t0 = Clock::now();
      load(*es[0], p);
      load_s = seconds(t0);
      make_events(devs, (uint32_t)(S * kEv));
      tw.resize(S), ts.resize(S), rw.resize(S), rs.resize(S);
      for (int r = 0; r < S; ++r) workers[r]->th = std::thread([this, r] { work(r); });
    } catch (...) {
      join();
      free_all();
      throw;
    }
    live = true;
    zlog::eprintf("inferzero: ARC_EXPERT_SPLIT=1: the routed experts of %zu layers in slices on %d GPUs: faster "
                  "replies, slower long prompts with ARC_PP_PIPE=1; not bit for bit (the slices cut and copied in "
                  "%.0f s)\n", p.layers.size(), S, load_s);
    for (int r = 0; r < S; ++r) {
      const size_t took = workers[r]->e->gpu_bytes;
      zlog::eprintf("inferzero: ARC_EXPERT_SPLIT=1: GPU %d hidden rows %d-%d of %d of every expert, %.2f GiB with its "
                    "worker%s\n", workers[r]->dev->index, workers[r]->f0 * 256,
                    (workers[r]->f0 + workers[r]->sb) * 256 - 1, Fx, took / 1073741824.0,
                    took > p.reserve[r] ? " (more than its plan kept)" : "");
    }
  }
  // the slices, a layer at a time for all the GPUs: the file is read once
  void load(Engine& ef, const Plan& p) {
    const int S = (int)workers.size(), Fx = p.x.hidden, fs = Fx / 256, ks = EL / 256;
    std::vector<std::vector<uint8_t>> h(S);
    for (const int l : p.layers) {
      if (l >= ef.hp.n_layer) continue;  // (an MTP block in the model's file: its stage holds its experts whole)
      const std::string b = "blk." + std::to_string(l) + ".";
      const GgufTensor &u = ef.T(b + "ffn_up_exps.weight"), &d = ef.T(b + "ffn_down_exps.weight");
      if (u.type != GGML_MXFP4 || d.type != GGML_MXFP4 || !u.data || !d.data)
        throw std::runtime_error("layer " + std::to_string(l) + ": its experts are not in MXFP4");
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
      for (int t = 0; t < 16; ++t)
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
  }

  // ---- the workers
  void work(int r) {
    Worker& w = *workers[r];
    zrt::cur = w.dev;
    std::vector<uint64_t> seen(slots.size(), 0);
    auto idle = Clock::now();
    for (long spins = 0;; ++spins) {
      if (quit.load(std::memory_order_relaxed)) return;
      bool any = false;
      for (size_t s = 0; s < slots.size(); ++s) {
        const uint64_t q = slots[s]->seq.load(std::memory_order_acquire);
        if (q == seen[s]) continue;
        any = true;
        seen[s] = q;
        if (!failed.load(std::memory_order_acquire)) {
          try {
            if (const char* m = fault_once()) {
              if (strcmp(m, "hang")) throw std::runtime_error("forced fault (ARC_EXPERT_SPLIT_FAULT_TEST)");
              while (!quit) std::this_thread::sleep_for(std::chrono::milliseconds(10));
              return;
            }
            job(w, *slots[s], (int)s, r);
          } catch (const std::exception& x) {
            fail("GPU " + std::to_string(w.dev->index) + ": " + x.what());
          } catch (...) {
            fail("GPU " + std::to_string(w.dev->index) + ": unknown error");
          }
        }
        w.done[s].store(q, std::memory_order_release);
        idle = Clock::now();
      }
      if (any) continue;
      _mm_pause();  // (a token's layers come every half ms: spin; nothing for 20 ms: sleep; for 2 s: sleep longer)
      if (spins % 256 == 0)
        if (const double t = seconds(idle); t > 0.02)
          std::this_thread::sleep_for(std::chrono::microseconds(t > 2 ? 5000 : 200));
    }
  }
  void job(Worker& w, const Slot& s, int stage, int r) {
    const int T = s.T, Mp = s.Mp;
    const auto t0 = Clock::now();
    await_input(s.ready);
    const bool lg = log_on() && T > 8, ls = log_on() && T <= 8;
    auto t1 = Clock::now();
    if (ls) rw[r].a += std::chrono::duration<double, std::milli>(t1 - t0).count(), ++rw[r].n;
    if (lg) tw[r].a += std::chrono::duration<double, std::milli>(t1 - t0).count(), ++tw[r].n;
    Engine& e = *w.e;
    const size_t out = (size_t)r * M * EL * 4;
    e.cur_T_ = T;
    e.h8_last_K_ = -1;
    if (packed(T)) {
      // (one copy of the packed block; the kernels read its parts, the last one writes the sums to host memory)
      copy(w.in_m[stage], w.block, 0, 0, at_s[6] + bytes(6, T, Mp));
      struct Views {
        cl_mem* p[7];
        cl_mem was[7];
        ~Views() {
          for (int i = 0; i < 7; ++i) *p[i] = was[i];
        }
      } v{{&e.aq_, &e.asc_, &e.mtiles_, &e.stok_, &e.swt_, &e.minv_, &e.sgate_}, {}};
      for (int i = 0; i < 7; ++i) v.was[i] = *v.p[i], *v.p[i] = w.view[i];
      e.xs_run(s.il, w.tab[s.il], w.sb * 256, w.up, T, Mp, e.from(w.out_m[stage], out), s.tm, s.q2f);
    } else {
      const cl_mem to[kParts] = {e.aq_, e.asc_, e.mtiles_, e.stok_, e.swt_, e.minv_, e.sgate_, e.mtstart_};
      for (int i = 0; i < kParts; ++i)
        if (const size_t n = bytes(i, T, Mp)) copy(w.in_m[stage], to[i], at_b[i], 0, n);
      if (two) {  // (the residual's rows and scales, where this engine's kernels look for them)
        copy(w.in_m[stage], e.aq_, at_2[0], e.q2_aq_, bytes(0, T, Mp));
        copy(w.in_m[stage], e.asc_, at_2[1], e.q2_sc_, bytes(1, T, Mp));
      }
      if (lg) zrt::sync(), tw[r].b += lap(t1);
      if (T <= 8) {  // (the sums written to host memory by the last kernel)
        e.xs_run(s.il, w.tab[s.il], w.sb * 256, w.up, T, Mp, e.from(w.out_m[stage], out), s.tm, s.q2f);
      } else {
        e.xs_run(s.il, w.tab[s.il], w.sb * 256, w.up, T, Mp, e.lat_, s.tm, s.q2f);
        if (lg) zrt::sync(), tw[r].c += lap(t1);
        copy(e.lat_, w.out_m[stage], 0, out, (size_t)T * EL * 4);
      }
    }
    if (ls) rw[r].b += lap(t1);
    zrt::sync();
    if (ls) rw[r].c += lap(t1);
    if (lg) tw[r].d += lap(t1);
    if (e.profile) e.collect_profile_pub();
  }
  [[noreturn]] void broken() const {
    throw std::runtime_error("ARC_EXPERT_SPLIT=1: a GPU's part of the experts failed (" + why +
                             "); the stages hold no experts of their own: load the model again");
  }
  // every worker has done stage's job q; throws when one failed, or none came for limit_s
  void wait_done(int stage, uint64_t q, bool chunk) {
    const auto t0 = Clock::now();
    for (auto& w : workers)
      for (long n = 1; w->done[stage].load(std::memory_order_acquire) < q; ++n) {
        _mm_pause();
        if (chunk && n % 1024 == 0) std::this_thread::yield();
        if (n % 4096 == 0 && seconds(t0) > limit_s) {
          fail("no answer within " + std::to_string((int)limit_s) + " s from GPU " + std::to_string(w->dev->index));
          throw zrt::GpuWaitError("ARC_EXPERT_SPLIT=1: " + why);
        }
      }
    if (failed.load(std::memory_order_acquire)) broken();
  }

  // false: a worker still runs 10 s later, stuck in its driver (its GPU hangs): this and the engines must stay
  bool join() {
    quit = true;
    const auto t0 = Clock::now();
    bool all = true;
    for (auto& w : workers) {
      if (!w->th.joinable()) continue;
      bool busy = false;  // (a job it has not answered)
      const auto owes = [&] {
        for (size_t s = 0; s < slots.size(); ++s)
          if (w->done[s].load(std::memory_order_acquire) < slots[s]->seq.load(std::memory_order_acquire)) return true;
        return false;
      };
      while ((busy = owes()) && failed && seconds(t0) < 10) std::this_thread::sleep_for(std::chrono::milliseconds(5));
      if (busy && failed && !fault_hung()) w->th.detach(), all = false;
      else w->th.join();
    }
    return all;
  }
  void free_all() {
    zrt::Dev* const cur = zrt::cur;
    for (auto& w : workers) zrt::cur = w->dev, w->e.reset();
    zrt::cur = cur;
    for (auto& s : slots) {
      if (s->in) zrt::mem_free(zrt::ctx, s->in);
      if (s->out) zrt::mem_free(zrt::ctx, s->out);
      s->in = nullptr, s->out = nullptr;
    }
  }
  ~ExpertSplit() {
    if (join()) free_all();
    else
      for (auto& w : workers) (void)w.release();  // (a thread stuck in its GPU's driver still uses them)
  }
};

// A slice of a layer's experts, F hidden rows found through xt: the routing's lists and the quantized latent rows in
// place, the weighted experts' sum into dst, on the routes the plan gives this many rows
inline void Engine::xs_run(int il, cl_mem xt, int F, int up_bytes, int T, int Mp, cl_mem dst, int tm, bool q2f) {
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
    throw std::runtime_error("scratch too small for " + std::to_string(T) + " rows of " + std::to_string(F));
  Layer L;
  L.il = il;
  L.ex_type[0] = L.ex_type[1] = L.ex_type[2] = GGML_MXFP4;
  zrt::note_layer = il;
  zrt::note_T = T;
  const gemm::Plan ep = plan_experts(L, T);
  const gemm::ExpertParams& x = ep.ex;
  if (x.rg_tm != 16) throw std::runtime_error("not with ARC_MOE_RG_TM");
  if (x.tm != tm || x.q2f != q2f)
    throw std::runtime_error("the worker's plan of the experts differs from the stage's: tiles of " +
                             std::to_string(x.tm) + " slots, not " + std::to_string(tm));
  const auto part = [&](gemm::Route rt, int i) {
    if (rt == gemm::Route::ExpertRg) moe_rg(L, i, Mp, x);
    else if (rt == gemm::Route::ExpertGemm) moe_gemm(L, i, Mp, x);
    else if (rt != gemm::Route::ExpertSmall) throw std::runtime_error("an unexpected route for the experts");
    else if (i == 0) mm_expert_small_gu(L, x, T, Mp, mtiles_, xt);
    else mm_expert_small_dn(L, x, T, mtiles_, xt);
  };
  part(x.gu, 0);
  if (!x.dn_qin) {
    // (as layer_moe's quant_h: two passes write the residual behind the values, and the per-16 sums where the down
    //  product takes its min term from them)
    cl_kernel k = kernel("moe", "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) + " -DNU=" +
                                    std::to_string(hp.n_expert_used) + " -DTM=" + std::to_string(x.tm) +
                                    lat_route_defs() +
                                    (q2_ && q2mm_ ? " -DQ2M=" + std::to_string(q2m_hq_) + " -DQ2MS=" +
                                                        std::to_string(q2m_sc_ / 4)
                                                  : std::string()) +
                                    (hp.ffn_relu2 ? hp.relu2_plain ? " -DMOE_RELU2=2" : " -DMOE_RELU2" : "") +
                                    (x.q2dn_mins ? " -DMSUM=" + std::to_string((size_t)slots_ * (F / 16))
                                                 : std::string()),
                         "moe_quant");
    int FF = F;
    set_args(k, 0, mh_, FF, slots_, mhq_, mhsc_);
    if (x.q2dn_mins) set_args(k, 5, msum_);
    size_t gws[2] = {(size_t)16 * F / 256, (size_t)x.n}, lws[2] = {16, 1};
    run("moe_quant", k, 2, gws, lws);
  }
  part(x.dn, 2);
  const bool vec = T >= 8;
  cl_kernel k = kernel("moe", "-DMOE_COMBINE_ONLY -DNU=" + std::to_string(hp.n_expert_used),
                       vec ? "moe_combine_vec" : "moe_combine_vec1");
  int Ex = hp.n_embd_exp, z = 3;
  set_args(k, 0, dst, my_, sgate_, my_, minv_, Ex, z);
  const size_t nx = vec ? Ex / 4 : Ex, lx = vec ? 256 : 64;
  size_t gws[2] = {(nx + lx - 1) / lx * lx, (size_t)T}, lws[2] = {lx, 1};
  run("moe_combine", k, 2, gws, lws);
}
// A latent layer's experts over all the GPUs (routed, its rows quantized in aq_), their sum into lat_; false: not in
// slices (no ARC_EXPERT_SPLIT, or an MTP block's layer, whose experts its stage holds)
inline bool Engine::xs_moe(Layer& L, int T, int Mp, int tm, bool q2f) {
  if (L.il < 0 || L.il >= hp.n_layer) return false;
  if (!xs_) {  // (a stage planned without experts of its own must not run them: its cache and scratch are too small)
    if (opt.xs_stage)
      throw std::runtime_error("ARC_EXPERT_SPLIT=1: a layer's experts asked for before the workers are up");
    return false;
  }
  ExpertSplit& x = *xs_;
  if (x.failed.load(std::memory_order_acquire)) x.broken();
  ExpertSplit::Slot& s = *x.slots[xs_stage_];
  const bool lg = ExpertSplit::log_on() && T > 8, ls = ExpertSplit::log_on() && T <= 8;
  ExpertSplit::Times &tc = x.ts[xs_stage_], &ta = x.rs[xs_stage_];
  if (lg) zrt::sync();
  auto t0 = ExpertSplit::Clock::now();
  s.ready = x.evs[(size_t)xs_stage_ * ExpertSplit::kEv + s.ev_n++ % ExpertSplit::kEv];
  if (x.packed(T)) {  // (packed into host memory in one launch)
    cl_kernel k = kernel("ops", "", "expert_pack");
    int at[7], n[4];
    for (int i = 0; i < 7; ++i) at[i] = (int)(x.at_s[i] / 4);
    for (int i = 0; i < 4; ++i) n[i] = (int)(x.bytes(i, T, Mp) / 4);
    int TT = T;
    set_args(k, 0, s.in_m, aq_, asc_, mtiles_, stok_, swt_, minv_, sgate_, n[0], at[1], n[1], at[2], n[2], at[3], at[4],
             at[5], n[3], at[6], TT);
    size_t gws = ((size_t)n[0] + n[1] + n[2] + 3 * n[3] + T + 63) / 64 * 64, lws = 64;
    run("moe_route", k, 1, &gws, &lws);
  } else {
    const cl_mem f[ExpertSplit::kParts] = {aq_, asc_, mtiles_, stok_, swt_, minv_, sgate_, mtstart_};
    for (int i = 0; i < ExpertSplit::kParts; ++i)
      if (const size_t n = x.bytes(i, T, Mp)) ExpertSplit::copy(f[i], s.in_m, 0, x.at_b[i], n);
    if (x.two) {
      ExpertSplit::copy(aq_, s.in_m, q2_aq_, x.at_2[0], x.bytes(0, T, Mp));
      ExpertSplit::copy(asc_, s.in_m, q2_sc_, x.at_2[1], x.bytes(1, T, Mp));
    }
  }
  ZE_CHECK(zeEventHostReset(s.ready));
  ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), s.ready, 0, nullptr));
  if (lg) zrt::sync(), tc.a += ExpertSplit::lap(t0), ++tc.n;
  if (ls) ta.a += ExpertSplit::lap(t0), ++ta.n;
  s.il = L.il, s.T = T, s.Mp = Mp, s.tm = tm, s.q2f = q2f;
  const uint64_t q = s.seq.fetch_add(1, std::memory_order_acq_rel) + 1;
  x.wait_done(xs_stage_, q, T > 8);
  if (lg) tc.b += ExpertSplit::lap(t0);
  if (ls) ta.b += ExpertSplit::lap(t0);
  if (T > 8) {
    x.host_sum(s, T);
    ExpertSplit::copy(s.out_m, lat_, 0, 0, (size_t)T * x.EL * 4);
    zrt::sync();  // (the workers write their next sums there)
    if (lg) tc.c += ExpertSplit::lap(t0);
    return true;
  }
  cl_kernel k = kernel("ops", "", "expert_sum");
  int WW = (int)x.workers.size(), stride = x.M * x.EL, EE = x.EL;
  set_args(k, 0, lat_, s.out_m, WW, stride, EE);
  size_t gws[2] = {(size_t)EE, (size_t)T};
  run("moe_combine", k, 2, gws, nullptr);
  if (ls) ta.c += ExpertSplit::lap(t0);
  return true;
}
