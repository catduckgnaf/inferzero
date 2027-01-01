// The hybrid split (ARC_HYBRID=1, opt-in, a prototype): a layer split (--split layer) whose GPUs share the DeltaNet
// input products of a 1-8 token pass. Prompts, the experts, the caches and the states stay as in the layer split. For
// each DeltaNet layer with its own q / k / v / gate matrices every GPU holds a slice of the rows of [q | k | v] and of
// z, of every such layer. The layer's GPU puts the quantized input rows into host memory and waits for its list; each
// GPU (a thread each) copies them in, runs its slice, writes its outputs to host memory; the layer's GPU copies the
// outputs in. The same GEMV per row on the same input. The weights are held a second time in slices.
// Also (ARC_HYBRID_PARTS, a sum: 1 the input products, 2 the shared expert, 4 the head, 8 the dense FFN layers; default all): a MoE layer's whole
// shared expert on one other GPU while the layer's GPU runs its experts, its output fetched before the experts' is added
// to it, as before; and the head's rows over all the GPUs.
// ARC_HYBRID_SHARES=a,b,...: GPU g's share of the rows (default: by the cards' threads).
#pragma once
#include <atomic>
#include <chrono>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

struct Engine::Hybrid {
  using Clock = std::chrono::steady_clock;
  static double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
  struct Rows {  // (some rows of a matrix)
    GpuWeight w;
    int off = 0;
  };
  struct Piece {
    GpuWeight w;
    bool z = false;  // (of the gate's rows, else of [q | k | v])
    int off = 0;     // (its first row there)
    int qkv_n = 0;   // (> 0: stacked [qkv_tail (qkv_n rows at off) | z (w.N - qkv_n rows at 0)], parts & 64)
  };
  struct Card {
    Engine* e = nullptr;
    zrt::Dev* dev = nullptr;
    std::vector<std::vector<Piece>> layers;  // [layer]
    std::vector<GpuWeight> up_sh, down_sh;  // [layer] (of the layers this GPU helps with)
    std::vector<Rows> ff_up, ff_dn;  // [layer] (the dense FFN layers' slices)
    GpuWeight head, dhead;
    int head0 = 0, dhead0 = 0;  // (their first rows)
    std::thread th;
    std::atomic<uint64_t> done{0};
    // (the host buffers as this GPU's: the runtime takes a kernel argument for a buffer only if its own GPU knows it)
    cl_mem in_m = nullptr, out_m = nullptr, hout_m = nullptr;
    // (owner-side scratch for stacked hyb_qkvz so it never aliases Engine::big_)
    cl_mem qkvz_tmp = nullptr;
  };
  std::vector<std::unique_ptr<Card>> cards;  // [stage]
  int E = 0, C = 0, Di = 0;
  static constexpr int kPad = 16;  // (the padded rows of a pass of up to 8, forward's Mp: the scales' stride)
  char* in = nullptr;    // [aq 8 x E][asc E / 32 x kPad f32]
  float* out = nullptr;  // [8 x C][8 x Di]
  size_t o_sc = 0, o_end = 0;
  // the job: written by the layer's GPU's thread before seq
  enum Kind { Qkvz, Shexp, Head, DHead, FfUp, FfDn };
  Kind kind = Qkvz;
  int il = 0, T = 0, Mp = 0, owner = 0;
  int who = -1;  // (Shexp: the GPU that runs it)
  std::vector<int> sh_who;  // [layer]: that GPU, -1 none
  int F = 0;                // (the dense FFN's width, 0: not split)
  int NV = 0, ND = 0;       // (the head's and draft head's rows, 0: not split)
  float* hout = nullptr;    // [8 x NV]
  double us_shw = 0, us_head = 0;
  uint64_t n_shw = 0, n_head = 0;
  bool a32 = false;
  std::atomic<uint64_t> seq{0};
  // the input's arrival: the layer's GPU signals an event with its last copy and its thread goes on; the helpers wait
  // for the event. In order on that GPU's list, so what it still copied in from a job before is done by then too. A ring:
  // one is reset 64 jobs after its use
  static constexpr int kEv = 64;
  ze_event_pool_handle_t ev_pool = nullptr;
  std::vector<ze_event_handle_t> evs;
  uint64_t ev_n = 0;
  ze_event_handle_t ready = nullptr;
  void make_events() {
    gates.resize(cards.size());
    std::vector<ze_device_handle_t> ds;
    for (auto& c : cards) ds.push_back(c->dev->dev);
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, (uint32_t)kEv};
    ZE_CHECK(zeEventPoolCreate(zrt::ctx, &pd, (uint32_t)ds.size(), ds.data(), &ev_pool));
    for (uint32_t i = 0; i < (uint32_t)kEv; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* signal: host scope */, 0x4 /* wait: host scope */};
      ze_event_handle_t e = nullptr;
      ZE_CHECK(zeEventCreate(ev_pool, &ed, &e));
      evs.push_back(e);
    }
  }
  // (ARC_SPLIT_WAIT=1: a helper queues its part behind a gate, an event of its own GPU that its thread opens when the input
  //  has come: the queueing runs beside the input's wait. The first jobs without: a kernel's first use may wait inside)
  struct Gate {
    ze_event_pool_handle_t pool = nullptr;
    std::vector<ze_event_handle_t> ev;
    uint64_t n = 0, jobs = 0;
    ze_event_handle_t shut_ = nullptr;
    static bool on() {
      static const bool v = getenv("ARC_SPLIT_WAIT") && atoi(getenv("ARC_SPLIT_WAIT")) != 0;
      return v;
    }
    // (the calling thread's GPU: what it queues from here on waits)
    void shut() {
      if (!pool) {
        ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, 8};
        ZE_CHECK(zeEventPoolCreate(zrt::C(), &pd, 1, &zrt::D().dev, &pool));
        for (uint32_t i = 0; i < 8; ++i) {
          ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* host scope */, 0x4};
          ze_event_handle_t e = nullptr;
          ZE_CHECK(zeEventCreate(pool, &ed, &e));
          ev.push_back(e);
        }
      }
      ze_event_handle_t e = ev[n++ % 8];
      ZE_CHECK(zeEventHostReset(e));
      ZE_CHECK(zeCommandListAppendBarrier(zrt::imm(), nullptr, 1, &e));
      shut_ = e;
    }
    void open() {
      if (shut_) zeEventHostSignal(shut_);
      shut_ = nullptr;
    }
  };
  std::vector<Gate> gates;  // [GPU]
  void await_input() {
    const auto t0 = Clock::now();
    for (long n = 1;; ++n) {
      const ze_result_t x = zeEventHostSynchronize(ready, 0);
      if (x == ZE_RESULT_SUCCESS) return;
      if (x != ZE_RESULT_NOT_READY) ZE_CHECK(x);
      if (quit || failed) throw std::runtime_error("stopped");
      if (n % 4096 == 0 && us(t0, Clock::now()) > 120e6) throw std::runtime_error("the input did not come within 120 s");
      _mm_pause();
    }
  }
  std::atomic<bool> quit{false}, failed{false}, pipe{false};  // (pipe: a prompt runs over the stages at once)
  std::string why;
  // ARC_HYBRID=2: each part timed, with a wait more before and after a group (so the replies are slower): a line every
  // 1,024 groups, us a group: the layer's GPU's input copied out, its own slice, the wait for the others, the outputs
  // copied in by the layer's GPU; each GPU as a helper from the job seen to its outputs written
  uint64_t groups = 0, rows_in = 0;
  double us_in = 0, us_own = 0, us_wait = 0;
  std::vector<double> us_back, us_help;
  std::vector<uint64_t> n_back, n_help;
  static bool timed() {
    static const bool v = getenv("ARC_HYBRID") && atoi(getenv("ARC_HYBRID")) == 2;
    return v;
  }
  void say() {
    std::string b, h;
    char t[32];
    for (size_t r = 0; r < cards.size(); ++r) {
      snprintf(t, sizeof t, " %.0f", n_back[r] ? us_back[r] / n_back[r] : 0.0), b += t;
      snprintf(t, sizeof t, " %.0f", n_help[r] ? us_help[r] / n_help[r] : 0.0), h += t;
    }
    zlog::eprintf("inferzero: ARC_HYBRID=2: %llu groups, us each: input out %.0f, own slice %.0f, then waiting %.0f; by "
                  "stage: outputs in%s, as a helper%s\n", (unsigned long long)groups, us_in / groups, us_own / groups,
                  us_wait / groups, b.c_str(), h.c_str());
    zlog::eprintf("inferzero: ARC_HYBRID=2: a shared expert waited for %.0f us, the head %.0f us, %.2f rows a group\n",
                  n_shw ? us_shw / n_shw : 0.0, n_head ? us_head / n_head : 0.0, (double)rows_in / groups);
  }

  static bool on() {
    static const bool v = getenv("ARC_HYBRID") && atoi(getenv("ARC_HYBRID")) != 0;
    return v;
  }
  static int parts() {
    static const int v = getenv("ARC_HYBRID_PARTS") ? atoi(getenv("ARC_HYBRID_PARTS")) : 15;
    return v;
  }
  uint64_t post(Kind k, int il_, int T_, int Mp_, int owner_, bool a32_, int who_ = -1) {
    kind = k, il = il_, T = T_, Mp = Mp_, owner = owner_, a32 = a32_, who = who_;
    return seq.fetch_add(1, std::memory_order_acq_rel) + 1;
  }
  void wait(uint64_t s) {
    for (auto& c : cards)
      while (c->done.load(std::memory_order_acquire) < s) _mm_pause();
    if (failed) throw std::runtime_error("ARC_HYBRID: a GPU's part failed: " + why);
  }
  // calls f(r) for every GPU but `own` as soon as its part is done (their outputs are copied in while others still run)
  template <class Fn>
  void each_done(uint64_t s, int own, Fn&& f) {
    uint64_t left = ((uint64_t)1 << cards.size()) - 1;
    while (left) {
      for (int r = 0; r < (int)cards.size(); ++r) {
        if (!(left >> r & 1) || cards[r]->done.load(std::memory_order_acquire) < s) continue;
        left &= ~((uint64_t)1 << r);
        if (r != own && !failed) f(r);
      }
      _mm_pause();
    }
    if (failed) throw std::runtime_error("ARC_HYBRID: a GPU's part failed: " + why);
  }
  // ARC_HYBRID_X: how a product's outputs cross, 0 one copy a row (default), 1 one launch as half floats (not bit for
  // bit; the draft head's only change drafts), 2 one launch as floats (the same bits). ARC_HYBRID_XP: which, a sum: 1 the
  // input products, 2 the dense FFN layers, 4 the head, 8 the draft head (default 11: the head's logits stay floats)
  static int xmode(Kind k) {
    static const int v = getenv("ARC_HYBRID_X") ? atoi(getenv("ARC_HYBRID_X")) : 0;
    static const int p = getenv("ARC_HYBRID_XP") ? atoi(getenv("ARC_HYBRID_XP")) : 11;
    const int bit = k == Qkvz ? 1 : k == FfUp || k == FfDn ? 2 : k == Head ? 4 : k == DHead ? 8 : 0;
    return (p & bit) && (v == 1 || v == 2) ? v : 0;
  }
  static const char* xdefs(int m) { return m == 1 ? "-DHX -DHX_F16" : "-DHX"; }
  // rows [off, off + n) of each of T_ outputs of ld floats, from the host buffer at `base` floats into d
  static void get_rows(Engine& e, Kind kd, cl_mem h, size_t base, cl_mem d, size_t ld, size_t off, size_t n, int T_) {
    if (const int m = xmode(kd); m && n && n % 128 == 0) {
      cl_kernel k = e.kernel("ops", xdefs(m), "hx_get");
      int b = (int)(base + off), l = (int)ld, o = (int)off;
      set_args(k, 0, h, b, l, d, o, l);
      size_t gws[2] = {n / 8, (size_t)T_}, lws[2] = {16, 1};
      e.run("hyb_get", k, 2, gws, lws);
      return;
    }
    for (size_t t = 0; t < (size_t)T_ && n; ++t) copy(h, d, (base + t * ld + off) * 4, (t * ld + off) * 4, n * 4);
  }
  void put_input(Engine& e, const Card& me, int T_, int Mp_, int K = 0) {
    if (!K) K = E;
    copy(e.aq_, me.in_m, 0, 0, (size_t)T_ * K);
    // (no activation sums: Q8_0 rows have no mins)
    ready = evs[ev_n++ % kEv];
    ZE_CHECK(zeEventHostReset(ready));
    const zrt::WhyDefault wd("copy");
    ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), me.in_m->ptr + o_sc, e.asc_->ptr, (size_t)Mp_ * (K / 32) * 4, ready, 0,
                                           nullptr));
  }
  // a helper's product into its own memory, then in one copy a row to the host buffer (written there by the kernel, the
  // outputs crossed a slow link as single floats: a B50 on x2 took 108 us for a slice, one on x8 82)
  void put_rows(Engine& e, const char* name, const GpuWeight& w, cl_mem h, size_t base, size_t ld, size_t off) {
    e.linear(name, w, Mp, e.big_, w.N, 0, 0, a32);
    if (const int m = xmode(kind); m && w.N % 128 == 0) {
      cl_kernel k = e.kernel("ops", xdefs(m), "hx_put");
      int n = w.N, b = (int)(base + off), l = (int)ld;
      set_args(k, 0, e.big_, n, h, b, l);
      size_t gws[2] = {(size_t)n / 8, (size_t)T}, lws[2] = {16, 1};
      e.run("hyb_put", k, 2, gws, lws);
      return;
    }
    for (size_t t = 0; t < (size_t)T; ++t) copy(e.big_, h, t * w.N * 4, (base + t * ld + off) * 4, (size_t)w.N * 4);
  }
  void slices(Card& c) {
    Engine& e = *c.e;
    for (Piece& p : c.layers[il]) {
      if (p.qkv_n > 0) {
        e.linear("hyb_qkvz", p.w, Mp, e.big_, p.w.N, 0, 0, a32);
        const size_t n0 = (size_t)p.qkv_n, n1 = (size_t)(p.w.N - p.qkv_n);
        for (size_t t = 0; t < (size_t)T; ++t) {
          copy(e.big_, c.out_m, t * p.w.N * 4, (t * C + p.off) * 4, n0 * 4);
          copy(e.big_, c.out_m, (t * p.w.N + n0) * 4, ((size_t)8 * C + t * Di) * 4, n1 * 4);
        }
      } else {
        put_rows(e, p.z ? "hyb_z" : "hyb_qkv", p.w, c.out_m, p.z ? (size_t)8 * C : 0, p.z ? Di : C, p.off);
      }
    }
  }
  void work(int r) {
    Card& c = *cards[r];
    zrt::cur = c.dev;
    uint64_t seen = 0;
    auto idle = std::chrono::steady_clock::now();
    for (long spins = 0;; ++spins) {
      if (quit.load(std::memory_order_relaxed)) return;
      const uint64_t s = seq.load(std::memory_order_acquire);
      if (s == seen) {  // (a token's groups come every ms: spin; no reply for 20 ms: sleep)
        _mm_pause();
        if (spins % 256 == 0 && std::chrono::steady_clock::now() - idle > std::chrono::milliseconds(20))
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        continue;
      }
      seen = s;
      if (r != owner && (kind != Shexp || r == who) && !failed.load()) {
        try {
          Gate& g = gates[r];
          struct Open { Gate& g; ~Open() { g.open(); } } opened{g};  // (never left shut)
          // (ARC_SPLIT_ASYNC=1: the previous layer's split experts may still run on this GPU behind the same input wait)
          static const bool async_xs = getenv("ARC_SPLIT_ASYNC") && atoi(getenv("ARC_SPLIT_ASYNC")) != 0;
          const bool ahead = !async_xs && Gate::on() && ++g.jobs > 256;
          if (ahead) g.shut();
          else await_input();
          const auto t0 = Clock::now();
          Engine& e = *c.e;
          const int T0 = e.cur_T_;
          e.cur_T_ = T;
          const int K = kind == FfDn ? F : E;
          copy(c.in_m, e.aq_, 0, 0, (size_t)T * K);
          copy(c.in_m, e.asc_, o_sc, 0, (size_t)Mp * (K / 32) * 4);
          e.h8_last_K_ = -1;
          if (kind == Shexp) {
            e.ffn_relu2(c.up_sh[il], c.down_sh[il], T, Mp, "hyb_up_sh", "hyb_down_sh");  // (into its hco_)
            copy(e.hco_, c.out_m, 0, 0, (size_t)T * E * 4);
          } else if (kind == Head) {
            if (c.head.N) put_rows(e, "hyb_head", c.head, c.hout_m, 0, NV, c.head0);
          } else if (kind == DHead) {
            if (c.dhead.N) put_rows(e, "hyb_dhead", c.dhead, c.hout_m, 0, ND, c.dhead0);
          } else if (kind == FfUp || kind == FfDn) {
            const Rows& w = kind == FfUp ? c.ff_up[il] : c.ff_dn[il];
            if (w.w.N) put_rows(e, kind == FfUp ? "hyb_up" : "hyb_down", w.w, c.out_m, 0, kind == FfUp ? F : E, w.off);
          } else {
            slices(c);
          }
          if (ahead) await_input(), g.open();
          zrt::sync();
          e.cur_T_ = T0;
          if (kind == Qkvz) us_help[r] += us(t0, Clock::now()), ++n_help[r];
        } catch (const std::exception& x) {
          why = x.what();
          failed = true;
        } catch (...) {
          why = "unknown error";
          failed = true;
        }
      }
      c.done.store(s, std::memory_order_release);
      idle = std::chrono::steady_clock::now();
    }
  }
  static void copy(cl_mem s, cl_mem d, size_t so, size_t dof, size_t n) {
    CL_CHECK(clEnqueueCopyBuffer(zrt_queue(), s, d, so, dof, n, 0, nullptr, nullptr));
  }
  static cl_command_queue zrt_queue() { return nullptr; }  // (the runtime's list is the thread's device's: clrt.h)

  // the slices of every DeltaNet layer on every GPU; stages: the split's engines in layer order, on devs
  Hybrid(const std::vector<Engine*>& es, const std::vector<zrt::Dev*>& devs) {
    Engine& e0 = *es[0];
    const Hparams& hp = e0.hp;
    const int R = hp.gdn_steps, cq = hp.ssm_nk * hp.ssm_d_state;
    E = hp.n_embd, C = hp.conv_dim(), Di = hp.ssm_d_inner;
    if (!hp.streams() || C != cq * (1 + R) + R * Di) throw std::runtime_error("not a model with q / k / v matrices of their own");
    const int S = (int)es.size(), W = C + Di;
    std::vector<double> sh(S, 1.0);
    if (const char* v = getenv("ARC_HYBRID_SHARES")) {
      std::vector<double> g;
      for (const char* p = v; *p;) {
        char* q = nullptr;
        g.push_back(strtod(p, &q));
        if (q == p) break;
        p = *q ? q + 1 : q;
      }
      if ((int)g.size() != S) throw std::runtime_error("ARC_HYBRID_SHARES: one share a GPU");
      for (int r = 0; r < S; ++r) sh[r] = std::max(0.0, g[(r + 1) % S]);  // (GPU 0 is the last stage)
    }
    double sum = 0, acc = 0;
    for (double x : sh) sum += x;
    if (!(sum > 0)) throw std::runtime_error("ARC_HYBRID_SHARES: a share above 0");
    std::vector<int> cut(S + 1, 0);
    for (int r = 0; r < S; ++r) {
      acc += sh[r];
      cut[r + 1] = r + 1 == S ? W : std::min(W, (int)(W * acc / sum / 128 + 0.5) * 128);
    }
    for (int l = 0; l < hp.n_layer && (parts() & 8); ++l)
      if (hp.ffn_relu2 && !hp.ffn_kind.empty() && hp.ffn_kind[l] == 1) F = hp.n_ff;
    if (F % 256 || F > C) F = 0;
    const int Kx = std::max(E, F);
    o_sc = (size_t)8 * Kx, o_end = o_sc + (size_t)kPad * (Kx / 32) * 4;
    size_t held = 0;
    for (int r = 0; r < S; ++r) {
      auto c = std::make_unique<Card>();
      c->e = es[r], c->dev = devs[r];
      c->layers.resize(hp.n_layer);
      zrt::cur = c->dev;
      const size_t g0 = c->e->gpu_bytes;
      if ((parts() & 64) && cut[r] < C && cut[r + 1] > C)
        c->qkvz_tmp = c->e->buf((size_t)8 * (cut[r + 1] - cut[r]) * 4);
      for (int l = 0; l < hp.n_layer; ++l) {
        if (!hp.recurrent(l)) continue;
        const std::string p = "blk." + std::to_string(l) + ".";
        if ((parts() & 64) && cut[r] < C && cut[r + 1] > C) {
          std::vector<uint8_t> rows;
          uint32_t type = 0;
          int at = 0;
          for (const char* n : std::vector<const char*>{"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                                         "attn_gate.weight"}) {
            const GgufTensor& t = Engine::mat(c->e->T(p + n));
            const int N = (int)t.dims[1];
            if ((int)t.dims[0] != E) throw std::runtime_error("unexpected tensor shape: " + p + n);
            if (type && type != t.type) throw std::runtime_error("q, k, v and gate of different types");
            type = t.type;
            const int a = std::max(cut[r], at), b = std::min(cut[r + 1], at + N);
            const size_t rb = t.nbytes / (size_t)N;
            if (a < b) rows.insert(rows.end(), t.data + (size_t)(a - at) * rb, t.data + (size_t)(b - at) * rb);
            at += N;
          }
          if (at != W) throw std::runtime_error("unexpected q / k / v / gate rows in layer " + std::to_string(l));
          if (type != GGML_Q8_0) throw std::runtime_error("Q8_0 matrices only");
          Piece pc;
          pc.w = c->e->make_weight(type, rows.data(), rows.size(), cut[r + 1] - cut[r], E);
          pc.z = false, pc.off = cut[r], pc.qkv_n = C - cut[r];
          c->layers[l].push_back(pc);
          continue;
        }
        for (int z = 0; z < 2; ++z) {
          const int lo = std::max(cut[r], z ? C : 0), hi = std::min(cut[r + 1], z ? W : C);
          if (lo >= hi) continue;
          std::vector<uint8_t> rows;
          uint32_t type = 0;
          int at = z ? C : 0;
          for (const char* n : z ? std::vector<const char*>{"attn_gate.weight"}
                                 : std::vector<const char*>{"attn_q.weight", "attn_k.weight", "attn_v.weight"}) {
            const GgufTensor& t = Engine::mat(c->e->T(p + n));
            const int N = (int)t.dims[1];
            if ((int)t.dims[0] != E) throw std::runtime_error("unexpected tensor shape: " + p + n);
            if (type && type != t.type) throw std::runtime_error("q, k and v of different types");
            type = t.type;
            const int a = std::max(lo, at), b = std::min(hi, at + N);
            const size_t rb = t.nbytes / (size_t)N;
            if (a < b) rows.insert(rows.end(), t.data + (size_t)(a - at) * rb, t.data + (size_t)(b - at) * rb);
            at += N;
          }
          if (at != (z ? W : C)) throw std::runtime_error("unexpected q / k / v rows in layer " + std::to_string(l));
          if (type != GGML_Q8_0) throw std::runtime_error("Q8_0 matrices only");
          Piece pc;
          pc.w = c->e->make_weight(type, rows.data(), rows.size(), hi - lo, E);
          pc.z = z != 0, pc.off = lo - (z ? C : 0);
          c->layers[l].push_back(pc);
        }
      }
      held += c->e->gpu_bytes - g0;
      zlog::eprintf("inferzero: ARC_HYBRID: GPU %d rows %d-%d of %d, %.2f GiB\n", (r + 1) % S, cut[r], cut[r + 1], W,
                    (c->e->gpu_bytes - g0) / 1073741824.0);
      cards.push_back(std::move(c));
    }
    us_back.assign(S, 0), us_help.assign(S, 0), n_back.assign(S, 0), n_help.assign(S, 0);
    // the shared experts: a layer's on the GPU with the largest share besides its own (the first of equal ones)
    sh_who.assign(hp.n_layer, -1);
    if (parts() & 2)
      for (int l = 0; l < hp.n_layer; ++l) {
        if (!hp.moe_layer(l) || hp.n_ff_shexp <= 0) continue;
        int own = 0, best = -1;
        for (int r = 0; r < S; ++r)
          if (l >= es[r]->pp_lo() && l < es[r]->pp_hi()) own = r;
        for (int r = 0; r < S; ++r)
          if (r != own && sh[r] > 0 && (best < 0 || sh[r] > sh[best])) best = r;
        if (best < 0) continue;
        Card& c = *cards[best];
        zrt::cur = c.dev;
        c.up_sh.resize(hp.n_layer), c.down_sh.resize(hp.n_layer);
        const size_t g0 = c.e->gpu_bytes;
        const std::string p = "blk." + std::to_string(l) + ".";
        c.up_sh[l] = c.e->load_w(p + "ffn_up_shexp.weight");
        c.down_sh[l] = c.e->load_w(p + "ffn_down_shexp.weight");
        sh_who[l] = best;
        held += c.e->gpu_bytes - g0;
      }
    // the head's rows
    if (parts() & 4) {
      const GgufTensor& t = Engine::mat(es[S - 1]->T("output.weight"));
      const int N = (int)t.dims[1];
      if (t.type == GGML_Q8_0 && (int)t.dims[0] == E && N == es[S - 1]->n_logits()) {
        const size_t rb = t.nbytes / (size_t)N;
        acc = 0;
        for (int r = 0, a = 0; r < S; ++r) {
          acc += sh[r];
          const int b = r + 1 == S ? N : std::min(N, (int)(N * acc / sum / 256 + 0.5) * 256);
          Card& c = *cards[r];
          zrt::cur = c.dev;
          const size_t g0 = c.e->gpu_bytes;
          c.head0 = a;
          if (b > a) c.head = c.e->make_weight(t.type, t.data + (size_t)a * rb, (size_t)(b - a) * rb, b - a, E);
          held += c.e->gpu_bytes - g0;
          a = b;
        }
        NV = N;
        hout = (float*)zrt::host_alloc((size_t)8 * NV * 4);
      }
    }
    // the draft head's rows (ARC_MTP_VOCAB, parts & 16): gathered from output.weight via draft_ids_, bit for bit
    if ((parts() & 16) && es[S - 1]->draft_head_on()) {
      const GgufTensor& t = Engine::mat(es[S - 1]->T("output.weight"));
      const std::vector<int>& ids = es[S - 1]->draft_ids_;
      const int N = (int)ids.size();
      if (t.type == GGML_Q8_0 && (int)t.dims[0] == E && N > 0 && (NV == 0 || N <= NV)) {
        const size_t rb = t.nbytes / (size_t)t.dims[1];
        acc = 0;
        for (int r = 0, a = 0; r < S; ++r) {
          acc += sh[r];
          const int b = r + 1 == S ? N : std::min(N, (int)(N * acc / sum / 256 + 0.5) * 256);
          Card& c = *cards[r];
          zrt::cur = c.dev;
          const size_t g0 = c.e->gpu_bytes;
          c.dhead0 = a;
          if (b > a) {
            std::vector<uint8_t> rows((size_t)(b - a) * rb);
            for (int i = a; i < b; ++i)
              memcpy(rows.data() + (size_t)(i - a) * rb, t.data + (size_t)ids[i] * rb, rb);
            c.dhead = c.e->make_weight(t.type, rows.data(), rows.size(), b - a, E);
          }
          held += c.e->gpu_bytes - g0;
          a = b;
        }
        ND = N;
        if (!hout) hout = (float*)zrt::host_alloc((size_t)8 * std::max(NV, ND) * 4);
      }
    }
    // the dense FFN layers' rows
    for (int l = 0; l < hp.n_layer && F; ++l) {
      if (hp.ffn_kind[l] != 1) continue;
      for (int dn = 0; dn < 2; ++dn) {
        const GgufTensor& t = Engine::mat(es[0]->T("blk." + std::to_string(l) + (dn ? ".ffn_down.weight" : ".ffn_up.weight")));
        const int N = (int)t.dims[1], K = (int)t.dims[0];
        if (t.type != GGML_Q8_0 || N != (dn ? E : F) || K != (dn ? F : E)) throw std::runtime_error("unexpected FFN shape");
        const size_t rb = t.nbytes / (size_t)N;
        acc = 0;
        for (int r = 0, a = 0; r < S; ++r) {
          acc += sh[r];
          const int b = r + 1 == S ? N : std::min(N, (int)(N * acc / sum / 128 + 0.5) * 128);
          Card& c = *cards[r];
          zrt::cur = c.dev;
          std::vector<Rows>& v = dn ? c.ff_dn : c.ff_up;
          v.resize(hp.n_layer);
          const size_t g0 = c.e->gpu_bytes;
          v[l].off = a;
          if (b > a) v[l].w = c.e->make_weight(t.type, t.data + (size_t)a * rb, (size_t)(b - a) * rb, b - a, K);
          held += c.e->gpu_bytes - g0;
          a = b;
        }
      }
    }
    in = (char*)zrt::host_alloc(o_end);
    out = (float*)zrt::host_alloc((size_t)8 * W * 4);
    for (auto& c : cards) {
      zrt::cur = c->dev;
      c->in_m = zrt::wrap(in, o_end);
      c->out_m = zrt::wrap(out, (size_t)8 * W * 4);
      if (hout) c->hout_m = zrt::wrap(hout, (size_t)8 * std::max(NV, ND) * 4);
    }
    make_events();
    for (int r = 0; r < S; ++r) cards[r]->th = std::thread([this, r] { work(r); });
    zlog::eprintf("inferzero: ARC_HYBRID=1: a reply's DeltaNet input products on all %d GPUs, parts %d (%.2f GiB held twice)\n", S, parts(),
                  held / 1073741824.0);
  }
  ~Hybrid() {
    quit = true;
    for (auto& c : cards)
      if (c->th.joinable()) c->th.join();
    for (ze_event_handle_t e : evs) zeEventDestroy(e);
    if (ev_pool) zeEventPoolDestroy(ev_pool);
  }
};

// (a pass of up to 8 rows, and no prompt running over the stages at once)
inline bool Engine::hyb_takes(int T, int Mp) const {
  return hyb_ && T <= 8 && Mp <= Hybrid::kPad && T == cur_T_ && !hyb_->pipe.load(std::memory_order_relaxed);
}
// (one of the model's own layers on this GPU: not a drafter's, which has other weights and may carry any number)
inline bool Engine::hyb_layer(const Layer& L) const {
  for (const Layer& x : layers_)
    if (&x == &L) return L.il >= 0 && L.il < hp.n_layer;
  return false;
}
// the shared expert of a latent MoE layer (its input quantized in aq_) started on another GPU; 0: the caller's own.
// hyb_shexp_get: its output into hco_
inline uint64_t Engine::hyb_shexp(Layer& L, int T, int Mp) {
  if (!hyb_takes(T, Mp) || !hyb_layer(L) || hyb_->sh_who[L.il] < 0) return 0;
  Hybrid& h = *hyb_;
  h.put_input(*this, *h.cards[hyb_stage_], T, Mp);
  return h.post(Hybrid::Shexp, L.il, T, Mp, hyb_stage_, true, h.sh_who[L.il]);
}
inline void Engine::hyb_shexp_get(uint64_t s, int T) {
  Hybrid& h = *hyb_;
  const auto t0 = Hybrid::Clock::now();
  h.wait(s);
  h.us_shw += Hybrid::us(t0, Hybrid::Clock::now()), ++h.n_shw;
  Hybrid::copy(h.cards[hyb_stage_]->out_m, hco_, 0, 0, (size_t)T * h.E * 4);
}
// a dense FFN layer (input quantized in aq_, output into hco_) with both products' rows over all the GPUs; false: the
// caller's own
inline bool Engine::hyb_ffn(Layer& L, int T, int Mp) {
  if (!hyb_takes(T, Mp) || !hyb_layer(L) || !hyb_->F || hp.ffn_kind[L.il] != 1) return false;
  Hybrid& h = *hyb_;
  const Hybrid::Card& me = *h.cards[hyb_stage_];
  for (int dn = 0; dn < 2; ++dn) {
    if (dn) relu2_quant(h.F, T, Mp);
    h.put_input(*this, me, T, Mp, dn ? h.F : h.E);
    const uint64_t s = h.post(dn ? Hybrid::FfDn : Hybrid::FfUp, L.il, T, Mp, hyb_stage_, true);
    const cl_mem dst = dn ? hco_ : big_;
    const int ld = dn ? h.E : h.F;
    const auto rows = [&](int r) -> const Hybrid::Rows& { return dn ? h.cards[r]->ff_dn[L.il] : h.cards[r]->ff_up[L.il]; };
    if (rows(hyb_stage_).w.N) linear(dn ? "hyb_down" : "hyb_up", rows(hyb_stage_).w, Mp, dst, ld, rows(hyb_stage_).off, 0, true);
    h.each_done(s, hyb_stage_, [&](int r) { Hybrid::get_rows(*this, dn ? Hybrid::FfDn : Hybrid::FfUp, me.out_m, 0, dst, ld, rows(r).off, rows(r).w.N, T); });
  }
  return true;
}
// the head of rows quantized in aq_ into logits_ over all the GPUs; false: the caller's own
inline bool Engine::hyb_head(int T, int Mp) {
  if (!hyb_takes(T, Mp) || !hyb_->NV) return false;
  Hybrid& h = *hyb_;
  Hybrid::Card& me = *h.cards[hyb_stage_];
  const auto t0 = Hybrid::Clock::now();
  h.put_input(*this, me, T, Mp);
  const uint64_t s = h.post(Hybrid::Head, 0, T, Mp, hyb_stage_, true);
  if (me.head.N) linear("hyb_head", me.head, Mp, logits_, h.NV, me.head0, 0, true);
  h.each_done(s, hyb_stage_, [&](int r) {
    Hybrid::get_rows(*this, Hybrid::Head, me.hout_m, 0, logits_, h.NV, h.cards[r]->head0, h.cards[r]->head.N, T);
  });
  if (Hybrid::timed()) zrt::sync();
  ++logits_gen_;  // (new rows in logits_, as linear() counts)
  h.us_head += Hybrid::us(t0, Hybrid::Clock::now()), ++h.n_head;
  return true;
}
// the draft head (ARC_MTP_VOCAB, parts & 16) over all the GPUs into logits_; false: the caller's own
inline bool Engine::hyb_draft_head(int T, int Mp) {
  if (!hyb_takes(T, Mp) || !hyb_->ND || draft_head_.N != hyb_->ND) return false;
  Hybrid& h = *hyb_;
  Hybrid::Card& me = *h.cards[hyb_stage_];
  h.put_input(*this, me, T, Mp);
  const uint64_t s = h.post(Hybrid::DHead, 0, T, Mp, hyb_stage_, true);
  if (me.dhead.N) linear("hyb_dhead", me.dhead, Mp, logits_, h.ND, me.dhead0, 0, true);
  h.each_done(s, hyb_stage_, [&](int r) {
    Hybrid::get_rows(*this, Hybrid::DHead, me.hout_m, 0, logits_, h.ND, h.cards[r]->dhead0, h.cards[r]->dhead.N, T);
  });
  ++logits_gen_;
  return true;
}
// q / k / v into bigc and the gate's rows into zc over all the GPUs; false: not this pass, the caller's own products
inline bool Engine::hyb_qkvz(Layer& L, int T, int Mp, cl_mem bigc, cl_mem zc, bool a32) {
  if (!hyb_takes(T, Mp) || !(Hybrid::parts() & 1) || !hyb_layer(L)) return false;
  static std::atomic<bool> said{false};
  if (!said.exchange(true)) zlog::eprintf("inferzero: ARC_HYBRID: the first group of a reply runs on all the GPUs\n");
  Hybrid& h = *hyb_;
  const Hybrid::Card& me = *h.cards[hyb_stage_];
  const bool tm = Hybrid::timed();
  if (tm) zrt::sync();
  const auto t0 = Hybrid::Clock::now();
  h.put_input(*this, me, T, Mp);
  const auto t1 = Hybrid::Clock::now();
  const uint64_t s = h.post(Hybrid::Qkvz, L.il, T, Mp, hyb_stage_, a32);
  for (const Hybrid::Piece& p : me.layers[L.il]) {  // (its own rows straight into place)
    if (p.qkv_n > 0) {
      linear("hyb_qkvz", p.w, Mp, me.qkvz_tmp, p.w.N, 0, 0, a32);
      const size_t n0 = (size_t)p.qkv_n, n1 = (size_t)(p.w.N - p.qkv_n);
      for (size_t t = 0; t < (size_t)T; ++t) {
        Hybrid::copy(me.qkvz_tmp, bigc, t * p.w.N * 4, (t * h.C + p.off) * 4, n0 * 4);
        Hybrid::copy(me.qkvz_tmp, zc, (t * p.w.N + n0) * 4, t * h.Di * 4, n1 * 4);
      }
    } else {
      linear(p.z ? "hyb_z" : "hyb_qkv", p.w, Mp, p.z ? zc : bigc, p.z ? h.Di : h.C, p.off, 0, a32);
    }
  }
  const auto t2 = Hybrid::Clock::now();
  h.each_done(s, hyb_stage_, [&](int r) {
    for (const Hybrid::Piece& p : h.cards[r]->layers[L.il]) {
      if (p.qkv_n > 0) {
        Hybrid::get_rows(*this, Hybrid::Shexp, me.out_m, 0, bigc, h.C, p.off, p.qkv_n, T);
        Hybrid::get_rows(*this, Hybrid::Shexp, me.out_m, (size_t)8 * h.C, zc, h.Di, 0, p.w.N - p.qkv_n, T);
      } else {
        Hybrid::get_rows(*this, Hybrid::Qkvz, me.out_m, p.z ? (size_t)8 * h.C : 0, p.z ? zc : bigc, p.z ? h.Di : h.C, p.off, p.w.N, T);
      }
    }
  });
  const auto t3 = Hybrid::Clock::now();
  if (tm) {
    zrt::sync();
    h.us_back[hyb_stage_] += Hybrid::us(t3, Hybrid::Clock::now()), ++h.n_back[hyb_stage_];
    h.us_in += Hybrid::us(t0, t1), h.us_own += Hybrid::us(t1, t2), h.us_wait += Hybrid::us(t2, t3);
    h.rows_in += T;
    if (++h.groups % 1024 == 0) h.say();
  }
  return true;
}
