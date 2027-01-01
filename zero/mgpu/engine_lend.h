// The layer split's shared dense products (ARC_HYBRID=1, opt-in, issue #341). In a layer split one GPU works at a time.
// In a pass of 1-8 rows, the GPU that owns a layer lends out the rows of its large dense products (lend_rules.h): it
// puts the quantized input into host memory, every GPU computes its rows with a slice of the weight, the owner copies
// them into place. Or a whole product on one other GPU, beside the owner's experts. The same GEMV a row on the same
// input, so the same bits: compared at load, product by product, and a product that differs on any GPU stays with its
// owner. Prompts, experts, K / V and recurrent states stay as in the layer split.
//
// The owner keeps its whole weights, so a helper that throws, or gives no answer in time, costs no request: the owner
// runs the product itself, and nothing is lent from then on. A driver error does: ZE_CHECK / CL_CHECK end the process.
// The GPUs share host memory and events, so all have to be on one Level Zero driver: with an A-series and a B-series
// card on two, nothing is lent.
// ARC_HYBRID_SHARES=a,b,...: GPU g's share of the rows (default: equal ones; 0: it lends nothing and helps nobody).
#pragma once
#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "lend_rules.h"

// What the shared dense products (Lend, below) and the experts in slices (ExpertSplit, engine_lend_experts.h) have in
// common: the limit a GPU's part may take (ARC_TP_TIMEOUT, the tensor split's), the first failure and its reason, the
// events all the GPUs know, and the wait for a job's input in host memory.
struct Engine::Exchange {
  using Clock = std::chrono::steady_clock;
  double limit_s = 120;
  std::atomic<bool> quit{false}, failed{false};
  std::string why;  // (written by the first thread that sets failed)
  std::atomic<bool> why_set{false};
  ze_event_pool_handle_t ev_pool = nullptr;
  std::vector<ze_event_handle_t> evs;  // (host visible, signalled and waited for by any of the GPUs)

  Exchange() {
    if (const char* t = getenv("ARC_TP_TIMEOUT")) {  // (the tensor split's limit)
      const double v = atof(t);
      limit_s = std::isfinite(v) ? std::clamp(v, 5.0, 3600.0) : 120.0;
    }
  }
  static double seconds(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }
  static void copy(cl_mem s, cl_mem d, size_t so, size_t dof, size_t n) {
    CL_CHECK(clEnqueueCopyBuffer(nullptr, s, d, so, dof, n, 0, nullptr, nullptr));  // (the thread's GPU's list, clrt.h)
  }
  void fail(const std::string& what) {
    if (!why_set.exchange(true)) why = what;
    failed = true;
  }
  // n events for the GPUs `devs`, in the context they share
  void make_events(const std::vector<zrt::Dev*>& devs, uint32_t n) {
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0x1 /* host visible */, n};
    std::vector<ze_device_handle_t> ds;
    for (zrt::Dev* d : devs) ds.push_back(d->dev);
    ZE_CHECK(zeEventPoolCreate(zrt::ctx, &pd, (uint32_t)ds.size(), ds.data(), &ev_pool));
    for (uint32_t i = 0; i < n; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, i, 0x4 /* signal: host scope */, 0x4 /* wait: host scope */};
      ze_event_handle_t e = nullptr;
      ZE_CHECK(zeEventCreate(ev_pool, &ed, &e));
      evs.push_back(e);
    }
  }
  // a job's input has come (its owner's last copy signals ev); throws when stopped, or after limit_s
  void await_input(ze_event_handle_t ev) {
    const auto t0 = Clock::now();
    for (long n = 1;; ++n) {
      const ze_result_t x = zeEventHostSynchronize(ev, 0);
      if (x == ZE_RESULT_SUCCESS) return;
      if (x != ZE_RESULT_NOT_READY) ZE_CHECK(x);
      if (quit || failed) throw std::runtime_error("stopped");
      if (n % 4096 == 0 && seconds(t0) > limit_s) throw std::runtime_error("its input did not come");
      _mm_pause();
    }
  }
  ~Exchange() {
    for (ze_event_handle_t e : evs) zeEventDestroy(e);
    if (ev_pool) zeEventPoolDestroy(ev_pool);
  }
  Exchange(const Exchange&) = delete;
  Exchange& operator=(const Exchange&) = delete;
};

struct Engine::Lend : Engine::Exchange {
  static constexpr int kRows = 8, kPad = 16;  // (a pass's most rows, and forward's Mp for them: the scales' stride)
  static constexpr size_t kMinBytes = 16u << 20;  // (below it an exchange costs more than it saves: #341's note, 2)
  struct Home {  // one of the owner's own products, as its layer runs it
    const GpuWeight* w = nullptr;
    const char* name = nullptr;
    int out = 0, off = 0;  // (its output buffer, 0 or 1, and first column there)
  };
  struct Piece {  // a GPU's rows of a group: columns [off, off + w.N) of output `out`
    GpuWeight w;
    int out = 0, off = 0;
  };
  // products of one input that go out together
  struct Group {
    int il = -1, owner = 0, K = 0;
    int ld[2] = {0, 0};
    bool beside = false;  // (up, relu2 and down on GPU `who`: Hparams::ffn_relu2's shared expert)
    int who = -1;
    std::vector<Home> home;
    std::vector<std::vector<Piece>> on;  // [stage]
    GpuWeight up, down;                  // (beside: the helper's)
    size_t base(int o) const { return o ? (size_t)kRows * ld[0] : 0; }  // (output o in the host buffer, in floats)
    std::string label() const { return il < 0 ? "the head" : "layer " + std::to_string(il); }
  };
  struct Card {
    Engine* e = nullptr;
    zrt::Dev* dev = nullptr;
    // (a helper's own buffers: its engine's hold what its stage left there)
    cl_mem aq = nullptr, asc = nullptr, absum = nullptr, res = nullptr, hco = nullptr;
    cl_mem in_m = nullptr, out_m = nullptr;  // (the host buffers, as this GPU's)
    std::thread th;
    std::atomic<uint64_t> done{0};
    std::atomic<bool> inside{false};  // (its thread uses its engine)
  };
  std::vector<std::unique_ptr<Card>> cards;  // [stage]
  std::vector<std::unique_ptr<Group>> groups;
  std::unordered_map<const GpuWeight*, Group*> of;  // (a group by its first product's weight)
  char* in = nullptr;    // [int8 rows][scales][sums]
  float* out = nullptr;  // [8 x ld 0][8 x ld 1]
  size_t o_sc = 0, o_sum = 0, in_n = 0, out_n = 0;

  // the job: written by the owner's thread before seq
  const Group* job = nullptr;
  int job_T = 0;
  std::atomic<uint64_t> seq{0};
  ze_event_handle_t ready = nullptr;  // (signalled by the owner's last copy of the input)
  std::atomic<bool> off{false}, prompt{false};
  uint64_t ev_n = 0;  // (the events as a ring: one is reset 64 jobs after its use)

  static bool on() {
    static const bool v = getenv("ARC_HYBRID") && atoi(getenv("ARC_HYBRID")) != 0;
    return v;
  }
  // (tests: ARC_HYBRID_FAULT_TEST=throw / hang, one helper's part once, after the load's checks)
  std::atomic<bool> live{false};
  const char* fault_once() const {
    static const char* const m = getenv("ARC_HYBRID_FAULT_TEST");
    static std::atomic<bool> fired{false};
    return m && live && !fired.exchange(true) ? m : nullptr;
  }

  // ---- the helpers
  // the engine's buffers for a product replaced by this card's, and back
  struct Borrow {
    Engine& e;
    cl_mem a, s, b, g, h;
    int t;
    Borrow(Engine& en, const Card& c, int T)
        : e(en), a(en.aq_), s(en.asc_), b(en.absum_), g(en.big_), h(en.hco_), t(en.cur_T_) {
      e.aq_ = c.aq, e.asc_ = c.asc, e.absum_ = c.absum, e.big_ = c.res, e.hco_ = c.hco, e.cur_T_ = T;
      e.h8_last_K_ = -1, e.h8_pre_live_ = false;
    }
    ~Borrow() {
      e.aq_ = a, e.asc_ = s, e.absum_ = b, e.big_ = g, e.hco_ = h, e.cur_T_ = t;
      e.h8_last_K_ = -1, e.h8_pre_live_ = false;
    }
    Borrow(const Borrow&) = delete;
    Borrow& operator=(const Borrow&) = delete;
  };
  void help(int r, const Group& g, int T) {
    Card& c = *cards[r];
    if (g.beside ? r != g.who : g.on[r].empty()) return;
    await_input(ready);
    struct Inside {
      Card& c;
      explicit Inside(Card& x) : c(x) { c.inside = true; }
      ~Inside() { c.inside = false; }
    } inside(c);
    if (failed) throw std::runtime_error("stopped");  // (the owner may have given up on this job: each_done)
    copy(c.in_m, c.aq, 0, 0, (size_t)T * g.K);
    copy(c.in_m, c.asc, o_sc, 0, (size_t)kPad * (g.K / 32) * 4);
    copy(c.in_m, c.absum, o_sum, 0, (size_t)kPad * (g.K / 16) * 2);
    const Borrow b(*c.e, c, T);
    if (g.beside) {
      c.e->ffn_relu2(g.up, g.down, T, kPad, "lend_up_sh", "lend_down_sh");
      copy(c.hco, c.out_m, 0, 0, (size_t)T * g.ld[0] * 4);
    } else {
      // (into its own memory, then one copy a row: written to host memory by the kernel, the outputs crossed a narrow
      //  link as single floats)
      for (const Piece& p : g.on[r]) {
        c.e->linear("lend_rows", p.w, kPad, c.res, p.w.N, 0, 0, true);
        for (int t = 0; t < T; ++t)
          copy(c.res, c.out_m, (size_t)t * p.w.N * 4, (g.base(p.out) + (size_t)t * g.ld[p.out] + p.off) * 4,
               (size_t)p.w.N * 4);
      }
    }
    zrt::sync();
  }
  void work(int r) {
    Card& c = *cards[r];
    zrt::cur = c.dev;
    uint64_t seen = 0;
    auto idle = Clock::now();
    for (long spins = 0;; ++spins) {
      if (quit.load(std::memory_order_relaxed)) return;
      const uint64_t s = seq.load(std::memory_order_acquire);
      if (s == seen) {  // (a token's jobs come every ms: spin; none for 20 ms: sleep; none for 2 s: sleep longer)
        _mm_pause();
        if (spins % 256 == 0)
          if (const double t = seconds(idle); t > 0.02)
            std::this_thread::sleep_for(std::chrono::microseconds(t > 2 ? 5000 : 200));
        continue;
      }
      seen = s;
      if (r != job->owner && !failed.load(std::memory_order_acquire)) {
        try {
          if (const char* m = fault_once()) {
            if (strcmp(m, "hang")) throw std::runtime_error("forced fault (ARC_HYBRID_FAULT_TEST)");
            while (!quit) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            return;
          }
          help(r, *job, job_T);
        } catch (const std::exception& x) {
          fail("GPU " + std::to_string(c.dev->index) + ": " + x.what());
        } catch (...) {
          fail("GPU " + std::to_string(c.dev->index) + ": unknown error");
        }
      }
      c.done.store(s, std::memory_order_release);
      idle = Clock::now();
    }
  }

  // ---- the owner
  // calls f(r) for every other GPU as soon as its part is done; false: one failed, or none came for limit_s
  template <class Fn>
  bool each_done(uint64_t s, int own, Fn&& f) {
    uint64_t left = ((uint64_t)1 << cards.size()) - 1;
    const auto t0 = Clock::now();
    for (long n = 1; left; ++n) {
      for (int r = 0; r < (int)cards.size(); ++r) {
        if (!(left >> r & 1) || cards[r]->done.load(std::memory_order_acquire) < s) continue;
        left &= ~((uint64_t)1 << r);
        if (r != own && !failed.load(std::memory_order_acquire)) f(r);
      }
      if (left && n % 4096 == 0 && seconds(t0) > limit_s) {
        std::string w = "no answer within " + std::to_string((int)limit_s) + " s from GPU";
        for (int r = 0; r < (int)cards.size(); ++r)
          if (left >> r & 1) w += " " + std::to_string(cards[r]->dev->index);
        fail(w);
        // (one that is inside its engine may still write there: the layers it owns cannot go on)
        for (int r = 0; r < (int)cards.size(); ++r)
          if ((left >> r & 1) && cards[r]->inside) stop(), throw zrt::GpuWaitError("ARC_HYBRID=1: " + why);
        return false;
      }
      _mm_pause();
    }
    return !failed.load(std::memory_order_acquire);
  }
  uint64_t post(Engine& e, const Group& g, int T) {
    const Card& me = *cards[g.owner];
    copy(e.aq_, me.in_m, 0, 0, (size_t)T * g.K);
    copy(e.absum_, me.in_m, 0, o_sum, (size_t)kPad * (g.K / 16) * 2);
    ready = evs[ev_n++ % evs.size()];
    ZE_CHECK(zeEventHostReset(ready));
    const zrt::WhyDefault wd("copy");
    ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), me.in_m->ptr + o_sc, e.asc_->ptr,
                                           (size_t)kPad * (g.K / 32) * 4, ready, 0, nullptr));
    job = &g, job_T = T;
    return seq.fetch_add(1, std::memory_order_acq_rel) + 1;
  }
  static void run_home(Engine& e, const Group& g, int T, const cl_mem* outs) {
    if (g.beside) return e.ffn_relu2(*g.home[0].w, *g.home[1].w, T, kPad, g.home[0].name, g.home[1].name);
    H8Share sh(&e);
    for (const Home& h : g.home) e.linear(h.name, *h.w, kPad, outs[h.out], g.ld[h.out], h.off, 0, true);
  }
  // the owner's rows, then the others' as they come; false: a helper failed, the outputs are not whole
  bool gather(Engine& e, const Group& g, int T, const cl_mem* outs, uint64_t s) {
    const Card& me = *cards[g.owner];
    for (const Piece& p : g.on[g.owner]) e.linear("lend_rows", p.w, kPad, outs[p.out], g.ld[p.out], p.off, 0, true);
    return each_done(s, g.owner, [&](int r) {
      for (const Piece& p : g.on[r])
        for (int t = 0; t < T; ++t) {
          const size_t at = (size_t)t * g.ld[p.out] + p.off;
          copy(me.out_m, outs[p.out], (g.base(p.out) + at) * 4, at * 4, (size_t)p.w.N * 4);
        }
    });
  }
  void stop() {
    if (off.exchange(true)) return;
    LOG_WRN("inferzero: ARC_HYBRID=1: sharing is off from here on (%s); every layer's GPU runs its own products\n",
            why.c_str());
  }
  bool takes(const Group& g, const Engine& e, int T, int Mp) const {
    return !off.load(std::memory_order_relaxed) && !prompt.load(std::memory_order_relaxed) && T >= 1 && T <= kRows &&
           Mp == kPad && T == e.cur_T_ && cards[g.owner]->e == &e;
  }

  // ---- load
  static std::vector<double> shares(int S, const std::vector<int>& gpu) {
    std::vector<double> sh(S, 1.0), v;
    const char* s = getenv("ARC_HYBRID_SHARES");
    if (!s) return sh;
    for (const char* p = s; *p;) {
      char* q = nullptr;
      v.push_back(strtod(p, &q));
      if (q == p || (*q && *q != ',')) throw std::runtime_error("ARC_HYBRID_SHARES: numbers with commas between them");
      p = *q ? q + 1 : q;
    }
    if ((int)v.size() != S) throw std::runtime_error("ARC_HYBRID_SHARES: one share a GPU");
    for (int r = 0; r < S; ++r) {
      if (!std::isfinite(v[gpu[r]]) || v[gpu[r]] < 0) throw std::runtime_error("ARC_HYBRID_SHARES: shares from 0 up");
      sh[r] = v[gpu[r]];
    }
    return sh;
  }
  struct Part {
    std::vector<const char*> suffixes;  // (the tensor's name after its block's; several: the load stacked them)
    const GpuWeight* w;
    const char* name;
    int out, off;
  };
  // a group of `parts` cut over the GPUs by rows, one after the other; null: it stays with its owner
  std::unique_ptr<Group> cut_rows(int il, int owner, const std::vector<Part>& parts, int ld0, int ld1,
                                  const std::vector<double>& sh) const {
    Engine& e = *cards[owner]->e;
    auto g = std::make_unique<Group>();
    g->il = il, g->owner = owner, g->ld[0] = ld0, g->ld[1] = ld1;
    g->on.resize(cards.size());
    const std::string pre = il < 0 ? "" : "blk." + std::to_string(il) + ".";
    struct Src {  // a matrix of the file, its rows from column `off` of output `out`
      const GgufTensor* t;
      int out, off;
    };
    std::vector<Src> ts;
    int W = 0, unit = 0;
    size_t bytes = 0;
    for (const Part& p : parts) {
      if (!p.w->N || !p.w->raw || p.w->host || p.w->outch || (g->K && g->K != p.w->K)) return nullptr;
      g->K = p.w->K;
      int n = 0;  // (the rows of p.w so far: one matrix of the file, or several the load stacked)
      for (const char* suffix : p.suffixes) {
        const lend_rules::Rule* rule = lend_rules::find(pre + suffix);
        if (!rule || rule->how != lend_rules::How::Rows || !e.f_.find(pre + suffix)) return nullptr;
        const GgufTensor& t = e.T(pre + suffix);
        // (a matrix the load requantized or padded: not the file's rows)
        if (t.dims[1] < 1 || (int)t.dims[0] != p.w->K || t.type != p.w->type || t.nbytes % t.dims[1]) return nullptr;
        ts.push_back({&t, p.out, p.off + n});
        n += (int)t.dims[1], bytes += t.nbytes, unit = std::max(unit, rule->unit);
      }
      if (n != p.w->N) return nullptr;
      W += n;
      g->home.push_back({p.w, p.name, p.out, p.off});
    }
    if (g->K % 256 || bytes < kMinBytes) return nullptr;
    const std::vector<int> c = lend_rules::cut(W, sh, unit);
    if (c.empty() || c[owner + 1] - c[owner] == W) return nullptr;
    for (int r = 0; r < (int)cards.size(); ++r) {
      zrt::cur = cards[r]->dev;
      std::vector<uint8_t> rows;
      Piece pc;
      uint32_t type = 0;
      int n = 0;
      auto put = [&] {
        if (n) pc.w = cards[r]->e->make_weight(type, rows.data(), rows.size(), n, g->K), g->on[r].push_back(pc);
        rows.clear(), n = 0;
      };
      int at = 0;
      for (const Src& p : ts) {
        const int N = (int)p.t->dims[1], a = std::max(c[r], at), b = std::min(c[r + 1], at + N);
        if (a < b) {
          const int col = p.off + a - at;
          if (n && (type != p.t->type || pc.out != p.out || pc.off + n != col)) put();
          if (!n) type = p.t->type, pc.out = p.out, pc.off = col;
          const size_t rb = p.t->nbytes / (size_t)N;
          rows.insert(rows.end(), p.t->data + (size_t)(a - at) * rb, p.t->data + (size_t)(b - at) * rb);
          n += b - a;
        }
        at += N;
      }
      put();
    }
    return g;
  }
  // a relu2 shared expert whole on the GPU with the largest share besides its owner; null: it stays
  std::unique_ptr<Group> beside(int il, int owner, const GpuWeight& up, const GpuWeight& down,
                                const std::vector<double>& sh) const {
    Engine& e = *cards[owner]->e;
    const std::string p = "blk." + std::to_string(il) + ".";
    for (const char* n : {"ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
      const lend_rules::Rule* rule = lend_rules::find(p + n);
      if (!rule || rule->how != lend_rules::How::Beside || !e.f_.find(p + n)) return nullptr;
    }
    if (up.host || down.host || up.outch || down.outch || up.K % 256 || up.N % 256 ||
        e.T(p + "ffn_up_shexp.weight").nbytes + e.T(p + "ffn_down_shexp.weight").nbytes < kMinBytes)
      return nullptr;
    int who = -1;
    for (int r = 0; r < (int)cards.size(); ++r)
      if (r != owner && sh[r] > 0 && (who < 0 || sh[r] > sh[who])) who = r;
    if (who < 0 || !(sh[owner] > 0)) return nullptr;
    auto g = std::make_unique<Group>();
    g->il = il, g->owner = owner, g->K = up.K, g->ld[0] = down.N, g->beside = true, g->who = who;
    g->on.resize(cards.size());
    g->home = {{&up, "gemm_up_sh"}, {&down, "gemm_down_sh"}};
    zrt::cur = cards[who]->dev;
    g->up = cards[who]->e->load_w(p + "ffn_up_shexp.weight");
    g->down = cards[who]->e->load_w(p + "ffn_down_shexp.weight");
    return g;
  }
  // the slices are read by one GEMV of up to 8 rows only: no repacked copy for prompt chunks beside them
  struct RawOnly {
    std::vector<std::pair<Engine*, bool>> was;
    explicit RawOnly(const std::vector<Engine*>& es) {
      for (Engine* e : es) was.push_back({e, e->w8_resident}), e->w8_resident = false;
    }
    ~RawOnly() {
      for (auto& [e, v] : was) e->w8_resident = v;
    }
  };
  // One group's rows on every GPU against its owner's own product, bit for bit, for 1, 3 and 8 rows of made-up input.
  // Unlike GPUs may take other forms of a product, with its sums in another order
  bool same_bits(const Group& g) {
    Card& me = *cards[g.owner];
    zrt::cur = me.dev;
    Engine& e = *me.e;
    const size_t n = (g.base(1) + (size_t)kRows * g.ld[1]) * 4;
    const cl_mem got = me.res, want = me.hco;  // (as large as the largest group's outputs)
    std::vector<char> h(in_n);
    uint32_t x = 2463534242u;
    const auto next = [&] { return x ^= x << 13, x ^= x >> 17, x ^= x << 5; };
    for (size_t i = 0; i < o_sc; ++i) h[i] = (char)((int)(next() % 255) - 127);
    for (size_t i = o_sc; i + 4 <= o_sum; i += 4) {
      const float f = 0.001f + (float)(next() % 1000) * 1e-5f;
      memcpy(&h[i], &f, 4);
    }
    for (size_t i = o_sum; i + 2 <= in_n; i += 2) {
      const int16_t v = (int16_t)((int)(next() % 2001) - 1000);
      memcpy(&h[i], &v, 2);
    }
    for (const int T : {1, 3, kRows}) {
      Borrow b(e, me, T);
      const auto fill_in = [&] {
        CL_CHECK(clEnqueueWriteBuffer(nullptr, me.aq, CL_TRUE, 0, (size_t)T * g.K, h.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueWriteBuffer(nullptr, me.asc, CL_TRUE, 0, (size_t)kPad * (g.K / 32) * 4, h.data() + o_sc, 0,
                                      nullptr, nullptr));
        CL_CHECK(clEnqueueWriteBuffer(nullptr, me.absum, CL_TRUE, 0, (size_t)kPad * (g.K / 16) * 2, h.data() + o_sum,
                                      0, nullptr, nullptr));
        e.h8_last_K_ = -1;
      };
      const auto outs = [&](cl_mem m) {
        return std::array<cl_mem, 2>{m, g.ld[1] ? e.from(m, g.base(1) * 4) : nullptr};
      };
      std::vector<float> a(n / 4), c(n / 4);
      fill_in();
      e.big_ = got, e.hco_ = want;  // (beside: ffn_relu2's middle and output)
      run_home(e, g, T, outs(want).data());
      CL_CHECK(clEnqueueReadBuffer(nullptr, want, CL_TRUE, 0, n, a.data(), 0, nullptr, nullptr));
      fill_in();
      const uint64_t s = post(e, g, T);
      const bool ok = g.beside ? each_done(s, g.owner, [&](int) { copy(me.out_m, got, 0, 0, (size_t)T * g.ld[0] * 4); })
                               : gather(e, g, T, outs(got).data(), s);
      zrt::sync();
      if (!ok) throw std::runtime_error(why);
      CL_CHECK(clEnqueueReadBuffer(nullptr, got, CL_TRUE, 0, n, c.data(), 0, nullptr, nullptr));
      for (int o = 0; o < 2; ++o)
        for (int t = 0; t < T; ++t) {
          const size_t at = g.base(o) + (size_t)t * g.ld[o];
          if (g.ld[o] && memcmp(&a[at], &c[at], (size_t)g.ld[o] * 4)) return false;
        }
    }
    return true;
  }

  // stages: the split's engines in layer order; gpu[r]: the GPU of stage r
  Lend(const std::vector<Engine*>& es, const std::vector<int>& gpu) {
    const int S = (int)es.size();
    if (S < 2 || S > 32) throw std::runtime_error("it takes 2 to 32 GPUs");
    const std::vector<double> sh = shares(S, gpu);
    for (int r = 0; r < S; ++r) {
      Engine& e = *es[r];
      zrt::Dev* const d = zrt::devs[gpu[r]];
      if (d->zctx_iso) throw std::runtime_error("ARC_PP_XRAM=1: the GPUs share no host memory");
      // (buffers() makes the host memory and the events in zrt::ctx: another driver's GPU knows neither)
      if (zrt::ctx_of(*d) != zrt::ctx)
        throw std::runtime_error("the GPUs are on different drivers: no shared host memory");
      // (H8's float copy of the activations is for passes of 9 rows and more, h8_takes: never read here)
      if (e.q2mm_) throw std::runtime_error("two-pass activations (Precise mode): not yet");
      if (e.hp.moe && e.stream_ && !e.all_experts_cached()) throw std::runtime_error("a GPU streams experts");
      cards.push_back(std::make_unique<Card>());
      cards[r]->e = &e, cards[r]->dev = d;
    }
    struct Back {
      zrt::Dev* d = zrt::cur;
      ~Back() { zrt::cur = d; }
    } back;
    room(es, sh);
    const RawOnly raw(es);
    std::vector<size_t> g0;
    for (Engine* e : es) g0.push_back(e->gpu_bytes);
    for (int r = 0; r < S; ++r)
      for (Layer& L : es[r]->layers_)
        if (L.il >= es[r]->pp_lo() && L.il < es[r]->pp_hi() && L.il < es[r]->hp.n_layer) layer(*es[r], r, L, sh);
    Engine& last = *es[S - 1];
    if (sh[S - 1] > 0 && last.hp.softcap <= 0.0f && last.lm_head_.N == last.n_logits())
      add(cut_rows(-1, S - 1, {{{"output.weight"}, &last.lm_head_, "lm_head", 0, 0}}, last.lm_head_.N, 0, sh));
    if (groups.empty()) throw std::runtime_error("no product of this model is large enough, or of a kind it can cut");
    buffers();
    std::vector<zrt::Dev*> ds;
    for (auto& c : cards) ds.push_back(c->dev);
    make_events(ds, 64);
    try {
      for (int r = 0; r < S; ++r) cards[r]->th = std::thread([this, r] { work(r); });
      int kept = 0;
      for (auto& g : groups) {
        if (same_bits(*g)) of[g->home[0].w] = g.get(), ++kept;
        else
          zlog::eprintf("inferzero: ARC_HYBRID=1: %s: a GPU's rows differ from GPU %d's in the last bits, not shared "
                        "(ARC_HYBRID_SHARES with a 0 leaves a GPU out)\n", g->label().c_str(), gpu[g->owner]);
      }
      live = true;
      if (!kept) throw std::runtime_error("the GPUs' results differ in the last bits");
      double held = 0;
      for (int r = 0; r < S; ++r) held += (double)(es[r]->gpu_bytes - g0[r]);
      zlog::eprintf("inferzero: ARC_HYBRID=1: a reply's large dense products shared by %d GPUs, %d of %d groups, "
                    "%.2f GiB held twice\n", S, kept, (int)groups.size(), held / 1073741824.0);
    } catch (...) {
      join();
      throw;
    }
  }
  void add(std::unique_ptr<Group> g) {
    if (g) groups.push_back(std::move(g));
  }
  // the groups of one layer
  void layer(Engine& e, int r, const Layer& L, const std::vector<double>& sh) {
    if (!(sh[r] > 0)) return;
    const Hparams& hp = e.hp;
    const std::string p = "blk." + std::to_string(L.il) + ".";
    if (hp.recurrent(L.il) && !hp.mamba2) {  // (DeltaNet's inputs: a fused qkv, or q, k and v; then the gate)
      const int cq = hp.ssm_nk * hp.ssm_d_state, ck = cq * hp.gdn_steps, C = hp.conv_dim(), Di = hp.ssm_d_inner;
      if (L.wq.N)
        add(cut_rows(L.il, r, {{{"attn_q.weight"}, &L.wq, "gemm_q", 0, 0},
                               {{"attn_k.weight"}, &L.wk, "gemm_k", 0, cq},
                               {{"attn_v.weight"}, &L.wv, "gemm_v", 0, cq + ck},
                               {{"attn_gate.weight"}, &L.z, "gemm_z", 1, 0}},
                     C, Di, sh));
      else if (e.f_.find(p + "attn_qkv.weight"))
        add(cut_rows(L.il, r, {{{"attn_qkv.weight"}, &L.qkv, "gemm_qkv", 0, 0},
                               {{"attn_gate.weight"}, &L.z, "gemm_z", 1, 0}},
                     C, Di, sh));
      else if (L.qkv.N)  // (q, k and v of their own, stacked at load: ARC_STREAMS_QZ)
        add(cut_rows(L.il, r, {{{"attn_q.weight", "attn_k.weight", "attn_v.weight"}, &L.qkv, "gemm_qkv", 0, 0},
                               {{"attn_gate.weight"}, &L.z, "gemm_z", 1, 0}},
                     C, Di, sh));
    }
    if (hp.ffn_relu2 && !hp.one_mixer && L.ffn == 1) {
      add(cut_rows(L.il, r, {{{"ffn_up.weight"}, &L.up, "gemm_up", 0, 0}}, L.up.N, 0, sh));
      add(cut_rows(L.il, r, {{{"ffn_down.weight"}, &L.down, "gemm_down", 0, 0}}, L.down.N, 0, sh));
    } else if (hp.ffn_relu2 && !hp.one_mixer && L.ffn == 2) {
      add(beside(L.il, r, L.up_sh, L.down_sh, sh));
    } else if (!hp.ffn_relu2 && !hp.streams() && !hp.moe_layer(L.il) && L.up.N) {
      const int F = hp.n_ff;  // (layer_ffn's rows [gate | up]; its down product adds into the residual: not shared)
      add(cut_rows(L.il, r, {{{"ffn_gate.weight"}, &L.gate, "gemm_gate", 0, 0},
                             {{"ffn_up.weight"}, &L.up, "gemm_up", 0, F}},
                   2 * F, 0, sh));
    }
  }
  // the slices need room beside what the load took: the driver's free memory, where it tells, less 1 GiB
  void room(const std::vector<Engine*>& es, const std::vector<double>& sh) const {
    double sum = 0, bytes = 0;
    for (double x : sh) sum += x;
    if (!(sum > 0)) throw std::runtime_error("ARC_HYBRID_SHARES: a share above 0");
    Engine& e0 = *es[0];
    const auto size = [&](const std::string& n) { return e0.f_.find(n) ? (double)e0.T(n).nbytes : 0.0; };
    for (int l = 0; l < e0.hp.n_layer; ++l)
      for (const lend_rules::Rule& r : lend_rules::kRules)
        if (r.how != lend_rules::How::Slices) bytes += size("blk." + std::to_string(l) + "." + r.suffix);
    bytes += size("output.weight");
    for (int r = 0; r < (int)es.size(); ++r) {
      uint64_t free = 0, total = 0;
      const double need = bytes * sh[r] / sum;
      if (!ze_sysman_mem(cards[r]->dev->dev, free, total) || (double)free >= need + 1073741824.0) continue;
      char t[160];
      snprintf(t, sizeof t, "GPU %d has %.1f GiB free, its slices take up to %.1f and 1 stays free (a smaller --ctx)",
               cards[r]->dev->index, free / 1073741824.0, need / 1073741824.0);
      throw std::runtime_error(t);
    }
  }
  void buffers() {
    size_t K = 0, F = 0;
    for (const auto& g : groups) {
      K = std::max(K, (size_t)g->K);
      out_n = std::max(out_n, (size_t)kRows * (g->ld[0] + g->ld[1]) * 4);
      if (g->beside) K = std::max(K, (size_t)g->up.N), F = std::max(F, (size_t)std::max(g->up.N, g->down.N));
    }
    const size_t res = std::max(out_n, (size_t)kPad * F * 4);
    K = (K + 511) / 512 * 512;
    o_sc = (size_t)kPad * K, o_sum = o_sc + (size_t)kPad * (K / 32) * 4, in_n = o_sum + (size_t)kPad * (K / 16) * 2;
    in = (char*)zrt::host_alloc(in_n);
    out = (float*)zrt::host_alloc(out_n);
    for (auto& c : cards) {
      zrt::cur = c->dev;
      c->aq = c->e->buf(o_sc), c->asc = c->e->buf(o_sum - o_sc), c->absum = c->e->buf(in_n - o_sum);
      c->res = c->e->buf(res), c->hco = c->e->buf(res);
      c->in_m = zrt::wrap(in, in_n), c->out_m = zrt::wrap(out, out_n);
    }
  }
  // false: a helper still runs 10 s later, stuck in its driver (its GPU hangs): this and its engine must stay
  bool join() {
    quit = true;
    const auto t0 = Clock::now();
    const uint64_t s = seq.load();
    for (auto& c : cards)
      while (c->th.joinable() && c->done.load(std::memory_order_acquire) < s && failed && seconds(t0) < 10)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    bool all = true;
    for (auto& c : cards) {
      if (!c->th.joinable()) continue;
      if (failed && c->done.load(std::memory_order_acquire) < s && !fault_hung()) c->th.detach(), all = false;
      else c->th.join();
    }
    return all;
  }
  static bool fault_hung() {  // (the forced hang leaves its loop on quit)
    const char* m = getenv("ARC_HYBRID_FAULT_TEST");
    return m && !strcmp(m, "hang");
  }
  ~Lend() {
    join();
    if (in) zrt::mem_free(zrt::ctx, in);
    if (out) zrt::mem_free(zrt::ctx, out);
  }
  Lend(const Lend&) = delete;
  Lend& operator=(const Lend&) = delete;
};

// Whether the group whose first product is w goes out in this pass: the caller then takes the steps after it in their
// own launches (no conv or token choice in the product's) and calls lend_run
inline bool Engine::lend_takes(const GpuWeight& w, int T, int Mp) const {
  if (!lend_) return false;
  const auto it = lend_->of.find(&w);
  return it != lend_->of.end() && lend_->takes(*it->second, *this, T, Mp);
}
// the group's products, its input quantized in aq_, into its outputs as the layer's own calls write them
inline void Engine::lend_run(const GpuWeight& w, int T, cl_mem out0, cl_mem out1) {
  Lend& h = *lend_;
  const Lend::Group& g = *h.of.at(&w);
  const cl_mem outs[2] = {out0, out1};
  if (out0 == logits_) ++logits_gen_;  // (new rows there, as linear() counts)
  if (h.gather(*this, g, T, outs, h.post(*this, g, T))) return;
  h.stop();
  Lend::run_home(*this, g, T, outs);
}
// a shared expert started on another GPU, its input in aq_; 0: not lent, the caller's own
inline uint64_t Engine::lend_beside(const GpuWeight& up, int T, int Mp) {
  return lend_takes(up, T, Mp) ? lend_->post(*this, *lend_->of.at(&up), T) : 0;
}
// its output into hco_; false: the helper failed, the caller runs it itself
inline bool Engine::lend_beside_get(uint64_t s, const GpuWeight& up, int T) {
  Lend& h = *lend_;
  const Lend::Group& g = *h.of.at(&up);
  if (h.each_done(s, g.owner, [](int) {})) {
    Lend::copy(h.cards[g.owner]->out_m, hco_, 0, 0, (size_t)T * g.ld[0] * 4);
    return true;
  }
  h.stop();
  return false;
}
