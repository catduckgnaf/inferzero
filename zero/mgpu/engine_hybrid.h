// The hybrid split (ARC_HYBRID=1, opt-in, a prototype): a layer split (--split layer) whose GPUs share the DeltaNet
// input products of a 1-8 token pass. Prompts, the experts, the caches and the states stay as in the layer split. For
// each DeltaNet layer with its own q / k / v / gate matrices every GPU holds a slice of the rows of [q | k | v] and of
// z, of every such layer. The layer's GPU puts the quantized input rows into host memory and waits for its list; each
// GPU (a thread each) copies them in, runs its slice, writes its outputs to host memory; the layer's GPU copies the
// outputs in. The same GEMV per row on the same input. The weights are held a second time in slices.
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
  struct Piece {
    GpuWeight w;
    bool z = false;  // (of the gate's rows, else of [q | k | v])
    int off = 0;     // (its first row there)
  };
  struct Card {
    Engine* e = nullptr;
    zrt::Dev* dev = nullptr;
    std::vector<std::vector<Piece>> layers;  // [layer]
    std::thread th;
    std::atomic<uint64_t> done{0};
    // (the host buffers as this GPU's: the runtime takes a kernel argument for a buffer only if its own GPU knows it)
    cl_mem in_m = nullptr, out_m = nullptr;
  };
  std::vector<std::unique_ptr<Card>> cards;  // [stage]
  int E = 0, C = 0, Di = 0;
  static constexpr int kPad = 16;  // (the padded rows of a pass of up to 8, forward's Mp: the scales' stride)
  char* in = nullptr;    // [aq 8 x E][asc E / 32 x kPad f32]
  float* out = nullptr;  // [8 x C][8 x Di]
  size_t o_sc = 0, o_end = 0;
  // the job: written by the layer's GPU's thread before seq
  int il = 0, T = 0, Mp = 0, owner = 0;
  bool a32 = false;
  std::atomic<uint64_t> seq{0};
  std::atomic<bool> quit{false}, failed{false}, pipe{false};  // (pipe: a prompt runs over the stages at once)
  std::string why;
  // ARC_HYBRID=2: each part timed, with a wait more before and after a group (so the replies are slower): a line every
  // 1,024 groups, us a group: the layer's GPU's input copied out, its own slice, the wait for the others, the outputs
  // copied in by the layer's GPU; each GPU as a helper from the job seen to its outputs written
  uint64_t groups = 0;
  double us_in = 0, us_own = 0, us_wait = 0;
  std::vector<double> us_back, us_help;
  std::vector<uint64_t> n_back, n_help;
  static bool timed() {
    static const bool v = getenv("ARC_HYBRID") && atoi(getenv("ARC_HYBRID")) == 2;
    return v;
  }
  using Clock = std::chrono::steady_clock;
  static double us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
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
  }

  static bool on() {
    static const bool v = getenv("ARC_HYBRID") && atoi(getenv("ARC_HYBRID")) != 0;
    return v;
  }
  void slices(Card& c) {
    Engine& e = *c.e;
    for (Piece& p : c.layers[il]) {
      e.linear(p.z ? "hyb_z" : "hyb_qkv", p.w, Mp, c.out_m, p.z ? Di : C, (p.z ? 8 * C : 0) + p.off, 0, a32);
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
      if (r != owner && !failed.load()) {
        try {
          const auto t0 = Clock::now();
          Engine& e = *c.e;
          const int T0 = e.cur_T_;
          e.cur_T_ = T;
          copy(c.in_m, e.aq_, 0, 0, (size_t)T * E);
          copy(c.in_m, e.asc_, o_sc, 0, (size_t)Mp * (E / 32) * 4);
          e.h8_last_K_ = -1;
          slices(c);
          zrt::sync();
          e.cur_T_ = T0;
          us_help[r] += us(t0, Clock::now()), ++n_help[r];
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
    o_sc = (size_t)8 * E, o_end = o_sc + (size_t)kPad * (E / 32) * 4;
    size_t held = 0;
    for (int r = 0; r < S; ++r) {
      auto c = std::make_unique<Card>();
      c->e = es[r], c->dev = devs[r];
      c->layers.resize(hp.n_layer);
      zrt::cur = c->dev;
      const size_t g0 = c->e->gpu_bytes;
      for (int l = 0; l < hp.n_layer; ++l) {
        if (!hp.recurrent(l)) continue;
        const std::string p = "blk." + std::to_string(l) + ".";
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
    in = (char*)zrt::host_alloc(o_end);
    out = (float*)zrt::host_alloc((size_t)8 * W * 4);
    for (auto& c : cards) {
      zrt::cur = c->dev;
      c->in_m = zrt::wrap(in, o_end);
      c->out_m = zrt::wrap(out, (size_t)8 * W * 4);
    }
    for (int r = 0; r < S; ++r) cards[r]->th = std::thread([this, r] { work(r); });
    zlog::eprintf("inferzero: ARC_HYBRID=1: a reply's DeltaNet input products on all %d GPUs (%.2f GiB held twice)\n", S,
                  held / 1073741824.0);
  }
  ~Hybrid() {
    quit = true;
    for (auto& c : cards)
      if (c->th.joinable()) c->th.join();
  }
};

// q / k / v into bigc and the gate's rows into zc over all the GPUs; false: not this pass, the caller's own products
inline bool Engine::hyb_qkvz(Layer& L, int T, int Mp, cl_mem bigc, cl_mem zc, bool a32) {
  if (!hyb_ || T > 8 || Mp > Hybrid::kPad || T != cur_T_ || hyb_->pipe.load(std::memory_order_relaxed)) return false;
  static std::atomic<bool> said{false};
  if (!said.exchange(true)) zlog::eprintf("inferzero: ARC_HYBRID: the first group of a reply runs on all the GPUs\n");
  Hybrid& h = *hyb_;
  const size_t E = h.E;
  const Hybrid::Card& me = *h.cards[hyb_stage_];
  const bool tm = Hybrid::timed();
  if (tm) zrt::sync();
  const auto t0 = Hybrid::Clock::now();
  Hybrid::copy(aq_, me.in_m, 0, 0, (size_t)T * E);
  Hybrid::copy(asc_, me.in_m, 0, h.o_sc, (size_t)Mp * (E / 32) * 4);
  zrt::sync();  // (no activation sums: Q8_0 rows have no mins)
  const auto t1 = Hybrid::Clock::now();
  h.il = L.il, h.T = T, h.Mp = Mp, h.owner = hyb_stage_, h.a32 = a32;
  const uint64_t s = h.seq.fetch_add(1, std::memory_order_acq_rel) + 1;
  h.slices(*h.cards[hyb_stage_]);
  zrt::sync();
  const auto t2 = Hybrid::Clock::now();
  for (int r = 0; r < (int)h.cards.size(); ++r)
    while (h.cards[r]->done.load(std::memory_order_acquire) < s) _mm_pause();
  const auto t3 = Hybrid::Clock::now();
  if (h.failed) throw std::runtime_error("ARC_HYBRID: a GPU's slice failed: " + h.why);
  Hybrid::copy(me.out_m, bigc, 0, 0, (size_t)T * h.C * 4);
  Hybrid::copy(me.out_m, zc, (size_t)8 * h.C * 4, 0, (size_t)T * h.Di * 4);
  if (tm) {
    zrt::sync();
    h.us_back[hyb_stage_] += Hybrid::us(t3, Hybrid::Clock::now()), ++h.n_back[hyb_stage_];
    h.us_in += Hybrid::us(t0, t1), h.us_own += Hybrid::us(t1, t2), h.us_wait += Hybrid::us(t2, t3);
    if (++h.groups % 1024 == 0) h.say();
  }
  return true;
}
