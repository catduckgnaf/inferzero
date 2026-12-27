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
  };
  std::vector<std::unique_ptr<Card>> cards;  // [stage]
  int E = 0, C = 0, Di = 0;
  char* in = nullptr;    // [aq 8 x E][asc 8 x E / 32 f32][absum 8 x E / 16 i16]
  float* out = nullptr;  // [8 x C][8 x Di]
  cl_mem in_m = nullptr, out_m = nullptr;
  size_t o_sc = 0, o_sum = 0, o_end = 0;
  // the job: written by the layer's GPU's thread before seq
  int il = 0, T = 0, Mp = 0, owner = 0;
  bool a32 = false;
  std::atomic<uint64_t> seq{0};
  std::atomic<bool> quit{false}, failed{false}, pipe{false};  // (pipe: a prompt runs over the stages at once)
  std::string why;
  uint64_t groups = 0;
  double wait_us = 0;

  static bool on() {
    static const bool v = getenv("ARC_HYBRID") && atoi(getenv("ARC_HYBRID")) != 0;
    return v;
  }
  void slices(Card& c) {
    Engine& e = *c.e;
    for (Piece& p : c.layers[il]) {
      e.linear(p.z ? "hyb_z" : "hyb_qkv", p.w, Mp, out_m, p.z ? Di : C, (p.z ? 8 * C : 0) + p.off, 0, a32);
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
          Engine& e = *c.e;
          const int T0 = e.cur_T_;
          e.cur_T_ = T;
          copy(in_m, e.aq_, 0, 0, (size_t)T * E);
          copy(in_m, e.asc_, o_sc, 0, (size_t)Mp * (E / 32) * 4);
          copy(in_m, e.absum_, o_sum, 0, (size_t)Mp * (E / 16) * 2);
          e.h8_last_K_ = -1;
          slices(c);
          zrt::sync();
          e.cur_T_ = T0;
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
    o_sc = (size_t)8 * E, o_sum = o_sc + (size_t)8 * (E / 32) * 4, o_end = o_sum + (size_t)8 * (E / 16) * 2;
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
    in = (char*)zrt::host_alloc(o_end);
    out = (float*)zrt::host_alloc((size_t)8 * W * 4);
    in_m = zrt::wrap(in, o_end);
    out_m = zrt::wrap(out, (size_t)8 * W * 4);
    for (int r = 0; r < S; ++r) cards[r]->th = std::thread([this, r] { work(r); });
    zlog::eprintf("inferzero: ARC_HYBRID=1: a reply's DeltaNet input products on all %d GPUs (%.2f GiB held twice)\n", S,
                  held / 1073741824.0);
  }
  ~Hybrid() {
    quit = true;
    for (auto& c : cards)
      if (c->th.joinable()) c->th.join();
    if (groups) zlog::eprintf("inferzero: ARC_HYBRID: %llu groups, %.1f us each waiting for the other GPUs\n",
                              (unsigned long long)groups, wait_us / groups);
  }
};

// q / k / v into bigc and the gate's rows into zc over all the GPUs; false: not this pass, the caller's own products
inline bool Engine::hyb_qkvz(Layer& L, int T, int Mp, cl_mem bigc, cl_mem zc, bool a32) {
  if (!hyb_ || T > 8 || Mp > 8 || T != cur_T_ || hyb_->pipe.load(std::memory_order_relaxed)) return false;
  Hybrid& h = *hyb_;
  const size_t E = h.E;
  Hybrid::copy(aq_, h.in_m, 0, 0, (size_t)T * E);
  Hybrid::copy(asc_, h.in_m, 0, h.o_sc, (size_t)Mp * (E / 32) * 4);
  Hybrid::copy(absum_, h.in_m, 0, h.o_sum, (size_t)Mp * (E / 16) * 2);
  zrt::sync();
  h.il = L.il, h.T = T, h.Mp = Mp, h.owner = hyb_stage_, h.a32 = a32;
  const uint64_t s = h.seq.fetch_add(1, std::memory_order_acq_rel) + 1;
  h.slices(*h.cards[hyb_stage_]);
  zrt::sync();
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < (int)h.cards.size(); ++r)
    while (h.cards[r]->done.load(std::memory_order_acquire) < s) _mm_pause();
  h.wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  ++h.groups;
  if (h.failed) throw std::runtime_error("ARC_HYBRID: a GPU's slice failed: " + h.why);
  Hybrid::copy(h.out_m, bigc, 0, 0, (size_t)T * h.C * 4);
  Hybrid::copy(h.out_m, zc, (size_t)8 * h.C * 4, 0, (size_t)T * h.Di * 4);
  return true;
}
