// The transformer of an image or audio encoder, written once for every model (2026-12-16; docs/design-shared-gemm.md
// 3.3): the weights' loading, the matrix products, the norms, and a layer's chain. An encoder (zero/vision_qwen3vl.h,
// zero/audio_qwen3a.h) gives its description (Encoder::Desc), what comes before and after the layers, and its own step
// from the q / k / v rows to the heads (heads(): the rotary positions differ per model). The products run on the shared
// GEMM layer: the engine's int8 GEMM in two passes, or the f16 strategy (zero/gemm/strategies/f16.h); the attention on
// zero/gemm/strategies/vit_attn.h. So a new form of either reaches every encoder.
//
// A layer, rows [N][E] in x_:
//   hn = ln1(x); h = [q | k | v] = hn . W (one matrix or three), their bias; heads(): h -> q_, k_, v_ in f16 per head
//   x += attention . W_out, + bias; hn = ln2(x); h = act(hn . W_up + bias); x += h . W_down, + bias
// NemoChonk's (Desc::gated): RMS norms, no biases, a gated FFN (gate's SiLU times up)
#pragma once
#include "engine.h"
#include "../src/gguf.h"
#include "../src/image.h"
#include "../src/quants.h"
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

class Encoder {
 public:
  int n_embd = 0, n_ff = 0, n_layer = 0, n_head = 0, n_out = 0;
  float eps = 1e-6f;
  virtual ~Encoder() = default;

 protected:
  struct Desc {
    const char* who;                                    // "the vision encoder (Qwen3-VL)", the log
    const char *gemm, *attn, *ln, *bias, *add;          // the steps' names in --prof
    int act;                                            // the FFN's GELU: 1 tanh, 2 erf
    bool pairs = false;  // the file's rotary pairs are neighbouring dims (0, 1), not a half head apart (0, hd / 2)
    bool gated = false;                                 // NemoChonk's layer
  };
  Encoder(const std::string& path, Engine& eng, const Desc& d) : f_(path), e_(eng), d_(d) {}

  GgufFile f_;
  Engine& e_;
  const Desc d_;
  struct FW {  // an f16 weight [N][K] on the GPU, or (i8_) Q8_0 rows with K padded to whole superblocks
    cl_mem w = nullptr;
    int N = 0, K = 0;
    GpuWeight q8;
  };
  struct Layer {
    cl_mem ln1w = nullptr, ln1b = nullptr, ln2w = nullptr, ln2b = nullptr;
    cl_mem qkv_b = nullptr, out_b = nullptr, up_b = nullptr, down_b = nullptr;
    FW qkv;      // q, k and v in one matrix [3 E][E], or
    FW q, k, v;  // a matrix each
    FW out, up, down;
    FW gate;  // (Desc::gated)
  };
  struct Span {  // rows that see each other: a picture's, or one window's of a clip
    int m0, n;
  };
  std::vector<Layer> L_;
  // the layers' rows: the residual, the normed rows, the products' wide rows (3 E, F), the attention's output, and
  // q / k / v in f16, 64 bytes longer than their rows (the attention kernels read a block past the last one)
  cl_mem x_ = nullptr, hn_ = nullptr, h_ = nullptr, o_ = nullptr, q_ = nullptr, k_ = nullptr, v_ = nullptr;
  cl_mem g_ = nullptr;  // (Desc::gated: the FFN's rows)

  // h_'s q / k / v rows into q_, k_, v_ ([nh][Mp][hd], q scaled), with the model's rotary positions
  virtual void heads(const Layer& l, int Mp, int N) = 0;
  // whether a matrix takes int8 where the encoder runs on it (i8_)
  virtual bool int8_takes(const std::string&) const { return true; }
  // whether the GPU kind's default for the XMX forms (products and attention) holds for this encoder: false keeps
  // them off unless their switch asks (an encoder not compared with them yet)
  virtual bool kind_xmx() const { return false; }

  // ---- the layers over N rows (Mp padded); every layer's attention over the same spans, or (spans_of) each layer's
  //      own (run_layers_by; Muse Glimmer: windows in most layers, every row in the others)
  void run_layers(int Mp, int N, const std::vector<Span>& spans, int keys) {
    run_layers_by(Mp, N, [&](int) -> const std::vector<Span>& { return spans; }, keys);
  }
  void run_layers_by(int Mp, int N, const std::function<const std::vector<Span>&(int)>& spans_of, int keys) {
    const int E = n_embd, hd = E / n_head;
    for (size_t il = 0; il < L_.size(); ++il) {
      const Layer& l = L_[il];
      const std::vector<Span>& spans = spans_of((int)il);
      if (d_.gated) rms(x_, l.ln1w, hn_, N);
      else ln(x_, l.ln1w, l.ln1b, N, hn_);
      if (l.qkv.N) {
        gemm(hn_, E, l.qkv, h_, 3 * E, 0, false, Mp, N);
      } else {
        gemm(hn_, E, l.q, h_, 3 * E, 0, false, Mp, N);
        gemm(hn_, E, l.k, h_, 3 * E, E, false, Mp, N);
        gemm(hn_, E, l.v, h_, 3 * E, 2 * E, false, Mp, N);
      }
      heads(l, Mp, N);
      for (const Span& s : spans) {
        const size_t o = (size_t)s.m0 * hd * 2;
        gemm::VitAttnIn a;
        a.q = e_.from(q_, o), a.k = e_.from(k_, o), a.v = e_.from(v_, o), a.out = e_.from(o_, (size_t)s.m0 * E * 4);
        a.n = s.n, a.Mp = Mp, a.nh = n_head, a.hd = hd, a.keys = keys, a.kind_xmx = kind_xmx();
        e_.vit_attention(d_.attn, a);
      }
      if (d_.gated) {
        gemm(o_, E, l.out, x_, E, 0, true, Mp, N);
        rms(x_, l.ln2w, hn_, N);
        gated_ffn(l, Mp, N);
        continue;
      }
      gemm(o_, E, l.out, x_, E, 0, true, Mp, N);
      add(x_, E, l.out_b, false, N);
      ln(x_, l.ln2w, l.ln2b, N, hn_);
      gemm(hn_, E, l.up, h_, n_ff, 0, false, Mp, N);
      bias_act(h_, n_ff, l.up_b, d_.act, N);
      gemm(h_, n_ff, l.down, x_, E, 0, true, Mp, N);
      add(x_, E, l.down_b, false, N);
    }
  }

  // x += down . (silu(gate . hn) * (up . hn))
  void gated_ffn(const Layer& l, int Mp, int N) {
    const int E = n_embd, F = n_ff;
    gemm(hn_, E, l.gate, h_, 2 * F, 0, false, Mp, N);
    gemm(hn_, E, l.up, h_, 2 * F, F, false, Mp, N);
    cl_kernel k = kern("vit_swiglu");
    set_args(k, 0, h_, F, g_);
    size_t g[2] = {(size_t)F, (size_t)N};
    e_.run("vit_swiglu", k, 2, g, nullptr);
    gemm(g_, F, l.down, x_, E, 0, true, Mp, N);
  }

  // out = rms(x) * w, rows of E values
  void rms(cl_mem x, cl_mem w, cl_mem out, int n) {
    cl_kernel k = kern("vit_rms");
    int E = n_embd;
    float ep = eps;
    set_args(k, 0, x, E, w, ep, out);
    size_t g[2] = {256, (size_t)n}, lw[2] = {256, 1};
    e_.run("vit_rms", k, 2, g, lw);
  }
  // ---- the weights
  std::vector<float> host(const std::string& name) const {
    const GgufTensor& t = f_.get(name);
    std::vector<float> v(t.nelements());
    dequant_row(t.type, t.data, (int)v.size(), v.data());
    return v;
  }
  cl_mem f32(const std::vector<float>& v) { return e_.buf(v.size() * 4, v.data()); }
  cl_mem f32(const std::string& name) { return f32(host(name)); }
  FW f16(const std::vector<float>& v, int N, int K, bool i8) {
    FW w;
    w.N = N;
    w.K = K;
    if (i8) {
      const int Kp = (K + 255) / 256 * 256;
      std::vector<float> p((size_t)N * Kp, 0.0f);
      for (int n = 0; n < N; ++n) memcpy(&p[(size_t)n * Kp], &v[(size_t)n * K], (size_t)K * 4);
      const auto q = quantize_rows_q8_0(p.data(), N, Kp);
      w.q8 = e_.make_weight(GGML_Q8_0, q.data(), q.size(), N, Kp);
      q2_kp_ = std::max(q2_kp_, Kp);
      return w;
    }
    w.w = e_.f16_weight(v);
    return w;
  }
  FW f16(const std::string& name) {  // a matrix [N][K] (an [3, 3, IC, OC] convolution: K = IC * 9)
    const GgufTensor& t = f_.get(name);
    const int N = (int)t.dims.back();
    return f16(host(name), N, (int)(t.nelements() / N), i8_ && int8_takes(name));
  }
  // An encoder's load, whole or not at all: one that fails (no GPU memory, a shape) gives back what it had made. Its
  // layers stayed before 2026-12-24: the next load added its own to them, and every picture ran through both sets
  template <class Load>
  void load_whole(Load&& load) {
    try {
      load();
    } catch (...) {
      drop_load();
      throw;
    }
  }
  // what load() makes besides the layers: each encoder's own
  virtual void drop_load() = 0;
  void drop(std::initializer_list<FW*> ws, std::initializer_list<cl_mem*> ms) {
    for (FW* w : ws)
      for (cl_mem* m : {&w->w, &w->q8.raw, &w->q8.wq, &w->q8.wh}) e_.free_buf(*m);
    for (cl_mem* m : ms) e_.free_buf(*m);
  }
  void drop_layers() {
    for (Layer& l : L_) {
      for (cl_mem* m : {&l.ln1w, &l.ln1b, &l.ln2w, &l.ln2b, &l.qkv_b, &l.out_b, &l.up_b, &l.down_b})
        e_.free_buf(*m);
      for (FW* w : {&l.qkv, &l.q, &l.k, &l.v, &l.out, &l.up, &l.down, &l.gate})
        for (cl_mem* m : {&w->w, &w->q8.raw, &w->q8.wq, &w->q8.wh}) e_.free_buf(*m);
    }
    L_.clear();
    for (cl_mem* m : {&vaq_, &vasc_, &vab_}) e_.free_buf(*m);
  }
  // a merger's first matrix, over s patches side by side: value c of patch p at c * s + p in the file, at p * E + c in
  // the rows
  FW merger(const std::string& name, int s) {
    const std::vector<float> v = host(name);
    const int N = (int)f_.get(name).dims.back(), K = (int)(v.size() / N);
    if (K != s * n_embd) throw std::runtime_error("mmproj: " + std::string(d_.who) + ": unexpected shape of " + name);
    std::vector<float> w(v.size());
    for (int n = 0; n < N; ++n)
      for (int p = 0; p < s; ++p)
        for (int c = 0; c < n_embd; ++c) w[(size_t)n * K + p * n_embd + c] = v[(size_t)n * K + c * s + p];
    return f16(w, N, K, i8_ && int8_takes(name));
  }
  // layer il of the tensors "<root>.blk.<il>.*" (Desc::gated)
  void load_layer_gated(const std::string& root, int il) {
    const std::string p = root + ".blk." + std::to_string(il) + ".";
    Layer& l = L_.emplace_back();  // (in the list at once: a load that fails here drops it too)
    auto mat = [&](const char* n, int rows, int cols) {
      const std::vector<float> v = layer_rows(p, n);
      if ((int)f_.get(p + n).dims.back() != rows || v.size() != (size_t)rows * cols)
        throw std::runtime_error("mmproj: " + std::string(d_.who) + ": " + p + n +
                                 " does not have the shape its header gives");
      return f16(v, rows, cols, i8_ && int8_takes(p + n));
    };
    l.ln1w = f32(p + "ln1.weight");
    l.ln2w = f32(p + "ln2.weight");
    l.q = mat("attn_q.weight", n_embd, n_embd);
    l.k = mat("attn_k.weight", n_embd, n_embd);
    l.v = mat("attn_v.weight", n_embd, n_embd);
    l.out = mat("attn_out.weight", n_embd, n_embd);
    l.gate = mat("ffn_gate.weight", n_ff, n_embd);
    l.up = mat("ffn_up.weight", n_ff, n_embd);
    l.down = mat("ffn_down.weight", n_embd, n_ff);
  }
  // a layer's matrix or bias, with what the file keeps apart worked into its rows: a block's output scale (ls1 / ls2:
  // x += ls * (y . W + b)), and Desc::pairs: q's and k's rows in the order that puts a rotary pair half a head apart
  // (q . k does not change with the order of the dims)
  std::vector<float> layer_rows(const std::string& p, const std::string& n) const {
    std::vector<float> v = host(p + n);
    const int hd = n_embd / n_head, hf = hd / 2;
    const size_t K = v.size() / n_embd;
    const bool qk = n.rfind("attn_q.", 0) == 0 || n.rfind("attn_k.", 0) == 0;
    if (d_.pairs && qk) {
      const std::vector<float> o = v;
      for (int r = 0; r < n_embd; ++r) {
        const int d = r % hd, s = r - d + (d < hf ? 2 * d : 2 * (d - hf) + 1);
        std::copy_n(&o[s * K], K, &v[r * K]);
      }
    }
    const std::string ls = p + (n.rfind("attn_out.", 0) == 0 ? "ls1.weight" : "ls2.weight");
    if ((n.rfind("attn_out.", 0) == 0 || n.rfind("ffn_down.", 0) == 0) && f_.find(ls)) {
      const std::vector<float> s = host(ls);
      for (size_t i = 0; i < v.size(); ++i) v[i] *= s[i / K];
    }
    return v;
  }
  // layer il of the tensors "<root>.blk.<il>.*"
  void load_layer(const std::string& root, int il) {
    const std::string p = root + ".blk." + std::to_string(il) + ".";
    Layer& l = L_.emplace_back();  // (in the list at once: a load that fails here drops it too)
    auto mat = [&](const std::string& n) {
      const int N = (int)f_.get(p + n).dims.back();
      const std::vector<float> v = layer_rows(p, n);
      return f16(v, N, (int)(v.size() / N), i8_ && int8_takes(p + n));
    };
    l.ln1w = f32(p + "ln1.weight");
    l.ln1b = f32(p + "ln1.bias");
    l.ln2w = f32(p + "ln2.weight");
    l.ln2b = f32(p + "ln2.bias");
    if (f_.find(p + "attn_qkv.weight")) {
      l.qkv = f16(p + "attn_qkv.weight");
      l.qkv_b = f32(p + "attn_qkv.bias");
    } else {
      l.q = mat("attn_q.weight");
      l.k = mat("attn_k.weight");
      l.v = mat("attn_v.weight");
      std::vector<float> b = layer_rows(p, "attn_q.bias");
      const std::vector<float> bk = layer_rows(p, "attn_k.bias"), bv = layer_rows(p, "attn_v.bias");
      b.insert(b.end(), bk.begin(), bk.end());
      b.insert(b.end(), bv.begin(), bv.end());
      l.qkv_b = f32(b);
    }
    l.out = mat("attn_out.weight");
    l.out_b = f32(layer_rows(p, "attn_out.bias"));
    l.up = mat("ffn_up.weight");
    l.up_b = f32(p + "ffn_up.bias");
    l.down = mat("ffn_down.weight");
    l.down_b = f32(layer_rows(p, "ffn_down.bias"));
    const FW& q = l.qkv.N ? l.qkv : l.q;
    if (q.N != (l.qkv.N ? 3 : 1) * n_embd || q.K != n_embd || l.up.N != n_ff || l.up.K != n_embd ||
        l.down.N != n_embd || l.down.K != n_ff)
      throw std::runtime_error("mmproj: " + std::string(d_.who) + ": layer " + std::to_string(il) +
                               "'s matrices do not have the shapes its header gives");
  }

  // ---- the matrix products on the engine's int8 GEMM in two passes: Q8_0 weights, the activations quantized per 32
  // values plus their rounding residual quantized the same way, in this encoder's own buffers. When, and what it costs
  // in accuracy: each encoder's note where it sets i8_
  bool i8_ = false;
  cl_mem vaq_ = nullptr, vasc_ = nullptr, vab_ = nullptr;
  int q2_rows_ = 0, q2_kp_ = 0;
  std::string q2defs_;
  size_t q2_off_[3] = {0, 0, 0};  // the residual pass's offsets (bytes) in vaq_ / vasc_ / vab_

  // after the weights: the two passes' activations for chunks of the engine's chunk size, [pass][rows][K], and their
  // per-32 scales
  void int8_buffers() {
    e_.ensure_stage();  // (MoE models decode Q8_0 rows just in time: staging for these sizes)
    q2_rows_ = (e_.max_chunk + 127) / 128 * 128;
    if (e_.q2mm_) {
      // (an engine on two int8 passes itself (Qwen3-ASR's) carries its residual offsets (-DQ2_AQ ...) in its ops
      //  program: vit_quant_pad writes the residual there whatever is asked, so these buffers take the engine's layout,
      //  with fewer rows per piece where the encoder's rows are longer than the engine's widest (the audio conv_out:
      //  7,680). With the encoder's own offsets the residual overwrote part of the first pass: a few tokens 50-90 %
      //  off, varying)
      q2_rows_ = std::min<int>(q2_rows_, (int)(e_.q2_aq_ / q2_kp_) / 128 * 128);
      if (q2_rows_ < 128)  // (a small --chunk: no 128-row piece fits the engine's buffers; gemm() would divide by 0)
        throw std::runtime_error(std::string(d_.who) + " needs a larger prompt chunk (--chunk 512 or more)");
      q2_off_[0] = e_.q2_aq_;
      q2_off_[1] = e_.q2_sc_;
      q2_off_[2] = e_.q2_ab_;
    } else {
      const size_t rows = q2_rows_, aq = rows * q2_kp_, sc = rows * (q2_kp_ / 32), ab = rows * (q2_kp_ / 16);
      q2defs_ = "-DQ2_AQ=" + std::to_string(aq) + " -DQ2_SC=" + std::to_string(sc) + " -DQ2_AB=" + std::to_string(ab);
      q2_off_[0] = aq;
      q2_off_[1] = sc * 4;
      q2_off_[2] = ab * 2;
    }
    vaq_ = e_.buf(2 * q2_off_[0]);
    vasc_ = e_.buf(2 * q2_off_[1]);
    vab_ = e_.buf(2 * q2_off_[2]);
  }

  // ---- the steps
  cl_kernel kern(const char* name, const std::string& defs = "") { return e_.kernel("ops", "-DVIT " + defs, name); }
  // C[:, c_off : c_off + w.N] (+)= A[rows][K] * W^T for M (padded, a multiple of 16) rows, n of them stored
  void gemm(cl_mem A, int lda, const FW& w, cl_mem C, int ldc, int c_off, bool acc, int M, int n) {
    if (!path_said_) {  // (E0, 2026-11-21: what this encoder's GEMMs run on, said once)
      path_said_ = true;
      const std::string path = w.q8.raw ? std::string("int8 GEMMs, two passes, on the prompt GEMM (") +
                                              e_.gemm_path_name(w.q8.gemm_qtype) + ")"
                                        : e_.f16_path_name(kind_xmx());
      zlog::eprintf("inferzero: %s: %s\n", d_.who, path.c_str());
    }
    if (w.q8.raw) return gemm_int8(A, lda, w, C, ldc, c_off, acc, M, n);
    gemm::F16In a;
    a.A = A, a.lda = lda, a.w = w.w, a.K = w.K, a.N = w.N, a.C = C, a.ldc = ldc, a.c_off = c_off;
    a.acc = acc, a.M = M, a.n = n, a.kind_xmx = kind_xmx();
    e_.linear_f16(d_.gemm, a);
  }
  // two int8 passes on the engine's GEMM, the rows in equal chunks of at most q2_rows_ (int8_buffers() not
  // called: the engine's own activations, for an engine on two passes itself)
  void gemm_int8(cl_mem A, int lda, const FW& w, cl_mem C, int ldc, int c_off, bool acc, int M, int n) {
    const int most = vaq_ ? q2_rows_ : e_.max_chunk;
    const cl_mem aq = vaq_ ? vaq_ : e_.aq_, asc = vaq_ ? vasc_ : e_.asc_, ab = vaq_ ? vab_ : e_.absum_;
    const int nch = (n + most - 1) / most, rows = ((n + nch - 1) / nch + 127) / 128 * 128;
    cl_kernel kq = kern("vit_quant_pad", q2defs_);
    struct Restore {
      Engine& e;
      cl_mem a, s, b;
      int t;
      ~Restore() { e.aq_ = a, e.asc_ = s, e.absum_ = b, e.cur_T_ = t; }
    } rst{e_, e_.aq_, e_.asc_, e_.absum_, e_.cur_T_};
    for (int r0 = 0; r0 < n; r0 += rows) {
      const int nv = std::min(rows, n - r0), Mp = std::min(rows, M - r0);
      int ld = lda, kv = w.K, kp = w.q8.K, mm = Mp, mv = nv;
      set_args(kq, 0, e_.from(A, (size_t)r0 * lda * 4), ld, kv, kp, mm, mv, aq, asc, ab);
      size_t g[2] = {256, (size_t)Mp}, lw[2] = {256, 1};
      e_.run(d_.gemm, kq, 2, g, lw);
      e_.cur_T_ = nv;
      const cl_mem out = e_.from(C, (size_t)r0 * ldc * 4);
      e_.aq_ = aq, e_.asc_ = asc, e_.absum_ = ab;
      e_.linear(d_.gemm, w.q8, Mp, out, ldc, c_off, acc ? 1 : 0, true);
      if (!e_.q2mm_) {  // (an engine in two-pass mode adds the residual's pass itself, at the same offsets)
        e_.aq_ = e_.from(aq, q2_off_[0]), e_.asc_ = e_.from(asc, q2_off_[1]), e_.absum_ = e_.from(ab, q2_off_[2]);
        e_.linear(d_.gemm, w.q8, Mp, out, ldc, c_off, 1, true);
      }
    }
  }
  // LayerNorm of the n valid rows into `out` (f32)
  void ln(cl_mem x, cl_mem w, cl_mem b, int n, cl_mem out) {
    cl_kernel k = kern("vit_ln");
    int E = n_embd;
    float ep = eps;
    set_args(k, 0, x, E, w, b, ep, out);
    size_t g[2] = {256, (size_t)n}, lw[2] = {256, 1};
    e_.run(d_.ln, k, 2, g, lw);
  }
  // x = act(x + b): 0 the bias alone, 1 GELU (tanh), 2 GELU (erf)
  void bias_act(cl_mem x, int N, cl_mem b, int act, int n) {
    cl_kernel k = kern("vit_bias_act");
    set_args(k, 0, x, N, b, act);
    size_t g[2] = {(size_t)N, (size_t)n};
    e_.run(d_.bias, k, 2, g, nullptr);
  }
  // x += a: one row for all, or (per_row) a row each
  void add(cl_mem x, int N, cl_mem a, bool per_row, int n) {
    cl_kernel k = kern("vit_add");
    int pr = per_row ? 1 : 0;
    set_args(k, 0, x, N, a, pr);
    size_t g[2] = {(size_t)N, (size_t)n};
    e_.run(d_.add, k, 2, g, nullptr);
  }
  bool path_said_ = false;  // (E0: the GEMM path's log line written)
};

// An encoder whose picture becomes gw x gh rows of the text model, row by row: what the server holds
class ImageGridEncoder : public Encoder {
 public:
  int min_tokens = 0, max_tokens = 2048;  // tokens per image: smaller pictures are scaled up, larger ones down
  double encode_ms = 0;                   // last image, GPU part
  // the picture -> n_tok x n_out embeddings
  virtual std::vector<float> encode(const ImageRGB& im, int& n_tok, int& gw, int& gh) = 0;
  // the tokens a w x h picture becomes, and the size it is drawn at
  virtual int plan(int w, int h, int& W, int& H) const = 0;

 protected:
  using Encoder::Encoder;
};
