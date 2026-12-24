// Spark-X2.6's DSpark drafter (a GGUF of arch dflash with markov_w1 / markov_w2) for tools/ref_forward.cpp, f32 on the
// CPU: after the target's pass over the tokens, the drafts a block gives at every position from REF_DSPARK_FROM on
// (default: the second half), and how many of them the target takes. What the engine's drafter
// (zero/engine_drafters.h, load_dflash_gguf / dflash_draft / dfl_select) is compared with: its drafts and its share of
// accepted ones, without a GPU. After the authors' graph (XHToken/llama.cpp, src/models/dflash.cpp):
//  - the target's rows after the layers dflash.target_layers (counted from the embeddings: l is layer l - 1's output),
//    each RMS-normed with its row of fc_norm, joined, fc, enc.output_norm: every committed position's K and V;
//  - a block of block_size rows [last token, mask ..], NeoX RoPE over the whole head, no q / k norms; every row reads
//    the context the first one does (window positions) and the whole block; a sigmoid gate a head; a gelu FFN;
//  - row i's draft = argmax(logits_i + w2 w1[previous token]), its confidence sigmoid(conf_proj [row_i; w1[prev]] + b).
// usage: REF_DSPARK=drafter.gguf ref_forward model.gguf @ids   (REF_DSPARK_LIST=1: every position's drafts;
//        REF_DSPARK_Q=8 / 4: its float matrices as Q8_0 / Q4_0 rows, as the engine loads them without / with
//        ARC_DFL_Q4=1, the gates Q8_0 in both)
// Included by tools/ref_forward.cpp after its helpers, before ref_spark.h, whose layers give the features.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

struct DsparkRef {
  std::unique_ptr<GgufFile> g;
  std::vector<int> layers;                // (the target's layers whose output is read)
  std::vector<std::vector<float>> feats;  // [T][E] each
  int E = 0, F0 = 0, nh = 0, nkv = 0, hd = 0, nl = 0, B = 0, win = 0, mask = 0, row0 = 0, rank = 0;
  double base = 1e4;
  float eps = 1e-6f;

  int geti(const char* k, int def = -1) const { return (int)g->get_int(std::string("dflash.") + k, def); }
  explicit DsparkRef(const std::string& path) : g(std::make_unique<GgufFile>(path)) {
    E = geti("embedding_length"), F0 = geti("feed_forward_length"), nl = geti("block_count"), B = geti("block_size");
    nh = geti("attention.head_count"), nkv = geti("attention.head_count_kv"), hd = geti("attention.key_length");
    win = geti("attention.sliding_window"), row0 = geti("sample_from_anchor", 1) ? 0 : 1;
    mask = (int)g->get_int("tokenizer.ggml.mask_token_id", geti("mask_token_id"));
    base = g->get_float("dflash.rope.freq_base", 1e4);
    eps = (float)g->get_float("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    if (const auto* tl = g->get_ints("dflash.target_layers"))
      for (int64_t l : *tl) layers.push_back((int)l - 1);
    feats.resize(layers.size());
    rank = g->find("markov_w1.weight") ? (int)g->get("markov_w1.weight").dims[0] : 0;
    if (!rank || layers.empty() || nl < 1 || B < 2 || win < 1 || nh < 1 || nkv < 1 || hd < 2 || mask < 0) {
      zlog::eprintf("REF_DSPARK: %s is not a DSpark drafter\n", path.c_str());
      exit(1);
    }
  }
  void tap(int il, const std::vector<float>& x) {
    for (size_t i = 0; i < layers.size(); ++i)
      if (layers[i] == il) feats[i] = x;
  }
};
static DsparkRef* DSP = nullptr;

// the drafter's tensors through the helpers that read F
struct DsparkFile {
  GgufFile* was;
  explicit DsparkFile(DsparkRef& d) : was(F) {
    static const int q = getenv("REF_DSPARK_Q") ? atoi(getenv("REF_DSPARK_Q")) : 0;
    F = d.g.get();
    DSP_Q = q == 4 ? GGML_Q4_0 : q == 8 ? GGML_Q8_0 : 0;
  }
  ~DsparkFile() { F = was, DSP_Q = 0; }
};
// NeoX RoPE over whole heads: v [heads][hd] at position p
inline void dspark_rope(const DsparkRef& d, float* v, int heads, int p) {
  const int half = d.hd / 2;
  for (int h = 0; h < heads; ++h, v += d.hd)
    for (int i = 0; i < half; ++i) {
      const double th = p * std::pow(d.base, -2.0 * i / d.hd), c = std::cos(th), s = std::sin(th);
      const double a = v[i], b = v[i + half];
      v[i] = (float)(a * c - b * s);
      v[i + half] = (float)(b * c + a * s);
    }
}

// x: the target's last layer's output, before its output norm; embed / head: the target's
template <class Embed, class Norm, class Head>
void dspark_report(DsparkRef& d, const std::vector<int>& toks, const std::vector<float>& x, int V, Embed&& embed,
                   Norm&& target_norm, Head&& head) {
  const int T = (int)toks.size(), E = d.E, KW = d.nkv * d.hd, QW = d.nh * d.hd, hpg = d.nh / d.nkv;
  const int nt = (int)d.layers.size();
  const int from = std::clamp(getenv("REF_DSPARK_FROM") ? atoi(getenv("REF_DSPARK_FROM")) : T / 2, 1, T - 1);
  const bool list = getenv("REF_DSPARK_LIST") && atoi(getenv("REF_DSPARK_LIST")) != 0;
  auto argmax = [&](const float* l) { return (int)(std::max_element(l, l + V) - l); };
  // the target's own choice after each position
  std::vector<int> want(T, -1);
  {
    std::vector<float> xs(x.begin() + (size_t)from * E, x.end()), lg;
    for (int t = 0; t < T - from; ++t) target_norm(&xs[(size_t)t * E]);
    head(xs, T - from, V, lg);
    for (int t = from; t < T; ++t) want[t] = argmax(&lg[(size_t)(t - from) * V]);
  }
  // the context: K and V of every position, a drafter layer
  std::vector<std::vector<float>> ck(d.nl), cv(d.nl);
  std::vector<float> w1, w2, conf, conf_b(1, 0.0f), out_w;
  {
    const DsparkFile df(d);
    const std::vector<float> fw = vecf("fc_norm.weight"), hw = vecf("enc.output_norm.weight");
    std::vector<float> in((size_t)T * E * nt), c;
    for (int i = 0; i < nt; ++i) {
      if (d.feats[i].size() != (size_t)T * E) {
        zlog::eprintf("REF_DSPARK: no features of layer %d\n", d.layers[i]);
        exit(1);
      }
      for (int t = 0; t < T; ++t) {
        float* r = &in[((size_t)t * nt + i) * E];
        std::copy_n(&d.feats[i][(size_t)t * E], E, r);
        rmsnorm(r, E, &fw[(size_t)i * E], d.eps);
      }
    }
    matmul("fc.weight", in, T, c);
    for (int t = 0; t < T; ++t) rmsnorm(&c[(size_t)t * E], E, hw.data(), d.eps);
    for (int il = 0; il < d.nl; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      matmul(p + "attn_k.weight", c, T, ck[il]);
      matmul(p + "attn_v.weight", c, T, cv[il]);
      for (int t = 0; t < T; ++t) dspark_rope(d, &ck[il][(size_t)t * KW], d.nkv, t);
    }
    w1 = vecf("markov_w1.weight"), w2 = vecf("markov_w2.weight"), out_w = vecf("output_norm.weight");
    if (d.g->find("conf_proj.weight")) conf = vecf("conf_proj.weight");
    if (d.g->find("conf_proj.bias")) conf_b = vecf("conf_proj.bias");
  }
  const int nd = d.B - d.row0;
  std::vector<int> tried(nd, 0), hit(nd, 0);
  std::vector<double> csum(nd, 0.0);
  int outside = 0, drafts = 0;  // (drafts outside their row's 64 largest logits, which the engine's Markov step reads)
  for (int p = from; p < T; ++p) {  // (toks[p] is the last token; positions 0 .. p - 1 are the context)
    std::vector<float> b((size_t)d.B * E), h, q, k, v, gt, ao, o, g, u, lg;
    for (int r = 0; r < d.B; ++r) embed(r ? d.mask : toks[p], &b[(size_t)r * E]);
    {
      const DsparkFile df(d);
      const int lo = std::max(0, p - d.win + 1), nk = p - lo + d.B;
      for (int il = 0; il < d.nl; ++il) {
        const std::string n = "blk." + std::to_string(il) + ".";
        const std::vector<float> an = vecf(n + "attn_norm.weight"), fn = vecf(n + "ffn_norm.weight");
        h = b;
        for (int r = 0; r < d.B; ++r) rmsnorm(&h[(size_t)r * E], E, an.data(), d.eps);
        matmul(n + "attn_q.weight", h, d.B, q);
        matmul(n + "attn_k.weight", h, d.B, k);
        matmul(n + "attn_v.weight", h, d.B, v);
        {
          const uint32_t q = DSP_Q;
          if (q) DSP_Q = GGML_Q8_0;
          matmul(n + "attn_gate.weight", h, d.B, gt);
          DSP_Q = q;
        }
        for (int r = 0; r < d.B; ++r)
          dspark_rope(d, &q[(size_t)r * QW], d.nh, p + r), dspark_rope(d, &k[(size_t)r * KW], d.nkv, p + r);
        ao.assign((size_t)d.B * QW, 0.0f);
#pragma omp parallel for
        for (int rh = 0; rh < d.B * d.nh; ++rh) {
          const int r = rh / d.nh, hh = rh % d.nh;
          const size_t kh = (size_t)(hh / hpg) * d.hd;
          const float* qr = &q[(size_t)r * QW + (size_t)hh * d.hd];
          auto key = [&](const std::vector<float>& c, const std::vector<float>& bl, int s) {
            return s < p - lo ? &c[(size_t)(lo + s) * KW + kh] : &bl[(size_t)(s - (p - lo)) * KW + kh];
          };
          std::vector<double> sc(nk), acc(d.hd, 0.0);
          double mx = -1e30, sum = 0.0;
          for (int s = 0; s < nk; ++s) {
            const float* kr = key(ck[il], k, s);
            for (int i = 0; i < d.hd; ++i) sc[s] += (double)qr[i] * kr[i];
            mx = std::max(mx, sc[s] /= std::sqrt((double)d.hd));
          }
          for (int s = 0; s < nk; ++s) sum += sc[s] = std::exp(sc[s] - mx);
          for (int s = 0; s < nk; ++s) {
            const float* vr = key(cv[il], v, s);
            for (int i = 0; i < d.hd; ++i) acc[i] += sc[s] / sum * vr[i];
          }
          const double gs = 1.0 / (1.0 + std::exp(-(double)gt[(size_t)r * d.nh + hh]));
          for (int i = 0; i < d.hd; ++i) ao[(size_t)r * QW + (size_t)hh * d.hd + i] = (float)(acc[i] * gs);
        }
        matmul(n + "attn_output.weight", ao, d.B, o);
        for (size_t i = 0; i < b.size(); ++i) b[i] += o[i];
        h = b;
        for (int r = 0; r < d.B; ++r) rmsnorm(&h[(size_t)r * E], E, fn.data(), d.eps);
        matmul(n + "ffn_gate.weight", h, d.B, g);
        matmul(n + "ffn_up.weight", h, d.B, u);
        for (size_t i = 0; i < g.size(); ++i)  // (torch's gelu, the exact form, as the target's)
          g[i] = (float)(0.5 * g[i] * (1.0 + std::erf(g[i] * 0.70710678118654752440)) * u[i]);
        matmul(n + "ffn_down.weight", g, d.B, o);
        for (size_t i = 0; i < b.size(); ++i) b[i] += o[i];
      }
      for (int r = 0; r < d.B; ++r) rmsnorm(&b[(size_t)r * E], E, out_w.data(), d.eps);
    }
    head(b, d.B, V, lg);
    int prev = toks[p];
    bool open = true;
    if (list) printf("%d:", p);
    for (int i = 0; i < nd; ++i) {
      float* l = &lg[(size_t)(i + d.row0) * V];
      const float* m1 = &w1[(size_t)prev * d.rank];
      std::vector<float> s(l, l + V);
#pragma omp parallel for
      for (int t = 0; t < V; ++t) {
        double a = 0.0;
        for (int r = 0; r < d.rank; ++r) a += (double)w2[(size_t)t * d.rank + r] * m1[r];
        s[t] += (float)a;
      }
      const int dt = argmax(s.data());
      outside += std::count_if(l, l + V, [&](float y) { return y > l[dt]; }) >= 64, ++drafts;
      double cf = conf_b[0];
      if (!conf.empty()) {
        cf += std::inner_product(conf.begin(), conf.begin() + E, &b[(size_t)(i + d.row0) * E], 0.0);
        cf += std::inner_product(conf.begin() + E, conf.end(), m1, 0.0);
      }
      cf = 1.0 / (1.0 + std::exp(-cf));
      if (list) printf(" %d(%.2f)", dt, cf);
      // (draft i is judged while the text went on as the drafts before it, which the target took as well)
      if (open && p + i < T) {
        ++tried[i], csum[i] += cf;
        open = dt == want[p + i];
        hit[i] += open;
        open = open && p + i + 1 < T && toks[p + i + 1] == dt;
      } else {
        open = false;
      }
      prev = dt;
    }
    if (list) printf("\n");
    zlog::eprintf("\rdrafts at %d/%d", p + 1, T);
  }
  printf("\nDSpark drafts from position %d of %d (taken / judged, the drafter's mean confidence):\n", from, T);
  for (int i = 0; i < nd; ++i)
    if (tried[i])
      printf("  draft %d: %d / %d = %.1f %%, confidence %.3f\n", i + 1, hit[i], tried[i], 100.0 * hit[i] / tried[i],
             csum[i] / tried[i]);
  printf("  %d of %d drafts outside their row's 64 largest logits\n", outside, drafts);
}
