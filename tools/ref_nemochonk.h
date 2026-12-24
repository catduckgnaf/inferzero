// NemoChonk (Mistral 5 Nano; GGUF architecture nemochonk) for tools/ref_forward.cpp: the f32 reference forward pass of
// one sequence from position 0 (dequantized weights, f32 activations, double sums), mirroring llama.cpp's graph
// operation by operation (src/models/nemochonk.cpp, b13648, 2026-12-23). Included by ref_forward.cpp after its helpers
// (F, A, hp, matmul, vecf, rmsnorm, silu). In: x the token embeddings (T x E); out: x the output norm's result.
//
// The model:
//  - three residual streams, each starting as the embeddings. A layer part reads one row (hc_*_read, a weight a stream,
//    then an RMS norm) and writes its result r back: streams = hc_*_mix x streams + hc_*_write x r (the converter
//    writes a diagonal mix: each stream keeps a share of its own);
//  - the experts' input (hc_moe_read, ffn_pre_exp_norm) is read before the layer's attention part writes, the shared
//    expert's (hc_ffn_read, ffn_norm) after it;
//  - the recurrent layers (head_count_kv 0): q, k and v through a causal conv of 4 and SiLU, q and k L2-normed per
//    head; three updates a token, S += beta (v - S k) k^T, the state decayed once, before the first (exp(softplus(alpha
//    + dt) a)), and read once, after the third (S q / sqrt(128)); k, v and beta hold all heads of update 0, then of 1,
//    then of 2; times SiLU(gate), an RMS norm per head with ssm_norm's weights over the row, attn_output;
//  - the attention layers: many q heads on one kv head, no positions; past indexer.top_k keys a query sees the top_k
//    keys the indexer scores highest (the sum over its heads of max(q . k, 0) x a weight of the row);
//  - the FFN: squared ReLU with a soft clamp (max(16 tanh(x / 16), 0)^2), no gate; or the experts, in a latent space
//    (ffn_latent_down, the chosen experts' up and down, their weighted sum RMS-normed, ffn_latent_up), plus the shared
//    expert; chosen by sigmoid(logit) + bias, weighted by the sigmoids over their sum, times expert_weights_scale.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace nemochonk_ref {

inline int per_layer(const std::string& key, int il) {  // (one value for every layer, or an array)
  const auto* a = F->get_ints(A + "." + key);
  return a && il < (int)a->size() ? (int)(*a)[il] : hp(key.c_str(), 0);
}
inline void layernorm(float* x, int n, const float* w, const float* b, float eps) {
  double m = 0, v = 0;
  for (int i = 0; i < n; ++i) m += x[i];
  m /= n;
  for (int i = 0; i < n; ++i) v += (x[i] - m) * (x[i] - m);
  const double r = 1.0 / std::sqrt(v / n + eps);
  for (int i = 0; i < n; ++i) x[i] = (float)((x[i] - m) * r * w[i] + b[i]);
}
inline void l2norm(float* x, int n) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
  const double r = 1.0 / std::sqrt(ss + 1e-6);
  for (int i = 0; i < n; ++i) x[i] = (float)(x[i] * r);
}
inline float relu_sqr(float x) {
  const float r = std::max(16.0f * std::tanh(x / 16.0f), 0.0f);
  return r * r;
}
// rows of a [K][N][n_expert] tensor: expert e's N x K matrix times each of the n rows of X
// (REF_Q / REF_WHELD: the inputs and the weights rounded as the engine's, like matmul's)
inline void expert_mm(const GgufTensor& t, int e, int N, int K, const std::vector<float>& X0, int n,
                      std::vector<float>& Y) {
  const std::vector<float> X = fake_quant(t.name, X0, K);
  const size_t rb = t.nbytes / ((size_t)t.dims[2] * N);
  std::vector<float> w(K);
  Y.assign((size_t)n * N, 0.0f);
  for (int r = 0; r < N; ++r) {
    weight_row(t.name, t.type, t.data + ((size_t)e * N + r) * rb, rb, K, w.data());
    for (int i = 0; i < n; ++i) {
      double acc = 0;
      const float* x = &X[(size_t)i * K];
      for (int k = 0; k < K; ++k) acc += (double)w[k] * x[k];
      Y[(size_t)i * N + r] = (float)acc;
    }
  }
}

// a recurrent layer: h the normed rows (T x E), out T x E
inline void recurrent(const std::string& p, const std::vector<float>& h, int T, float eps, std::vector<float>& out) {
  const int H = hp("ssm.group_count"), D = hp("ssm.state_size"), DV = hp("ssm.inner_size") / H, R = 3, KC = 4;
  const int CQ = H * D, CK = CQ * R, CV = H * DV * R, C = CQ + CK + CV;
  std::vector<float> q, k, v, gate, al, be;
  matmul(p + "attn_q.weight", h, T, q);
  matmul(p + "attn_k.weight", h, T, k);
  matmul(p + "attn_v.weight", h, T, v);
  matmul(p + "attn_gate.weight", h, T, gate);
  matmul(p + "ssm_alpha.weight", h, T, al);
  matmul(p + "ssm_beta.weight", h, T, be);
  const auto conv = vecf(p + "ssm_conv1d.weight"), a = vecf(p + "ssm_a.weight"), dt = vecf(p + "ssm_dt.bias");
  const auto nw = vecf(p + "ssm_norm.weight");
  const double dmin = F->get_float(A + ".ssm.decay_min", 0.0);
  auto raw = [&](int t, int c) {
    return c < CQ ? q[(size_t)t * CQ + c] : c < CQ + CK ? k[(size_t)t * CK + c - CQ] : v[(size_t)t * CV + c - CQ - CK];
  };
  std::vector<float> m((size_t)T * C), o((size_t)T * H * DV);
#pragma omp parallel for
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < C; ++c) {
      double s = 0;
      for (int i = 0; i < KC; ++i)
        if (t - KC + 1 + i >= 0) s += (double)conv[(size_t)c * KC + i] * raw(t - KC + 1 + i, c);
      m[(size_t)t * C + c] = silu((float)s);
    }
#pragma omp parallel for schedule(dynamic, 1)
  for (int hh = 0; hh < H; ++hh) {
    std::vector<double> S((size_t)DV * D, 0.0), dl(DV);
    for (int t = 0; t < T; ++t) {
      float* mt = &m[(size_t)t * C];
      const double ap = (double)al[(size_t)t * H + hh] + dt[hh];
      double g = (ap > 30 ? ap : std::log1p(std::exp(ap))) * a[hh];
      if (dmin < 0) g = std::clamp(g, dmin, 0.0);
      g = std::exp(g);
      for (double& s : S) s *= g;
      for (int r = 0; r < R; ++r) {
        float* kr = mt + CQ + ((size_t)r * H + hh) * D;
        const float* vr = mt + CQ + CK + ((size_t)r * H + hh) * DV;
        l2norm(kr, D);
        const double b = 1.0 / (1.0 + std::exp(-(double)be[(size_t)t * H * R + r * H + hh]));
        for (int j = 0; j < DV; ++j) {
          double s = 0;
          for (int i = 0; i < D; ++i) s += S[(size_t)j * D + i] * kr[i];
          dl[j] = (vr[j] - s) * b;
        }
        for (int j = 0; j < DV; ++j)
          for (int i = 0; i < D; ++i) S[(size_t)j * D + i] += dl[j] * kr[i];
      }
      float* qt = mt + (size_t)hh * D;
      l2norm(qt, D);
      float* ot = &o[((size_t)t * H + hh) * DV];
      for (int j = 0; j < DV; ++j) {
        double s = 0;
        for (int i = 0; i < D; ++i) s += S[(size_t)j * D + i] * qt[i];
        ot[j] = (float)(s / std::sqrt((double)D)) * silu(gate[((size_t)t * H + hh) * DV + j]);
      }
      rmsnorm(ot, DV, &nw[(size_t)hh * DV], eps);
    }
  }
  matmul(p + "attn_output.weight", o, T, out);
}

// an attention layer: h the normed rows (T x E), out T x E
inline void attention(const std::string& p, const std::vector<float>& h, int T, int E, std::vector<float>& out) {
  const int nh = hp("attention.head_count"), hd = hp("attention.key_length");
  const int ih = hp("attention.indexer.head_count"), id = hp("attention.indexer.key_length");
  const int topk = getenv("REF_TOPK_KEYS") ? atoi(getenv("REF_TOPK_KEYS")) : hp("attention.indexer.top_k");
  const float eps = (float)F->get_float(A + ".attention.layer_norm_epsilon", 1e-6);
  std::vector<float> q, k, v, iq, ik, iw;
  matmul(p + "attn_q.weight", h, T, q);
  matmul(p + "attn_k.weight", h, T, k);
  matmul(p + "attn_v.weight", h, T, v);
  if (T > topk) {
    const auto qw = vecf(p + "indexer.q_norm.weight"), qb = vecf(p + "indexer.q_norm.bias");
    const auto kw = vecf(p + "indexer.k_norm.weight"), kb = vecf(p + "indexer.k_norm.bias");
    std::vector<float> hq = h;
    for (int t = 0; t < T; ++t) layernorm(&hq[(size_t)t * E], E, qw.data(), qb.data(), eps);
    matmul(p + "indexer.attn_q_b.weight", hq, T, iq);
    matmul(p + "indexer.attn_k.weight", h, T, ik);
    for (int t = 0; t < T; ++t) layernorm(&ik[(size_t)t * id], id, kw.data(), kb.data(), eps);
    matmul(p + "indexer.proj.weight", h, T, iw);
  }
  std::vector<float> att((size_t)T * nh * hd);
  int tied = 0;  // (queries whose last chosen key scores exactly as the first one left out)
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : tied)
  for (int t = 0; t < T; ++t) {
    std::vector<int> see(t + 1);
    for (int u = 0; u <= t; ++u) see[u] = u;
    if (t + 1 > topk) {  // (ties to the older key: llama.cpp's top_k is unordered)
      std::vector<double> sc(t + 1, 0.0);
      for (int u = 0; u <= t; ++u)
        for (int hh = 0; hh < ih; ++hh) {
          double s = 0;
          for (int i = 0; i < id; ++i) s += (double)iq[((size_t)t * ih + hh) * id + i] * ik[(size_t)u * id + i];
          sc[u] += std::max(s, 0.0) * iw[(size_t)t * ih + hh];
        }
      std::partial_sort(see.begin(), see.begin() + topk + 1, see.end(),
                        [&](int x, int y) { return sc[x] != sc[y] ? sc[x] > sc[y] : x < y; });
      tied += sc[see[topk - 1]] == sc[see[topk]];
      see.resize(topk);
    }
    std::vector<double> w(see.size()), acc(hd);
    for (int hh = 0; hh < nh; ++hh) {
      const float* qt = &q[((size_t)t * nh + hh) * hd];
      double mx = -1e300, z = 0;
      for (size_t j = 0; j < see.size(); ++j) {
        double s = 0;
        for (int i = 0; i < hd; ++i) s += (double)qt[i] * k[(size_t)see[j] * hd + i];
        w[j] = s / std::sqrt((double)hd);
        mx = std::max(mx, w[j]);
      }
      for (double& s : w) s = std::exp(s - mx), z += s;
      std::fill(acc.begin(), acc.end(), 0.0);
      for (size_t j = 0; j < see.size(); ++j)
        for (int i = 0; i < hd; ++i) acc[i] += w[j] * v[(size_t)see[j] * hd + i];
      for (int i = 0; i < hd; ++i) att[((size_t)t * nh + hh) * hd + i] = (float)(acc[i] / z);
    }
  }
  if (tied) zlog::eprintf("\n%sindexer: %d of %d queries cut between equal scores\n", p.c_str(), tied, T - topk);
  matmul(p + "attn_output.weight", att, T, out);
}

// the experts and the shared expert: h the shared expert's rows, m the router's and the experts' (T x E), out T x E
inline void experts(const std::string& p, int il, const std::vector<float>& h, const std::vector<float>& m, int T,
                    int /*E*/, float eps, std::vector<float>& out) {
  const int NE = hp("expert_count"), NU = per_layer("expert_used_count", il), DL = hp("moe_latent_size");
  const int FE = per_layer("expert_feed_forward_length", il);
  const double wscale = F->get_float(A + ".expert_weights_scale", 1.0);
  const bool norm = F->get_int(A + ".expert_weights_norm", 0) != 0;
  const bool on_logits = F->get_str(A + ".router_bias_space") == "logit";
  std::vector<float> rl, lat, act, up;
  matmul(p + "ffn_gate_inp.weight", m, T, rl);
  matmul(p + "ffn_latent_down.weight", m, T, lat);
  const auto bias = vecf(p + "exp_probs_b.bias"), rn = vecf(p + "ffn_routed_norm.weight");
  std::vector<std::vector<std::pair<int, float>>> by(NE);  // (expert: its tokens and their weights)
  for (int t = 0; t < T; ++t) {
    const float* l = &rl[(size_t)t * NE];
    std::vector<double> pr(NE), sel(NE);
    std::vector<int> ids(NE);
    for (int e = 0; e < NE; ++e) {
      pr[e] = 1.0 / (1.0 + std::exp(-(double)l[e]));
      sel[e] = (on_logits ? (double)l[e] : pr[e]) + bias[e];
      ids[e] = e;
    }
    std::partial_sort(ids.begin(), ids.begin() + NU, ids.end(),
                      [&](int x, int y) { return sel[x] != sel[y] ? sel[x] > sel[y] : x < y; });
    double z = 0;
    for (int j = 0; j < NU; ++j) z += pr[ids[j]];
    z = norm ? std::max(z, 6.103515625e-5) : 1.0;
    const double c = (wscale == 0 ? 1.0 : wscale) / z;
    for (int j = 0; j < NU; ++j) by[ids[j]].push_back({t, (float)(pr[ids[j]] * c)});
  }
  const GgufTensor &tu = F->get(p + "ffn_up_exps.weight"), &td = F->get(p + "ffn_down_exps.weight");
  std::vector<double> sum((size_t)T * DL, 0.0);
#pragma omp parallel for schedule(dynamic, 1)
  for (int e = 0; e < NE; ++e) {
    const int n = (int)by[e].size();
    if (!n) continue;
    std::vector<float> xe((size_t)n * DL), ue, de;
    for (int i = 0; i < n; ++i) std::copy_n(&lat[(size_t)by[e][i].first * DL], DL, &xe[(size_t)i * DL]);
    expert_mm(tu, e, FE, DL, xe, n, ue);
    for (float& f : ue) f = relu_sqr(f);
    expert_mm(td, e, DL, FE, ue, n, de);
#pragma omp critical
    for (int i = 0; i < n; ++i) {
      double* st = &sum[(size_t)by[e][i].first * DL];
      for (int d = 0; d < DL; ++d) st[d] += (double)by[e][i].second * de[(size_t)i * DL + d];
    }
  }
  for (size_t i = 0; i < sum.size(); ++i) lat[i] = (float)sum[i];
  for (int t = 0; t < T; ++t) rmsnorm(&lat[(size_t)t * DL], DL, rn.data(), eps);
  matmul(p + "ffn_latent_up.weight", lat, T, up);
  matmul(p + "ffn_up_shexp.weight", h, T, act);
  for (float& f : act) f = relu_sqr(f);
  matmul(p + "ffn_down_shexp.weight", act, T, out);
  for (size_t i = 0; i < out.size(); ++i) out[i] += up[i];
}

}  // namespace nemochonk_ref

static void nemochonk_layers(const std::vector<int>& toks, std::vector<float>& x) {
  using namespace nemochonk_ref;
  const int T = (int)toks.size(), nl = hp("block_count") - hp("nextn_predict_layers", 0), E = hp("embedding_length");
  const int NS = hp("hyper_connection.count");
  const float eps = (float)F->get_float(A + ".attention.layer_norm_rms_epsilon", 1e-5);
  if (NS != 3 || hp("ssm.conv_kernel") != 4 || hp("ssm.time_step_rank") != hp("ssm.group_count") ||
      hp("attention.value_length") != hp("attention.key_length") || hp("expert_gating_func") != 2) {
    zlog::eprintf("nemochonk: the streams, the conv, the heads or the router are not as expected\n");
    exit(1);
  }
  std::vector<std::vector<float>> s(NS, x);
  auto read = [&](const std::string& w, const std::string& norm, std::vector<float>& o) {
    const auto r = vecf(w), n = vecf(norm);
    o.resize((size_t)T * E);
#pragma omp parallel for
    for (int t = 0; t < T; ++t) {
      for (size_t i = (size_t)t * E; i < (size_t)(t + 1) * E; ++i) {
        double a = 0;
        for (int j = 0; j < NS; ++j) a += (double)r[j] * s[j][i];
        o[i] = (float)a;
      }
      rmsnorm(&o[(size_t)t * E], E, n.data(), eps);
    }
  };
  auto write = [&](const std::string& mix, const std::string& w, const std::vector<float>& u) {
    const auto m = vecf(mix), c = vecf(w);
    for (size_t i = 0; i < u.size(); ++i) {
      double a[3];
      for (int j = 0; j < 3; ++j) a[j] = (double)c[j] * u[i];
      for (int j = 0; j < 3; ++j)
        for (int l = 0; l < 3; ++l) a[j] += (double)m[j * 3 + l] * s[l][i];
      for (int j = 0; j < 3; ++j) s[j][i] = (float)a[j];
    }
  };
  std::vector<float> h, m, o, a;
  for (int il = 0; il < nl; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const bool moe = per_layer("expert_feed_forward_length", il) > 0;
    read(p + "hc_attn_read.weight", p + "attn_norm.weight", h);
    if (moe) read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight", m);
    if (per_layer("attention.head_count_kv", il) == 0) recurrent(p, h, T, eps, o);
    else attention(p, h, T, E, o);
    write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", o);
    if (moe || per_layer("feed_forward_length", il) > 0) {
      read(p + "hc_ffn_read.weight", p + "ffn_norm.weight", h);
      if (moe) {
        experts(p, il, h, m, T, E, eps, o);
      } else {
        matmul(p + "ffn_up.weight", h, T, a);
        for (float& f : a) f = relu_sqr(f);
        matmul(p + "ffn_down.weight", a, T, o);
      }
      write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", o);
    }
    zlog::eprintf("\rlayer %d/%d", il + 1, nl);
  }
  read("hc_head_read.weight", "output_norm.weight", x);
}

// NemoChonk's drafter (REF_MTP=mtp-NemoChonk-*.gguf), after llama.cpp's build_mtp: one attention layer and experts,
// one residual. Row t takes token t and the hidden row of position t - 1 (the main model's normed row, or for a second
// draft the drafter's own output row): x = eh_proj [enorm(e) | hnorm(h)]; r = x + attention(attn_norm(x)); out =
// shared_head_norm(r + shared expert(ffn_norm(r)) + experts(ffn_pre_exp_norm(x))), and the model's output head on it
// gives the draft for position t + 1. toks, h: T rows; out T x E
static void nemochonk_drafter_rows(GgufFile& g, const std::vector<int>& toks, const std::vector<float>& h,
                                   std::vector<float>& out) {
  using namespace nemochonk_ref;
  const int T = (int)toks.size(), E = hp("embedding_length");
  const GgufTensor& te = F->get("token_embd.weight");
  std::vector<float> eh((size_t)T * 2 * E);
  for (int t = 0; t < T; ++t) {
    float* r = &eh[(size_t)t * 2 * E];
    dequant_row(te.type, te.data + (size_t)toks[t] * (te.nbytes / te.dims[1]), E, r);
    std::copy_n(&h[(size_t)t * E], E, r + E);
  }
  GgufFile* const model = F;
  F = &g;
  const int il = hp("block_count") - 1;
  const std::string p = "blk." + std::to_string(il) + ".";
  const float eps = (float)F->get_float(A + ".attention.layer_norm_rms_epsilon", 1e-5);
  auto normed = [&](const std::string& w, const std::vector<float>& x) {
    const auto n = vecf(p + w);
    std::vector<float> y = x;
    for (int t = 0; t < T; ++t) rmsnorm(&y[(size_t)t * E], E, n.data(), eps);
    return y;
  };
  const auto en = vecf(p + "nextn.enorm.weight"), hn = vecf(p + "nextn.hnorm.weight");
  for (int t = 0; t < T; ++t) {
    rmsnorm(&eh[(size_t)t * 2 * E], E, en.data(), eps);
    rmsnorm(&eh[((size_t)t * 2 + 1) * E], E, hn.data(), eps);
  }
  std::vector<float> x, a, f;
  matmul(p + "nextn.eh_proj.weight", eh, T, x);
  attention(p, normed("attn_norm.weight", x), T, E, a);
  for (size_t i = 0; i < a.size(); ++i) a[i] += x[i];
  experts(p, il, normed("ffn_norm.weight", a), normed("ffn_pre_exp_norm.weight", x), T, E, eps, f);
  for (size_t i = 0; i < a.size(); ++i) a[i] += f[i];
  out = normed("nextn.shared_head_norm.weight", a);
  F = model;
}

static void head(const std::vector<float>& xs, int n, int V, std::vector<float>& out);

// The drafts to compare the engine's with (runz --mtp with ARC_MTP_TRACE=1): how often the first draft at a position
// is the main model's own choice there, and the REF_MTP_N (3) chained drafts after the prompt's greedy next token.
// x: the main model's normed rows
static void nemochonk_drafts(const char* path, const std::vector<int>& toks, const std::vector<float>& x, int V) {
  GgufFile g(path);
  const int T = (int)toks.size(), E = hp("embedding_length"), P = 32;
  auto best = [&](const std::vector<float>& rows, int t0, int n) {
    const std::vector<float> r(rows.begin() + (size_t)t0 * E, rows.begin() + (size_t)(t0 + n) * E);
    std::vector<float> l;
    head(r, n, V, l);
    std::vector<int> b(n);
    for (int i = 0; i < n; ++i)
      b[i] = (int)(std::max_element(l.begin() + (size_t)i * V, l.begin() + (size_t)(i + 1) * V) - l.begin() -
                   (size_t)i * V);
    return b;
  };
  std::vector<int> tk = toks;
  tk.push_back(best(x, T - 1, 1)[0]);
  std::vector<float> h((size_t)E, 0.0f), o;  // (position 0 has no row before it: zeros, as the engine's)
  h.insert(h.end(), x.begin(), x.end());
  const int nd = getenv("REF_MTP_N") ? std::clamp(atoi(getenv("REF_MTP_N")), 1, 7) : 3;
  std::string ids;
  for (int d = 0; d < nd; ++d) {
    nemochonk_drafter_rows(g, tk, h, o);
    const int n = (int)tk.size(), id = best(o, n - 1, 1)[0];
    if (d == 0) {
      int same = 0;
      for (int t = 1; t < T; t += P) {
        const int k = std::min(P, T - t);
        const auto a = best(o, t, k), b = best(x, t, k);
        for (int i = 0; i < k; ++i) same += a[i] == b[i];
      }
      printf("drafter: the first draft is the model's choice at %d of %d positions (%.1f %%)\n", same, T - 1,
             T > 1 ? 100.0 * same / (T - 1) : 0.0);
    }
    ids += (d ? "," : "") + std::to_string(id);
    tk.push_back(id);
    h.insert(h.end(), o.end() - E, o.end());
  }
  printf("drafter: after token %d: %s\n", tk[T], ids.c_str());
}
