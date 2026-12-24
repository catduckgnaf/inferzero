// Nemotron-H with experts (NVIDIA Nemotron 3 Nano, Nemotron-Labs Cascade 3; GGUF architecture nemotron_h_moe) for
// tools/ref_forward.cpp: the f32 reference forward pass of one sequence from position 0 (dequantized weights, f32
// activations, double sums), mirroring llama.cpp's graph operation by operation (src/models/nemotron-h.cpp and
// build_mamba2_layer in mamba-base.cpp, 2026-12-23). Included by ref_forward.cpp after ref_nemochonk.h, whose expert_mm
// it uses. In: x the token embeddings (T x E); out: x the output norm's result.
//
// The model: one residual stream, x += mixer(RMS norm(x)), and each layer is one mixer:
//  - head_count_kv 0 and feed_forward_length 0: Mamba-2. ssm_in gives z (inner), x (inner), B and C (groups x state)
//    and dt (a value a head); x, B and C through a causal conv of 4 with bias and SiLU. A head's state S (its 64
//    channels x state): S = exp(softplus(dt + bias) a) S + softplus(dt + bias) x B^T, y = S C + d x, B and C those of
//    the head's group; times SiLU(z), an RMS norm per group with ssm_norm's weights, ssm_out;
//  - feed_forward_length 0: attention, grouped kv heads, no positions, scaled by 1 / sqrt(head size);
//  - else the experts plus a shared expert, both up, a plain squared ReLU, down, no gate; chosen by sigmoid(logit) +
//    bias, weighted by the sigmoids over their sum, times expert_weights_scale. Without a router: a dense FFN.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace nemotron_ref {

using nemochonk_ref::expert_mm;
using nemochonk_ref::per_layer;

inline float relu_sqr(float x) { return x > 0 ? x * x : 0.0f; }

// a Mamba-2 layer: h the normed rows (T x E), out T x E
inline void mamba2(const std::string& p, const std::vector<float>& h, int T, float eps, std::vector<float>& out) {
  const int CI = hp("ssm.inner_size"), D = hp("ssm.state_size"), H = hp("ssm.time_step_rank");
  const int G = hp("ssm.group_count"), KC = hp("ssm.conv_kernel"), DV = CI / H, C = CI + 2 * G * D, P = CI + C + H;
  std::vector<float> in;
  matmul(p + "ssm_in.weight", h, T, in);
  const auto conv = vecf(p + "ssm_conv1d.weight"), cb = vecf(p + "ssm_conv1d.bias"), a = vecf(p + "ssm_a");
  const auto d = vecf(p + "ssm_d"), dtb = vecf(p + "ssm_dt.bias"), nw = vecf(p + "ssm_norm.weight");
  std::vector<float> m((size_t)T * C), y((size_t)T * CI);
#pragma omp parallel for
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < C; ++c) {
      double s = cb[c];
      for (int i = 0; i < KC; ++i)
        if (t - KC + 1 + i >= 0) s += (double)conv[(size_t)c * KC + i] * in[(size_t)(t - KC + 1 + i) * P + CI + c];
      m[(size_t)t * C + c] = silu((float)s);
    }
#pragma omp parallel for schedule(dynamic, 1)
  for (int hh = 0; hh < H; ++hh) {
    const int g = hh / (H / G);
    std::vector<double> S((size_t)DV * D, 0.0);
    for (int t = 0; t < T; ++t) {
      const float *mt = &m[(size_t)t * C], *x = mt + (size_t)hh * DV, *B = mt + CI + g * D, *Cg = B + (size_t)G * D;
      const double r = (double)in[(size_t)t * P + CI + C + hh] + dtb[hh];
      const double dt = r > 30 ? r : std::log1p(std::exp(r)), keep = std::exp(dt * a[hh]);
      for (int j = 0; j < DV; ++j) {
        double* s = &S[(size_t)j * D];
        double o = 0;
        for (int i = 0; i < D; ++i) {
          s[i] = s[i] * keep + dt * x[j] * B[i];
          o += s[i] * Cg[i];
        }
        const size_t c = (size_t)hh * DV + j;
        y[(size_t)t * CI + c] = (float)((o + (double)d[hh] * x[j]) * silu(in[(size_t)t * P + c]));
      }
    }
  }
#pragma omp parallel for
  for (int t = 0; t < T; ++t)
    for (int g = 0; g < G; ++g) rmsnorm(&y[(size_t)t * CI + g * (CI / G)], CI / G, &nw[(size_t)g * (CI / G)], eps);
  matmul(p + "ssm_out.weight", y, T, out);
}

// an attention layer: h the normed rows (T x E), out T x E
inline void attention(const std::string& p, int il, const std::vector<float>& h, int T, std::vector<float>& out) {
  const int nh = per_layer("attention.head_count", il), nk = per_layer("attention.head_count_kv", il);
  const int hd = hp("attention.key_length"), rep = nh / nk;
  std::vector<float> q, k, v, att((size_t)T * nh * hd);
  matmul(p + "attn_q.weight", h, T, q);
  matmul(p + "attn_k.weight", h, T, k);
  matmul(p + "attn_v.weight", h, T, v);
  // (REF_ATTQ, ref_forward.cpp fq_row: q, K and V rounded to int8 as the engine's int8 attention stores them)
  for (size_t i = 0; i < q.size(); i += hd) fq_row(&q[i], hd);
  for (size_t i = 0; i < k.size(); i += hd) fq_row(&k[i], hd), fq_row(&v[i], hd, true);
#pragma omp parallel for schedule(dynamic, 4)
  for (int t = 0; t < T; ++t) {
    std::vector<double> w(t + 1), acc(hd);
    for (int hh = 0; hh < nh; ++hh) {
      const float* qt = &q[((size_t)t * nh + hh) * hd];
      double mx = -1e300, z = 0;
      for (int u = 0; u <= t; ++u) {
        const float* ku = &k[((size_t)u * nk + hh / rep) * hd];
        double s = 0;
        for (int i = 0; i < hd; ++i) s += (double)qt[i] * ku[i];
        w[u] = s / std::sqrt((double)hd);
        mx = std::max(mx, w[u]);
      }
      for (double& s : w) s = std::exp(s - mx), z += s;
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int u = 0; u <= t; ++u)
        for (int i = 0; i < hd; ++i) acc[i] += w[u] * v[((size_t)u * nk + hh / rep) * hd + i];
      for (int i = 0; i < hd; ++i) att[((size_t)t * nh + hh) * hd + i] = (float)(acc[i] / z);
    }
  }
  matmul(p + "attn_output.weight", att, T, out);
}

inline void dense(const std::string& up, const std::string& down, const std::vector<float>& h, int T,
                  std::vector<float>& out) {
  std::vector<float> a;
  matmul(up, h, T, a);
  for (float& f : a) f = relu_sqr(f);
  matmul(down, a, T, out);
}

// the experts and the shared expert: h the normed rows (T x E), out T x E
inline void experts(const std::string& p, int il, const std::vector<float>& h, int T, int E, std::vector<float>& out) {
  const GgufTensor &tu = F->get(p + "ffn_up_exps.weight"), &td = F->get(p + "ffn_down_exps.weight");
  const int NE = (int)tu.dims[2], FE = (int)tu.dims[1], NU = per_layer("expert_used_count", il);
  const double wscale = F->get_float(A + ".expert_weights_scale", 1.0);
  const bool norm = F->get_int(A + ".expert_weights_norm", 0) != 0;
  std::vector<float> rl;
  matmul(p + "ffn_gate_inp.weight", h, T, rl);
  const auto bias = vecf(p + "exp_probs_b.bias");
  std::vector<std::vector<std::pair<int, float>>> by(NE);  // (expert: its tokens and their weights)
  for (int t = 0; t < T; ++t) {
    std::vector<double> pr(NE), sel(NE);
    std::vector<int> ids(NE);
    for (int e = 0; e < NE; ++e) {
      pr[e] = 1.0 / (1.0 + std::exp(-(double)rl[(size_t)t * NE + e]));
      sel[e] = pr[e] + bias[e];
      ids[e] = e;
    }
    std::partial_sort(ids.begin(), ids.begin() + NU, ids.end(),
                      [&](int x, int y) { return sel[x] != sel[y] ? sel[x] > sel[y] : x < y; });
    double z = 0;
    for (int j = 0; j < NU; ++j) z += pr[ids[j]];
    const double c = (wscale == 0 ? 1.0 : wscale) / (norm ? std::max(z, 6.103515625e-5) : 1.0);
    for (int j = 0; j < NU; ++j) by[ids[j]].push_back({t, (float)(pr[ids[j]] * c)});
  }
  dense(p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight", h, T, out);
  std::vector<double> sum((size_t)T * E, 0.0);
#pragma omp parallel for schedule(dynamic, 1)
  for (int e = 0; e < NE; ++e) {
    const int n = (int)by[e].size();
    if (!n) continue;
    std::vector<float> xe((size_t)n * E), ue, de;
    for (int i = 0; i < n; ++i) std::copy_n(&h[(size_t)by[e][i].first * E], E, &xe[(size_t)i * E]);
    expert_mm(tu, e, FE, E, xe, n, ue);
    for (float& f : ue) f = relu_sqr(f);
    expert_mm(td, e, E, FE, ue, n, de);
#pragma omp critical
    for (int i = 0; i < n; ++i) {
      double* st = &sum[(size_t)by[e][i].first * E];
      for (int d = 0; d < E; ++d) st[d] += (double)by[e][i].second * de[(size_t)i * E + d];
    }
  }
  for (size_t i = 0; i < out.size(); ++i) out[i] = (float)(out[i] + sum[i]);
}

}  // namespace nemotron_ref

static void nemotron_layers(const std::vector<int>& toks, std::vector<float>& x) {
  using namespace nemotron_ref;
  const int T = (int)toks.size(), E = hp("embedding_length"), nl = hp("block_count") - hp("nextn_predict_layers", 0);
  const float eps = (float)F->get_float(A + ".attention.layer_norm_rms_epsilon", 1e-5);
  if (hp("moe_latent_size", 0) || hp("ssm.inner_size") % hp("ssm.time_step_rank") ||
      hp("ssm.time_step_rank") % hp("ssm.group_count")) {
    zlog::eprintf("nemotron_h_moe: a latent expert space, or heads that do not divide: not read yet\n");
    exit(1);
  }
  // (REF_DUMP=file: the last token's residual after each layer, as runz ARC_DUMP_ROWS writes them)
  FILE* fdump = getenv("REF_DUMP") ? fopen(getenv("REF_DUMP"), "wb") : nullptr;
  std::vector<float> h, o;
  for (int il = 0; il < nl; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const auto n = vecf(p + "attn_norm.weight");
    h = x;
#pragma omp parallel for
    for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, n.data(), eps);
    const bool ffn = per_layer("feed_forward_length", il) > 0;
    if (ffn && F->find(p + "ffn_gate_inp.weight")) experts(p, il, h, T, E, o);
    else if (ffn) dense(p + "ffn_up.weight", p + "ffn_down.weight", h, T, o);
    else if (per_layer("attention.head_count_kv", il) == 0) mamba2(p, h, T, eps, o);
    else attention(p, il, h, T, o);
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
    if (fdump) fwrite(&x[(size_t)(T - 1) * E], 4, E, fdump);
    zlog::eprintf("\rlayer %d/%d", il + 1, nl);
  }
  if (fdump) fclose(fdump);
  const auto n = vecf("output_norm.weight");
  for (int t = 0; t < T; ++t) rmsnorm(&x[(size_t)t * E], E, n.data(), eps);
}
