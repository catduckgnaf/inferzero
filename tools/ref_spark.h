// Spark-X2.6 (GGUF architecture "spark2_5") for tools/ref_forward.cpp: the f32 CPU reference forward pass (dequantized
// weights, f32 activations, double dot products), after the model's own modeling_spark.py:
//  - q, k and v from one matrix (rows q | k | v), as projected; NEOX RoPE (halves) over the whole head at freq_base_swa
//    in the sliding layers, over the first rope.dimension_count dims at freq_base in the full ones;
//  - a sliding layer's query at t sees the keys t - window + 1 .. t (create_sliding_window_causal_mask);
//  - each head's output times the sigmoid of its one gate value, the gate read from the same normed rows;
//  - an FFN gated through the exact gelu; plain residuals. x comes back before the output norm, as Qwen's.
// Included by tools/ref_forward.cpp after its helpers.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

inline void spark_layers(const std::vector<int>& toks, std::vector<float>& x) {
  const int T = (int)toks.size(), nl = hp("block_count"), E = hp("embedding_length");
  const int nh = hp("attention.head_count"), nkv = hp("attention.head_count_kv"), hd = hp("attention.key_length");
  const int rot_full = hp("rope.dimension_count"), rot_swa = hp("rope.dimension_count_swa", hd);
  const int window = hp("attention.sliding_window", 0), hpg = nh / nkv;
  const double base_full = F->get_float(A + ".rope.freq_base", 5e6);
  const double base_swa = F->get_float(A + ".rope.freq_base_swa", 1e4);
  const float eps = (float)F->get_float(A + ".attention.layer_norm_rms_epsilon", 1e-6);
  const auto* pat = F->get_ints(A + ".attention.sliding_window_pattern");
  if (!pat || (int)pat->size() != nl) {
    zlog::eprintf("ref_forward: %s has no sliding_window_pattern of %d layers\n", A.c_str(), nl);
    exit(1);
  }
  const size_t row = (size_t)(nh + 2 * nkv) * hd;
  FILE* df = getenv("REF_DUMP") ? fopen(getenv("REF_DUMP"), "wb") : nullptr;
  auto dump_last = [&]() {
    if (df) fwrite(&x[(size_t)(T - 1) * E], 4, E, df);
  };
  std::vector<float> h, qkv, gate, ao, o, g, u, d;
  for (int il = 0; il < nl; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const bool swa = (*pat)[il] != 0;
    const int nrot = swa ? rot_swa : rot_full, half = nrot / 2;
    const double base = swa ? base_swa : base_full;
    const std::vector<float> an = vecf(p + "attn_norm.weight");
    h = x;
    for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, an.data(), eps);
    matmul(p + "attn_qkv.weight", h, T, qkv);
    matmul(p + "attn_gate.weight", h, T, gate);
    for (int t = 0; t < T; ++t)
      for (int hh = 0; hh < nh + nkv; ++hh) {  // (the q heads, then the k heads)
        float* v = &qkv[(size_t)t * row + (size_t)hh * hd];
        for (int i = 0; i < half; ++i) {
          const double th = (double)t * std::pow(base, -2.0 * i / nrot), c = std::cos(th), s = std::sin(th);
          const double a = v[i], b = v[i + half];
          v[i] = (float)(a * c - b * s);
          v[i + half] = (float)(b * c + a * s);
        }
      }
    ao.assign((size_t)T * nh * hd, 0.0f);
    const double scale = 1.0 / std::sqrt((double)hd);
#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < T; ++t) {
      const int s0 = swa ? std::max(0, t - window + 1) : 0;
      std::vector<double> sc(t + 1), acc(hd);
      for (int hh = 0; hh < nh; ++hh) {
        const size_t kh = (size_t)(nh + hh / hpg) * hd, vh = (size_t)(nh + nkv + hh / hpg) * hd;
        const float* q = &qkv[(size_t)t * row + (size_t)hh * hd];
        double mx = -1e30, sum = 0.0;
        for (int s = s0; s <= t; ++s) {
          const float* k = &qkv[(size_t)s * row + kh];
          double dot = 0.0;
          for (int i = 0; i < hd; ++i) dot += (double)q[i] * k[i];
          sc[s] = dot * scale;
          mx = std::max(mx, sc[s]);
        }
        for (int s = s0; s <= t; ++s) sum += sc[s] = std::exp(sc[s] - mx);
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int s = s0; s <= t; ++s) {
          const float* v = &qkv[(size_t)s * row + vh];
          for (int i = 0; i < hd; ++i) acc[i] += sc[s] / sum * v[i];
        }
        const double gs = 1.0 / (1.0 + std::exp(-(double)gate[(size_t)t * nh + hh]));
        for (int i = 0; i < hd; ++i) ao[((size_t)t * nh + hh) * hd + i] = (float)(acc[i] * gs);
      }
    }
    matmul(p + "attn_output.weight", ao, T, o);
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
    dump_last();

    const std::vector<float> fn = vecf(p + "ffn_norm.weight");
    h = x;
    for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, fn.data(), eps);
    matmul(p + "ffn_gate.weight", h, T, g);
    matmul(p + "ffn_up.weight", h, T, u);
    for (size_t i = 0; i < g.size(); ++i) {  // (torch's gelu, the exact form)
      const double y = g[i];
      g[i] = (float)(0.5 * y * (1.0 + std::erf(y * 0.70710678118654752440)) * u[i]);
    }
    matmul(p + "ffn_down.weight", g, T, d);
    for (size_t i = 0; i < x.size(); ++i) x[i] += d[i];
    dump_last();
    if (DSP) DSP->tap(il, x);
    zlog::eprintf("\rlayer %d/%d", il + 1, nl);
  }
  if (df) {
    fclose(df);
    if (const char* cmp = getenv("REF_CMP")) ref_cmp_dumps(getenv("REF_DUMP"), cmp, (size_t)E, 2);
  }
  // (ref_forward.cpp leaves the output norm to the models that bring their own layers)
  const std::vector<float> on = vecf("output_norm.weight");
  for (int t = 0; t < T; ++t) rmsnorm(&x[(size_t)t * E], E, on.data(), eps);
}
