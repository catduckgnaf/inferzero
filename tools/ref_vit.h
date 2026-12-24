// What the f32 CPU references of the image encoders share (tools/gemma4v_ref.cpp, tools/inkling2v_ref.cpp): reading a
// tensor as f32, the matrix product and the attention in AVX2 + OpenMP, simulations of the GPU's number formats, the
// resized picture that vision_testz writes, and the comparison with the GPU encoder's output.
#pragma once
#include "../src/gguf.h"
#include "../src/quants.h"
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<float>;
inline const GgufFile* G = nullptr;
using Clk = std::chrono::steady_clock;
inline double t_gemm = 0, t_att = 0;  // (seconds in the matrix products and in the attention)
struct Timer {
  double& t;
  Clk::time_point a = Clk::now();
  ~Timer() { t += std::chrono::duration<double>(Clk::now() - a).count(); }
};

inline Vec tensor(const std::string& name) {  // (f32, converted in parallel pieces of 4096 values)
  const GgufTensor& t = G->get(name);
  Vec v(t.nelements());
  const size_t piece = 4096, n = v.size();
  if (n % piece || (t.type != GGML_F16 && t.type != GGML_BF16 && t.type != GGML_F32)) {
    dequant_row(t.type, t.data, (int)n, v.data());
    return v;
  }
  const size_t eb = t.type == GGML_F32 ? 4 : 2;
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)(n / piece); ++i) dequant_row(t.type, t.data + i * piece * eb, (int)piece, v.data() + i * piece);
  return v;
}
inline bool has(const std::string& name) { return G->find(name) != nullptr; }
inline float scalar(const std::string& name) { return tensor(name)[0]; }

// ---- simulations of the GPU's number formats
inline int env_va() { return getenv("REF_VA") ? atoi(getenv("REF_VA")) : 0; }
inline std::string env_s(const char* k) { return getenv(k) ? getenv(k) : ""; }
// int8 per 32 values of each row of K (absmax / 127; a last partial block as if padded with zeros, as the GPU pads
// K to whole superblocks), `passes` times on the remaining residual (the sum kept)
inline void q8_rows(float* a, size_t n, int K, int passes) {
  const int nb = (K + 31) / 32;
#pragma omp parallel for schedule(static)
  for (long long b = 0; b < (long long)(n / K) * nb; ++b) {
    const size_t row = b / nb;
    const int c0 = (int)(b % nb) * 32, len = std::min(32, K - c0);
    float* x = a + row * K + c0;
    float r[32] = {}, out[32] = {};
    memcpy(r, x, len * 4);
    for (int p = 0; p < passes; ++p) {
      float mx = 0;
      for (float v : r) mx = std::max(mx, std::fabs(v));
      const float d = mx / 127.0f;
      for (int i = 0; i < 32; ++i) {
        const float q = d > 0 ? std::nearbyint(r[i] / d) * d : 0.0f;
        out[i] += q;
        r[i] -= q;
      }
    }
    memcpy(x, out, len * 4);
  }
}
inline __m256 vexp(__m256 v) {  // (MSVC's vector exp; g++ has none: a value at a time)
#ifdef _MSC_VER
  return _mm256_exp_ps(v);
#else
  alignas(32) float a[8];
  _mm256_store_ps(a, v);
  for (float& x : a) x = std::exp(x);
  return _mm256_load_ps(a);
#endif
}
inline float f16_round(float x) {  // (nearest even at 10 mantissa bits)
  uint32_t u;
  memcpy(&u, &x, 4);
  u = (u + 0xFFF + ((u >> 13) & 1)) & ~0x1FFFu;
  memcpy(&x, &u, 4);
  return x;
}

// ---- C[M][N] = A[M][K] W[N][K]^T: tiles of 64 rows x 64 weight rows (both in L2), 4 x 2 microkernel on AVX2
inline float hsum(__m256 v) {
  const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 1)));
}
inline void gemm(const float* A, int M, int K, const float* W, int N, float* C) {
  Timer tm{t_gemm};
  const int TM = 64, TN = 64, K8 = K / 8 * 8;
  const int nt = (M + TM - 1) / TM * ((N + TN - 1) / TN);
#pragma omp parallel for schedule(dynamic, 1)
  for (int t = 0; t < nt; ++t) {
    const int m0 = t / ((N + TN - 1) / TN) * TM, n0 = t % ((N + TN - 1) / TN) * TN;
    const int m1 = std::min(M, m0 + TM), n1 = std::min(N, n0 + TN);
    for (int m = m0; m < m1; m += 4) {
      const int mr = std::min(4, m1 - m);
      for (int n = n0; n < n1; n += 2) {
        const int nr = std::min(2, n1 - n);
        __m256 acc[4][2];
        for (auto& r : acc) r[0] = r[1] = _mm256_setzero_ps();
        const float* a[4];
        const float* w[2];
        for (int i = 0; i < 4; ++i) a[i] = A + (size_t)(m + std::min(i, mr - 1)) * K;
        for (int j = 0; j < 2; ++j) w[j] = W + (size_t)(n + std::min(j, nr - 1)) * K;
        for (int k = 0; k < K8; k += 8) {
          const __m256 w0 = _mm256_loadu_ps(w[0] + k), w1 = _mm256_loadu_ps(w[1] + k);
          for (int i = 0; i < 4; ++i) {
            const __m256 av = _mm256_loadu_ps(a[i] + k);
            acc[i][0] = _mm256_fmadd_ps(av, w0, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(av, w1, acc[i][1]);
          }
        }
        for (int i = 0; i < mr; ++i)
          for (int j = 0; j < nr; ++j) {
            float s = hsum(acc[i][j]);
            for (int k = K8; k < K; ++k) s += a[i][k] * w[j][k];
            C[(size_t)(m + i) * N + n + j] = s;
          }
      }
    }
  }
}

// a value rounded to f16 and back (what the GPU encoders' f16 weights and q / K / V keep)
inline float f16r(float x) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(x), 0))); }
struct Lin {
  Vec w;
  int in = 0, out = 0;
  bool clamp_in = false, clamp_out = false;
  float in_lo = 0, in_hi = 0, out_lo = 0, out_hi = 0;
};
inline Lin load_lin(const std::string& name) {
  Lin l;
  const GgufTensor& t = G->get(name + ".weight");
  l.in = (int)t.dims[0];
  l.out = (int)(t.nelements() / l.in);
  l.w = tensor(name + ".weight");
  if (env_s("REF_VW") == "q8") q8_rows(l.w.data(), l.w.size(), l.in, 1);
  if (env_s("REF_VW") == "f16")  // (the f16 GPU products' weights)
    for (float& v : l.w) v = f16r(v);
  if (has(name + ".input_min")) { l.clamp_in = true; l.in_lo = scalar(name + ".input_min"); l.in_hi = scalar(name + ".input_max"); }
  if (has(name + ".output_min")) { l.clamp_out = true; l.out_lo = scalar(name + ".output_min"); l.out_hi = scalar(name + ".output_max"); }
  return l;
}
// y [M][out] = clamp(clamp(a) W^T), a [M][in] (copied: clamping and the activation simulation do not touch the input)
inline Vec apply(const Lin& l, const Vec& a, int M) {
  Vec x = a;
  if (l.clamp_in)
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)x.size(); ++i) x[i] = std::clamp(x[i], l.in_lo, l.in_hi);
  if (const int va = env_va(); va > 0) q8_rows(x.data(), x.size(), l.in, va);
  Vec y((size_t)M * l.out);
  gemm(x.data(), M, l.in, l.w.data(), l.out, y.data());
  if (l.clamp_out)
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)y.size(); ++i) y[i] = std::clamp(y[i], l.out_lo, l.out_hi);
  return y;
}
// RMS norm of rows of n values (weight w, or none)
inline void rms(float* x, size_t rows, int n, const float* w, float eps) {
#pragma omp parallel for schedule(static)
  for (long long r = 0; r < (long long)rows; ++r) {
    float* v = x + r * n;
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double)v[i] * v[i];
    const float s = (float)(1.0 / std::sqrt(ss / n + eps));
    for (int i = 0; i < n; ++i) v[i] = v[i] * s * (w ? w[i] : 1.0f);
  }
}
inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }

// unscaled softmax attention of one head: q / k / v [N][hd] -> o [N][hd], QB query rows at a time, as two small
// matrix products with 4 x 3 register tiles (12 accumulators: per step 3 loads and 4 broadcasts for 12 FMAs). Scores
// S = Q K^T with K transposed to [hd][N] (tiles of 4 rows x 24 keys); softmax per row (SVML exp, a sum in double);
// P.V by blocks of KB keys whose V rows stay in L1 (tiles of 4 rows x 24 dims).
inline void attention(const float* q, const float* k, const float* v, int N, int hd, float* o, bool p8) {
  Timer tm{t_att};
  const int NP = (N + 23) / 24 * 24;  // (keys padded to whole tiles: zero keys, their scores masked)
  Vec kt((size_t)hd * NP, 0.0f);
  for (int j = 0; j < N; ++j)
    for (int d = 0; d < hd; ++d) kt[(size_t)d * NP + j] = k[(size_t)j * hd + d];
  const int QB = 8, KB = 128, ND = hd / 24;  // (hd 72: 3 tiles of 24 dims; 64 is not used by the 26B: see below)
  const bool tiles = hd % 24 == 0;
#pragma omp parallel
  {
    Vec s((size_t)QB * NP), acc((size_t)QB * hd);
    std::vector<double> z(QB);
#pragma omp for schedule(dynamic, 2)
    for (int i0 = 0; i0 < N; i0 += QB) {
      const int qn = std::min(QB, N - i0);
      const float* qr[QB];
      for (int r = 0; r < QB; ++r) qr[r] = q + (size_t)(i0 + std::min(r, qn - 1)) * hd;
      for (int g = 0; g < QB; g += 4)
        for (int j = 0; j < NP; j += 24) {
          __m256 c[4][3];
          for (auto& row : c) row[0] = row[1] = row[2] = _mm256_setzero_ps();
          for (int d = 0; d < hd; ++d) {
            const float* kd = &kt[(size_t)d * NP + j];
            const __m256 k0 = _mm256_loadu_ps(kd), k1 = _mm256_loadu_ps(kd + 8), k2 = _mm256_loadu_ps(kd + 16);
            for (int r = 0; r < 4; ++r) {
              const __m256 qv = _mm256_broadcast_ss(qr[g + r] + d);
              c[r][0] = _mm256_fmadd_ps(qv, k0, c[r][0]);
              c[r][1] = _mm256_fmadd_ps(qv, k1, c[r][1]);
              c[r][2] = _mm256_fmadd_ps(qv, k2, c[r][2]);
            }
          }
          for (int r = 0; r < 4; ++r)
            for (int t = 0; t < 3; ++t) _mm256_storeu_ps(&s[(size_t)(g + r) * NP + j + 8 * t], c[r][t]);
        }
      for (int r = 0; r < QB; ++r) {
        float* sr = &s[(size_t)r * NP];
        float mx = sr[0];
        for (int j = 1; j < N; ++j) mx = std::max(mx, sr[j]);
        const __m256 mv = _mm256_set1_ps(mx);
        __m256d zd = _mm256_setzero_pd();
        int j = 0;
        for (; j + 8 <= N; j += 8) {
          __m256 p = vexp(_mm256_sub_ps(_mm256_loadu_ps(sr + j), mv));
          if (p8) p = _mm256_div_ps(_mm256_round_ps(_mm256_mul_ps(p, _mm256_set1_ps(255.0f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), _mm256_set1_ps(255.0f));
          _mm256_storeu_ps(sr + j, p);
          zd = _mm256_add_pd(zd, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(p)), _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1))));
        }
        double zz = 0;
        double zl[4];
        _mm256_storeu_pd(zl, zd);
        zz = zl[0] + zl[1] + zl[2] + zl[3];
        for (; j < N; ++j) {
          float p = std::exp(sr[j] - mx);
          if (p8) p = std::nearbyint(p * 255.0f) / 255.0f;
          sr[j] = p;
          zz += p;
        }
        for (j = N; j < NP; ++j) sr[j] = 0.0f;  // (the padding keys)
        z[r] = zz;
      }
      std::fill(acc.begin(), acc.end(), 0.0f);
      for (int j0 = 0; j0 < N; j0 += KB) {
        const int j1 = std::min(N, j0 + KB);
        for (int g = 0; g < QB; g += 4) {
          if (!tiles) {  // (other head sizes: a row at a time)
            for (int r = g; r < g + 4; ++r)
              for (int jj = j0; jj < j1; ++jj)
                for (int d = 0; d < hd; ++d) acc[(size_t)r * hd + d] += s[(size_t)r * NP + jj] * v[(size_t)jj * hd + d];
            continue;
          }
          for (int dt = 0; dt < ND; ++dt) {
            __m256 c[4][3];
            for (int r = 0; r < 4; ++r)
              for (int t = 0; t < 3; ++t) c[r][t] = _mm256_loadu_ps(&acc[(size_t)(g + r) * hd + 24 * dt + 8 * t]);
            for (int jj = j0; jj < j1; ++jj) {
              const float* vr = v + (size_t)jj * hd + 24 * dt;
              const __m256 v0 = _mm256_loadu_ps(vr), v1 = _mm256_loadu_ps(vr + 8), v2 = _mm256_loadu_ps(vr + 16);
              for (int r = 0; r < 4; ++r) {
                const __m256 pv = _mm256_broadcast_ss(&s[(size_t)(g + r) * NP + jj]);
                c[r][0] = _mm256_fmadd_ps(pv, v0, c[r][0]);
                c[r][1] = _mm256_fmadd_ps(pv, v1, c[r][1]);
                c[r][2] = _mm256_fmadd_ps(pv, v2, c[r][2]);
              }
            }
            for (int r = 0; r < 4; ++r)
              for (int t = 0; t < 3; ++t) _mm256_storeu_ps(&acc[(size_t)(g + r) * hd + 24 * dt + 8 * t], c[r][t]);
          }
        }
      }
      for (int r = 0; r < qn; ++r) {
        const float inv = (float)(1.0 / z[r]);
        for (int d = 0; d < hd; ++d) o[(size_t)(i0 + r) * hd + d] = acc[(size_t)r * hd + d] * inv;
      }
    }
  }
}

// the resized RGB picture of <image>.g4v.rgb (bin/vision_testz.exe writes it)
inline std::vector<uint8_t> read_rgb(const std::string& img, int& W, int& H) {
  FILE* fr = fopen((img + ".g4v.rgb").c_str(), "rb");
  int d[2] = {0, 0};
  if (!fr || fread(d, 4, 2, fr) != 2 || d[0] < 1 || d[1] < 1)
    throw std::runtime_error("no " + img + ".g4v.rgb: run vision_testz first");
  std::vector<uint8_t> px((size_t)d[0] * d[1] * 3);
  const bool ok = fread(px.data(), 1, px.size(), fr) == px.size();
  fclose(fr);
  if (!ok) throw std::runtime_error(img + ".g4v.rgb is too short");
  W = d[0], H = d[1];
  return px;
}
// the reference's embeddings [M][n_out]: written to REF_VOUT, and compared with <image>.g4v.bin
inline void compare(const std::string& img, const Vec& ref, int M, int n_out) {
  if (const char* vo = getenv("REF_VOUT")) {
    FILE* fo = fopen(vo, "wb");
    if (!fo) throw std::runtime_error("cannot write REF_VOUT");
    const int hdr[3] = {M, n_out, 0};
    fwrite(hdr, 4, 3, fo);
    fwrite(ref.data(), 4, ref.size(), fo);
    fclose(fo);
  }
  // against the GPU encoder's output
  FILE* fg = fopen((img + ".g4v.bin").c_str(), "rb");
  int hg[3] = {0, 0, 0};
  if (!fg || fread(hg, 4, 3, fg) != 3 || hg[0] != M || hg[1] != n_out) {
    zlog::eprintf("no matching %s.g4v.bin to compare with\n", img.c_str());
    return;
  }
  Vec gpu(ref.size());
  if (fread(gpu.data(), 4, gpu.size(), fg) != gpu.size())
    throw std::runtime_error("cannot read the GPU encoder's output");
  fclose(fg);
  double cmin = 1, csum = 0, rsum = 0, rmax = 0;
  for (int m = 0; m < M; ++m) {
    double dot = 0, na = 0, nb = 0, dd = 0;
    for (int e = 0; e < n_out; ++e) {
      const double a = ref[(size_t)m * n_out + e], g = gpu[(size_t)m * n_out + e];
      dot += a * g;
      na += a * a;
      nb += g * g;
      dd += (a - g) * (a - g);
    }
    const double c = dot / std::sqrt(na * nb), r = std::sqrt(dd / na);
    cmin = std::min(cmin, c);
    csum += c;
    rsum += r;
    rmax = std::max(rmax, r);
  }
  printf("%d tokens: cosine min %.6f mean %.6f; relative error mean %.3f %% max %.3f %%\n", M, cmin, csum / M,
         rsum / M * 100, rmax * 100);
}
