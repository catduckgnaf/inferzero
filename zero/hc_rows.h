// In which form the HC mixers' rows (Flash Next, Qwen4) are stored on the GPU, and the forms the CPU makes. The values
// decide it, so a load on paper (--ctx auto, the model list) has to know it too, for its bytes. Every form but Q8S is
// settled by the first rows that differ, so no matrix is converted only to choose (issue #217: a Qwen4 file's mixers
// hold 355 million values, converted up to three times at each load on paper). No GPU here: tests/test_hc_rows.cpp.
#pragma once
#include "../src/gguf.h"
#include "../src/quants.h"
#include <atomic>
#include <cstring>
#include <vector>

namespace hcrows {
// Q8: Q8_0 rows that hold the values exactly. Q8S: Q6_K's own steps with its scales as f32 (320 bytes a superblock),
// exact too. Q4S: Q4_K's own 4-bit steps with its scales and mins as f32 (192 bytes a superblock), exact as well
// (2026-12-22, #125: a UD-IQ2_XXS file's up projections are Q4_K; f32 rows before). (The numbers index
// Engine::hc_rows_n_)
enum class Form { Q8 = 0, Q8S = 1, BF16 = 2, F32 = 3, Q4S = 4 };
// Q6S: a Q8S matrix's values in 224 bytes a superblock (ARC_HC_Q6S; the choice between the two is the GPU kind's, not
// the values': Form says Q8S for both)
constexpr int kQ8sBytes = 320, kQ4sBytes = 192, kQ6sBytes = 224;
using Src = std::vector<const GgufTensor*>;  // (the tensors whose rows stand one below the other; null: none)

inline bool bf16_exact(const float* v, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t bits;
    memcpy(&bits, &v[i], sizeof bits);
    if (bits & 0xffffu) return false;
  }
  return true;
}
// f(rows, their row length, how many) over the tensor's values, 8 rows at a time, until it says no: whether none did
// (8 rows of whole 32-value blocks are whole superblocks, which dequant_row reads)
template <class F> bool every_rows(const GgufTensor& t, F f) {
  const int64_t K = (int64_t)t.dims[0], N = t.dims.size() > 1 ? (int64_t)t.dims[1] : 1;
  const size_t rb = N ? (size_t)(t.nbytes / (uint64_t)N) : 0;
  std::vector<float> v;
  for (int64_t n0 = 0; n0 < N; n0 += 8) {
    const int n = (int)std::min<int64_t>(8, N - n0);
    v.assign((size_t)n * K, 0.0f);
    dequant_row(t.type, t.data + (size_t)n0 * rb, (int)(n * K), v.data());
    if (!f(v, (int)K, n)) return false;
  }
  return true;
}
inline bool bf16_exact(const GgufTensor& t) {
  if (t.type == GGML_BF16) return true;
  return every_rows(t, [](const std::vector<float>& v, int, int) { return bf16_exact(v.data(), v.size()); });
}
// one Q6_K superblock as Q8S: 16 scales d x sc (f32), then the 256 values q - 32. False if a product is not the value
// dequant_row gives
inline bool q8s_sb(const uint8_t* sb, uint8_t* d) {
  DecodedSB o;
  decode_sb(GGML_Q6_K, sb, o);
  for (int g = 0; g < 16; ++g) {
    const float sc = o.d * o.sc6[g];
    memcpy(d + 4 * g, &sc, 4);
    for (int i = 0; i < 16; ++i) {
      const int e = 16 * g + i, q = o.q[e] - 32;
      const float back = sc * (float)q;
      const float ref = dequant_value(GGML_Q6_K, o, e);  // (the value dequant_row gives)
      if (memcmp(&back, &ref, 4) != 0) return false;
      d[64 + e] = (uint8_t)(int8_t)q;
    }
  }
  return true;
}
// one Q6_K superblock as Q6S: its scale d (f32), its 16 sub-block scales (int8) from byte 16, then from byte 32 each
// sub-block's 16 steps q (0..63) in three words: value 4 h + j's low 4 bits in word h / 2 at 8 j + 4 (h % 2), its high
// 2 in word 2 at 8 j + 2 h (kernels/ops_flashnext.cl hc_q6). For matrices q8s_sb holds exactly
inline void q6s_sb(const uint8_t* sb, uint8_t* d) {
  DecodedSB o;
  decode_sb(GGML_Q6_K, sb, o);
  memset(d, 0, 32);
  memcpy(d, &o.d, 4);
  memcpy(d + 16, o.sc6, 16);
  for (int g = 0; g < 16; ++g) {
    uint32_t w[3] = {0, 0, 0};
    for (int i = 0; i < 16; ++i) {
      const uint32_t q = (uint32_t)o.q[16 * g + i];
      const int h = i / 4, j = i % 4;
      w[h / 2] |= (q & 15) << (8 * j + 4 * (h % 2));
      w[2] |= (q >> 4) << (8 * j + 2 * h);
    }
    memcpy(d + 32 + 12 * g, w, 12);
  }
}
inline void q6s_rows(const GgufTensor& t, std::vector<uint8_t>& out) {
  const int sbb = gguf_sb_bytes(t.type);
  const int64_t nsb = (int64_t)(t.nelements() / 256);
  out.resize((size_t)nsb * kQ6sBytes);
#pragma omp parallel for
  for (int64_t s = 0; s < nsb; ++s) q6s_sb(t.data + (size_t)s * sbb, out.data() + (size_t)s * kQ6sBytes);
}
// one Q4_K superblock as Q4S: 8 scales d x sc, 8 mins dmin x m (f32, one each per 32 values), then the 256 values'
// 4-bit steps in order (value 2 i in byte i's low half, 2 i + 1 in its high one). d x sc and dmin x m hold at most 17
// significant bits, s x q 21: exact, so s x q - m is one rounding however a compiler fuses it. False if a value is not
// the one dequant_row gives
inline bool q4s_sb(const uint8_t* sb, uint8_t* d) {
  DecodedSB o;
  decode_sb(GGML_Q4_K, sb, o);
  float s[8], m[8];
  for (int g = 0; g < 8; ++g) {
    s[g] = o.d * (float)o.sc[g], m[g] = o.dmin * (float)o.mn[g];
    memcpy(d + 4 * g, &s[g], 4);
    memcpy(d + 32 + 4 * g, &m[g], 4);
  }
  memset(d + 64, 0, 128);
  for (int e = 0; e < 256; ++e) {
    const float back = s[e / 32] * (float)o.q[e] - m[e / 32];
    const float ref = dequant_value(GGML_Q4_K, o, e);
    if (o.q[e] < 0 || o.q[e] > 15 || memcmp(&back, &ref, 4) != 0) return false;
    d[64 + e / 2] |= (uint8_t)(o.q[e] << (4 * (e % 2)));
  }
  return true;
}
// a whole Q6_K matrix as Q8S, or a Q4_K one as Q4S (out null: only whether every value comes back)
inline bool exact_rows(const GgufTensor& t, std::vector<uint8_t>* out) {
  const bool q4 = t.type == GGML_Q4_K;
  const int sbb = gguf_sb_bytes(t.type), ob = q4 ? kQ4sBytes : kQ8sBytes;
  const int64_t nsb = (int64_t)(t.nelements() / 256);
  if (out) out->assign((size_t)nsb * ob, 0);
  std::atomic<bool> ok{true};
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t s = 0; s < nsb; ++s) {
    uint8_t tmp[kQ8sBytes];
    if (!ok.load(std::memory_order_relaxed)) continue;
    uint8_t* d = out ? out->data() + (size_t)s * ob : tmp;
    if (!(q4 ? q4s_sb : q8s_sb)(t.data + (size_t)s * sbb, d)) ok = false;
  }
  return ok;
}
inline bool q8s_rows(const GgufTensor& t, std::vector<uint8_t>* out) { return exact_rows(t, out); }
// whether the file's own Q8_0 blocks can be taken as they are: every tensor Q8_0, its rows inside the [N][K] matrix
inline bool own_q8_blocks(const Src& src, int N, int K) {
  int64_t n = 0;
  for (const GgufTensor* t : src) {
    if (!t) continue;
    if (t->type != GGML_Q8_0 || t->dims[0] > (uint64_t)K) return false;
    n += (int64_t)t->dims[1];
  }
  return n <= N;
}
// the form of the matrix [N][K] made of src's rows, each padded with zeros to K, zero rows below them. q8: the exact
// Q8 forms are allowed (ARC_HC_Q8EXACT)
inline Form form(const Src& src, int N, int K, bool q8) {
  bool exact = true;
  for (const GgufTensor* t : src) exact = exact && (!t || bf16_exact(*t));
  if (exact) return Form::BF16;
  if (!q8) return Form::F32;
  if (own_q8_blocks(src, N, K)) return Form::Q8;
  bool back = true;  // (requantized to Q8_0, does every value come back?)
  for (const GgufTensor* t : src)
    back = back && (!t || every_rows(*t, [&](const std::vector<float>& v, int kt, int n) {
             std::vector<float> p((size_t)n * K, 0.0f), r(p.size());
             for (int i = 0; i < n; ++i) memcpy(&p[(size_t)i * K], &v[(size_t)i * kt], (size_t)kt * 4);
             const std::vector<uint8_t> q = quantize_rows_q8_0(p.data(), n, K);
             dequant_row(GGML_Q8_0, q.data(), n * K, r.data());
             return memcmp(p.data(), r.data(), p.size() * sizeof(float)) == 0;
           }));
  if (back) return Form::Q8;
  // (Q8S / Q4S: a matrix of one tensor, whole superblocks a row, no padding)
  const GgufTensor* t = src.size() == 1 ? src[0] : nullptr;
  if (!t || (t->type != GGML_Q6_K && t->type != GGML_Q4_K) || t->dims[0] != (uint64_t)K || K % 256 ||
      t->dims[1] != (uint64_t)N || !exact_rows(*t, nullptr))
    return Form::F32;
  return t->type == GGML_Q4_K ? Form::Q4S : Form::Q8S;
}
// The Arc 140T / 130T, whose f32 mixer rows are refused (#127: hc_gemm_f32 lost the GPU on them): whether a matrix of
// this form loads as Q8_0 requantized there. f32 rows always; Q4_K's own steps too, unless exact (ARC_HC_EXACT=1) and
// int8_ok: every prompt chunk's product with them can be one of the int8 GEMMs (int8_route), so none needs hc_gemm_f32
inline bool requantized(Form f, bool refused, bool exact, bool int8_ok) {
  return refused && (f == Form::F32 || (f == Form::Q4S && !(exact && int8_ok)));
}
// A prompt chunk's mixer on the int8 GEMMs (Engine::hc_w8_ok), not hc_gemm_f32: possible: its rows' types and sizes
// allow it; on: ARC_HC_W8's choice or the kind's; q4s_refused: Q4_K's own steps on the 140T / 130T, which take the
// int8 GEMMs whatever the switch says
inline bool int8_route(bool possible, bool on, bool q4s_refused) { return possible && (on || q4s_refused); }
}  // namespace hcrows
