// One pass over a row of logits on the CPU, vectorized: its largest value's place, the sum of its exponentials, its k
// largest values. Written out in AVX2 because the compilers' own loops do not do all of it: g++'s std::max_element is
// scalar (MSVC's is vectorized), g++ -O2 calls expf once a value, and neither vectorizes the drafter's former loop with
// its lowest-id rule. A row is ~250,000 floats, read once or more a generated token (the greedy token, a drafted token,
// its confidence): an estimated ~15 of the 50 ms of a drafted step on an older Xeon (issue #121).
// Without AVX2 (build.sh's -march=native builds): the plain loops, the same results.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace logit_scan {

// whether v is NaN, by its bits: the engine builds with /fp:fast, where v != v and std::isnan may be taken as false
inline bool is_nan(float v) {
  uint32_t u;
  memcpy(&u, &v, 4);
  return (u & 0x7FFFFFFFu) > 0x7F800000u;
}
// v for a sort's order: a NaN has no place in one (undefined behaviour), so it counts as the lowest value
inline float ordered(float v) { return is_nan(v) ? -3.402823466e38f : v; }

// The index std::max_element gives: the first of equal largest values (-0 equals +0), a NaN never chosen unless it is
// the first value, which then stays. n == 0: 0. (The bits tested for the NaN, so /fp:fast cannot drop the test.)
inline size_t first_max(const float* l, size_t n) {
  if (n == 0) return 0;
  uint32_t u;
  memcpy(&u, l, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0;
  float best = l[0];
  size_t i = 0, at = 0;
#ifdef __AVX2__
  // (blocks of 4,096: only a block with a value above the best so far can hold the answer, so the place is searched for
  //  once, in the last such block. An ordered compare and a blend, not vmaxps: a NaN in x leaves m as it is)
  constexpr size_t B = 4096;
  size_t from = 0, to = 0;
  for (; i + B <= n; i += B) {
    __m256 m[4];
    for (__m256& v : m) v = _mm256_set1_ps(best);
    for (size_t j = i; j < i + B; j += 32)
      for (int k = 0; k < 4; ++k) {
        const __m256 x = _mm256_loadu_ps(l + j + 8 * k);
        m[k] = _mm256_blendv_ps(m[k], x, _mm256_cmp_ps(x, m[k], _CMP_GT_OQ));
      }
    alignas(32) float v[32];
    for (int k = 0; k < 4; ++k) _mm256_store_ps(v + 8 * k, m[k]);
    float bm = best;
    for (float x : v)
      if (x > bm) bm = x;
    if (bm > best) best = bm, from = i, to = i + B;
  }
  if (to) {
    const __m256 b = _mm256_set1_ps(best);
    for (at = from; at < to; at += 8)
      if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(l + at), b, _CMP_EQ_OQ))) break;
    while (l[at] != best) ++at;
  }
#endif
  for (; i < n; ++i)
    if (l[i] > best) best = l[i], at = i;
  return at;
}

#ifdef __AVX2__
// exp(x) of 8 values x <= 0 (Cephes' expf: x = k ln 2 + r, a polynomial on r, 2^k by its exponent bits), within 1e-7 of
// the exact value relative to it (tests/test_logits_scan.cpp); below -87 it is 0 (exp is under 2e-38 there)
inline __m256 exp8(__m256 x) {
  const __m256 in = _mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_GE_OQ);
  x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
  const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const auto madd = [](__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, c);
#elif defined(_MSC_VER)  // (MSVC defines no __FMA__; its /arch:AVX2 builds need FMA, src/cpu_check.h)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
  };
  __m256 r = madd(k, _mm256_set1_ps(-0.693359375f), x);
  r = madd(k, _mm256_set1_ps(2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f})
    p = madd(p, r, _mm256_set1_ps(c));
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
  return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(e)), in);
}
#endif

// The sum of exp(l[i] - mx) over the row, mx its largest value: 1 / sum is the largest value's probability (a draft's
// confidence). Eight float sums over blocks of 4,096 values, added up in double
inline double exp_sum(const float* l, size_t n, float mx) {
  double z = 0;
  for (size_t i0 = 0; i0 < n; i0 += 4096) {
    const size_t i1 = std::min(n, i0 + 4096);
    size_t i = i0;
#ifdef __AVX2__
    const __m256 m = _mm256_set1_ps(mx);
    __m256 a = _mm256_setzero_ps(), b = a;
    for (; i + 16 <= i1; i += 16) {
      a = _mm256_add_ps(a, exp8(_mm256_sub_ps(_mm256_loadu_ps(l + i), m)));
      b = _mm256_add_ps(b, exp8(_mm256_sub_ps(_mm256_loadu_ps(l + i + 8), m)));
    }
    alignas(32) float v[8];
    _mm256_store_ps(v, _mm256_add_ps(a, b));
    for (float x : v) z += x;
#endif
    for (; i < i1; ++i) z += std::exp(l[i] - mx);
  }
  return z;
}

// The places of the row's k largest values, the largest first, equal values in the row's order; returns how many
// (min(k, n)). Almost every value is below the k-th so far: 8 at a time are passed over with one compare
inline int top_k(const float* l, int n, int k, int* idx) {
  int m = 0;
  const auto take = [&](int i) {
    const float v = l[i];
    if (m == k && v <= l[idx[k - 1]]) return;
    int j = m < k ? m++ : k - 1;
    while (j > 0 && l[idx[j - 1]] < v) {
      idx[j] = idx[j - 1];
      --j;
    }
    idx[j] = i;
  };
  int i = 0;
  for (; i < n && m < k; ++i) take(i);
#ifdef __AVX2__
  for (; i + 8 <= n; i += 8) {
    const __m256 t = _mm256_set1_ps(l[idx[k - 1]]);
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(l + i), t, _CMP_LE_OQ)) == 0xFF) continue;
    for (int j = i; j < i + 8; ++j) take(j);
  }
#endif
  for (; i < n; ++i) take(i);
  return m;
}

}  // namespace logit_scan
