// The f32 products of a prompt chunk on XMX (zero/gemm/strategies/f32.h, ARC_F32_XMX, 2026-12-24): Qwen4's MoE router
// and the PLE block's key and value in the precise modes, which gemv_bf16 / hc_gemm_f32 multiply on the vector units.
// out [T][ldo] = x [T][ldx] (K columns, f32) times the rows w [N][K] (f32, -DW_F32, or BF16), f32 sums.
//
// DPAS takes BF16 operands (8 significant bits) and sums in f32. An f32 value v is split into hi = v rounded to BF16
// and lo = v - hi (exact) rounded to BF16: 16-17 bits together. The product is hi.hi + lo.hi (BF16 rows, exact), and
// + hi.lo for f32 rows; lo.lo, ~2^-17 of a term, is left out. So a sum differs from f32's by about its own rounding:
// KL-checked, not bit for bit.
//
// -DLN=16 / 8: the lanes DPAS takes (Xe2 / Xe3; Alchemist, the 140T); a sub-group holds LN columns of out.
// -DTM: tokens a sub-group, a multiple of 8. -DBF_EMU: DPAS emulated on the vector units (tests, any GPU).
// grid (LN x ceil(N / LN), ceil(T / TM)). K a multiple of 16.

#ifdef W_F32
#define FW_T float
#else
#define FW_T ushort
#endif

// v rounded to BF16, to nearest even, in the low 16 bits; and a BF16 value's float
inline uint bf_of(float v) {
  const uint u = as_uint(v);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
inline float bf_val(uint b) { return as_float(b << 16); }
// two BF16 values as DPAS reads a pair: the lower k in the low half
inline int bf_pair(uint a, uint b) { return as_int((a & 0xFFFFu) | (b << 16)); }

// 8 rows of A over 16 columns as DPAS takes them: 16 lanes: lane l holds A[r][l]; 8 lanes: the pair A[r][2l],
// A[r][2l + 1]
#if LN == 16
#define FA_T short8
#else
#define FA_T int8
#endif

#ifdef BF_EMU
inline float8 bf_mad(FA_T a, int8 b, float8 acc) {
  const int bw[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  float c[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
#if LN == 16
  const uint ar[8] = {as_ushort(a.s0), as_ushort(a.s1), as_ushort(a.s2), as_ushort(a.s3),
                      as_ushort(a.s4), as_ushort(a.s5), as_ushort(a.s6), as_ushort(a.s7)};
#else
  const uint ar[8] = {as_uint(a.s0), as_uint(a.s1), as_uint(a.s2), as_uint(a.s3),
                      as_uint(a.s4), as_uint(a.s5), as_uint(a.s6), as_uint(a.s7)};
#endif
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float bk = bf_val((as_uint(bw[k >> 1]) >> (16 * (k & 1))) & 0xFFFFu);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#if LN == 16
      const uint u = intel_sub_group_shuffle(ar[r], k);
#else
      const uint u = (intel_sub_group_shuffle(ar[r], k >> 1) >> (16 * (k & 1))) & 0xFFFFu;
#endif
      c[r] = fma(bf_val(u), bk, c[r]);
    }
  }
  return (float8)(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
}
#else
#define bf_mad(a, b, acc) intel_sub_group_bf16_bf16_matrix_mad_k16((a), (b), (acc))
#endif

#define PACK8(T, v) (T)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])

__attribute__((intel_reqd_sub_group_size(LN)))
__kernel void gemm_f32_x(__global const float* restrict x, int ldx, int K, __global const FW_T* restrict w, int N,
                         int T, __global float* restrict out, int ldo) {
  const int lane = get_sub_group_local_id(), n = (int)get_global_id(0), t0 = (int)get_global_id(1) * TM;
  __global const FW_T* wr = w + (size_t)min(n, N - 1) * K;
  float8 acc[TM / 8];
#pragma unroll
  for (int i = 0; i < TM / 8; ++i) acc[i] = (float8)(0.0f);
  for (int k = 0; k < K; k += 16) {
    // (this lane's column: 16 weights of its row)
    int bh[8];
#ifdef W_F32
    int bl[8];
    const float16 wv = vload16(0, wr + k);
    const float wa[16] = {wv.s0, wv.s1, wv.s2, wv.s3, wv.s4, wv.s5, wv.s6, wv.s7,
                          wv.s8, wv.s9, wv.sa, wv.sb, wv.sc, wv.sd, wv.se, wv.sf};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint h0 = bf_of(wa[2 * i]), h1 = bf_of(wa[2 * i + 1]);
      bh[i] = bf_pair(h0, h1);
      bl[i] = bf_pair(bf_of(wa[2 * i] - bf_val(h0)), bf_of(wa[2 * i + 1] - bf_val(h1)));
    }
    const int8 bl8 = PACK8(int8, bl);
#else
    const uint8 wv = vload8(0, (__global const uint*)(wr + k));
    const uint wa[8] = {wv.s0, wv.s1, wv.s2, wv.s3, wv.s4, wv.s5, wv.s6, wv.s7};
#pragma unroll
    for (int i = 0; i < 8; ++i) bh[i] = as_int(wa[i]);
#endif
    const int8 bh8 = PACK8(int8, bh);
#pragma unroll
    for (int i = 0; i < TM / 8; ++i) {
#if LN == 16
      short ah[8], al[8];
#else
      int ah[8], al[8];
#endif
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        // (a row past the chunk: any row's values, its sums not stored)
        __global const float* xr = x + (size_t)min(t0 + i * 8 + r, T - 1) * ldx + k;
#if LN == 16
        const float v = as_float(intel_sub_group_block_read((__global const uint*)xr));
        const uint h = bf_of(v);
        ah[r] = as_short((ushort)h);
        al[r] = as_short((ushort)bf_of(v - bf_val(h)));
#else
        const float2 v = vload2(lane, xr);
        const uint h0 = bf_of(v.x), h1 = bf_of(v.y);
        ah[r] = bf_pair(h0, h1);
        al[r] = bf_pair(bf_of(v.x - bf_val(h0)), bf_of(v.y - bf_val(h1)));
#endif
      }
      const FA_T ah8 = PACK8(FA_T, ah), al8 = PACK8(FA_T, al);
      acc[i] = bf_mad(ah8, bh8, acc[i]);
      acc[i] = bf_mad(al8, bh8, acc[i]);
#ifdef W_F32
      acc[i] = bf_mad(ah8, bl8, acc[i]);
#endif
    }
  }
  if (n >= N) return;
#pragma unroll
  for (int i = 0; i < TM / 8; ++i) {
    const float o[8] = {acc[i].s0, acc[i].s1, acc[i].s2, acc[i].s3, acc[i].s4, acc[i].s5, acc[i].s6, acc[i].s7};
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (t0 + i * 8 + r < T) out[(size_t)(t0 + i * 8 + r) * ldo + n] = o[r];
  }
}
