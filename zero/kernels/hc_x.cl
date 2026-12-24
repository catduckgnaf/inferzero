// The hyper-connection mixers of a prompt chunk (Qwen4 only: Flash Next's low rank pads to two superblocks), the up
// projection and the gated mean in one launch (zero/gemm/strategies/mixer.h, ARC_HC_UPMIX): a file of its own, so the
// ops parts' caches stay.
//
// Before: the up GEMM wrote the gates ([M][HC * E] floats, 32 KB a token with Qwen4), its second pass read and wrote
// them again, and hc_gate_mean_quant (ops_flashnext.cl) read them.
// Here a sub-group computes the gates of its 16 values of all HC streams in registers and adds each stream to the mean
// at once, so the gates never go to memory.
//
// Bit for bit the separate launches' (gemm.cl QTYPE 8 or hc_gemm_q8s, then hc_gate_mean_quant): the integer sums are
// exact, and the scales are applied with the same expressions in the same order. The mean's int8 rows are
// left to hc_gate_mean_quant -DHC_MEAN.
//
// Options: -DHX_TM=8 / 16 / 32 tokens a sub-group; -DHX_XMX: the int8 products on 16-lane DPAS (with -DTILE_EMU
// emulated, test_hc's check), -DHX_XMX8: on 8-lane DPAS (with -DX8_EMU emulated), else DP4a;
// -DHX_Q8S: the rows engine_load.h hc_q8s_rows writes (an f32 scale per 16 values, 320 bytes), else the W8 form of
// Q8_0 (gemm.cl QTYPE 8: 16 columns interleaved, a scale per 32 values); -DHX_Q4S (2026-12-23): the Q4_K rows' exact
// form (zero/hc_rows.h q4s_sb: per 32 values an f32 scale and min, the 4-bit steps, 192 bytes), as hc_gemm_q4s: each
// group's int sum times its scale, less its min times the activations' int sum over the group; -DHX_CHAIN: the
// second pass's products added to the first pass's sum one by one (hc_gemm_q8s / hc_gemm_q4s on a two-pass model),
// else summed alone and then added.
// -DHX_AHEAD (ARC_HC_UPMIX_AHEAD): each stream's rows of xn (or of the streams and their 1 / rms) read at the top of
// that stream's iteration, before its products, instead of after them: the same values, bit for bit.
// -DHX_2D (ARC_HC_UPMIX_2D, 16-lane XMX): 8 rows' 64 values in one 2D block read instead of 16 reads of 32 bytes, each
// row's scale read once instead of in every step, and with HX_Q4S the activations' sums made once for all streams
// (hx_ones): the same values in the same order, bit for bit.
// K, the up projection's inputs, is one superblock (256).
#if defined(HX_XMX8) || defined(HD_XMX8)
#define SG 8
#else
#define SG 16
#endif
#define LS 16
#ifndef HX_TM
#define HX_TM 32
#endif
#if defined(HX_2D) && !defined(HX_XMX)
#error "hc_upmix: HX_2D with HX_XMX only"
#endif
#if defined(HX_2D) && defined(HX_Q4S)
#define HX_ONES1
#endif
#define HX_T8 (HX_TM / 8)  // 8-row tiles
#ifndef HX_JLOOP
#define HX_JLOOP __attribute__((opencl_unroll_hint(1)))
#endif
#define HX_BCAST(x, i) intel_sub_group_shuffle((x), (i))

#if defined(HX_XMX8) || defined(HD_XMX8)
#ifdef X8_EMU
inline int hx_x8_row(uint a, int8 b, int acc) {
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 0), (uint)b.s0);
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 1), (uint)b.s1);
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 2), (uint)b.s2);
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 3), (uint)b.s3);
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 4), (uint)b.s4);
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 5), (uint)b.s5);
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 6), (uint)b.s6);
  acc += dot_4x8packed_ss_int(HX_BCAST(a, 7), (uint)b.s7);
  return acc;
}
inline int8 hx_x8_mad(int8 a, int8 b, int8 c) {
  return (int8)(hx_x8_row((uint)a.s0, b, c.s0), hx_x8_row((uint)a.s1, b, c.s1),
                hx_x8_row((uint)a.s2, b, c.s2), hx_x8_row((uint)a.s3, b, c.s3),
                hx_x8_row((uint)a.s4, b, c.s4), hx_x8_row((uint)a.s5, b, c.s5),
                hx_x8_row((uint)a.s6, b, c.s6), hx_x8_row((uint)a.s7, b, c.s7));
}
#else
#define hx_x8_mad(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (c))
#endif
#endif

// the int8 sums of 8 rows (component r = row r) x 16 columns (lanes) over one 64-value chunk. lo / hi: the columns'
// values 0..31 and 32..63. Per 32 values: c[0], c[1]; with HX_Q8S per 16: c[0..3]; with HX_Q4S c[0], c[1] and the
// activations' sums of those 32 values, c[2], c[3]. The rows are kept as 8-wide vectors, not arrays of rows: the
// compiler left the loops over those rolled and put them in private memory
#ifdef HX_Q6S  // (Q8S's values in 224 bytes a row: ops_flashnext.cl -DHC_Q6S; past the loads the same kernel)
#define HX_Q8S
// (two sub-blocks' 32 values as bytes: hc_q6's planes)
inline uint8 hx_q6(const uint3 a, const uint3 b) {
  const uint4 l = (uint4)(a.x, a.x >> 4, a.y, a.y >> 4), h = (uint4)(a.z, a.z >> 2, a.z >> 4, a.z >> 6);
  const uint4 m = (uint4)(b.x, b.x >> 4, b.y, b.y >> 4), k = (uint4)(b.z, b.z >> 2, b.z >> 4, b.z >> 6);
  const uint8 v = ((uint8)(l, m) & 0x0F0F0F0Fu) | (((uint8)(h, k) & 0x03030303u) << 4);
  return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}
#endif
#if defined(HX_Q8S) || defined(HX_Q4S)
#define HX_NC 4
#else
#define HX_NC 2
#endif
#if defined(HX_Q8S) && defined(HX_Q4S)
#error "hc_upmix: HX_Q8S or HX_Q4S"
#endif
#ifdef HX_Q4S
// (a group's 32 4-bit steps, two to a byte, as bytes in order: hc_gemm_q4s's spreading)
inline uint8 hx_q4(const uint4 w) {
  const uint ww[4] = {w.x, w.y, w.z, w.w};
  uint b[8];
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    uint t = (ww[h / 2] >> (16 * (h % 2))) & 0xFFFFu;
    t = (t | (t << 8)) & 0x00FF00FFu;
    b[h] = (t | (t << 4)) & 0x0F0F0F0Fu;
  }
  return (uint8)(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
}
#endif
// (8 values kept in a register's lanes 0-7 / 8-15, as the 8 rows of a vector)
#define HX_LO8(v) (float8)(HX_BCAST(v, 0), HX_BCAST(v, 1), HX_BCAST(v, 2), HX_BCAST(v, 3), HX_BCAST(v, 4), \
                           HX_BCAST(v, 5), HX_BCAST(v, 6), HX_BCAST(v, 7))
#define HX_HI8(v) (float8)(HX_BCAST(v, 8), HX_BCAST(v, 9), HX_BCAST(v, 10), HX_BCAST(v, 11), HX_BCAST(v, 12), \
                           HX_BCAST(v, 13), HX_BCAST(v, 14), HX_BCAST(v, 15))
#ifdef HX_XMX
#ifdef HX_ONES1
// 8 rows' sums of 64 activations: lanes 0-7 the rows' sums of values 0..31, lanes 8-15 of values 32..63
inline float hx_ones(__global const char* a, int m0) {
  int s[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int v = dot_4x8packed_ss_int(
        intel_sub_group_block_read((__global const uint*)(a + (size_t)(m0 + p) * 256)), 0x01010101u);
    int o = v + intel_sub_group_shuffle_xor(v, 1);
    o += intel_sub_group_shuffle_xor(o, 2);
    s[p] = o + intel_sub_group_shuffle_xor(o, 4);
  }
  const int l = get_sub_group_local_id() & 7;
  int r = s[0];
#pragma unroll
  for (int p = 1; p < 8; ++p) r = l == p ? s[p] : r;
  return (float)r;
}
#endif
#define HX_ROW(p, o) \
  as_short(intel_sub_group_block_read_us((__global const ushort*)(a + (size_t)(m0 + (p)) * 256 + (o))))
#define HX_ROWS(o) (short8)(HX_ROW(0, o), HX_ROW(1, o), HX_ROW(2, o), HX_ROW(3, o), \
                            HX_ROW(4, o), HX_ROW(5, o), HX_ROW(6, o), HX_ROW(7, o))
#ifdef HX_ONES1  // (os: the rows' sums, made once for all streams: hx_ones)
#define HX_OSP , const float os
#else
#define HX_OSP
#endif
inline void hx_sums(__global const char* a, int m0, const uint8 lo, const uint8 hi, float8* c, const int xo HX_OSP) {
#ifdef HX_2D  // (8 rows' 64 values in one 2D block read; a - xo: the pass's rows)
  ushort v2[16];
  intel_sub_group_2d_block_read_8b_8r32x2c(a - xo, 256, m0 + 8, 256, (int2)(xo, m0), v2);
  const short8 al = (short8)(v2[0], v2[1], v2[2], v2[3], v2[4], v2[5], v2[6], v2[7]);
  const short8 ah = (short8)(v2[8], v2[9], v2[10], v2[11], v2[12], v2[13], v2[14], v2[15]);
#else
  const short8 al = HX_ROWS(0), ah = HX_ROWS(32);
#endif
#ifdef HX_Q8S  // (each half of a 32-value block alone, the other half's weights zero)
  const uint4 z = (uint4)(0u);
  c[0] = convert_float8(tile_i8_r8(al, as_int8((uint8)(lo.lo, z)), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(al, as_int8((uint8)(z, lo.hi)), (int8)(0)));
  c[2] = convert_float8(tile_i8_r8(ah, as_int8((uint8)(hi.lo, z)), (int8)(0)));
  c[3] = convert_float8(tile_i8_r8(ah, as_int8((uint8)(z, hi.hi)), (int8)(0)));
#elif defined(HX_Q4S)  // (and each row's sum of the group's activations: the same rows against ones)
  c[0] = convert_float8(tile_i8_r8(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(ah, as_int8(hi), (int8)(0)));
#ifdef HX_ONES1
  c[2] = HX_LO8(os), c[3] = HX_HI8(os);
#else
  const int8 ones = as_int8((uint8)(0x01010101u));
  c[2] = convert_float8(tile_i8_r8(al, ones, (int8)(0)));
  c[3] = convert_float8(tile_i8_r8(ah, ones, (int8)(0)));
#endif
#else
  c[0] = convert_float8(tile_i8_r8(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(ah, as_int8(hi), (int8)(0)));
#endif
}
#elif defined(HX_XMX8)
inline void hx_sums(__global const char* a, int m0, const uint8 lo, const uint8 hi, float8* c) {
  uint2 r[8];
#pragma unroll
  for (int p = 0; p < 8; ++p)
    r[p] = intel_sub_group_block_read2((__global const uint*)(a + (size_t)(m0 + p) * 256));
  const int8 al = (int8)(r[0].s0, r[1].s0, r[2].s0, r[3].s0, r[4].s0, r[5].s0, r[6].s0, r[7].s0);
  const int8 ah = (int8)(r[0].s1, r[1].s1, r[2].s1, r[3].s1, r[4].s1, r[5].s1, r[6].s1, r[7].s1);
#ifdef HX_Q8S  // (each half of a 32-value block alone, the other half's weights zero)
  const uint4 z = (uint4)(0u);
  c[0] = convert_float8(hx_x8_mad(al, as_int8((uint8)(lo.lo, z)), (int8)(0)));
  c[1] = convert_float8(hx_x8_mad(al, as_int8((uint8)(z, lo.hi)), (int8)(0)));
  c[2] = convert_float8(hx_x8_mad(ah, as_int8((uint8)(hi.lo, z)), (int8)(0)));
  c[3] = convert_float8(hx_x8_mad(ah, as_int8((uint8)(z, hi.hi)), (int8)(0)));
#elif defined(HX_Q4S)  // (and each row's sum of the group's activations: the same rows against ones)
  const int8 ones = as_int8((uint8)(0x01010101u));
  c[0] = convert_float8(hx_x8_mad(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(hx_x8_mad(ah, as_int8(hi), (int8)(0)));
  c[2] = convert_float8(hx_x8_mad(al, ones, (int8)(0)));
  c[3] = convert_float8(hx_x8_mad(ah, ones, (int8)(0)));
#else
  c[0] = convert_float8(hx_x8_mad(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(hx_x8_mad(ah, as_int8(hi), (int8)(0)));
#endif
}
#else
// (one row's 64 values: 16 words, lane w = word w)
#define HX_D(b, w, acc) dot_acc_sat_4x8packed_ss_int(HX_BCAST(aw, (w)), (b), (acc))
#define HX_D4(b, w) HX_D(b.s3, (w) + 3, HX_D(b.s2, (w) + 2, HX_D(b.s1, (w) + 1, HX_D(b.s0, (w), 0))))
inline float4 hx_row(__global const char* a, int m, const uint8 lo, const uint8 hi) {
  const uint aw = intel_sub_group_block_read((__global const uint*)(a + (size_t)m * 256));
  const uint4 b0 = lo.lo, b1 = lo.hi, b2 = hi.lo, b3 = hi.hi;
  const int4 s = (int4)(HX_D4(b0, 0), HX_D4(b1, 4), HX_D4(b2, 8), HX_D4(b3, 12));
#ifdef HX_Q8S
  return convert_float4(s);
#elif defined(HX_Q4S)  // (the row's sums of values 0..31 (words 0-7, lanes 0-7) and 32..63 (lanes 8-15))
  int o = dot_4x8packed_ss_int(aw, 0x01010101u);
  o += intel_sub_group_shuffle_xor(o, 1);
  o += intel_sub_group_shuffle_xor(o, 2);
  o += intel_sub_group_shuffle_xor(o, 4);
  return (float4)((float)(s.x + s.y), (float)(s.z + s.w), (float)HX_BCAST(o, 0), (float)HX_BCAST(o, 8));
#else
  return (float4)((float)(s.x + s.y), (float)(s.z + s.w), 0.0f, 0.0f);
#endif
}
inline void hx_sums(__global const char* a, int m0, const uint8 lo, const uint8 hi, float8* c) {
  const float4 r0 = hx_row(a, m0, lo, hi), r1 = hx_row(a, m0 + 1, lo, hi), r2 = hx_row(a, m0 + 2, lo, hi),
               r3 = hx_row(a, m0 + 3, lo, hi), r4 = hx_row(a, m0 + 4, lo, hi), r5 = hx_row(a, m0 + 5, lo, hi),
               r6 = hx_row(a, m0 + 6, lo, hi), r7 = hx_row(a, m0 + 7, lo, hi);
  c[0] = (float8)(r0.x, r1.x, r2.x, r3.x, r4.x, r5.x, r6.x, r7.x);
  c[1] = (float8)(r0.y, r1.y, r2.y, r3.y, r4.y, r5.y, r6.y, r7.y);
#if defined(HX_Q8S) || defined(HX_Q4S)
  c[2] = (float8)(r0.z, r1.z, r2.z, r3.z, r4.z, r5.z, r6.z, r7.z);
  c[3] = (float8)(r0.w, r1.w, r2.w, r3.w, r4.w, r5.w, r6.w, r7.w);
#endif
}
#endif

#ifdef HX_Q8S
// (hc_gemm_q8s: each 16-value sum times its scale, then the row's scale, added in K order)
inline float8 hx_add(float8 r, const float8* s, const float4 d, const float8 a) {
  r = fma(d.x * s[0], a, r);
  r = fma(d.y * s[1], a, r);
  r = fma(d.z * s[2], a, r);
  return fma(d.w * s[3], a, r);
}
#elif defined(HX_Q4S)
// (hc_gemm_q4s: each 32-value group's sum times its scale less its min times the activations' sum, then the row's
//  scale, added in K order; d: the two groups' scales, then their mins)
inline float8 hx_add(float8 r, const float8* s, const float4 d, const float8 a) {
  r = fma(d.x * s[0] - d.z * s[2], a, r);
  return fma(d.y * s[1] - d.w * s[3], a, r);
}
#endif

#ifdef HX_XMX
#define HX_XO , 64 * j
#else
#define HX_XO
#endif

// 8 rows' scales, the same in every lane
inline float8 hx_scales(__global const float* a) {
  const float v = as_float(intel_sub_group_block_read((__global const uint*)a));
  return (float8)(HX_BCAST(v, 0), HX_BCAST(v, 1), HX_BCAST(v, 2), HX_BCAST(v, 3), HX_BCAST(v, 4), HX_BCAST(v, 5),
                  HX_BCAST(v, 6), HX_BCAST(v, 7));
}
#define HX_XN(p) as_float(intel_sub_group_block_read((__global const uint*)(x + (size_t)(p) * HCE)))
#define HX_OUT(p, v) intel_sub_group_block_write((__global uint*)(o + (size_t)(p) * E), as_uint(v))

// mixed [M][E] = mean over the streams c of xn[m][c][i] * sigmoid(gate[m][c][i]), gate = W x a, in two int8 passes:
// aq0 / asc0 the rows' values [M][256] and scales [M], aq1 / asc1 their rounding residual's. xn's rows past the chunk's
// tokens are zeros (hc_norm_quant), so the mean's are too.
// -DHX_RES (ARC_HC_CNORM): xn not stored: xn is the streams themselves (r0 = 0), times rinv [HC][M] and nw [HC][E],
// which hc_norm_quant -DHN_RINV computed and read.
// grid (E, M / HX_TM), local (16, n): the sub-groups along y share their columns' weights in L1.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_upmix(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq0, __global const float* restrict asc0,
                       __global const char* restrict aq1, __global const float* restrict asc1,
                       __global const float* restrict xn, int E, int HC, __global float* restrict mixed
#ifdef HX_RES
                       , __global const float* restrict nw, __global const float* restrict rinv
#endif
                       ) {
  const int gc = get_group_id(0), m0 = get_global_id(1) * HX_TM, lane = get_sub_group_local_id(), HCE = HC * E;
  const float inv_hc = 1.0f / (float)HC;
  float8 acc[HX_T8];
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) acc[t] = (float8)(0.0f);
#ifdef HX_2D  // (each row's scales read once, not in every step; a register a tile and pass)
  float sc0[HX_T8], sc1[HX_T8];
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) {
    sc0[t] = as_float(intel_sub_group_block_read((__global const uint*)(asc0 + m0 + 8 * t)));
    sc1[t] = as_float(intel_sub_group_block_read((__global const uint*)(asc1 + m0 + 8 * t)));
  }
#define HX_S0(t) HX_LO8(sc0[t])
#define HX_S1(t) HX_LO8(sc1[t])
#else
#define HX_S0(t) hx_scales(asc0 + m0 + 8 * (t))
#define HX_S1(t) hx_scales(asc1 + m0 + 8 * (t))
#endif
#ifdef HX_ONES1
  float os0[4][HX_T8], os1[4][HX_T8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      os0[j][t] = hx_ones(aq0 + 64 * j, m0 + 8 * t);
      os1[j][t] = hx_ones(aq1 + 64 * j, m0 + 8 * t);
    }
#define HX_SUMS0(s) hx_sums(aq0 + 64 * j, mt, lo, hi, s, 64 * j, os0[j][t])
#define HX_SUMS1(s) hx_sums(aq1 + 64 * j, mt, lo, hi, s, 64 * j, os1[j][t])
#else
#define HX_SUMS0(s) hx_sums(aq0 + 64 * j, mt, lo, hi, s HX_XO)
#define HX_SUMS1(s) hx_sums(aq1 + 64 * j, mt, lo, hi, s HX_XO)
#endif
  for (int c = 0; c < HC; ++c) {
#if defined(HX_Q8S) || defined(HX_Q4S)
    const int n = c * E + gc * SG + lane;
#ifdef HX_Q4S
    __global const uchar* wp = (__global const uchar*)wq + (size_t)n * 192;
#elif defined(HX_Q6S)
    __global const uchar* wp = (__global const uchar*)wq + (size_t)n * 224;
#else
    __global const uchar* wp = (__global const uchar*)wq + (size_t)n * 320;
#endif
    __global const float* wd = (__global const float*)wp;
#ifdef HX_Q6S
    __global const uint* wv = (__global const uint*)(wp + 32);
#else
    __global const uint* wv = (__global const uint*)(wp + 64);
#endif
#elif defined(HX_XMX8)
    // W8 packs 16 columns interleaved (LS=16); each 8-lane sub-group takes one half of a 16-column group.
    const int g = (c * E) / LS + (gc >> 1);
    const int hof = (gc & 1) * SG;
    __global const uint* wd = wh + (size_t)g * 8 * LS + hof;
    __global const uint* wv = wq + (size_t)g * (64 * LS) + hof;
#else
    const int g = (c * E) / SG + gc;
    __global const uint* wd = wh + (size_t)g * 8 * SG;
    __global const uint* wv = wq + (size_t)g * (64 * SG);
#endif
#ifdef HX_RES
    const float nwv = as_float(intel_sub_group_block_read((__global const uint*)(nw + c * E + gc * SG)));
#endif
#ifdef HX_AHEAD  // (this stream's rows (and 1 / rms) read before its products, their latency behind the DPAS work)
    float8 xa[HX_T8];
#ifdef HX_RES
    float8 ra[HX_T8];
#endif
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      const int mt = m0 + 8 * t;
      __global const float* x = xn + (size_t)mt * HCE + c * E + gc * SG;
      xa[t] = (float8)(HX_XN(0), HX_XN(1), HX_XN(2), HX_XN(3), HX_XN(4), HX_XN(5), HX_XN(6), HX_XN(7));
#ifdef HX_RES
      ra[t] = hx_scales(rinv + (size_t)c * get_global_size(1) * HX_TM + mt);
#endif
    }
#endif
    float8 s0[HX_T8], s1[HX_T8];
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) s0[t] = s1[t] = (float8)(0.0f);
#ifdef HX_CHAIN  // (the whole first pass, then the second onto it)
#pragma unroll
    for (int ps = 0; ps < 2; ++ps)
#endif
    HX_JLOOP
    for (int j = 0; j < 4; ++j) {
#ifdef HX_Q4S
      const uint8 lo = hx_q4(vload4(2 * j, wv)), hi = hx_q4(vload4(2 * j + 1, wv));
      const float4 d = (float4)(vload2(j, wd), vload2(j, wd + 8));
#elif defined(HX_Q6S)
      const uint8 lo = hx_q6(vload3(4 * j, wv), vload3(4 * j + 1, wv)),
                  hi = hx_q6(vload3(4 * j + 2, wv), vload3(4 * j + 3, wv));
      const float4 d = wd[0] * convert_float4(vload4(j, (__global const char*)wp + 16));
#elif defined(HX_Q8S)
      const uint8 lo = vload8(2 * j, wv), hi = vload8(2 * j + 1, wv);
      const float4 d = vload4(j, wd);
#elif defined(HX_XMX8)
#define HX_BR(p, o) intel_sub_group_block_read((p) + (o) * LS)
      __global const uint* lp = wv + 16 * j * LS;
      __global const uint* hp = wv + (16 * j + 8) * LS;
      const uint8 lo = (uint8)(HX_BR(lp, 0), HX_BR(lp, 1), HX_BR(lp, 2), HX_BR(lp, 3),
                               HX_BR(lp, 4), HX_BR(lp, 5), HX_BR(lp, 6), HX_BR(lp, 7));
      const uint8 hi = (uint8)(HX_BR(hp, 0), HX_BR(hp, 1), HX_BR(hp, 2), HX_BR(hp, 3),
                               HX_BR(hp, 4), HX_BR(hp, 5), HX_BR(hp, 6), HX_BR(hp, 7));
      const float2 d = (float2)(as_float(HX_BR(wd + 2 * j * LS, 0)),
                                as_float(HX_BR(wd + 2 * j * LS, 1)));
#undef HX_BR
#else
      const uint8 lo = intel_sub_group_block_read8(wv + 16 * j * SG),
                  hi = intel_sub_group_block_read8(wv + (16 * j + 8) * SG);
      const float2 d = as_float2(intel_sub_group_block_read2(wd + 2 * j * SG));
#endif
#pragma unroll
      for (int t = 0; t < HX_T8; ++t) {
        const int mt = m0 + 8 * t;
        float8 s[HX_NC];
#ifdef HX_CHAIN
        if (ps) {
          HX_SUMS1(s);
          s0[t] = hx_add(s0[t], s, d, HX_S1(t));
        } else {
          HX_SUMS0(s);
          s0[t] = hx_add(s0[t], s, d, HX_S0(t));
        }
#elif defined(HX_Q8S) || defined(HX_Q4S)
        HX_SUMS0(s);
        s0[t] = hx_add(s0[t], s, d, HX_S0(t));
        HX_SUMS1(s);
        s1[t] = hx_add(s1[t], s, d, HX_S1(t));
#else
        HX_SUMS0(s);
        s0[t] = fma((float8)(d.x), s[0], fma((float8)(d.y), s[1], s0[t]));
        HX_SUMS1(s);
        s1[t] = fma((float8)(d.x), s[0], fma((float8)(d.y), s[1], s1[t]));
#endif
      }
    }
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      const int mt = m0 + 8 * t;
#if defined(HX_CHAIN)
      const float8 gate = s0[t];
#elif defined(HX_Q8S) || defined(HX_Q4S)
      const float8 gate = s0[t] + s1[t];
#else  // (gemm.cl: the row's scale after the superblock's sum)
      const float8 gate = fma(HX_S0(t), s0[t], (float8)(0.0f)) + fma(HX_S1(t), s1[t], (float8)(0.0f));
#endif
#ifdef HX_AHEAD
      const float8 xv = xa[t];
#else
      __global const float* x = xn + (size_t)mt * HCE + c * E + gc * SG;
      const float8 xv = (float8)(HX_XN(0), HX_XN(1), HX_XN(2), HX_XN(3), HX_XN(4), HX_XN(5), HX_XN(6), HX_XN(7));
#endif
#ifdef HX_RES  // (hc_norm_quant's xn: the stream x 1 / rms x w; rows past the tokens, 1 / rms 0, are zeros)
#ifdef HX_AHEAD
      const float8 r = ra[t];
#else
      const float8 r = hx_scales(rinv + (size_t)c * get_global_size(1) * HX_TM + mt);
#endif
      const float8 xs = select(xv * r * nwv, (float8)(0.0f), isequal(r, (float8)(0.0f)));
#else
      const float8 xs = xv;
#endif
      acc[t] += xs / (1.0f + exp(-gate));
    }
  }
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) {
    __global float* o = mixed + (size_t)(m0 + 8 * t) * E + gc * SG;
    const float8 v = acc[t] * inv_hc;
    HX_OUT(0, v.s0); HX_OUT(1, v.s1); HX_OUT(2, v.s2); HX_OUT(3, v.s3);
    HX_OUT(4, v.s4); HX_OUT(5, v.s5); HX_OUT(6, v.s6); HX_OUT(7, v.s7);
  }
}

// hc_down2 (ARC_HC_DOWN2, zero/gemm/strategies/mixer.h): a prompt chunk's down projection of both int8 passes in one
// launch, in place of gemm.cl's two (QTYPE 8, per-256 activation scales, the second accumulating onto the first).
// 16-lane XMX / DP4a reads each weight superblock once for both passes' rows.
// -DHD_XMX8 runs pass 0 then pass 1 sequentially (reading weights twice, L2-warm on pass 1) so active A stays in L2
// and writing pass 0 to C frees pass-0 accumulators (0 B spill at 256 GRF).
// Bit for bit those launches': the integer sums are exact, each pass's float sums are made with gemm.cl's expressions
// in its order (per 32-block fma(dlo, c0, fma(dhi, c1, s)), per superblock fma(a, s, r)), and C = r1 + r0 is the
// second launch's v += C.
// Options: -DHD_TM=16 / 32 tokens a sub-group; -DHD_XMX 16-lane DPAS (with -DTILE_EMU emulated), -DHD_XMX8 8-lane DPAS
// (with -DX8_EMU emulated), else DP4a. Weights: gemm.cl's W8 form of Q8_0 (16 columns a group, 64 words a superblock
// a lane, a header of 8 scales).
// grid (16 x N / 16, M / HD_TM), local (16, 1); -DHD_XMX8: grid (8 x N / 16, M / HD_TM), local (8, 2).
#ifdef HD_TM
#define HD_T8 (HD_TM / 8)
#ifdef HD_XMX8
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down2(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq0, __global const float* restrict asc0,
                       __global const char* restrict aq1, __global const float* restrict asc1,
                       __global float* restrict C, int M, int K, int ldc) {
  const int g = get_group_id(0), m0 = get_global_id(1) * HD_TM, nsb = K / 256;
  __global const uint* wqp = wq + (size_t)g * nsb * (64 * LS);
  __global const uint* whp = wh + (size_t)g * nsb * (8 * LS);
  // Sequential pass 0 then pass 1 keeps active A inside A770's 16 MB L2 and frees pass-0 accumulators via C
  // (bit-identical to gemm.cl QTYPE=8 run twice: r1 + r0, 2.03-2.13x vs gemm x2, 0 B spill at 256 GRF).
  for (int ps = 0; ps < 2; ++ps) {
    __global const char* aq = ps ? aq1 : aq0;
    __global const float* asc = ps ? asc1 : asc0;
    float8 r0[HD_T8], r1[HD_T8];
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) r0[t] = r1[t] = (float8)(0.0f);
    for (int s = 0; s < nsb; ++s) {
      const uint8 h0 = intel_sub_group_block_read8(whp + s * 8 * LS);
      const uint8 h1 = intel_sub_group_block_read8(whp + s * 8 * LS + 4 * LS);
      const float d0[8] = {as_float(h0.s0), as_float(h0.s2), as_float(h0.s4), as_float(h0.s6),
                           as_float(h1.s0), as_float(h1.s2), as_float(h1.s4), as_float(h1.s6)};
      const float d1[8] = {as_float(h0.s1), as_float(h0.s3), as_float(h0.s5), as_float(h0.s7),
                           as_float(h1.s1), as_float(h1.s3), as_float(h1.s5), as_float(h1.s7)};
      float8 i0[HD_T8], i1[HD_T8];
#pragma unroll
      for (int t = 0; t < HD_T8; ++t) i0[t] = i1[t] = (float8)(0.0f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __global const uint* dp = wqp + (s * 4 + j) * (16 * LS);
        const uint8 q0 = intel_sub_group_block_read8(dp);
        const uint8 q1 = intel_sub_group_block_read8(dp + 4 * LS);
        const uint8 q2 = intel_sub_group_block_read8(dp + 8 * LS);
        const uint8 q3 = intel_sub_group_block_read8(dp + 12 * LS);
        const int8 lo0 = as_int8((uint8)(q0.s0, q0.s2, q0.s4, q0.s6, q1.s0, q1.s2, q1.s4, q1.s6));
        const int8 lo1 = as_int8((uint8)(q0.s1, q0.s3, q0.s5, q0.s7, q1.s1, q1.s3, q1.s5, q1.s7));
        const int8 hi0 = as_int8((uint8)(q2.s0, q2.s2, q2.s4, q2.s6, q3.s0, q3.s2, q3.s4, q3.s6));
        const int8 hi1 = as_int8((uint8)(q2.s1, q2.s3, q2.s5, q2.s7, q3.s1, q3.s3, q3.s5, q3.s7));
        const float d0l = d0[2 * j], d0h = d0[2 * j + 1], d1l = d1[2 * j], d1h = d1[2 * j + 1];
#pragma unroll
        for (int t = 0; t < HD_T8; ++t) {
          const int mt = m0 + 8 * t;
          uint2 a[8];
#pragma unroll
          for (int p = 0; p < 8; ++p)
            a[p] = intel_sub_group_block_read2((__global const uint*)(aq + (size_t)(mt + p) * K + s * 256 + j * 64));
          const int8 al = (int8)(a[0].s0, a[1].s0, a[2].s0, a[3].s0, a[4].s0, a[5].s0, a[6].s0, a[7].s0);
          const int8 ah = (int8)(a[0].s1, a[1].s1, a[2].s1, a[3].s1, a[4].s1, a[5].s1, a[6].s1, a[7].s1);
          i0[t] = fma((float8)(d0l), convert_float8(hx_x8_mad(al, lo0, (int8)(0))),
                      fma((float8)(d0h), convert_float8(hx_x8_mad(ah, hi0, (int8)(0))), i0[t]));
          i1[t] = fma((float8)(d1l), convert_float8(hx_x8_mad(al, lo1, (int8)(0))),
                      fma((float8)(d1h), convert_float8(hx_x8_mad(ah, hi1, (int8)(0))), i1[t]));
        }
      }
#pragma unroll
      for (int t = 0; t < HD_T8; ++t) {
        const float8 sc = hx_scales(asc + (size_t)s * M + m0 + 8 * t);
        r0[t] = fma(sc, i0[t], r0[t]);
        r1[t] = fma(sc, i1[t], r1[t]);
      }
    }
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) {
      __global uint* cp = (__global uint*)(C + (size_t)(m0 + 8 * t) * ldc + g * LS);
      float8 v0 = r0[t], v1 = r1[t];
      if (ps) {
        const uint2 c0 = intel_sub_group_block_read2(cp);
        const uint2 c1 = intel_sub_group_block_read2(cp + ldc);
        const uint2 c2 = intel_sub_group_block_read2(cp + 2 * ldc);
        const uint2 c3 = intel_sub_group_block_read2(cp + 3 * ldc);
        const uint2 c4 = intel_sub_group_block_read2(cp + 4 * ldc);
        const uint2 c5 = intel_sub_group_block_read2(cp + 5 * ldc);
        const uint2 c6 = intel_sub_group_block_read2(cp + 6 * ldc);
        const uint2 c7 = intel_sub_group_block_read2(cp + 7 * ldc);
        v0 += (float8)(as_float(c0.s0), as_float(c1.s0), as_float(c2.s0), as_float(c3.s0),
                       as_float(c4.s0), as_float(c5.s0), as_float(c6.s0), as_float(c7.s0));
        v1 += (float8)(as_float(c0.s1), as_float(c1.s1), as_float(c2.s1), as_float(c3.s1),
                       as_float(c4.s1), as_float(c5.s1), as_float(c6.s1), as_float(c7.s1));
      }
      intel_sub_group_block_write2(cp,           (uint2)(as_uint(v0.s0), as_uint(v1.s0)));
      intel_sub_group_block_write2(cp + ldc,     (uint2)(as_uint(v0.s1), as_uint(v1.s1)));
      intel_sub_group_block_write2(cp + 2 * ldc, (uint2)(as_uint(v0.s2), as_uint(v1.s2)));
      intel_sub_group_block_write2(cp + 3 * ldc, (uint2)(as_uint(v0.s3), as_uint(v1.s3)));
      intel_sub_group_block_write2(cp + 4 * ldc, (uint2)(as_uint(v0.s4), as_uint(v1.s4)));
      intel_sub_group_block_write2(cp + 5 * ldc, (uint2)(as_uint(v0.s5), as_uint(v1.s5)));
      intel_sub_group_block_write2(cp + 6 * ldc, (uint2)(as_uint(v0.s6), as_uint(v1.s6)));
      intel_sub_group_block_write2(cp + 7 * ldc, (uint2)(as_uint(v0.s7), as_uint(v1.s7)));
    }
  }
}
#else
// the int8 sums of 8 rows (component r = row mt + r, row stride K) x 16 columns over one 64-value chunk: c[0] values
// 0..31, c[1] 32..63
inline void hd_sums(__global const char* a, int mt, int K, const uint8 lo, const uint8 hi, float8* c) {
#ifdef HD_XMX
  short ta[8], tb[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    __global const char* rp = a + (size_t)(mt + p) * K;
    ta[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
    tb[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
  }
  const short8 al = (short8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
  const short8 ah = (short8)(tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]);
  c[0] = convert_float8(tile_i8_r8(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(ah, as_int8(hi), (int8)(0)));
#else
  const uint l[8] = {lo.s0, lo.s1, lo.s2, lo.s3, lo.s4, lo.s5, lo.s6, lo.s7};
  const uint h[8] = {hi.s0, hi.s1, hi.s2, hi.s3, hi.s4, hi.s5, hi.s6, hi.s7};
  int s0[8], s1[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const uint aw = intel_sub_group_block_read((__global const uint*)(a + (size_t)(mt + p) * K));
    int x = 0, y = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      x += dot_4x8packed_ss_int(HX_BCAST(aw, w), l[w]);
      y += dot_4x8packed_ss_int(HX_BCAST(aw, w + 8), h[w]);
    }
    s0[p] = x, s1[p] = y;
  }
  c[0] = convert_float8((int8)(s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6], s0[7]));
  c[1] = convert_float8((int8)(s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7]));
#endif
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_down2(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq0, __global const float* restrict asc0,
                       __global const char* restrict aq1, __global const float* restrict asc1,
                       __global float* restrict C, int M, int K, int ldc) {
  const int g = get_group_id(0), m0 = get_global_id(1) * HD_TM, nsb = K / 256;
  __global const uint* wqp = wq + (size_t)g * nsb * (64 * SG);
  __global const uint* whp = wh + (size_t)g * nsb * (8 * SG);
  float8 r0[HD_T8], r1[HD_T8];
#pragma unroll
  for (int t = 0; t < HD_T8; ++t) r0[t] = r1[t] = (float8)(0.0f);
  for (int s = 0; s < nsb; ++s) {
    const uint8 h = intel_sub_group_block_read8(whp + s * 8 * SG);
    const float d8[8] = {as_float(h.s0), as_float(h.s1), as_float(h.s2), as_float(h.s3),
                         as_float(h.s4), as_float(h.s5), as_float(h.s6), as_float(h.s7)};
    float8 i0[HD_T8], i1[HD_T8];
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) i0[t] = i1[t] = (float8)(0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __global const uint* dp = wqp + (s * 4 + j) * 16 * SG;
      const uint8 lo = intel_sub_group_block_read8(dp), hi = intel_sub_group_block_read8(dp + 8 * SG);
      const float dlo = d8[2 * j], dhi = d8[2 * j + 1];
#pragma unroll
      for (int t = 0; t < HD_T8; ++t) {
        float8 c[2];
        hd_sums(aq0 + s * 256 + j * 64, m0 + 8 * t, K, lo, hi, c);
        i0[t] = fma((float8)(dlo), c[0], fma((float8)(dhi), c[1], i0[t]));
        hd_sums(aq1 + s * 256 + j * 64, m0 + 8 * t, K, lo, hi, c);
        i1[t] = fma((float8)(dlo), c[0], fma((float8)(dhi), c[1], i1[t]));
      }
    }
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) {
      r0[t] = fma(hx_scales(asc0 + (size_t)s * M + m0 + 8 * t), i0[t], r0[t]);
      r1[t] = fma(hx_scales(asc1 + (size_t)s * M + m0 + 8 * t), i1[t], r1[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < HD_T8; ++t) {
    const float8 v = r1[t] + r0[t];
    __global uint* cp = (__global uint*)(C + (size_t)(m0 + 8 * t) * ldc + g * SG);
    intel_sub_group_block_write(cp, as_uint(v.s0));
    intel_sub_group_block_write(cp + ldc, as_uint(v.s1));
    intel_sub_group_block_write(cp + 2 * ldc, as_uint(v.s2));
    intel_sub_group_block_write(cp + 3 * ldc, as_uint(v.s3));
    intel_sub_group_block_write(cp + 4 * ldc, as_uint(v.s4));
    intel_sub_group_block_write(cp + 5 * ldc, as_uint(v.s5));
    intel_sub_group_block_write(cp + 6 * ldc, as_uint(v.s6));
    intel_sub_group_block_write(cp + 7 * ldc, as_uint(v.s7));
  }
}
#endif
#endif
