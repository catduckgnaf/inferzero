// The XMX prompt GEMM for GPUs whose smallest sub-group is 8 lanes (Arrow Lake H, Arc 140T; zero/engine_setup.h
// gemm_kernel): cl_intel_subgroup_matrix_multiply_accumulate must be called from an 8-lane sub-group there, with an int8
// operand a (the extension's text; gemm.cl's 16-lane form is undefined on them, and its results differed on a 140T,
// issue #5). The same arithmetic as gemm.cl in the same order, so the results are its DP4a kernel's bit for bit; the
// start-time XMX check compares them.
// W8 and H8 layouts only: QTYPE 100..103, 110, 111. The native types stay on DP4a on these GPUs.
// A 16-column group is two sub-groups: half 0 owns columns 0-7 of the group, half 1 columns 8-15. The weight and output
// layouts stay gemm.cl's, one word of a column every 16 uints.
// -DX8W (ARC_X8_W=1): one sub-group takes both halves, so the activations of 8 tokens are loaded once for 16 columns
// (two DPAS each) instead of once per half; the sub-groups of the second halves exit at once. The same sums per
// column, bit for bit.
// -DX8_EMU (tests on a GPU without XMX, ARC_XMX_TRY=2): the DPAS as the DP4a dot products the extension's text gives.
// With -DDBG_NOBCAST (ARC_XMX_TRY=3) a wrong one, which the check must refuse.
// -DMOE_TILES (ARC_MOE_X8=1, 2026-11-23; zero/gemm/strategies/expert.h moe_gemm_kernel): gemm.cl's mixture-of-experts tile GEMM
// (decode_w8's experts stacked, moe_scan's slot tiles, the same arguments and launch shape) on 8-lane DPAS. A 16-slot
// tile: lane l holds slots l and l + 8 (rows past the tile repeat its last slot, as gemm.cl's lanes do); the activation
// rows read through each slot's row map, the per-32 activation scales per slot. The same integer sums and the same
// float steps in the same order as gemm.cl's DP4a tile kernel: its results bit for bit (xmx_check compares them).
// W8 layouts without mins (100, 101), -DACT32, TM 16, one column half per sub-group.
// the fused FFN's activation of the gate g: silu, or with -DFFN_GELU the exact gelu, as ops.cl's silu and gelu_erf
#ifdef FFN_GELU
#define FFN_ACT(g) (0.5f * (g) * (1.0f + erf((g) * 0.70710678118654752f)))
#else
#define FFN_ACT(g) ((g) / (1.0f + exp(-(g))))
#endif

#define SG 8
#define LS 16  // lanes in the layouts
#ifndef TM
#define TM 16
#endif
#if TM != 16 && TM != 32
#error "TM must be 16 or 32"
#endif
#define TMV (TM / SG)
#ifndef CG
#define CG 1
#endif
#ifdef X8W
#define NH 2  // column halves per sub-group
#else
#define NH 1
#endif
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))

#if QTYPE == 110 || QTYPE == 111
#define H8 1
#define SC32 1
#define HAS_MIN 0
#define HDR 1
#if QTYPE == 111
#define H8R 1
#endif
#ifdef ACT32
#error "H8 takes per-256 activation scales"
#endif
#elif QTYPE >= 100 && QTYPE <= 103
#define SC32 (QTYPE & 1)
#define HAS_MIN (QTYPE >= 102)
#define HDR 10
#elif QTYPE == 9 && defined(MOE_TILES)  // (gemm.cl's Q8_16: NVFP4 exact, 16 f32 scales a superblock; the tile only)
#define Q8_16 1
#define SC32 0
#define HAS_MIN 0
#define HDR 16
#else
#error "gemm_x8: W8 and H8 layouts only"
#endif
#define DPJ 16

#ifdef X8_EMU
#ifdef DBG_NOBCAST
#define X8A(x, w) (x)
#else
#define X8A(x, w) BCAST(x, w)
#endif
inline int x8_row(uint a, int8 b, int acc) {
  acc += dot_4x8packed_ss_int(X8A(a, 0), (uint)b.s0);
  acc += dot_4x8packed_ss_int(X8A(a, 1), (uint)b.s1);
  acc += dot_4x8packed_ss_int(X8A(a, 2), (uint)b.s2);
  acc += dot_4x8packed_ss_int(X8A(a, 3), (uint)b.s3);
  acc += dot_4x8packed_ss_int(X8A(a, 4), (uint)b.s4);
  acc += dot_4x8packed_ss_int(X8A(a, 5), (uint)b.s5);
  acc += dot_4x8packed_ss_int(X8A(a, 6), (uint)b.s6);
  acc += dot_4x8packed_ss_int(X8A(a, 7), (uint)b.s7);
  return acc;
}
inline int8 x8_mad(int8 a, int8 b, int8 c) {
  return (int8)(x8_row((uint)a.s0, b, c.s0), x8_row((uint)a.s1, b, c.s1), x8_row((uint)a.s2, b, c.s2), x8_row((uint)a.s3, b, c.s3),
                x8_row((uint)a.s4, b, c.s4), x8_row((uint)a.s5, b, c.s5), x8_row((uint)a.s6, b, c.s6), x8_row((uint)a.s7, b, c.s7));
}
#else
#define x8_mad(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (c))
#endif
// -DX8_DPASW (with MOE_TILES, ARC_MOE_DPASW=1, 2026-11-24, discrete 8-lane cards): the split DPAS on a fused EU pair, as
// gemm_xw8.cl's XS_DPASW. Sub-groups 2k and 2k + 1 of a work-group are the two halves (hg) of one 16-column group on the
// same tile: each reads half of the 8 token rows (hg 0 rows 0-3, hg 1 rows 4-7) and the hardware exchanges them. Every
// DPAS is reached by both. Checked at start against the DP4a tile kernel bit for bit; under X8_EMU the plain form
#if defined(X8_DPASW) && !defined(MOE_TILES)
#error "X8_DPASW: the MoE tile form only"
#endif
// -DX8_AHEAD (2026-12-19, bench/pp_kit_moe.h only): with MOE_TILES, not X8_DPASW, the next step's 8 rows (both 32-value
// halves) read before this step's DPAS, as gemm.cl -DTILE_AHEAD: the same values, the same results
#if defined(X8_AHEAD) && (!defined(MOE_TILES) || defined(X8_DPASW))
#error "X8_AHEAD: the MoE tile, not X8_DPASW"
#endif
#ifdef X8_AHEAD
#define X8_AROWS(sb, jj, mm)                                                                                       \
  _Pragma("unroll") for (int p = 0; p < 8; ++p) {                                                                  \
    __global const uint* rp = (__global const uint*)(aq + (size_t)BCAST(tokl[(mm) / SG], p) * K + (sb) * 256 +    \
                                                      (jj) * 64);                                                 \
    nal[p] = intel_sub_group_block_read(rp);                                                                       \
    nah[p] = intel_sub_group_block_read(rp + 8);                                                                   \
  }
#endif
#if defined(X8_DPASW) && !defined(X8_EMU)
#ifdef cl_intel_subgroup_split_matrix_multiply_accumulate
#pragma OPENCL EXTENSION cl_intel_subgroup_split_matrix_multiply_accumulate : enable
#else  // (the Arc 140T: the driver does not list it, ocloc 26.40 builds it for arl-h once declared, 2026-12-26)
int8 __attribute__((overloadable)) intel_sub_group_i8_i8_split_matrix_mad_k32(int4 a, int8 b, int8 acc);
#endif
#define X8_SPLIT 1
#define X8_AMAD(a, b, c) intel_sub_group_i8_i8_split_matrix_mad_k32((a), (b), (c))
#else
#define X8_AMAD(a, b, c) x8_mad((a), (b), (c))
#endif

// W8: as gemm.cl, one instruction each where a 32x32-bit multiply is emulated; the same products
#define MULS(x, sc) ((x) * (short)(sc))
#define MULMIN(b, mn) ((short)(b) * (short)(mn))
#define SBYTE(u, k) ((int)(char)(((u) >> (8 * (k))) & 0xFF))
#define UBYTE(u, k) ((int)(((u) >> (8 * (k))) & 0xFF))

#ifdef MOE_TILES
#if TM != 16 || HAS_MIN || !defined(ACT32) || defined(X8W) || defined(H8)
#error "gemm_x8 MOE_TILES: TM 16, -DACT32, W8 layouts 100 / 101, no X8W"
#endif
#if defined(MOE_SITU)  // (Inkling 2's up pass: gemm.cl's gemm_situ)
#if !defined(SITU_B) || !defined(SITU_LB)
#error "MOE_SITU needs -DSITU_B and -DSITU_LB"
#endif
#define X8_SITU_ARG , __global const float* esc_gu
inline float x8_situ(float g, float u) {
  const float a = SITU_B * tanh(g / SITU_B) * (1.0f / (1.0f + exp(-g)));
  return a * (SITU_LB > 0.0f ? SITU_LB * tanh(u / SITU_LB) : u);
}
#else
#define X8_SITU_ARG
#endif
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef MOE_TILES
__kernel void gemm_x8(__global const uint* restrict wq, __global const uint* restrict wh,
                      __global const char* restrict aq, __global const float* restrict asc,
                      __global const ushort* restrict absum, __global float* restrict C,
                      int M, int N, int K, int ldc, int accumulate, __global const int* restrict tiles,
                      __global const int* restrict tstart, int e0, int e1, __global const int* restrict rowmap,
                      int use_map, __global const float* restrict rowscale, int use_scale X8_SITU_ARG) {
  const int nsb = K / 256, s_begin = 0, s_end = nsb, lane = get_sub_group_local_id();
  const int gc = get_global_id(0) / LS, hg = ((int)get_local_id(0) / SG) & 1, t_end = tstart[e1];
#ifdef X8_SPLIT
  // (the tiles this work-group takes, through work_group_broadcast: a loop around the split DPAS bounded by the group's
  //  own id makes the compiler turn the fused pair off, require_disable_eufusion, and a sub-group then gets its own
  //  four rows twice; tools/kernel_isa.sh prints it)
  const int t0 = tstart[e0] + (int)get_global_id(1), ts = get_global_size(1);
  const int rounds = work_group_broadcast((max(t_end - t0, 0) + ts - 1) / ts, 0, 0);
  for (int rd = 0; rd < rounds; ++rd) {
  const int t = t0 + rd * ts;
#else
  for (int t = tstart[e0] + get_global_id(1); t < t_end; t += get_global_size(1)) {
#endif
  const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
  const int g = (e - e0) * (N / LS) + gc;  // (column group in the stacked decoded experts)
  int rl[TMV], tokl[TMV];  // (slots lane and lane + 8)
#pragma unroll
  for (int v = 0; v < TMV; ++v) {
    rl[v] = r0 + min(lane + SG * v, nr - 1);
    tokl[v] = use_map ? rowmap[rl[v]] : rl[v];
  }
#else
__kernel void gemm_x8(__global const uint* restrict wq, __global const uint* restrict wh,
                      __global const char* restrict aq, __global const float* restrict asc,
                      __global const ushort* restrict absum, __global float* restrict C,
                      int M, int N, int K, int ldc, int c_off, int accumulate, int rgroup, int s_begin, int s_end) {
  // the work-groups of gemm.cl: (16 * CG) x WGY lanes, grid (N * rows, WGY)
  const int NC = N / (LS * CG), rows = M / (TM * (int)get_local_size(1));
  const int w = get_group_id(0), grp = w / (rgroup * NC), rem = w % (rgroup * NC);
  const int rin = min(rgroup, rows - grp * rgroup);
  const int g = (rem / rin) * CG + (int)get_local_id(0) / LS, row = grp * rgroup + rem % rin;
  const int hg = ((int)get_local_id(0) / SG) & 1;  // (which half of the group's columns)
#ifdef X8W
  if (hg) return;  // (the first half's sub-group takes both)
#endif
  const int m0 = (row * (int)get_local_size(1) + (int)get_local_id(1)) * TM;
  const int nsb = K / 256;
#endif

  // column half h of this sub-group: its weights at + h * SG (one word of a column every 16 uints)
  __global const uint* wqp = wq + (size_t)g * nsb * (4 * DPJ * LS) + hg * SG;
  __global const uint* whp = wh + (size_t)g * nsb * (HDR * LS) + hg * SG;
#ifndef MOE_TILES
  __global const char* ap = aq + (size_t)m0 * K;
#endif

  float res[NH][TM];
#pragma unroll
  for (int h = 0; h < NH; ++h)
#pragma unroll
    for (int m = 0; m < TM; ++m) res[h][m] = 0.0f;
#ifdef H8R
  int8 xacc[NH][TM / 8];
#pragma unroll
  for (int h = 0; h < NH; ++h)
#pragma unroll
    for (int v = 0; v < TM / 8; ++v) xacc[h][v] = (int8)(0);
#endif

#ifdef X8_AHEAD
  uint nal[8], nah[8];  // (the next step's rows)
  X8_AROWS(s_begin, 0, 0)
#endif
  for (int s = s_begin; s < s_end; ++s) {
#if defined(H8R)
    // (one scale per column, read after the loop)
#elif defined(H8)
    float d[NH];
#pragma unroll
    for (int h = 0; h < NH; ++h) d[h] = as_float(intel_sub_group_block_read(whp + s * HDR * LS + h * SG));
#elif defined(Q8_16)
    float d16[NH][16];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int q = 0; q < 16; ++q)
        d16[h][q] = as_float(intel_sub_group_block_read(whp + s * HDR * LS + h * SG + q * LS));
#else
    float d[NH], dmin[NH];
    uint hsc[NH][4];
#if HAS_MIN
    uint hmn[NH][4];
#endif
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      __global const uint* hp = whp + s * HDR * LS + h * SG;
      d[h] = as_float(intel_sub_group_block_read(hp));
      dmin[h] = as_float(intel_sub_group_block_read(hp + LS));
#pragma unroll
      for (int q = 0; q < 4; ++q) hsc[h][q] = intel_sub_group_block_read(hp + (2 + q) * LS);
#if HAS_MIN
#pragma unroll
      for (int q = 0; q < 4; ++q) hmn[h][q] = intel_sub_group_block_read(hp + (6 + q) * LS);
#endif
    }
#endif

#if defined(ACT32) && !defined(Q8_16)
    float tq[NH][TM];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int m = 0; m < TM; ++m) tq[h][m] = 0.0f;
#if HAS_MIN
    float tmn[NH][TM];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int m = 0; m < TM; ++m) tmn[h][m] = 0.0f;
#endif
#elif !defined(H8R) && !defined(Q8_16)
    int isum[NH][TM];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int m = 0; m < TM; ++m) isum[h][m] = 0;
#endif

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // values 0..31 and 32..63 of this column's 64, a word of 4 each (per half)
      int8 lo[NH], hi[NH];
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        __global const uint* dp = wqp + (s * 4 + j) * DPJ * LS + h * SG;
        lo[h] = (int8)(intel_sub_group_block_read(dp), intel_sub_group_block_read(dp + LS), intel_sub_group_block_read(dp + 2 * LS),
                       intel_sub_group_block_read(dp + 3 * LS), intel_sub_group_block_read(dp + 4 * LS), intel_sub_group_block_read(dp + 5 * LS),
                       intel_sub_group_block_read(dp + 6 * LS), intel_sub_group_block_read(dp + 7 * LS));
        hi[h] = (int8)(intel_sub_group_block_read(dp + 8 * LS), intel_sub_group_block_read(dp + 9 * LS), intel_sub_group_block_read(dp + 10 * LS),
                       intel_sub_group_block_read(dp + 11 * LS), intel_sub_group_block_read(dp + 12 * LS), intel_sub_group_block_read(dp + 13 * LS),
                       intel_sub_group_block_read(dp + 14 * LS), intel_sub_group_block_read(dp + 15 * LS));
      }
#ifdef ACT32
      float avl[TMV], avh[TMV];
#pragma unroll
      for (int v = 0; v < TMV; ++v) {
#ifdef MOE_TILES
        avl[v] = asc[((size_t)s * 8 + 2 * j) * M + tokl[v]];
        avh[v] = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl[v]];
#else
        avl[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j) * M + m0 + SG * v)));
        avh[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j + 1) * M + m0 + SG * v)));
#endif
      }
#if HAS_MIN
      int b0[TMV], b1[TMV], b2[TMV], b3[TMV];
#pragma unroll
      for (int v = 0; v < TMV; ++v) {
        b0[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 0) * M + m0 + SG * v);
        b1[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 1) * M + m0 + SG * v);
        b2[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 2) * M + m0 + SG * v);
        b3[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 3) * M + m0 + SG * v);
      }
#endif
#endif
#pragma unroll
      for (int mg = 0; mg < TM; mg += 8) {
        // this chunk's values 0..31 and 32..63 of 8 tokens: a lane's word is 4 values of a row (loaded once for NH halves)
#ifdef MOE_TILES
#define X8_ROW(p, o) intel_sub_group_block_read((__global const uint*)(aq + (size_t)BCAST(tokl[mg / SG], (p)) * K + s * 256 + j * 64 + (o)))
#else
#define X8_ROW(p, o) intel_sub_group_block_read((__global const uint*)(ap + (size_t)(mg + (p)) * K + s * 256 + j * 64 + (o)))
#endif
#ifdef X8_SPLIT  // (this sub-group's half of the 8 token rows)
        const int4 al = (int4)(X8_ROW(hg * 4, 0), X8_ROW(hg * 4 + 1, 0), X8_ROW(hg * 4 + 2, 0), X8_ROW(hg * 4 + 3, 0));
        const int4 ah = (int4)(X8_ROW(hg * 4, 32), X8_ROW(hg * 4 + 1, 32), X8_ROW(hg * 4 + 2, 32), X8_ROW(hg * 4 + 3, 32));
#elif defined(X8_AHEAD)
        const int8 al = as_int8((uint8)(nal[0], nal[1], nal[2], nal[3], nal[4], nal[5], nal[6], nal[7]));
        const int8 ah = as_int8((uint8)(nah[0], nah[1], nah[2], nah[3], nah[4], nah[5], nah[6], nah[7]));
        {  // (the next step: the other slot half, else the next chunk, else the next superblock's first)
          const bool nh = mg + 8 < TM, nc = j < 3;
          X8_AROWS(nh || nc ? s : min(s + 1, s_end - 1), nh ? j : nc ? j + 1 : 0, nh ? mg + 8 : 0)
        }
#else
        const int8 al = (int8)(X8_ROW(0, 0), X8_ROW(1, 0), X8_ROW(2, 0), X8_ROW(3, 0), X8_ROW(4, 0), X8_ROW(5, 0), X8_ROW(6, 0), X8_ROW(7, 0));
        const int8 ah = (int8)(X8_ROW(0, 32), X8_ROW(1, 32), X8_ROW(2, 32), X8_ROW(3, 32), X8_ROW(4, 32), X8_ROW(5, 32), X8_ROW(6, 32), X8_ROW(7, 32));
#endif
#pragma unroll
        for (int h = 0; h < NH; ++h) {
#ifdef H8R
          xacc[h][mg / 8] = x8_mad(ah, hi[h], x8_mad(al, lo[h], xacc[h][mg / 8]));
#else
#if !defined(H8) && !defined(Q8_16)
          const int sc0 = SBYTE(hsc[h][j], 0), sc1 = SBYTE(hsc[h][j], 1), sc2 = SBYTE(hsc[h][j], 2), sc3 = SBYTE(hsc[h][j], 3);
#if HAS_MIN
          const int mn0 = UBYTE(hmn[h][j], 0), mn1 = UBYTE(hmn[h][j], 1), mn2 = UBYTE(hmn[h][j], 2), mn3 = UBYTE(hmn[h][j], 3);
#endif
#endif
          int c0[8], c1[8];
#if SC32
          {
            const int8 r0 = X8_AMAD(al, lo[h], (int8)(0)), r1 = X8_AMAD(ah, hi[h], (int8)(0));
            vstore8(r0, 0, c0);
            vstore8(r1, 0, c1);
          }
#else
          int c2[8], c3[8];
          {
            // (per-16 scales: each half of a 32-block alone, the other half's weights zero)
            const int8 r0 = X8_AMAD(al, (int8)(lo[h].s0, lo[h].s1, lo[h].s2, lo[h].s3, 0, 0, 0, 0), (int8)(0));
            const int8 r1 = X8_AMAD(al, (int8)(0, 0, 0, 0, lo[h].s4, lo[h].s5, lo[h].s6, lo[h].s7), (int8)(0));
            const int8 r2 = X8_AMAD(ah, (int8)(hi[h].s0, hi[h].s1, hi[h].s2, hi[h].s3, 0, 0, 0, 0), (int8)(0));
            const int8 r3 = X8_AMAD(ah, (int8)(0, 0, 0, 0, hi[h].s4, hi[h].s5, hi[h].s6, hi[h].s7), (int8)(0));
            vstore8(r0, 0, c0);
            vstore8(r1, 0, c1);
            vstore8(r2, 0, c2);
            vstore8(r3, 0, c3);
          }
#endif
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const int m = mg + p;
#ifdef Q8_16  // (gemm.cl's Q8_16 step, the same terms in the same order)
            const float sl = BCAST(avl[m / SG], m % SG), sh = BCAST(avh[m / SG], m % SG);
            res[h][m] = fma(sl * d16[h][4 * j], (float)c0[p], fma(sl * d16[h][4 * j + 1], (float)c1[p],
                        fma(sh * d16[h][4 * j + 2], (float)c2[p],
                            fma(sh * d16[h][4 * j + 3], (float)c3[p], res[h][m]))));
#else
#if defined(H8)
            const int plo = c0[p], phi = c1[p];
#elif SC32
            const int plo = MULS(c0[p], sc0), phi = MULS(c1[p], sc2);
#else
            const int plo = MULS(c0[p], sc0) + MULS(c1[p], sc1), phi = MULS(c2[p], sc2) + MULS(c3[p], sc3);
#endif
#ifdef ACT32
            tq[h][m] = fma(BCAST(avl[m / SG], m % SG), (float)plo, fma(BCAST(avh[m / SG], m % SG), (float)phi, tq[h][m]));
#if HAS_MIN
            const int mlo = MULMIN(BCAST(b0[m / SG], m % SG), mn0) + MULMIN(BCAST(b1[m / SG], m % SG), mn1);
            const int mhi = MULMIN(BCAST(b2[m / SG], m % SG), mn2) + MULMIN(BCAST(b3[m / SG], m % SG), mn3);
            tmn[h][m] = fma(BCAST(avl[m / SG], m % SG), (float)mlo, fma(BCAST(avh[m / SG], m % SG), (float)mhi, tmn[h][m]));
#endif
#else
            isum[h][m] += plo + phi;
#endif
#endif  // Q8_16
          }
#endif  // H8R
        }
      }
    }

#if defined(Q8_16)
    // (every sum already times its scales)
#elif defined(ACT32)
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int m = 0; m < TM; ++m) {
#if HAS_MIN
        res[h][m] = fma(d[h], tq[h][m], fma(-dmin[h], tmn[h][m], res[h][m]));
#else
        res[h][m] = fma(d[h], tq[h][m], res[h][m]);
#endif
      }
#elif !defined(H8R)
    // ---- superblock epilogue: activation scale (and the min term)
    float av[TMV];
#pragma unroll
    for (int v = 0; v < TMV; ++v) av[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + (size_t)s * M + m0 + SG * v)));
#if HAS_MIN
    int bs[16][TMV];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
      for (int v = 0; v < TMV; ++v) bs[b][v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + b) * M + m0 + SG * v);
#endif
#pragma unroll
    for (int h = 0; h < NH; ++h) {
#if HAS_MIN
      int mnv[16];
#pragma unroll
      for (int b = 0; b < 16; ++b) mnv[b] = UBYTE(hmn[h][b / 4], b & 3);
#endif
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        const float a_s = BCAST(av[m / SG], m % SG);
        res[h][m] = fma(a_s * d[h], (float)isum[h][m], res[h][m]);
#if HAS_MIN
        int msum = 0;
#pragma unroll
        for (int b = 0; b < 16; ++b) msum += mnv[b] * BCAST(bs[b][m / SG], m % SG);
        res[h][m] = fma(-a_s * dmin[h], (float)msum, res[h][m]);
#endif
      }
    }
#endif
  }

#ifdef H8R
  // ---- the one epilogue: the column's scale x each token's
  float av[TMV];
#pragma unroll
  for (int v = 0; v < TMV; ++v)
    av[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + m0 + SG * v)));
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const float dcol = as_float(intel_sub_group_block_read(wh + (size_t)g * LS + hg * SG + h * SG));
    int isum[TM];
#pragma unroll
    for (int v = 0; v < TM / 8; ++v) vstore8(xacc[h][v], 0, isum + 8 * v);
#pragma unroll
    for (int m = 0; m < TM; ++m) res[h][m] = BCAST(av[m / SG], m % SG) * dcol * (float)isum[m];
  }
#endif

#ifdef MOE_TILES
  float rsc[TMV];
#pragma unroll
  for (int v = 0; v < TMV; ++v) rsc[v] = use_scale ? rowscale[rl[v]] : 1.0f;
#pragma unroll
  for (int h = 0; h < NH; ++h)
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m >= nr) break;
      __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * ldc + (size_t)gc * LS + hg * SG);
      float v = res[h][m] * BCAST(rsc[m / SG], m % SG);
      if (accumulate == 1) {
        v += as_float(intel_sub_group_block_read(cp));
      } else if (accumulate == 2) {
        const float gt = as_float(intel_sub_group_block_read(cp));
#ifdef MOE_SITU  // (Inkling 2: the gate-up scale on both, then situ)
        const float es = esc_gu[e];
        v = x8_situ(gt * es, v * es);
#else
        v *= FFN_ACT(gt);
#endif
      }
      intel_sub_group_block_write(cp, as_uint(v));
    }
  }  // (the tiles)
#else
#pragma unroll
  for (int h = 0; h < NH; ++h)
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      __global uint* cp = (__global uint*)(C + c_off + (size_t)(m0 + m) * ldc + (size_t)g * LS + hg * SG + h * SG);
      float v = res[h][m];
      if (accumulate == 1) {
        v += as_float(intel_sub_group_block_read(cp));
      } else if (accumulate == 2) {  // fused SwiGLU: C holds the gate projection, v the up projection
        const float gt = as_float(intel_sub_group_block_read(cp));
        v *= FFN_ACT(gt);
      }
      intel_sub_group_block_write(cp, as_uint(v));
    }
#endif
}
