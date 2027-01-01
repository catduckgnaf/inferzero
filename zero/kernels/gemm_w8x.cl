// The W8 prompt GEMM on 8-lane XMX in wide tiles (Alchemist; zero/gemm/strategies/tile.h, ARC_GEMM_W8X, 2026-12-25):
// C[M][ldc] (+)= A * W^T at column offset c_off, for decode_w8's layouts (QTYPE 100..103: int8 weights with an int8
// scale for each 16 or 32 values, one f32 scale a superblock of 256, with or without mins; QTYPE 8, Q8_0's form: an f32
// scale for every 32 values) and int8 activations with a scale for every 256 values, or for every 32 (-DACT32).
//
// gemm_x8.cl does the same product in tiles of 16 tokens x 8 columns: each weight word of 8 columns a load of its own
// (16 for 64 values), each activation row read again for every 8 columns, in two loads. ~13 loads and ~110
// instructions a DPAS: an A770 runs it slower than DP4a (4.6 against 2.7 ms for 512 x 17,408 x 5,120). Here, with the
// loads of gemm_xw8.cl and moe_xw8.cl:
//   - a sub-group holds W8X_TM tokens x W8X_NC groups of 16 columns, so a row's load serves 16 * W8X_NC columns and a
//     column's W8X_TM tokens;
//   - a column group's 32 values in 2 block reads of 8 words: lane l gets word w of column l in component 2k and of
//     column 8 + l in 2k + 1, as the layout interleaves them;
//   - a token row's 64 bytes of a chunk in one block read of 2 words.
// The arithmetic is gemm.cl's in its order, so its DP4a results bit for bit (checked at start, w8x_same in
// zero/gemm/strategies/w8_wide.h): integer sums, each DPAS's times its int8 scale, over a superblock; then one float
// step a superblock (or, -DACT32, one for each 32 values and one a superblock).
// -DW8X_DPASW: the split DPAS on a fused EU pair, as gemm_xw8.cl's XS_DPASW: sub-groups 2k and 2k + 1 of a work-group
// (the same tokens, other columns) each read half of the token rows and the hardware exchanges the halves. Every DPAS
// is reached by both. Emulated (-DTILE_EMU), the whole rows are read.
// Grid: (8 * N / (16 * W8X_NC) * rows, WGY), local (8 * W8X_WGX, WGY), rows = M / (W8X_TM * WGY); the row-group sweep
// of gemm.cl. The host keeps N / (16 * W8X_NC) a multiple of W8X_WGX. gemm/tile.h.cl is put in front.
#define SG 8
#define LS 16  // lanes of the weight layout (gemm.cl's)
#ifndef W8X_TM
#define W8X_TM 16
#endif
#if W8X_TM != 16 && W8X_TM != 32
#error "W8X_TM must be 16 or 32"
#endif
#ifndef W8X_NC
#define W8X_NC 2
#endif
#if W8X_NC != 1 && W8X_NC != 2
#error "W8X_NC must be 1 or 2"
#endif
#ifndef W8X_WGX
#define W8X_WGX 2
#endif
#if QTYPE == 8
#define F32S 1
#define SC32 1
#define HAS_MIN 0
#define HDR 8
#elif QTYPE >= 100 && QTYPE <= 103
#define F32S 0
#define SC32 (QTYPE & 1)
#define HAS_MIN (QTYPE >= 102)
#define HDR 10
#else
#error "gemm_w8x: the layouts 100..103 and 8 only"
#endif
#if defined(W8X_DPASW) && W8X_WGX % 2
#error "W8X_DPASW: an even W8X_WGX"
#endif
#define TG (W8X_TM / 8)   // DPAS row groups of 8 tokens
#define NH (2 * W8X_NC)   // DPAS column blocks of 8
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))
// (byte k of a word: taken as a byte, so that a sum times a scale stays one 32 x 16 bit multiply. Shifted out of the
//  word, ocloc 26.40 made it a 32 x 32 one, mul + mach: 458 instructions a chunk against 390)
#define SBYTE(u, k) ((short)as_char4(u).s##k)
#define UBYTE(u, k) ((short)as_uchar4(u).s##k)
// the fused FFN's activation of the gate g: silu, or with -DFFN_GELU the exact gelu, as ops.cl's silu and gelu_erf
#ifdef FFN_GELU
#define FFN_ACT(g) (0.5f * (g) * (1.0f + erf((g) * 0.70710678118654752f)))
#else
#define FFN_ACT(g) ((g) / (1.0f + exp(-(g))))
#endif
#define EACH8(OP) OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7)

#if defined(W8X_DPASW) && !defined(TILE_EMU)
#ifdef cl_intel_subgroup_split_matrix_multiply_accumulate
#pragma OPENCL EXTENSION cl_intel_subgroup_split_matrix_multiply_accumulate : enable
#else  // (the Arc 140T / 130T: the driver does not list it, ocloc 26.40 builds it for arl-h once declared)
int8 __attribute__((overloadable)) intel_sub_group_i8_i8_split_matrix_mad_k32(int4 a, int8 b, int8 acc);
#endif
#define W8X_ROWS 4
typedef int4 w8x_a;
#define W8X_MAD(a, b) intel_sub_group_i8_i8_split_matrix_mad_k32((a), (b), (int8)(0))
#else
#define W8X_ROWS 8
typedef int8 w8x_a;
#define W8X_MAD(a, b) tile_i8_sg8((a), (b), (int8)(0))
#endif

#if W8X_NC == 1
#define W8X_T uint2
#define W8X_CRD(p) intel_sub_group_block_read2(p)
#define W8X_CWR(p, v) intel_sub_group_block_write2((p), (v))
#else
#define W8X_T uint4
#define W8X_CRD(p) intel_sub_group_block_read4(p)
#define W8X_CWR(p, v) intel_sub_group_block_write4((p), (v))
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gemm_w8x(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq, __global const float* restrict asc,
                       __global const ushort* restrict absum, __global float* restrict C,
                       int M, int N, int K, int ldc, int c_off, int accumulate, int rgroup, int s_begin, int s_end) {
  const int sx = (int)get_local_id(0) / SG, wgy = (int)get_local_size(1);
  const int NB = N / (LS * W8X_NC * W8X_WGX), rows = M / (W8X_TM * wgy);
  const int w = get_group_id(0), grp = w / (rgroup * NB), rem = w % (rgroup * NB);
  const int rin = min(rgroup, rows - grp * rgroup);
  const int cb = rem / rin, row = grp * rgroup + rem % rin;
  const int m0 = (row * wgy + (int)get_local_id(1)) * W8X_TM, g0 = (cb * W8X_WGX + sx) * W8X_NC, nsb = K / 256;
  __global const uint* wqp = wq + (size_t)g0 * nsb * (4 * 16 * LS);
  __global const uint* whp = wh + (size_t)g0 * nsb * (HDR * LS);
  __global const char* ap = aq + (size_t)m0 * K;

  float8 res[TG][NH];  // (component = the row group's token, lane = column)
#pragma unroll
  for (int t = 0; t < TG; ++t)
#pragma unroll
    for (int h = 0; h < NH; ++h) res[t][h] = (float8)(0.0f);

  for (int s = s_begin; s < s_end; ++s) {
#if !(F32S && defined(ACT32))  // (those two scales are multiplied for each 32 values: no sum of a superblock)
#if F32S || defined(ACT32)
    float8 sum[TG][NH];
#if HAS_MIN
    float8 smn[TG][NH];
#endif
#else
    int8 sum[TG][NH];
#endif
#pragma unroll
    for (int t = 0; t < TG; ++t)
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        sum[t][h] = 0;
#if HAS_MIN && defined(ACT32)
        smn[t][h] = 0;
#endif
      }
#endif

    // (the chunks not unrolled: one chunk's operands live at a time)
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
#if !F32S
      // this chunk's int8 scales (and mins): a word a column, a byte for every 16 values; per 32, bytes 0 and 2
      uint hsc[NH];
#pragma unroll
      for (int c = 0; c < W8X_NC; ++c) {
        const uint2 x = intel_sub_group_block_read2(whp + ((size_t)c * nsb + s) * HDR * LS + (2 + j) * LS);
        hsc[2 * c] = x.s0, hsc[2 * c + 1] = x.s1;
      }
#endif
#if HAS_MIN && defined(ACT32)
      uint hmn[NH];
#pragma unroll
      for (int c = 0; c < W8X_NC; ++c) {
        const uint2 x = intel_sub_group_block_read2(whp + ((size_t)c * nsb + s) * HDR * LS + (6 + j) * LS);
        hmn[2 * c] = x.s0, hmn[2 * c + 1] = x.s1;
      }
#endif
      // the tokens' values 0..31 (al) and 32..63 (ah): component r = a row's word, lane l = its values 4l .. 4l + 3
      w8x_a al[TG], ah[TG];
#pragma unroll
      for (int t = 0; t < TG; ++t) {
        uint2 r[W8X_ROWS];
#pragma unroll
        for (int p = 0; p < W8X_ROWS; ++p) {
#if W8X_ROWS == 4  // (the even sub-group rows 0-3, the odd one rows 4-7)
          const int q = 8 * t + (sx & 1) * 4 + p;
#else
          const int q = 8 * t + p;
#endif
          r[p] = intel_sub_group_block_read2((__global const uint*)(ap + (size_t)q * K + s * 256 + j * 64));
        }
#if W8X_ROWS == 4
        al[t] = as_int4((uint4)(r[0].s0, r[1].s0, r[2].s0, r[3].s0));
        ah[t] = as_int4((uint4)(r[0].s1, r[1].s1, r[2].s1, r[3].s1));
#else
        al[t] = as_int8((uint8)(r[0].s0, r[1].s0, r[2].s0, r[3].s0, r[4].s0, r[5].s0, r[6].s0, r[7].s0));
        ah[t] = as_int8((uint8)(r[0].s1, r[1].s1, r[2].s1, r[3].s1, r[4].s1, r[5].s1, r[6].s1, r[7].s1));
#endif
      }
#pragma unroll
      for (int f = 1; f >= 0; --f) {  // (the chunk's values 32..63, then 0..31: gemm.cl's order of its f32 sums)
#ifdef ACT32
        float av[TG];
#pragma unroll
        for (int t = 0; t < TG; ++t)
          av[t] = as_float(intel_sub_group_block_read(
              (__global const uint*)(asc + ((size_t)s * 8 + 2 * j + f) * M + m0 + 8 * t)));
#endif
#if HAS_MIN && defined(ACT32)
        // (the activations' sums of 16 values, for the min term)
        short b0[TG], b1[TG];
#pragma unroll
        for (int t = 0; t < TG; ++t) {
          const size_t at = ((size_t)s * 16 + 4 * j + 2 * f) * M + m0 + 8 * t;
          b0[t] = as_short(intel_sub_group_block_read_us(absum + at));
          b1[t] = as_short(intel_sub_group_block_read_us(absum + at + M));
        }
#endif
#pragma unroll
        for (int c = 0; c < W8X_NC; ++c) {
          __global const uint* dp = wqp + ((size_t)c * nsb * 4 + s * 4 + j) * (16 * LS) + f * 128;
          const uint8 q0 = intel_sub_group_block_read8(dp), q1 = intel_sub_group_block_read8(dp + 64);
#if F32S
          const uint2 ds = intel_sub_group_block_read2(whp + (((size_t)c * nsb + s) * HDR + 2 * j + f) * LS);
#endif
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * c + hh;
            const int8 b = hh ? as_int8((uint8)(q0.s1, q0.s3, q0.s5, q0.s7, q1.s1, q1.s3, q1.s5, q1.s7))
                              : as_int8((uint8)(q0.s0, q0.s2, q0.s4, q0.s6, q1.s0, q1.s2, q1.s4, q1.s6));
#if F32S
            const float d32 = as_float(hh ? ds.s1 : ds.s0);
#else
            const short sc0 = f ? SBYTE(hsc[h], 2) : SBYTE(hsc[h], 0);
#endif
#if !SC32
            const short sc1 = f ? SBYTE(hsc[h], 3) : SBYTE(hsc[h], 1);
#endif
#if HAS_MIN && defined(ACT32)
            const short mn0 = f ? UBYTE(hmn[h], 2) : UBYTE(hmn[h], 0), mn1 = f ? UBYTE(hmn[h], 3) : UBYTE(hmn[h], 1);
#endif
#pragma unroll
            for (int t = 0; t < TG; ++t) {
              const w8x_a a = f ? ah[t] : al[t];
#if SC32
              const int8 x0 = W8X_MAD(a, b);
#define W8X_P(p) (x0.s##p * sc0)
#else
              // (a scale for every 16 values: each half of the 32 alone, the other half's weights zero)
              const int8 x0 = W8X_MAD(a, (int8)(b.s0, b.s1, b.s2, b.s3, 0, 0, 0, 0));
              const int8 x1 = W8X_MAD(a, (int8)(0, 0, 0, 0, b.s4, b.s5, b.s6, b.s7));
#define W8X_P(p) (x0.s##p * sc0 + x1.s##p * sc1)
#endif
#if F32S && defined(ACT32)
#define W8X_ADD(p) res[t][h].s##p = fma(BCAST(av[t], p) * d32, (float)x0.s##p, res[t][h].s##p);
#elif F32S
#define W8X_ADD(p) sum[t][h].s##p = fma(d32, (float)x0.s##p, sum[t][h].s##p);
#elif defined(ACT32)
#define W8X_ADD(p) sum[t][h].s##p = fma(BCAST(av[t], p), (float)W8X_P(p), sum[t][h].s##p);
#else
#define W8X_ADD(p) sum[t][h].s##p += W8X_P(p);
#endif
              EACH8(W8X_ADD)
#if HAS_MIN && defined(ACT32)
#define W8X_MIN(p) \
  smn[t][h].s##p = fma(BCAST(av[t], p), (float)(BCAST(b0[t], p) * mn0 + BCAST(b1[t], p) * mn1), smn[t][h].s##p);
              EACH8(W8X_MIN)
#endif
            }
          }
        }
      }
    }

    // ---- the superblock's float step
#ifndef ACT32
    float av[TG];
#pragma unroll
    for (int t = 0; t < TG; ++t)
      av[t] = as_float(intel_sub_group_block_read((__global const uint*)(asc + (size_t)s * M + m0 + 8 * t)));
#if HAS_MIN
    // the min term, the sum over the superblock's 16 blocks of (the activations' 16-value sum) x (the column's min), on
    // DPAS too: an activation sum x (16 bits) as 64 * (x >> 6) + (x & 63), so lanes 0-3 hold the 16 low parts of a
    // token's sums and lanes 4-7 the 16 high ones (-32 .. 31), a byte each; the mins as they are in the header
    int8 ab[TG];
    {
      const int lane = (int)get_sub_group_local_id();
      const uint sh = lane < 4 ? 0 : 6, mk = lane < 4 ? 0x003F003Fu : 0x00FF00FFu;
#pragma unroll
      for (int t = 0; t < TG; ++t) {
        // (block 4 * (lane & 3) + i of the superblock: 8 tokens' sums, two a word)
        __global const ushort* sp = absum + ((size_t)s * 16 + 4 * (lane & 3)) * M + m0 + 8 * t;
        uint4 y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = (*(__global const uint4*)(sp + (size_t)i * M) >> sh) & mk;
        const uint4 u = y[0] | (y[1] << 8), v = y[2] | (y[3] << 8);
        const uint4 e = (u & 0xFFFFu) | (v << 16), o = (u >> 16) | (v & 0xFFFF0000u);  // (even and odd tokens)
        ab[t] = as_int8((uint8)(e.s0, o.s0, e.s1, o.s1, e.s2, o.s2, e.s3, o.s3));
      }
    }
#endif
#endif
#if F32S && !defined(ACT32)
#pragma unroll
    for (int t = 0; t < TG; ++t)
#pragma unroll
      for (int h = 0; h < NH; ++h) {
#define W8X_SB(p) res[t][h].s##p = fma(BCAST(av[t], p), sum[t][h].s##p, res[t][h].s##p);
        EACH8(W8X_SB)
      }
#elif !F32S
#pragma unroll
    for (int c = 0; c < W8X_NC; ++c) {
      const uint4 x = intel_sub_group_block_read4(whp + ((size_t)c * nsb + s) * HDR * LS);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int h = 2 * c + hh;
        const float d = as_float(hh ? x.s1 : x.s0);
#if HAS_MIN
        const float dmin = as_float(hh ? x.s3 : x.s2);
#ifndef ACT32
        uint4 mb;
#pragma unroll
        for (int q = 0; q < 4; ++q)
          ((uint*)&mb)[q] =
              intel_sub_group_block_read(whp + ((size_t)c * nsb + s) * HDR * LS + (6 + q) * LS + hh * SG);
        const uint8 mlo = (uint8)(mb, (uint4)(0)), mhi = (uint8)((uint4)(0), mb);
#endif
#endif
#pragma unroll
        for (int t = 0; t < TG; ++t) {
#if HAS_MIN && !defined(ACT32)
          const int8 smn = tile_i8u8_sg8(ab[t], mlo, (int8)(0)) + (tile_i8u8_sg8(ab[t], mhi, (int8)(0)) << 6);
#endif
#if defined(ACT32) && HAS_MIN
#define W8X_SB(p) res[t][h].s##p = fma(d, sum[t][h].s##p, fma(-dmin, smn[t][h].s##p, res[t][h].s##p));
#elif defined(ACT32)
#define W8X_SB(p) res[t][h].s##p = fma(d, sum[t][h].s##p, res[t][h].s##p);
#elif HAS_MIN
#define W8X_SB(p)                                                                                           \
  res[t][h].s##p = fma(BCAST(av[t], p) * d, (float)sum[t][h].s##p, res[t][h].s##p);                         \
  res[t][h].s##p = fma(-BCAST(av[t], p) * dmin, (float)smn.s##p, res[t][h].s##p);
#else
#define W8X_SB(p) res[t][h].s##p = fma(BCAST(av[t], p) * d, (float)sum[t][h].s##p, res[t][h].s##p);
#endif
          EACH8(W8X_SB)
        }
      }
    }
#endif
  }

  // ---- C: a row at a time, its columns in one block message
#pragma unroll
  for (int t = 0; t < TG; ++t)
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      __global uint* cp = (__global uint*)(C + c_off + (size_t)(m0 + 8 * t + p) * ldc + (size_t)g0 * LS);
      W8X_T o;
      uint* ow = (uint*)&o;
      if (accumulate) o = W8X_CRD(cp);
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        float v = ((float*)&res[t][h])[p];
        if (accumulate == 1) {
          v += as_float(ow[h]);
        } else if (accumulate == 2) {  // fused FFN: C holds the gate projection, v the up projection
          const float gt = as_float(ow[h]);
          v *= FFN_ACT(gt);
        }
        ow[h] = as_uint(v);
      }
      W8X_CWR(cp, o);
    }
}
