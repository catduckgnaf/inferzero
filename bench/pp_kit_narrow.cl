// The 16-lane XMX expert tile with narrow weights and with its scales out of the loop (bench/pp_kit_narrow.h; not used
// by the engine; queue_catduckgnaf.md item 1b). The tile list, slots and outputs are gemm.cl's -DMOE_TILES.
// -DWB=8 / 4 / 2: bits a stored weight, in the DPAS's own order: a column's 32 values are WB consecutive words of its
//   lane, so a chunk of 64 values is 2 * WB block-read words and nothing is unpacked.
// -DWB=6: the IQ2 codebooks' values +-8, +-25, +-43 exactly, as 2 w = 17 q + r: q = +-1, +-3, +-5 in 4 bits, r = +-1 in
//   2 bits. Two DPAS where the others take one; a chunk is q's 8 words, then r's 4. Not with -DONE.
// -DONE: one weight scale a column and one activation scale a token: the sums stay in the DPAS accumulators over all of
//   K. Without it: a scale per 32 values on both sides, gemm.cl's layout 101 with TILE_RD64 and TILE_FSC, the same
//   float steps in the same order.
// -DNC=1 / 2 / 4: 16-column groups a sub-group: a slot's values, read once, serve 16 * NC columns.
#define SG 16
#define TM 16
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))
#if WB == 8
typedef int8 BV;
#define MAD(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (c))
#elif WB == 4
typedef int4 BV;
#define MAD(a, b, c) intel_sub_group_i8_i4_matrix_mad_k32((a), (b), (c))
#elif WB == 6
#ifdef ONE
#error "WB 6: not with ONE"
#endif
typedef struct { int4 q; int2 r; } BV;
inline int8 mad6(short8 a, BV b) {
  const int8 q = intel_sub_group_i8_i4_matrix_mad_k32(a, b.q, (int8)(0));
  return (q * (short)17 + intel_sub_group_i8_i2_matrix_mad_k32(a, b.r, (int8)(0))) >> 1;
}
#define MAD(a, b, c) mad6((a), (b))
#else
typedef int2 BV;
#define MAD(a, b, c) intel_sub_group_i8_i2_matrix_mad_k32((a), (b), (c))
#endif
#define SBYTE(u, k) ((int)(char)(((u) >> (8 * (k))) & 0xFF))
#define UNPACK(v, c) \
  { c[0] = v.s0; c[1] = v.s1; c[2] = v.s2; c[3] = v.s3; c[4] = v.s4; c[5] = v.s5; c[6] = v.s6; c[7] = v.s7; }

// grid (N / NC, tiles), local (16, 1). wh: layout 101's headers, or with -DONE a float a column [experts][N]; asc: a
// float per 32 values [K / 32][M], or with -DONE a float a token
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void tile(__global const uint* restrict wq, __global const uint* restrict wh,
                   __global const char* restrict aq, __global const float* restrict asc, __global float* restrict C,
                   int M, int N, int K, __global const int* restrict tiles, __global const int* restrict rowmap,
                   int use_map, __global const float* restrict rowscale, int use_scale) {
  const int nsb = K / 256, lane = get_sub_group_local_id(), gc = get_group_id(0) * NC, t = get_global_id(1);
  const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t], g = e * (N / SG) + gc;
  const int rl = r0 + min(lane, nr - 1), tokl = use_map ? rowmap[rl] : rl;
#ifdef ONE
  int8 acc[NC][TM / 8];
#pragma unroll
  for (int n = 0; n < NC; ++n)
#pragma unroll
    for (int v = 0; v < TM / 8; ++v) acc[n][v] = (int8)(0);
#else
  float res[NC][TM];
#pragma unroll
  for (int n = 0; n < NC; ++n)
#pragma unroll
    for (int m = 0; m < TM; ++m) res[n][m] = 0.0f;
#endif
  for (int s = 0; s < nsb; ++s) {
#ifndef ONE
    float d[NC], tq[NC][TM];
    uint4 hs[NC];
#pragma unroll
    for (int n = 0; n < NC; ++n) {
      __global const uint* hp = wh + ((size_t)(g + n) * nsb + s) * 10 * SG;
      d[n] = as_float(intel_sub_group_block_read(hp));
      hs[n] = intel_sub_group_block_read4(hp + 2 * SG);
#pragma unroll
      for (int m = 0; m < TM; ++m) tq[n][m] = 0.0f;
    }
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      BV lo[NC], hi[NC];
#pragma unroll
      for (int n = 0; n < NC; ++n) {
        __global const uint* dp = wq + (((size_t)(g + n) * nsb + s) * 4 + j) * 2 * WB * SG;
#if WB == 8
        lo[n] = as_int8(intel_sub_group_block_read8(dp)), hi[n] = as_int8(intel_sub_group_block_read8(dp + 8 * SG));
#elif WB == 4
        const uint8 r = intel_sub_group_block_read8(dp);
        lo[n] = as_int4(r.lo), hi[n] = as_int4(r.hi);
#elif WB == 6
        const uint8 r = intel_sub_group_block_read8(dp);
        const uint4 r2 = intel_sub_group_block_read4(dp + 8 * SG);
        lo[n].q = as_int4(r.lo), hi[n].q = as_int4(r.hi), lo[n].r = as_int2(r2.lo), hi[n].r = as_int2(r2.hi);
#else
        const uint4 r = intel_sub_group_block_read4(dp);
        lo[n] = as_int2(r.lo), hi[n] = as_int2(r.hi);
#endif
      }
#ifndef ONE
      const float avl = asc[((size_t)s * 8 + 2 * j) * M + tokl], avh = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl];
#endif
#pragma unroll
      for (int v = 0; v < TM / 8; ++v) {
        short ta[8], tb[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const ushort2 rw = intel_sub_group_block_read_us2(
              (__global const ushort*)(aq + (size_t)BCAST(tokl, 8 * v + p) * K + s * 256 + j * 64));
          ta[p] = as_short(rw.s0), tb[p] = as_short(rw.s1);
        }
        const short8 al = (short8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
        const short8 ah = (short8)(tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]);
#pragma unroll
        for (int n = 0; n < NC; ++n) {
#ifdef ONE
          acc[n][v] = MAD(ah, hi[n], MAD(al, lo[n], acc[n][v]));
#else
          const int8 x0 = MAD(al, lo[n], (int8)(0)), x1 = MAD(ah, hi[n], (int8)(0));
          int c0[8], c1[8];
          UNPACK(x0, c0)
          UNPACK(x1, c1)
          const uint hw = j == 0 ? hs[n].s0 : j == 1 ? hs[n].s1 : j == 2 ? hs[n].s2 : hs[n].s3;
          const int sc0 = SBYTE(hw, 0), sc2 = SBYTE(hw, 2);
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const int m = 8 * v + p;
            const float plo = (float)c0[p] * (float)sc0, phi = (float)c1[p] * (float)sc2;
            tq[n][m] = fma(BCAST(avl, m), plo, fma(BCAST(avh, m), phi, tq[n][m]));
          }
#endif
        }
      }
    }
#ifndef ONE
#pragma unroll
    for (int n = 0; n < NC; ++n)
#pragma unroll
      for (int m = 0; m < TM; ++m) res[n][m] = fma(d[n], tq[n][m], res[n][m]);
#endif
  }
  const float rsc = use_scale ? rowscale[rl] : 1.0f;
#ifdef ONE
  const float ta = asc[tokl];
#endif
#pragma unroll
  for (int n = 0; n < NC; ++n) {
#ifdef ONE
    const float dcol = as_float(intel_sub_group_block_read(wh + (size_t)(g + n) * SG));
    int is[TM];
#pragma unroll
    for (int v = 0; v < TM / 8; ++v) {
      const int8 x = acc[n][v];
      UNPACK(x, (is + 8 * v))
    }
#endif
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m >= nr) break;
#ifdef ONE
      const float r = BCAST(ta, m) * dcol * (float)is[m];
#else
      const float r = res[n][m];
#endif
      __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * N + (gc + n) * SG);
      intel_sub_group_block_write(cp, as_uint(r * BCAST(rsc, m)));
    }
  }
}

// Idea 2: activations of more than 8 bits, 4-bit weights, one scale a column and token. -DDIG=2: two int8 passes
// (a = 256 h + l, both signed), 4 DPAS a chunk of 64 values. -DDIG=3: three 4-bit digits (a = 256 h + 16 m + l, h
// signed), 3 DPAS of 64 values. aq: [slot][K / 64][planes], a plane 64 bytes (DIG 2) or 32 (DIG 3). Slots in order.
#if WB == 4 && defined(DIG)
#define PL (DIG == 2 ? 128 : 96)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void wide(__global const uint* restrict wq, __global const char* restrict aq, __global int* restrict C, int N,
                   int K, __global const int* restrict tiles) {
  const int gc = get_group_id(0), t = get_global_id(1);
  const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t], g = e * (N / SG) + gc;
  int8 acc[DIG][TM / 8];
#pragma unroll
  for (int i = 0; i < DIG * (TM / 8); ++i) acc[i / (TM / 8)][i % (TM / 8)] = (int8)(0);
  for (int c = 0; c < K / 64; ++c) {
    const uint8 w = intel_sub_group_block_read8(wq + ((size_t)g * (K / 64) + c) * 8 * SG);
#pragma unroll
    for (int v = 0; v < TM / 8; ++v) {
      short a[PL / 32][8];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        __global const ushort* ap = (__global const ushort*)(aq + ((size_t)(r0 + 8 * v + q) * (K / 64) + c) * PL);
#if DIG == 2
        const ushort4 r = intel_sub_group_block_read_us4(ap);
        a[0][q] = as_short(r.s0), a[1][q] = as_short(r.s1), a[2][q] = as_short(r.s2), a[3][q] = as_short(r.s3);
#else
        const ushort2 r = intel_sub_group_block_read_us2(ap);
        a[0][q] = as_short(r.s0), a[1][q] = as_short(r.s1), a[2][q] = as_short(intel_sub_group_block_read_us(ap + 32));
#endif
      }
#define ROWS(i) (short8)(a[i][0], a[i][1], a[i][2], a[i][3], a[i][4], a[i][5], a[i][6], a[i][7])
#if DIG == 2
#pragma unroll
      for (int d = 0; d < 2; ++d)
        acc[d][v] = MAD(ROWS(2 * d + 1), as_int4(w.hi), MAD(ROWS(2 * d), as_int4(w.lo), acc[d][v]));
#else
      acc[0][v] = intel_sub_group_i4_i4_matrix_mad_k64(ROWS(0), as_int8(w), acc[0][v]);
      acc[1][v] = intel_sub_group_u4_i4_matrix_mad_k64(as_ushort8(ROWS(1)), as_int8(w), acc[1][v]);
      acc[2][v] = intel_sub_group_u4_i4_matrix_mad_k64(as_ushort8(ROWS(2)), as_int8(w), acc[2][v]);
#endif
    }
  }
#pragma unroll
  for (int v = 0; v < TM / 8; ++v) {
#if DIG == 2
    const int8 x = acc[0][v] * 256 + acc[1][v];
#else
    const int8 x = acc[0][v] * 256 + acc[1][v] * 16 + acc[2][v];
#endif
    int is[8];
    UNPACK(x, is)
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (8 * v + m >= nr) break;
      intel_sub_group_block_write((__global uint*)(C + (size_t)(r0 + 8 * v + m) * N + gc * SG), as_uint(is[m]));
    }
  }
}
#endif
