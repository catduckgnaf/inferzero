// The experts' prompt GEMM with one weight scale a column and one activation scale a token (ARC_MOE_ONE,
// zero/gemm/strategies/expert.h moe_one; its weights from decode.cl's decode_w8_one). With a scale per 32 values the
// expert tile (gemm.cl -DMOE_TILES) spends more instructions on the scales than on the products; here the sums stay in
// the DPAS accumulators over all of K, and one float step a value ends them. Not bit for bit with that tile: weights
// and activations are rounded once more, to the coarser scales (KL-checked).
// -DQ2: two int8 passes (Qwen4's precise mode), the value's codes and their residual's, on one read of the weights.
// -DWRES: the weights' rounding too, a 4-bit plane wr (decode_w8_one): its products with the values' codes on the
// activation rows already read. With -DQ2 they go into the residual pass's sums, so both residuals have the same step,
// 1/14 of their codes' (4 bits hold any rounding error, half a step at most); without -DWRES the passes' is 1/254.
// -DSG8: 8-lane XMX (Alchemist, the 140T): a sub-group of 8 lanes, its weights in groups of 8 columns (decode_w8_one
// -DONE_GL=8)
// -DDP4A: GPUs without XMX, the same integer sums from the dot products of 4, 16 lanes, the weights as for 16-lane XMX
#ifdef SG8
#define SG 8
typedef int8 AROWS;  // (8 rows of 32 values: 4 bytes a lane)
typedef int AV;
typedef int2 AV2;
#define ARD(p) as_int2(intel_sub_group_block_read2((__global const uint*)(p)))
#else
#define SG 16
typedef short8 AROWS;  // (2 bytes a lane)
typedef short AV;
typedef short2 AV2;
#define ARD(p) as_short2(intel_sub_group_block_read_us2((__global const ushort*)(p)))
#endif
#define TM 16
#define TV (TM / SG)  // (a tile's slots a lane)
#define SLOT(x, m) intel_sub_group_shuffle((x)[(m) / SG], (m) % SG)
#ifdef Q2
#define PS 2
#else
#define PS 1
#endif
#if defined(Q2) || defined(WRES)
#define PA 2  // (sums a value: the codes', then the residuals')
#else
#define PA 1
#endif
#ifdef WRES
#define RSTEP 14.0f  // (residual steps in a code's)
#else
#define RSTEP 254.0f
#endif
#define UNPACK(v, c) \
  { c[0] = v.s0; c[1] = v.s1; c[2] = v.s2; c[3] = v.s3; c[4] = v.s4; c[5] = v.s5; c[6] = v.s6; c[7] = v.s7; }

// The activation rows with a scale per 32 values (aq [M][K], asc [K / 32][M], the residual's rows r2 bytes and s2
// floats further on) as rows of one scale: out [row][K], osc [row], with -DQ2 their residual
// or2 bytes on, a step of 1 / RSTEP.
// The largest value of a block is 127 times its scale, so the row's comes from the scales alone. grid (16, rows)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_one_act(__global const char* restrict aq, __global const float* restrict asc,
                          __global char* restrict out, __global float* restrict osc, int M, int K, ulong r2, ulong s2,
                          ulong or2) {
  const int r = get_global_id(1), lane = get_sub_group_local_id(), nb = K / 32;
  float sc[(KMAX / 32 + 15) / 16], sr[(KMAX / 32 + 15) / 16], top = 0.0f;
  for (int i = 0; i < (nb + 15) / 16; ++i) {
    const int b = 16 * i + lane;
    sc[i] = b < nb ? asc[(size_t)b * M + r] : 0.0f;
#ifdef Q2
    sr[i] = b < nb ? asc[s2 + (size_t)b * M + r] : 0.0f;
#endif
    top = fmax(top, sc[i]);
  }
  top = sub_group_reduce_max(top);
  const float inv = top > 0.0f ? 1.0f / top : 0.0f;
#ifdef Q2
  const float inv2 = inv * RSTEP;  // (at most half a step is left)
#endif
  __global const uint* ap = (__global const uint*)(aq + (size_t)r * K);
  __global uint* op = (__global uint*)(out + (size_t)r * K);
#ifdef Q2
  __global const uint* ap2 = (__global const uint*)(aq + r2 + (size_t)r * K);
  __global uint* op2 = (__global uint*)(out + or2 + (size_t)r * K);
#endif
  for (int s = 0; s < K / 64; ++s) {  // (64 values: a word of 4 a lane, lanes 0..7 one block of 32, 8..15 the next)
    const int b = 2 * s + (lane >> 3);
    const float d = intel_sub_group_shuffle(sc[s / 8], b & 15);
    const char4 q = as_char4(intel_sub_group_block_read(ap + 16 * s));
    float4 v = convert_float4(q) * d;
#ifdef Q2
    const char4 q2 = as_char4(intel_sub_group_block_read(ap2 + 16 * s));
    v += convert_float4(q2) * intel_sub_group_shuffle(sr[s / 8], b & 15);
#endif
    const int4 c = clamp(convert_int4_rte(v * inv), -127, 127);
    intel_sub_group_block_write(op + 16 * s, as_uint(convert_char4(c)));
#ifdef Q2
    const int4 c2 = clamp(convert_int4_rte((v - convert_float4(c) * top) * inv2), -127, 127);
    intel_sub_group_block_write(op2 + 16 * s, as_uint(convert_char4(c2)));
#endif
  }
  if (lane == 0) osc[r] = top;
}

#ifndef WG_SG
#define WG_SG 1
#endif
#if WG_SG > 1 && (defined(DP4A) || !defined(SG8))
#error "WG_SG > 1 requires 8-lane XMX (-DSG8)"
#endif
// The tile: up to 16 slots of one expert x SG * NC columns, the tile list and outputs of gemm.cl -DMOE_TILES. wq
// [column group][K / 64][16 words][lane], wh a float a column; aq / asc as moe_one_act writes them.
// -DWG_SG=W (> 1, -DSG8): W sub-groups share TM activation rows staged 8 K-steps (512 B) at a time in local memory,
// cutting redundant global gathers by Wx (bit-identical operand values and DPAS order to WG_SG == 1). Every sub-group
// in the work-group runs the same tiles (get_global_id(1)) and the same K / 64 steps, so none is left at a barrier.
// accumulate 2: C holds the gate projection, silu(gate) x this one replaces it. grid (N / NC, tiles), local (SG*W, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
#if WG_SG > 1
__attribute__((reqd_work_group_size(SG * WG_SG, 1, 1)))
#endif
__kernel void moe_one(__global const uint* restrict wq, __global const uint* restrict wh,
                      __global const char* restrict aq, __global const float* restrict asc, __global float* restrict C,
                      int N, int K, int ldc, int accumulate, __global const int* restrict tiles,
                      __global const int* restrict tstart, int e0, int e1, __global const int* restrict rowmap,
                      int use_map, __global const float* restrict rowscale, int use_scale, ulong or2,
                      __global const uint* restrict wr) {
  const int lane = get_sub_group_local_id(), t_end = tstart[e1];
#if WG_SG > 1
  const int sg_id = get_sub_group_id();
  const int gc = (get_group_id(0) * WG_SG + sg_id) * NC;
  __local int laq[PS][TM][129];  // (8 K-steps x 16 uints/row; +1 avoids SLM bank conflicts)
#else
  const int gc = get_group_id(0) * NC;
#endif
  for (int t = tstart[e0] + get_global_id(1); t < t_end; t += get_global_size(1)) {
    const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
    int rl[TV], tokl[TV];
#pragma unroll
    for (int i = 0; i < TV; ++i) {
      rl[i] = r0 + min(SG * i + lane, nr - 1);  // (places past the tile repeat its last slot)
      tokl[i] = use_map ? rowmap[rl[i]] : rl[i];
    }
    const size_t g = (size_t)(e - e0) * (N / SG) + gc;
    int8 acc[PA][NC][TM / 8];
#ifdef ONE_T8
    const int nv = nr > 8 ? TM / 8 : 1;  // (-DONE_T8: a tile of 8 slots or fewer runs the first 8 rows' products only)
#else
    const int nv = TM / 8;
#endif
#pragma unroll
    for (int q = 0; q < PA; ++q)
#pragma unroll
      for (int n = 0; n < NC; ++n)
#pragma unroll
        for (int v = 0; v < TM / 8; ++v) acc[q][n][v] = (int8)(0);
#if WG_SG > 1
    for (int c0 = 0; c0 < K / 64; c0 += 8) {
      for (int idx = sg_id; idx < PS * TM; idx += WG_SG) {
        const int q = idx / TM, m = idx % TM;
        if (m >= 8 * nv) continue;
        const int tok = SLOT(tokl, m);
        __global const uint* ap = (__global const uint*)(aq + (q ? or2 : 0) + (size_t)tok * K + c0 * 64);
        const uint8 va = intel_sub_group_block_read8(ap);
        const uint8 vb = intel_sub_group_block_read8(ap + 64);
        laq[q][m][lane] = (int)va.s0;
        laq[q][m][8 + lane] = (int)va.s1;
        laq[q][m][16 + lane] = (int)va.s2;
        laq[q][m][24 + lane] = (int)va.s3;
        laq[q][m][32 + lane] = (int)va.s4;
        laq[q][m][40 + lane] = (int)va.s5;
        laq[q][m][48 + lane] = (int)va.s6;
        laq[q][m][56 + lane] = (int)va.s7;
        laq[q][m][64 + lane] = (int)vb.s0;
        laq[q][m][72 + lane] = (int)vb.s1;
        laq[q][m][80 + lane] = (int)vb.s2;
        laq[q][m][88 + lane] = (int)vb.s3;
        laq[q][m][96 + lane] = (int)vb.s4;
        laq[q][m][104 + lane] = (int)vb.s5;
        laq[q][m][112 + lane] = (int)vb.s6;
        laq[q][m][120 + lane] = (int)vb.s7;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (int dc = 0; dc < 8; ++dc) {
        const int c = c0 + dc;
        int8 lo[NC], hi[NC];
#ifdef WRES
        int4 rlo[NC], rhi[NC];
#endif
#pragma unroll
        for (int n = 0; n < NC; ++n) {
          const size_t at = ((g + n) * (K / 64) + c) * 16 * SG;
          __global const uint* dp = wq + at;
          lo[n] = as_int8(intel_sub_group_block_read8(dp)), hi[n] = as_int8(intel_sub_group_block_read8(dp + 8 * SG));
#ifdef WRES
          const int8 rw = as_int8(intel_sub_group_block_read8(wr + at / 2));
          rlo[n] = rw.lo, rhi[n] = rw.hi;
#endif
        }
#pragma unroll
        for (int q = 0; q < PS; ++q)
#pragma unroll
          for (int v = 0; v < TM / 8; ++v) {
            if (v >= nv) break;
            AV a[8], b[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              a[p] = laq[q][8 * v + p][16 * dc + lane];
              b[p] = laq[q][8 * v + p][16 * dc + 8 + lane];
            }
            const AROWS al = (AROWS)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
            const AROWS ah = (AROWS)(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
#pragma unroll
            for (int n = 0; n < NC; ++n)
              acc[q][n][v] = intel_sub_group_i8_i8_matrix_mad_k32(
                  ah, hi[n], intel_sub_group_i8_i8_matrix_mad_k32(al, lo[n], acc[q][n][v]));
#ifdef WRES
            if (q == 0)
#pragma unroll
              for (int n = 0; n < NC; ++n)
                acc[1][n][v] = intel_sub_group_i8_i4_matrix_mad_k32(
                    ah, rhi[n], intel_sub_group_i8_i4_matrix_mad_k32(al, rlo[n], acc[1][n][v]));
#endif
          }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
#else
    for (int c = 0; c < K / 64; ++c) {
      int8 lo[NC], hi[NC];
#ifdef WRES
      int4 rlo[NC], rhi[NC];
#endif
#pragma unroll
      for (int n = 0; n < NC; ++n) {
        const size_t at = ((g + n) * (K / 64) + c) * 16 * SG;
        __global const uint* dp = wq + at;
        lo[n] = as_int8(intel_sub_group_block_read8(dp)), hi[n] = as_int8(intel_sub_group_block_read8(dp + 8 * SG));
#ifdef WRES
        const int8 rw = as_int8(intel_sub_group_block_read8(wr + at / 2));
        rlo[n] = rw.lo, rhi[n] = rw.hi;
#endif
      }
#pragma unroll
      for (int q = 0; q < PS; ++q)
#pragma unroll
        for (int v = 0; v < TM / 8; ++v) {
          if (v >= nv) break;
#ifdef DP4A
          int s[8];
          int8 x = acc[q][0][v];
          UNPACK(x, s)
#ifdef WRES
          int sr[8];
          x = acc[1][0][v];
          UNPACK(x, sr)
#endif
#pragma unroll
          for (int p = 0; p < 8; ++p) {  // (NC 1: a row's 64 values, then each word against the 16 columns)
            const size_t row = (size_t)SLOT(tokl, 8 * v + p) * K;
            const int a = as_int(intel_sub_group_block_read((__global const uint*)(aq + (q ? or2 : 0) + row + c * 64)));
#pragma unroll
            for (int d = 0; d < 8; ++d)
              s[p] += dot_4x8packed_ss_int(as_uint(intel_sub_group_shuffle(a, d)), as_uint(((int*)&lo[0])[d]));
#pragma unroll
            for (int d = 0; d < 8; ++d)
              s[p] += dot_4x8packed_ss_int(as_uint(intel_sub_group_shuffle(a, 8 + d)), as_uint(((int*)&hi[0])[d]));
#ifdef WRES
            if (q == 0) {  // (a byte holds values j and j + 4: each dot product is 16 times the sum)
              int u = 0;
#pragma unroll
              for (int d = 0; d < 8; ++d) {
                const uint w = as_uint(d < 4 ? ((int*)&rlo[0])[d] : ((int*)&rhi[0])[d - 4]);
                u += dot_4x8packed_ss_int(as_uint(intel_sub_group_shuffle(a, 2 * d)), (w << 4) & 0xF0F0F0F0u);
                u += dot_4x8packed_ss_int(as_uint(intel_sub_group_shuffle(a, 2 * d + 1)), w & 0xF0F0F0F0u);
              }
              sr[p] += u >> 4;
            }
#endif
          }
          acc[q][0][v] = (int8)(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
#ifdef WRES
          if (q == 0) acc[1][0][v] = (int8)(sr[0], sr[1], sr[2], sr[3], sr[4], sr[5], sr[6], sr[7]);
#endif
#else
          AV a[8], b[8];
#pragma unroll
          for (int p = 0; p < 8; ++p) {
            const size_t row = (size_t)SLOT(tokl, 8 * v + p) * K;
            const AV2 rw = ARD(aq + (q ? or2 : 0) + row + c * 64);
            a[p] = rw.s0, b[p] = rw.s1;
          }
          const AROWS al = (AROWS)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
          const AROWS ah = (AROWS)(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
#pragma unroll
          for (int n = 0; n < NC; ++n)
            acc[q][n][v] = intel_sub_group_i8_i8_matrix_mad_k32(
                ah, hi[n], intel_sub_group_i8_i8_matrix_mad_k32(al, lo[n], acc[q][n][v]));
#ifdef WRES
          if (q == 0)
#pragma unroll
            for (int n = 0; n < NC; ++n)
              acc[1][n][v] = intel_sub_group_i8_i4_matrix_mad_k32(
                  ah, rhi[n], intel_sub_group_i8_i4_matrix_mad_k32(al, rlo[n], acc[1][n][v]));
#endif
#endif
        }
    }
#endif
    float ta[TV];
#pragma unroll
    for (int i = 0; i < TV; ++i) {
      const float rsc = use_scale ? rowscale[rl[i]] : 1.0f;
      ta[i] = asc[tokl[i]] * rsc;
    }
#pragma unroll
    for (int n = 0; n < NC; ++n) {
      const float dcol = as_float(intel_sub_group_block_read(wh + (g + n) * SG));
      int is[PA][TM];
#pragma unroll
      for (int q = 0; q < PA; ++q)
#pragma unroll
        for (int v = 0; v < TM / 8; ++v) {
          const int8 x = acc[q][n][v];
          UNPACK(x, (is[q] + 8 * v))
        }
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m >= nr) break;
        float r = SLOT(ta, m) * (float)is[0][m];
#if PA == 2
        r = fma(SLOT(ta, m) * (1.0f / RSTEP), (float)is[1][m], r);
#endif
        r *= dcol;
        __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * ldc + (gc + n) * SG);
        if (accumulate == 2) {
          const float gate = as_float(intel_sub_group_block_read(cp));
          r *= gate / (1.0f + exp(-gate));
        }
        intel_sub_group_block_write(cp, as_uint(r));
      }
    }
  }
}
