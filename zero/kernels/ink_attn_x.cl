// ink_attn_x: Inkling 2's prompt attention as flash attention on 16-lane XMX, on f16 DPAS (QUEUE: Inkling's attention
// on the B-series). The engine runs its plain rows with ARC_ATTN_PLAN=tile=3 (zero/gemm/strategies/ink_attn.h), in
// place of ink_attn_pt and ink_attn_pp (ops_inkling.cl); bench/pp_kit.cpp times every form.
// tile.h.cl goes in front.
//
// A sub-group takes 8 rows of one query head (DPAS's rows) and walks the keys 16 at a time, in spans that start at a
// slot that is a multiple of 16 (so cap is one too):
//   scores  S[8 rows][16 keys] += Q[8][16 dims] . K[16 dims][16 keys], 8 products a span
//   bias    the same with R[8][16] . B[16][16 distances], one product a span. A distance is the same for row t at key u
//           and row t + 1 at key u + 1: each span makes the scores of 16 distances for all rows, and row i takes them
//           moved i lanes, its first i from the span before
//   P . V   O[8 rows][16 dims] += P[8][16 keys] . V[16 keys][16 dims], 8 products a span
// q, r, the bias and P are rounded to f16 (K and V are f16 in the cache), the sums and the softmax are f32: not the
// bits of ink_attn_pt. The zero sink logit, the sink's shift and the sigmoid gate are as there.
//
// K and V, one of:
//   (none)      the cache's plain rows: K by a transposed 2D block read, V by one that pairs the rows (B-series, Xe3)
//   IAX_PACKED  spans laid out as the products take them, by vit_x.cl's vit_attn_pack (16 lanes, HD 128)
//   IAX_ONE     the same, but every span reads the first one's bytes: they stay in L1, so what is left is the
//               arithmetic. A measure only: right where all spans hold the same keys
// IAX_PF: the next span's K and V fetched into L1, the pieces shared by the work-group's sub-groups.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define IAX_D 128
#define IAX_DG (IAX_D / 16)
#ifndef IAX_NT
#define IAX_NT 4  // (groups of 8 rows a work-group)
#endif
#ifdef IAX_ONE
#define IAX_PACKED
#endif
#define IAX_BR8(p) as_int8(intel_sub_group_block_read8((__global const uint*)(p)))

// 16 keys' dims 16 g .. 16 g + 15: lane = key, its dims in pairs
inline int8 iax_k(__global const half* kh, int cap, int slot, int g, int lane) {
#ifdef IAX_PACKED
  return IAX_BR8(kh + (size_t)slot * IAX_D + 256 * g);
#elif defined(TILE_EMU)
  return vload8(g, (__global const int*)(kh + (size_t)(slot + lane) * IAX_D));
#else
  uint w[8];
  intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global const void*)kh, 2 * IAX_D, cap, 2 * IAX_D,
                                                      (int2)(8 * g, slot), w);
  return as_int8(vload8(0, w));
#endif
}
// the same keys' values of dims 16 g .. 16 g + 15: lane = dim, the keys in pairs
inline int8 iax_v(__global const half* vh, int cap, int slot, int g) {
#ifdef IAX_PACKED
  return IAX_BR8(vh + (size_t)slot * IAX_D + 256 * g);
#elif defined(TILE_EMU)
  uint w[8];
  __global const ushort* p = (__global const ushort*)(vh + (size_t)slot * IAX_D + 16 * g);
#pragma unroll
  for (int c = 0; c < 8; ++c)
    w[c] = (uint)intel_sub_group_block_read_us(p + 2 * c * IAX_D) |
           (uint)intel_sub_group_block_read_us(p + (2 * c + 1) * IAX_D) << 16;
  return as_int8(vload8(0, w));
#else
  uint w[8];
  intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global const void*)vh, 2 * IAX_D, cap, 2 * IAX_D,
                                                       (int2)(16 * g, slot), w);
  return as_int8(vload8(0, w));
#endif
}

// bt, the bias as B operands: 8 rows of ldb words, word x of row p the terms 2 p, 2 p + 1 of distance ext + 15 - x,
// zero for the 16 distances from ext on and for those under 0 (ldb >= ext + 48). kc, vc [HKV][cap][D]; q, gate, out
// [T][H][D]; r [T][H][16]; sink [T][H].
// grid (HKV ceil(T / (8 IAX_NT)) lws), local (16 (H / HKV) IAX_NT)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink_attn_x(__global const float* q, __global const float* r, __global const float* sink,
                         __global const float* gate, __global const half* kc, __global const half* vc,
                         __global const uint* bt, int ext, int ldb, __global float* out, int H, int HKV, int pos0,
                         int window, int cap, int T) {
  const int G = H / HKV, sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int kvh = get_group_id(0) % HKV, m0 = ((int)(get_group_id(0) / HKV) * IAX_NT + sg / G) * 8;
  const int h = kvh * G + sg % G;
  if (m0 >= T) return;  // (no barrier below: a sub-group may leave)
  const int pos = pos0 + m0, win = window > 0 ? window : INT_MAX;  // (pos: the first row's)
  const int last = pos0 + min(m0 + 8, T) - 1, lo = window > 0 ? max(0, pos - window + 1) : 0;
  __global const half* kh = kc + (size_t)kvh * cap * IAX_D;
  __global const half* vh = vc + (size_t)kvh * cap * IAX_D;
  // q and r as A operands (a row past T: the last one's, never stored)
  const float inv = rsqrt((float)IAX_D);
  short8 qa[IAX_DG], ra;
  float8 sk;
  {
    short x[8];
#pragma unroll
    for (int g = 0; g < IAX_DG; ++g) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        x[i] = as_short(convert_half_rte(q[((size_t)min(m0 + i, T - 1) * H + h) * IAX_D + 16 * g + lane] * inv));
      qa[g] = vload8(0, x);
    }
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t th = (size_t)min(m0 + i, T - 1) * H + h;
      x[i] = as_short(convert_half_rte(r[th * 16 + lane]));
      s[i] = sink[th];
    }
    ra = vload8(0, x), sk = vload8(0, s);
  }
  float8 o[IAX_DG], mx = (float8)(0.0f), z0 = (float8)(1.0f), l = (float8)(0.0f);  // (the zero sink logit: m 0, z 1)
#pragma unroll
  for (int g = 0; g < IAX_DG; ++g) o[g] = (float8)(0.0f);
  float8 bp = (float8)(0.0f);  // (the bias scores of the 16 distances before the span's)
  const int u0 = lo & ~15;
  for (int ub = u0 - 16; ub <= last; ub += 16) {  // (the first step, before the first span, makes bp alone)
    float8 bc = (float8)(0.0f);
    const int x0 = ub - pos + ext + 15;  // (row 0's distance at lane 0, as a word of bt)
    if (x0 > 0) {
      uint w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) w[p] = intel_sub_group_block_read(bt + p * ldb + x0);
      bc = tile_f16_r8(ra, as_int8(vload8(0, w)), bc);
    }
    if (ub < u0) {
      bp = bc;
      continue;
    }
#ifdef IAX_ONE
    const int slot = 0;
#else
    const int slot = ub % cap;
#endif
#if defined(IAX_PF) && defined(cl_intel_subgroup_buffer_prefetch)
    if (ub + 16 <= last) {  // (2 x 4 KB in pieces of 512 bytes)
      const size_t nx = (size_t)((ub + 16) % cap) * IAX_D;
      for (int p = sg; p < 16; p += G * IAX_NT)
        intel_sub_group_block_prefetch_ui8((__global const uint*)((p & 8 ? vh : kh) + nx) + (p & 7) * 128);
    }
#endif
    float8 s = -sk;
#pragma unroll
    for (int g = 0; g < IAX_DG; ++g) s = tile_f16_r8(qa[g], iax_k(kh, cap, slot, g, lane), s);
    s.s0 += bc.s0;
    s.s1 += intel_sub_group_shuffle_down(bp.s1, bc.s1, 15);
    s.s2 += intel_sub_group_shuffle_down(bp.s2, bc.s2, 14);
    s.s3 += intel_sub_group_shuffle_down(bp.s3, bc.s3, 13);
    s.s4 += intel_sub_group_shuffle_down(bp.s4, bc.s4, 12);
    s.s5 += intel_sub_group_shuffle_down(bp.s5, bc.s5, 11);
    s.s6 += intel_sub_group_shuffle_down(bp.s6, bc.s6, 10);
    s.s7 += intel_sub_group_shuffle_down(bp.s7, bc.s7, 9);
    bp = bc;
    if (ub + 15 > pos || ub < pos + 8 - win) {  // (a span some row sees a part of)
      const int8 dist = (int8)(pos - ub - lane) + (int8)(0, 1, 2, 3, 4, 5, 6, 7);
      s = select((float8)(-INFINITY), s, dist >= 0 && dist < win);
    }
    // the softmax's step; what the running maximum grew by is folded into the sums
    const float8 mn = fmax(mx, tile_rmax8(s)), corr = native_exp(mx - mn), p = native_exp(s - mn);
    mx = mn, z0 *= corr, l = l * corr + p;
    const short8 pa = as_short8(convert_half8_rte(p));
#pragma unroll
    for (int g = 0; g < IAX_DG; ++g) o[g] = tile_f16_r8(pa, iax_v(vh, cap, slot, g), o[g] * corr);
  }
  const float8 iz = 1.0f / (z0 + tile_rsum8(l));
#pragma unroll
  for (int g = 0; g < IAX_DG; ++g) {
    float x[8];
    vstore8(o[g] * iz, 0, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t at = ((size_t)(m0 + i) * H + h) * IAX_D + 16 * g + lane;
      if (m0 + i < T) out[at] = x[i] * (1.0f / (1.0f + exp(-gate[at])));
    }
  }
}
