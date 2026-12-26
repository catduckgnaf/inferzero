// ink_attn_x8: Inkling 2's prompt attention on 8-lane XMX (Alchemist, the Arc 140T), on f16 DPAS: ink_attn_x.cl's for
// 16 lanes, arranged for GPUs without 2D block reads (QUEUE: Inkling's prompt attention for 8-lane XMX). The
// engine runs its local form (32 keys, 10 groups of rows, 2 loaders) with the attention plan's tile=3 on 8-lane XMX
// (zero/gemm/strategies/ink_attn.h, 2026-12-18); bench/pp_kit.cpp times every form. tile.h.cl goes in front.
//
// A sub-group takes 8 rows of one query head and walks the keys in spans of 16, a span's keys as two halves of 8:
//   scores  S[8 rows][8 keys] += Q[8][16 dims] . K[16 dims][8 keys], 8 products a half
//   bias    the same with R[8][16] . B[16][8 distances], one product a half. The scores of 8 distances for all rows;
//           row i takes them moved i lanes, its first i from the 8 distances before
//   P . V   O[8 rows][8 dims] += P[8][16 keys] . V[16 keys][8 dims], 16 products a span
// Lane l holds the weights of keys l and l + 8, so those two are its pair of P's operand, and V's rows are paired the
// same way: no shuffle. q, r, the bias and P are rounded to f16, the sums and the softmax are f32, as in ink_attn_x.cl.
//
// Where the spans come from, one of:
//   (none)      local memory. A work-group is one KV head: its query heads x IA8_NT groups of 8 rows, and IA8_LD
//               sub-groups more that only load. Two buffers of IA8_KEYS keys by turns: while the rows work on one, the
//               loaders lay the next keys out in the other from the cache's plain rows
//   IA8_PACKED  global memory, laid out before by ink_attn_pack8; no local memory, no barrier
//   IA8_ONE     the same, but every span reads the first one's bytes: they stay in L1, so what is left is the
//               arithmetic. A measure only: right where all spans hold the same keys
// IA8_PF: with IA8_PACKED, the next span fetched into L1, the pieces shared by the work-group's sub-groups.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define IA8_D 128
#define IA8_KG (IA8_D / 16)  // (groups of 16 dims: the scores' products)
#define IA8_VG (IA8_D / 8)   // (groups of 8 dims: P . V's)
#ifndef IA8_NT
#define IA8_NT 10  // (groups of 8 rows a work-group)
#endif
#ifndef IA8_KEYS
#define IA8_KEYS 32  // (keys a buffer, a multiple of 16)
#endif
#ifndef IA8_LD
#define IA8_LD 2  // (loading sub-groups a work-group)
#endif
#ifdef IA8_ONE
#define IA8_PACKED
#endif
#define IA8_SPANS (IA8_KEYS / 16)

// A span laid out as the products take it, 2,048 words:
//   K  [8 groups of 16 dims][2 halves][8 pairs of dims][8 keys]     1,024 words
//   V  [16 groups of 8 dims][8 pairs of keys (c, c + 8)][8 dims]    1,024 words
#define IA8_SPAN_W 2048
#define IA8_PIECES 6  // (the pieces it is made in: K's 2 halves, V's 4 quarters of the dims)
#define IA8_LOAD_DEF(name, AS)                                                                                        \
  inline void name(__global const half* kr, __global const half* vr, AS uint* to, int piece) {                        \
    const int lane = get_sub_group_local_id();                                                                        \
    if (piece < 2) {                                                                                                  \
      __global const uint* a = (__global const uint*)(kr + (size_t)(8 * piece + lane) * IA8_D);                       \
      _Pragma("unroll") for (int g = 0; g < IA8_KG; ++g)                                                              \
        intel_sub_group_block_write8(to + 128 * g + 64 * piece, vload8(g, a));                                        \
    } else {                                                                                                          \
      const int q = piece - 2;                                                                                        \
      uint4 w[8];                                                                                                     \
      _Pragma("unroll") for (int c = 0; c < 8; ++c) {                                                                 \
        __global const ushort* a = (__global const ushort*)(vr + (size_t)c * IA8_D + 32 * q);                         \
        w[c] = convert_uint4(intel_sub_group_block_read_us4(a)) |                                                     \
               convert_uint4(intel_sub_group_block_read_us4(a + 8 * IA8_D)) << 16;                                    \
      }                                                                                                               \
      AS uint* v = to + 1024 + 256 * q;                                                                               \
      intel_sub_group_block_write8(v,                                                                                 \
                                   (uint8)(w[0].s0, w[1].s0, w[2].s0, w[3].s0, w[4].s0, w[5].s0, w[6].s0, w[7].s0));  \
      intel_sub_group_block_write8(v + 64,                                                                            \
                                   (uint8)(w[0].s1, w[1].s1, w[2].s1, w[3].s1, w[4].s1, w[5].s1, w[6].s1, w[7].s1));  \
      intel_sub_group_block_write8(v + 128,                                                                           \
                                   (uint8)(w[0].s2, w[1].s2, w[2].s2, w[3].s2, w[4].s2, w[5].s2, w[6].s2, w[7].s2));  \
      intel_sub_group_block_write8(v + 192,                                                                           \
                                   (uint8)(w[0].s3, w[1].s3, w[2].s3, w[3].s3, w[4].s3, w[5].s3, w[6].s3, w[7].s3));  \
    }                                                                                                                 \
  }

#ifdef IA8_PACK
IA8_LOAD_DEF(ia8_load_global, __global)
// The cache's spans laid out, one after another, K's and V's words of a span together. kc, vc [HKV][cap][D] f16; to
// [HKV][cap / 16][2,048]. grid (spans * 8, HKV), local (8, 1)
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void ink_attn_pack8(__global const half* kc, __global const half* vc, __global uint* to, int cap) {
  const size_t at = (size_t)get_group_id(1) * cap + 16 * get_group_id(0);
#pragma unroll
  for (int p = 0; p < IA8_PIECES; ++p) ia8_load_global(kc + at * IA8_D, vc + at * IA8_D, to + at / 16 * IA8_SPAN_W, p);
}
#else

IA8_LOAD_DEF(ia8_load_local, __local)
#ifdef IA8_PACKED
#define IA8_MEM __global
#else
#define IA8_MEM __local
#endif
#define IA8_B(p) as_int8(intel_sub_group_block_read8((IA8_MEM const uint*)(p)))

inline float8 ia8_max8(float8 v) {
  return (float8)(sub_group_reduce_max(v.s0), sub_group_reduce_max(v.s1), sub_group_reduce_max(v.s2),
                  sub_group_reduce_max(v.s3), sub_group_reduce_max(v.s4), sub_group_reduce_max(v.s5),
                  sub_group_reduce_max(v.s6), sub_group_reduce_max(v.s7));
}
inline float8 ia8_sum8(float8 v) {
  return (float8)(sub_group_reduce_add(v.s0), sub_group_reduce_add(v.s1), sub_group_reduce_add(v.s2),
                  sub_group_reduce_add(v.s3), sub_group_reduce_add(v.s4), sub_group_reduce_add(v.s5),
                  sub_group_reduce_add(v.s6), sub_group_reduce_add(v.s7));
}
// 8 distances' bias scores moved onto the rows' keys: row i's i lanes on, its first i from the 8 distances before (bp)
inline float8 ia8_shift(float8 bp, float8 bc) {
  return (float8)(bc.s0, intel_sub_group_shuffle_down(bp.s1, bc.s1, 7), intel_sub_group_shuffle_down(bp.s2, bc.s2, 6),
                  intel_sub_group_shuffle_down(bp.s3, bc.s3, 5), intel_sub_group_shuffle_down(bp.s4, bc.s4, 4),
                  intel_sub_group_shuffle_down(bp.s5, bc.s5, 3), intel_sub_group_shuffle_down(bp.s6, bc.s6, 2),
                  intel_sub_group_shuffle_down(bp.s7, bc.s7, 1));
}

// The arguments are ink_attn_x's: bt, the bias as B operands, 8 rows of ldb words, word x of row p the terms 2 p,
// 2 p + 1 of distance ext + 15 - x, else zeros (ldb >= ext + 48). kc, vc [HKV][cap][D], or with IA8_PACKED both
// ink_attn_pack8's output; cap a multiple of 16; q, gate, out [T][H][D]; r [T][H][16]; sink [T][H].
// grid (HKV ceil(T / (8 IA8_NT)) lws), local 8 ((H / HKV) IA8_NT + IA8_LD), with IA8_PACKED 8 (H / HKV) IA8_NT
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void ink_attn_x8(__global const float* q, __global const float* r, __global const float* sink,
                          __global const float* gate, __global const half* kc, __global const half* vc,
                          __global const uint* bt, int ext, int ldb, __global float* out, int H, int HKV, int pos0,
                          int window, int cap, int T) {
  const int G = H / HKV, sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int kvh = get_group_id(0) % HKV, t0 = (int)(get_group_id(0) / HKV) * IA8_NT * 8;  // (the group's first row)
  const int m0 = t0 + sg / G * 8, h = kvh * G + sg % G;
#ifdef IA8_PACKED
  const bool works = m0 < T;
#else
  const bool loads = sg >= G * IA8_NT, works = !loads && m0 < T;
  __local uint slm[2][IA8_SPANS][IA8_SPAN_W] __attribute__((aligned(64)));  // (the block reads need 16 bytes)
#endif
  const int win = window > 0 ? window : INT_MAX;
  const int pos = pos0 + m0, last = pos0 + min(m0 + 8, T) - 1;          // (this sub-group's rows)
  const int first = window > 0 ? max(0, pos - window + 1) & ~15 : 0;    // (its first span)
  // q and r as A operands (a row past T: the last one's, never stored)
  const float inv = rsqrt((float)IA8_D);
  int8 qa[IA8_KG], ra = (int8)(0);
  float8 sk = (float8)(0.0f);
#pragma unroll
  for (int g = 0; g < IA8_KG; ++g) qa[g] = (int8)(0);
  if (works) {
    int x[8];
#pragma unroll
    for (int g = 0; g < IA8_KG; ++g) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        x[i] = as_int(convert_half2_rte(
            vload2(8 * g + lane, q + ((size_t)min(m0 + i, T - 1) * H + h) * IA8_D) * inv));
      qa[g] = vload8(0, x);
    }
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t th = (size_t)min(m0 + i, T - 1) * H + h;
      x[i] = as_int(convert_half2_rte(vload2(lane, r + th * 16)));
      s[i] = sink[th];
    }
    ra = vload8(0, x), sk = vload8(0, s);
  }
  float8 o[IA8_VG], mx = (float8)(0.0f), z0 = (float8)(1.0f);  // (the zero sink logit: m 0, z 1)
#pragma unroll
  for (int g = 0; g < IA8_VG; ++g) o[g] = (float8)(0.0f);
  float8 bp = (float8)(0.0f);  // (the bias scores of the 8 distances before the span's)

#ifdef IA8_PACKED
  if (!works) return;
  for (int ub = first; ub <= last; ub += 16) {
    __global const uint* hd = (__global const uint*)kc + (size_t)kvh * (cap / 16) * IA8_SPAN_W;
#ifdef IA8_ONE
    __global const uint* b = hd;
#else
    __global const uint* b = hd + (size_t)(ub % cap / 16) * IA8_SPAN_W;
#endif
#if defined(IA8_PF) && defined(cl_intel_subgroup_buffer_prefetch)
    if (ub + 16 <= last) {  // (8 KB in pieces of 256 bytes)
      __global const uint* nx = hd + (size_t)((ub + 16) % cap / 16) * IA8_SPAN_W;
      for (int p = sg; p < 32; p += G * IA8_NT) intel_sub_group_block_prefetch_ui8(nx + p * 64);
    }
#endif
#else
  // the group's keys: every sub-group runs the same steps and meets the one barrier below as often, also those whose
  // rows lie past T. Step st works on buffer st & 1 while the loaders fill the other with step st + 1's keys
  const int gfirst = window > 0 ? max(0, pos0 + t0 - window + 1) & ~15 : 0;
  const int glast = pos0 + min(t0 + 8 * IA8_NT, T) - 1, steps = (glast - gfirst) / IA8_KEYS + 1;
  for (int st = -1; st < steps; ++st) {
    if (st >= 0 || loads) {
      if (loads) {
        if (st + 1 < steps) {
          for (int p = sg - G * IA8_NT; p < IA8_SPANS * IA8_PIECES; p += IA8_LD) {
            const int s = p / IA8_PIECES, u = gfirst + (st + 1) * IA8_KEYS + 16 * s;
            if (u > glast) break;
            const size_t at = ((size_t)kvh * cap + u % cap) * IA8_D;
            ia8_load_local(kc + at, vc + at, slm[(st + 1) & 1][s], p % IA8_PIECES);
          }
        }
      } else if (works) {
        for (int s = 0; s < IA8_SPANS; ++s) {
          const int ub = gfirst + st * IA8_KEYS + 16 * s;
          if (ub < first || ub > last) continue;  // (the other rows' keys)
          __local const uint* b = slm[st & 1][s];
#endif
    // ---- one span for this sub-group's 8 rows
    const int x0 = ub - pos + ext + 15;  // (row 0's distance at the span's first key, as a word of bt)
    if (ub == first && x0 > 8) {  // (the 8 distances before the first span)
      uint w[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) w[p] = intel_sub_group_block_read(bt + p * ldb + x0 - 8);
      bp = tile_f16_sg8(ra, as_int8(vload8(0, w)), (float8)(0.0f));
    }
    // (one half's scores, bias and mask, then the other's: fewer values live at once)
    const bool part = ub + 15 > pos || ub < pos + 8 - win;  // (a span some row sees a part of)
    float8 sc[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float8 x = -sk;
#pragma unroll
      for (int g = 0; g < IA8_KG; ++g) x = tile_f16_sg8(qa[g], IA8_B(b + 128 * g + 64 * e), x);
      if (x0 > 0) {  // (else every distance is past the bias's, and bp is zero)
        uint w[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) w[p] = intel_sub_group_block_read(bt + p * ldb + x0 + 8 * e);
        const float8 c = tile_f16_sg8(ra, as_int8(vload8(0, w)), (float8)(0.0f));
        x += ia8_shift(bp, c);
        bp = c;
      }
      if (part) {
        const int8 d = (int8)(pos - ub - 8 * e - lane) + (int8)(0, 1, 2, 3, 4, 5, 6, 7);
        x = select((float8)(-INFINITY), x, d >= 0 && d < win);
      }
      sc[e] = x;
    }
    // the softmax's step; what the running maximum grew by is folded into the sums, only where some row's grew
    const float8 mn = fmax(mx, ia8_max8(fmax(sc[0], sc[1])));
    if (sub_group_any(any(mn > mx))) {
      const float8 corr = native_exp(mx - mn);
      mx = mn, z0 *= corr;
#pragma unroll
      for (int g = 0; g < IA8_VG; ++g) o[g] *= corr;
    }
    const float8 p0 = native_exp(sc[0] - mx), p1 = native_exp(sc[1] - mx);
    z0 += ia8_sum8(p0 + p1);
    const int8 pa = as_int8(convert_uint8(as_ushort8(convert_half8_rte(p0))) |
                            convert_uint8(as_ushort8(convert_half8_rte(p1))) << 16);
#pragma unroll
    for (int g = 0; g < IA8_VG; ++g) o[g] = tile_f16_sg8(pa, IA8_B(b + 1024 + 64 * g), o[g]);
#ifdef IA8_PACKED
  }
#else
        }
      }
    }
    if (st + 1 < steps) barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (!works) return;  // (no barrier below)
#endif
  const float8 iz = 1.0f / z0;
#pragma unroll
  for (int g = 0; g < IA8_VG; ++g) {
    float x[8];
    vstore8(o[g] * iz, 0, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t at = ((size_t)(m0 + i) * H + h) * IA8_D + 8 * g + lane;
      if (m0 + i < T) out[at] = x[i] * (1.0f / (1.0f + exp(-gate[at])));
    }
  }
}
#endif
