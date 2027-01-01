// gdn_ahead.cl's rule at 8 lanes, for GPUs whose DPAS takes 8-lane sub-groups (Alchemist, the Arc 140T): the same three
// launches, blocks, scales and hi / lo pairs, one or three updates a token (-DGDN_STEPS, -DGDN_VD, -DGDN_DMIN: there).
// The products are turned round: a lane holds one state row, so the state and the deltas are DPAS's second operand as
// they lie in the registers, and everything made ahead (K, Q, K^T, T, P) its first, read whole with block reads: no
// shuffle in the state's step (gdn_chunk_x8, gdn_x.cl, pairs its state's values through shuffles for every product).
//   gdn_kq8     a k-head and block a sub-group: K, Q and K^T as first operands
//   gdn_abt8    a v-head and block a sub-group: the gates, A = K K^T, P = Q K^T, T = (I + A)^-1
//   gdn_state8  8 state rows a work-group of GS_Q sub-groups, each with its part of the 128 key dims: the blocks in
//               order; a block's sums over the key dims are added up in local memory (two barriers), the deltas and the
//               outputs then made by every sub-group, the state's part by its own. One sub-group with all 128 dims
//               spills (128 registers of 32 bytes hold its state alone); and more of them fill a large GPU, where a
//               model's heads x rows / 8 are few (NemoChonk 192, an A770 runs 2,048 threads of 256 registers)
// Behind gemm/tile.h.cl; -DGDN_XMX_EMU: DPAS emulated. Not bit for bit gdn_recur's (the sums in another order).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef GDN_STEPS
#define GDN_STEPS 1
#endif
#ifndef GDN_VD
#define GDN_VD 128
#endif
#ifdef GDN_DMIN
#define GDN_EXPO(x) clamp((x), (float)(GDN_DMIN), 0.0f)
#else
#define GDN_EXPO(x) (x)
#endif
// a block: GCH tokens, GUP updates; NU and NT their rows of 8, NL the updates' rows of 16 (a product's inner size); an
// update's token and its place in it
#if GDN_STEPS == 1
#define GCH 32
#elif GDN_STEPS == 3
#define GCH 16
#else
#error "GDN_STEPS: 1 or 3"
#endif
#define GUP (GCH * GDN_STEPS)
#define NT (GCH / 8)
#define NU (GUP / 8)
#define NL (GUP / 16)
#define UT(u) ((u) / GDN_STEPS)
#define UR(u) ((u) % GDN_STEPS)
#define GX_MAD3(acc, ah, al, bh, bl) TILE_MAD3(tile_f16_sg8, acc, ah, al, bh, bl)
#define GX_KS 16.0f
#define GX_QS 1024.0f
#define GX_PS 64.0f
#define GX_ES 16.0f
// Records, in uints, of 8 x 16 f16 values (a block read of 8 at 8 lanes: 64), hi then lo. The sizes are gdn_ahead.cl's
// (zero/xe2/engine_xe2.h gdna_kq, gdna_ab).
// kq [k-head][block]: K [kb][8 updates], Q [kb][8 tokens], each of 16 key dims; K^T [8 key dims][16 updates]
#define KQ_K(kb, ub) (((kb) * NU + (ub)) * 128)
#define KQ_Q(kb, tb) ((8 * NU + (kb) * NT + (tb)) * 128)
#define KQ_KT(kd, lb) (8192 + ((kd) * NL + (lb)) * 128)
#if GDN_STEPS == 1
#define KQ_REC 12288
#define AB_REC 2176
#else
#define KQ_REC 14336
#define AB_REC 3328
#endif
// abt [v-head][block]: T [8 updates][16 updates], P [8 tokens][16 updates]; then floats: G, beta and the state's weight
// of each delta an update, G_n (8 times), G a token
#define AB_T(ib, lb) (((ib) * NL + (lb)) * 128)
#define AB_P(ib, lb) ((NU * NL + (ib) * NL + (lb)) * 128)
#define AB_G ((NU + NT) * NL * 128)
#define AB_B (AB_G + GUP)
#define AB_W (AB_G + 2 * GUP)
#define AB_GN (AB_G + 3 * GUP)
#if GDN_STEPS == 1
#define AB_GT AB_G
#else
#define AB_GT (AB_GN + 16)
#endif
#define RD8(p) as_int8(intel_sub_group_block_read8(p))
#define WR8(p, v) intel_sub_group_block_write8((p), as_uint8(v))
#define RDF(p) as_float(intel_sub_group_block_read((__global const uint*)(p)))
#define LRD(p) as_float(intel_sub_group_block_read((__local const uint*)(p)))
#define LWR(p, v) intel_sub_group_block_write((__local uint*)(p), as_uint(v))

// 8 rows' values 2 lane and 2 lane + 1 as a first operand of 16 values, hi and lo
inline void gd8_put(__global uint* d, const float8 a, const float8 b) {
  const half8 ah = convert_half8_rte(a), bh = convert_half8_rte(b);
  const half8 al = convert_half8_rte(a - convert_float8(ah)), bl = convert_half8_rte(b - convert_float8(bh));
  WR8(d, as_int8((half16)(ah.s0, bh.s0, ah.s1, bh.s1, ah.s2, bh.s2, ah.s3, bh.s3, ah.s4, bh.s4, ah.s5, bh.s5, ah.s6,
                          bh.s6, ah.s7, bh.s7)));
  WR8(d + 64, as_int8((half16)(al.s0, bl.s0, al.s1, bl.s1, al.s2, bl.s2, al.s3, bl.s3, al.s4, bl.s4, al.s5, bl.s5,
                               al.s6, bl.s6, al.s7, bl.s7)));
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void gdn_kq8(__global const float* x, int C, int nk, int c00, int T, int nb, __global uint* kq) {
  const int w = get_group_id(0), kh = w % nk, b = w / nk, ln = get_sub_group_local_id(), c0 = c00 + b * GCH;
  const int n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128, kr = nk * 128;
  __global uint* r = kq + (size_t)(kh * nb + b) * KQ_REC;
#pragma unroll 1
  for (int g = 0; g < NU + NT; ++g)  // (the updates' keys, then the tokens' queries)
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      const bool isk = g < NU;
      float a[8], c[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int u = 8 * (isk ? g : g - NU) + i, t = isk ? UT(u) : u;
        __global const float* row = x + (size_t)(c0 + min(t, n - 1)) * C + (isk ? ko + UR(u) * kr : qo) + 16 * kb;
        const float2 v = vload2(ln, row) * (t < n ? (isk ? GX_KS : GX_QS) : 0.0f);
        a[i] = v.s0;
        c[i] = v.s1;
      }
      gd8_put(r + (isk ? KQ_K(kb, g) : KQ_Q(kb, g - NU)), vload8(0, a), vload8(0, c));
    }
#pragma unroll 1
  for (int lb = 0; lb < NL; ++lb) {
    const int u0 = 16 * lb + 2 * ln, t0 = UT(u0), t1 = UT(u0 + 1);
    __global const float* r0 = x + (size_t)(c0 + min(t0, n - 1)) * C + ko + UR(u0) * kr;
    __global const float* r1 = x + (size_t)(c0 + min(t1, n - 1)) * C + ko + UR(u0 + 1) * kr;
#pragma unroll 1
    for (int kd = 0; kd < 16; ++kd)
      gd8_put(r + KQ_KT(kd, lb), vload8(kd, r0) * (t0 < n ? GX_KS : 0.0f), vload8(kd, r1) * (t1 < n ? GX_KS : 0.0f));
  }
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void gdn_abt8(__global const float* x, int C, int nk, int nv, int c00, int T, int nb, __global const uint* kq,
                       __global const float* ab, __global const float* dt_bias, __global const float* ssm_a,
                       __global uint* abt) {
  // (rows 0..: A, then T over it, each row written after A's was read; rows GUP..: P)
  __local float Ls[GUP + GCH][GUP];
  const int w = get_group_id(0), h = w % nv, b = w / nv, kh = h % nk, ln = get_sub_group_local_id();
  const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0);
  __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
  __global uint* out = abt + (size_t)(h * nb + b) * AB_REC;
  const float dtb = dt_bias[h], ssa = ssm_a[h];
  float lgt[NT], lg[NU], bt[NU];  // (lane = token; = update)
#pragma unroll
  for (int tb = 0; tb < NT; ++tb) {
    const int t = 8 * tb + ln;
    const float a = ab[(size_t)(c0 + min(t, n - 1)) * (1 + GDN_STEPS) * nv + h] + dtb;
    lgt[tb] = sub_group_scan_inclusive_add(t < n ? GDN_EXPO((a > 20.0f ? a : log(1.0f + exp(a))) * ssa) : 0.0f);
    if (tb > 0) lgt[tb] += intel_sub_group_shuffle(lgt[tb - 1], 7);
  }
#pragma unroll
  for (int ub = 0; ub < NU; ++ub) {
    const int u = 8 * ub + ln, t = UT(u);
    lg[ub] = intel_sub_group_shuffle(lgt[ub / GDN_STEPS], t & 7);  // (a row of updates lies in one row of tokens)
    const float g = ab[(size_t)(c0 + min(t, n - 1)) * (1 + GDN_STEPS) * nv + (1 + UR(u)) * nv + h];
    bt[ub] = t < n ? 1.0f / (1.0f + exp(-g)) : 0.0f;
  }
  // A and P, 8 x 8 a DPAS (lane = the column's update, whose key is the second operand); only the blocks that reach
  // below the diagonal, the others zero
#pragma unroll
  for (int rb = 0; rb < NU + NT; ++rb) {
    const bool isa = rb < NU;
    const int r0 = isa ? 8 * rb : 8 * (rb - NU), cn = isa ? rb + 1 : (rb - NU + 1) * GDN_STEPS;
    float8 acc[NU];
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) acc[cb] = (float8)0.0f;
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      __global const uint* pa = kr + (isa ? KQ_K(kb, rb) : KQ_Q(kb, rb - NU));
      const int8 ah = RD8(pa), al = RD8(pa + 64);
#pragma unroll
      for (int cb = 0; cb < cn; ++cb) {
        __global const uint* pb = kr + KQ_K(kb, cb) + 8 * ln;
        const int8 bh = as_int8(vload8(0, pb)), bl = as_int8(vload8(0, pb + 64));
        GX_MAD3(acc[cb], ah, al, bh, bl);
      }
    }
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) {
      float v[8];
      vstore8(acc[cb] * (isa ? 1.0f / (GX_KS * GX_KS) : GX_PS / (GX_QS * GX_KS)), 0, v);
      const int m = 8 * cb + ln;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int l = r0 + r;
        // (the other lanes' values first, outside the conditions)
        const float lgl = intel_sub_group_shuffle(isa ? lg[l / 8] : lgt[l / 8 % NT], l % 8);
        const float btl = isa ? intel_sub_group_shuffle(bt[l / 8], l % 8) : 1.0f;
        const bool in = isa ? m < l && UT(l) < n : UT(m) <= l && l < n;
        LWR(&Ls[(isa ? 0 : GUP) + l][8 * cb], in ? btl * exp(lgl - lg[cb]) * v[r] : 0.0f);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // T = (I + A)^-1, unit lower triangular, row by row in registers (lane = column)
  float tr[GUP][NU];
#pragma unroll
  for (int i = 0; i < GUP; ++i) {
    float t_[NU], a_[NU];
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) {
      t_[cb] = 8 * cb + ln == i ? 1.0f : 0.0f;
      a_[cb] = cb <= i / 8 ? LRD(&Ls[i][8 * cb]) : 0.0f;
    }
#pragma unroll
    for (int p = 0; p < i; ++p) {
      const float a = -intel_sub_group_shuffle(a_[p / 8], p % 8);
#pragma unroll
      for (int cb = 0; cb <= p / 8; ++cb) t_[cb] = fma(a, tr[p][cb], t_[cb]);
    }
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) {
      tr[i][cb] = t_[cb];
      LWR(&Ls[i][8 * cb], t_[cb]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll 1
  for (int ib = 0; ib < NU + NT; ++ib)  // (T's rows, then P's: behind each other in both)
#pragma unroll 1
    for (int lb = 0; lb < NL; ++lb) {
      float a[8], c[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float2 v = vload2(ln, &Ls[8 * ib + r][16 * lb]);
        a[r] = v.s0;
        c[r] = v.s1;
      }
      gd8_put(out + AB_T(ib, lb), vload8(0, a), vload8(0, c));
    }
  const float lgn = intel_sub_group_shuffle(lgt[NT - 1], 7);  // (tokens past the end add nothing: the last one's sum)
#pragma unroll
  for (int ub = 0; ub < NU; ++ub) {
    intel_sub_group_block_write(out + AB_G + 8 * ub, as_uint(exp(lg[ub])));
    intel_sub_group_block_write(out + AB_B + 8 * ub, as_uint(bt[ub]));
    intel_sub_group_block_write(out + AB_W + 8 * ub, as_uint(UT(8 * ub + ln) < n ? exp(lgn - lg[ub]) : 0.0f));
  }
  intel_sub_group_block_write(out + AB_GN, as_uint(exp(lgn)));
#if GDN_STEPS > 1
#pragma unroll
  for (int tb = 0; tb < NT; ++tb) intel_sub_group_block_write(out + AB_GT + 8 * tb, as_uint(exp(lgt[tb])));
#endif
}

// 8 floats, one a row of a tile, the same for every lane
inline float8 gd8_row(__global const uint* p) {
  const float g = RDF(p);
  return (float8)(intel_sub_group_shuffle(g, 0), intel_sub_group_shuffle(g, 1), intel_sub_group_shuffle(g, 2),
                  intel_sub_group_shuffle(g, 3), intel_sub_group_shuffle(g, 4), intel_sub_group_shuffle(g, 5),
                  intel_sub_group_shuffle(g, 6), intel_sub_group_shuffle(g, 7));
}
#define GS_Q 4  // (2 still spill, ocloc for dg2-g10 and arl-h)
#define GS_KD (16 / GS_Q)  // (a sub-group's key dims, in eights)
__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(8 * GS_Q, 1, 1)))
__kernel void gdn_state8(__global const float* x, int C, int nk, int nv, int c00, int T, int nb,
                         __global const uint* kq, __global const uint* abt, __global float* S, __global float* o) {
  __local float Ps[GS_Q][(NU + NT) * 8][8];  // [sub-group][update or token][state row]
  const int h = get_group_id(0) / (GDN_VD / 8), j0 = get_group_id(0) % (GDN_VD / 8) * 8, kh = h % nk;
  const int sq = get_local_id(0) / 8, ln = get_sub_group_local_id(), k0 = sq * GS_KD;
  const int vo = (1 + GDN_STEPS) * nk * 128 + h * GDN_VD + j0;
  __global float* sp = S + ((size_t)h * GDN_VD + j0 + ln) * 128 + k0 * 8;
  float8 st[GS_KD];  // (lane = state row, 8 key dims each)
#pragma unroll
  for (int kd = 0; kd < GS_KD; ++kd) st[kd] = vload8(kd, sp);
  for (int b = 0; b < nb; ++b) {
    const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0);
    __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
    __global const uint* tr = abt + (size_t)(h * nb + b) * AB_REC;
    float8 d[NU], y[NT];  // (component = update / token)
#pragma unroll
    for (int ub = 0; ub < NU; ++ub) d[ub] = (float8)0.0f;
#pragma unroll
    for (int tb = 0; tb < NT; ++tb) y[tb] = (float8)0.0f;
#pragma unroll
    for (int kb = 0; kb < GS_KD / 2; ++kb) {  // K S^T, Q S^T over this sub-group's key dims
      const float16 s = (float16)(st[2 * kb], st[2 * kb + 1]);
      const int8 sh = tile_hi16(s), sl = tile_lo16(s);
#pragma unroll
      for (int ub = 0; ub < NU; ++ub) {
        const int8 ah = RD8(kr + KQ_K(k0 / 2 + kb, ub)), al = RD8(kr + KQ_K(k0 / 2 + kb, ub) + 64);
        GX_MAD3(d[ub], ah, al, sh, sl);
      }
#pragma unroll
      for (int tb = 0; tb < NT; ++tb) {
        const int8 ah = RD8(kr + KQ_Q(k0 / 2 + kb, tb)), al = RD8(kr + KQ_Q(k0 / 2 + kb, tb) + 64);
        GX_MAD3(y[tb], ah, al, sh, sl);
      }
    }
#pragma unroll
    for (int g = 0; g < NU + NT; ++g) {
      float v[8];
      vstore8(g < NU ? d[g] : y[g - NU], 0, v);
#pragma unroll
      for (int r = 0; r < 8; ++r) LWR(&Ps[sq][8 * g + r][0], v[r]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // (added in the sub-groups' order by each: the same sums, so the same deltas, in all of them)
#pragma unroll
    for (int g = 0; g < NU + NT; ++g) {
      if (g >= NU && (g - NU) % GS_Q != sq) continue;  // (another sub-group writes these tokens' outputs)
      float v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        v[r] = LRD(&Ps[0][8 * g + r][0]);
#pragma unroll
        for (int q = 1; q < GS_Q; ++q) v[r] += LRD(&Ps[q][8 * g + r][0]);
      }
      if (g < NU) d[g] = vload8(0, v);
      else y[g - NU] = vload8(0, v);
    }
    barrier(CLK_LOCAL_MEM_FENCE);  // (the next block writes them again)
#pragma unroll
    for (int ub = 0; ub < NU; ++ub) {  // E = beta (v - G K S^T)
      float v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int u = 8 * ub + r, t = UT(u);
        v[r] = RDF(x + (size_t)(c0 + min(t, n - 1)) * C + UR(u) * nv * GDN_VD + vo);  // (past the end: beta is 0)
      }
      const float8 g = gd8_row(tr + AB_G + 8 * ub) * (1.0f / GX_KS);
      d[ub] = gd8_row(tr + AB_B + 8 * ub) * (vload8(0, v) - g * d[ub]) * GX_ES;
    }
#pragma unroll
    for (int ub = NU - 1; ub >= 0; --ub) {  // D = T E over E, from the last row up: a row needs those before it
      float8 a = (float8)0.0f;
#pragma unroll
      for (int lb = 0; lb <= ub / 2; ++lb) {
        const int8 ah = RD8(tr + AB_T(ub, lb)), al = RD8(tr + AB_T(ub, lb) + 64);
        // (the block of 16 this row ends in: only its first 8 columns where ub is even, T zero past them, and the
        //  next row already D)
        const float16 e = (float16)(d[2 * lb], 2 * lb + 1 <= ub ? d[2 * lb + 1] : (float8)0.0f);
        const int8 eh = tile_hi16(e), el = tile_lo16(e);
        GX_MAD3(a, ah, al, eh, el);
      }
      d[ub] = a;
    }
    int8 dh[NL], dl[NL];
#pragma unroll
    for (int lb = 0; lb < NL; ++lb) {
      const float16 e = (float16)(d[2 * lb], d[2 * lb + 1]);
      dh[lb] = tile_hi16(e);
      dl[lb] = tile_lo16(e);
    }
#pragma unroll
    for (int tb = 0; tb < NT; ++tb) {  // O = G Q S^T + P D, a row of tokens a sub-group
      if (tb % GS_Q != sq) continue;
      float8 a = (float8)0.0f;
#pragma unroll
      for (int lb = 0; lb < NL && 16 * lb < 8 * (tb + 1) * GDN_STEPS; ++lb) {
        const int8 ah = RD8(tr + AB_P(tb, lb)), al = RD8(tr + AB_P(tb, lb) + 64);
        GX_MAD3(a, ah, al, dh[lb], dl[lb]);
      }
      float v[8];
      vstore8(gd8_row(tr + AB_GT + 8 * tb) * (1.0f / GX_QS) * y[tb] + a * (1.0f / (GX_ES * GX_PS)), 0, v);
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (8 * tb + r < n)
          intel_sub_group_block_write((__global uint*)(o + (size_t)(c0 + 8 * tb + r) * nv * GDN_VD + h * GDN_VD + j0),
                                      as_uint(v[r]));
    }
#pragma unroll
    for (int lb = 0; lb < NL; ++lb) {  // (the deltas weighted for the state)
      const float16 e = (float16)(d[2 * lb] * gd8_row(tr + AB_W + 16 * lb),
                                  d[2 * lb + 1] * gd8_row(tr + AB_W + 16 * lb + 8));
      dh[lb] = tile_hi16(e);
      dl[lb] = tile_lo16(e);
    }
    const float gn = as_float(tr[AB_GN]);
#pragma unroll
    for (int kd = 0; kd < GS_KD; ++kd) {  // S = G_n S + D_w^T K, 8 key dims a DPAS
      float8 up = (float8)0.0f;
#pragma unroll
      for (int lb = 0; lb < NL; ++lb) {
        const int8 ah = RD8(kr + KQ_KT(k0 + kd, lb)), al = RD8(kr + KQ_KT(k0 + kd, lb) + 64);
        GX_MAD3(up, ah, al, dh[lb], dl[lb]);
      }
      st[kd] = gn * st[kd] + up * (1.0f / (GX_ES * GX_KS));
    }
  }
#pragma unroll
  for (int kd = 0; kd < GS_KD; ++kd) vstore8(st[kd], kd, sp);
}
