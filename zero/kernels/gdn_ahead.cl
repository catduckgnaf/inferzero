// The DeltaNet of a prompt chunk with its small products made ahead (ARC_GDN_AHEAD, zero/xe2/engine_xe2.h gdna_run;
// timed without a model by bench/pp_kit.cpp). gdn_chunk_x's rule and symbols (gdn_x.cl), in three launches; behind
// gemm/tile.h.cl as that file is. There, each block of 32 tokens waits while one sub-group solves T = (I + A)^-1
// through ~1,000 local-memory reads that depend on each other; the state needs the blocks in order, A, P and T don't:
//   gdn_kq     a k-head and block a work-group: its k and q rows as DPAS operands (f16 hi / lo), k's transposed too
//   gdn_abt    a v-head and block a work-group: the gates, A = K K^T, P = Q K^T, T
//   gdn_state  a v-head a work-group of 16 sub-groups, 8 state rows each: the blocks in order, no barrier (-DGS_R=4:
//              4 rows each, two work-groups a v-head)
// -DGDN_STEPS=3 (NemoChonk, Hparams::gdn_steps; the rows' order: ops.cl): three updates a token, each with its own k,
// v and beta, the decay before the first, the output after the last. The rule holds with the updates in the tokens'
// place (their log decay is their token's); a block is then 16 tokens, 48 updates: K, A, T and the deltas have 48 rows,
// Q, P and the outputs 16. -DGDN_VD=64: heads of 64 state rows. -DGDN_DMIN: the exponent's floor. Unset: Qwen's.
// 16 lanes; -DGDN_XMX_EMU: DPAS emulated. Not bit for bit gdn_recur's: the sums in another order, f16 pairs (~22 bits).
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
// a block: GCH tokens, GUP updates, in NT and NU rows of 16 lanes; an update's token and its place in it
#if GDN_STEPS == 1
#define GCH 32
#elif GDN_STEPS == 3
#define GCH 16
#else
#error "GDN_STEPS: 1 or 3"
#endif
#define GUP (GCH * GDN_STEPS)
#define NT (GCH / 16)
#define NU (GUP / 16)
#define UT(u) ((u) / GDN_STEPS)
#define UR(u) ((u) % GDN_STEPS)
#define GX_MAD3(acc, ah, al, bh, bl) TILE_MAD3(tile_f16_r8, acc, ah, al, bh, bl)
#define GX_KS 16.0f
#define GX_QS 1024.0f
#define GX_PS 64.0f
#define GX_ES 16.0f
// Records, in uints (a block read of 8 at 16 lanes: 128).
// kq [k-head][block]: [kb][ib] K hi, K lo, Q hi, Q lo (lane = token), then [kb][lb] K^T hi, lo (lane = key dim)
// abt [v-head][block]: [ib][lb] T hi, lo, then P hi, lo (lane = row); then rows of 16 floats: G, beta, the state's
// weight of each delta (two rows each), G_n
// (three updates: K's rows then Q's; G, beta and the weights a row an update, G_n, then G a row a token, AB_GT)
// (the host's sizes: zero/xe2/engine_xe2.h gdna_kq, gdna_ab)
#define KQ_KT 8192
#define AB_P (NU * NU * 256)
#define AB_G (AB_P + NT * NU * 256)
#define AB_B (AB_G + 16 * NU)
#define AB_W (AB_G + 32 * NU)
#define AB_GN (AB_G + 48 * NU)
#if GDN_STEPS == 1
#define KQ_REC 12288
#define KQ_K(kb, ib) (((kb) * 2 + (ib)) * 512)
#define KQ_Q(kb, ib) (KQ_K(kb, ib) + 256)
#define AB_REC 2176
#define AB_GT AB_G
#else
#define KQ_REC 14336
#define KQ_K(kb, ib) (((kb) * NU + (ib)) * 256)
#define KQ_Q(kb, ib) (6144 + ((kb) * NT + (ib)) * 256)
#define AB_REC 3328
#define AB_GT (AB_GN + 16)
#endif
#define RD8(p) as_int8(intel_sub_group_block_read8(p))
#define WR8(p, v) intel_sub_group_block_write8((p), as_uint8(v))
#define RDF(p) as_float(intel_sub_group_block_read((__global const uint*)(p)))
// (a row of local memory, one address for the sub-group: cl_intel_subgroup_local_block_io)
#define LRD(p) as_float(intel_sub_group_block_read((__local const uint*)(p)))
#define LWR(p, v) intel_sub_group_block_write((__local uint*)(p), as_uint(v))
#define LRD8(p) as_int8(intel_sub_group_block_read8((__local const uint*)(p)))
#define LWR8(p, v) intel_sub_group_block_write8((__local uint*)(p), as_uint8(v))

#ifdef GKQ_SLM
// ARC_GDN_FAST bit 2 (-DGKQ_SLM): 16 sub-groups cooperatively load k and q once via coalesced RD8 into SLM (padded
// stride 129 to avoid bank conflicts), then write K, Q and K^T directly from SLM. Bit for bit gdn_kq's output.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gdn_kq(__global const float* x, int C, int nk, int c00, int T, int nb, __global uint* kq) {
  __local float lk[GCH][129];
  __local float lq[GCH][129];
  const int w = get_group_id(0), kh = w % nk, b = w / nk;
  const int sg = get_local_id(0) / 16, ln = get_sub_group_local_id(), c0 = c00 + b * GCH;
  const int n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128;
  __global uint* r = kq + (size_t)(kh * nb + b) * KQ_REC;
#pragma unroll
  for (int t2 = 0; t2 < 2; ++t2) {
    const int i = sg * 2 + t2;
    const float on = i < n ? 1.0f : 0.0f;
    __global const float* row = x + (size_t)(c0 + min(i, n - 1)) * C;
    const float8 vk = as_float8(RD8((__global const uint*)(row + ko))) * (on * GX_KS);
    const float8 vq = as_float8(RD8((__global const uint*)(row + qo))) * (on * GX_QS);
    float ak[8], aq[8];
    vstore8(vk, 0, ak);
    vstore8(vq, 0, aq);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      lk[i][j * 16 + ln] = ak[j];
      lq[i][j * 16 + ln] = aq[j];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int kb = sg >> 1, ib = sg & 1;
  {
    const int i = 16 * ib + ln;
    const float16 k = vload16(kb, &lk[i][0]);
    const float16 q = vload16(kb, &lq[i][0]);
    __global uint* d = r + (kb * 2 + ib) * 512;
    WR8(d, tile_hi16(k));
    WR8(d + 128, tile_lo16(k));
    WR8(d + 256, tile_hi16(q));
    WR8(d + 384, tile_lo16(q));
  }
  {
    float v[16];
#pragma unroll
    for (int l = 0; l < 16; ++l) v[l] = lk[16 * ib + l][16 * kb + ln];
    const float16 k = vload16(0, v);
    __global uint* d = r + KQ_KT + (kb * 2 + ib) * 256;
    WR8(d, tile_hi16(k));
    WR8(d + 128, tile_lo16(k));
  }
}
#else
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gdn_kq(__global const float* x, int C, int nk, int c00, int T, int nb, __global uint* kq) {
  const int w = get_group_id(0), kh = w % nk, b = w / nk, ln = get_sub_group_local_id(), c0 = c00 + b * GCH;
  const int n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128, kr = nk * 128;
  __global uint* r = kq + (size_t)(kh * nb + b) * KQ_REC;
#pragma unroll 1
  for (int ib = 0; ib < NU; ++ib) {
    const int i = 16 * ib + ln, t = UT(i);
    const float on = t < n ? 1.0f : 0.0f;
    __global const float* row = x + (size_t)(c0 + min(t, n - 1)) * C + UR(i) * kr;
#if GDN_STEPS == 1
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      const float16 k = vload16(kb, row + ko) * (on * GX_KS), q = vload16(kb, row + qo) * (on * GX_QS);
      __global uint *d = r + KQ_K(kb, ib), *e = r + KQ_Q(kb, ib);
      WR8(d, tile_hi16(k));
      WR8(d + 128, tile_lo16(k));
      WR8(e, tile_hi16(q));
      WR8(e + 128, tile_lo16(q));
    }
#else
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      const float16 k = vload16(kb, row + ko) * (on * GX_KS);
      WR8(r + KQ_K(kb, ib), tile_hi16(k));
      WR8(r + KQ_K(kb, ib) + 128, tile_lo16(k));
    }
#endif
  }
#if GDN_STEPS > 1
#pragma unroll 1
  for (int kb = 0; kb < 8; ++kb) {  // (the queries: a row a token)
    const float16 q = vload16(kb, x + (size_t)(c0 + min(ln, n - 1)) * C + qo) * (ln < n ? GX_QS : 0.0f);
    WR8(r + KQ_Q(kb, 0), tile_hi16(q));
    WR8(r + KQ_Q(kb, 0) + 128, tile_lo16(q));
  }
#endif
#pragma unroll 1
  for (int lb = 0; lb < NU; ++lb)
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      float v[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) {
        const int i = 16 * lb + l, t = UT(i);
        v[l] = RDF(x + (size_t)(c0 + min(t, n - 1)) * C + UR(i) * kr + ko + 16 * kb) * (t < n ? GX_KS : 0.0f);
      }
      const float16 k = vload16(0, v);
      __global uint* d = r + KQ_KT + (kb * NU + lb) * 256;
      WR8(d, tile_hi16(k));
      WR8(d + 128, tile_lo16(k));
    }
}
#endif

#ifdef GABT_REP
// ARC_GDN_FAST bit 4 (-DGABT_REP=rep, rep = nv / nk in 2..4): one work-group per (k-head, block) with rep sub-groups.
// Sub-groups 0 and 1 compute the shared K K^T and Q K^T products in parallel once into SLM (halving DPAS and memory
// traffic for rep=2, 3x for rep=3), then every sub-group applies its own v-head gates and solves T = (I + A)^-1
// without register spills. Bit for bit gdn_abt's output.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * GABT_REP, 1, 1)))
__kernel void gdn_abt(__global const float* x, int C, int nk, int nv, int c00, int T, int nb, __global const uint* kq,
                      __global const float* ab, __global const float* dt_bias, __global const float* ssm_a,
                      __global uint* abt) {
  __local float Lkk[GCH][GCH];
  __local float Lqk[GCH][GCH];
  __local float Ls[GABT_REP][2][GCH][GCH];
  const int w = get_group_id(0), kh = w % nk, b = w / nk;
  const int sg = get_local_id(0) / 16, ln = get_sub_group_local_id();
  const int h = kh + sg * nk;
  const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0);
  __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
  if (sg < 2) {
    const int src_o = sg == 0 ? (nk * 128 + kh * 128) : (kh * 128);
    const float src_s = sg == 0 ? GX_KS : GX_QS;
    const float inv_s = sg == 0 ? (1.0f / (GX_KS * GX_KS)) : (1.0f / (GX_QS * GX_KS));
#pragma unroll 1
    for (int rb = 0; rb < 4; ++rb) {
      float8 acc[2] = {(float8)0.0f, (float8)0.0f};
#pragma unroll 1
      for (int kb = 0; kb < 8; ++kb) {
        float a[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int i = 8 * rb + r;
          const float on = i < n ? 1.0f : 0.0f;
          __global const float* row = x + (size_t)(c0 + min(i, n - 1)) * C + 16 * kb;
          a[r] = RDF(row + src_o) * (on * src_s);
        }
        const float8 a8 = vload8(0, a);
        const short8 ah_ = tile_hi8(a8), al_ = tile_lo8(a8);
#pragma unroll
        for (int cb = 0; cb < 2; ++cb) {
          const int8 bh = RD8(kr + (kb * 2 + cb) * 512), bl = RD8(kr + (kb * 2 + cb) * 512 + 128);
          GX_MAD3(acc[cb], ah_, al_, bh, bl);
        }
      }
#pragma unroll
      for (int cb = 0; cb < 2; ++cb) {
        float v[8];
        vstore8(acc[cb] * inv_s, 0, v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (sg == 0) LWR(&Lkk[8 * rb + r][16 * cb], v[r]);
          else LWR(&Lqk[8 * rb + r][16 * cb], v[r]);
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global uint* out = abt + (size_t)(h * nb + b) * AB_REC;
  const float dtb = dt_bias[h], ssa = ssm_a[h];
  float lg[2], bt[2];
#pragma unroll
  for (int ib = 0; ib < 2; ++ib) {
    const int i = 16 * ib + ln;
    __global const float* g = ab + (size_t)(c0 + min(i, n - 1)) * 2 * nv;
    const float a = g[h] + dtb;
    lg[ib] = i < n ? (a > 20.0f ? a : log(1.0f + exp(a))) * ssa : 0.0f;
    bt[ib] = i < n ? 1.0f / (1.0f + exp(-g[nv + h])) : 0.0f;
  }
  lg[0] = sub_group_scan_inclusive_add(lg[0]);
  lg[1] = sub_group_scan_inclusive_add(lg[1]) + intel_sub_group_shuffle(lg[0], 15);
  float tr[GCH][2];
#pragma unroll
  for (int l = 0; l < GCH; ++l) {
    const float lgl = intel_sub_group_shuffle(lg[l / 16], l % 16);
    const float btl = intel_sub_group_shuffle(bt[l / 16], l % 16);
    const float rr0 = ln <= l && l < n ? exp(lgl - lg[0]) : 0.0f;
    const float a0 = ln < l ? btl * rr0 * LRD(&Lkk[l][0]) : 0.0f;
    LWR(&Ls[sg][1][l][0], rr0 * LRD(&Lqk[l][0]) * GX_PS);
    const float rr1 = (16 + ln) <= l && l < n ? exp(lgl - lg[1]) : 0.0f;
    const float a1 = (16 + ln) < l ? btl * rr1 * LRD(&Lkk[l][16]) : 0.0f;
    LWR(&Ls[sg][1][l][16], rr1 * LRD(&Lqk[l][16]) * GX_PS);
    float t0 = ln == l ? 1.0f : 0.0f, t1 = ln + 16 == l ? 1.0f : 0.0f;
#pragma unroll
    for (int p = 0; p < l; ++p) {
      const float a = -intel_sub_group_shuffle(p < 16 ? a0 : a1, p & 15);
      t0 = fma(a, tr[p][0], t0);
      if (p >= 16) t1 = fma(a, tr[p][1], t1);
    }
    tr[l][0] = t0;
    tr[l][1] = t1;
    LWR(&Ls[sg][0][l][0], t0);
    LWR(&Ls[sg][0][l][16], t1);
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int tp = 0; tp < 2; ++tp)
#pragma unroll
    for (int ib = 0; ib < 2; ++ib)
#pragma unroll
      for (int lb = 0; lb < 2; ++lb) {
        const float16 v = vload16(lb, &Ls[sg][tp][16 * ib + ln][0]);
        __global uint* d = out + tp * AB_P + (ib * 2 + lb) * 256;
        WR8(d, tile_hi16(v));
        WR8(d + 128, tile_lo16(v));
      }
  const float lgn = n > 16 ? intel_sub_group_shuffle(lg[1], n - 17) : intel_sub_group_shuffle(lg[0], n - 1);
  __global uint* g = out + AB_G;
#pragma unroll
  for (int ib = 0; ib < 2; ++ib) {
    intel_sub_group_block_write(g + 16 * ib, as_uint(exp(lg[ib])));
    intel_sub_group_block_write(g + 32 + 16 * ib, as_uint(bt[ib]));
    intel_sub_group_block_write(g + 64 + 16 * ib, as_uint(16 * ib + ln < n ? exp(lgn - lg[ib]) : 0.0f));
  }
  intel_sub_group_block_write(g + 96, as_uint(exp(lgn)));
}
#else
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gdn_abt(__global const float* x, int C, int nk, int nv, int c00, int T, int nb, __global const uint* kq,
                      __global const float* ab, __global const float* dt_bias, __global const float* ssm_a,
                      __global uint* abt) {
  // (T and P, to turn them: written a row a sub-group, read a row a lane; A, out of the registers T needs)
  // (three updates: T's rows over A's, each written after its row of A was read, so 12 KB as with one)
#if GDN_STEPS == 1
#define LS_P GCH
#define LS_A (2 * GCH)
  __local float Ls[3 * GCH][GCH];
#else
#define LS_P GUP
#define LS_A 0
  __local float Ls[GUP + GCH][GUP];
#endif
  const int w = get_group_id(0), h = w % nv, b = w / nv, kh = h % nk, ln = get_sub_group_local_id();
  const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128;
  __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
  __global uint* out = abt + (size_t)(h * nb + b) * AB_REC;
  const float dtb = dt_bias[h], ssa = ssm_a[h];
#if GDN_STEPS == 1
  float lg[2], bt[2];  // (lane = token)
#pragma unroll
  for (int ib = 0; ib < 2; ++ib) {
    const int i = 16 * ib + ln;
    __global const float* g = ab + (size_t)(c0 + min(i, n - 1)) * 2 * nv;
    const float a = g[h] + dtb;
    lg[ib] = i < n ? GDN_EXPO((a > 20.0f ? a : log(1.0f + exp(a))) * ssa) : 0.0f;
    bt[ib] = i < n ? 1.0f / (1.0f + exp(-g[nv + h])) : 0.0f;
  }
  lg[0] = sub_group_scan_inclusive_add(lg[0]);
  lg[1] = sub_group_scan_inclusive_add(lg[1]) + intel_sub_group_shuffle(lg[0], 15);
#else
  float lgt, lg[NU], bt[NU];  // (lane = token; = update)
  {
    const float a = ab[(size_t)(c0 + min(ln, n - 1)) * (1 + GDN_STEPS) * nv + h] + dtb;
    lgt = sub_group_scan_inclusive_add(ln < n ? GDN_EXPO((a > 20.0f ? a : log(1.0f + exp(a))) * ssa) : 0.0f);
  }
#pragma unroll
  for (int ib = 0; ib < NU; ++ib) {
    const int i = 16 * ib + ln, t = UT(i);
    lg[ib] = intel_sub_group_shuffle(lgt, t);
    const float g = ab[(size_t)(c0 + min(t, n - 1)) * (1 + GDN_STEPS) * nv + (1 + UR(i)) * nv + h];
    bt[ib] = t < n ? 1.0f / (1.0f + exp(-g)) : 0.0f;
  }
#endif
#pragma unroll 1
  for (int rb = 0; rb < NU * 2; ++rb) {
#if GDN_STEPS == 1
    float8 ak[2] = {(float8)0.0f, (float8)0.0f}, aq[2] = {(float8)0.0f, (float8)0.0f};
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      float k[8], q[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = 8 * rb + r;
        const float on = i < n ? 1.0f : 0.0f;
        __global const float* row = x + (size_t)(c0 + min(i, n - 1)) * C + 16 * kb;
        k[r] = RDF(row + ko) * (on * GX_KS);
        q[r] = RDF(row + qo) * (on * GX_QS);
      }
      const float8 k8 = vload8(0, k), q8 = vload8(0, q);
      const short8 kh_ = tile_hi8(k8), kl_ = tile_lo8(k8), qh_ = tile_hi8(q8), ql_ = tile_lo8(q8);
#pragma unroll
      for (int cb = 0; cb < 2; ++cb) {
        const int8 bh = RD8(kr + KQ_K(kb, cb)), bl = RD8(kr + KQ_K(kb, cb) + 128);
        GX_MAD3(ak[cb], kh_, kl_, bh, bl);
        GX_MAD3(aq[cb], qh_, ql_, bh, bl);
      }
    }
#pragma unroll
    for (int cb = 0; cb < 2; ++cb) {
      float k[8], q[8];
      vstore8(ak[cb] * (1.0f / (GX_KS * GX_KS)), 0, k);
      vstore8(aq[cb] * (1.0f / (GX_QS * GX_KS)), 0, q);
      const int m = 16 * cb + ln;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int l = 8 * rb + r;
        // (the other lanes' values first, outside the conditions: a lane that skips one gives nothing there)
        const float lgl = intel_sub_group_shuffle(lg[l / 16], l % 16);
        const float btl = intel_sub_group_shuffle(bt[l / 16], l % 16);
        const float rr = m <= l && l < n ? exp(lgl - lg[cb]) : 0.0f;
        LWR(&Ls[LS_A + l][16 * cb], m < l ? btl * rr * k[r] : 0.0f);
        LWR(&Ls[LS_P + l][16 * cb], rr * q[r] * GX_PS);
      }
    }
#else
    // (A's 6 blocks of 8 rows, then P's 2: rows of k's updates, or of the tokens' q)
    float8 ak[NU] = {(float8)0.0f, (float8)0.0f, (float8)0.0f};
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      float k[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = 8 * rb + r, t = UT(i);
        k[r] = RDF(x + (size_t)(c0 + min(t, n - 1)) * C + UR(i) * nk * 128 + ko + 16 * kb) * (t < n ? GX_KS : 0.0f);
      }
      const float8 k8 = vload8(0, k);
      const short8 kh_ = tile_hi8(k8), kl_ = tile_lo8(k8);
#pragma unroll
      for (int cb = 0; cb < NU; ++cb) {
        const int8 bh = RD8(kr + KQ_K(kb, cb)), bl = RD8(kr + KQ_K(kb, cb) + 128);
        GX_MAD3(ak[cb], kh_, kl_, bh, bl);
      }
    }
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) {
      float k[8];
      vstore8(ak[cb] * (1.0f / (GX_KS * GX_KS)), 0, k);
      const int m = 16 * cb + ln;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int l = 8 * rb + r;
        const float lgl = intel_sub_group_shuffle(lg[l / 16], l % 16);
        const float btl = intel_sub_group_shuffle(bt[l / 16], l % 16);
        LWR(&Ls[LS_A + l][16 * cb], m < l && UT(l) < n ? btl * exp(lgl - lg[cb]) * k[r] : 0.0f);
      }
    }
#endif
  }
#if GDN_STEPS > 1
#pragma unroll 1
  for (int rb = 0; rb < NT * 2; ++rb) {
    float8 aq[NU] = {(float8)0.0f, (float8)0.0f, (float8)0.0f};
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      float q[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int t = 8 * rb + r;
        q[r] = RDF(x + (size_t)(c0 + min(t, n - 1)) * C + qo + 16 * kb) * (t < n ? GX_QS : 0.0f);
      }
      const float8 q8 = vload8(0, q);
      const short8 qh_ = tile_hi8(q8), ql_ = tile_lo8(q8);
#pragma unroll
      for (int cb = 0; cb < NU; ++cb) {
        const int8 bh = RD8(kr + KQ_K(kb, cb)), bl = RD8(kr + KQ_K(kb, cb) + 128);
        GX_MAD3(aq[cb], qh_, ql_, bh, bl);
      }
    }
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) {
      float q[8];
      vstore8(aq[cb] * (1.0f / (GX_QS * GX_KS)), 0, q);
      const int m = UT(16 * cb + ln);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int l = 8 * rb + r;
        const float lgl = intel_sub_group_shuffle(lgt, l);
        LWR(&Ls[LS_P + l][16 * cb], m <= l && l < n ? exp(lgl - lg[cb]) * q[r] * GX_PS : 0.0f);
      }
    }
  }
#endif
  // T = (I + A)^-1, unit lower triangular, row by row in registers
  barrier(CLK_LOCAL_MEM_FENCE);
  float tr[GUP][NU];  // (lane = column)
#pragma unroll
  for (int i = 0; i < GUP; ++i) {
#if GDN_STEPS == 1
    float t0 = ln == i ? 1.0f : 0.0f, t1 = ln + 16 == i ? 1.0f : 0.0f;
    const float a_[2] = {LRD(&Ls[LS_A + i][0]), LRD(&Ls[LS_A + i][16])};
#pragma unroll
    for (int p = 0; p < i; ++p) {
      const float a = -intel_sub_group_shuffle(a_[p / 16], p % 16);
      t0 = fma(a, tr[p][0], t0);
      if (p >= 16) t1 = fma(a, tr[p][1], t1);
    }
    tr[i][0] = t0;
    tr[i][1] = t1;
    LWR(&Ls[i][0], t0);
    LWR(&Ls[i][16], t1);
#else
    float t_[NU], a_[NU];
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) {
      t_[cb] = 16 * cb + ln == i ? 1.0f : 0.0f;
      a_[cb] = LRD(&Ls[LS_A + i][16 * cb]);
    }
#pragma unroll
    for (int p = 0; p < i; ++p) {
      const float a = -intel_sub_group_shuffle(a_[p / 16], p % 16);
#pragma unroll
      for (int cb = 0; cb <= p / 16; ++cb) t_[cb] = fma(a, tr[p][cb], t_[cb]);
    }
#pragma unroll
    for (int cb = 0; cb < NU; ++cb) {
      tr[i][cb] = t_[cb];
      LWR(&Ls[i][16 * cb], t_[cb]);
    }
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int tp = 0; tp < 2; ++tp)
#pragma unroll
    for (int ib = 0; ib < (tp ? NT : NU); ++ib)
#pragma unroll
      for (int lb = 0; lb < NU; ++lb) {
        const float16 v = vload16(lb, &Ls[tp * LS_P + 16 * ib + ln][0]);
        __global uint* d = out + tp * AB_P + (ib * NU + lb) * 256;
        WR8(d, tile_hi16(v));
        WR8(d + 128, tile_lo16(v));
      }
#if GDN_STEPS == 1
  const float lgn = n > 16 ? intel_sub_group_shuffle(lg[1], n - 17) : intel_sub_group_shuffle(lg[0], n - 1);
#else
  const float lgn = intel_sub_group_shuffle(lgt, n - 1);
#endif
#pragma unroll
  for (int ib = 0; ib < NU; ++ib) {
    intel_sub_group_block_write(out + AB_G + 16 * ib, as_uint(exp(lg[ib])));
    intel_sub_group_block_write(out + AB_B + 16 * ib, as_uint(bt[ib]));
    intel_sub_group_block_write(out + AB_W + 16 * ib, as_uint(UT(16 * ib + ln) < n ? exp(lgn - lg[ib]) : 0.0f));
  }
  intel_sub_group_block_write(out + AB_GN, as_uint(exp(lgn)));
#if GDN_STEPS > 1
  intel_sub_group_block_write(out + AB_GT, as_uint(exp(lgt)));
#endif
}
#undef LS_P
#undef LS_A
#endif

// The state rows a sub-group (ARC_GDN_ROWS, zero/xe2/engine_xe2.h): 8, or 4 with -DGS_R=4 (twice the sub-groups,
// each row's products and sums the same: DPAS at repeat count 4, tile_f16_r4)
#ifndef GS_R
#define GS_R 8
#endif
#if GS_R == 4
#define GSF float4
#define GSS short4
#define GS_VLOAD vload4
#define GS_VSTORE vstore4
#define GS_HI tile_hi4
#define GS_LO tile_lo4
#define GS_MAD3(acc, ah, al, bh, bl) TILE_MAD3(tile_f16_r4, acc, ah, al, bh, bl)
#elif GS_R == 8
#define GSF float8
#define GSS short8
#define GS_VLOAD vload8
#define GS_VSTORE vstore8
#define GS_HI tile_hi8
#define GS_LO tile_lo8
#define GS_MAD3 GX_MAD3
#else
#error "GS_R: 4 or 8"
#endif
// (a work-group: 16 sub-groups, or the 8 that hold all of a 64-row head at 8 rows each)
#if GDN_VD / GS_R < 16
#define GS_SG (GDN_VD / GS_R)
#else
#define GS_SG 16
#endif
#define GS_WGH (GDN_VD / GS_R / GS_SG)
#ifdef GS_SLM
#define GS_AS __local
#define GS_RD8 LRD8
#define GS_RDF LRD
#else
#define GS_AS __global
#define GS_RD8 RD8
#define GS_RDF RDF
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * GS_SG, 1, 1)))
__kernel void gdn_state(__global const float* x, int C, int nk, int nv, int c00, int T, int nb,
                        __global const uint* kq, __global const uint* abt, __global float* S, __global float* o) {
#ifdef GS_SLM
  // ARC_GDN_FAST bit 1 (-DGS_SLM): all 16 sub-groups cooperatively stage kr (48 KiB) and tr (8.5 KiB) once per block
  // into SLM (2 barriers/block, 16x fewer global reads) and schedule v-heads that share a k-head adjacently for L2/L1.
  __local uint lkq[KQ_REC];
  __local uint lab[AB_REC];
  const int w = get_group_id(0), sub = w % GS_WGH, hw = w / GS_WGH, rep = nv / nk;
  const int h = (nv % nk == 0 && rep > 1) ? ((hw % rep) * nk + (hw / rep)) : hw;
  const int sg = get_local_id(0) / 16, ln = get_sub_group_local_id(), kh = h % nk;
  const int j0 = sub * (GS_SG * GS_R) + sg * GS_R;
#else
  // (GS_R 4 and 128 rows: two work-groups a v-head, rows 0-63 and 64-127)
  const int h = get_group_id(0) / GS_WGH, sg = get_local_id(0) / 16, ln = get_sub_group_local_id(),
            j0 = get_group_id(0) % GS_WGH * (GS_SG * GS_R) + sg * GS_R, kh = h % nk;
#endif
  const int vo = (1 + GDN_STEPS) * nk * 128 + h * GDN_VD + j0;
  GSF st[8];  // (component r = row j0 + r, lane = key dim 16 kb + lane)
  __global float* sp = S + ((size_t)h * GDN_VD + j0) * 128;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    float v[GS_R];
#pragma unroll
    for (int r = 0; r < GS_R; ++r) v[r] = RDF(sp + r * 128 + kb * 16);
    st[kb] = GS_VLOAD(0, v);
  }
  for (int b = 0; b < nb; ++b) {
    const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0);
    __global const uint* gkr = kq + (size_t)(kh * nb + b) * KQ_REC;
    __global const uint* gtr = abt + (size_t)(h * nb + b) * AB_REC;
#ifdef GS_SLM
#pragma unroll
    for (int u = 0; u < 6; ++u) {
      const int idx = (sg * 6 + u) * 128;
      LWR8(lkq + idx, RD8(gkr + idx));
    }
    LWR8(lab + sg * 128, RD8(gtr + sg * 128));
    if (sg < 8) LWR(lab + AB_G + sg * 16, RDF(gtr + AB_G + sg * 16));
    barrier(CLK_LOCAL_MEM_FENCE);
    GS_AS const uint* kr = lkq;
    GS_AS const uint* tr = lab;
#else
    GS_AS const uint* kr = gkr;
    GS_AS const uint* tr = gtr;
#endif
    GSF pk[NU], pq[NT];
#pragma unroll
    for (int ib = 0; ib < NU; ++ib) pk[ib] = (GSF)0.0f;
#pragma unroll
    for (int ib = 0; ib < NT; ++ib) pq[ib] = (GSF)0.0f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {  // S K^T, S Q^T
      const GSS sh = GS_HI(st[kb]), sl = GS_LO(st[kb]);
#pragma unroll
      for (int ib = 0; ib < NU; ++ib) {
        const int8 kh_ = GS_RD8(kr + KQ_K(kb, ib)), kl_ = GS_RD8(kr + KQ_K(kb, ib) + 128);
        int8 qh_, ql_;
        if (ib < NT) qh_ = GS_RD8(kr + KQ_Q(kb, ib)), ql_ = GS_RD8(kr + KQ_Q(kb, ib) + 128);
        GS_MAD3(pk[ib], sh, sl, kh_, kl_);
        if (ib < NT) GS_MAD3(pq[ib], sh, sl, qh_, ql_);
      }
    }
    float G[NU];
    GSF et[NU], dt[NU], o2[NT];
#pragma unroll
    for (int ib = 0; ib < NU; ++ib) dt[ib] = (GSF)0.0f;
#pragma unroll
    for (int ib = 0; ib < NT; ++ib) o2[ib] = (GSF)0.0f;
#pragma unroll
    for (int ib = 0; ib < NU; ++ib) {  // E^T = beta (v - G S K^T)
      const int i = 16 * ib + ln, t = UT(i);
      G[ib] = GS_RDF(tr + AB_G + 16 * ib);
      const GSF v = t < n ? GS_VLOAD(0, x + (size_t)(c0 + t) * C + UR(i) * nv * GDN_VD + vo) : (GSF)0.0f;
      et[ib] = GS_RDF(tr + AB_B + 16 * ib) * (v - G[ib] * (1.0f / GX_KS) * pk[ib]) * GX_ES;
    }
#pragma unroll
    for (int lb = 0; lb < NU; ++lb) {  // D^T = E^T T^T (scaled by GX_ES)
      const GSS eh = GS_HI(et[lb]), el = GS_LO(et[lb]);
#pragma unroll
      for (int ib = lb; ib < NU; ++ib) {  // (T is lower triangular: its blocks above the diagonal are zero, and P's)
        const int8 th = GS_RD8(tr + (ib * NU + lb) * 256), tl = GS_RD8(tr + (ib * NU + lb) * 256 + 128);
        GS_MAD3(dt[ib], eh, el, th, tl);
      }
    }
#pragma unroll
    for (int lb = 0; lb < NU; ++lb) {  // D^T P^T
      const GSS dh = GS_HI(dt[lb]), dl = GS_LO(dt[lb]);
#pragma unroll
      for (int ib = lb / GDN_STEPS; ib < NT; ++ib) {
        const int8 ph = GS_RD8(tr + AB_P + (ib * NU + lb) * 256), pl = GS_RD8(tr + AB_P + (ib * NU + lb) * 256 + 128);
        GS_MAD3(o2[ib], dh, dl, ph, pl);
      }
    }
    GSS wh[NU], wl[NU];
#pragma unroll
    for (int ib = 0; ib < NU; ++ib) {  // O^T = G S Q^T + D^T P^T; the deltas weighted for the state
      if (ib < NT) {
        const int i = 16 * ib + ln;
        const float gt = GDN_STEPS == 1 ? G[ib] : GS_RDF(tr + AB_GT + 16 * ib);
        const GSF y = gt * (1.0f / GX_QS) * pq[ib] + o2[ib] * (1.0f / (GX_ES * GX_PS));
        if (i < n) GS_VSTORE(y, 0, o + (size_t)(c0 + i) * nv * GDN_VD + h * GDN_VD + j0);
      }
      const GSF d = dt[ib] * GS_RDF(tr + AB_W + 16 * ib);
      wh[ib] = GS_HI(d);
      wl[ib] = GS_LO(d);
    }
    const float gn = GS_RDF(tr + AB_GN);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {  // S = G_n S + D_w^T K
      GSF up = (GSF)0.0f;
#pragma unroll
      for (int lb = 0; lb < NU; ++lb) {
        GS_AS const uint* d = kr + KQ_KT + (kb * NU + lb) * 256;
        const int8 bh = GS_RD8(d), bl = GS_RD8(d + 128);
        GS_MAD3(up, wh[lb], wl[lb], bh, bl);
      }
      st[kb] = gn * st[kb] + up * (1.0f / (GX_ES * GX_KS));
    }
#ifdef GS_SLM
    if (b + 1 < nb) barrier(CLK_LOCAL_MEM_FENCE);
#endif
  }
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    float v[GS_R];
    GS_VSTORE(st[kb], 0, v);
#pragma unroll
    for (int r = 0; r < GS_R; ++r) intel_sub_group_block_write((__global uint*)(sp + r * 128 + kb * 16), as_uint(v[r]));
  }
}
