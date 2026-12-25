// The DeltaNet of a prompt chunk with its small products made ahead (ARC_GDN_AHEAD, zero/xe2/engine_xe2.h gdna_run;
// timed without a model by bench/pp_kit.cpp). gdn_chunk_x's rule and symbols (gdn_x.cl), in three launches; behind
// gemm/tile.h.cl as that file is. There, each block of 32 tokens waits while one sub-group solves T = (I + A)^-1
// through ~1,000 local-memory reads that depend on each other; the state needs the blocks in order, A, P and T don't:
//   gdn_kq     a k-head and block a work-group: its k and q rows as DPAS operands (f16 hi / lo), k's transposed too
//   gdn_abt    a v-head and block a work-group: the gates, A = K K^T, P = Q K^T, T
//   gdn_state  a v-head a work-group of 16 sub-groups, 8 state rows each: the blocks in order, no barrier (-DGS_R=4:
//              4 rows each, two work-groups a v-head)
// 16 lanes; -DGDN_XMX_EMU: DPAS emulated. Not bit for bit gdn_recur's: the sums in another order, f16 pairs (~22 bits).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define GCH 32
#define GX_MAD3(acc, ah, al, bh, bl) TILE_MAD3(tile_f16_r8, acc, ah, al, bh, bl)
#define GX_KS 16.0f
#define GX_QS 1024.0f
#define GX_PS 64.0f
#define GX_ES 16.0f
// Records, in uints (a block read of 8 at 16 lanes: 128).
// kq [k-head][block]: [kb][ib] K hi, K lo, Q hi, Q lo (lane = token), then [kb][lb] K^T hi, lo (lane = key dim)
#define KQ_REC 12288
#define KQ_KT 8192
// abt [v-head][block]: [ib][lb] T hi, lo, then P hi, lo (lane = row); then rows of 16 floats: G, beta, the state's
// weight of each delta (two rows each), G_n
#define AB_REC 2176
#define AB_P 1024
#define AB_G 2048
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
  const int n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128;
  __global uint* r = kq + (size_t)(kh * nb + b) * KQ_REC;
#pragma unroll 1
  for (int ib = 0; ib < 2; ++ib) {
    const int i = 16 * ib + ln;
    const float on = i < n ? 1.0f : 0.0f;
    __global const float* row = x + (size_t)(c0 + min(i, n - 1)) * C;
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      const float16 k = vload16(kb, row + ko) * (on * GX_KS), q = vload16(kb, row + qo) * (on * GX_QS);
      __global uint* d = r + (kb * 2 + ib) * 512;
      WR8(d, tile_hi16(k));
      WR8(d + 128, tile_lo16(k));
      WR8(d + 256, tile_hi16(q));
      WR8(d + 384, tile_lo16(q));
    }
  }
#pragma unroll 1
  for (int lb = 0; lb < 2; ++lb)
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      float v[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) {
        const int i = 16 * lb + l;
        v[l] = RDF(x + (size_t)(c0 + min(i, n - 1)) * C + ko + 16 * kb) * (i < n ? GX_KS : 0.0f);
      }
      const float16 k = vload16(0, v);
      __global uint* d = r + KQ_KT + (kb * 2 + lb) * 256;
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
  __local float Ls[3][GCH][GCH];
  const int w = get_group_id(0), h = w % nv, b = w / nv, kh = h % nk, ln = get_sub_group_local_id();
  const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128;
  __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
  __global uint* out = abt + (size_t)(h * nb + b) * AB_REC;
  const float dtb = dt_bias[h], ssa = ssm_a[h];
  float lg[2], bt[2];  // (lane = token)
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
#pragma unroll 1
  for (int rb = 0; rb < 4; ++rb) {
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
        const int8 bh = RD8(kr + (kb * 2 + cb) * 512), bl = RD8(kr + (kb * 2 + cb) * 512 + 128);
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
        LWR(&Ls[2][l][16 * cb], m < l ? btl * rr * k[r] : 0.0f);
        LWR(&Ls[1][l][16 * cb], rr * q[r] * GX_PS);
      }
    }
  }
  // T = (I + A)^-1, unit lower triangular, row by row in registers
  barrier(CLK_LOCAL_MEM_FENCE);
  float tr[GCH][2];  // (lane = column)
#pragma unroll
  for (int i = 0; i < GCH; ++i) {
    float t0 = ln == i ? 1.0f : 0.0f, t1 = ln + 16 == i ? 1.0f : 0.0f;
    const float a_[2] = {LRD(&Ls[2][i][0]), LRD(&Ls[2][i][16])};
#pragma unroll
    for (int p = 0; p < i; ++p) {
      const float a = -intel_sub_group_shuffle(a_[p / 16], p % 16);
      t0 = fma(a, tr[p][0], t0);
      if (p >= 16) t1 = fma(a, tr[p][1], t1);
    }
    tr[i][0] = t0;
    tr[i][1] = t1;
    LWR(&Ls[0][i][0], t0);
    LWR(&Ls[0][i][16], t1);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int tp = 0; tp < 2; ++tp)
#pragma unroll
    for (int ib = 0; ib < 2; ++ib)
#pragma unroll
      for (int lb = 0; lb < 2; ++lb) {
        const float16 v = vload16(lb, &Ls[tp][16 * ib + ln][0]);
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
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gdn_state(__global const float* x, int C, int nk, int nv, int c00, int T, int nb,
                        __global const uint* kq, __global const uint* abt, __global float* S, __global float* o) {
#ifdef GS_SLM
  // ARC_GDN_FAST bit 1 (-DGS_SLM): all 16 sub-groups cooperatively stage kr (48 KiB) and tr (8.5 KiB) once per block
  // into SLM (2 barriers/block, 16x fewer global reads) and schedule v-heads that share a k-head adjacently for L2/L1.
  __local uint lkq[KQ_REC];
  __local uint lab[AB_REC];
  const int w = get_group_id(0), sub = w % (8 / GS_R), hw = w / (8 / GS_R), rep = nv / nk;
  const int h = (nv % nk == 0 && rep > 1) ? ((hw % rep) * nk + (hw / rep)) : hw;
  const int sg = get_local_id(0) / 16, ln = get_sub_group_local_id(), j0 = sub * (16 * GS_R) + sg * GS_R, kh = h % nk;
#else
  // (GS_R 4: two work-groups a v-head, rows 0-63 and 64-127)
  const int h = get_group_id(0) / (8 / GS_R), sg = get_local_id(0) / 16, ln = get_sub_group_local_id(),
            j0 = get_group_id(0) % (8 / GS_R) * (16 * GS_R) + sg * GS_R, kh = h % nk;
#endif
  const int vo = 2 * nk * 128 + h * 128 + j0;
  GSF st[8];  // (component r = row j0 + r, lane = key dim 16 kb + lane)
  __global float* sp = S + ((size_t)h * 128 + j0) * 128;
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
    GS_AS const uint* gr = tr + AB_G;
    GSF pk[2] = {(GSF)0.0f, (GSF)0.0f}, pq[2] = {(GSF)0.0f, (GSF)0.0f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {  // S K^T, S Q^T
      const GSS sh = GS_HI(st[kb]), sl = GS_LO(st[kb]);
#pragma unroll
      for (int ib = 0; ib < 2; ++ib) {
        GS_AS const uint* d = kr + (kb * 2 + ib) * 512;
        const int8 kh_ = GS_RD8(d), kl_ = GS_RD8(d + 128), qh_ = GS_RD8(d + 256), ql_ = GS_RD8(d + 384);
        GS_MAD3(pk[ib], sh, sl, kh_, kl_);
        GS_MAD3(pq[ib], sh, sl, qh_, ql_);
      }
    }
    float G[2];
    GSF et[2], dt[2] = {(GSF)0.0f, (GSF)0.0f}, o2[2] = {(GSF)0.0f, (GSF)0.0f};
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {  // E^T = beta (v - G S K^T)
      const int i = 16 * ib + ln;
      G[ib] = GS_RDF(gr + 16 * ib);
      const GSF v = i < n ? GS_VLOAD(0, x + (size_t)(c0 + i) * C + vo) : (GSF)0.0f;
      et[ib] = GS_RDF(gr + 32 + 16 * ib) * (v - G[ib] * (1.0f / GX_KS) * pk[ib]) * GX_ES;
    }
#pragma unroll
    for (int lb = 0; lb < 2; ++lb) {  // D^T = E^T T^T (scaled by GX_ES)
      const GSS eh = GS_HI(et[lb]), el = GS_LO(et[lb]);
#pragma unroll
      for (int ib = lb; ib < 2; ++ib) {  // (T and P are lower triangular: block (0, 1) is zero)
        const int8 th = GS_RD8(tr + (ib * 2 + lb) * 256), tl = GS_RD8(tr + (ib * 2 + lb) * 256 + 128);
        GS_MAD3(dt[ib], eh, el, th, tl);
      }
    }
#pragma unroll
    for (int lb = 0; lb < 2; ++lb) {  // D^T P^T
      const GSS dh = GS_HI(dt[lb]), dl = GS_LO(dt[lb]);
#pragma unroll
      for (int ib = lb; ib < 2; ++ib) {
        const int8 ph = GS_RD8(tr + AB_P + (ib * 2 + lb) * 256), pl = GS_RD8(tr + AB_P + (ib * 2 + lb) * 256 + 128);
        GS_MAD3(o2[ib], dh, dl, ph, pl);
      }
    }
    GSS wh[2], wl[2];
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {  // O^T = G S Q^T + D^T P^T; the deltas weighted for the state
      const int i = 16 * ib + ln;
      const GSF y = G[ib] * (1.0f / GX_QS) * pq[ib] + o2[ib] * (1.0f / (GX_ES * GX_PS));
      if (i < n) GS_VSTORE(y, 0, o + (size_t)(c0 + i) * nv * 128 + h * 128 + j0);
      const GSF d = dt[ib] * GS_RDF(gr + 64 + 16 * ib);
      wh[ib] = GS_HI(d);
      wl[ib] = GS_LO(d);
    }
    const float gn = GS_RDF(gr + 96);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {  // S = G_n S + D_w^T K
      GSF up = (GSF)0.0f;
#pragma unroll
      for (int lb = 0; lb < 2; ++lb) {
        GS_AS const uint* d = kr + KQ_KT + (kb * 2 + lb) * 256;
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
