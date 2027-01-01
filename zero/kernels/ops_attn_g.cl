// Part of the non-GEMM kernels (zero/kernels/ops*.cl, KernelParts in zero/clrt.h): built after the parts before
// it, whose definitions it uses. The float attention of Qwen3 dense and Nemotron-H (attn_prep_g, attn_fa_g / _gc / _gh,
// rope_table).

// RoPE angles of rows pos0 .. pos0 + M_valid - 1 (head size hd): rt[m][i] = (cos, sin) of theta = pos * base^(-2i/hd),
// once per forward pass instead of in every layer. grid (hd / 2, M_valid).
__kernel void rope_table(__global float2* rt, int hd, int pos0, float theta_base) {
  const int fi = get_global_id(0), m = get_global_id(1);
  const float theta = (float)(pos0 + m) * pow(theta_base, -2.0f * (float)fi / (float)hd);
  rt[(size_t)m * (hd / 2) + fi] = (float2)(cos(theta), sin(theta));
}

// n (a multiple of 8) consecutive floats into a register array with 32-byte vector loads: a lane's run of a row
// read as one access instead of n scalar ones (same values; the per-lane runs are 64-128 bytes apart, so scalar
// loads touched 16 cache lines per instruction)
#define LOADF(dst, p, n)                                                                  \
  _Pragma("unroll") for (int c_ = 0; c_ < (n) / 8; ++c_) {                              \
    const float8 t_ = vload8(0, (p) + 8 * c_);                                          \
    (dst)[8 * c_] = t_.s0; (dst)[8 * c_ + 1] = t_.s1; (dst)[8 * c_ + 2] = t_.s2;         \
    (dst)[8 * c_ + 3] = t_.s3; (dst)[8 * c_ + 4] = t_.s4; (dst)[8 * c_ + 5] = t_.s5;     \
    (dst)[8 * c_ + 6] = t_.s6; (dst)[8 * c_ + 7] = t_.s7;                               \
  }
// Attention inputs for one (token, head) per sub-group: RMS norm per head (weighted for q and k), NEOX RoPE over all
// HD dims with the angles of rt (rope_table of these rows; theta_base <= 0: no RoPE), V as projected. The f32 query
// goes to qf [M][nh][HD], the float K / V rows to kc / vc [kv head][cap][HD], slot = pos % cap (attn_fa_g reads them).
// Lane l holds dims [VPL*l, VPL*l + VPL). qkv rows: [q nh*HD | k nkv*HD | v nkv*HD].
// -DNO_QKNORM: q and k as projected, the positions kept; -DROPE_NORM: RoPE on consecutive pairs (2i, 2i + 1), angle i
// (Nanbeige4.3's; the names and the rotation of attn_prep's sized forms, ops_attn.cl).
// grid (16*(nh+nkv), M), local (16, 1).
#if defined(ROPE_NORM) && defined(HD) && HD < 128
#error "attn_prep_g: -DROPE_NORM reads 4 pairs a lane or more, heads of 128 dims on"
#endif
#define VPL (HD / 16)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_prep_g(__global const float* qkv, int ldq, int nh, int nkv, __global const float* qn,
                          __global const float* kn, int M_valid, int pos0, float eps, float theta_base, float q_scale,
                          int cap, __global const float2* rt, __global float* qf, __global KC_T* kc,
                          __global VC_T* vc) {
  const int m = get_global_id(1), hs = get_global_id(0) / SG, lane = get_sub_group_local_id();
  if (m >= M_valid) return;
  const bool isq = hs < nh;
  const int kvh = hs - nh, pos = pos0 + m;
  __global const float* row = qkv + (size_t)m * ldq;
  __global const float* src = isq ? row + (size_t)hs * HD : row + (size_t)(nh + kvh) * HD;
  float v[VPL];
  LOADF(v, src + VPL * lane, VPL)
#ifndef PREP_PLAIN  // (-DPREP_PLAIN: q, k and v as projected, no norms and no positions: Nemotron-H)
  // (norm weights, RoPE pairs and table in pieces of 8: whole-row copies spilled 4.6 KB per thread at HD 512)
#define PRP (VPL < 8 ? VPL : 8)
#ifndef NO_QKNORM
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < VPL; ++i) ss += v[i] * v[i];
  ss = sub_group_reduce_add(ss);
  const float r = rsqrt(ss / HD + eps);
  __global const float* nw = isq ? qn : kn;
#pragma unroll
  for (int c0 = 0; c0 < VPL; c0 += PRP) {
    float nwv[PRP];
    LOADF(nwv, nw + VPL * lane + c0, PRP)
#pragma unroll
    for (int i = 0; i < PRP; ++i) v[c0 + i] *= r * nwv[i];
  }
#endif
#ifdef ROPE_NORM
  if (theta_base > 0.0f) {  // (uniform; dims 2i and 2i + 1 are both in this lane, the table's row as wide as the head)
  __global const float* rtl = (__global const float*)(rt + (size_t)m * (HD / 2)) + VPL * lane;
#pragma unroll
  for (int c0 = 0; c0 < VPL; c0 += PRP) {
    float rtv[PRP];
    LOADF(rtv, rtl + c0, PRP)
#pragma unroll
    for (int i = 0; i < PRP; i += 2) {
      const float a = v[c0 + i], b = v[c0 + i + 1];
      const float c = rtv[i], sn = rtv[i + 1];
      v[c0 + i] = a * c - b * sn;
      v[c0 + i + 1] = a * sn + b * c;
    }
  }
  }
#else
  // NEOX RoPE: element e pairs with e +- HD/2, which lives in lane l ^ 8
  if (theta_base > 0.0f) {  // (uniform)
  __global const float* rtl = (__global const float*)(rt + (size_t)m * (HD / 2) + (VPL * lane) % (HD / 2));
#pragma unroll
  for (int c0 = 0; c0 < VPL; c0 += PRP) {
    float pv[PRP], rtv[2 * PRP];  // this lane's (cos, sin) pairs: angles (VPL * lane) % (HD / 2) + c0 ..
#pragma unroll
    for (int i = 0; i < PRP; ++i) pv[i] = intel_sub_group_shuffle_xor(v[c0 + i], 8);
    LOADF(rtv, rtl + 2 * c0, 2 * PRP)
#pragma unroll
    for (int i = 0; i < PRP; ++i) {
      const int e = VPL * lane + c0 + i;
      const float c = rtv[2 * i], sn = rtv[2 * i + 1];
      v[c0 + i] = e < HD / 2 ? v[c0 + i] * c - pv[i] * sn : v[c0 + i] * c + pv[i] * sn;
    }
  }
  }
#endif
#undef PRP
#endif
  if (isq) {
    __global float* qd = qf + ((size_t)m * nh + hs) * HD + VPL * lane;
#pragma unroll
    for (int i = 0; i < VPL; ++i) qd[i] = v[i] * q_scale;
    return;
  }
  const size_t at = ((size_t)kvh * cap + pos % cap) * HD + VPL * lane;
#pragma unroll
  for (int i = 0; i < VPL; ++i) KST1(v[i], kc + at + i);
  float raw[VPL];
  LOADF(raw, row + (size_t)(nh + nkv + kvh) * HD + VPL * lane, VPL)
#pragma unroll
  for (int i = 0; i < VPL; ++i) VST1(raw[i], vc + at + i);
}

// -DFA_SETS: a row's keys are a list of two sets (zero/gemm/strategies/attn_float_sets.h), one row of K for K and V
// alike: first the last win positions up to the row's own, in order (from position pn on in kn, this pass's rows;
// before it in kc, a ring of cap rows: slot = position % cap), then nsel[t] rows of k2, the indices sel[t][..]. The
// forms below take blocks of 16 of the list from its start, with lo .. hi its first and last index. sinks: a score a
// head whose key has no value. The scores times 1 / sqrt(HD). The output: its last nrot values rotated back as
// adjacent pairs by the row's angles (tab row t + toff: (cos, sin) of nrot / 2 frequencies), stored in groups of hpo
// heads: out [head / hpo][Mp rows][hpo][HD]. K_I8: the rows in int8.
// -DFA_KV: the first set alone, K and V in rows of their own, each row the values of its nkv heads side by side
// (kc / vc the rings, kn / vn this pass's rows), a row inside the span nc_lo .. nc_hi reading up to nc_hi; no sinks,
// the output as without FA_SETS (the DFlash2 drafter's block). -DFA_BLOCK_WIN: every row reads from where the
// launch's first row does (DSpark's block)
#ifdef FA_SETS
#ifndef FA_KV
#define FA_SECOND  // (the second set, the sinks, the output's rotation and groups)
#endif
// (K_I8: a row is HD int8 values, then HD / 128 floats, the scale of each 128 values)
#ifdef K_I8
#define FA_KST (HD + HD / 32)  // (elements from a key row to the next)
#define FA_KSC(row, e) (((__global const float*)((row) + HD))[(e) / 128])
#define FA_LDI(n, p) convert_float##n(vload##n(0, p))
#define FA_LDP(n, row, e) (FA_LDI(n, (row) + (e)) * FA_KSC(row, e))  // (values e .. e + n - 1 of a key row, as V)
#define FAK16(p, c) FA_LDP(16, p, 16 * (c))
#else
#define FA_KST HD
#define FAK16(p, c) KLD16((p) + 16 * (c))
#ifdef K_F16
#define FA_LDN(n, p) vload_half##n(0, p)
#else
#define FA_LDN(n, p) vload##n(0, p)
#endif
#define FA_LDP(n, row, e) FA_LDN(n, (row) + (e))
#endif
#define FA_SC *rsqrt((float)HD)
#ifdef FA_KV
#if defined(K_I8) || defined(K_F16)
#error "FA_KV: f32 rows"
#endif
#define FA_SET_ARGS , __global const float* kn, __global const float* vn, int pn, int nc_lo, int nc_hi
#ifdef FA_BLOCK_WIN
#define FA_KV_FROM(p) pos0
#else
#define FA_KV_FROM(p) (p)
#endif
#define FA_SET_LIST(t)                                                                             \
  const int set_p = pos0 + (t), set_s0 = win > 0 ? max(0, FA_KV_FROM(set_p) - win + 1) : 0;        \
  const int set_hi = ((set_p >= nc_lo && set_p <= nc_hi) ? nc_hi : set_p) - set_s0;
inline __global const float* fa_kv_row(int p, int pn, __global const float* ring, int cap, __global const float* rows,
                                       int nkv, int g) {
  return (p >= pn ? rows + (size_t)(p - pn) * nkv * HD : ring + (size_t)(p % cap) * nkv * HD) + g * HD;
}
#define FA_SET_ROW(i) fa_kv_row(set_s0 + (i), pn, kc, cap, kn, nkv, g)
#define FA_SET_VROW(i) fa_kv_row(set_s0 + (i), pn, (__global const float*)vc, cap, vn, nkv, g)
#else
#define FA_SET_VROW(i) FA_SET_ROW(i)
#define FA_SET_ARGS                                                                                                 \
  , __global const KC_T* kn, int pn, __global const KC_T* k2, __global const int* sel, __global const int* nsel,    \
      int use2, int ldsel, __global const float* sinks, __global const float2* tab, int nrot, int toff, int hpo,    \
      int Mp
inline __global const KC_T* fa_set_row(int i, int s0, int nw, int pn, __global const KC_T* kc, int cap,
                                       __global const KC_T* kn, __global const KC_T* k2, __global const int* selr) {
  if (i >= nw) return k2 + (size_t)selr[i - nw] * FA_KST;
  const int p = s0 + i;
  return p >= pn ? kn + (size_t)(p - pn) * FA_KST : kc + (size_t)(p % cap) * FA_KST;
}
// (row t's list: its first position, how many recent keys, and the last index)
#define FA_SET_LIST(t)                                                                                      \
  const int set_s0 = max(0, pos0 + (t) - win + 1), set_nw = pos0 + (t) - set_s0 + 1;                        \
  const int set_hi = set_nw + (use2 ? nsel[t] : 0) - 1;                                                     \
  __global const int* set_sel = sel + (size_t)(t) * ldsel;
#define FA_SET_ROW(i) fa_set_row(i, set_s0, set_nw, pn, kc, cap, kn, k2, set_sel)
// values e0 .. e0 + n - 1 (n even) of head h's output for row t
inline void fa_set_store(const float* o, int n, int e0, int h, int t, __global const float2* tab, int nrot, int toff,
                         int hpo, int Mp, __global float* out) {
  __global float* d = out + ((size_t)(h / hpo) * Mp + t) * (hpo * HD) + (h % hpo) * HD + e0;
  const int r0 = HD - nrot;
#pragma unroll
  for (int i = 0; i < n; i += 2) {
    float a = o[i], b = o[i + 1];
    if (e0 + i >= r0) {
      const float2 cs = tab[(size_t)(t + toff) * (nrot / 2) + (e0 + i - r0) / 2];
      const float x = a, y = b;
      a = x * cs.x + y * cs.y;
      b = -x * cs.y + y * cs.x;
    }
    d[i] = a;
    d[i + 1] = b;
  }
}
#endif  // FA_KV
#else
#define FA_SET_ARGS
#define FA_LDP(n, p, e) VLD##n(p)  // (p: the value's place already)
#define FAK16(p, c) KLD16((p) + 16 * (c))
#define FA_SC
#endif

#ifdef FA_RING_STORE
// The recent keys' ring after a pass: positions max(pos, pos + T - W) .. pos + T - 1 of this pass's rows into slots
// p % W, rows of KS elements. grid (KS, min(T, W)).
__kernel void fa_ring_store(__global const KC_T* rows, __global KC_T* ring, int W, int KS, int pos, int T) {
  const int d = get_global_id(0), p = max(pos, pos + T - W) + get_global_id(1);
  ring[(size_t)(p % W) * KS + d] = rows[(size_t)(p - pos) * KS + d];
}
#endif

// The attention in float (QUEUE F21.3): f32 queries (qf [M][nh][HD]) against f16 K / V rows
// (kc / vc [kv head][cap][HD], slot = position % cap, written by attn_prep_g), f32 scores, softmax and P.V; the
// 1/sqrt(d) in the query already. Query position p0 + m sees the keys lo .. hi: lo = p - win + 1 (win > 0, sliding) or
// 0, hi = p. Each row is computed alone (its result does not depend on the other rows of the launch): verification
// rows equal single tokens. One sub-group per (GQ q heads of one kv head, row); keys in blocks of 16, lane = key for
// the scores, lane = 16 dims per 256 for P.V
// (head 128: 8 dims per lane).
// grid (16, nh / GQ, M), local (16, 1, 1).
// -DFA_ROWS=R (prompt chunks): a work-group of R consecutive rows, one sub-group each as above, loads every block of
// 16 keys and values once into local memory for all of them (each row read them all from global memory before:
// 4K-token prompt 14.7 s of attention); a row still takes exactly its own blocks with the same arithmetic, so the
// results are bit for bit those of R = 1. grid (16, nh / GQ, ceil(M / R) * R), local (16, 1, R).
#ifdef FA_G
#if HD >= 256
#define FDC (HD / 256)  // 256-dim chunks of a row, 16 dims per lane each
#define FVW 16
#define FVT float16
#define FVLOAD_H(p) VLD16(p)
#define FVSTORE vstore16
#else  // (head 128: one chunk, 8 dims per lane)
#define FDC 1
#define FVW 8
#define FVT float8
#define FVLOAD_H(p) VLD8(p)
#define FVSTORE vstore8
#endif
// -DFA_SPLIT (generation / verification, <= 8 rows): flash-decoding. A row's key blocks are cut into splits of at
// least FA_BPS blocks, at most FA_SMAX of them, a function of that row's own range only (so a row gives the same
// result alone and in a verification launch); each split runs the loop below over its blocks and writes its
// unnormalized output, its max and its sum to part, and attn_fa_gc combines them. One row alone used to be 8
// sub-groups scanning every key: 26B at 14K context, 142 ms of attention per token.
#ifndef FA_SMAX
#define FA_SMAX 64
#define FA_BPS 8
#endif
inline void fa_split_range(int lo, int hi, int sp, int* b0, int* b1) {  // blocks [b0, b1) of split sp (empty: b0 >= b1)
  const int nb = hi / 16 - lo / 16 + 1, ns = min(FA_SMAX, (nb + FA_BPS - 1) / FA_BPS), per = (nb + ns - 1) / ns;
  *b0 = lo / 16 + sp * per;
  *b1 = min(lo / 16 + (sp + 1) * per, hi / 16 + 1);
}
#ifndef FA_ROWS
#define FA_ROWS 1
#endif
#ifdef FA_SETS
#if !defined(FA_SPLIT) || FA_ROWS > 1
#error "attn_fa_g -DFA_SETS: the split form only"
#endif
#define FVLOAD_AT(row, e) FA_LDP(FVW, row, (e) + FVW * lane)
#else
#define FVLOAD_AT(p, e) FVLOAD_H((p) + (e))
#endif
#if FA_ROWS > 1 && defined(K_F16)
#error "FA_ROWS copies f32 K rows as 32-bit words: not with K_F16"
#endif
#if FA_ROWS > 1
#define FA_KS (HD + 1)  // (a key's row stride in local memory: lane = key reads without bank conflicts)
#define FA_KW uint
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_fa_g(__global const float* qf, __global const KC_T* kc, __global const VC_T* vc, int cap, int nh,
                        int nkv, int pos0, int M_valid, __global float* out, int win
#ifdef FA_SPLIT
                        , int sgrid, __global float* part
#endif
                        FA_SET_ARGS
                        ) {
  const int lane = get_sub_group_local_id();
#ifdef FA_SPLIT
  const int hg = get_global_id(1), m = get_global_id(2) / sgrid, sp = get_global_id(2) % sgrid;
#else
  const int hg = get_global_id(1), m = get_global_id(2);
#endif
#if FA_ROWS > 1
  __local FA_KW sk[16 * FA_KS];
  __local VC_RAW sv[16 * HD];
  const int mr = min(m, M_valid - 1);  // (rows past the launch take part in the loads; nothing is stored for them)
#else
  if (m >= M_valid) return;
  const int mr = m;
#endif
  const int pos = pos0 + mr, g = (hg * GQ) / (nh / nkv);
#ifdef FA_SETS
  FA_SET_LIST(mr)
  const int lo = 0, hi = set_hi;
#else
  const int lo = win > 0 ? max(0, pos - win + 1) : 0;
  const int hi = pos;
#endif
  __global const float* qp = qf + ((size_t)mr * nh + hg * GQ) * HD;
  __global const KC_T* kb = kc + (size_t)g * cap * HD;
  __global const VC_T* vb = vc + (size_t)g * cap * HD;
  FVT o[GQ][FDC];
  float mx[GQ], lp[GQ];
#pragma unroll
  for (int r = 0; r < GQ; ++r) {
    mx[r] = -INFINITY;
    lp[r] = 0.0f;
#pragma unroll
    for (int c = 0; c < FDC; ++c) o[r][c] = 0.0f;
#ifdef FA_SECOND  // (the sink: in the first split, exp(sink - mx) = 1 in lane 0's sum)
    if (sp == 0) {
      mx[r] = sinks[hg * GQ + r];
      lp[r] = lane == 0 ? 1.0f : 0.0f;
    }
#endif
  }
#if FA_ROWS > 1
  // the work-group's blocks: its first row's lo to its last row's hi (both grow with the position)
  const int m0 = get_group_id(2) * FA_ROWS, m1 = min(m0 + FA_ROWS, M_valid) - 1, q0 = pos0 + m0, q1 = pos0 + m1;
  const int blo = (win > 0 ? max(0, q0 - win + 1) : 0) / 16, bhi = q1 / 16;
  const int tid = get_local_id(2) * 16 + lane;
  for (int b = blo; b <= bhi; ++b) {
    barrier(CLK_LOCAL_MEM_FENCE);
    // (cap is a multiple of 16: a block's 16 keys are 16 consecutive slots, one modulo per block)
    const int bslot = (b * 16) % cap;
    for (int i = tid; i < 16 * HD; i += 16 * FA_ROWS) {
      const int kk = i / HD, d = i % HD;
      const size_t at = (size_t)(bslot + kk) * HD + d;
      sk[kk * FA_KS + d] = ((__global const FA_KW*)kb)[at];
      sv[kk * HD + d] = ((__global const VC_RAW*)vb)[at];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b < lo / 16 || b > hi / 16) continue;  // (uniform over the sub-group: its row's own blocks only)
#elif defined(FA_SPLIT)
  int bs0, bs1;
  fa_split_range(lo, hi, sp, &bs0, &bs1);
  if (bs0 >= bs1) return;  // (a split past this row's)
  for (int b = bs0; b < bs1; ++b) {
#else
  for (int b = lo / 16; b <= hi / 16; ++b) {
#endif
    const int t0 = b * 16, p = t0 + lane, t0s = t0 % cap;  // (t0s + j: key t0 + j's slot, cap a multiple of 16)
    const bool valid = p >= lo && p <= hi;
    float s[GQ];
#pragma unroll
    for (int r = 0; r < GQ; ++r) s[r] = 0.0f;
#if FA_ROWS > 1
    __local const KC_T* krow = (__local const KC_T*)sk + lane * FA_KS;
#elif defined(FA_SETS)
    __global const KC_T* krow = valid ? FA_SET_ROW(p) : kn;
#else
    __global const KC_T* krow = kb + (size_t)(t0s + lane) * HD;
#endif
    for (int c = 0; c < HD / 16; ++c) {
      const float16 kv = valid ? FAK16(krow, c) : (float16)0.0f;
#pragma unroll
      for (int r = 0; r < GQ; ++r) {
        const float qc = as_float(intel_sub_group_block_read((__global const uint*)(qp + r * HD + 16 * c)));
        float a = s[r];
        a = fma(BC16(qc, 0), kv.s0, a);  a = fma(BC16(qc, 1), kv.s1, a);
        a = fma(BC16(qc, 2), kv.s2, a);  a = fma(BC16(qc, 3), kv.s3, a);
        a = fma(BC16(qc, 4), kv.s4, a);  a = fma(BC16(qc, 5), kv.s5, a);
        a = fma(BC16(qc, 6), kv.s6, a);  a = fma(BC16(qc, 7), kv.s7, a);
        a = fma(BC16(qc, 8), kv.s8, a);  a = fma(BC16(qc, 9), kv.s9, a);
        a = fma(BC16(qc, 10), kv.sa, a); a = fma(BC16(qc, 11), kv.sb, a);
        a = fma(BC16(qc, 12), kv.sc, a); a = fma(BC16(qc, 13), kv.sd, a);
        a = fma(BC16(qc, 14), kv.se, a); a = fma(BC16(qc, 15), kv.sf, a);
        s[r] = a;
      }
    }
#pragma unroll
    for (int r = 0; r < GQ; ++r) {
      const float sv = valid ? s[r] FA_SC : -INFINITY;
      const float mn = fmax(mx[r], sub_group_reduce_max(sv));
      const float corr = exp(mx[r] - mn);
      const float pr = valid ? exp(sv - mn) : 0.0f;
      lp[r] = lp[r] * corr + pr;
#pragma unroll
      for (int c = 0; c < FDC; ++c) o[r][c] *= corr;
      mx[r] = mn;
      s[r] = pr;
    }
    for (int j = 0; j < 16; ++j) {
      const int pj = t0 + j;
      if (pj < lo || pj > hi) continue;  // (the same for every lane)
#if FA_ROWS > 1
      __local const VC_T* vrow = (__local const VC_T*)sv + j * HD + FVW * lane;
#elif defined(FA_SETS)
      __global const KC_T* vrow = FA_SET_VROW(pj);
#else
      __global const VC_T* vrow = vb + (size_t)(t0s + j) * HD + FVW * lane;
#endif
#pragma unroll
      for (int c = 0; c < FDC; ++c) {
        const FVT vv = FVLOAD_AT(vrow, 16 * FVW * c);
#pragma unroll
        for (int r = 0; r < GQ; ++r) o[r][c] = fma((FVT)sub_group_broadcast(s[r], j), vv, o[r][c]);
      }
    }
  }
  if (m >= M_valid) return;
#pragma unroll
  for (int r = 0; r < GQ; ++r) {
    const float L = sub_group_reduce_add(lp[r]);
#ifdef FA_SPLIT  // (this split's unnormalized output, then its sum and max)
    __global float* pp = part + (((size_t)m * nh + hg * GQ + r) * FA_SMAX + sp) * (HD + 2);
#pragma unroll
    for (int c = 0; c < FDC; ++c) FVSTORE(o[r][c], 0, pp + 16 * FVW * c + FVW * lane);
    if (lane == 0) {
      pp[HD] = L;
      pp[HD + 1] = mx[r];
    }
#else
#pragma unroll
    for (int c = 0; c < FDC; ++c)
      FVSTORE(o[r][c] / L, 0, out + ((size_t)m * nh + hg * GQ + r) * HD + 16 * FVW * c + FVW * lane);
#endif
  }
}
// The FA_SPLIT partials of each (row, head) combined: out = sum_s o_s e^(mx_s - mx) / sum_s L_s e^(mx_s - mx), the
// splits in order. grid (HD, nh, M).
#ifndef FA_KV
__kernel void attn_fa_gc(__global const float* part, int nh, int pos0, int M_valid, __global float* out, int win
#ifdef FA_SECOND
                         , __global const int* nsel, int use2, __global const float2* tab, int nrot, int toff,
                         int hpo, int Mp
#endif
                         ) {
  const int d = get_global_id(0), h = get_global_id(1), m = get_global_id(2);
  if (m >= M_valid) return;
  const int pos = pos0 + m;
#ifdef FA_SECOND
  const int lo = 0, hi = pos - max(0, pos - win + 1) + (use2 ? nsel[m] : 0);  // (as FA_SET_LIST)
  const int d2 = d >= HD - nrot ? d ^ 1 : d;  // (the other value of d's rotated pair)
  float num2 = 0.0f;
#else
  const int lo = win > 0 ? max(0, pos - win + 1) : 0;
  const int hi = pos;
#endif
  __global const float* pp = part + ((size_t)m * nh + h) * FA_SMAX * (HD + 2);
  float mx = -INFINITY;
  for (int sp = 0; sp < FA_SMAX; ++sp) {
    int b0, b1;
    fa_split_range(lo, hi, sp, &b0, &b1);
    if (b0 >= b1) break;
    mx = fmax(mx, pp[(size_t)sp * (HD + 2) + HD + 1]);
  }
  float num = 0.0f, den = 0.0f;
  for (int sp = 0; sp < FA_SMAX; ++sp) {
    int b0, b1;
    fa_split_range(lo, hi, sp, &b0, &b1);
    if (b0 >= b1) break;
    __global const float* q = pp + (size_t)sp * (HD + 2);
    const float w = exp(q[HD + 1] - mx);
    num = fma(q[d], w, num);
    den = fma(q[HD], w, den);
#ifdef FA_SECOND
    num2 = fma(q[d2], w, num2);
#endif
  }
#ifdef FA_SECOND  // (rotated back and grouped, as fa_set_store)
  float v = num / den;
  if (d2 != d) {
    const float u = num2 / den;
    const float2 cs = tab[(size_t)(m + toff) * (nrot / 2) + (d - (HD - nrot)) / 2];
    v = d & 1 ? -u * cs.y + v * cs.x : v * cs.x + u * cs.y;
  }
  out[((size_t)(h / hpo) * Mp + m) * (hpo * HD) + (h % hpo) * HD + d] = v;
#else
  out[((size_t)m * nh + h) * HD + d] = num / den;
#endif
}
#else   // FA_KV
// attn_fa_gc and the quantization of its rows for the next product (ops.cl quant_store16; M rows, those from M_valid
// on as zeros) in one launch: the same values. -DFA_GATE: each head's values times the sigmoid of its own value in
// gate [rows][ldg], as attn_gate_quant -DGATE_HEAD. grid (256, M), local (256, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_fa_gcq(__global const float* part, int nh, int pos0, int M_valid, int win, int nc_lo, int nc_hi,
                          int M, __global char* aq, __global float* asc, __global ushort* absum
#ifdef FA_GATE
                          , __global const float* gate, int ldg
#endif
                          ) {
  const int m = get_group_id(1), lane = get_sub_group_local_id();
  FA_SET_LIST(m)
  for (int s = get_sub_group_id(); s < nh * HD / 256; s += get_num_sub_groups()) {
    const int at = s * 256 + 16 * lane, h = at / HD, d = at % HD;
    float16 num = 0.0f;
    if (m < M_valid) {
      __global const float* pp = part + ((size_t)m * nh + h) * FA_SMAX * (HD + 2);
      float mx = -INFINITY, den = 0.0f;
      int b0, b1, ns = 0;
      for (; ns < FA_SMAX; ++ns) {
        fa_split_range(0, set_hi, ns, &b0, &b1);
        if (b0 >= b1) break;
        mx = fmax(mx, pp[(size_t)ns * (HD + 2) + HD + 1]);
      }
      for (int sp = 0; sp < ns; ++sp) {
        __global const float* q = pp + (size_t)sp * (HD + 2);
        const float w = exp(q[HD + 1] - mx);
        num = fma(vload16(0, q + d), (float16)w, num);
        den = fma(q[HD], w, den);
      }
      num /= den;
#ifdef FA_GATE
      num /= 1.0f + exp(-gate[(size_t)m * ldg + h]);
#endif
    }
    const float v[16] = {num.s0, num.s1, num.s2, num.s3, num.s4, num.s5, num.s6, num.s7,
                         num.s8, num.s9, num.sa, num.sb, num.sc, num.sd, num.se, num.sf};
    quant_store16(v, s, m, M, nh * HD, aq, asc, absum, 1);
  }
}
#endif
#undef FDC
#undef FVW
#undef FVT
#undef FVLOAD_H
#undef FVLOAD_AT
#undef FVSTORE
#endif  // FA_G

// attn_fa_g for prompt chunks of the wide-head layers (-DFA_GH; tuned at head 512, 8 q heads
// per kv head): the same results bit for bit with each key row read once per row instead of once per pair of
// q heads. A work-group = one row x one kv head, FS sub-groups. Per step the FS sub-groups take FS consecutive blocks
// of 16 keys, one each, and score it for all HPG q heads (lane = key, each score the same fma chain over the dims as
// attn_fa_g), into local memory. Then every sub-group runs the blocks' softmax updates in order for all heads (the
// same operations, so the same values in each) and P.V for its HD / FS dims (lane = HD / FS / 16 dims). attn_fa_g
// holds HD / 16 output floats per lane per (row, head), which limited it to 2 heads per sub-group.
// grid (16 * FS, nkv * HPG / HL, ceil(M / GR)), local (16 * FS, 1, 1); a work-group takes HL of the kv head's HPG q
// heads (-DHL, default all of them).
#ifdef FA_GH
#define GD (HD / FS / 16)  // output dims per lane
#ifndef GR
#define GR 1  // query rows per work-group: each key / value row read once for GR rows x HL heads
#endif
#ifndef HL
#define HL HPG  // q heads per work-group (-DHL=n: HPG / n work-groups per kv head)
#endif
#if HPG % HL
#error "HL must divide HPG"
#endif
#define GRH (GR * HL)
#ifndef KB
#define KB 1  // blocks of 16 keys per sub-group and step: each q load serves KB key rows
#endif
#ifndef FA_QB
#define FA_QB 1  // chunks of 16 dims per query block read (1, 2 or 4)
#endif
#if (FA_QB != 1 && FA_QB != 2 && FA_QB != 4) || (HD / 16) % FA_QB || (FA_QB > 1 && KB != 1)
#error "FA_QB: 1, 2 or 4, dividing HD / 16, with KB 1"
#endif
#ifdef FA_KV
#error "attn_fa_gh: -DFA_KV is built for the split form only"
#endif
#if defined(FA_SETS) && (GR != 1 || FA_QB != 1)
#error "FA_SETS: one query row a work-group, FA_QB 1"
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_fa_gh(__global const float* qf, __global const KC_T* kc, __global const VC_T* vc, int cap, int nh,
                         int nkv, int pos0, int M_valid, __global float* out, int win
                         FA_SET_ARGS
                         ) {
  __local float sc[FS * KB][GRH][16];
  const int lane = get_sub_group_local_id(), sgi = get_sub_group_id();
  const int g = get_group_id(1) / (HPG / HL), hb = get_group_id(1) % (HPG / HL) * HL, m0 = get_group_id(2) * GR;
  // each row's key range [lo, hi]; the work-group walks the blocks of their union
  int lor[GR], hir[GR];
#pragma unroll
  for (int r = 0; r < GR; ++r) {
    const int pos = pos0 + min(m0 + r, M_valid - 1);
    lor[r] = win > 0 ? max(0, pos - win + 1) : 0;
    hir[r] = pos;
    if (m0 + r >= M_valid) lor[r] = 1, hir[r] = 0;  // (padding row: no keys)
  }
#ifdef FA_SETS
  FA_SET_LIST(m0)
  lor[0] = 0, hir[0] = set_hi;
#endif
  int lo = lor[0], hi = hir[0];
#pragma unroll
  for (int r = 1; r < GR; ++r)
    if (hir[r] >= lor[r]) lo = min(lo, lor[r]), hi = max(hi, hir[r]);
  __global const KC_T* kb = kc + (size_t)g * cap * HD;
  __global const VC_T* vb = vc + (size_t)g * cap * HD;
  float mx[GRH], lp[GRH];
#if GD == 4
  float4 o[GRH];
#elif GD == 8
  float8 o[GRH];
#else
  float16 o[GRH];
#endif
#pragma unroll
  for (int h = 0; h < GRH; ++h) {
    mx[h] = -INFINITY;
    lp[h] = 0.0f;
    o[h] = 0.0f;
#ifdef FA_SETS  // (the sink: exp(sink - mx) = 1 in lane 0's sum, scaled with the rest from here on)
    mx[h] = sinks[g * HPG + hb + h];
    lp[h] = lane == 0 ? 1.0f : 0.0f;
#endif
  }
  const int b0 = lo / 16, b1 = hi / 16;
  for (int bs = b0; bs <= b1; bs += FS * KB) {
    {  // scores of blocks bs + KB sgi + kk
      __global const KC_T* krow[KB];
      bool any[KB];
      float s[KB][GRH];
#pragma unroll
      for (int kk = 0; kk < KB; ++kk) {
        const int b = bs + KB * sgi + kk, p = b * 16 + lane;
        any[kk] = b <= b1 && p >= lo && p <= hi;
        // (head 512: one modulo per block, cap a multiple of 16; 26B, 13,921 tokens: global attention 16.4 -> 15.3 s.
        //  Head 256 keeps one per key: per block it was 5 % slower there; the same slots either way)
#ifdef FA_SETS
        krow[kk] = any[kk] ? FA_SET_ROW(p) : kn;
#elif HD >= 512
        krow[kk] = kb + (size_t)((b * 16) % cap + lane) * HD;
#else
        krow[kk] = kb + (size_t)(p % cap) * HD;
#endif
#pragma unroll
        for (int h = 0; h < GRH; ++h) s[kk][h] = 0.0f;
      }
#if FA_QB > 1 && KB == 1
      // (-DFA_QB=n: n chunks of 16 dims per step, each head's query read for all n in one block read instead of n:
      //  the same fma chain per (key, head), dims in order)
      for (int c0 = 0; c0 < HD / 16; c0 += FA_QB) {
        float16 kq[FA_QB];
#pragma unroll
        for (int u = 0; u < FA_QB; ++u) kq[u] = any[0] ? KLD16(krow[0] + 16 * (c0 + u)) : (float16)0.0f;
#pragma unroll
        for (int h = 0; h < GRH; ++h) {
          const int r = h / HL, m = min(m0 + r, M_valid - 1);
          __global const uint* qp = (__global const uint*)(qf + ((size_t)m * nh + g * HPG + hb + h % HL) * HD + 16 * c0);
#if FA_QB == 2
          const uint2 qq = intel_sub_group_block_read2(qp);
          const float qcs[2] = {as_float(qq.s0), as_float(qq.s1)};
#else
          const uint4 qq = intel_sub_group_block_read4(qp);
          const float qcs[4] = {as_float(qq.s0), as_float(qq.s1), as_float(qq.s2), as_float(qq.s3)};
#endif
          float a = s[0][h];
#pragma unroll
          for (int u = 0; u < FA_QB; ++u) {
            const float qc = qcs[u];
            const float16 kv = kq[u];
            a = fma(BC16(qc, 0), kv.s0, a);  a = fma(BC16(qc, 1), kv.s1, a);
            a = fma(BC16(qc, 2), kv.s2, a);  a = fma(BC16(qc, 3), kv.s3, a);
            a = fma(BC16(qc, 4), kv.s4, a);  a = fma(BC16(qc, 5), kv.s5, a);
            a = fma(BC16(qc, 6), kv.s6, a);  a = fma(BC16(qc, 7), kv.s7, a);
            a = fma(BC16(qc, 8), kv.s8, a);  a = fma(BC16(qc, 9), kv.s9, a);
            a = fma(BC16(qc, 10), kv.sa, a); a = fma(BC16(qc, 11), kv.sb, a);
            a = fma(BC16(qc, 12), kv.sc, a); a = fma(BC16(qc, 13), kv.sd, a);
            a = fma(BC16(qc, 14), kv.se, a); a = fma(BC16(qc, 15), kv.sf, a);
          }
          s[0][h] = a;
        }
      }
#else
      for (int c = 0; c < HD / 16; ++c) {
        float16 kv[KB];
#pragma unroll
        for (int kk = 0; kk < KB; ++kk) kv[kk] = any[kk] ? FAK16(krow[kk], c) : (float16)0.0f;
#pragma unroll
        for (int h = 0; h < GRH; ++h) {
          const int r = h / HL, m = min(m0 + r, M_valid - 1);
          const float qc = as_float(intel_sub_group_block_read((__global const uint*)(qf + ((size_t)m * nh + g * HPG + hb + h % HL) * HD + 16 * c)));
#pragma unroll
          for (int kk = 0; kk < KB; ++kk) {
            float a = s[kk][h];
            a = fma(BC16(qc, 0), kv[kk].s0, a);  a = fma(BC16(qc, 1), kv[kk].s1, a);
            a = fma(BC16(qc, 2), kv[kk].s2, a);  a = fma(BC16(qc, 3), kv[kk].s3, a);
            a = fma(BC16(qc, 4), kv[kk].s4, a);  a = fma(BC16(qc, 5), kv[kk].s5, a);
            a = fma(BC16(qc, 6), kv[kk].s6, a);  a = fma(BC16(qc, 7), kv[kk].s7, a);
            a = fma(BC16(qc, 8), kv[kk].s8, a);  a = fma(BC16(qc, 9), kv[kk].s9, a);
            a = fma(BC16(qc, 10), kv[kk].sa, a); a = fma(BC16(qc, 11), kv[kk].sb, a);
            a = fma(BC16(qc, 12), kv[kk].sc, a); a = fma(BC16(qc, 13), kv[kk].sd, a);
            a = fma(BC16(qc, 14), kv[kk].se, a); a = fma(BC16(qc, 15), kv[kk].sf, a);
            s[kk][h] = a;
          }
        }
      }
#endif
#pragma unroll
      for (int kk = 0; kk < KB; ++kk) {
        const int b = bs + KB * sgi + kk, p = b * 16 + lane;
#pragma unroll
        for (int h = 0; h < GRH; ++h) {
          const int r = h / HL;
          sc[KB * sgi + kk][h][lane] = b <= b1 && p >= lor[r] && p <= hir[r] ? s[kk][h] FA_SC : -INFINITY;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = 0; i < FS * KB && bs + i <= b1; ++i) {  // the blocks in order, as attn_fa_g takes them
      const int t0 = (bs + i) * 16, p = t0 + lane, t0s = t0 % cap;  // (t0s + j: key t0 + j's slot)
      float pr[GRH];
#pragma unroll
      for (int h = 0; h < GRH; ++h) {
        const int r = h / HL;
        const bool valid = p >= lor[r] && p <= hir[r];
        const float sv = sc[i][h][lane];
        const float mn = fmax(mx[h], sub_group_reduce_max(sv));
        // (a block before a row's first key leaves it untouched: no exp(-inf + inf))
        const float corr = mn == -INFINITY ? 1.0f : exp(mx[h] - mn);
        pr[h] = valid ? exp(sv - mn) : 0.0f;
        lp[h] = lp[h] * corr + pr[h];
        o[h] *= corr;
        mx[h] = mn;
      }
      for (int j = 0; j < 16; ++j) {
        const int pj = t0 + j;
        if (pj < lo || pj > hi) continue;  // (the same for every lane)
#ifdef FA_SETS
        __global const KC_T* vrow = FA_SET_ROW(pj);
#elif HD >= 512
        __global const VC_T* vrow = vb + (size_t)(t0s + j) * HD + sgi * (HD / FS) + GD * lane;
#else
        __global const VC_T* vrow = vb + (size_t)(pj % cap) * HD + sgi * (HD / FS) + GD * lane;
#endif
#if GD == 4
        const float4 vv = FA_LDP(4, vrow, sgi * (HD / FS) + GD * lane);
#pragma unroll
        for (int h = 0; h < GRH; ++h) o[h] = fma((float4)sub_group_broadcast(pr[h], j), vv, o[h]);
#elif GD == 8
        const float8 vv = FA_LDP(8, vrow, sgi * (HD / FS) + GD * lane);
#pragma unroll
        for (int h = 0; h < GRH; ++h) o[h] = fma((float8)sub_group_broadcast(pr[h], j), vv, o[h]);
#else
        const float16 vv = FA_LDP(16, vrow, sgi * (HD / FS) + GD * lane);
#pragma unroll
        for (int h = 0; h < GRH; ++h) o[h] = fma((float16)sub_group_broadcast(pr[h], j), vv, o[h]);
#endif
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#pragma unroll
  for (int h = 0; h < GRH; ++h) {
    const int m = m0 + h / HL;
    const float L = sub_group_reduce_add(lp[h]);
    if (m < M_valid) {
      __global float* op = out + ((size_t)m * nh + g * HPG + hb + h % HL) * HD + sgi * (HD / FS) + GD * lane;
#ifdef FA_SETS
      float v[GD];
      (void)op;
#if GD == 4
      vstore4(o[h] / L, 0, v);
#elif GD == 8
      vstore8(o[h] / L, 0, v);
#else
      vstore16(o[h] / L, 0, v);
#endif
      fa_set_store(v, GD, sgi * (HD / FS) + GD * lane, g * HPG + hb + h, m, tab, nrot, toff, hpo, Mp, out);
#elif GD == 4
      vstore4(o[h] / L, 0, op);
#elif GD == 8
      vstore8(o[h] / L, 0, op);
#else
      vstore16(o[h] / L, 0, op);
#endif
    }
  }
}
#undef GD
#undef GRH
#undef KB
#undef FA_QB
#endif  // FA_GH
