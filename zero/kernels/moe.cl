// Mixture-of-experts FFN (Qwen3.5 / Qwen3.6 MoE): routing, grouping the (token, expert) pairs by expert ("slots"),
// the expert GEMMs on GSQ 2-bit weights and the residual update. Compiled with -DNE (experts), -DNU (experts per
// token) and -DTM (slots per tile: rows of one sub-group).
//
// Expert weights (tools/convert_gsq.cpp): q in {-2,-1,0,1} stored as q + 2 in 2 bits, a bf16 scale per 128 inputs.
// Per expert matrix [N][K]: codes [N/16][K/128][8][16] words (column group, input group, word, lane = output
// column); in a word, the code of input e (of its 16) sits at bit 8 * (e % 4) + 2 * (e / 4), so dec2(w, j) is the
// DP4a operand of inputs 4j .. 4j+3. Scales [N/16][K/128][16].
// Activations: int8 rows (K per row) with per-32 scales sc[(k / 32) * M + row] (rmsnorm_quant's act32 layout).

#ifdef MOE_COMBINE_ONLY
// Barrier-free 128-GRF vectorized moe_combine kernels (ARC_MOE_COMBINE=1, bit for bit with scalar moe_combine):
// one coalesced read of inv[t * NU + 0..NU-1] and sgate[t] per sub-group, broadcast in registers, vload4 / vstore4.
__kernel void moe_combine_vec1(__global float* x, __global const float* sh, __global const float* sgate,
                               __global const float* y, __global const int* inv, int N, int z) {
  const int c = (int)get_global_id(0), t = get_global_id(1);
  const int l = (int)get_sub_group_local_id();
  const float sg = sub_group_broadcast(l == 0 ? sgate[t] : 0.0f, 0);
  const bool active = c < N;
  float v = 0.0f;
#if NU <= 8
  const int row_l = l < NU ? inv[t * NU + l] : 0;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    const int r = sub_group_broadcast(row_l, k);
    if (active) v += y[(size_t)r * N + c];
  }
#else
  const int sg_sz = (int)get_sub_group_size();
  for (int k0 = 0; k0 < NU; k0 += sg_sz) {
    const int row_l = (k0 + l < NU) ? inv[t * NU + k0 + l] : 0;
    const int lim = min(sg_sz, NU - k0);
    for (int j = 0; j < lim; ++j) {
      const int r = sub_group_broadcast(row_l, j);
      if (active) v += y[(size_t)r * N + c];
    }
  }
#endif
  if (!active) return;
  const size_t i = (size_t)t * N + c;
  const float x0 = (z & 1) ? 0.0f : x[i], s0 = (z & 2) ? 0.0f : sh[i];
  x[i] = x0 + (v + sg * s0);
}

__kernel void moe_combine_vec(__global float* x, __global const float* sh, __global const float* sgate,
                              __global const float* y, __global const int* inv, int N, int z) {
  const int c4 = (int)get_global_id(0) * 4, t = get_global_id(1);
  const int l = (int)get_sub_group_local_id();
  const float sg = sub_group_broadcast(l == 0 ? sgate[t] : 0.0f, 0);
  const bool active = c4 < N;
  float4 v = (float4)(0.0f);
#if NU <= 8
  const int row_l = l < NU ? inv[t * NU + l] : 0;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    const int r = sub_group_broadcast(row_l, k);
    if (active) v += vload4(0, y + (size_t)r * N + c4);
  }
#else
  const int sg_sz = (int)get_sub_group_size();
  for (int k0 = 0; k0 < NU; k0 += sg_sz) {
    const int row_l = (k0 + l < NU) ? inv[t * NU + k0 + l] : 0;
    const int lim = min(sg_sz, NU - k0);
    for (int j = 0; j < lim; ++j) {
      const int r = sub_group_broadcast(row_l, j);
      if (active) v += vload4(0, y + (size_t)r * N + c4);
    }
  }
#endif
  if (!active) return;
  const size_t base = (size_t)t * N + c4;
  const float4 x0 = (z & 1) ? (float4)(0.0f) : vload4(0, x + base);
  const float4 s0 = (z & 2) ? (float4)(0.0f) : vload4(0, sh + base);
  vstore4(x0 + (v + sg * s0), 0, x + base);
}
#else
#define SG 16
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))

inline float bf16f(ushort h) { return as_float((uint)h << 16); }
// the four signed bytes q = code - 2 of inputs 4j .. 4j+3 of a code word (no borrows: every byte stays below 0x82)
inline uint dec2(uint w, int j) { return (((w >> (2 * j)) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u; }
// ---- mroute begin (up to "mroute end": also in front of the one-token router's kernel, gemv / gemv_v of
// decode.cl and gemv_bf16 in ops_flashnext.cl, for their -DMROUTE form, the routing in the router's launch: the same
// function, so the same choice; zero/engine_setup.h mroute_src)
#ifndef SG
#define SG 16
#endif
#ifdef MROUTE  // (as MR_NE / MR_NU: kernels of those files have parameters named NE and NU; undefined again below)
#define NE MR_NE
#define NU MR_NU
#endif
#ifdef ROUTE_DS  // (DeepSeek-V4.1: sqrt(softplus(g)), see moe_route)
inline float ds_sp(float g) { return sqrt(g > 20.0f ? g + log1p(exp(-g)) : log1p(exp(g))); }
#endif
#ifdef ROUTE_SIG  // (Inkling 2: the sigmoid router, see moe_route; here, before the kernels' attributes below)
inline float sig_p(float g) { return 1.0f / (1.0f + exp(-g)); }
#endif

// -DESCALE (Inkling 2): each chosen expert's weight times its scale (escale [NE]), after the normalization
#ifdef ESCALE
#define ESCALE_ARG , __global const float* escale
#define ESCALE_PASS , escale
#define ESCALE_MUL(e) * escale[e]
#else
#define ESCALE_ARG
#define ESCALE_PASS
#define ESCALE_MUL(e)
#endif
#if defined(ROUTE_DS) && defined(ROUTE_SIG)
#error "ROUTE_DS and ROUTE_SIG: one routing form"
#endif
#ifdef ROUTE_DS  // (DeepSeek-V4.1: s = sqrt(softplus(logit)), chosen by s + bias, weights s / (sum + 1e-20) * RSCALE)
#define ROUTE_ARG , __global const float* ebias
#define ROUTE_PASS , ebias
#define ROUTE_V(g, e) (ds_sp(g) + ebias[e])
#define ROUTE_PK(gv, mx, lg, gi) ds_sp((lg)[gi])
#define ROUTE_W(pk, sum) ((pk) / ((sum) + 1e-20f) * RSCALE)
#define SGATE(lg) 1.0f
#elif defined(ROUTE_SIG)
// (Inkling 2, I1.7 step 3: p = sigmoid(logit), chosen by p + bias (exp_probs_b), ties to the lower expert, weights
//  p / (sum + 1e-20) * RSCALE (expert_weights_scale, 8), the sum over the choices in their order: ops_inkling.cl
//  ink_route's rule. No shared expert: SGATE 0. With -DESCALE the down projection's per-expert scale joins the weight,
//  w x s_down[e], formed before the expert's output is scaled, as llama.cpp's w x (down x s). sig_p: at the top)
#define ROUTE_ARG , __global const float* ebias
#define ROUTE_PASS , ebias
#define ROUTE_V(g, e) (sig_p(g) + ebias[e])
#define ROUTE_PK(gv, mx, lg, gi) sig_p((lg)[gi])
#define ROUTE_W(pk, sum) ((pk) / ((sum) + 1e-20f) * RSCALE)
#define SGATE(lg) 0.0f
#else
#define ROUTE_ARG
#define ROUTE_PASS
#define ROUTE_V(g, e) (g)
#define ROUTE_PK(gv, mx, lg, gi) ROUTE_P(gv, mx)
#define ROUTE_W(pk, sum) ((pk) / (sum))
#define SGATE(lg) (1.0f / (1.0f + exp(-(lg)[NE])))
#endif
#define ROUTE_P(g, mx) exp((g) - (mx))
// Router logits per lane: NEV = ceil(NE / 16) per lane. An expert count that is not a multiple of 16 (a pruned
// model, e.g. 184 of the 35B-A3B's 256) masks the last lanes' ids >= NE to -inf: column NE
// of a logits row is the shared-expert gate, the rest up to router_rows() padding. NE % 16 == 0: both macros expand
// to the code as it was, token for token.
#if NE % SG
#define NEV ((NE + SG - 1) / SG)
#define ROUTE_LOAD(lg, e) ((e) < NE ? ROUTE_V(lg[e], e) : -INFINITY)
#else
#define NEV NE / SG
#define ROUTE_LOAD(lg, e) ROUTE_V(lg[e], e)
#endif
#if NU > 16
#error "moe_route writes choice k from lane k of a 16-lane sub-group: at most 16 experts per token"
#endif
#ifdef MROUTE  // (read after other work-groups wrote them in the same launch)
#define MR_LOGITS __global volatile const float*
#else
#define MR_LOGITS __global const float*
#endif
// moe_route1's body: one 16-lane sub-group
inline void moe_route1_sg(MR_LOGITS logits, __global float* sgate, __global int* tiles, __global int* stok,
                          __global float* swt, __global int* inv ESCALE_ARG ROUTE_ARG) {
  const int l = get_sub_group_local_id();
  float v[NEV];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < NEV; ++i) {
    v[i] = ROUTE_LOAD(logits, i * SG + l);
    mx = fmax(mx, v[i]);
  }
  mx = sub_group_reduce_max(mx);
  float gl = 0.0f;  // lane k: choice k's value and expert
  int el = 0;
  // (not unrolled: NU passes in line took registers from every sub-group of the router's launch, and only the last one
  //  chooses; Flash Next's 512 experts spilled 4,576 bytes a thread, 192 now. An A770: Qwen4 fast +2.6 %, #326)
#pragma unroll 1
  for (int k = 0; k < NU; ++k) {
    float bv = -INFINITY;
    int bi = NE;
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (v[i] > bv) { bv = v[i]; bi = i * SG + l; }
    const float gv = sub_group_reduce_max(bv);
    const int gi = sub_group_reduce_min(bv == gv ? bi : NE);
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (i * SG + l == gi) v[i] = -INFINITY;
    if (l == k) gl = gv, el = min(gi, NE - 1);  // (as moe_route)
  }
  // (2026-12-27: every choice's logit in one read and every scale in another, not one after the other; the weights' sum
  //  in the choices' order, as moe_route: bit for bit)
  const float pl = l < NU ? ROUTE_PK(gl, mx, logits, el) : 0.0f;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) sum += sub_group_broadcast(pl, k);
  if (l < NU) {
    tiles[1 + 3 * l] = el;
    tiles[2 + 3 * l] = l;
    tiles[3 + 3 * l] = 1;
    stok[l] = 0;
    swt[l] = ROUTE_W(pl, sum) ESCALE_MUL(el);
    inv[l] = l;
  }
  if (l == 0) {
    tiles[0] = NU;
    sgate[0] = SGATE(logits);
  }
}
#ifdef MROUTE
// -DMROUTE (ARC_MOE_ROUTE_EPI, one generated token, 2026-12-24): moe_route1 in the epilogue of the launch that writes
// the router's logits, one launch fewer a MoE layer. Each sub-group with logits among the first mr_rows rows (the NE
// experts and, with a shared expert, its gate) counts in once its rows are stored, a device-scope release before; the
// one that arrives last takes an acquire, sets the count back to 0 and routes. No sub-group waits for another. On the
// memory model's side, the notes at ops_attn.cl's FA_FCOMB hold here too: lane 0 counts for its hardware thread.
// lg: the logits (row n at lg[n]), r0: the sub-group's first row, rows: its rows
#define MR_ARG , int mr_rows, __global int* mr_cnt, __global float* mr_sgate, __global int* mr_tiles, \
                 __global int* mr_stok, __global float* mr_swt, __global int* mr_inv ESCALE_ARG ROUTE_ARG
#define MR_EPI(lg, r0, rows)                                                                                    \
  if ((r0) < mr_rows) {                                                                                         \
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);                    \
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);                                                                    \
    int mr_last = 0;                                                                                            \
    if (get_sub_group_local_id() == 0) mr_last = atomic_inc(mr_cnt) == (mr_rows + (rows) - 1) / (rows) - 1;     \
    if (sub_group_broadcast(mr_last, 0)) {                                                                      \
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);                  \
      if (get_sub_group_local_id() == 0) *mr_cnt = 0;                                                           \
      moe_route1_sg(lg, mr_sgate, mr_tiles, mr_stok, mr_swt, mr_inv ESCALE_PASS ROUTE_PASS);                    \
    }                                                                                                           \
  }
#undef NE
#undef NU
#endif
// ---- mroute end
// (-DMOE_RELU2: experts without a gate matrix, h the up projection alone and their activation, ops.cl's
//  relu2, taken where moe_quant reads it)
#ifdef MOE_RELU2
inline float MOE_ACT(float x) {
#if MOE_RELU2 == 2  // (without the clamp)
  const float r = fmax(x, 0.0f);
#else
  const float r = fmax(16.0f * tanh(x * 0.0625f), 0.0f);
#endif
  return r * r;
}
#else
#define MOE_ACT(x) (x)
#endif

// A token's choice, one 16-lane sub-group: lg its router logits, sel / w its NU experts and their weights
inline void moe_pick(__global const float* lg, int* sel, float* w ESCALE_ARG ROUTE_ARG) {
  const int l = get_sub_group_local_id();
  float v[NEV];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < NEV; ++i) {
    v[i] = ROUTE_LOAD(lg, i * SG + l);
    mx = fmax(mx, v[i]);
  }
  mx = sub_group_reduce_max(mx);
  float p[NU], sum = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    float bv = -INFINITY;
    int bi = NE;
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (v[i] > bv) { bv = v[i]; bi = i * SG + l; }
    const float gv = sub_group_reduce_max(bv);
    const int gi = sub_group_reduce_min(bv == gv ? bi : NE);
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (i * SG + l == gi) v[i] = -INFINITY;
    sel[k] = min(gi, NE - 1);  // (a row of NaN logits picks no lane: NE would index past counts and the experts)
    p[k] = ROUTE_PK(gv, mx, lg, sel[k]);
    sum += p[k];
  }
#pragma unroll
  for (int k = 0; k < NU; ++k) w[k] = ROUTE_W(p[k], sum) ESCALE_MUL(sel[k]);
}
// One sub-group per token: softmax over the NE router logits, top NU (ties: lower expert), weights renormalized
// over the selection; counts the tokens of every expert. Row t of `logits` holds the shared-expert gate logit at
// column NE. grid (16, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_route(__global const float* logits, int ldl, int T, __global int* ids, __global float* wts,
                        __global float* sgate, __global int* counts ESCALE_ARG ROUTE_ARG) {
  const int t = get_group_id(1), l = get_sub_group_local_id();
  if (t >= T) return;
  __global const float* lg = logits + (size_t)t * ldl;
  int sel[NU];
  float w[NU];
  moe_pick(lg, sel, w ESCALE_PASS ROUTE_PASS);
#pragma unroll
  for (int k = 0; k < NU; ++k)
    if (l == k) {
      ids[t * NU + k] = sel[k];
      wts[t * NU + k] = w[k];
      atomic_inc(&counts[sel[k]]);
    }
  if (l == 0) sgate[t] = SGATE(lg);
}

#ifdef RT
// The RT = 2-8 tokens of a verification pass in one launch in place of moe_route + moe_scan + moe_scatter: one
// work-group, a sub-group a token, then a lane a (token, expert) pair, which finds its slot and its tile by counting
// the pairs before it in (expert, token) order. The same ids, weights and tiles; an expert's slots in token order
// (moe_scatter's follow its atomics). offs / cursor / tstart stay unwritten: only moe_rg and moe_gemm read tstart,
// neither at so few rows. grid and local (16 * RT)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_route_rows(__global const float* logits, int ldl, __global int* ids, __global float* wts,
                             __global float* sgate, __global int* tiles, __global int* stok, __global float* swt,
                             __global int* inv ESCALE_ARG ROUTE_ARG) {
  __local int pick[RT * NU], first[RT * NU];
  const int t = get_sub_group_id(), l = get_sub_group_local_id(), i = t * SG + l, n = RT * NU;
  __global const float* lg = logits + (size_t)t * ldl;
  int sel[NU];
  float w[NU];
  moe_pick(lg, sel, w ESCALE_PASS ROUTE_PASS);
#pragma unroll
  for (int k = 0; k < NU; ++k)
    if (l == k) {
      pick[t * NU + k] = ids[t * NU + k] = sel[k];
      wts[t * NU + k] = w[k];
    }
  if (l == 0) sgate[t] = SGATE(lg);
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  int s = 0, rank = 0, cnt = 0;
  if (i < n) {
    const int e = pick[i];
    for (int j = 0; j < n; ++j) {
      const int same = pick[j] == e;
      s += pick[j] < e;
      cnt += same;
      rank += same && j < i;
    }
    s += rank;
    stok[s] = i / NU;
    swt[s] = wts[i];
    inv[i] = s;
    first[i] = rank % TM == 0 ? s : INT_MAX;  // (a tile starts at this slot)
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i < n) {
    int ti = 0, nt = 0;
    for (int j = 0; j < n; ++j) {
      ti += first[j] < s;
      nt += first[j] != INT_MAX;
    }
    if (rank % TM == 0) {
      __global int* tp = tiles + 1 + 3 * ti;
      tp[0] = pick[i];
      tp[1] = s;
      tp[2] = min(TM, cnt - rank);
    }
    if (i == 0) tiles[0] = nt;
  }
}
#endif

#ifdef ROW_KI
// The experts' input where it has one scale a row (ARC_MOE_XM): row t of x, ROW_KI floats, to int8, its scale to fs.
// A work-group of 64, 16 lanes: a sub-group a quarter of the row
inline void row_quant(__global const float* x, __global uchar* a, __global float* fs, int t) {
  const int q = ROW_KI / 4, g = get_sub_group_id();
  float8 v[ROW_KI / 512];
  float m = 0;
#pragma unroll
  for (int c = 0; c < ROW_KI / 512; ++c) {
    v[c] = as_float8(intel_sub_group_block_read8((__global const uint*)x + (size_t)t * ROW_KI + g * q + c * 128));
    const float8 b = fabs(v[c]);
    const float4 d = fmax(b.lo, b.hi);
    m = fmax(m, fmax(fmax(d.x, d.y), fmax(d.z, d.w)));
  }
  m = fmax(work_group_reduce_max(m), 1e-30f);
  const float r = 127.0f / m;
  if (get_local_id(0) == 0) fs[t] = m * (1.0f / 127.0f);
#pragma unroll
  for (int c = 0; c < ROW_KI / 512; ++c)
    intel_sub_group_block_write_uc8(a + (size_t)t * ROW_KI + g * q + c * 128, as_uchar8(convert_char8_rte(v[c] * r)));
}
// A launch of its own for a pass of 1 - 8 rows. grid (64, T), local (64, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_row_quant(__global const float* x, __global uchar* a, __global float* fs) {
  row_quant(x, a, fs, get_group_id(1));
}
#define ROW_ARG , __global const float* x, __global uchar* a, __global float* fs
#else
#define ROW_ARG
#endif

// Single token (TM = 1): routing straight into NU one-slot tiles, slot k = the k-th selected expert (no counts,
// scan or scatter). grid (16), local (16). -DROW_KI: the experts' input beside it, neither reads what the other
// writes: grid (128), local (64), group 0's first sub-group routes, group 1 quantizes
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_route1(__global const float* logits, __global float* sgate, __global int* tiles, __global int* stok,
                         __global float* swt, __global int* inv ESCALE_ARG ROUTE_ARG ROW_ARG) {
#ifdef ROW_KI
  if (get_group_id(0) == 1) {
    row_quant(x, a, fs, 0);
    return;
  }
  if (get_sub_group_id() > 0) return;
#endif
  moe_route1_sg(logits, sgate, tiles, stok, swt, inv ESCALE_PASS ROUTE_PASS);
}

// Slot offsets per expert (exclusive scan of the counts) and the tile list: tiles[0] = number of tiles, then
// (expert, first slot, rows) per tile of up to TM slots. Resets the counts for the next layer. One work-group of NE.
// (-DTM2=32 / 64, item 7 step 1, 2026-12-08: also the same slots' tiles of up to TM2 into tiles2 / tstart2, for moe_rg's
//  XMX form at -DRG_TM=TM2 (zero/gemm/strategies/expert.h moe_rg); the TM tiles as before, for every other kernel and
//  for the DP4a form that checks the XMX one at its first use)
__kernel void moe_scan(__global int* counts, __global int* offs, __global int* cursor, __global int* tiles,
                       __global int* tstart
#ifdef TM2
                       , __global int* tiles2, __global int* tstart2
#endif
) {
  __local int a[NE], b[NE];
  const int e = get_local_id(0);
  const int c = counts[e], nt = (c + TM - 1) / TM;
  a[e] = c;
  b[e] = nt;
#ifdef TM2
  __local int b2[NE];
  const int nt2 = (c + TM2 - 1) / TM2;
  b2[e] = nt2;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int d = 1; d < NE; d <<= 1) {
    const int x = e >= d ? a[e - d] : 0, y = e >= d ? b[e - d] : 0;
#ifdef TM2
    const int y2 = e >= d ? b2[e - d] : 0;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    a[e] += x;
    b[e] += y;
#ifdef TM2
    b2[e] += y2;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const int off = a[e] - c, toff = b[e] - nt;
  offs[e] = off;
  cursor[e] = off;
  tstart[e] = toff;  // (first tile of each expert; tstart[NE] = the tile count)
  if (e == NE - 1) tiles[0] = tstart[NE] = b[e];
  for (int i = 0; i < nt; ++i) {
    __global int* tp = tiles + 1 + 3 * (toff + i);
    tp[0] = e;
    tp[1] = off + i * TM;
    tp[2] = min(TM, c - i * TM);
  }
#ifdef TM2
  const int toff2 = b2[e] - nt2;
  tstart2[e] = toff2;
  if (e == NE - 1) tiles2[0] = tstart2[NE] = b2[e];
  for (int i = 0; i < nt2; ++i) {
    __global int* tp = tiles2 + 1 + 3 * (toff2 + i);
    tp[0] = e;
    tp[1] = off + i * TM2;
    tp[2] = min(TM2, c - i * TM2);
  }
#endif
  counts[e] = 0;
}

// Places every (token, expert) pair in its expert's slot range. grid (T * NU)
__kernel void moe_scatter(__global const int* ids, __global const float* wts, int n, __global int* cursor,
                          __global int* stok, __global float* swt, __global int* inv) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const int s = atomic_inc(&cursor[ids[i]]);
  stok[s] = i / NU;
  swt[s] = wts[i];
  inv[i] = s;
}

// Dot products of TM activation rows with one 128-input group of 16 expert columns (one per lane): the rows'
// int8 values come in as two uints per row (a0: inputs 0..63, a1: 64..127, lane i holding 4i..4i+3); dw are the
// decoded weights (32 DP4a operands); returns the activation-scaled sum (weight scale not applied).
#define GROUP_DOT(dw, a0, a1, s0, s1, s2, s3, out)                                       \
  {                                                                                      \
    int i0 = 0, i1 = 0, i2 = 0, i3 = 0;                                                  \
    _Pragma("unroll") for (int w = 0; w < 8; ++w) {                                      \
      i0 += dot_4x8packed_ss_int(BCAST(a0, w), (dw)[w]);                                 \
      i1 += dot_4x8packed_ss_int(BCAST(a0, 8 + w), (dw)[8 + w]);                         \
      i2 += dot_4x8packed_ss_int(BCAST(a1, w), (dw)[16 + w]);                            \
      i3 += dot_4x8packed_ss_int(BCAST(a1, 8 + w), (dw)[24 + w]);                        \
    }                                                                                    \
    out = (s0) * (float)i0 + (s1) * (float)i1 + (s2) * (float)i2 + (s3) * (float)i3;    \
  }

// decoded DP4a operands of one lane's 8 code words (128 inputs): index 4 * word + j covers inputs 16 word + 4j ..
#define DECODE_GROUP(cw, dw)                                         \
  _Pragma("unroll") for (int w = 0; w < 8; ++w)                      \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) (dw)[4 * w + j] = dec2((cw)[w], j);

// h[slot][F] = silu(x W_gate^T) * (x W_up^T) for one tile (up to TM slots of one expert) and 16 columns.
// x rows are the tokens of the slots (aq [token][K], asc per-32 scales, row stride M).
// grid (F, max_tiles), local (16, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gateup(__global const uint* wg, __global const ushort* sg, __global const uint* wu,
                         __global const ushort* su, __global const char* aq, __global const float* asc, int M, int K,
                         int F, __global const int* tiles, __global const int* stok, __global float* h) {
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int g = get_group_id(0), l = get_sub_group_local_id(), KG = K / 128;
  const size_t wo = (size_t)e * F * K / 16 + (size_t)g * KG * 128, so = (size_t)e * F * K / 128 + (size_t)g * KG * 16;
  int tok[TM];
  float rg[TM], ru[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    tok[m] = stok[r0 + min(m, nr - 1)];
    rg[m] = 0.0f;
    ru[m] = 0.0f;
  }
  for (int kg = 0; kg < KG; ++kg) {
    const uint8 G = intel_sub_group_block_read8(wg + wo + kg * 128), U = intel_sub_group_block_read8(wu + wo + kg * 128);
    const uint gw[8] = {G.s0, G.s1, G.s2, G.s3, G.s4, G.s5, G.s6, G.s7};
    const uint uw[8] = {U.s0, U.s1, U.s2, U.s3, U.s4, U.s5, U.s6, U.s7};
    const float gs = bf16f(intel_sub_group_block_read_us(sg + so + kg * 16));
    const float us = bf16f(intel_sub_group_block_read_us(su + so + kg * 16));
    uint dg[32], du[32];
    DECODE_GROUP(gw, dg);
    DECODE_GROUP(uw, du);
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      __global const char* ap = aq + (size_t)tok[m] * K + kg * 128;
      const uint a0 = intel_sub_group_block_read((__global const uint*)ap);
      const uint a1 = intel_sub_group_block_read((__global const uint*)(ap + 64));
      __global const float* sp = asc + (size_t)kg * 4 * M + tok[m];
      const float s0 = sp[0], s1 = sp[M], s2 = sp[2 * M], s3 = sp[3 * M];
      float vg, vu;
      GROUP_DOT(dg, a0, a1, s0, s1, s2, s3, vg);
      GROUP_DOT(du, a0, a1, s0, s1, s2, s3, vu);
      rg[m] = fma(gs, vg, rg[m]);
      ru[m] = fma(us, vu, ru[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < TM; ++m)
    if (m < nr) {
      const float x = rg[m];
      h[(size_t)(r0 + m) * F + g * SG + l] = x / (1.0f + exp(-x)) * ru[m];
    }
}

// int8 rows with per-32 scales of h (slots x F), as rmsnorm_quant's act32 layout with row stride S.
// grid (16 * F / 256, n), local (16, 1): one sub-group per 256 values of a row.
#ifndef FV  // columns that hold values (Flash Next: 640 of each 768-wide row; the rest quantize as zeros)
#define FV F
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
// (-DMSUM, the two-pass down through decode + GEMM with mins, gemm.cl 103: each 16-value block's sum of its int8 codes
//  too, int16 [F / 64][S][4] in hs (a slot's four sums of a 64-value group side by side: the GEMM's tile gathers them
//  per lane by its slot in one 8-byte read), the residual's MSUM shorts further on: the min term's activation sums)
#ifdef MSUM
#define MSUM_ARG , __global short* hs
#else
#define MSUM_ARG
#endif
__kernel void moe_quant(__global const float* h, int F, int S, __global char* hq, __global float* hsc MSUM_ARG) {
  const int s = get_group_id(0), r = get_group_id(1), lane = get_sub_group_local_id();
  const int base = s * 256 + 16 * lane;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = base + i < FV ? MOE_ACT(h[(size_t)r * F + base + i]) : 0.0f;
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  uint pk[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 16; ++i) pk[i / 4] |= (uint)(convert_int_rte(v[i] * inv) & 0xFF) << (8 * (i % 4));
#ifdef MSUM
  {
    int sm = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) sm += convert_int_rte(v[i] * inv);
    hs[(((size_t)s * 4 + lane / 4) * S + r) * 4 + (lane & 3)] = (short)sm;
  }
#endif
  vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(hq + (size_t)r * F + base));
  if ((lane & 1) == 0) hsc[((size_t)s * 8 + lane / 2) * S + r] = amax / 127.0f;
#ifdef Q2M  // (two-pass mode: the rounding residual, same layout, Q2M bytes / Q2MS floats further on)
  float rmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] -= (float)convert_int_rte(v[i] * inv) * (amax / 127.0f);
    rmax = fmax(rmax, fabs(v[i]));
  }
  rmax = fmax(rmax, intel_sub_group_shuffle_xor(rmax, 1));
  const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
  uint rk[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 16; ++i) rk[i / 4] |= (uint)(convert_int_rte(v[i] * rinv) & 0xFF) << (8 * (i % 4));
#ifdef MSUM
  {
    int sm = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) sm += convert_int_rte(v[i] * rinv);
    hs[MSUM + (((size_t)s * 4 + lane / 4) * S + r) * 4 + (lane & 3)] = (short)sm;
  }
#endif
  vstore4((uint4)(rk[0], rk[1], rk[2], rk[3]), 0, (__global uint*)(hq + Q2M + (size_t)r * F + base));
  if ((lane & 1) == 0) hsc[Q2MS + ((size_t)s * 8 + lane / 2) * S + r] = rmax / 127.0f;
#endif
}

// (two-pass mode) h = silu(gate) * up over the first fv columns of n rows of stride F: the gate in h, the up
// projection in u (moe_rg wrote both in two passes each). grid (F, n).
__kernel void moe_silu_mul(__global float* h, __global const float* u, int F, int fv) {
  const int c = get_global_id(0), r = get_global_id(1);
  if (c >= fv) return;
  const size_t i = (size_t)r * F + c;
  const float g = h[i];
  h[i] = g / (1.0f + exp(-g)) * u[i];
}

// y[slot][N] = weight(slot) * (h[slot] W_down^T) for one tile and 16 columns. grid (N, max_tiles), local (16, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down(__global const uint* wd, __global const ushort* sd, __global const char* hq,
                       __global const float* hsc, int S, int K, int N, __global const int* tiles,
                       __global const float* swt, __global float* y) {
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int g = get_group_id(0), l = get_sub_group_local_id(), KG = K / 128;
  const size_t wo = (size_t)e * N * K / 16 + (size_t)g * KG * 128, so = (size_t)e * N * K / 128 + (size_t)g * KG * 16;
  float r[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) r[m] = 0.0f;
  for (int kg = 0; kg < KG; ++kg) {
    const uint8 D = intel_sub_group_block_read8(wd + wo + kg * 128);
    const uint cw[8] = {D.s0, D.s1, D.s2, D.s3, D.s4, D.s5, D.s6, D.s7};
    const float ws = bf16f(intel_sub_group_block_read_us(sd + so + kg * 16));
    uint dw[32];
    DECODE_GROUP(cw, dw);
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const int row = r0 + min(m, nr - 1);
      __global const char* ap = hq + (size_t)row * K + kg * 128;
      const uint a0 = intel_sub_group_block_read((__global const uint*)ap);
      const uint a1 = intel_sub_group_block_read((__global const uint*)(ap + 64));
      __global const float* sp = hsc + (size_t)kg * 4 * S + row;
      float v;
      GROUP_DOT(dw, a0, a1, sp[0], sp[S], sp[2 * S], sp[3 * S], v);
      r[m] = fma(ws, v, r[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < TM; ++m)
    if (m < nr) y[(size_t)(r0 + m) * N + g * SG + l] = swt[r0 + m] * r[m];
}

// x[t] += sigmoid-gated shared expert + the token's NU expert outputs. grid (N, T)
// z (2026-12-03): bit 1 reads x as 0, bit 2 reads sh as 0, in place of the zeroing launch the caller made before
// (Flash Next / DeepSeek-V4.1's block output: z 1; Inkling's ink_mo_, x and sh at once: z 3). The same sum as on a
// zeroed buffer, bit for bit: 0 + (v + g * 0) as before, whatever the buffer held
__kernel void moe_combine(__global float* x, __global const float* sh, __global const float* sgate,
                          __global const float* y, __global const int* inv, int N, int z) {
  const int c = get_global_id(0), t = get_global_id(1);
  if (c >= N) return;
  float v = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) v += y[(size_t)inv[t * NU + k] * N + c];
  const size_t i = (size_t)t * N + c;
  const float x0 = (z & 1) ? 0.0f : x[i], s0 = (z & 2) ? 0.0f : sh[i];
  x[i] = x0 + (v + sgate[t] * s0);
}
#endif
