// Part of the non-GEMM kernels (zero/kernels/ops*.cl, KernelParts in zero/clrt.h): built after the parts before
// it, whose definitions it uses. The DFlash2 block drafter (and dfl_add, which the multi-GPU path uses too).

// ---- DFlash2 block drafter (z-lab/dflash model.py; zero/engine_drafters.h). Rows of a block of DB positions.
// Grouped dynamic causal conv over the block rows: out[t][c] = sum_k (base[k][c] + dyn[t][half][k][g(c)]) x[t-k][c]
// (x rows before 0 are zero), dyn rows [2][K][E/G] of ldd floats. grid (E, rows).
__kernel void dfl_conv(__global const float* x, __global const float* dyn, int ldd, int half_, __global const float* base,
                       int E, int G, int K, __global float* out) {
  const int c = get_global_id(0), t = get_global_id(1), N = E / G, g = c / G;
  float acc = 0.0f;
  for (int k = 0; k < K && k <= t; ++k)
    acc += (base[k * E + c] + dyn[(size_t)t * ldd + (half_ * K + k) * N + g]) * x[(size_t)(t - k) * E + c];
  out[(size_t)t * E + c] = acc;
}
// DFL_HD: the drafter's dims a head, 128 (DFlash2) or 256 (Spark-X2.6's DSpark); DFL_NO_QKNORM: its q and k are not
// normed; DFL_BLOCK_WIN: every block row reads the context the block's first row does (DSpark)
#ifndef DFL_HD
#define DFL_HD 128
#endif
#define DFL_J (DFL_HD / 16)
#ifdef DFL_BLOCK_WIN
#define DFL_ROW(i) 0
#else
#define DFL_ROW(i) (i)
#endif
// RMS norm (w) + RoPE over all the dims of each head, in place: rows [rows][ld], heads at h * DFL_HD. grid (16 * nh,
// rows).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dfl_norm_rope(__global float* x, int ld, __global const float* w, float eps, int pos0, float theta_scale) {
  const int m = get_global_id(1), hh = get_group_id(0), lane = get_sub_group_local_id();
  __global float* r = x + (size_t)m * ld + hh * DFL_HD;
  float v[DFL_J];
#pragma unroll
  for (int j = 0; j < DFL_J; ++j) v[j] = r[lane + 16 * j];
#ifdef DFL_NO_QKNORM  // (the same pairs (i, i + DFL_HD / 2) without the norm)
#pragma unroll
  for (int j = 0; j < DFL_J / 2; ++j) {
    const float theta = (float)(pos0 + m) * pow(theta_scale, (float)(lane + 16 * j));
    const float c = cos(theta), sn = sin(theta), a = v[j], b = v[j + DFL_J / 2];
    v[j] = a * c - b * sn;
    v[j + DFL_J / 2] = a * sn + b * c;
  }
#else  // (128 dims: qsa_norm_rope's; 1-D positions: no sections, every pair at t)
  qsa_norm_rope(v, w, eps, (int3)(pos0 + m, pos0 + m, pos0 + m), theta_scale, QD, (int4)(0, 0, 0, 0));
#endif
#pragma unroll
  for (int j = 0; j < DFL_J; ++j) r[lane + 16 * j] = v[j];
}
// k, v rows [rows][KVW] (k normed and rotated) into the context rings [R][KVW] at positions pos0 + row. grid (KVW, rows).
__kernel void dfl_kv_store(__global const float* k, __global const float* v, int KVW, int pos0, int R,
                           __global float* rk, __global float* rv) {
  const int i = get_global_id(0), m = get_global_id(1);
  const size_t dst = (size_t)((pos0 + m) % R) * KVW + i;
  rk[dst] = k[(size_t)m * KVW + i];
  rv[dst] = v[(size_t)m * KVW + i];
}
// Block attention: query row i (position start + i) of head h over the context keys at positions > start + i - win
// (ring of R positions) and every block key, or with causal the block's keys 0 .. i (the drafter's is_causal).
// q [rows][NH * HD], kb / vb [rows][NKV * HD] (k normed + rotated), out [rows][NH * HD], HD = DFL_HD. grid (HD, rows *
// NH), local (HD, 1).
__kernel void dfl_attn(__global const float* q, __global const float* kb, __global const float* vb,
                       __global const float* rk, __global const float* rv, int R, int start, int rows, int win, int NH,
                       int NKV, __global float* out, int causal) {
  const int d = get_local_id(0), i = get_group_id(1) / NH, h = get_group_id(1) % NH, g = h / (NH / NKV);
  const int KVW = NKV * DFL_HD, lo = max(0, start + DFL_ROW(i) - win + 1), nc = start - lo;
  const int nk = nc + (causal ? i + 1 : rows);
  __local float qv[DFL_HD];
  __local float sc[4096 + 64];
  __local float red[DFL_HD];
  qv[d] = q[((size_t)i * NH + h) * DFL_HD + d] * rsqrt((float)DFL_HD);
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (int k = d; k < nk; k += DFL_HD) {
    __global const float* kr = (k < nc ? rk + (size_t)((lo + k) % R) * KVW : kb + (size_t)(k - nc) * KVW) + g * DFL_HD;
    float s = 0.0f;
    for (int e = 0; e < DFL_HD; ++e) s += qv[e] * kr[e];
    sc[k] = s;
    mx = fmax(mx, s);
  }
  mx = work_group_reduce_max(mx);
  float z = 0.0f;
  for (int k = d; k < nk; k += DFL_HD) {
    const float p = exp(sc[k] - mx);
    sc[k] = p;
    z += p;
  }
  z = work_group_reduce_add(z);
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc = 0.0f;
  for (int k = 0; k < nk; ++k) {
    __global const float* vr = (k < nc ? rv + (size_t)((lo + k) % R) * KVW : vb + (size_t)(k - nc) * KVW) + g * DFL_HD;
    acc += sc[k] * vr[d];
  }
  out[((size_t)i * NH + h) * DFL_HD + d] = acc / z;
}
// dfl_attn split over the keys (2026-12-21, ARC_DFL_ATTN): a work-group per (block row i, KV head g), its 8
// sub-groups taking every 8th key; a lane holds 8 of a head's QD = 128 dims (lane + 16 j), the G = NH / NKV query
// heads that read KV head g in registers, an online softmax a head and sub-group, the 8 merged at the end. The same
// keys and masks as dfl_attn (the window a row: context positions > start + i - win; the block's keys, all or
// 0 .. i with causal); not bit for bit with it (the drafts only). dfl_attn (a (row, head) a group, a lane a key row,
// then every key in turn for the values): 37 ms a layer on the laptop's Muse Glimmer at 1,650 tokens. grid
// (128, rows * NH / DFT_G), local (128, 1); DFT_G: the query heads a work-group takes, all of its KV head's (at most 8)
// at 128 dims, 1 at 256 (16 dims a lane, the same registers a head as two of 128)
#ifndef DFT_G
#define DFT_G 4
#endif
__kernel __attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void dfl_attn_t(__global const float* q, __global const float* kb, __global const float* vb, __global const float* rk,
                __global const float* rv, int R, int start, int rows, int win, int NH, int NKV, __global float* out,
                int causal) {
  const int lid = get_local_id(0), sg = lid / 16, ln = lid % 16;
  // (hq: the group's first query head, g the KV head it reads)
  const int ng = NH / DFT_G, i = get_group_id(1) / ng, hq = get_group_id(1) % ng * DFT_G, g = hq / (NH / NKV);
  const int KVW = NKV * DFL_HD;
  const int lo = max(0, start + DFL_ROW(i) - win + 1), nc = start - lo, nk = nc + (causal ? i + 1 : rows);
  const float qs = rsqrt((float)DFL_HD);
  float qv[DFT_G][DFL_J], acc[DFT_G][DFL_J], m[DFT_G], l[DFT_G];
  for (int h = 0; h < DFT_G; ++h) {
    for (int j = 0; j < DFL_J; ++j) {
      qv[h][j] = q[((size_t)i * NH + hq + h) * DFL_HD + ln + 16 * j] * qs;
      acc[h][j] = 0.0f;
    }
    m[h] = -INFINITY, l[h] = 0.0f;
  }
  for (int k = sg; k < nk; k += 8) {
    const size_t o = (k < nc ? (size_t)((lo + k) % R) : (size_t)(k - nc)) * KVW + g * DFL_HD + ln;
    __global const float* kr = (k < nc ? rk : kb) + o;
    __global const float* vr = (k < nc ? rv : vb) + o;
    float kx[DFL_J], vx[DFL_J];
    for (int j = 0; j < DFL_J; ++j) kx[j] = kr[16 * j], vx[j] = vr[16 * j];
    for (int h = 0; h < DFT_G; ++h) {
      float sc = 0.0f;
      for (int j = 0; j < DFL_J; ++j) sc += qv[h][j] * kx[j];
      sc = sub_group_reduce_add(sc);
      const float mn = fmax(m[h], sc), al = exp(m[h] - mn), p = exp(sc - mn);
      l[h] = l[h] * al + p, m[h] = mn;
      for (int j = 0; j < DFL_J; ++j) acc[h][j] = acc[h][j] * al + p * vx[j];
    }
  }
  __local float lm[8][DFT_G], ll[8][DFT_G], la[8][DFT_G][DFL_HD];
  for (int h = 0; h < DFT_G; ++h) {
    if (ln == 0) lm[sg][h] = m[h], ll[sg][h] = l[h];
    for (int j = 0; j < DFL_J; ++j) la[sg][h][ln + 16 * j] = acc[h][j];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int h = 0; h < DFT_G; ++h)
    for (int d = lid; d < DFL_HD; d += 128) {  // (a lane writes one dim of 128, two of 256)
      float M = -INFINITY, L = 0.0f, A = 0.0f;
      for (int t = 0; t < 8; ++t) M = fmax(M, lm[t][h]);
      for (int t = 0; t < 8; ++t) {
        if (lm[t][h] == -INFINITY) continue;  // (a sub-group with no keys)
        const float w = exp(lm[t][h] - M);
        L += ll[t][h] * w, A += la[t][h][d] * w;
      }
      out[((size_t)i * NH + hq + h) * DFL_HD + d] = L > 0.0f ? A / L : 0.0f;
    }
}
// x += y over rows [rows][E]. grid (E, rows).
// ARC_EXPERT_SPLIT: a pass's int8 latent rows, their scales and the routing's lists into one block of host memory
__kernel void expert_pack(__global uint* o, __global const uint* aq, __global const uint* asc, __global const uint* tiles,
                          __global const uint* stok, __global const uint* swt, __global const uint* inv,
                          __global const uint* sgate, int n0, int a1, int n1, int a2, int n2, int a3, int a4, int a5, int n3,
                          int a6, int T) {
  int i = get_global_id(0);
  if (i < n0) { o[i] = aq[i]; return; }
  if ((i -= n0) < n1) { o[a1 + i] = asc[i]; return; }
  if ((i -= n1) < n2) { o[a2 + i] = tiles[i]; return; }
  if ((i -= n2) < n3) { o[a3 + i] = stok[i]; return; }
  if ((i -= n3) < n3) { o[a4 + i] = swt[i]; return; }
  if ((i -= n3) < n3) { o[a5 + i] = inv[i]; return; }
  if ((i -= n3) < T) o[a6 + i] = sgate[i];
}
// ARC_EXPERT_SPLIT: the GPUs' parts of the experts' sum, [W][stride] floats in host memory, added in their order
__kernel void expert_sum(__global float* x, __global const float* h, int W, int stride, int E) {
  const size_t j = (size_t)get_global_id(1) * E + get_global_id(0);
  float v = h[j];
  for (int r = 1; r < W; ++r) v += h[(size_t)r * stride + j];
  x[j] = v;
}
// ARC_HYBRID_X: n floats of each row (n a multiple of 128) between a GPU's memory and the host buffer in one launch, by
// block messages of 128 values a sub-group; as half floats with -DHX_F16. grid (n / 8, rows), local (16, 1).
#ifdef HX
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_put(__global const float* x, int ldx, __global uchar* h, int base, int ldh) {
  const size_t g = (size_t)get_group_id(0) * 128, t = get_global_id(1);
  const float8 v = as_float8(intel_sub_group_block_read8((__global const uint*)(x + t * ldx + g)));
  const size_t at = (size_t)base + t * ldh + g;
#ifdef HX_F16
  intel_sub_group_block_write_us8((__global ushort*)h + at, as_ushort8(convert_half8_rte(v)));
#else
  intel_sub_group_block_write8((__global uint*)h + at, as_uint8(v));
#endif
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_get(__global const uchar* h, int base, int ldh, __global float* x, int off, int ldx) {
  const size_t g = (size_t)get_group_id(0) * 128, t = get_global_id(1);
  const size_t at = (size_t)base + t * ldh + g;
#ifdef HX_F16
  const float8 v = convert_float8(as_half8(intel_sub_group_block_read_us8((__global const ushort*)h + at)));
#else
  const float8 v = as_float8(intel_sub_group_block_read8((__global const uint*)h + at));
#endif
  intel_sub_group_block_write8((__global uint*)(x + off + t * ldx + g), as_uint8(v));
}
#endif
__kernel void dfl_add(__global float* x, __global const float* y, int E) {
  const size_t j = (size_t)get_global_id(1) * E + get_global_id(0);
  x[j] += y[j];
}
