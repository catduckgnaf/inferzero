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
// normed. The block's attention: the shared attn_fa_g / attn_fa_gcq -DFA_KV (ops_attn_g.cl)
#ifndef DFL_HD
#define DFL_HD 128
#endif
#define DFL_J (DFL_HD / 16)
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
// ARC_EXPERT_SPLIT: a pass's int8 latent rows, their scales and the routing's lists into one block of host memory, in
// one launch. grid (the uints of all the parts, rounded up).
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
// ARC_EXPERT_SPLIT: the GPUs' parts of the experts' sum, [W][stride] floats in host memory, added in the GPUs' order.
// grid (E, rows).
__kernel void expert_sum(__global float* x, __global const float* h, int W, int stride, int E) {
  const size_t j = (size_t)get_global_id(1) * E + get_global_id(0);
  float v = h[j];
  for (int r = 1; r < W; ++r) v += h[(size_t)r * stride + j];
  x[j] = v;
}
// x += y over rows [rows][E]. grid (E, rows).
__kernel void dfl_add(__global float* x, __global const float* y, int E) {
  const size_t j = (size_t)get_global_id(1) * E + get_global_id(0);
  x[j] += y[j];
}
