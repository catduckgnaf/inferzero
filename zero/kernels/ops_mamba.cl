// Mamba-2 (Nemotron-H; zero/engine_nemotron.h): the kernels of a recurrent layer. A part of the ops program
// (zero/clrt.h KernelParts), built after ops.cl, whose quant_store16 and silu it uses.
//
// A token's row of ssm_in: [z (Di) | x (Di) | B (MB_G x 128) | C (MB_G x 128) | dt (heads)], P values. x, B and C go
// through a causal conv of 4 with a bias, then SiLU: C channels, Di + 2 x MB_G x 128. A head's state is MB_DV x 128.

// The conv over the C channels at column `off` of the rows `in`. One sub-group per 128 channels and token, 8 channels a
// lane; the three rows before the first from cstate. grid (C / 128 * 16, T)
// MB_HIST: one token (T = 1), its history updated here too, mamba_conv_hist's launch saved (each lane its own channels)
#ifdef MB_HIST
#define MB_CST
#else
#define MB_CST const
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mamba_conv(__global const float* in, int P, int off, __global MB_CST float* cstate,
                         __global const float* cw, __global const float* cb, int C, int T, __global float* out) {
  const int m = get_global_id(1), c0 = get_global_id(0) / 16 * 128 + get_sub_group_local_id() * 8;
  if (m >= T || c0 >= C) return;
  float8 h[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int tt = m - 3 + t;
    h[t] = tt >= 0 ? vload8(0, in + (size_t)tt * P + off + c0) : vload8(0, cstate + (size_t)(tt + 3) * C + c0);
  }
  float r[8];
  const float8 b = vload8(0, cb + c0);
#define MB_TAP(s, i)                                                             \
  {                                                                              \
    const float4 w = vload4(i, cw + (size_t)c0 * 4);                             \
    r[i] = b.s + (w.x * h[0].s + w.y * h[1].s + w.z * h[2].s + w.w * h[3].s);    \
  }
  MB_TAP(s0, 0) MB_TAP(s1, 1) MB_TAP(s2, 2) MB_TAP(s3, 3)
  MB_TAP(s4, 4) MB_TAP(s5, 5) MB_TAP(s6, 6) MB_TAP(s7, 7)
#undef MB_TAP
  const float8 a = (float8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
  vstore8(a / (1.0f + exp(-a)), 0, out + (size_t)m * C + c0);
#ifdef MB_HIST
#pragma unroll
  for (int t = 0; t < 3; ++t) vstore8(h[t + 1], 0, cstate + (size_t)t * C + c0);
#endif
}

#undef MB_CST

// The conv's history after T tokens: the last three input rows. grid (C)
__kernel void mamba_conv_hist(__global const float* in, int P, int off, __global float* cstate, int C, int T) {
  const int c = get_global_id(0);
  if (c >= C) return;
  const float old[3] = {cstate[c], cstate[C + c], cstate[2 * C + c]};
  for (int i = 0; i < 3; ++i) {
    const int t = T - 3 + i;
    cstate[(size_t)i * C + c] = t >= 0 ? in[(size_t)t * P + off + c] : old[i + T];
  }
}

#ifndef MB_DV
#define MB_DV 64  // (channels a head)
#endif
#ifndef MB_G
#define MB_G 8  // (groups: heads of one group share B and C)
#endif
// The state's update, token by token: with dt = softplus(raw + bias), S = exp(dt a) S + dt x B^T and y = S C + d x.
// Each lane owns one channel's 128 state values in registers (as gdn_recur); B and C are block reads, read by lane
// broadcasts. The state is read from S and written to Sout (the same buffer: in place). Needs 256 registers.
// raw: ssm_in's rows, dt at column dto; x: mamba_conv's rows. grid (H * MB_DV)
#ifdef NO_SG8
#define MB_W 16
#else
#define MB_W 8
#endif
__attribute__((intel_reqd_sub_group_size(MB_W)))
__kernel void mamba_recur(__global const float* raw, int P, int dto, __global const float* x, int C, int Di, int H,
                          __global const float* dtb, __global const float* a, __global const float* d,
                          __global const float* S, int T, __global float* y, __global float* Sout) {
  const int c = get_global_id(0), h = c / MB_DV;
  const int go = Di + h / (H / MB_G) * 128;  // (this head's B; its C MB_G x 128 further)
  float s[128];
  __global const float* sp = S + (size_t)c * 128;
#pragma unroll
  for (int i = 0; i < 128; i += 16) {
    const float16 v = vload16(i / 16, sp);
    s[i] = v.s0; s[i + 1] = v.s1; s[i + 2] = v.s2; s[i + 3] = v.s3;
    s[i + 4] = v.s4; s[i + 5] = v.s5; s[i + 6] = v.s6; s[i + 7] = v.s7;
    s[i + 8] = v.s8; s[i + 9] = v.s9; s[i + 10] = v.sa; s[i + 11] = v.sb;
    s[i + 12] = v.sc; s[i + 13] = v.sd; s[i + 14] = v.se; s[i + 15] = v.sf;
  }
  const float hb = dtb[h], ha = a[h], hd = d[h];
  for (int t = 0; t < T; ++t) {
    __global const float* row = x + (size_t)t * C;
    float br[128 / MB_W], cr[128 / MB_W];
#pragma unroll
    for (int i = 0; i < 128 / MB_W; ++i) {
      br[i] = as_float(intel_sub_group_block_read((__global const uint*)(row + go + i * MB_W)));
      cr[i] = as_float(intel_sub_group_block_read((__global const uint*)(row + go + MB_G * 128 + i * MB_W)));
    }
    const float r = raw[(size_t)t * P + dto + h] + hb;
    const float dt = r > 20.0f ? r : log1p(exp(r)), keep = exp(dt * ha), xv = row[c], u = dt * xv;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#define MB_STEP(n, o)                                                                                      \
  s[i + n] = fma(intel_sub_group_shuffle(br[(i + n) / MB_W], (i + n) % MB_W), u, s[i + n] * keep);         \
  o = fma(s[i + n], intel_sub_group_shuffle(cr[(i + n) / MB_W], (i + n) % MB_W), o);
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      MB_STEP(0, o0) MB_STEP(1, o1) MB_STEP(2, o2) MB_STEP(3, o3)
    }
#undef MB_STEP
    y[(size_t)t * Di + c] = ((o0 + o1) + (o2 + o3)) + hd * xv;
  }
  __global float* so = Sout + (size_t)c * 128;
#pragma unroll
  for (int i = 0; i < 128; i += 16)
    vstore16((float16)(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5], s[i + 6], s[i + 7], s[i + 8], s[i + 9],
                       s[i + 10], s[i + 11], s[i + 12], s[i + 13], s[i + 14], s[i + 15]), i / 16, so);
}
#undef MB_W

#ifndef MB_GV
#define MB_GV 512  // (values a group of the norm: 128, or a multiple of 256)
#endif
// y * silu(z), RMS-normed over each group of MB_GV values with the weights w, quantized (z: ssm_in's rows, its first
// K columns). Each sub-group sums the squares of its superblock's whole group itself. grid (256, M), local (256, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void mamba_norm_quant(__global const float* y, __global const float* z, int P, __global const float* w, int K,
                               int M, int T, float eps, __global char* aq, __global float* asc, __global ushort* absum,
                               int act32) {
  const int m = get_group_id(1), lane = get_sub_group_local_id();
  __global const float *yr = y + (size_t)m * K, *zr = z + (size_t)m * P;
  for (int s = get_sub_group_id(); s < K / 256; s += get_num_sub_groups()) {
    float v[16];
    const int base = s * 256 + 16 * lane;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    if (m < T) {
      const float16 g = vload16(0, zr + base), o = vload16(0, yr + base) * (g / (1.0f + exp(-g)));
      float ss = 0.0f;
#if MB_GV == 128
      ss = dot(o.lo.lo, o.lo.lo) + dot(o.lo.hi, o.lo.hi) + dot(o.hi.lo, o.hi.lo) + dot(o.hi.hi, o.hi.hi);
      ss += intel_sub_group_shuffle_xor(ss, 1);
      ss += intel_sub_group_shuffle_xor(ss, 2);
      ss += intel_sub_group_shuffle_xor(ss, 4);
#else
      const int g0 = s / (MB_GV / 256) * MB_GV;
#pragma unroll
      for (int q = 0; q < MB_GV / 256; ++q) {
        const int b = g0 + q * 256 + 16 * lane;
        const float16 gq = vload16(0, zr + b), e = vload16(0, yr + b) * (gq / (1.0f + exp(-gq)));
        ss += dot(e.lo.lo, e.lo.lo) + dot(e.lo.hi, e.lo.hi) + dot(e.hi.lo, e.hi.lo) + dot(e.hi.hi, e.hi.hi);
      }
      ss = sub_group_reduce_add(ss);
#endif
      vstore16(o * rsqrt(ss / (float)MB_GV + eps) * vload16(0, w + base), 0, v);
    }
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}
