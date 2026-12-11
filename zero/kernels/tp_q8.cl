// Multi-GPU prompt sums with 8-bit parts (ARC_TP_PARTS=q8; zero/mgpu/engine_tp.h, tp_reduce_rs_pipe): the f16
// reduce-scatter's kernels (tp.cl: tp_half, tp_rs_sum, tp_rs_add_r) with every value on the wire as a signed byte and
// a scale for each block of 32 values. Built only when the switch is on (tp_build_q8), so tp.cl and the default sums
// stay as they were. tests/test_tp_q8.cpp runs this file's code on the CPU.
//
// A block is 36 bytes: its 32 values as signed bytes (value j in byte j), then its scale as an f32: the block's
// largest magnitude / 127, 0 for a block of zeros. A value v goes out as round(v / scale), in [-127, 127], and is read
// back as that byte times the scale: within half a step of v (0.4 % of the block's largest value), the largest value
// itself exactly. Blocks are 32 consecutive values of one row (n_embd is a multiple of 32), so a piece of rows is a
// whole number of blocks and one contiguous copy. Where f16 sends 64 bytes for 32 values, this sends 36.
//
// The sums are as in tp.cl: the parts added in rank order in f32 (this GPU's own from its memory, the others' as
// read), the block's sum rounded once to its 8-bit form (res, sent to the others), and that same read-back value added
// to x here and by every other GPU, so every GPU's residual stream stays identical.
// FP_CONTRACT off: the read-back value (q * scale) is rounded alone before it is added, the same on every GPU.
#pragma OPENCL FP_CONTRACT OFF

#define Q8_N 32
#define Q8_BYTES 36

// value t (0-3) of the word's four values, sign extended
inline int q8_val(uint u, int t) { return ((int)(u << (24 - 8 * t))) >> 24; }
// the value a byte stands for
inline float q8_deq(int q, float sc) { return (float)q * sc; }
inline float q8_scale(float amax) { return amax / 127.0f; }
inline float q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }
inline int q8_q(float v, float inv) {
  const int q = (int)rint(v * inv);
  return q > 127 ? 127 : (q < -127 ? -127 : q);
}
inline uint q8_word(int a, int b, int c, int d) {
  return (uint)(a & 255) | ((uint)(b & 255) << 8) | ((uint)(c & 255) << 16) | ((uint)(d & 255) << 24);
}
inline float q8_amax(__private const float* v) {
  float m = 0.0f;
  for (int j = 0; j < Q8_N; ++j) {
    const float a = fabs(v[j]);
    m = a > m ? a : m;
  }
  return m;
}
// the block v[0..32) written at w (4-byte aligned): 8 words of values, then the scale
inline void q8_put(__private const float* v, float amax, __global uint* w) {
  const float inv = q8_inv(amax);
  for (int g = 0; g < 8; ++g)
    w[g] = q8_word(q8_q(v[4 * g], inv), q8_q(v[4 * g + 1], inv), q8_q(v[4 * g + 2], inv), q8_q(v[4 * g + 3], inv));
  w[8] = as_uint(q8_scale(amax));
}

// This GPU's part to 8-bit blocks (nb blocks of src into dst), as tp_half does for f16. A value beyond lim or not a
// number sets *flag (then every GPU sums this projection in f32, tp_reduce_rs_pipe) and its block is left unwritten.
// This GPU's own blocks [b0, b1) are only checked: tp_q8_rs_sum reads them in f32 and writes its sums over them.
__kernel void tp_q8_pack(__global const float* src, __global uchar* dst, int nb, __global int* flag, float lim, int b0,
                         int b1) {
  const int b = (int)get_global_id(0);
  if (b >= nb) return;
  float v[Q8_N];
  int bad = 0;
  for (int j = 0; j < Q8_N; ++j) {
    v[j] = src[(size_t)b * Q8_N + j];
    if (!(fabs(v[j]) <= lim)) bad = 1;
  }
  if (bad) {
    *flag = 1;
    return;
  }
  if (b >= b0 && b < b1) return;
  q8_put(v, q8_amax(v), (__global uint*)(dst + (size_t)b * Q8_BYTES));
}

// This GPU's blocks [b0, b1): the parts summed in rank order (its own from its memory in f32, the others' read from
// put at put_off + k * stride, in bytes), the sum to 8 bits once into res (sent to the others), and that read-back
// value added to x as the other GPUs add it.
__kernel void tp_q8_rs_sum(__global float* x, __global const float* part, __global const uchar* put, ulong put_off,
                           ulong stride, int np, int me, int b0, int b1, __global uchar* res) {
  const int b = b0 + (int)get_global_id(0);
  if (b >= b1) return;
  float s[Q8_N];
  for (int j = 0; j < Q8_N; ++j) s[j] = 0.0f;
  for (int k = 0; k < np; ++k) {
    if (k == me) {
      for (int j = 0; j < Q8_N; ++j) s[j] += part[(size_t)b * Q8_N + j];
    } else {
      __global const uint* w = (__global const uint*)(put + put_off + k * stride + (size_t)b * Q8_BYTES);
      const float sc = as_float(w[8]);
      for (int g = 0; g < 8; ++g)
        for (int t = 0; t < 4; ++t) s[4 * g + t] += q8_deq(q8_val(w[g], t), sc);
    }
  }
  const float amax = q8_amax(s);
  q8_put(s, amax, (__global uint*)(res + (size_t)b * Q8_BYTES));
  const float sc = q8_scale(amax), inv = q8_inv(amax);
  for (int j = 0; j < Q8_N; ++j) x[(size_t)b * Q8_N + j] += q8_deq(q8_q(s[j], inv), sc);
}

// Another GPU's sums of blocks [b0, b1) (at res_off, in bytes) added to x, as tp_q8_rs_sum added them there.
__kernel void tp_q8_rs_add_r(__global float* x, __global const uchar* res, ulong res_off, int b0, int b1) {
  const int b = b0 + (int)get_global_id(0);
  if (b >= b1) return;
  __global const uint* w = (__global const uint*)(res + res_off + (size_t)b * Q8_BYTES);
  const float sc = as_float(w[8]);
  for (int g = 0; g < 8; ++g)
    for (int t = 0; t < 4; ++t) x[(size_t)b * Q8_N + 4 * g + t] += q8_deq(q8_val(w[g], t), sc);
}
