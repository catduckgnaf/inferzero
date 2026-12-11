// Multi-GPU prompt sums with 8-bit parts (ARC_TP_PARTS=q8; zero/mgpu/engine_tp.h, tp_reduce_rs_pipe): the f16
// reduce-scatter's kernels (tp.cl: tp_half, tp_rs_sum, tp_rs_add_r) with every value on the wire as a signed byte and
// a scale for each block of 32 values. Built only when the switch is on (Engine::tp_build_q8), so tp.cl and the
// default sums stay as they were. tests/test_tp_q8.cpp compiles this very file as C++ and runs it on the CPU, and
// builds and runs it on an OpenCL CPU device where there is one.
//
// A block is 36 bytes: its 32 values as signed bytes (value j in byte j), then its scale as an f32: the block's
// largest magnitude / 127, 0 for a block of zeros. A value v goes out as round(v / scale) in [-127, 127] and is read
// back as that byte times the scale: within half a step of v (0.4 % of the block's largest value). Blocks are 32
// consecutive values of one row (n_embd is a multiple of 32, checked at load), so a piece of rows is a whole number of
// blocks and one contiguous copy. Where f16 sends 64 bytes for 32 values, this sends 36.
//
// The sums are as in tp.cl: the parts added in rank order in f32 (this GPU's own from its memory, the others' as
// read), the block's sum rounded once to its 8-bit form (res, sent to the others), and the value those bytes stand for
// added to x here and, by tp_q8_rs_add_r, on every other GPU. The bytes are made once, by the block's owner, and every
// GPU, the owner too, adds what the bytes say, so every GPU's residual stream stays identical. FP_CONTRACT off: q *
// scale is rounded alone before it is added to x in both kernels, never fused in one and not in the other.
#pragma OPENCL FP_CONTRACT OFF

#define Q8_N 32
#define Q8_BYTES 36

// value t (0-3) of the word's four values, sign extended
inline int q8_val(uint u, int t) { return ((int)(u << (24 - 8 * t))) >> 24; }
// a block's scale: its largest magnitude / 127 (0 for a block of zeros)
inline float q8_scale(float amax) { return amax / 127.0f; }
// the byte a value goes out as; no scale (a block of zeros): 0
inline int q8_q(float v, float sc) {
  if (!(sc > 0.0f)) return 0;
  const int q = (int)rint(v / sc);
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
// the block v[0..32) made into bytes q[j] and written at w (4-byte aligned): 8 words of values, then the scale sc
inline void q8_put(__private const float* v, float sc, __private int* q, __global uint* w) {
  for (int j = 0; j < Q8_N; ++j) q[j] = q8_q(v[j], sc);
  for (int g = 0; g < 8; ++g) w[g] = q8_word(q[4 * g], q[4 * g + 1], q[4 * g + 2], q[4 * g + 3]);
  w[8] = as_uint(sc);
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
  int q[Q8_N];
  q8_put(v, q8_scale(q8_amax(v)), q, (__global uint*)(dst + (size_t)b * Q8_BYTES));
}

// This GPU's blocks [b0, b1): the parts summed in rank order (its own from its memory in f32, the others' read from
// put at put_off + k * stride, in bytes), the sum made into bytes once into res (sent to the others), and the value
// of those bytes added to x as the other GPUs add it.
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
        for (int t = 0; t < 4; ++t) {
          const float d = (float)q8_val(w[g], t) * sc;
          s[4 * g + t] += d;
        }
    }
  }
  const float sc = q8_scale(q8_amax(s));
  int q[Q8_N];
  q8_put(s, sc, q, (__global uint*)(res + (size_t)b * Q8_BYTES));
  for (int j = 0; j < Q8_N; ++j) {
    const float d = (float)q[j] * sc;
    x[(size_t)b * Q8_N + j] += d;
  }
}

// Another GPU's sums of blocks [b0, b1) (at res_off, in bytes) added to x, as tp_q8_rs_sum added them there.
__kernel void tp_q8_rs_add_r(__global float* x, __global const uchar* res, ulong res_off, int b0, int b1) {
  const int b = b0 + (int)get_global_id(0);
  if (b >= b1) return;
  __global const uint* w = (__global const uint*)(res + res_off + (size_t)b * Q8_BYTES);
  const float sc = as_float(w[8]);
  for (int g = 0; g < 8; ++g)
    for (int t = 0; t < 4; ++t) {
      const float d = (float)q8_val(w[g], t) * sc;
      x[(size_t)b * Q8_N + 4 * g + t] += d;
    }
}
