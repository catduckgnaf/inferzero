#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// Non-GEMM kernels of the forward passes (norms, activation quantization, Gated DeltaNet, RoPE, attention,
// MTP helpers). Activation quantization layout matches kernels/gemm.cl.
// The first part of them (KernelParts in zero/clrt.h): the common definitions, the norms and activation
// quantization, Whisper's helpers and Gated DeltaNet; the parts after it are ops_attn.cl, ops_attn_g.cl, ops_vit.cl,
// ops_flashnext.cl and ops_dflash.cl, each built with the ones before it.

#define SG 16
// int8 attention: scale blocks per q/K/V row (see attn_q8); the engine passes -DSB to the attention kernels
#ifndef SB
#define SB 1
#endif
// The float attention (ops_attn_g.cl): the K rows in f32 (-DK_F16: in f16, half the K bytes to read. Qwen3-ASR,
// 72-token prompt against f32: KL < 0.00001 either way (max 0.00004); attention -10 %, one token at 2048 of context
// 26.8 -> 27.9 tok/s)
#ifdef K_F16
#define KC_T half
#define KLD16(p) vload_half16(0, p)
#define KST1(x, p) vstore_half(x, 0, p)
#elif defined(K_I8)  // (int8 rows with their scales behind them: read by -DFA_SETS alone, ops_attn_g.cl)
#define KC_T char
#define KLD16(p) convert_float16(vload16(0, p))
#define KST1(x, p) (*(p) = convert_char_sat_rte(x))
#else
#define KC_T float
#define KLD16(p) vload16(0, p)
#define KST1(x, p) (*(p) = (x))
#endif
// and the V rows in f16
#define VC_T half
#define VC_RAW ushort
#define VLD4(p) vload_half4(0, p)  // (this and the next: also as VLD##n, FA_LDP in ops_attn_g.cl)
#define VLD8(p) vload_half8(0, p)
#define VLD16(p) vload_half16(0, p)
#define VST1(x, p) vstore_half(x, 0, p)

// ---- swq begin (the text up to "swq end" is also put in front of decode.cl for moe_gateup_q's -DGU_SWQ form, the
// shared expert's swiglu_quant in the routed experts' gate / up launch: the same functions, so the same bytes;
// zero/engine_setup.h swq_src)
inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erf(x * 0.70710678118654752f)); }

// Quantizes superblock s of row m to int8. Lane l holds v[i] = element s*256 + 16*l + i.
// Scale per 256 elements (asc [K/256][M]) or, with act32, per 32 elements (asc [K/32][M]).
// absum [K/16][M] holds the int8 sum of each 16-element block (for weight types with mins).
inline void quant_store16(const float* v, int s, int m, int M, int K, __global char* aq, __global float* asc,
                          __global ushort* absum, int act32) {
  const int lane = get_sub_group_local_id();
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  if (act32) amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  else amax = sub_group_reduce_max(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  int sum = 0;
  uint pk[4] = {0, 0, 0, 0};
#ifdef Q2_AQ
  float res[16];  // (two passes: what the int8 values miss)
#endif
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int q = convert_int_rte(v[i] * inv);
    sum += q;
    pk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
#ifdef Q2_AQ
    res[i] = v[i] - (float)q * (amax / 127.0f);
#endif
  }
  vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(aq + (size_t)m * K + s * 256 + 16 * lane));
#ifdef H8F
  // (zero/engine_h8.h h8_float: the values before rounding too, H8F bytes further on, for the H8 rotation)
  vstore16((float16)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]), 0,
           (__global float*)(aq + H8F) + (size_t)m * K + s * 256 + 16 * lane);
#endif
  absum[((size_t)s * 16 + lane) * M + m] = (ushort)(short)sum;
  if (act32) {
    if ((lane & 1) == 0) asc[((size_t)s * 8 + lane / 2) * M + m] = amax / 127.0f;
  } else if (lane == 0) {
    asc[(size_t)s * M + m] = amax / 127.0f;
  }
#ifdef Q2_AQ
  // the residual rounded the same way, in the same layout, Q2_AQ bytes / Q2_SC floats / Q2_AB shorts further on
  {
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) rmax = fmax(rmax, fabs(res[i]));
    if (act32) rmax = fmax(rmax, intel_sub_group_shuffle_xor(rmax, 1));
    else rmax = sub_group_reduce_max(rmax);
    const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
    int rsum = 0;
    uint rk[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int q = convert_int_rte(res[i] * rinv);
      rsum += q;
      rk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
    }
    __global char* aq2 = aq + Q2_AQ;
    __global float* asc2 = asc + Q2_SC;
    __global ushort* ab2 = absum + Q2_AB;
    vstore4((uint4)(rk[0], rk[1], rk[2], rk[3]), 0, (__global uint*)(aq2 + (size_t)m * K + s * 256 + 16 * lane));
    ab2[((size_t)s * 16 + lane) * M + m] = (ushort)(short)rsum;
    if (act32) {
      if ((lane & 1) == 0) asc2[((size_t)s * 8 + lane / 2) * M + m] = rmax / 127.0f;
    } else if (lane == 0) {
      asc2[(size_t)s * M + m] = rmax / 127.0f;
    }
  }
#endif
}
// the squared ReLU with a soft clamp (Hparams::ffn_relu2); moe.cl's MOE_ACT is the same formula (keep both equal)
inline float relu2(float x) {
#if defined(SWI_RELU2) && SWI_RELU2 == 2  // (Nemotron-H: without the clamp)
  const float r = fmax(x, 0.0f);
#else
  const float r = fmax(16.0f * tanh(x * 0.0625f), 0.0f);
#endif
  return r * r;
}
// superblock s of row m of y = silu(gate) * up (-DSWI_GELU: gelu_erf(gate) * up; with `fused` gr holds y),
// quantized: swiglu_quant's body, and moe_gateup_q's -DGU_SWQ row (decode_moe.cl). gr: the row, [gate | up] (2F) or
// y (F)
inline void swiglu_sb(__global const float* gr, int F, int s, int m, int M, bool valid, int fused,
                      __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int lane = get_sub_group_local_id();
  const int base = s * 256 + 16 * lane;
  // (the row's flags tested once, the 16 values of a lane as one vector load each: the per-element branches kept
  //  every load apart; the same arithmetic per element)
  float v[16];
  if (!valid) {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;
  } else {
    const float16 g = vload16(0, gr + base);
    const float gv[16] = {g.s0, g.s1, g.s2, g.s3, g.s4, g.s5, g.s6, g.s7,
                          g.s8, g.s9, g.sa, g.sb, g.sc, g.sd, g.se, g.sf};
    if (fused) {
#ifdef SWI_RELU2  // (NemoChonk, Hparams::ffn_relu2: max(16 tanh(x / 16), 0)^2 of a gate-less FFN's rows)
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = relu2(gv[i]);
#else
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = gv[i];
#endif
    } else {
      const float16 u = vload16(0, gr + F + base);
      const float uv[16] = {u.s0, u.s1, u.s2, u.s3, u.s4, u.s5, u.s6, u.s7,
                            u.s8, u.s9, u.sa, u.sb, u.sc, u.sd, u.se, u.sf};
#ifdef SWI_CLAMP  // (DeepSeek-V4.1's shared expert: silu(min(g, L)) * clamp(u, -L, L))
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = silu(fmin(gv[i], SWI_CLAMP)) * clamp(uv[i], -SWI_CLAMP, SWI_CLAMP);
#elif defined(SWI_GELU)  // (Spark-X, Hparams::gelu_erf)
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = gelu_erf(gv[i]) * uv[i];
#else
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = silu(gv[i]) * uv[i];
#endif
    }
  }
  quant_store16(v, s, m, M, F, aq, asc, absum, act32);
}
// ---- swq end

// y = rmsnorm(x[row_off + m]) * w, quantized for the next GEMM. Optionally also stores y as f32.
// Work-group: 256 items per row; grid (256, M), or (256 * G, T) for a 1-8 token pass: each of the G work-groups
// sums the whole row's squares the same way (bit-identical r) and quantizes its share of the superblocks.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void rmsnorm_quant(__global const float* x, int row_off, __global const float* w, int K, int M, int M_valid,
                            float eps, __global char* aq, __global float* asc, __global ushort* absum,
                            __global float* hout, int write_h, int act32
#ifdef OUTCH
                            , __global float* kept
#endif
) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  __global const float* xr = x + (size_t)(m + row_off) * K;
  float ss = 0.0f;
#ifdef NQ_K
  // (-DNQ_K=<K>, a pass of 1-8 rows, a work-group of 256: the row's reads all sent before the first is used, the same
  //  sum in the same order)
  float xs[NQ_K / 256];
#pragma unroll
  for (int j = 0; j < NQ_K / 256; ++j) xs[j] = xr[get_local_id(0) + j * 256];
#pragma unroll
  for (int j = 0; j < NQ_K / 256; ++j) ss += xs[j] * xs[j];
#else
  if (valid)
    for (int i = get_local_id(0); i < K; i += get_local_size(0)) ss += xr[i] * xr[i];
#endif
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
  const int lane = get_sub_group_local_id();
  // (superblocks over every sub-group of the grid: grid (256, M) is one work-group per row as before; a 1-8 token
  //  pass may launch several along dim 0 (zero/engine.h wide_rows), the same arithmetic per superblock)
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
    if (valid) {  // (one vector load per lane and array, the row flag tested once; the same arithmetic)
      const float16 xa = vload16(0, xr + base), wa = vload16(0, w + base);
      const float xv[16] = {xa.s0, xa.s1, xa.s2, xa.s3, xa.s4, xa.s5, xa.s6, xa.s7,
                            xa.s8, xa.s9, xa.sa, xa.sb, xa.sc, xa.sd, xa.se, xa.sf};
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7,
                            wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = xv[i] * r * wv[i];
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    if (write_h)
#pragma unroll
      for (int i = 0; i < 16; ++i) hout[(size_t)m * K + base + i] = v[i];
#ifdef OUTCH  // (zero/engine_outch.h: the outlier channel's value kept apart, the row rounded without it)
    if (base == OUTCH / 16 * 16) {
      kept[m] = v[OUTCH % 16];
      v[OUTCH % 16] = 0.0f;
    }
#endif
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}

// -DSTREAM_W=n (stream_read, stream_write below): n streams, and the weights of a row's own, row m of rw (stride ldw):
// [read n | write n | mix n x n, from stream j to stream k at j * n + k] (DeepSeek-V4.1's, stream_mix_row below)
#ifdef STREAM_W
// sum_j w[j] x_j[i .. i + 15], and one value of it: the streams in order from zero
inline float16 stream_sum16(__global const float* xr, const float* w, int K, int i) {
  float16 y = 0.0f;
#pragma unroll
  for (int j = 0; j < STREAM_W; ++j) y += w[j] * vload16(0, xr + (size_t)j * K + i);
  return y;
}
inline float stream_sum1(__global const float* xr, const float* w, int K, int i) {
  float y = 0.0f;
#pragma unroll
  for (int j = 0; j < STREAM_W; ++j) y += w[j] * xr[(size_t)j * K + i];
  return y;
}
#define STREAM_MIX ((2 + STREAM_W) * STREAM_W)
// A row's weights (the layout above) from its products red [STREAM_MIX] with the row, times rs, the row's norm:
// read = sigmoid(m s0 + b) + 1e-6, write = 2 sigmoid(m s1 + b), mix = Sinkhorn of m s2 + b (each row's softmax + ep,
// a column step, then iters - 1 row and column steps); base [STREAM_MIX], scale [3]
inline void stream_mix_row(const float* red, float rs, __global const float* base, __global const float* scale,
                           float ep, int iters, float* o) {
  for (int j = 0; j < STREAM_W; ++j) {
    o[j] = 1.0f / (1.0f + exp(-(red[j] * rs * scale[0] + base[j]))) + 1e-6f;
    o[STREAM_W + j] = 2.0f / (1.0f + exp(-(red[STREAM_W + j] * rs * scale[1] + base[STREAM_W + j])));
  }
  float c[STREAM_W * STREAM_W];
  for (int j = 0; j < STREAM_W; ++j) {
    float mx = -INFINITY;
    for (int k = 0; k < STREAM_W; ++k) {
      const int q = 2 * STREAM_W + j * STREAM_W + k;
      c[j * STREAM_W + k] = red[q] * rs * scale[2] + base[q];
      mx = fmax(mx, c[j * STREAM_W + k]);
    }
    float z = 0.0f;
    for (int k = 0; k < STREAM_W; ++k) z += c[j * STREAM_W + k] = exp(c[j * STREAM_W + k] - mx);
    for (int k = 0; k < STREAM_W; ++k) c[j * STREAM_W + k] = c[j * STREAM_W + k] / z + ep;
  }
  for (int it = 0; it < iters; ++it) {
    if (it > 0)
      for (int j = 0; j < STREAM_W; ++j) {
        float s = 0.0f;
        for (int k = 0; k < STREAM_W; ++k) s += c[j * STREAM_W + k];
        for (int k = 0; k < STREAM_W; ++k) c[j * STREAM_W + k] /= s + ep;
      }
    for (int k = 0; k < STREAM_W; ++k) {
      float s = 0.0f;
      for (int j = 0; j < STREAM_W; ++j) s += c[j * STREAM_W + k];
      for (int j = 0; j < STREAM_W; ++j) c[j * STREAM_W + k] /= s + ep;
    }
  }
  for (int i = 0; i < STREAM_W * STREAM_W; ++i) o[2 * STREAM_W + i] = c[i];
}

// The same from the products alone (red [M][STREAM_MIX], the shared f32 strategy's): the row's norm summed here.
// grid (256, M), local (256, 1).
__kernel void stream_mix(__global const float* x, int XW, __global const float* red, __global const float* base,
                         __global const float* scale, float eps, float ep, int iters, __global float* rw) {
  const int m = get_group_id(1), l = get_local_id(0);
  __global const float* xr = x + (size_t)m * XW;
  float ss = 0.0f;
  for (int i = l; i < XW; i += 256) ss += xr[i] * xr[i];
  ss = work_group_reduce_add(ss);
  if (l != 0) return;
  float r[STREAM_MIX], o[STREAM_MIX];
  for (int j = 0; j < STREAM_MIX; ++j) r[j] = red[(size_t)m * STREAM_MIX + j];
  stream_mix_row(r, rsqrt(ss / XW + eps), base, scale, ep, iters, o);
  for (int j = 0; j < STREAM_MIX; ++j) rw[(size_t)m * STREAM_MIX + j] = o[j];
}
#endif

// ---- residual streams with small matrices (zero/engine_streams.h, Hparams::hc_lin): 3 streams of K values a row.
// stream_read: y = rmsnorm(rd.x s0 + rd.y s1 + rd.z s2) * w, f32 into hout and quantized for the next GEMM
// (-DSTREAM_F32:
// the f32 rows alone). Work-group and grid as rmsnorm_quant's
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void stream_read(__global const float* x, int row_off,
#ifdef STREAM_W
                          __global const float* rw, int ldw,
#else
                          float4 rd,
#endif
                          __global const float* w, int K, int M, int M_valid, float eps, __global float* hout,
                          __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
#ifdef STREAM_W
  __global const float* xr = x + (size_t)(m + row_off) * STREAM_W * K;
  float rd[STREAM_W];
#pragma unroll
  for (int j = 0; j < STREAM_W; ++j) rd[j] = valid ? rw[(size_t)(m + row_off) * ldw + j] : 0.0f;
#else
  __global const float* xr = x + (size_t)(m + row_off) * 3 * K;
#endif
  float ss = 0.0f;
  if (valid)
    for (int i = get_local_id(0); i < K; i += get_local_size(0)) {
#ifdef STREAM_W
      const float s = stream_sum1(xr, rd, K, i);
#else
      const float s = rd.x * xr[i] + rd.y * xr[K + i] + rd.z * xr[2 * K + i];
#endif
      ss += s * s;
    }
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
  const int lane = get_sub_group_local_id();
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float16 y = 0.0f;
#ifdef STREAM_W  // (the rows past the chunk's: zeros in hout too)
    if (valid) y = stream_sum16(xr, rd, K, base) * r * vload16(0, w + base);
    vstore16(y, 0, hout + (size_t)m * K + base);
#else
    if (valid) {
      y = rd.x * vload16(0, xr + base) + rd.y * vload16(0, xr + K + base) + rd.z * vload16(0, xr + 2 * K + base);
      y = y * r * vload16(0, w + base);
      vstore16(y, 0, hout + (size_t)m * K + base);
    }
#endif
#ifndef STREAM_F32
    const float v[16] = {y.s0, y.s1, y.s2, y.s3, y.s4, y.s5, y.s6, y.s7,
                         y.s8, y.s9, y.sa, y.sb, y.sc, y.sd, y.se, y.sf};
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
#endif
  }
}
// stream_write: s = mix s + write u for the 3 streams of row m; mw: mix [3][3], then write [3]. grid (K / 8, M)
#ifdef STREAM_W
// -DSTREAM_MIXP: row m's weights made here first, and stored in rw for the next read: from the products' partial sums,
// ns slices a row (part [M][ns][STREAM_MIX + 1], the last one the sum of squares; the slices in order). For a few rows:
// every work-item makes them
__kernel void stream_write(__global float* x, __global const float* u,
#ifdef STREAM_MIXP
                           __global float* rw, int ldw, int K, __global const float* part, int ns, int XW,
                           __global const float* base, __global const float* scale, float eps, float ep, int iters
#else
                           __global const float* rw, int ldw, int K
#endif
                           ) {
  const int i = get_global_id(0) * 8;
  const size_t m = get_global_id(1);
  __global float* s = x + m * STREAM_W * K + i;
#ifdef STREAM_MIXP
  float red[STREAM_MIX], mw[STREAM_MIX], ss = 0.0f;
#pragma unroll
  for (int j = 0; j < STREAM_MIX; ++j) red[j] = 0.0f;
  for (int sl = 0; sl < ns; ++sl) {
    __global const float* p = part + (m * ns + sl) * (STREAM_MIX + 1);
#pragma unroll
    for (int j = 0; j < STREAM_MIX; ++j) red[j] += p[j];
    ss += p[STREAM_MIX];
  }
  stream_mix_row(red, rsqrt(ss / XW + eps), base, scale, ep, iters, mw);
  if (i == 0)
    for (int j = 0; j < STREAM_MIX; ++j) rw[m * ldw + j] = mw[j];
  const float* w = mw + STREAM_W;
#else
  __global const float* w = rw + m * ldw + STREAM_W;
#endif
  const float8 r = vload8(0, u + m * K + i);
  float8 v[STREAM_W];
#pragma unroll
  for (int j = 0; j < STREAM_W; ++j) v[j] = vload8(0, s + (size_t)j * K);
#pragma unroll
  for (int k = 0; k < STREAM_W; ++k) {
    float8 a = w[k] * r;
#pragma unroll
    for (int j = 0; j < STREAM_W; ++j) a += w[STREAM_W + j * STREAM_W + k] * v[j];
    vstore8(a, 0, s + (size_t)k * K);
  }
}
#else
__kernel void stream_write(__global float* x, __global const float* u, float16 mw, int K) {
  const int i = get_global_id(0) * 8;
  const size_t m = get_global_id(1);
  __global float* s = x + m * 3 * K + i;
  const float8 a = vload8(0, s), b = vload8(0, s + K), c = vload8(0, s + 2 * K), r = vload8(0, u + m * K + i);
  vstore8(mw.s9 * r + mw.s0 * a + mw.s1 * b + mw.s2 * c, 0, s);
  vstore8(mw.sa * r + mw.s3 * a + mw.s4 * b + mw.s5 * c, 0, s + K);
  vstore8(mw.sb * r + mw.s6 * a + mw.s7 * b + mw.s8 * c, 0, s + 2 * K);
}
#endif

// x[m] += rmsnorm(t[m]) * w at eps: an attention's or FFN's output norm added to the residual stream
// (Hparams::post_norms, Muse Glimmer: at its own eps, 1e-8, not the pre-norms'; zero/engine_qwen.h block_out).
// t holds the output product, a split's sum whole there. Work-group: 256 items per row; grid (256, M).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void post_norm_add(__global float* x, __global const float* t, __global const float* w, int K, float eps) {
  const int m = get_group_id(1);
  __global const float* tr = t + (size_t)m * K;
  __global float* xr = x + (size_t)m * K;
  float ss = 0.0f;
  for (int i = get_local_id(0); i < K; i += get_local_size(0)) ss += tr[i] * tr[i];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
  for (int i = get_local_id(0); i < K; i += get_local_size(0)) xr[i] += tr[i] * r * w[i];
}
#ifdef PNA_K
// post_norm_add for a pass of 1-8 rows (-DPNA_K=<K>), its reads sent before the first is used: grid (256 * G, M), local
// (256, 1). Every work-group sums the whole row in post_norm_add's order (the same r) and adds its share of the row
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void post_norm_add_few(__global float* x, __global const float* t, __global const float* w, int K, float eps) {
  const int m = get_group_id(1), l = get_local_id(0), g = get_group_id(0), G = get_num_groups(0);
  __global const float* tr = t + (size_t)m * PNA_K;
  __global float* xr = x + (size_t)m * PNA_K;
  float ts[PNA_K / 256];
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j) ts[j] = tr[l + j * 256];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j) ss += ts[j] * ts[j];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j)
    if (j % G == g) xr[l + j * 256] += ts[j] * r * w[l + j * 256];
}
// post_norm_add and the rmsnorm_quant after it (weights w2, eps2) in one launch, a pass of 1-8 rows: one work-group of
// 256 a row, the new residual row kept in local memory for the quantization. The same sums in the same order
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void post_norm_add_quant(__global float* x, __global const float* t, __global const float* w, int K, float eps,
                                  __global const float* w2, float eps2, int M, __global char* aq, __global float* asc,
                                  __global ushort* absum, int act32) {
  const int m = get_group_id(1), l = get_local_id(0), lane = get_sub_group_local_id();
  __global const float* tr = t + (size_t)m * PNA_K;
  __global float* xr = x + (size_t)m * PNA_K;
  __local float row[PNA_K];
  float ts[PNA_K / 256], xs[PNA_K / 256], ws[PNA_K / 256];
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j) ts[j] = tr[l + j * 256];
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j) {
    xs[j] = xr[l + j * 256];
    ws[j] = w[l + j * 256];
  }
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j) ss += ts[j] * ts[j];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j) {
    xs[j] += ts[j] * r * ws[j];
    xr[l + j * 256] = xs[j];
    row[l + j * 256] = xs[j];
  }
  float s2 = 0.0f;
#pragma unroll
  for (int j = 0; j < PNA_K / 256; ++j) s2 += xs[j] * xs[j];
  barrier(CLK_LOCAL_MEM_FENCE);
  s2 = work_group_reduce_add(s2);
  const float r2 = rsqrt(s2 / K + eps2);
  for (int s = get_sub_group_id(); s < PNA_K / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    const float16 xa = vload16(0, row + base), wa = vload16(0, w2 + base);
    const float xv[16] = {xa.s0, xa.s1, xa.s2, xa.s3, xa.s4, xa.s5, xa.s6, xa.s7,
                          xa.s8, xa.s9, xa.sa, xa.sb, xa.sc, xa.sd, xa.se, xa.sf};
    const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7,
                          wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = xv[i] * r2 * wv[i];
    quant_store16(v, s, m, M, PNA_K, aq, asc, absum, act32);
  }
}
#endif
// (zero/engine_outch.h: a product's missing part, row m's kept value times the weight's column)
__kernel void outch_add(__global float* C, int ldc, int c_off, __global const float* col, __global const float* kept,
                        int N) {
  const int n = get_global_id(0), m = get_global_id(1);
  if (n < N) C[(size_t)m * ldc + c_off + n] += kept[m] * col[n];
}

#ifdef H8NORM
// ---- rmsnorm_quant and h8.cl's h8r_act in one kernel (B60 prefill plan 13.5, zero/engine_h8.h rmsnorm_h8r;
// -DH8NORM -DHB=<rotation block> -DH8N_K=<K>, built without -DH8F): rmsnorm_quant's body unchanged (the same
// work-group of 256, the same reduction for r, the same int8 rows, scales and sums), but the f32 values go to local
// memory instead of the H8F copy, and the H8R rotation of the row is made from them as h8r_act makes it from that copy:
// the same floats, the same transform, the same scale, so h8_aq_ / h8_asc_ are the same bit for bit. Saves the f32
// copy's write and read and one launch per GEMM input. K / HB rotation blocks, one sub-group each (at most 16).
// (its limits, which engine_h8.h rmsnorm_h8 also checks before launching: K / HB rotation blocks, one sub-group each,
//  in a work-group of 256 = 16 sub-groups, and red[16]; the row in local memory. A wider K fails here, at the build,
//  instead of leaving blocks unrotated: audit 2026-11-14 I2)
#if H8N_K / HB > 16 || H8N_K % HB
#error "rmsnorm_h8r: K / HB must be a whole number of at most 16 blocks"
#endif
#if H8N_K * 4 + 64 > 60 * 1024
#error "rmsnorm_h8r: the row does not fit in local memory"
#endif
// ---- h8r_act on a row in local memory (rowv: K = H8N_K values), into h8_aq_ / h8_asc_ as h8.cl h8r_act makes them
// from the f32 copy: the same floats, the same transform and scale. The kernels below that make a GEMM input's row
// call it after their own values (rmsnorm_h8r; gated_norm_h8r and ops_attn.cl attn_gate_h8r, ARC_H8_OUT). A
// work-group of 256 (16 sub-groups), red[16]
// -DH8N_FORM (ARC_H8N_FORM, 2026-12-02, for the drivers' spill counts): the same rotated words and scale in other
// code shapes. The fused forms with -DXW_PACKA_OUT spill 1.3-1.5 KB a thread in form 0 on Alchemist and the 140T
// under Linux 26.35 / 26.40 (#117) and 0 on the laptop's Windows driver; ocloc 26.40 builds form 2 with no spill on
// every family it targets, so since 2026-12-04 the engine takes form 2 for blocks of 1,024 on the kinds where form 0
// spills (8-lane sub-groups: Alchemist, the 140T, Xe-LPG; engine_h8.h h8n_form_defs), form 0 elsewhere:
//  0: the scale and the stores in one `if (mine)`, the rotated values held across it;
//  1: the scale by every sub-group, each store tested on its own (no branch around the stores);
//  2: the rotated values back into the row's own block in local memory (the sub-groups past the row read zeros, not
//     the last block, so a block has one reader), then read back one 4-value group a store: none held across the
//     barrier.
#ifndef H8N_FORM
#define H8N_FORM 0
#endif
#if H8N_FORM == 2
// (one packed word from 4 rotated values in local memory: rot_pack on the same floats)
inline uint h8n_word_l(__local const float* p, float iv) {
  float g4[4] = {p[0], p[1], p[2], p[3]};
  return rot_pack(g4, iv);
}
#endif
inline void h8n_rotate(__local float* rowv, __local float* red, int K, int m, __global uint* restrict aqh,
                       __global float* restrict asch) {
  const int lane = get_sub_group_local_id();
  // ---- h8r_act on the row in local memory: sub-group bk rotates block bk, lane l holds values 64 r + 4 l + b
  const int nblk = K / HB, bk = get_sub_group_id();
  const uint l = lane;
  // (the sub-groups past the row's blocks rotate its last block too and write nothing: no branch around the rotation,
  //  which with one spilled 1-2 KB on Xe-LPG, ocloc mtl 2026-11-17)
  const bool mine = bk < nblk;
  float hv[ROT_NV];
  {
    const int b0 = min(bk, nblk - 1) * HB;
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr)
#pragma unroll
      for (int b = 0; b < 4; ++b) {
#if H8N_FORM == 2
        const float x = mine ? rowv[b0 + 64 * rr + 4 * l + b] : 0.0f;
#else
        const float x = rowv[b0 + 64 * rr + 4 * l + b];
#endif
        hv[4 * rr + b] = rot_sign(x, 64 * rr + 4 * l + b);
      }
  }
  rot_block(hv);
  float amax = sub_group_reduce_max(rot_amax(hv));
  if (mine && l == 0) red[bk] = amax;
#if H8N_FORM == 2
  if (mine) {  // (the block's only reader is this sub-group, done above: its slots take the rotated values)
    __local float* wb = rowv + bk * HB + 4 * l;
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr)
#pragma unroll
      for (int b = 0; b < 4; ++b) wb[64 * rr + b] = hv[4 * rr + b];
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#if H8N_FORM != 0
  {
    amax = 0.0f;
    for (int i = 0; i < nblk; ++i) amax = fmax(amax, red[i]);
    if (bk == 0 && l == 0) asch[m] = rot_scale(amax);
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#if H8N_FORM == 2
    __local const float* rb = rowv + min(bk, nblk - 1) * HB + 4 * l;
#define H8N_WORD(rr) h8n_word_l(rb + 64 * (rr), iv)
#else
#define H8N_WORD(rr) rot_pack(hv + 4 * (rr), iv)
#endif
#ifdef XW_PACKA_OUT
#ifdef XW_WGLA
    __global uint* ar = aqh + ((size_t)(m / 8 / XW_WGLA) * (K / 64) + bk * (HB / 64)) * (128 * XW_WGLA) +
                        (size_t)(m / 8 % XW_WGLA) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) {
      const uint wd = H8N_WORD(rr);
      if (mine) ar[128 * XW_WGLA * rr] = wd;
    }
#else
    __global uint* ar = aqh + ((size_t)(m / 8) * (K / 64) + bk * (HB / 64)) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) {
      const uint wd = H8N_WORD(rr);
      if (mine) ar[128 * rr] = wd;
    }
#endif
#else
    __global uint* ar = aqh + (size_t)m * (K / 4) + bk * (HB / 4);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) {
      const uint wd = H8N_WORD(rr);
      if (mine) intel_sub_group_block_write(ar + rr * SG, wd);
    }
#endif
#undef H8N_WORD
  }
#else
  if (mine) {
    amax = 0.0f;
    for (int i = 0; i < nblk; ++i) amax = fmax(amax, red[i]);
    if (bk == 0 && l == 0) asch[m] = rot_scale(amax);
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#ifdef XW_PACKA_OUT
    // (gemm_xw8 -DXW_PACKA's order, as h8.cl h8r_act writes it: [M / 8][K / 64][2 halves][8 rows][8 words], 128 uints
    //  a 64-value chunk; lane l's word of chunk bk * HB / 64 + rr is word l % 8 of half l / 8)
#ifdef XW_WGLA
    // (-DXW_WGLA=U, ARC_GEMM_XW_WGL: the token groups in blocks of U, as h8.cl h8r_act writes them)
    __global uint* ar = aqh + ((size_t)(m / 8 / XW_WGLA) * (K / 64) + bk * (HB / 64)) * (128 * XW_WGLA) +
                        (size_t)(m / 8 % XW_WGLA) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * XW_WGLA * rr] = rot_pack(hv + 4 * rr, iv);
#else
    __global uint* ar = aqh + ((size_t)(m / 8) * (K / 64) + bk * (HB / 64)) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * rr] = rot_pack(hv + 4 * rr, iv);
#endif
#else
    __global uint* ar = aqh + (size_t)m * (K / 4) + bk * (HB / 4);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) intel_sub_group_block_write(ar + rr * SG, rot_pack(hv + 4 * rr, iv));
#endif
  }
#endif  // H8N_FORM
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void rmsnorm_h8r(__global const float* x, int row_off, __global const float* w, int K, int M, int M_valid,
                          float eps, __global char* aq, __global float* asc, __global ushort* absum,
                          __global float* hout, int write_h, int act32, __global uint* restrict aqh,
                          __global float* restrict asch) {
  __local float rowv[H8N_K];
  __local float red[16];
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  __global const float* xr = x + (size_t)(m + row_off) * K;
  float ss = 0.0f;
  if (valid)
    for (int i = get_local_id(0); i < K; i += get_local_size(0)) ss += xr[i] * xr[i];
  ss = work_group_reduce_add(ss);
  const float r = rsqrt(ss / K + eps);
  const int lane = get_sub_group_local_id();
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
    if (valid) {
      const float16 xa = vload16(0, xr + base), wa = vload16(0, w + base);
      const float xv[16] = {xa.s0, xa.s1, xa.s2, xa.s3, xa.s4, xa.s5, xa.s6, xa.s7,
                            xa.s8, xa.s9, xa.sa, xa.sb, xa.sc, xa.sd, xa.se, xa.sf};
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7,
                            wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = xv[i] * r * wv[i];
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    if (write_h)
#pragma unroll
      for (int i = 0; i < 16; ++i) hout[(size_t)m * K + base + i] = v[i];
#ifndef H8N_NOROWS  // (ARC_H8_ROWS=0: every product that reads this input takes the rotated rows)
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
#endif
#pragma unroll
    for (int i = 0; i < 16; ++i) rowv[base + i] = v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#if H8N_FORM != 0
  h8n_rotate(rowv, red, K, m, aqh, asch);  // (ARC_H8N_FORM: the shared rotation's other shapes)
#else
  // ---- h8r_act on the row in local memory: sub-group bk rotates block bk, lane l holds values 64 r + 4 l + b
  const int nblk = K / HB, bk = get_sub_group_id();
  const uint l = lane;
  // (the sub-groups past the row's blocks rotate its last block too and write nothing: no branch around the rotation,
  //  which with one spilled 1-2 KB on Xe-LPG, ocloc mtl 2026-11-17)
  const bool mine = bk < nblk;
  float hv[ROT_NV];
  {
    const int b0 = min(bk, nblk - 1) * HB;
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr)
#pragma unroll
      for (int b = 0; b < 4; ++b) hv[4 * rr + b] = rot_sign(rowv[b0 + 64 * rr + 4 * l + b], 64 * rr + 4 * l + b);
  }
  rot_block(hv);
  float amax = sub_group_reduce_max(rot_amax(hv));
  if (mine && l == 0) red[bk] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (mine) {
    amax = 0.0f;
    for (int i = 0; i < nblk; ++i) amax = fmax(amax, red[i]);
    if (bk == 0 && l == 0) asch[m] = rot_scale(amax);
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
#ifdef XW_PACKA_OUT
    // (gemm_xw8 -DXW_PACKA's order, as h8.cl h8r_act writes it: [M / 8][K / 64][2 halves][8 rows][8 words], 128 uints
    //  a 64-value chunk; lane l's word of chunk bk * HB / 64 + rr is word l % 8 of half l / 8)
#ifdef XW_WGLA
    // (-DXW_WGLA=U, ARC_GEMM_XW_WGL: the token groups in blocks of U, as h8.cl h8r_act writes them)
    __global uint* ar = aqh + ((size_t)(m / 8 / XW_WGLA) * (K / 64) + bk * (HB / 64)) * (128 * XW_WGLA) +
                        (size_t)(m / 8 % XW_WGLA) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * XW_WGLA * rr] = rot_pack(hv + 4 * rr, iv);
#else
    __global uint* ar = aqh + ((size_t)(m / 8) * (K / 64) + bk * (HB / 64)) * 128 + (l / 8) * 64 + (m % 8) * 8 + (l % 8);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) ar[128 * rr] = rot_pack(hv + 4 * rr, iv);
#endif
#else
    __global uint* ar = aqh + (size_t)m * (K / 4) + bk * (HB / 4);
#pragma unroll
    for (int rr = 0; rr < ROT_NV / 4; ++rr) intel_sub_group_block_write(ar + rr * SG, rot_pack(hv + 4 * rr, iv));
#endif
  }
#endif  // H8N_FORM
}
#endif  // H8NORM


// y = silu(gate) * up from gu[m] = [gate(F) | up(F)], quantized (K = F).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void swiglu_quant(__global const float* gu, int F, int M, int M_valid, __global char* aq,
                           __global float* asc, __global ushort* absum, int act32, int fused) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  // gu rows: [gate | up] (2F), or with `fused` the GEMM already wrote silu(gate) * up (F)
  __global const float* gr = gu + (size_t)m * (fused ? F : 2 * F);
  // superblocks over every sub-group along dim 0: grid (256, M) = one work-group per row; for a few rows the engine
  // launches (16 * F/256, M) with local (16, 1), one sub-group per superblock
  const int nsg = get_num_groups(0) * get_num_sub_groups();
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < F / 256; s += nsg)
    swiglu_sb(gr, F, s, m, M, valid, fused, aq, asc, absum, act32);
}

// swiglu_quant's fused form for G groups of rows in one launch: group g's rows gu [G][M][F] into the activation buffers
// of a product of their own, F M bytes, F M / 32 scales and F M / 16 sums further on for each group (scales per 32
// values). The same bytes as G launches. grid (256, M, G), local (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void quant_groups(__global const float* gu, int F, int M, int M_valid, __global char* aq,
                           __global float* asc, __global ushort* absum) {
  const int m = get_group_id(1);
  const size_t at = (size_t)get_group_id(2) * M * F;
  for (int s = get_sub_group_id(); s < F / 256; s += get_num_sub_groups())
    swiglu_sb(gu + at + (size_t)m * F, F, s, m, M, m < M_valid, 1, aq + at, asc + at / 32, absum + at / 16, 1);
}

// ---- Whisper (zero/whisper_engine.h): its LayerNorms and the GELU of its FFN together with the next GEMM's
// quantization, one launch instead of two or three (the values as zero/kernels/whisper.cl wh_bias_res /
// wh_layernorm / wh_bias_gelu compute them, quantized as swiglu_quant does; no f32 copy written in between)

// with_res: x[m] += y[m] + rb first (the residual after a projection; rows < M_valid); then the LayerNorm (eps 1e-5,
// g, b) of row m, quantized; rows >= M_valid quantize as zeros. grid (256, Mp), local (256, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void wh_ln_quant(__global float* x, __global const float* y, __global const half* rb, int with_res, int D,
                          int M, int M_valid, __global const half* g, __global const half* b, __global char* aq,
                          __global float* asc, __global ushort* absum, int act32) {
  const int m = get_group_id(1), l = get_local_id(0), lane = get_sub_group_local_id();
  const bool valid = m < M_valid;
  __global float* r = x + (size_t)m * D;
  __local float red[256];
  float mu = 0.0f, inv = 0.0f;
  if (valid) {  // (the work-group's own row: the branch is the same for all of it)
    if (with_res) {
      __global const float* yr = y + (size_t)m * D;
      for (int i = l; i < D; i += 256) r[i] += yr[i] + vload_half(i, rb);
      barrier(CLK_GLOBAL_MEM_FENCE);
    }
    float s = 0.0f;
    for (int i = l; i < D; i += 256) s += r[i];
    red[l] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) {
      if (l < k) red[l] += red[l + k];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    mu = red[0] / D;
    barrier(CLK_LOCAL_MEM_FENCE);
    float q = 0.0f;
    for (int i = l; i < D; i += 256) { const float d = r[i] - mu; q += d * d; }
    red[l] = q;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) {
      if (l < k) red[l] += red[l + k];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    inv = rsqrt(red[0] / D + 1e-5f);
  }
  for (int s = get_sub_group_id(); s < D / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = valid ? (r[base + i] - mu) * inv * vload_half(base + i, g) + vload_half(base + i, b) : 0.0f;
    quant_store16(v, s, m, M, D, aq, asc, absum, act32);
  }
}
// gelu(ff[m] + b) quantized (the FFN's hidden rows); rows >= M_valid as zeros. grid (256, Mp), local (256, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void wh_gelu_quant(__global const float* ff, int F, __global const half* b, int M, int M_valid,
                            __global char* aq, __global float* asc, __global ushort* absum, int act32) {
  const int m = get_group_id(1), lane = get_sub_group_local_id();
  const bool valid = m < M_valid;
  __global const float* fr = ff + (size_t)m * F;
  for (int s = get_sub_group_id(); s < F / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = valid ? gelu_erf(fr[base + i] + vload_half(base + i, b)) : 0.0f;
    quant_store16(v, s, m, M, F, aq, asc, absum, act32);
  }
}

// Causal depthwise conv (kernel 4) + SiLU over qkv channels, then L2-norm of each q/k head (128).
// q is additionally scaled by 1/sqrt(128) (the delta-net output scale). One sub-group per (128-channel
// group, CT consecutive tokens; CT = 1 measured fastest), with vector loads; groups [0, nqk) are q heads,
// [nqk, 2nqk) k heads, the rest v heads. grid (C/128*16, ceil(M/CT)).
#ifndef CT
#define CT 1
#endif
// -DCONV_UPD (one token, not a verification pass): conv_state_update fused in. With M_valid = 1 each lane already
// holds its channels' new history (h after the step), so it stores it: the same values, one launch fewer.
#ifdef CONV_UPD
#define CSTATE_T __global float*
#else
#define CSTATE_T __global const float*
#endif
// -DGDN_STEPS=R (NemoChonk, 3; Hparams::gdn_steps): R updates of the state a token, each with its own k, v and beta.
// The conv's rows are then [q (nk*128) | k of update 0 (nk*128), 1, .. | v of update 0 (nv*GDN_VD), 1, ..] and the
// gates' [alpha nv | beta of update 0 (nv), 1, ..]; -DGDN_VD=D: values of D dims a head (a state of D x 128). Unset:
// one update and 128 dims, Qwen's, the same code as before the options
#ifndef GDN_STEPS
#define GDN_STEPS 1
#endif
#ifndef GDN_VD
#define GDN_VD 128
#endif
#ifdef GDN_DMIN  // (the decay's exponent kept in [GDN_DMIN, 0]: Hparams::gdn_decay_min)
#define GDN_EXPO(x) clamp((x), (float)(GDN_DMIN), 0.0f)
#else
#define GDN_EXPO(x) (x)
#endif
// ---- gdn_conv_tok begin (the text up to "gdn_conv_tok end" is also put in front of decode.cl for the one-token GEMV
// whose epilogue runs the conv, -DGDN_CONV: zero/engine_setup.h kernel(); one copy of the arithmetic for both)
// One token of a 128-channel group for this lane's 8 channels (c0 = group * 128 + lane * 8; a sub-group of 16): the
// conv of the history h0, h1, h2 (oldest first) and x with the taps cwp, SiLU, then for a q / k group the l2-norm over
// the group (and q's scale). gdn_conv's loop body; the same products and sums in the same order.
inline float8 gdn_conv_tok(const float8 h0, const float8 h1, const float8 h2, const float8 x, __global const float* cwp,
                           const bool qk, const float qscale, const float eps) {
  float8 acc;
#define GDN_TAP(s, i)                                                     \
  {                                                                       \
    const float4 wi = vload4(i, cwp);                                     \
    acc.s = wi.x * h0.s + wi.y * h1.s + wi.z * h2.s + wi.w * x.s;         \
  }
  GDN_TAP(s0, 0); GDN_TAP(s1, 1); GDN_TAP(s2, 2); GDN_TAP(s3, 3);
  GDN_TAP(s4, 4); GDN_TAP(s5, 5); GDN_TAP(s6, 6); GDN_TAP(s7, 7);
#undef GDN_TAP
  float8 v = acc / (1.0f + exp(-acc));
  if (qk) {
    const float ss = sub_group_reduce_add(dot(v.lo, v.lo) + dot(v.hi, v.hi));
    v *= rsqrt(ss + eps) * qscale;
  }
  return v;
}
// One token's conv of group hg with the state's update, as gdn_conv -DCONV_UPD with M_valid = 1: qkv is the token's
// row (the GEMV's output, written by other work-groups of the same launch: read through volatile, after the caller's
// acquire), out its conv row, cstate the 3 history rows, which get the new history
inline void gdn_conv_head1(__global const float* qkv, __global float* cstate, __global const float* cw, const int C,
                           const int nqk, const float eps, __global float* out, const int hg, const int lane) {
  const int c0 = hg * 128 + lane * 8;
  __global const float* cwp = cw + (size_t)c0 * 4;
  const float8 h0 = vload8(0, cstate + c0), h1 = vload8(0, cstate + (size_t)C + c0), h2 = vload8(0, cstate + (size_t)2 * C + c0);
  __global volatile const float* xp = (__global volatile const float*)qkv + c0;
  const float8 x = (float8)(xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xp[7]);
  const bool qk = hg < 2 * nqk;
  const float qscale = hg < nqk ? rsqrt(128.0f) : 1.0f;
  vstore8(gdn_conv_tok(h0, h1, h2, x, cwp, qk, qscale, eps), 0, out + c0);
  vstore8(h1, 0, cstate + c0);
  vstore8(h2, 0, cstate + (size_t)C + c0);
  vstore8(x, 0, cstate + (size_t)2 * C + c0);
}
// ---- gdn_conv_tok end
#ifdef GDN_SLOTS  // (chat row sl's state among the kernel's arguments: s, S1 .. S7)
#define GDN_SLOT_STATE(s, sl) \
  if (sl) s = sl < 4 ? (sl == 1 ? S1 : sl == 2 ? S2 : S3) : sl < 6 ? (sl == 4 ? S4 : S5) : sl == 6 ? S6 : S7
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gdn_conv(__global const float* qkv, CSTATE_T cstate, __global const float* cw, int C,
                       int nqk, int M_valid, float eps, __global float* out
#ifdef GDN_SLOTS
                       , CSTATE_T S1, CSTATE_T S2, CSTATE_T S3, CSTATE_T S4, CSTATE_T S5, CSTATE_T S6, CSTATE_T S7
#endif
                       ) {
#ifdef GDN_SLOTS  // (a batched pass of one row a chat in one launch, dimension 1 the chat's row, as gdn_recur's below)
  const int m0 = 0, sl = get_group_id(1), hg = get_global_id(0) / SG, lane = get_sub_group_local_id();
  qkv += (size_t)sl * C;
  out += (size_t)sl * C;
  GDN_SLOT_STATE(cstate, sl);
#else
  const int m0 = get_global_id(1) * CT, hg = get_global_id(0) / SG, lane = get_sub_group_local_id();
#endif
  const int c0 = hg * 128 + lane * 8;
  if (m0 >= M_valid) return;
  // taps: cw [c][4], the 4 taps of channel c0 + i read where channel i's sum takes them (GDN_TAP below). (Before,
  //  two float16 loads and the four float8 tap vectors built from them were all live, and the kernel spilled 1,024
  //  bytes a thread, 1,600 with CONV_UPD, on the Core Ultra 5 125H (Xe-LPG, driver 32.0.101.9175), as the driver
  //  reports it; 1,728 / 1,536 on Alchemist and Arrow Lake (#117). The eight taps held as float4s still spilled 768:
  //  with 32-byte registers a float takes 2 of the 128 at 16 lanes, so the taps alone were 64. The same products and
  //  sums in the same order)
  __global const float* cwp = cw + (size_t)c0 * 4;
  float8 h[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const int tt = m0 - 3 + t;
    h[t] = tt >= 0 ? vload8(0, qkv + (size_t)tt * C + c0) : vload8(0, cstate + (size_t)(tt + 3) * C + c0);
  }
  const bool qk = hg < (1 + GDN_STEPS) * nqk;
  const float qscale = hg < nqk ? rsqrt(128.0f) : 1.0f;
  float8 xs[CT];
#pragma unroll
  for (int j = 0; j < CT; ++j) xs[j] = m0 + j < M_valid ? vload8(0, qkv + (size_t)(m0 + j) * C + c0) : (float8)0.0f;
#pragma unroll
  for (int j = 0; j < CT; ++j) {
    const int m = m0 + j;
    if (m >= M_valid) break;
    const float8 x = xs[j];
    vstore8(gdn_conv_tok(h[0], h[1], h[2], x, cwp, qk, qscale, eps), 0, out + (size_t)m * C + c0);
    h[0] = h[1];
    h[1] = h[2];
    h[2] = x;
  }
#ifdef CONV_UPD
  if (M_valid == 1) {
    vstore8(h[0], 0, cstate + c0);
    vstore8(h[1], 0, cstate + (size_t)C + c0);
    vstore8(h[2], 0, cstate + (size_t)2 * C + c0);
  }
#endif
}
#undef CSTATE_T

// Keeps the last 3 raw qkv rows as conv history. grid (C).
// (-DCONV_SAVE / -DCONV_SRC (ARC_GDN_SPEC_FUSE=1, 2026-12-17, opt-in, zero/engine_qwen.h): a verification pass's
//  update saves the 3 history rows before it in cpre as it writes the new ones, and verify_done's rebuild reads
//  them from there (the copy of conv_state back gone); only those 3 rows, the PLE / QSA state past them untouched)
#ifdef CONV_SAVE
#define CONV_PRE , __global float* cpre
#elif defined(CONV_SRC)
#define CONV_PRE , __global const float* cpre
#else
#define CONV_PRE
#endif
__kernel void conv_state_update(__global const float* qkv, __global float* cstate, int C, int M_valid CONV_PRE) {
  const int c = get_global_id(0);
  if (c >= C) return;
#ifdef CONV_SRC
  const float old[3] = {cpre[c], cpre[C + c], cpre[2 * C + c]};  // (the saved rows: cstate holds the pass's own)
#else
  const float old[3] = {cstate[c], cstate[C + c], cstate[2 * C + c]};
#endif
  float nw[3];
  for (int i = 0; i < 3; ++i) {
    const int t = M_valid - 3 + i;
    nw[i] = t >= 0 ? qkv[(size_t)t * C + c] : old[i + M_valid];
  }
#ifdef CONV_SAVE
  for (int i = 0; i < 3; ++i) cpre[(size_t)i * C + c] = old[i];
#endif
  for (int i = 0; i < 3; ++i) cstate[(size_t)i * C + c] = nw[i];
}
#undef CONV_PRE

// In place: ab[m] = [alpha | beta] (raw projections) -> [decay | beta] with
// decay = exp(softplus(alpha + dt_bias) * ssm_a), beta = sigmoid(beta). n = M_valid * (1 + GDN_STEPS) * nv.
__kernel void gdn_gates(__global float* ab, __global const float* dt_bias, __global const float* ssm_a, int nv, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const int c = i % ((1 + GDN_STEPS) * nv);
  const float x = ab[i];
  if (c < nv) {
    const float a = x + dt_bias[c];
    ab[i] = exp(GDN_EXPO((a > 20.0f ? a : log(1.0f + exp(a))) * ssm_a[c]));
  } else {
    ab[i] = 1.0f / (1.0f + exp(-x));
  }
}

// Gated delta rule, sequential over tokens. State S[h][j][i] (i = key dim) f32.
// v-head h uses k-head h % nk (ggml repeat semantics). SIMD8: each lane owns one full state column j (128
// floats in registers). q and k are block-read across the 8 lanes and used through constant-index lane
// broadcasts (free register regioning), so no reductions or redundant loads are needed. Next-token
// operands are prefetched one step ahead. Needs the 256-GRF build.
// x: conv output [M][C] = [q (nk*128) | k (nk*128) | v (nv*128)]; ab: [M][2*nv] = [decay | beta].
// grid: nv*128 work-items. The state is read from S and written to Sout (the same buffer: in place; a speculative
// verification pass writes elsewhere and keeps S for the replay of its accepted tokens).
// (-DNO_SG8, GPUs without 8-lane sub-groups (Xe2 / Xe3): 16 lanes, the same arithmetic in the same order; their
//  64-byte registers hold the 128-float column as Xe-LPG's 32-byte ones do at 8 lanes)
#ifdef NO_SG8
#define GW 16
#else
#define GW 8
#endif
#define BCW(x, i) intel_sub_group_shuffle((x), (i))
// -DFUSE_GATES (not a verification pass): gdn_gates fused in; ab holds the raw [alpha | beta] projections, loaded
// as before (one token ahead), and each work-item turns its head's two into [decay | beta] where a token uses them,
// with gdn_gates' expressions: the same values, one launch fewer.
#ifdef FUSE_GATES
#define GDN_DECAY(x) gdn_decay((x), dtb, ssa)
#define GDN_BETA(x) (1.0f / (1.0f + exp(-(x))))
inline float gdn_decay(float x, float b, float sa) {
  const float a = x + b;
  return exp(GDN_EXPO((a > 20.0f ? a : log(1.0f + exp(a))) * sa));
}
#else
#define GDN_DECAY(x) (x)
#define GDN_BETA(x) (x)
#endif
#ifdef GNORM_EPI  // (gated_norm_quant's GDN_GATE, defined further on)
#ifdef GATE_SIGMOID
#define GNE_GATE(z) (1.0f / (1.0f + exp(-(z))))
#else
#define GNE_GATE(z) silu(z)
#endif
#endif
__attribute__((intel_reqd_sub_group_size(GW)))
__kernel void gdn_recur(__global const float* x, int C, __global const float* ab, int nk, int nv,
                        __global const float* S, int M_valid, __global float* o, __global float* Sout
#ifdef FUSE_GATES
                        , __global const float* dt_bias, __global const float* ssm_a
#endif
#ifdef GNORM_EPI  // (gated_norm_quant's arguments after z: its w, eps, M, the int8 rows; the superblocks' counts)
                        , __global const float* gz, __global const float* gw, float geps, int gM, __global char* aq,
                        __global float* asc, __global ushort* absum, int act32, __global volatile int* gcnt
#endif
#ifdef GDN_SLOTS
                        , __global float* S1, __global float* S2, __global float* S3, __global float* S4,
                        __global float* S5, __global float* S6, __global float* S7
#endif
                        ) {
#ifdef GDN_SLOTS
  // (-DGDN_SLOTS, ARC_GDN_SLOTS: a batched pass of one row a chat in one launch, dimension 1 the chat's row: its rows
  //  of x, ab and o, its own state, in place. The same arithmetic: bit for bit a launch a chat. The row is the
  //  group's number, one value a sub-group: from the global id every lane kept its own addresses, which spilled 608
  //  bytes a thread. One token, so no next one is loaded)
  const int sl = get_group_id(1);
  M_valid = 1;
  x += (size_t)sl * C;
  ab += (size_t)sl * (1 + GDN_STEPS) * nv;
  o += (size_t)sl * nv * GDN_VD;
  GDN_SLOT_STATE(Sout, sl);
  S = Sout;
#endif
#ifdef GNORM_EPI
  __local int gn_last;
  __local float gn_t[3][16];
#endif
  const int col = get_global_id(0), lane = get_sub_group_local_id();
  const int h = col / GDN_VD, j = col % GDN_VD, kh = h % nk, jb = j - lane;
  // the first token's operands are requested before the state, so their latency hides under the state loads
  const int qo = kh * 128, ko = nk * 128 + kh * 128, vo = (1 + GDN_STEPS) * nk * 128 + h * GDN_VD + jb;
  uint8 kn0 = 0, kn1 = 0, qn0 = 0, qn1 = 0;
  uint vn = 0;
  float dn = 0.0f, bn = 0.0f;
  if (M_valid > 0) {
    kn0 = intel_sub_group_block_read8((__global const uint*)(x + ko));
    qn0 = intel_sub_group_block_read8((__global const uint*)(x + qo));
#if GW == 8
    kn1 = intel_sub_group_block_read8((__global const uint*)(x + ko + 64));
    qn1 = intel_sub_group_block_read8((__global const uint*)(x + qo + 64));
#endif
    vn = intel_sub_group_block_read((__global const uint*)(x + vo));
    dn = ab[h];
    bn = ab[nv + h];
  }
#ifdef FUSE_GATES
  const float dtb = dt_bias[h], ssa = ssm_a[h];
#endif
  float s[128];
  // 32 bytes per lane and message (vload16 = two d32x8 messages): all 16 state loads fit the 16 send tokens
  __global const float* sp = S + ((size_t)h * GDN_VD + j) * 128;
#pragma unroll
  for (int i = 0; i < 128; i += 16) {
    const float16 v16 = vload16(i / 16, sp);
    s[i] = v16.s0; s[i + 1] = v16.s1; s[i + 2] = v16.s2; s[i + 3] = v16.s3;
    s[i + 4] = v16.s4; s[i + 5] = v16.s5; s[i + 6] = v16.s6; s[i + 7] = v16.s7;
    s[i + 8] = v16.s8; s[i + 9] = v16.s9; s[i + 10] = v16.sa; s[i + 11] = v16.sb;
    s[i + 12] = v16.sc; s[i + 13] = v16.sd; s[i + 14] = v16.se; s[i + 15] = v16.sf;
  }
#if defined(GDN_PF) && GDN_PF > 1
  // -DGDN_PF=P (ARC_GDN_PF, 2026-11-15): the operands of P tokens in flight instead of 1. A B70 took as long as a
  // B60 in gdn_recur (292 / 289 ms of a 27B 4K prompt, issue #27) with 60 % more Xe-cores: each token's step waits
  // for its q / k / v loads (~1 us of global latency against ~0.2 us of arithmetic), so loads are issued P tokens
  // ahead into a ring of P slots (compile-time indices: the token loop unrolled by P). The arithmetic and its order
  // are the default path's, token by token: the results are the same bit for bit.
  uint8 rk0[GDN_PF], rk1[GDN_PF], rq0[GDN_PF], rq1[GDN_PF];
  uint rv[GDN_PF];
  float rd[GDN_PF], rb[GDN_PF];
  rk0[0] = kn0; rk1[0] = kn1; rq0[0] = qn0; rq1[0] = qn1; rv[0] = vn; rd[0] = dn; rb[0] = bn;  // (token 0, read above)
#pragma unroll
  for (int u = 1; u < GDN_PF; ++u) {
    rk0[u] = rk1[u] = rq0[u] = rq1[u] = 0; rv[u] = 0; rd[u] = rb[u] = 0.0f;
    if (u < M_valid) {
      __global const float* nrow = x + (size_t)u * C;
      rk0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko));
      rq0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo));
#if GW == 8
      rk1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko + 64));
      rq1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo + 64));
#endif
      rv[u] = intel_sub_group_block_read((__global const uint*)(nrow + vo));
      rd[u] = ab[(size_t)u * 2 * nv + h];
      rb[u] = ab[(size_t)u * 2 * nv + nv + h];
    }
  }
  for (int t0 = 0; t0 < M_valid; t0 += GDN_PF) {
#pragma unroll
    for (int u = 0; u < GDN_PF; ++u) {
      const int t = t0 + u;
      if (t >= M_valid) break;
      const uint8 c0 = rk0[u], c1 = rk1[u], d0 = rq0[u], d1 = rq1[u];
      const float v = as_float(rv[u]), decay = GDN_DECAY(rd[u]), beta = GDN_BETA(rb[u]);
      if (t + GDN_PF < M_valid) {  // (this slot's next token, P ahead, requested before this token's arithmetic)
        __global const float* nrow = x + (size_t)(t + GDN_PF) * C;
        rk0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko));
        rq0[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo));
#if GW == 8
        rk1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + ko + 64));
        rq1[u] = intel_sub_group_block_read8((__global const uint*)(nrow + qo + 64));
#endif
        rv[u] = intel_sub_group_block_read((__global const uint*)(nrow + vo));
        rd[u] = ab[(size_t)(t + GDN_PF) * 2 * nv + h];
        rb[u] = ab[(size_t)(t + GDN_PF) * 2 * nv + nv + h];
      }
      const float kr[16] = {as_float(c0.s0), as_float(c0.s1), as_float(c0.s2), as_float(c0.s3),
                            as_float(c0.s4), as_float(c0.s5), as_float(c0.s6), as_float(c0.s7),
                            as_float(c1.s0), as_float(c1.s1), as_float(c1.s2), as_float(c1.s3),
                            as_float(c1.s4), as_float(c1.s5), as_float(c1.s6), as_float(c1.s7)};
      const float qr[16] = {as_float(d0.s0), as_float(d0.s1), as_float(d0.s2), as_float(d0.s3),
                            as_float(d0.s4), as_float(d0.s5), as_float(d0.s6), as_float(d0.s7),
                            as_float(d1.s0), as_float(d1.s1), as_float(d1.s2), as_float(d1.s3),
                            as_float(d1.s4), as_float(d1.s5), as_float(d1.s6), as_float(d1.s7)};
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay;
        a0 = fma(s[i], BCW(kr[i / GW], i % GW), a0);
        a1 = fma(s[i + 1], BCW(kr[(i + 1) / GW], (i + 1) % GW), a1);
        a2 = fma(s[i + 2], BCW(kr[(i + 2) / GW], (i + 2) % GW), a2);
        a3 = fma(s[i + 3], BCW(kr[(i + 3) / GW], (i + 3) % GW), a3);
      }
      const float d = (v - ((a0 + a1) + (a2 + a3))) * beta;
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
        s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
        s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
        s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
        b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
        b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
        b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
        b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
      }
      intel_sub_group_block_write((__global uint*)(o + (size_t)t * nv * 128 + h * 128 + jb),
                                  as_uint((b0 + b1) + (b2 + b3)));
    }
  }
#elif defined(GDN_FUSE2)
  // -DGDN_FUSE2 (ARC_GDN_FUSE2=1, 2026-11-22, opt-in; the A770 plan's DeltaNet step): token t's second pass (the state
  // update and its q sums) and token t + 1's first pass (the decay and its k sums) in one sweep over the state, so 8
  // independent sum chains are in flight instead of 4 and the state is swept once a token instead of twice. Each
  // element gets the same operations in the same order, and each chain adds the same terms in the same order: bit for
  // bit the default. Token t + 2's operands are requested before the sweep that needs t + 1's (two tokens ahead).
#define GDN_KR(n0, n1)                                                                                              \
  {as_float(n0.s0), as_float(n0.s1), as_float(n0.s2), as_float(n0.s3), as_float(n0.s4), as_float(n0.s5),          \
   as_float(n0.s6), as_float(n0.s7), as_float(n1.s0), as_float(n1.s1), as_float(n1.s2), as_float(n1.s3),          \
   as_float(n1.s4), as_float(n1.s5), as_float(n1.s6), as_float(n1.s7)}
#define GDN_LOAD(tt, k0_, k1_, q0_, q1_, v_, d_, b_)                                                                \
  {                                                                                                                 \
    __global const float* nrow_ = x + (size_t)(tt) * C;                                                             \
    k0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + ko));                                          \
    q0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + qo));                                          \
    GDN_LOAD_HI(nrow_, k1_, q1_)                                                                                    \
    v_ = intel_sub_group_block_read((__global const uint*)(nrow_ + vo));                                            \
    d_ = ab[(size_t)(tt) * 2 * nv + h];                                                                             \
    b_ = ab[(size_t)(tt) * 2 * nv + nv + h];                                                                        \
  }
#define GDN_LOADK(tt, k0_, k1_, d_)                                                       \
  {                                                                                     \
    __global const float* nrow_ = x + (size_t)(tt) * C;                                 \
    k0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + ko));              \
    GDN_LOAD_K1(nrow_, k1_)                                                             \
    d_ = ab[(size_t)(tt) * 2 * nv + h];                                                 \
  }
#define GDN_LOADQ(tt, q0_, q1_, v_, b_)                                                   \
  {                                                                                     \
    __global const float* nrow_ = x + (size_t)(tt) * C;                                 \
    q0_ = intel_sub_group_block_read8((__global const uint*)(nrow_ + qo));              \
    GDN_LOAD_Q1(nrow_, q1_)                                                             \
    v_ = intel_sub_group_block_read((__global const uint*)(nrow_ + vo));                \
    b_ = ab[(size_t)(tt) * 2 * nv + nv + h];                                            \
  }
#if GW == 8
#define GDN_LOAD_K1(r_, k1_) k1_ = intel_sub_group_block_read8((__global const uint*)((r_) + ko + 64));
#define GDN_LOAD_Q1(r_, q1_) q1_ = intel_sub_group_block_read8((__global const uint*)((r_) + qo + 64));
#else
#define GDN_LOAD_K1(r_, k1_)
#define GDN_LOAD_Q1(r_, q1_)
#endif
#if GW == 8
#define GDN_LOAD_HI(r_, k1_, q1_)                                                    \
  k1_ = intel_sub_group_block_read8((__global const uint*)((r_) + ko + 64));         \
  q1_ = intel_sub_group_block_read8((__global const uint*)((r_) + qo + 64));
#else
#define GDN_LOAD_HI(r_, k1_, q1_)
#endif
  // (c*: token t's operands; kn* and dn: token t + 1's k and decay, needed by the sweep of token t, so requested a
  //  token earlier; q, v and beta one token ahead as the default's: dg2-g10 spilled with all of them two ahead)
  uint8 ck0 = kn0, ck1 = kn1, cq0 = qn0, cq1 = qn1;
  uint cv = vn;
  float cd = dn, cb = bn;
  if (1 < M_valid) GDN_LOADK(1, kn0, kn1, dn)
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (M_valid > 0) {  // (token 0's first pass, as the default's)
    const float kr[16] = GDN_KR(ck0, ck1);
    const float decay = GDN_DECAY(cd);
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay;
      a0 = fma(s[i], BCW(kr[i / GW], i % GW), a0);
      a1 = fma(s[i + 1], BCW(kr[(i + 1) / GW], (i + 1) % GW), a1);
      a2 = fma(s[i + 2], BCW(kr[(i + 2) / GW], (i + 2) % GW), a2);
      a3 = fma(s[i + 3], BCW(kr[(i + 3) / GW], (i + 3) % GW), a3);
    }
  }
  for (int t = 0; t < M_valid; ++t) {
    const float kr[16] = GDN_KR(ck0, ck1);
    const float qr[16] = GDN_KR(cq0, cq1);
    const float v = as_float(cv), beta = GDN_BETA(cb);
    const float d = (v - ((a0 + a1) + (a2 + a3))) * beta;
    // (requested now: token t + 1's q, v, beta, used by the next step; token t + 2's k and decay, by the next sweep)
    uint8 nq0 = 0, nq1 = 0, fk0 = 0, fk1 = 0;
    uint nv_ = 0;
    float nb = 0.0f, fd = 0.0f;
    if (t + 1 < M_valid) GDN_LOADQ(t + 1, nq0, nq1, nv_, nb)
    if (t + 2 < M_valid) GDN_LOADK(t + 2, fk0, fk1, fd)
#if defined(GDN_L1PF) && defined(cl_intel_subgroup_buffer_prefetch)
    if (t + 1 + GDN_L1PF < M_valid) {  // (as the default's, a token further: the loads above are two ahead)
      __global const float* prow = x + (size_t)(t + 1 + GDN_L1PF) * C;
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo));
#if GW == 8
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko + 64));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo + 64));
#endif
      intel_sub_group_block_prefetch_ui((__global const uint*)(prow + vo));
    }
#endif
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (t + 1 < M_valid) {
      // token t's update and q sums, then token t + 1's decay and k sums, element by element
      const float nk[16] = GDN_KR(kn0, kn1);
      const float ndecay = GDN_DECAY(dn);
      a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
        s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
        s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
        s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
        b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
        b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
        b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
        b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
        s[i] *= ndecay; s[i + 1] *= ndecay; s[i + 2] *= ndecay; s[i + 3] *= ndecay;
        a0 = fma(s[i], BCW(nk[i / GW], i % GW), a0);
        a1 = fma(s[i + 1], BCW(nk[(i + 1) / GW], (i + 1) % GW), a1);
        a2 = fma(s[i + 2], BCW(nk[(i + 2) / GW], (i + 2) % GW), a2);
        a3 = fma(s[i + 3], BCW(nk[(i + 3) / GW], (i + 3) % GW), a3);
      }
    } else {  // (the last token: its second pass alone)
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
        s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
        s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
        s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
        b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
        b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
        b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
        b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
      }
    }
    intel_sub_group_block_write((__global uint*)(o + (size_t)t * nv * 128 + h * 128 + jb),
                                as_uint((b0 + b1) + (b2 + b3)));
    ck0 = kn0, ck1 = kn1, cq0 = nq0, cq1 = nq1, cv = nv_, cd = dn, cb = nb;
    kn0 = fk0, kn1 = fk1, dn = fd;
  }
#undef GDN_KR
#undef GDN_LOAD
#undef GDN_LOAD_HI
#undef GDN_LOADK
#undef GDN_LOADQ
#undef GDN_LOAD_K1
#undef GDN_LOAD_Q1
#elif GDN_STEPS > 1
  // R updates a token: the state decayed once, before the first; update r with its own k, v and beta, S += beta (v -
  // S k) k^T; read once, after the last, with q. The next update's k, v and beta are requested before this one's
  // arithmetic, as the one-update loop requests the next token's; q with the token's first k
  const int nab = (1 + GDN_STEPS) * nv;
  for (int t = 0; t < M_valid; ++t) {
    const uint8 q0 = qn0, q1 = qn1;
    float decay = GDN_DECAY(dn);
#pragma unroll
    for (int r = 0; r < GDN_STEPS; ++r) {
      const float kr[16] = {as_float(kn0.s0), as_float(kn0.s1), as_float(kn0.s2), as_float(kn0.s3),
                            as_float(kn0.s4), as_float(kn0.s5), as_float(kn0.s6), as_float(kn0.s7),
                            as_float(kn1.s0), as_float(kn1.s1), as_float(kn1.s2), as_float(kn1.s3),
                            as_float(kn1.s4), as_float(kn1.s5), as_float(kn1.s6), as_float(kn1.s7)};
      const float v = as_float(vn), beta = GDN_BETA(bn);
      const int rn = r + 1 < GDN_STEPS ? r + 1 : 0, tn = r + 1 < GDN_STEPS ? t : t + 1;
      if (tn < M_valid) {
        __global const float* nrow = x + (size_t)tn * C;
        __global const float* nk_r = nrow + ko + rn * nk * 128;
        kn0 = intel_sub_group_block_read8((__global const uint*)nk_r);
#if GW == 8
        kn1 = intel_sub_group_block_read8((__global const uint*)(nk_r + 64));
#endif
        vn = intel_sub_group_block_read((__global const uint*)(nrow + vo + rn * nv * GDN_VD));
        bn = ab[(size_t)tn * nab + (1 + rn) * nv + h];
        if (rn == 0) {
          qn0 = intel_sub_group_block_read8((__global const uint*)(nrow + qo));
#if GW == 8
          qn1 = intel_sub_group_block_read8((__global const uint*)(nrow + qo + 64));
#endif
          dn = ab[(size_t)tn * nab + h];
        }
      }
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 128; i += 4) {
        if (r == 0) { s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay; }
        a0 = fma(s[i], BCW(kr[i / GW], i % GW), a0);
        a1 = fma(s[i + 1], BCW(kr[(i + 1) / GW], (i + 1) % GW), a1);
        a2 = fma(s[i + 2], BCW(kr[(i + 2) / GW], (i + 2) % GW), a2);
        a3 = fma(s[i + 3], BCW(kr[(i + 3) / GW], (i + 3) % GW), a3);
      }
      const float d = (v - ((a0 + a1) + (a2 + a3))) * beta;
#pragma unroll
      for (int i = 0; i < 128; ++i) s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
    }
    const float qr[16] = {as_float(q0.s0), as_float(q0.s1), as_float(q0.s2), as_float(q0.s3),
                          as_float(q0.s4), as_float(q0.s5), as_float(q0.s6), as_float(q0.s7),
                          as_float(q1.s0), as_float(q1.s1), as_float(q1.s2), as_float(q1.s3),
                          as_float(q1.s4), as_float(q1.s5), as_float(q1.s6), as_float(q1.s7)};
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
      b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
      b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
      b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
    }
    intel_sub_group_block_write((__global uint*)(o + (size_t)t * nv * GDN_VD + h * GDN_VD + jb),
                                as_uint((b0 + b1) + (b2 + b3)));
  }
#else
  for (int t = 0; t < M_valid; ++t) {
    // (element i of q / k: register i / GW of lane i % GW, as the sub-group block reads lay them out)
    const float kr[16] = {as_float(kn0.s0), as_float(kn0.s1), as_float(kn0.s2), as_float(kn0.s3),
                          as_float(kn0.s4), as_float(kn0.s5), as_float(kn0.s6), as_float(kn0.s7),
                          as_float(kn1.s0), as_float(kn1.s1), as_float(kn1.s2), as_float(kn1.s3),
                          as_float(kn1.s4), as_float(kn1.s5), as_float(kn1.s6), as_float(kn1.s7)};
    const float qr[16] = {as_float(qn0.s0), as_float(qn0.s1), as_float(qn0.s2), as_float(qn0.s3),
                          as_float(qn0.s4), as_float(qn0.s5), as_float(qn0.s6), as_float(qn0.s7),
                          as_float(qn1.s0), as_float(qn1.s1), as_float(qn1.s2), as_float(qn1.s3),
                          as_float(qn1.s4), as_float(qn1.s5), as_float(qn1.s6), as_float(qn1.s7)};
    const float v = as_float(vn), decay = GDN_DECAY(dn), beta = GDN_BETA(bn);
    if (t + 1 < M_valid) {
      __global const float* nrow = x + (size_t)(t + 1) * C;
      kn0 = intel_sub_group_block_read8((__global const uint*)(nrow + ko));
      qn0 = intel_sub_group_block_read8((__global const uint*)(nrow + qo));
#if GW == 8
      kn1 = intel_sub_group_block_read8((__global const uint*)(nrow + ko + 64));
      qn1 = intel_sub_group_block_read8((__global const uint*)(nrow + qo + 64));
#endif
      vn = intel_sub_group_block_read((__global const uint*)(nrow + vo));
      dn = ab[(size_t)(t + 1) * 2 * nv + h];
      bn = ab[(size_t)(t + 1) * 2 * nv + nv + h];
    }
#if defined(GDN_L1PF) && defined(cl_intel_subgroup_buffer_prefetch)
    // -DGDN_L1PF=D (ARC_GDN_L1PF, 2026-11-15): token t+D's k / q / v rows prefetched into L1 (no registers, no
    // arithmetic: the results are the default's bit for bit), so the one-ahead loads above find them there instead of
    // waiting ~1 us for global memory (a B70's gdn_recur took as long as a B60's, issue #27). Only where the driver
    // has cl_intel_subgroup_buffer_prefetch (Battlemage: yes; Meteor Lake: no, the switch does nothing there).
    if (t + GDN_L1PF < M_valid) {
      __global const float* prow = x + (size_t)(t + GDN_L1PF) * C;
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo));
#if GW == 8
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + ko + 64));
      intel_sub_group_block_prefetch_ui8((__global const uint*)(prow + qo + 64));
#endif
      intel_sub_group_block_prefetch_ui((__global const uint*)(prow + vo));
    }
#endif
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      s[i] *= decay; s[i + 1] *= decay; s[i + 2] *= decay; s[i + 3] *= decay;
      a0 = fma(s[i], BCW(kr[i / GW], i % GW), a0);
      a1 = fma(s[i + 1], BCW(kr[(i + 1) / GW], (i + 1) % GW), a1);
      a2 = fma(s[i + 2], BCW(kr[(i + 2) / GW], (i + 2) % GW), a2);
      a3 = fma(s[i + 3], BCW(kr[(i + 3) / GW], (i + 3) % GW), a3);
    }
    const float d = (v - ((a0 + a1) + (a2 + a3))) * beta;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 128; i += 4) {
      s[i] = fma(BCW(kr[i / GW], i % GW), d, s[i]);
      s[i + 1] = fma(BCW(kr[(i + 1) / GW], (i + 1) % GW), d, s[i + 1]);
      s[i + 2] = fma(BCW(kr[(i + 2) / GW], (i + 2) % GW), d, s[i + 2]);
      s[i + 3] = fma(BCW(kr[(i + 3) / GW], (i + 3) % GW), d, s[i + 3]);
      b0 = fma(s[i], BCW(qr[i / GW], i % GW), b0);
      b1 = fma(s[i + 1], BCW(qr[(i + 1) / GW], (i + 1) % GW), b1);
      b2 = fma(s[i + 2], BCW(qr[(i + 2) / GW], (i + 2) % GW), b2);
      b3 = fma(s[i + 3], BCW(qr[(i + 3) / GW], (i + 3) % GW), b3);
    }
    intel_sub_group_block_write((__global uint*)(o + (size_t)t * nv * 128 + h * 128 + jb),
                                as_uint((b0 + b1) + (b2 + b3)));
  }
#endif  // GDN_PF
  __global float* so = Sout + ((size_t)h * GDN_VD + j) * 128;
#pragma unroll
  for (int i = 0; i < 128; i += 16)
    vstore16((float16)(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5], s[i + 6], s[i + 7], s[i + 8], s[i + 9],
                       s[i + 10], s[i + 11], s[i + 12], s[i + 13], s[i + 14], s[i + 15]), i / 16, so);
#ifdef GNORM_EPI
  // -DGNORM_EPI (ARC_GDN_NORM_EPI=1, one generated token, 2026-12-07; Phase 2 item 3 step 3, the gated norm in the
  // recurrence's epilogue): gated_norm_quant run here, one launch fewer a DeltaNet layer. The local size is 64 (the
  // host's), so 4 work-groups write a 256-value superblock of o; each counts in on gcnt[superblock] after its values
  // are written (a device-scope release before, an acquire after), and the last to
  // arrive runs the superblock's norm and quantization, then sets the count back to 0. No work-group waits for another.
  // Work-items 0-15 play gated_norm_quant's 16 lanes (lane L: values 16 L .. 16 L + 15) with its expressions in its
  // order; its shuffles become local memory (the xor butterfly sums each lane's own value first, as `ss += shuffle`;
  // the maxima are exact), so on 8- and 16-lane GPUs alike the int8 rows, scales and sums are meant to be its own bit
  // for bit. Row 0 only, as its wide-rows launch for one token (engine.h wide_rows: grid (256, T)); gM the rows'
  // stride. -DH8F: its f32 copy for H8 as well; -DQ2_AQ (two int8 passes, Qwen4's precise mode): the residual's pass
  // as well. Not H8's rows (gated_norm_h8r: the host's rule)
  {
    const int li = get_local_id(0), L = li & 15, sbk = get_group_id(0) * 64 / 256, K = nv * 128;
    // (every sub-group releases its own values to the device, then the barrier. Work-item 0's release alone, below,
    //  need not cover the other hardware threads' writes: on an A770 Inkling's merge of this form read parts not yet
    //  there and its text changed from run to run; #125, 2026-12-12)
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);  // (this work-group's o values written)
    if (li == 0) {
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
      gn_last = atomic_inc(&gcnt[sbk]) == 256 / 64 - 1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (gn_last) {
      atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
      const int base = sbk * 256 + 16 * L, d0 = (16 * L) & 127;
      float v[16];
      float ss = 0.0f;
      __global volatile const float* op = (__global volatile const float*)o + base;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = op[i];
        ss += v[i] * v[i];
      }
      if (li < 16) gn_t[0][L] = ss;
      barrier(CLK_LOCAL_MEM_FENCE);
      ss = gn_t[0][L] + gn_t[0][L ^ 1];
      if (li < 16) gn_t[1][L] = ss;
      barrier(CLK_LOCAL_MEM_FENCE);
      ss = gn_t[1][L] + gn_t[1][L ^ 2];
      if (li < 16) gn_t[2][L] = ss;
      barrier(CLK_LOCAL_MEM_FENCE);
      ss = gn_t[2][L] + gn_t[2][L ^ 4];
      const float r = rsqrt(ss / 128.0f + geps);
      const float16 wa = vload16(0, gw + d0), za = vload16(0, gz + base);
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7,
                            wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
      const float zv[16] = {za.s0, za.s1, za.s2, za.s3, za.s4, za.s5, za.s6, za.s7,
                            za.s8, za.s9, za.sa, za.sb, za.sc, za.sd, za.se, za.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = v[i] * r * wv[i] * GNE_GATE(zv[i]);
      // (quant_store16 for lane L, row 0)
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
      if (li < 16) gn_t[0][L] = amax;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (act32) {
        amax = fmax(amax, gn_t[0][L ^ 1]);
      } else {
        amax = gn_t[0][0];
        for (int l = 1; l < 16; ++l) amax = fmax(amax, gn_t[0][l]);
      }
      // (the residual in the same loop as the int8 values, as quant_store16)
#ifdef Q2_AQ
      float res[16];  // (two passes: what the int8 values miss)
      float rmax = 0.0f;
#endif
      if (li < 16) {
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        int sum = 0;
        uint pk[4] = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int q = convert_int_rte(v[i] * inv);
          sum += q;
          pk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
#ifdef Q2_AQ
          // (an fma: what -cl-mad-enable made of quant_store16's v - q * s inside gated_norm_quant on the 125H's
          //  driver, 32.0.101.9175; the same line written as quant_store16 compiled otherwise here. Another driver may
          //  contract it otherwise: the precise mode's check, ARC_GDN_NORM_EPI on against off, bit for bit)
          res[i] = fma(-(float)q, amax / 127.0f, v[i]);
#endif
        }
        vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(aq + (size_t)sbk * 256 + 16 * L));
#ifdef H8F  // (quant_store16's f32 copy for H8, H8F bytes further on)
        vstore16((float16)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]),
                 0, (__global float*)(aq + H8F) + (size_t)sbk * 256 + 16 * L);
#endif
        absum[((size_t)sbk * 16 + L) * gM] = (ushort)(short)sum;
        if (act32) {
          if ((L & 1) == 0) asc[((size_t)sbk * 8 + L / 2) * gM] = amax / 127.0f;
        } else if (L == 0) {
          asc[(size_t)sbk * gM] = amax / 127.0f;
        }
#ifdef Q2_AQ
#pragma unroll
        for (int i = 0; i < 16; ++i) rmax = fmax(rmax, fabs(res[i]));
        gn_t[1][L] = rmax;
#endif
        if (li == 0) gcnt[sbk] = 0;
      }
#ifdef Q2_AQ
      // the residual rounded the same way, Q2_AQ bytes / Q2_SC floats / Q2_AB shorts further on (its maxima as above)
      barrier(CLK_LOCAL_MEM_FENCE);
      if (li < 16) {
        if (act32) {
          rmax = fmax(rmax, gn_t[1][L ^ 1]);
        } else {
          rmax = gn_t[1][0];
          for (int l = 1; l < 16; ++l) rmax = fmax(rmax, gn_t[1][l]);
        }
        const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        int rsum = 0;
        uint rk[4] = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int q = convert_int_rte(res[i] * rinv);
          rsum += q;
          rk[i / 4] |= (uint)(q & 0xFF) << (8 * (i % 4));
        }
        vstore4((uint4)(rk[0], rk[1], rk[2], rk[3]), 0, (__global uint*)(aq + Q2_AQ + (size_t)sbk * 256 + 16 * L));
        absum[Q2_AB + ((size_t)sbk * 16 + L) * gM] = (ushort)(short)rsum;
        if (act32) {
          if ((L & 1) == 0) asc[Q2_SC + ((size_t)sbk * 8 + L / 2) * gM] = rmax / 127.0f;
        } else if (L == 0) {
          asc[Q2_SC + (size_t)sbk * gM] = rmax / 127.0f;
        }
      }
#endif
    }
  }
#endif
}
#undef GW
#undef GDN_DECAY
#undef GDN_BETA

// y = rmsnorm_head(o) * w * silu(z) per 128-dim head, quantized (K = nv*128). grid (256, M).
__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef GATE_SIGMOID  // (Qwen3.8 Flash Next: the DeltaNet output gate is a sigmoid)
#define GDN_GATE(z) (1.0f / (1.0f + exp(-(z))))
#else
#define GDN_GATE(z) silu(z)
#endif
__kernel void gated_norm_quant(__global const float* o, __global const float* z, __global const float* w, int K,
                               int M, int M_valid, float eps, __global char* aq, __global float* asc,
                               __global ushort* absum, int act32) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  // (superblocks over every sub-group of the grid: grid (256, M) is one work-group per row as before; a 1-8 token
  //  pass may launch several along dim 0 (zero/engine.h wide_rows), the same arithmetic per superblock)
  for (int s = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); s < K / 256;
       s += get_num_groups(0) * get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane, d0 = (16 * lane) & 127;
    float v[16];
    if (valid) {  // (the row flag tested once, vector loads; the same arithmetic. `valid` is the work-group's)
      const float16 oa = vload16(0, o + (size_t)m * K + base);
      const float ov[16] = {oa.s0, oa.s1, oa.s2, oa.s3, oa.s4, oa.s5, oa.s6, oa.s7,
                            oa.s8, oa.s9, oa.sa, oa.sb, oa.sc, oa.sd, oa.se, oa.sf};
      float ss = 0.0f;
#ifdef GNORM_GATE_FIRST
      // (-DGNORM_GATE_FIRST, NemoChonk, Hparams::gate_first: the gate before the norm, GDN_VD-dim heads, w over the
      //  whole row: y = rmsnorm_head(o * gate(z)) * w)
      const float16 za = vload16(0, z + (size_t)m * K + base), wa = vload16(0, w + base);
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7,
                            wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
      const float zv[16] = {za.s0, za.s1, za.s2, za.s3, za.s4, za.s5, za.s6, za.s7,
                            za.s8, za.s9, za.sa, za.sb, za.sc, za.sd, za.se, za.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = ov[i] * GDN_GATE(zv[i]);
        ss += v[i] * v[i];
      }
#pragma unroll
      for (int x = 1; x < GDN_VD / 16; x *= 2) ss += intel_sub_group_shuffle_xor(ss, x);
      const float r = rsqrt(ss / (float)GDN_VD + eps);
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = v[i] * r * wv[i];
    } else {
#else
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = ov[i];
        ss += v[i] * v[i];
      }
      ss += intel_sub_group_shuffle_xor(ss, 1);
      ss += intel_sub_group_shuffle_xor(ss, 2);
      ss += intel_sub_group_shuffle_xor(ss, 4);
      const float r = rsqrt(ss / 128.0f + eps);
      const float16 wa = vload16(0, w + d0), za = vload16(0, z + (size_t)m * K + base);
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7,
                            wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
      const float zv[16] = {za.s0, za.s1, za.s2, za.s3, za.s4, za.s5, za.s6, za.s7,
                            za.s8, za.s9, za.sa, za.sb, za.sc, za.sd, za.se, za.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = v[i] * r * wv[i] * GDN_GATE(zv[i]);
    } else {
#endif
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
  }
}
#ifdef H8NORM
// ---- gated_norm_quant and h8.cl's h8r_act in one kernel (ARC_H8_OUT, on by default on the GPUs with XMX;
// zero/engine_h8.h h8_out_kernel; the A770 plan's H8 passes): gated_norm_quant's values and int8 rows unchanged,
// the f32 values to local memory instead of the H8F copy, then the row rotated there (h8n_rotate), as rmsnorm_h8r does
// for the norm: h8_aq_ / h8_asc_ bit for bit h8r_act's from that copy, without the copy's write and read and h8_act's
// launch. grid (W, M), local (W, 1), W = 16 x K / HB: a sub-group a rotation block
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gated_norm_h8r(__global const float* o, __global const float* z, __global const float* w, int K,
                             int M, int M_valid, float eps, __global char* aq, __global float* asc,
                             __global ushort* absum, int act32, __global uint* restrict aqh, __global float* restrict asch) {
  __local float rowv[H8N_K];
  __local float red[16];
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  const int lane = get_sub_group_local_id();
  for (int s = get_sub_group_id(); s < K / 256; s += get_num_sub_groups()) {
    const int base = s * 256 + 16 * lane, d0 = (16 * lane) & 127;
    float v[16];
    if (valid) {  // (gated_norm_quant's arithmetic, unchanged)
      const float16 oa = vload16(0, o + (size_t)m * K + base);
      const float ov[16] = {oa.s0, oa.s1, oa.s2, oa.s3, oa.s4, oa.s5, oa.s6, oa.s7,
                            oa.s8, oa.s9, oa.sa, oa.sb, oa.sc, oa.sd, oa.se, oa.sf};
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = ov[i];
        ss += v[i] * v[i];
      }
      ss += intel_sub_group_shuffle_xor(ss, 1);
      ss += intel_sub_group_shuffle_xor(ss, 2);
      ss += intel_sub_group_shuffle_xor(ss, 4);
      const float r = rsqrt(ss / 128.0f + eps);
      const float16 wa = vload16(0, w + d0), za = vload16(0, z + (size_t)m * K + base);
      const float wv[16] = {wa.s0, wa.s1, wa.s2, wa.s3, wa.s4, wa.s5, wa.s6, wa.s7,
                            wa.s8, wa.s9, wa.sa, wa.sb, wa.sc, wa.sd, wa.se, wa.sf};
      const float zv[16] = {za.s0, za.s1, za.s2, za.s3, za.s4, za.s5, za.s6, za.s7,
                            za.s8, za.s9, za.sa, za.sb, za.sc, za.sd, za.se, za.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = v[i] * r * wv[i] * GDN_GATE(zv[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
#ifndef H8N_NOROWS  // (ARC_H8_ROWS=0: every product that reads this input takes the rotated rows)
    quant_store16(v, s, m, M, K, aq, asc, absum, act32);
#endif
#pragma unroll
    for (int i = 0; i < 16; ++i) rowv[base + i] = v[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  h8n_rotate(rowv, red, K, m, aqh, asch);
}
#endif  // H8NORM

// A buffer's 32-bit words zeroed (zfill_w) or copied (wcopy_w), n of them from word offsets: the kernels that stand in
// for clEnqueueFillBuffer / clEnqueueCopyBuffer inside a step, which cut the immediate list and, for a fill, wait on
// the host (docs/design-step-waits.md step 1). The same words written: bit for bit. One work-item a word, launched
// with an explicit local size of 256 (Engine::zero_k / copy_k), bounds-checked, no local memory
__kernel void zfill_w(__global uint* b, ulong off, ulong n) {
  const ulong i = get_global_id(0);
  if (i < n) b[off + i] = 0u;
}
__kernel void wcopy_w(__global const uint* s, ulong so, __global uint* d, ulong doff, ulong n) {
  const ulong i = get_global_id(0);
  if (i < n) d[doff + i] = s[so + i];
}

// A generated token's logits compacted for the host's sampler (docs/design-step-waits.md step 5, Engine::
// compact_logits). Grid (G x 256, rows), an explicit local size of 256 (the local reductions are laid out for it).
// lg_max: group g of row r takes the max of its chunk [g chunk, (g+1) chunk) and whether it holds a NaN, into part;
// group 0 zeroes the row's count and histogram. lg_hist: R = the row's max from the parts; the logits within 64 of it
// counted in 256 buckets of a quarter, bucket (uint)((R - v) * 4). lg_compact: delta = the smallest bucket edge e / 4
// whose buckets below hold at least `need` logits, at most dmax (need 0: dmax); cut = R - delta; every logit >= cut
// appended as (token, bits) at a slot from the row's counter (any order: the host sorts), slots slot-major so that the
// first n of every row are one read; past cap only counted (the host then reads the row); and the logits of the
// n_extra tokens in extra gathered. The host checks its sampler's conditions against the cut it reads, so the cut's
// choice decides only how often the compacted row is enough, never a token. With use_mask, the tokens whose bit is
// set in mask (the ones the sampler may change: their raw logits are gathered) count neither in R nor in the
// histogram, so a penalty on the most likely token doesn't move the cut; they are still appended when >= cut.
// out: [rows][4] count, cut, NaN, R; [rows][n_extra]; the pairs. hist: [rows][256].
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lg_max(__global const float* lg, uint V, uint ld, uint chunk, __global uint* part, __global uint* out,
            __global uint* hist, __global const uint* mask, uint use_mask) {
  const uint g = get_group_id(0), G = get_num_groups(0), r = get_group_id(1), l = get_local_id(0);
  __local float m[256];
  __local uint nn[256];
  const uint lo = g * chunk, hi = min(lo + chunk, V);
  float mx = -INFINITY;
  uint nan = 0;
  for (uint i = lo + l; i < hi; i += 256) {
    const float v = lg[(ulong)r * ld + i];
    nan |= (as_uint(v) & 0x7fffffffu) > 0x7f800000u ? 1u : 0u;
    const uint p = use_mask ? (mask[i >> 5] >> (i & 31)) & 1u : 0u;  // (a token the sampler may change: not in R)
    mx = !p && v > mx ? v : mx;
  }
  m[l] = mx;
  nn[l] = nan;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = 128; s > 0; s >>= 1) {
    if (l < s) {
      m[l] = m[l + s] > m[l] ? m[l + s] : m[l];
      nn[l] |= nn[l + s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) {
    part[((ulong)r * G + g) * 2] = as_uint(m[0]);
    part[((ulong)r * G + g) * 2 + 1] = nn[0];
    if (g == 0) out[(ulong)r * 4] = 0u;
  }
  if (g == 0) hist[(ulong)r * 256 + l] = 0u;
}
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lg_hist(__global const float* lg, uint V, uint ld, uint chunk, __global const uint* part, __global uint* hist,
             __global const uint* mask, uint use_mask) {
  const uint g = get_group_id(0), G = get_num_groups(0), r = get_group_id(1), l = get_local_id(0);
  __local uint lh[256];
  __local float R_s;
  lh[l] = 0u;
  if (l == 0) {
    float R = -INFINITY;
    for (uint j = 0; j < G; ++j) {
      const float v = as_float(part[((ulong)r * G + j) * 2]);
      R = v > R ? v : R;
    }
    R_s = R;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float R = R_s;
  const uint lo = g * chunk, hi = min(lo + chunk, V);
  for (uint i = lo + l; i < hi; i += 256) {
    const float d = (R - lg[(ulong)r * ld + i]) * 4.0f;  // (NaN, an infinite R or logit: not < 256, not counted)
    const uint p = use_mask ? (mask[i >> 5] >> (i & 31)) & 1u : 0u;
    if (!p && d < 256.0f) atomic_inc(&lh[(uint)d]);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lh[l]) atomic_add(&hist[(ulong)r * 256 + l], lh[l]);
}
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void lg_compact(__global const float* lg, uint V, uint ld, uint chunk, __global const uint* part,
                __global const uint* hist, uint need, float dmax, __global const int* extra, uint n_extra,
                __global uint* out, uint rows, uint cap) {
  const uint g = get_group_id(0), G = get_num_groups(0), r = get_group_id(1), l = get_local_id(0);
  __local float R_s, d_s;
  __local uint nan_s;
  if (l == 0) {
    float R = -INFINITY;
    uint nan = 0;
    for (uint j = 0; j < G; ++j) {
      const float v = as_float(part[((ulong)r * G + j) * 2]);
      R = v > R ? v : R;
      nan |= part[((ulong)r * G + j) * 2 + 1];
    }
    float delta = dmax;
    if (need) {
      uint cum = 0;
      for (uint b = 0; b < 256; ++b) {
        cum += hist[(ulong)r * 256 + b];
        if (cum >= need) {
          delta = min(dmax, (float)(b + 1) * 0.25f);
          break;
        }
      }
    }
    R_s = R;
    d_s = delta;
    nan_s = nan;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float R = R_s, cut = R - d_s;
  if (g == 0 && l == 0) {
    out[(ulong)r * 4 + 1] = as_uint(cut);
    out[(ulong)r * 4 + 2] = nan_s;
    out[(ulong)r * 4 + 3] = as_uint(R);
  }
  const ulong P0 = (ulong)rows * 4 + (ulong)rows * n_extra;
  const uint lo = g * chunk, hi = min(lo + chunk, V);
  for (uint i = lo + l; i < hi; i += 256) {
    const float v = lg[(ulong)r * ld + i];
    if (v >= cut) {
      const uint s = atomic_inc(&out[(ulong)r * 4]);
      if (s < cap) {
        out[P0 + ((ulong)s * rows + r) * 2] = i;
        out[P0 + ((ulong)s * rows + r) * 2 + 1] = as_uint(v);
      }
    }
  }
  for (uint e = g * 256 + l; e < n_extra; e += G * 256)
    out[(ulong)rows * 4 + (ulong)r * n_extra + e] = as_uint(lg[(ulong)r * ld + (uint)extra[e]]);
}


