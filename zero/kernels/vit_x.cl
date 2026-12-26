// The vision / audio encoders' f16 product on XMX (zero/gemm/strategies/f16.h, ARC_VIT_XMX): ops_vit.cl's vit_gemm_f16
// with its products as f16 DPAS, whose sums stay in f32 over the whole row. The weights are the file's f16 values as
// they are; the f32 input rows are rounded to f16 here, each row times a power of two that puts its largest value in
// [512, 1024): nothing overflows, and values down to 1 / 8,000,000 of it keep f16's 11 bits. Not bit-identical to
// vit_gemm_f16 (f32 inputs, one fma after another): KL-checked.
// -DVX_LANES=16 (the B-series, Xe2 / Xe3 iGPUs, the Max) or 8 (Alchemist, the 140T): the sub-group its DPAS takes.
// -DVX_PACKED (the engine's form): the attention's K and V lie as the DPAS reads them, so an operand is one block read;
// without it they are gathered from plain rows, with the same result (bench/pp_kit.cpp times both).
// -DVX_W2D=N (16 lanes, GPUs with 2D block reads; bench/pp_kit.cpp only): the product's weights [N][K] in
// one transposed read.
// -DTILE_EMU: the DPAS emulated with shuffles (gemm/tile.h.cl, put in front), for tests on GPUs without XMX.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef VX_LANES
#define VX_LANES 16
#endif
#ifndef VX_TM
#define VX_TM 32  // rows a sub-group: VX_TM / 8 accumulators
#endif
#define VX_NA (VX_TM / 8)

// 8 rows x 16 values (a) times the lanes' columns (b: 8 pairs of values) added to acc (gemm/tile.h.cl): lane l of a
// holds value l of each row (16 lanes), or values 2l and 2l + 1 (8 lanes)
#if VX_LANES == 16
typedef short8 vx_a;
#define vx_mad tile_f16_r8
#else
typedef int8 vx_a;
#define vx_mad tile_f16_sg8
#endif
// a DPAS's B operand in one read: 8 pairs of values for each of VX_LANES columns
#define VX_B(p) as_int8(intel_sub_group_block_read8((__global const uint*)(p)))

// Rows r0 .. of A [][lda] (K values each) as f16 into P, in blocks of 8 rows x 16 values (a DPAS operand is one block
// read), and each row's scale back to its size into rs. Rows from M_valid on are zeros. A sub-group a row.
// grid (16 x 8, rows / 8), local (16 x 8, 1): rows a multiple of 8
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void vit_pack_x(__global const float* A, int lda, int K, int M_valid, __global half* P, __global float* rs) {
  const int r = get_sub_group_id(), m = get_group_id(1) * 8 + r, lane = get_sub_group_local_id();
  __global const float* a = A + (size_t)m * lda;
  __global half* p = P + (size_t)get_group_id(1) * 8 * K + r * 16;
  const bool valid = m < M_valid;
  float mx = 0.0f;
  if (valid)
    for (int k = 0; k < K; k += 16)
      mx = fmax(mx, fabs(as_float(intel_sub_group_block_read((__global const uint*)(a + k)))));
  mx = sub_group_reduce_max(mx);
  // (a row of zeros, or one with an infinity or NaN: as it is)
  const int e = mx > 0.0f && isfinite(mx) ? 9 - ilogb(mx) : 0;
  const float up = ldexp(1.0f, clamp(e, -126, 126));
  if (lane == 0) rs[m] = 1.0f / up;
  for (int k = 0; k < K; k += 16) {
    const float v = valid ? as_float(intel_sub_group_block_read((__global const uint*)(a + k))) * up : 0.0f;
    intel_sub_group_block_write_us((__global ushort*)(p + (size_t)k * 8), as_ushort(convert_half_rte(v)));
  }
}

// C[m][c_off + n] (+)= sum_k A[m][k] * W[n][k] for rows m < M_valid, from vit_pack_x's P and rs. Lane = column; VX_TM
// rows a sub-group, the sub-groups of a work-group share the weight columns through L1. K a multiple of 16.
// grid (N, rows / VX_TM), local (a multiple of VX_LANES, WGY)
__attribute__((intel_reqd_sub_group_size(VX_LANES)))
__kernel void vit_gemm_x(__global const half* P, __global const float* rs, __global const half* W, int K,
                         __global float* C, int ldc, int c_off, int acc, int M_valid) {
  const int n = get_global_id(0), n0 = n - (int)get_sub_group_local_id(), t = get_global_id(1), m0 = t * VX_TM;
  float8 s[VX_NA];
#pragma unroll
  for (int i = 0; i < VX_NA; ++i) s[i] = (float8)(0.0f);
  __global const int* w = (__global const int*)(W + (size_t)n * K);
  __global const half* p = P + (size_t)m0 * K;
  for (int k = 0; k < K; k += 16) {
#ifdef VX_W2D
    uint wb[8];  // (rows n0 .. n0 + 15 of W, 8 pairs each: lane l holds row n0 + l's)
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c(W, K * 2, VX_W2D, K * 2, (int2)(k / 2, n0), wb);
    const int8 b = (int8)(wb[0], wb[1], wb[2], wb[3], wb[4], wb[5], wb[6], wb[7]);
#else
    const int8 b = vload8(0, w + k / 2);
#endif
#pragma unroll
    for (int i = 0; i < VX_NA; ++i) {
      __global const half* pi = p + (size_t)i * 8 * K + k * 8;
#if VX_LANES == 16
      const vx_a a = as_short8(intel_sub_group_block_read_us8((__global const ushort*)pi));
#else
      // (8 lanes: a row of 16 halves is 8 uints, lane l values 2l, 2l + 1)
      const vx_a a = as_int8(intel_sub_group_block_read8((__global const uint*)pi));
#endif
      s[i] = vx_mad(a, b, s[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < VX_NA; ++i) {
    const float v[8] = {s[i].s0, s[i].s1, s[i].s2, s[i].s3, s[i].s4, s[i].s5, s[i].s6, s[i].s7};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int m = m0 + 8 * i + r;
      if (m >= M_valid) break;
      __global uint* c = (__global uint*)(C + (size_t)m * ldc + c_off + n0);
      const float x = v[r] * rs[m];
      intel_sub_group_block_write(c, as_uint(acc ? as_float(intel_sub_group_block_read(c)) + x : x));
    }
  }
}

// ---- The encoders' attention on XMX (vit_attn_rows' result, ops_vit.cl; zero/gemm/strategies/f16.h vit_attention)
// 8 query rows of one head a sub-group, keys in spans of 16, all in f16 with f32 sums:
//   scores  S[8 rows][keys]  = Q[8][16 dims] . K[16 dims][keys]    the products exact: q and k are f16 already
//   P . V   O[8 rows][dims] += P[8][16 keys] . V[16 keys][dims]    P rounded to f16 (at most 1: 11 bits down to 2^-14)
// and one online softmax step a span. At 8 lanes a span's scores come in two halves, the even and the odd keys, so lane
// l holds keys 2l and 2l + 1 and P's operand needs no shuffle. Every row sees every key (no mask).
// -DHD: the head's dims, 64, 72, 96 or 128 (NemoChonk's). At 72 the last group of dims runs over the row's end: the
// buffers hold 64 bytes past the last row, and what lies past a row's dims is masked out of q.
// VX_PACKED: each whole span of 16 rows of k and v as vit_attn_pack left it, the rows after them plain.
// q, k, v [nh][Mp][HD]; out[m][h * HD + d]. grid (ceil(n / (8 NT)) * NT * VX_LANES, nh), local (NT * VX_LANES, 1)
#ifdef HD
#define VA_QG ((HD + 15) / 16)                    // 16-dim groups of q and k
#define VA_OG ((HD + VX_LANES - 1) / VX_LANES)    // groups of VX_LANES output dims
#define VA_SK (16 / VX_LANES)                     // keys a lane holds
#define VA_WIDE (HD > 72)                         // more dims than the registers hold of k and v at once
#define VA_BR(p) intel_sub_group_block_read_us((__global const ushort*)(p))
#if VX_LANES == 16
#define VA_MAX8 tile_rmax8
#define VA_SUM8 tile_rsum8
#else
inline float8 va_max8(float8 v) {
  return (float8)(sub_group_reduce_max(v.s0), sub_group_reduce_max(v.s1), sub_group_reduce_max(v.s2),
                  sub_group_reduce_max(v.s3), sub_group_reduce_max(v.s4), sub_group_reduce_max(v.s5),
                  sub_group_reduce_max(v.s6), sub_group_reduce_max(v.s7));
}
inline float8 va_sum8(float8 v) {
  return (float8)(sub_group_reduce_add(v.s0), sub_group_reduce_add(v.s1), sub_group_reduce_add(v.s2),
                  sub_group_reduce_add(v.s3), sub_group_reduce_add(v.s4), sub_group_reduce_add(v.s5),
                  sub_group_reduce_add(v.s6), sub_group_reduce_add(v.s7));
}
#define VA_MAX8 va_max8
#define VA_SUM8 va_sum8
#endif

// vit_attn_x's keys and values laid out for its DPAS, in place: a span's 16 rows take the same bytes after as before.
//   k  [16-dim group][VA_SK][8 pairs of dims][VX_LANES keys]; HD % 16 == 8: the last group has 4 pairs
//   v  [group of VX_LANES dims][8 pairs of keys][VX_LANES dims]; HD 72 at 16 lanes: the last group is 8 dims wide
// Whole spans only: the rows after the last one stay plain, since what follows them may be another window's (the audio
// encoder's windows of 104 rows lie one after another).
// grid (n / 16 * VX_LANES, nh), local (VX_LANES, 1)
__attribute__((intel_reqd_sub_group_size(VX_LANES)))
__kernel void vit_attn_pack(__global half* k, __global half* v, int Mp) {
  const int lane = get_sub_group_local_id(), j0 = 16 * (int)get_group_id(0);
  const size_t head = (size_t)get_group_id(1) * Mp * HD;
  __global half* ks = k + head + (size_t)j0 * HD;
  __global half* vs = v + head + (size_t)j0 * HD;
#if VA_WIDE  // (k first, then v: each read whole before it is written over)
  {
    uint8 x[VA_SK][VA_QG];
#pragma unroll
    for (int e = 0; e < VA_SK; ++e) {
      __global const uint* kr = (__global const uint*)(ks + (VA_SK * lane + e) * HD);
#pragma unroll
      for (int g = 0; g < VA_QG; ++g) x[e][g] = vload8(0, kr + 8 * g);
    }
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
#pragma unroll
    for (int e = 0; e < VA_SK; ++e)
#pragma unroll
      for (int g = 0; g < VA_QG; ++g)
        intel_sub_group_block_write8((__global uint*)(ks + 256 * g + 16 * VX_LANES * e), x[e][g]);
  }
  uint8 w[VA_OG];
#pragma unroll
  for (int i = 0; i < VA_OG; ++i) {
    uint y[8];
#pragma unroll
    for (int c = 0; c < 8; ++c)
      y[c] = (uint)VA_BR(vs + 2 * c * HD + VX_LANES * i) | (uint)VA_BR(vs + (2 * c + 1) * HD + VX_LANES * i) << 16;
    w[i] = vload8(0, y);
  }
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
#pragma unroll
  for (int i = 0; i < VA_OG; ++i) intel_sub_group_block_write8((__global uint*)(vs + 16 * VX_LANES * i), w[i]);
#else
  uint8 x[VA_SK][VA_QG];
#pragma unroll
  for (int e = 0; e < VA_SK; ++e) {
    __global const uint* kr = (__global const uint*)(ks + (VA_SK * lane + e) * HD);
#pragma unroll
    for (int g = 0; g < HD / 16; ++g) x[e][g] = vload8(0, kr + 8 * g);
#if HD % 16 == 8
    x[e][HD / 16] = (uint8)(vload4(0, kr + 8 * (HD / 16)), (uint4)(0));
#endif
  }
  uint w[VA_OG][8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    __global const half* a = vs + 2 * c * HD;
    __global const half* b = a + HD;
#pragma unroll
    for (int i = 0; i < HD / VX_LANES; ++i)
      w[i][c] = (uint)VA_BR(a + VX_LANES * i) | (uint)VA_BR(b + VX_LANES * i) << 16;
#if HD % VX_LANES != 0  // (72 dims at 16 lanes: the last 8 of two rows side by side)
    const int d = HD / VX_LANES * VX_LANES + (lane & 7);
    w[HD / VX_LANES][c] = (uint)as_ushort(a[d]) | (uint)as_ushort(b[d]) << 16;
#endif
  }
  // (every row is read before one is written over)
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
#pragma unroll
  for (int e = 0; e < VA_SK; ++e) {
#pragma unroll
    for (int g = 0; g < HD / 16; ++g)
      intel_sub_group_block_write8((__global uint*)(ks + 256 * g + 16 * VX_LANES * e), x[e][g]);
#if HD % 16 == 8
    intel_sub_group_block_write4((__global uint*)(ks + 256 * (HD / 16) + 8 * VX_LANES * e), x[e][HD / 16].lo);
#endif
  }
#pragma unroll
  for (int i = 0; i < HD / VX_LANES; ++i)
    intel_sub_group_block_write8((__global uint*)(vs + 16 * VX_LANES * i), vload8(0, w[i]));
#if HD % VX_LANES != 0
  // (a write of 16 lanes holds two pairs of keys, 8 dims each)
  uint h[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) h[c] = lane < 8 ? w[HD / VX_LANES][2 * c] : w[HD / VX_LANES][2 * c + 1];
  intel_sub_group_block_write4((__global uint*)(vs + 16 * (HD / VX_LANES * VX_LANES)), vload4(0, h));
#endif
#endif  // VA_WIDE
}

// The keys j0 .. j0 + 15 of vit_attn_x: their scores, the online softmax's step, and P . V added to the sums. packed:
// the span as vit_attn_pack left it; else its plain rows (keys from n on: the last row's values, whose P is 0)
inline void va_span(const bool packed, int j0, int n, int lane, const vx_a* qa, __global const half* kh,
                    __global const half* vh, float8* o, float8* mx, float8* l) {
  __global const half* ks = kh + (size_t)j0 * HD;
  __global const half* vs = vh + (size_t)j0 * HD;
  float8 s[VA_SK];
#pragma unroll
  for (int e = 0; e < VA_SK; ++e) {
    const int key = j0 + VA_SK * lane + e;
    __global const int* kr = (__global const int*)(kh + (size_t)min(key, n - 1) * HD);
    float8 x = (float8)(0.0f);
#pragma unroll
    for (int g = 0; g < HD / 16; ++g)
      x = vx_mad(qa[g], packed ? VX_B(ks + 256 * g + 16 * VX_LANES * e) : vload8(0, kr + 8 * g), x);
#if HD % 16 == 8
    const int4 b = packed ? as_int4(intel_sub_group_block_read4(
                                (__global const uint*)(ks + 256 * (HD / 16) + 8 * VX_LANES * e)))
                          : vload4(0, kr + 8 * (HD / 16));
    x = vx_mad(qa[HD / 16], (int8)(b, (int4)(0)), x);
#endif
    s[e] = key < n ? x : (float8)(-INFINITY);
  }
  // the softmax's step: the rows' running maxima, and what they grew by folded into the sums so far
#if VA_SK == 1
  const float8 mn = fmax(*mx, VA_MAX8(s[0]));
#else
  const float8 mn = fmax(*mx, VA_MAX8(fmax(s[0], s[1])));
#endif
  const float8 corr = native_exp(*mx - mn);  // (the first span: exp(-inf) = 0)
  *mx = mn;
  *l *= corr;
#if VA_SK == 1
  const float8 p = native_exp(s[0] - mn);
  *l += p;
  const vx_a pa = as_short8(convert_half8_rte(p));
#else
  const float8 p0 = native_exp(s[0] - mn), p1 = native_exp(s[1] - mn);
  *l += p0 + p1;
  const uint8 w0 = convert_uint8(as_ushort8(convert_half8_rte(p0)));
  const uint8 w1 = convert_uint8(as_ushort8(convert_half8_rte(p1)));
  const vx_a pa = as_int8(w0 | w1 << 16);
#endif
  // V's rows, two keys a word. Plain ones at 8 lanes: a row's first 64 dims in one read; at 16 the span's V rows would
  // not fit 128 registers, nor heads of 128 at 8, so they are read a group of dims at a time
#if VX_LANES == 8 && !VA_WIDE
  uint vw[VA_OG][8];
  if (!packed) {
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      __global const half* vr = vh + (size_t)min(j0 + c, n - 1) * HD;
      ushort w[VA_OG];
      vstore8(intel_sub_group_block_read_us8((__global const ushort*)vr), 0, w);
#pragma unroll
      for (int i = 8; i < VA_OG; ++i) w[i] = VA_BR(vr + 8 * i);
#pragma unroll
      for (int i = 0; i < VA_OG; ++i) vw[i][c / 2] = c & 1 ? vw[i][c / 2] | (uint)w[i] << 16 : (uint)w[i];
    }
  }
#endif
#pragma unroll
  for (int i = 0; i < VA_OG; ++i) {
    int8 b;
    if (packed && i < HD / VX_LANES) {
      b = VX_B(vs + 16 * VX_LANES * i);
    } else if (packed) {  // (8 dims: two pairs of keys a read, the second moved to the lanes that hold them)
      const uint4 y = intel_sub_group_block_read4((__global const uint*)(vs + 16 * VX_LANES * i));
      const uint4 z = intel_sub_group_shuffle(y, lane | 8);
      b = as_int8((uint8)(y.s0, z.s0, y.s1, z.s1, y.s2, z.s2, y.s3, z.s3));
    } else {
#if VX_LANES == 8 && !VA_WIDE
      b = as_int8(vload8(0, vw[i]));
#else
      uint w[8];
#pragma unroll
      for (int c = 0; c < 8; ++c)
        w[c] = (uint)VA_BR(vh + (size_t)min(j0 + 2 * c, n - 1) * HD + VX_LANES * i) |
               (uint)VA_BR(vh + (size_t)min(j0 + 2 * c + 1, n - 1) * HD + VX_LANES * i) << 16;
      b = as_int8(vload8(0, w));
#endif
    }
    o[i] = vx_mad(pa, b, o[i] * corr);
  }
}

__attribute__((intel_reqd_sub_group_size(VX_LANES)))
__kernel void vit_attn_x(__global const half* q, __global const half* k, __global const half* v, int n, int Mp, int nh,
                         __global float* out) {
  const int lane = get_sub_group_local_id(), h = get_group_id(1);
  const int m0 = 8 * (int)(get_global_id(0) / VX_LANES);
  if (m0 >= n) return;
  __global const half* qh = q + (size_t)h * Mp * HD;
  __global const half* kh = k + (size_t)h * Mp * HD;
  __global const half* vh = v + (size_t)h * Mp * HD;

  // q's rows as the scores' A operand (a row past n: the last one's values, never stored)
  vx_a qa[VA_QG];
#pragma unroll
  for (int g = 0; g < VA_QG; ++g) {
#if VX_LANES == 16
    short x[8];
    const bool in = 16 * g + lane < HD;
#else
    int x[8];
    const bool in = 16 * g + 2 * lane < HD;
#endif
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      __global const half* p = qh + (size_t)min(m0 + r, n - 1) * HD + 16 * g;
#if VX_LANES == 16
      const short w = as_short(VA_BR(p));
#else
      const int w = as_int(intel_sub_group_block_read((__global const uint*)p));
#endif
      x[r] = in ? w : 0;
    }
    qa[g] = (vx_a)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
  }

  float8 o[VA_OG], mx = (float8)(-INFINITY), l = (float8)(0.0f);
#pragma unroll
  for (int i = 0; i < VA_OG; ++i) o[i] = (float8)(0.0f);
  int j0 = 0;
#ifdef VX_PACKED
  for (; j0 + 16 <= n; j0 += 16) va_span(true, j0, n, lane, qa, kh, vh, o, &mx, &l);
#endif
  for (; j0 < n; j0 += 16) va_span(false, j0, n, lane, qa, kh, vh, o, &mx, &l);
  const float8 inv = 1.0f / VA_SUM8(l);
#pragma unroll
  for (int i = 0; i < VA_OG; ++i) {
    const float8 x = o[i] * inv;
    const float xr[8] = {x.s0, x.s1, x.s2, x.s3, x.s4, x.s5, x.s6, x.s7};
    const int d = VX_LANES * i + lane;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (m0 + r < n && d < HD) out[((size_t)(m0 + r) * nh + h) * HD + d] = xr[r];
  }
}
#endif  // HD
