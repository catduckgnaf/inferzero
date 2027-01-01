// Inkling 2 (inkling2 / inkling2_loop): the operations no other model has, as llama.cpp's graph computes them
// (src/models/inkling2.cpp; the f32 reference: tools/ref_inkling2.h). f32 throughout; the K / V cache in f16. Written
// for correctness first (docs/inkling2.md, I1.5): the speed work (I2 / I3) comes after the KL checks.
//
// Work-group sizes: every kernel here with local memory takes an explicit local size, INK_LS work-items (a power of
// two, at most 256; ink_attn: exactly INK_D), and every barrier is reached by all work-items in the same control flow
// (loop counts uniform across the group; AGENTS.md, docs/tuning.md section 14). The element-wise
// kernels (ink_ctrl_apply, ink_conv, ink_conv_state, ink_kv_store) take any size.

#ifndef INK_LS
#define INK_LS 256
#endif
#ifndef INK_D
#define INK_D 128  // (the head size: Inkling 2 Mini's 128)
#endif
#ifndef INK_MAXS
#define INK_MAXS 16  // (states a mix may hold: the blocks + the stream)
#endif
#ifndef INK_EXT
#define INK_EXT 1024  // (the longest relative-bias table: Inkling 2 Mini's window and extent, both 1024)
#endif

// sum of v over the work-group (every work-item gets it); red: INK_LS floats of local memory
inline float ink_wg_sum(float v, __local float* red) {
  const int l = get_local_id(0), n = get_local_size(0);
  red[l] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = n / 2; s > 0; s >>= 1) {
    if (l < s) red[l] += red[l + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float r = red[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}
// -DINK_E=E (GpuDefaults::ink_sums, ARC_INK_SUMS; E a multiple of 256): the norms and ink_mix_sums / ink_mix_out with
// few barriers, the same values bit for bit. ink_wg_sum's tree in work-groups of 256 in 16 sub-groups of 16: its first
// four levels add values 128, 64, 32 and 16 apart, the last four within the first 16. Shuffles do a level with no
// barrier; every lane takes part in each, lane 0 has the sum
#ifdef INK_E
inline float ink_tree16(float x) {
  const int lane = get_sub_group_local_id();
  x += intel_sub_group_shuffle(x, lane ^ 8);
  x += intel_sub_group_shuffle(x, lane ^ 4);
  x += intel_sub_group_shuffle(x, lane ^ 2);
  x += intel_sub_group_shuffle(x, lane ^ 1);
  return x;
}
inline float2 ink_tree16x2(float2 x) { return (float2)(ink_tree16(x.x), ink_tree16(x.y)); }
// (two barriers: the 256 values as a 16 x 16 square, a sub-group adds one column, then every sub-group the 16 column
//  sums. red: 256 values, part: 16 more (not red's: a slower sub-group still reads it). Row r's value of column c sits
//  at c ^ r, so the 16 reads of a column meet no two values of one memory bank)
#define INK_SUM_COLS(NAME, T, TREE)                                            \
  inline T NAME(T v, __local T* red, __local T* part) {                        \
    const int l = get_local_id(0), row = l >> 4, col = l & 15;                 \
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();        \
    red[row * 16 + (col ^ row)] = v;                                           \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    const T x = TREE(red[lane * 16 + (sg ^ lane)]);                            \
    if (lane == 0) part[sg] = x;                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                              \
    return TREE(part[lane]);                                                   \
  }
INK_SUM_COLS(ink_sum_cols, float, ink_tree16)
INK_SUM_COLS(ink_sum_cols2, float2, ink_tree16x2)
// (five barriers, but only the first sub-group shuffles: a single sum every work-item needs, faster there on an A770)
inline float ink_sum_first(float v, __local float* red) {
  const int l = get_local_id(0), lane = get_sub_group_local_id();
  red[l] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int s = 128; s > 16; s >>= 1) {
    if (l < s) red[l] += red[l + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (get_sub_group_id() == 0) {
    const float x = ink_tree16(red[lane] + red[lane + 16]);
    if (lane == 0) red[256] = x;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  return red[256];
}
// (a row's 16 values from p on, times r, and times w where given, ((x r) w): to y and to v, what the lane quantizes)
inline void ink_norm16(__global const float* p, __global const float* w, float r, __global float* y, float* v) {
  float16 a = vload16(0, p) * r;
  if (w) a = a * vload16(0, w);
  vstore16(a, 0, y);
  const float av[16] = {a.s0, a.s1, a.s2, a.s3, a.s4, a.s5, a.s6, a.s7, a.s8, a.s9, a.sa, a.sb, a.sc, a.sd, a.se, a.sf};
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = av[i];
}
#endif
inline float ink_wg_max(float v, __local float* red) {
  const int l = get_local_id(0), n = get_local_size(0);
  red[l] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = n / 2; s > 0; s >>= 1) {
    if (l < s) red[l] = fmax(red[l], red[l + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float r = red[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}
inline float ink_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// llama's mix (attention over depth), one work-group per token t: the states (nb blocks, block s at blocks + s bstride,
// then cur), each RMS-normed (eps 1e-6, no weight); per query j (q: nq rows of E) a softmax over the states of
// (normed state . q_j) / sqrt(E); out[t][j] = the softmax-weighted sum of the normed states. Rows of E per token.
// (I2 step 1, 2026-11-24: sep 1 writes query j's rows to outj ([T][E] each) instead of out's [T][nq][E]; sep 2 (nq 1)
//  writes the one query's rows to out, out1 and out2: what ink_take copied out after it. The same values)
__kernel void ink_mix(__global const float* blocks, int nb, long bstride, __global const float* cur,
                      __global const float* q, int nq, __global float* out, int E, __global float* out1,
                      __global float* out2, int sep) {
  __local float red[INK_LS];
  __local float rs[INK_MAXS];
  __local float sc[4 * INK_MAXS];
  const int t = get_group_id(0), l = get_local_id(0), n = get_local_size(0), S = nb + 1;
#define INK_STATE(s) ((s) < nb ? blocks + (s) * bstride + (size_t)t * E : cur + (size_t)t * E)
  for (int s = 0; s < S; ++s) {
    __global const float* x = INK_STATE(s);
    float ss = 0.0f;
    for (int i = l; i < E; i += n) ss += x[i] * x[i];
    ss = ink_wg_sum(ss, red);
    if (l == 0) rs[s] = rsqrt(ss / (float)E + 1e-6f);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv = rsqrt((float)E);
  for (int j = 0; j < nq; ++j)
    for (int s = 0; s < S; ++s) {
      __global const float* x = INK_STATE(s);
      float d = 0.0f;
      for (int i = l; i < E; i += n) d += x[i] * q[(size_t)j * E + i];
      d = ink_wg_sum(d, red);
      if (l == 0) sc[j * INK_MAXS + s] = d * rs[s] * inv;
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (l < nq) {  // (the softmax per query, by one work-item each)
    float mx = -INFINITY, z = 0.0f;
    for (int s = 0; s < S; ++s) mx = fmax(mx, sc[l * INK_MAXS + s]);
    for (int s = 0; s < S; ++s) z += sc[l * INK_MAXS + s] = exp(sc[l * INK_MAXS + s] - mx);
    for (int s = 0; s < S; ++s) sc[l * INK_MAXS + s] /= z;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = 0; j < nq; ++j)
    for (int i = l; i < E; i += n) {
      float acc = 0.0f;
      for (int s = 0; s < S; ++s) acc += sc[j * INK_MAXS + s] * rs[s] * INK_STATE(s)[i];
      if (sep == 0) {
        out[((size_t)t * nq + j) * E + i] = acc;
      } else {
        const size_t o = (size_t)t * E + i;
        if (sep == 2 || j == 0) out[o] = acc;
        if (sep == 2 || j == 1) out1[o] = acc;
        if (sep == 2 || j == 2) out2[o] = acc;
      }
    }
#undef INK_STATE
}

// ink_mix with its sums taken together (ARC_INK_MIX_BATCH, prompt chunks): ink_mix reduced its S + nq x S sums one
// after another, 10 barriers each. Here every work-item's parts of up to INK_MB sums go to local memory behind one
// barrier, and sub-group k adds up sum k: ink_wg_sum's tree, its first four levels over the 16 sub-groups' values
// of a lane, the last four across the lanes, so the same additions in the same order. Each state is read twice
// instead of nq x 2 + 1 times. A work-group of 256 work-items in 16 sub-groups of 16. The same values as ink_mix,
// bit for bit
#define INK_MB 15
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void ink_mix_batch(__global const float* blocks, int nb, long bstride, __global const float* cur,
                            __global const float* q, int nq, __global float* out, int E, __global float* out1,
                            __global float* out2, int sep) {
  __local float part[INK_MB * 256];
  __local float sum[5 * INK_MAXS];  // ([0] the squares, [1 + j] the products with query j, a state each)
  __local float rs[INK_MAXS];
  __local float sc[4 * INK_MAXS];
  const int t = get_group_id(0), l = get_local_id(0), n = 256, S = nb + 1;
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), me = sg * 16 + lane;
#define INK_STATE(s) ((s) < nb ? blocks + (s) * bstride + (size_t)t * E : cur + (size_t)t * E)
  const int nw = nq + 1, nsb = INK_MB / nw;  // (sums a state, states a batch)
  for (int s0 = 0; s0 < S; s0 += nsb) {
    const int sn = min(nsb, S - s0);
    for (int b = 0; b < sn; ++b) {
      __global const float* x = INK_STATE(s0 + b);
      float ss = 0.0f, d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int i = me; i < E; i += n) {
        const float xi = x[i];
        ss += xi * xi;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (j < nq) d[j] += xi * q[(size_t)j * E + i];
      }
      part[(b * nw) * 256 + me] = ss;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (j < nq) part[(b * nw + 1 + j) * 256 + me] = d[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < sn * nw) {
      __local const float* p = part + sg * 256 + lane;
      float a[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) a[k] = p[16 * k];
#pragma unroll
      for (int h = 8; h > 0; h >>= 1)
#pragma unroll
        for (int k = 0; k < h; ++k) a[k] += a[k + h];
      float v = a[0];
#pragma unroll
      for (int h = 8; h > 0; h >>= 1) v += intel_sub_group_shuffle(v, (lane + h) & 15);
      if (lane == 0) sum[(sg % nw) * INK_MAXS + s0 + sg / nw] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l < S) rs[l] = rsqrt(sum[l] / (float)E + 1e-6f);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv = rsqrt((float)E);
  if (l < nq) {  // (query l's scores and softmax, as ink_mix)
    float mx = -INFINITY, z = 0.0f;
    for (int s = 0; s < S; ++s) sc[l * INK_MAXS + s] = sum[(l + 1) * INK_MAXS + s] * rs[s] * inv;
    for (int s = 0; s < S; ++s) mx = fmax(mx, sc[l * INK_MAXS + s]);
    for (int s = 0; s < S; ++s) z += sc[l * INK_MAXS + s] = exp(sc[l * INK_MAXS + s] - mx);
    for (int s = 0; s < S; ++s) sc[l * INK_MAXS + s] /= z;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = me; i < E; i += n) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < S; ++s) {
      const float xi = INK_STATE(s)[i], r = rs[s];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (j < nq) acc[j] += sc[j * INK_MAXS + s] * r * xi;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j >= nq) break;
      if (sep == 0) {
        out[((size_t)t * nq + j) * E + i] = acc[j];
      } else {
        const size_t o = (size_t)t * E + i;
        if (sep == 2 || j == 0) out[o] = acc[j];
        if (sep == 2 || j == 1) out1[o] = acc[j];
        if (sep == 2 || j == 2) out2[o] = acc[j];
      }
    }
  }
#undef INK_STATE
}

// ink_mix in two launches, for a few rows (a decode step): ink_mix's one work-group a token did its S + nq x S sums one
// after another, on one of the GPU's cores. ink_mix_sums: one work-group a sum and token (grid R x T groups), each as
// ink_mix computed it (the same terms per work-item, the same ink_wg_sum tree): sums[t][r], r < S state r's squares,
// else query (r - S) / S against state (r - S) % S. ink_mix_out: the norms, scores and softmax from them as ink_mix
// (every work-group the same few values), then a work-item an element. The same values as ink_mix, bit for bit
// (2026-12-12: 15 % of an A770's Inkling token was ink_mix)
#ifdef INK_E
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void ink_mix_sums(__global const float* blocks, int nb, long bstride, __global const float* cur,
                           __global const float* q, int nq, int E, __global float* sums) {
  __local float red[INK_LS];
  __local float part[16];
  const int r = get_group_id(0), t = get_group_id(1), l = get_local_id(0), S = nb + 1, s = r % S;
  __global const float* x = s < nb ? blocks + s * bstride + (size_t)t * E : cur + (size_t)t * E;
  __global const float* y = r < S ? x : q + (size_t)(r / S - 1) * E;
  float v = 0.0f;
#pragma unroll
  for (int i = 0; i < INK_E; i += 256) v += x[i + l] * y[i + l];
  v = ink_sum_cols(v, red, part);
  if (l == 0) sums[(size_t)t * (S + nq * S) + r] = v;
}
// (every work-item takes the softmax itself, in private memory: no barrier)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink_mix_out(__global const float* blocks, int nb, long bstride, __global const float* cur, int nq,
                          __global float* out, int E, __global float* out1, __global float* out2, int sep,
                          __global const float* sums) {
  const int i = get_global_id(0), t = get_group_id(1), S = nb + 1;
  if (i >= E) return;
  __global const float* sm = sums + (size_t)t * (S + nq * S);
  const float inv = rsqrt((float)E);
  float rs[INK_MAXS], sc[INK_MAXS];
  for (int s = 0; s < S; ++s) rs[s] = rsqrt(sm[s] / (float)E + 1e-6f);
  for (int j = 0; j < nq; ++j) {
    float mx = -INFINITY, z = 0.0f, acc = 0.0f;
    for (int s = 0; s < S; ++s) mx = fmax(mx, sc[s] = sm[S + j * S + s] * rs[s] * inv);
    for (int s = 0; s < S; ++s) z += sc[s] = exp(sc[s] - mx);
    for (int s = 0; s < S; ++s)
      acc += sc[s] / z * rs[s] * (s < nb ? blocks + s * bstride + (size_t)t * E : cur + (size_t)t * E)[i];
    const size_t o = (size_t)t * E + i;
    if (sep == 0) {
      out[((size_t)t * nq + j) * E + i] = acc;
    } else {
      if (sep == 2 || j == 0) out[o] = acc;
      if (sep == 2 || j == 1) out1[o] = acc;
      if (sep == 2 || j == 2) out2[o] = acc;
    }
  }
}
#else
__kernel void ink_mix_sums(__global const float* blocks, int nb, long bstride, __global const float* cur,
                           __global const float* q, int nq, int E, __global float* sums) {
  __local float red[INK_LS];
  const int r = get_group_id(0), t = get_group_id(1), l = get_local_id(0), n = get_local_size(0), S = nb + 1;
  const int R = S + nq * S;
#define INK_STATE(s) ((s) < nb ? blocks + (s) * bstride + (size_t)t * E : cur + (size_t)t * E)
  float v = 0.0f;
  if (r < S) {
    __global const float* x = INK_STATE(r);
    for (int i = l; i < E; i += n) v += x[i] * x[i];
  } else {
    __global const float* x = INK_STATE((r - S) % S);
    for (int i = l; i < E; i += n) v += x[i] * q[(size_t)((r - S) / S) * E + i];
  }
  v = ink_wg_sum(v, red);
  if (l == 0) sums[(size_t)t * R + r] = v;
#undef INK_STATE
}
__kernel void ink_mix_out(__global const float* blocks, int nb, long bstride, __global const float* cur, int nq,
                          __global float* out, int E, __global float* out1, __global float* out2, int sep,
                          __global const float* sums) {
  __local float rs[INK_MAXS];
  __local float sc[4 * INK_MAXS];
  const int t = get_group_id(1), l = get_local_id(0), S = nb + 1, R = S + nq * S;
#define INK_STATE(s) ((s) < nb ? blocks + (s) * bstride + (size_t)t * E : cur + (size_t)t * E)
  __global const float* sm = sums + (size_t)t * R;
  if (l < S) rs[l] = rsqrt(sm[l] / (float)E + 1e-6f);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv = rsqrt((float)E);
  if (l < nq * S) sc[(l / S) * INK_MAXS + l % S] = sm[S + l] * rs[l % S] * inv;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (l < nq) {  // (the softmax per query, as ink_mix)
    float mx = -INFINITY, z = 0.0f;
    for (int s = 0; s < S; ++s) mx = fmax(mx, sc[l * INK_MAXS + s]);
    for (int s = 0; s < S; ++s) z += sc[l * INK_MAXS + s] = exp(sc[l * INK_MAXS + s] - mx);
    for (int s = 0; s < S; ++s) sc[l * INK_MAXS + s] /= z;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int i = get_global_id(0);
  if (i < E)
    for (int j = 0; j < nq; ++j) {
      float acc = 0.0f;
      for (int s = 0; s < S; ++s) acc += sc[j * INK_MAXS + s] * rs[s] * INK_STATE(s)[i];
      if (sep == 0) {
        out[((size_t)t * nq + j) * E + i] = acc;
      } else {
        const size_t o = (size_t)t * E + i;
        if (sep == 2 || j == 0) out[o] = acc;
        if (sep == 2 || j == 1) out1[o] = acc;
        if (sep == 2 || j == 2) out2[o] = acc;
      }
    }
#undef INK_STATE
}
#endif

// the controller's input, one work-group per token: g[t] = [rms(x[t]), rms(m[t])] (eps 1e-6, no weight), 2E values;
// x and m rows at xstride / mstride floats, m from element moff (one message of a [T][4][E] mix output: moff c E)
__kernel void ink_rms2(__global const float* x, int xstride, __global const float* m, int moff, int mstride, __global float* g,
                       int E) {
  __local float red[INK_LS];
  const int t = get_group_id(0), l = get_local_id(0), n = get_local_size(0);
  __global const float* a = x + (size_t)t * xstride;
  __global const float* b = m + moff + (size_t)t * mstride;
  float sa = 0.0f, sb = 0.0f;
  for (int i = l; i < E; i += n) { sa += a[i] * a[i]; sb += b[i] * b[i]; }
  const float ra = rsqrt(ink_wg_sum(sa, red) / (float)E + 1e-6f), rb = rsqrt(ink_wg_sum(sb, red) / (float)E + 1e-6f);
  __global float* o = g + (size_t)t * 2 * E;
  for (int i = l; i < E; i += n) { o[i] = a[i] * ra; o[E + i] = b[i] * rb; }
}

// (I2 step 1, 2026-11-24) ink_rms2, then ctrl_down's quantization of its 2E rows, in one launch: the row as ink_rms2
// writes it (work-groups of 256), then quantized from g as swiglu_quant does; pad rows (t >= M_valid) quantize as
// zeros. grid (256, Mp), local (256, 1); 2E a multiple of 256
// (the row t of ink_rms2_quant, shared with ink_rms2_quant3: the same code either way)
inline void ink_r2q_row(int t, __global const float* x, int xstride, __global const float* m, int moff, int mstride,
                        __global float* g, int E, int M, int M_valid, __global char* aq, __global float* asc,
                        __global ushort* absum, int act32, __local float* red) {
  const int l = get_local_id(0), n = get_local_size(0), lane = get_sub_group_local_id();
  const bool valid = t < M_valid;
  __global float* o = g + (size_t)t * 2 * E;
  __global const float* a = x + (size_t)t * xstride;
  __global const float* b = m + moff + (size_t)t * mstride;
#ifdef INK_E  // (both sums in one tree; each lane normalizes the 16 values it quantizes: nothing read back)
  float2 r = 0.0f;
  if (valid) {
    float2 ss = 0.0f;
#pragma unroll
    for (int i = 0; i < INK_E; i += 256) {
      const float av = a[i + l], bv = b[i + l];
      ss.x += av * av;
      ss.y += bv * bv;
    }
    ss = ink_sum_cols2(ss, (__local float2*)red, (__local float2*)red + 256);
    r.x = rsqrt(intel_sub_group_shuffle(ss.x, 0) / (float)E + 1e-6f);
    r.y = rsqrt(intel_sub_group_shuffle(ss.y, 0) / (float)E + 1e-6f);
  }
#else
  if (valid) {
    float sa = 0.0f, sb = 0.0f;
    for (int i = l; i < E; i += n) { sa += a[i] * a[i]; sb += b[i] * b[i]; }
    const float ra = rsqrt(ink_wg_sum(sa, red) / (float)E + 1e-6f), rb = rsqrt(ink_wg_sum(sb, red) / (float)E + 1e-6f);
    for (int i = l; i < E; i += n) { o[i] = a[i] * ra; o[E + i] = b[i] * rb; }
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
#endif
  for (int s = get_sub_group_id(); s < 2 * E / 256; s += get_num_sub_groups()) {
    float v[16];
    if (!valid) {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    } else {
#ifdef INK_E
      const int i = s * 256 + 16 * lane;
      ink_norm16(i < E ? a + i : b + (i - E), 0, i < E ? r.x : r.y, o + i, v);
#else
      const float16 q = vload16(0, o + s * 256 + 16 * lane);
      const float qv[16] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7, q.s8, q.s9, q.sa, q.sb, q.sc, q.sd, q.se, q.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = qv[i];
#endif
    }
    quant_store16(v, s, t, M, 2 * E, aq, asc, absum, act32);
  }
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_rms2_quant(__global const float* x, int xstride, __global const float* m, int moff, int mstride,
                             __global float* g, int E, int M, int M_valid, __global char* aq, __global float* asc,
                             __global ushort* absum, int act32) {
  __local float red[INK_LS * 2 + 32] __attribute__((aligned(8)));  // (a float2 a value: ink_sum_cols2)
  ink_r2q_row(get_group_id(1), x, xstride, m, moff, mstride, g, E, M, M_valid, aq, asc, absum, act32, red);
}
// (2026-12-14: the controllers of inputs 0, 1 and 2 (messages at 0, E, 2E) in one launch, grid (256, 3 M): work-groups
//  [c M, (c + 1) M) input c's rows into its own g / aq / asc / absum; each row as ink_rms2_quant's)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_rms2_quant3(__global const float* x0, __global const float* x1, __global const float* x2,
                              __global const float* m, int mstride, __global float* g0, __global float* g1,
                              __global float* g2, __global char* aq0, __global float* asc0, __global ushort* absum0,
                              __global char* aq1, __global float* asc1, __global ushort* absum1, __global char* aq2,
                              __global float* asc2, __global ushort* absum2, int xstride, int E, int M, int M_valid,
                              int act32) {
  __local float red[INK_LS * 2 + 32] __attribute__((aligned(8)));  // (a float2 a value: ink_sum_cols2)
  const int gi = get_group_id(1), c = gi / M, t = gi % M;
  if (c == 0) ink_r2q_row(t, x0, xstride, m, 0, mstride, g0, E, M, M_valid, aq0, asc0, absum0, act32, red);
  else if (c == 1) ink_r2q_row(t, x1, xstride, m, E, mstride, g1, E, M, M_valid, aq1, asc1, absum1, act32, red);
  else ink_r2q_row(t, x2, xstride, m, 2 * E, mstride, g2, E, M, M_valid, aq2, asc2, absum2, act32, red);
}

// the controller's result, element-wise (any size): x = x - tanh(f) x + tanh(gn) m, for T x E (m at mstride floats)
__kernel void ink_ctrl_apply(__global float* x, __global const float* f, __global const float* gn, __global const float* m,
                             int moff, int mstride, int E, int T) {
  const int i = get_global_id(0);
  if (i >= E * T) return;
  const int t = i / E, e = i % E;
  const float v = x[i];
  x[i] = v - tanh(f[i]) * v + tanh(gn[i]) * m[moff + (size_t)t * mstride + e];
}

// (I2 step 1, 2026-11-24) the controller's gain, forget and apply in one launch, for f32 gain / forget matrices (the
// rank-64 ones, which ink_mm_f32 ran): per value (t, e) its forget and gain rows' dot products with lo[t] (K values),
// the same loop as ink_mm_f32's, then ink_ctrl_apply's step. The same values bit for bit
// (the value i of ink_ctrl_fused, shared with ink_ctrl_fused3: the same code either way)
inline void ink_cf_one(int i, __global float* x, __global const float* Wf, __global const float* Wg,
                       __global const float* lo, __global const float* m, int moff, int mstride, int E, int K) {
  const int t = i / E, e = i % E;
  __global const float* xr = lo + (size_t)t * K;
  __global const float* wf = Wf + (size_t)e * K;
  __global const float* wg = Wg + (size_t)e * K;
  float f = 0.0f, g = 0.0f;
  int k = 0;
  // (2026-12-12: 16 steps' loads before their multiply-adds, each sum's in the same order: the same values bit for bit.
  //  A load at a time was ~21 us a launch on an A770, 96 launches a token)
  for (; k + 16 <= K; k += 16) {
    float fv[16], gv[16], xv[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) fv[u] = wf[k + u], gv[u] = wg[k + u], xv[u] = xr[k + u];
#pragma unroll
    for (int u = 0; u < 16; ++u) f += fv[u] * xv[u];
#pragma unroll
    for (int u = 0; u < 16; ++u) g += gv[u] * xv[u];
  }
  for (int k2 = k; k2 < K; ++k2) f += wf[k2] * xr[k2];
  for (; k < K; ++k) g += wg[k] * xr[k];
  const float v = x[i];
  x[i] = v - tanh(f) * v + tanh(g) * m[moff + (size_t)t * mstride + e];
}
__kernel void ink_ctrl_fused(__global float* x, __global const float* Wf, __global const float* Wg,
                             __global const float* lo, __global const float* m, int moff, int mstride, int E, int K,
                             int T) {
  const int i = get_global_id(0);
  if (i >= E * T) return;
  ink_cf_one(i, x, Wf, Wg, lo, m, moff, mstride, E, K);
}
// (2026-12-14: one token's controllers of inputs 0, 1 and 2 in one launch: work-items [c E, (c + 1) E) input c's
//  values, its own x, matrices and lo, messages at c E; each value as ink_ctrl_fused's)
__kernel void ink_ctrl_fused3(__global float* x0, __global float* x1, __global float* x2, __global const float* Wf0,
                              __global const float* Wg0, __global const float* Wf1, __global const float* Wg1,
                              __global const float* Wf2, __global const float* Wg2, __global const float* lo0,
                              __global const float* lo1, __global const float* lo2, __global const float* m,
                              int mstride, int E, int K) {
  const int j = get_global_id(0);
  if (j >= 3 * E) return;
  const int c = j / E, i = j % E;
  if (c == 0) ink_cf_one(i, x0, Wf0, Wg0, lo0, m, 0, mstride, E, K);
  else if (c == 1) ink_cf_one(i, x1, Wf1, Wg1, lo1, m, E, mstride, E, K);
  else ink_cf_one(i, x2, Wf2, Wg2, lo2, m, 2 * E, mstride, E, K);
}
// (2026-11-29, prompt chunks: the laptop's 125H spent 12.8 % of Inkling's 512-token prompt in ink_ctrl_fused, 10.2 ms a
// launch, each output reading its 2 x 64 weights and its row's 64 lo values from global memory; oneDNN does the same
// 512 x 64 x 2,304 product in 0.06 ms) ink_ctrl_fused as a tiled product: a work-group of 16 rows x 16 outputs, the
// rows' lo values and the outputs' Wf / Wg rows staged in local memory once and reused by the 16 x 16 work-items. Each
// output's two sums over k = 0 .. K - 1 in the same order with the same operands (wf[k] * lo[k]), then the same update:
// the same values as ink_ctrl_fused, bit for bit. K <= 64 (the controllers' rank). grid (E rounded up to 16, T rounded up
// to 16), local (16, 16). Registers: a few floats; local 3 x 16 x 65 floats (12.5 KB). Run on the laptop's 125H,
// 2026-12-01: bit for bit (engine_inkling.h ARC_INK_CTRL_TILE)
// (2026-12-12: each work-item ICT_RT rows x ICT_RE outputs, register-blocked: a k step's ll / lf / lg values loaded
//  once for its RT x RE pairs, each output's two sums over k in the same order with the same operands: bit for bit.
//  A work-group: 16 ICT_RT rows x 16 ICT_RE outputs; local (16 ICT_RT + 32 ICT_RE) x 65 floats (49.9 KB at 8 x 2).
//  The A770, a 4,096-token prompt, ink_ctrl_fused's 192 launches: one output a work-item (two local loads a
//  multiply-add) 351 ms; RT x RE 2 x 2 213, 4 x 2 243, 4 x 4 181, 8 x 1 322, 8 x 2 167 (kept))
#ifndef ICT_RT
#define ICT_RT 8
#endif
#ifndef ICT_RE
#define ICT_RE 2
#endif
__kernel void ink_ctrl_fused_t(__global float* x, __global const float* Wf, __global const float* Wg,
                               __global const float* lo, __global const float* m, int moff, int mstride, int E, int K,
                               int T) {
  __local float ll[16 * ICT_RT][65], lf[16 * ICT_RE][65], lg[16 * ICT_RE][65];  // (65: no bank conflicts along k)
  const int le = get_local_id(0), lt = get_local_id(1), lid = lt * 16 + le;
  const int e0 = get_group_id(0) * 16 * ICT_RE, t0 = get_group_id(1) * 16 * ICT_RT;
  for (int i = lid; i < 16 * ICT_RT * K; i += 256) {
    const int r = i / K, k = i % K;
    ll[r][k] = t0 + r < T ? lo[(size_t)(t0 + r) * K + k] : 0.0f;
  }
  for (int i = lid; i < 16 * ICT_RE * K; i += 256) {
    const int r = i / K, k = i % K;
    lf[r][k] = e0 + r < E ? Wf[(size_t)(e0 + r) * K + k] : 0.0f;
    lg[r][k] = e0 + r < E ? Wg[(size_t)(e0 + r) * K + k] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float f[ICT_RT][ICT_RE], g[ICT_RT][ICT_RE];  // (row lt + 16 a, output le + 16 b)
#pragma unroll
  for (int a = 0; a < ICT_RT; ++a)
#pragma unroll
    for (int b = 0; b < ICT_RE; ++b) f[a][b] = g[a][b] = 0.0f;
  for (int k = 0; k < K; ++k) {
    float lv[ICT_RT], fv[ICT_RE], gv[ICT_RE];
#pragma unroll
    for (int a = 0; a < ICT_RT; ++a) lv[a] = ll[lt + 16 * a][k];
#pragma unroll
    for (int b = 0; b < ICT_RE; ++b) fv[b] = lf[le + 16 * b][k], gv[b] = lg[le + 16 * b][k];
#pragma unroll
    for (int a = 0; a < ICT_RT; ++a)
#pragma unroll
      for (int b = 0; b < ICT_RE; ++b) {
        f[a][b] += fv[b] * lv[a];
        g[a][b] += gv[b] * lv[a];
      }
  }
#pragma unroll
  for (int a = 0; a < ICT_RT; ++a)
#pragma unroll
    for (int b = 0; b < ICT_RE; ++b) {
      const int t = t0 + lt + 16 * a, e = e0 + le + 16 * b;
      if (t < T && e < E) {
        const size_t i = (size_t)t * E + e;
        const float v = x[i];
        x[i] = v - tanh(f[a][b]) * v + tanh(g[a][b]) * m[moff + (size_t)t * mstride + e];
      }
    }
}

// llama's convolve on a chunk of T tokens after the slot's history (any size; one work-item per value):
// out[t][c] = (cur[t][c] + sum_i w[c][i] x(t - (NC - 1) + i) + [dyn] sum_lag x(t - lag) dyn[t][h(c)][lag]) * scale,
// x(tt) the chunk's input for tt >= 0, else the slot's state (the NC - 1 inputs before the chunk, oldest first, per
// channel). dyn: T x (nh NC) or none (has_dyn 0). Call ink_conv_state afterwards (this reads the old state).
// (I2 step 6, DSpark's verification: has_save also copies the chunk's inputs to save, T x C, for ink_conv_commit to
//  move the state on by the accepted rows only; the caller then skips ink_conv_state)
__kernel void ink_conv(__global const float* cur, __global const float* w, __global const float* dyn, int has_dyn, int nh,
                       __global const float* state, __global float* out, int C, int T, int NC, float scale,
                       __global float* save, int has_save) {
  const int i = get_global_id(0);
  if (i >= C * T) return;
  if (has_save) save[i] = cur[i];
  const int t = i / C, c = i % C;
#define INK_X(tt) ((tt) >= 0 ? cur[(size_t)(tt) * C + c] : state[(size_t)c * (NC - 1) + (NC - 1) + (tt)])
  float acc = 0.0f;
  for (int k = 0; k < NC; ++k) acc += w[(size_t)c * NC + k] * INK_X(t - (NC - 1) + k);
  if (has_dyn) {
    __global const float* dt = dyn + (size_t)t * nh * NC + (size_t)(c / (C / nh)) * NC;
    for (int lag = 0; lag < NC; ++lag) acc += INK_X(t - lag) * dt[lag];
  }
  out[i] = (cur[i] + acc) * scale;
#undef INK_X
}

// (I2 step 1, 2026-11-24) one token (generation): ink_conv and ink_conv_state in one launch, one work-item per channel:
// the conv as ink_conv's (reading the old state), then the state moved on as ink_conv_state's. The same values
// (ink_conv1_c, channel c's conv of its one input: kernels/ink_conv.h.cl, a part in front of this one and of decode.cl)
// (has_add: also add[c] = add[c] + out[c], ink_add's step: the stream's residual in the same launch)
__kernel void ink_conv1(__global const float* cur, __global const float* w, __global const float* dyn, int has_dyn, int nh,
                        __global float* state, __global float* out, int C, int NC, float scale, __global float* add,
                        int has_add) {
  const int c = get_global_id(0);
  if (c >= C) return;
  const float o = ink_conv1_c(cur[c], w, dyn, has_dyn, nh, state, c, C, NC, scale);
  out[c] = o;
  // (the add reads the stored, rounded output back (volatile): with -cl-mad-enable the compiler would otherwise fuse
  //  the conv's last multiply and this add into one fma, another rounding than ink_conv1 + ink_add)
  if (has_add) add[c] = add[c] + ((volatile __global float*)out)[c];
}
// (one token's K and V convolutions in one launch: work-items [0, C) are K's, [C, 2C) V's, each the same arithmetic as
//  its own ink_conv1 (no add); the two read and write separate buffers)
__kernel void ink_conv1x2(__global const float* cur0, __global const float* w0, __global const float* dyn0,
                          __global float* state0, __global float* out0, __global const float* cur1,
                          __global const float* w1, __global const float* dyn1, __global float* state1,
                          __global float* out1, int has_dyn, int nh, int C, int NC, float scale) {
  const int i = get_global_id(0);
  if (i >= 2 * C) return;
  if (i < C) out0[i] = ink_conv1_c(cur0[i], w0, dyn0, has_dyn, nh, state0, i, C, NC, scale);
  else out1[i - C] = ink_conv1_c(cur1[i - C], w1, dyn1, has_dyn, nh, state1, i - C, C, NC, scale);
}
// (2026-12-03, a block's first layer without copies: ink_conv1 / ink_conv that also push the stream to the blocks.
//  Per element, in this order: mode 2 moves the block's old value to chain (the loop's bank); mode >= 1 writes the
//  stream as the layer started (s0) to keep (the block); then the conv's output to out, the stream from here on (no
//  add: a block's first layer starts the stream anew). Each work-item reads and writes only its own element of s0,
//  keep, chain and out, so they may share buffers. The same words as the copies with ink_conv1 / ink_conv)
__kernel void ink_conv1k(__global const float* cur, __global const float* w, __global const float* dyn, int has_dyn,
                         int nh, __global float* state, __global float* out, int C, int NC, float scale,
                         __global const float* s0, __global float* keep, __global float* chain, int mode) {
  const int c = get_global_id(0);
  if (c >= C) return;
  const float o = ink_conv1_c(cur[c], w, dyn, has_dyn, nh, state, c, C, NC, scale);
  if (mode >= 2) chain[c] = keep[c];
  if (mode >= 1) keep[c] = s0[c];
  out[c] = o;
}
__kernel void ink_convk(__global const float* cur, __global const float* w, __global const float* dyn, int has_dyn,
                        int nh, __global const float* state, __global float* out, int C, int T, int NC, float scale,
                        __global const float* s0, __global float* keep, __global float* chain, int mode) {
  const int i = get_global_id(0);
  if (i >= C * T) return;
  const int t = i / C, c = i % C;
#define INK_X(tt) ((tt) >= 0 ? cur[(size_t)(tt) * C + c] : state[(size_t)c * (NC - 1) + (NC - 1) + (tt)])
  float acc = 0.0f;
  for (int k = 0; k < NC; ++k) acc += w[(size_t)c * NC + k] * INK_X(t - (NC - 1) + k);
  if (has_dyn) {
    __global const float* dt = dyn + (size_t)t * nh * NC + (size_t)(c / (C / nh)) * NC;
    for (int lag = 0; lag < NC; ++lag) acc += INK_X(t - lag) * dt[lag];
  }
  const float o = (cur[i] + acc) * scale;
#undef INK_X
  if (mode >= 2) chain[i] = keep[i];
  if (mode >= 1) keep[i] = s0[i];
  out[i] = o;
}
// (I2 step 1) one token's MoE output, its FFN conv and the residual in one launch, one work-item per channel: the
// experts' sum as moe_combine forms it for Inkling (x zeroed, x += v + sgate sh with the zero gate and sh = x = 0),
// written to mo; then ink_conv1's conv into out; then cur[c] = cur[c] + out[c] (ink_add). The same values
__kernel void ink_moe_out(__global const float* y, __global const int* inv, __global const float* sgate,
                          __global float* mo, __global const float* w, __global float* state, __global float* out,
                          __global float* cur, int C, int NC, float scale, int NU) {
  const int c = get_global_id(0);
  if (c >= C) return;
  float v = 0.0f;
  for (int k = 0; k < NU; ++k) v += y[(size_t)inv[k] * C + c];
  float x = 0.0f;
  x += v + sgate[0] * 0.0f;
  mo[c] = x;
  const float o = ink_conv1_c(x, w, w, 0, 1, state, c, C, NC, scale);
  out[c] = o;
  cur[c] = cur[c] + ((volatile __global float*)out)[c];  // (as ink_conv1's add: no fma across the two)
}

// the slot's conv state after a chunk: the last NC - 1 inputs, oldest first (one work-item per channel; in place,
// ascending, reads only entries not yet written)
__kernel void ink_conv_state(__global const float* cur, __global float* state, int C, int T, int NC) {
  const int c = get_global_id(0);
  if (c >= C) return;
  __global float* s = state + (size_t)c * (NC - 1);
  for (int k = 0; k < NC - 1; ++k) {
    const int tt = T - (NC - 1) + k;  // (the input this entry now holds)
    s[k] = tt >= 0 ? cur[(size_t)tt * C + c] : s[k + T];
  }
}

// llama's clip on rows of n values (one work-group per row; rows: T x nrow, n <= INK_LS): times the row's scale
// (scale: nrow rows of n, or has_scale 0), scaled down to an L2 norm of at most thr (factor clamp(thr / (norm + 1e-6),
// 0, 1)); then, when use_tau (q and r of the global layers, whatever log_alpha's sign), times
// tau = 1 + log_alpha log(max(1, (pos0 + t + 1) / log_floor)). mode 1: an RMS norm instead (V: eps, no weight)
// (one row r of token t at v; returns this work-item's new value, written back)
inline float ink_row1(__global float* v, int r, int t, int n, __global const float* scale, int has_scale, float thr,
                      int use_tau, float log_alpha, float log_floor, int pos0, int mode, float eps, __local float* red) {
  const int l = get_local_id(0);
  float a = 0.0f;
  if (l < n) {
    a = v[l];
    if (has_scale) a *= scale[(size_t)r * n + l];
  }
  const float ss = ink_wg_sum(a * a, red);
  float f;
  if (mode == 1) f = rsqrt(ss / (float)n + eps);
  else f = clamp(thr / (sqrt(ss) + 1e-6f), 0.0f, 1.0f);
  if (use_tau) f *= 1.0f + log_alpha * log(fmax(1.0f, (float)(pos0 + t + 1) / log_floor));
  const float o = a * f;
  if (l < n) v[l] = o;
  return o;
}
__kernel void ink_rows(__global float* x, int nrow, int n, __global const float* scale, int has_scale, float thr,
                       int use_tau, float log_alpha, float log_floor, int pos0, int mode, float eps) {
  __local float red[INK_LS];
  const int g = get_group_id(0), t = g / nrow, r = g % nrow;
  ink_row1(x + (size_t)g * n, r, t, n, scale, has_scale, thr, use_tau, log_alpha, log_floor, pos0, mode, eps, red);
}
// (I2 step 1, 2026-11-24) ink_rows on q, r, k and v, then ink_kv_store, in one launch: work-groups 0 .. T H - 1 the q
// rows (D values, q_clip, qk_clip, tau), then T H rows of r (NREL, rel_clip, rel_clip's threshold, tau), T HKV of k
// (D, qk_clip), T HKV of v (D, the RMS norm); a k / v row also stored into the slot's f16 cache at its position, as
// ink_kv_store does. Each row ink_rows' own steps: the same values
__kernel void ink_rows_kv(__global float* q, __global float* rr, __global float* kc, __global float* vc, int H, int HKV,
                          int D, int NREL, __global const float* qsc, __global const float* rsc, float qthr, float rthr,
                          int tau, float log_alpha, float log_floor, int pos0, float eps, __global half* kcache,
                          __global half* vcache, int cap, int T) {
  __local float red[INK_LS];
  int g = get_group_id(0);
  const int l = get_local_id(0);
  if (g < T * H) {
    ink_row1(q + (size_t)g * D, g % H, g / H, D, qsc, 1, qthr, tau, log_alpha, log_floor, pos0, 0, eps, red);
    return;
  }
  g -= T * H;
  if (g < T * H) {
    ink_row1(rr + (size_t)g * NREL, g % H, g / H, NREL, rsc, 1, rthr, tau, log_alpha, log_floor, pos0, 0, eps, red);
    return;
  }
  g -= T * H;
  const int isv = g >= T * HKV;
  if (isv) g -= T * HKV;
  const int t = g / HKV, r = g % HKV;
  const float o = ink_row1((isv ? vc : kc) + (size_t)g * D, r, t, D, qsc, 0, qthr, 0, log_alpha, log_floor, pos0,
                           isv ? 1 : 0, eps, red);
  if (l < D) vstore_half(o, ((size_t)r * cap + (pos0 + t) % cap) * D + l, isv ? vcache : kcache);
}

// ---- the same steps with one 16-lane sub-group a row (ARC_INK_SG, 2026-12-16), for prompt chunks: the row's values in
// registers, no local memory and no barrier. ink_wg_sum's tree of 256 work-items adds item l + s to item l for
// s = 128, 64 .. 1; here item l is lane l % 16 of vector l / 16, so its first steps add vectors and its last four
// lanes: the same additions in the same order, so the same values bit for bit. Every GPU we run on has 16-lane
// sub-groups
#ifdef INK_SGF
#define ISG __attribute__((intel_reqd_sub_group_size(16)))
// the tree over nv (a power of two) vectors of 16; the items past them were 0 there, and adding 0 changes no sum of
// squares (a dot product's -0 can become 0 there: its callers give all 16 vectors)
#define INK_SG_TREE(v, nv) \
  _Pragma("unroll") for (int s_ = (nv) / 2; s_ > 0; s_ >>= 1) \
    _Pragma("unroll") for (int u_ = 0; u_ < s_; ++u_) v[u_] += v[u_ + s_];
inline float ink_sg_lanes(float x) {
  x += intel_sub_group_shuffle(x, (get_sub_group_local_id() + 8) & 15);
  x += intel_sub_group_shuffle(x, (get_sub_group_local_id() + 4) & 15);
  x += intel_sub_group_shuffle(x, (get_sub_group_local_id() + 2) & 15);
  x += intel_sub_group_shuffle(x, (get_sub_group_local_id() + 1) & 15);
  return intel_sub_group_shuffle(x, 0);
}
// (lane 0 adds lanes 8, 4, 2, 1 as the tree does; what the other lanes add is not read)
inline float ink_rd(__global const float* p) { return as_float(intel_sub_group_block_read((__global const uint*)p)); }
inline void ink_wr(__global float* p, float v) { intel_sub_group_block_write((__global uint*)p, as_uint(v)); }

// ink_rows_kv: a sub-group a row (ink_row1's steps on n / 16 vectors). n: INK_D or INK_NREL, 16 x a power of two.
// The squares through an fma with z0, a 0 the compiler cannot know: a plain a * a here was fused with the tree's first
// addition (one rounding in place of two; ink_row1's squares go through local memory first), and the last bits
// differed. Checked bit for bit with the laptop's compiler only (125H, Windows, driver 32.0.101.9175): another may
// fuse elsewhere
#define INK_SG_ROW(n, v, has_scale, scale, r, t, thr, use_tau, mode) \
  float a[(n) / 16], q2[(n) / 16]; \
  _Pragma("unroll") for (int i = 0; i < (n) / 16; ++i) { \
    a[i] = ink_rd((v) + 16 * i); \
    if (has_scale) a[i] *= ink_rd((scale) + (size_t)(r) * (n) + 16 * i); \
    q2[i] = fma(a[i], a[i], z0); \
  } \
  INK_SG_TREE(q2, (n) / 16) \
  const float ss = ink_sg_lanes(q2[0]); \
  float f = (mode) == 1 ? rsqrt(ss / (float)(n) + eps) : clamp((thr) / (sqrt(ss) + 1e-6f), 0.0f, 1.0f); \
  if (use_tau) f *= 1.0f + log_alpha * log(fmax(1.0f, (float)(pos0 + (t) + 1) / log_floor)); \
  _Pragma("unroll") for (int i = 0; i < (n) / 16; ++i) ink_wr((v) + 16 * i, a[i] *= f);

ISG
__kernel void ink_rows_kv_sg(__global float* q, __global float* rr, __global float* kc, __global float* vc, int H,
                                 int HKV, int D, int NREL, __global const float* qsc, __global const float* rsc,
                                 float qthr, float rthr, int tau, float log_alpha, float log_floor, int pos0, float eps,
                                 __global half* kcache, __global half* vcache, int cap, int T) {
  int g = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
  const float z0 = T < 0 ? 1.0f : 0.0f;
  if (g < T * H) {
    __global float* v = q + (size_t)g * INK_D;
    INK_SG_ROW(INK_D, v, 1, qsc, g % H, g / H, qthr, tau, 0)
    return;
  }
  g -= T * H;
  if (g < T * H) {
    __global float* v = rr + (size_t)g * INK_NREL;
    INK_SG_ROW(INK_NREL, v, 1, rsc, g % H, g / H, rthr, tau, 0)
    return;
  }
  g -= T * H;
  const int isv = g >= T * HKV;
  if (isv) g -= T * HKV;
  if (g >= T * HKV) return;  // (the last work-group's spare sub-groups)
  const int t = g / HKV, r = g % HKV;
  __global float* v = (isv ? vc : kc) + (size_t)g * INK_D;
  INK_SG_ROW(INK_D, v, 0, qsc, r, t, qthr, 0, isv)
  __global half* c = (isv ? vcache : kcache) + ((size_t)r * cap + (pos0 + t) % cap) * INK_D;
#pragma unroll
  for (int i = 0; i < INK_D / 16; ++i) vstore_half(a[i], 16 * i + get_sub_group_local_id(), c);
}

// ink_ctrl_fused: a sub-group takes 16 outputs (its lanes) x ICS_T rows of tokens. 16 steps of k at a time: the
// outputs' Wf / Wg values once for the ICS_T rows, a row's 16 lo values in one block read and broadcast lane by lane.
// Each output's two sums over k in the same order with the same operands. E and K multiples of 16
#ifndef ICS_T
#define ICS_T 16
#endif
ISG
__kernel void ink_ctrl_fused_sg(__global float* x, __global const float* Wf, __global const float* Wg,
                                    __global const float* lo, __global const float* m, int moff, int mstride, int E,
                                    int K, int T) {
  const int e0 = get_global_id(0) - get_sub_group_local_id(), e = get_global_id(0), t0 = get_global_id(1) * ICS_T;
  float f[ICS_T], g[ICS_T];
#pragma unroll
  for (int a = 0; a < ICS_T; ++a) f[a] = g[a] = 0.0f;
  __global const float *wf = Wf + (size_t)e * K, *wg = Wg + (size_t)e * K;
  for (int k = 0; k < K; k += 16) {
    float fv[16], gv[16];
    const float16 f16 = vload16(0, wf + k), g16 = vload16(0, wg + k);
    vstore16(f16, 0, fv);
    vstore16(g16, 0, gv);
#pragma unroll
    for (int a = 0; a < ICS_T; ++a) {
      const float lv = ink_rd(lo + (size_t)min(t0 + a, T - 1) * K + k);
#pragma unroll
      for (int u = 0; u < 16; ++u) f[a] += fv[u] * intel_sub_group_shuffle(lv, u);
#pragma unroll
      for (int u = 0; u < 16; ++u) g[a] += gv[u] * intel_sub_group_shuffle(lv, u);
    }
  }
#pragma unroll
  for (int a = 0; a < ICS_T; ++a) {
    if (t0 + a >= T) break;
    __global float* xp = x + (size_t)(t0 + a) * E + e0;
    const float v = ink_rd(xp);
    ink_wr(xp, v - tanh(f[a]) * v + tanh(g[a]) * ink_rd(m + moff + (size_t)(t0 + a) * mstride + e0));
  }
}

#endif  // INK_SGF

// K and V of a chunk into the slot's f16 cache (any size). The cache is per KV head: kc[kvh][cap][D], so the keys of a
// head are one contiguous run (a chunk of them one sequential read, as ops_attn_g.cl's caches); position pos0 + t at
// (pos0 + t) % cap
__kernel void ink_kv_store(__global const float* k, __global const float* v, __global half* kc, __global half* vc, int KG,
                           int T, int pos0, int cap) {
  const int i = get_global_id(0);
  if (i >= KG * T) return;
  const int t = i / KG, e = i % KG;
  const size_t dst = ((size_t)(e / INK_D) * cap + (pos0 + t) % cap) * INK_D + e % INK_D;
  vstore_half(k[i], dst, kc);
  vstore_half(v[i], dst, vc);
}

// Attention of a chunk's queries over the slot's cache, one work-group of INK_D work-items per (token, head):
// score(u) = q . k_u / sqrt(D) + r . bias[pos - u] - sink, the bias 0 at distances past the table (ext rows of NREL),
// over keys u = lo .. pos (lo = pos - window + 1 for a sliding layer, else 0), at (u % cap) in the cache. The softmax
// has a zero sink logit as well (llama: the sink subtracted from the bias, zero sinks in the attention), so it starts
// from max 0, sum 1. Online over tiles of INK_D keys. out[t][h] = the weighted V sum times sigmoid(gate[t][h]).
// q, gate: T x H x D; r: T x H x NREL; sink: T x H; kc, vc: HKV x cap x D (f16, ink_kv_store).
__kernel void ink_attn(__global const float* q, __global const float* r, __global const float* sink,
                       __global const float* gate, __global const half* kc, __global const half* vc,
                       __global const float* bias, int ext, int NREL, __global float* out, int H, int HKV, int pos0,
                       int window, int cap) {
  __local float qs[INK_D];
  __local float table[INK_EXT + 1];
  __local float p[INK_D];
  __local float red[INK_D];
  const int g = get_group_id(0), t = g / H, h = g % H, kvh = h / (H / HKV), d = get_local_id(0);
  const int pos = pos0 + t, lo = window > 0 ? max(0, pos - window + 1) : 0;
  const float sk = sink[(size_t)t * H + h];
  qs[d] = q[((size_t)t * H + h) * INK_D + d];
  __global const float* rr = r + ((size_t)t * H + h) * NREL;
  for (int e = d; e <= ext; e += INK_D) {  // (the bias by distance, minus the sink; past the table: 0 - sink)
    float b = 0.0f;
    if (e < ext)
      for (int j = 0; j < NREL; ++j) b += bias[(size_t)e * NREL + j] * rr[j];
    table[e] = b - sk;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv = rsqrt((float)INK_D);
  float m = 0.0f, z = 1.0f, acc = 0.0f;  // (the zero sink logit)
  for (int base = lo; base <= pos; base += INK_D) {
    const int u = base + d;
    float s = -INFINITY;
    if (u <= pos) {
      __global const half* kr = kc + ((size_t)kvh * cap + u % cap) * INK_D;
      float dot = 0.0f;
      for (int i = 0; i < INK_D; ++i) dot += qs[i] * vload_half(i, kr);
      const int dist = pos - u;
      s = dot * inv + table[min(dist, ext)];
    }
    const float mt = ink_wg_max(s, red);
    const float mn = fmax(m, mt), corr = exp(m - mn);
    const float e = u <= pos ? exp(s - mn) : 0.0f;
    p[d] = e;
    z = z * corr + ink_wg_sum(e, red);  // (the barriers in it also publish p)
    acc *= corr;
    const int nk = min(INK_D, pos - base + 1);
    for (int k = 0; k < nk; ++k) acc += p[k] * vload_half(((size_t)kvh * cap + (base + k) % cap) * INK_D + d, vc);
    m = mn;
    barrier(CLK_LOCAL_MEM_FENCE);  // (p is rewritten by the next tile)
  }
  const size_t o = ((size_t)t * H + h) * INK_D + d;
  out[o] = acc / z * ink_sigmoid(gate[o]);
}

// ---- ARC_INK_ATTN_PP=1 (opt-in, 2026-11-29): ink_attn's prompt form, for chunks of more than 8 rows. The laptop's
// 125H (Inkling 2 UD-IQ4_XS, --bench-pp 512 --prof): ink_attn 15.5 % of the prompt, one work-group of 128 a (row,
// head) building the whole bias table (ext x NREL products) again, a key dotted serially by each work-item, and ~14
// work-group barriers every 128 keys. Here one sub-group a (row, query head), 16 lanes along D (8 values a lane):
// every key of the row in order, the dot's lane parts and the bias's (r . bias[dist], lane j its term j, inside ext)
// summed by one sub_group_reduce_add, the online softmax from the zero sink logit (m 0, z 1) as ink_attn, then the
// sigmoid gate. No local memory, no barrier, no table: the bias of a key's distance where it is used. A work-group
// holds the G = H / HKV query heads of one KV head for RW consecutive rows (G RW sub-groups), so a K / V row is read
// from memory once for them and from L1 after. The same scores and softmax; another order of sums: KL-checked, not
// bit for bit. Registers (128 GRF): q, acc, the K and V rows 8 each, r 2, m, z: ~36 live floats a lane, ~72
// registers on 32-byte ones. NREL <= 32. grid (16 G RW x HKV ceil(T / RW)), local (16 G RW): G RW <= 16.
// Run and KL-checked on the laptop's 125H, 2026-12-01 (engine_inkling.h, ARC_INK_ATTN_PP); spills 0.
// IAP_NH query heads of the KV head share a sub-group (2026-12-14; 1 as before, or a divisor of G): they need the same
// K / V rows, which the sub-group then loads once for all of them, as attn_fa's GQ. Each head's steps and their order
// are the same: bit for bit at every IAP_NH. Registers: q and acc 8 floats a lane for each head. A work-group: RW rows
// x G / IAP_NH sub-groups.
// IAP_NR consecutive rows share a sub-group too (2026-12-15; 1 as before; RW a multiple of it): the loop walks the keys
// any of them sees, and a row skips the few outside its own range (a window's first keys, the keys after the row): each
// row's steps and their order are the same again, bit for bit. IAP_NR x IAP_NH queries a load.
#ifndef IAP_KB
#define IAP_KB 2  // (ink_attn_pp: keys whose rows are loaded together; an A770 at 16K: 2 best, 3 / 4 / 8 slower)
#endif
#ifndef IAP_NH
#define IAP_NH 1
#endif
#ifndef IAP_NR
#define IAP_NR 1
#endif
#define IAP_NQ (IAP_NR * IAP_NH)  // (query i: row i / IAP_NH, head i % IAP_NH of the sub-group's)
#if INK_D == 128
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink_attn_pp(__global const float* q, __global const float* r, __global const float* sink,
                          __global const float* gate, __global const half* kc, __global const half* vc,
                          __global const float* bias, int ext, int NREL, __global float* out, int H, int HKV, int pos0,
                          int window, int cap, int T, int RW) {
  const int G = H / HKV, SGR = G / IAP_NH, sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int kvh = get_group_id(0) % HKV, t = (get_group_id(0) / HKV) * RW + sg / SGR * IAP_NR;
  const int h0 = kvh * G + sg % SGR * IAP_NH;  // (the sub-group's first query head)
  if (sg >= SGR * RW / IAP_NR || t >= T) return;  // (no barrier below: a sub-group may leave)
  // (pos, lo: the first row's; pe: the last row's. A row past T computes with row T - 1's query and writes nothing)
  const int pos = pos0 + t, lo = window > 0 ? max(0, pos - window + 1) : 0, pe = pos0 + min(t + IAP_NR, T) - 1;
  const float inv = rsqrt((float)INK_D);
  float sk[IAP_NQ], r0[IAP_NQ], r1[IAP_NQ], m[IAP_NQ], z[IAP_NQ];
  float8 q8[IAP_NQ], acc[IAP_NQ];
#pragma unroll
  for (int i = 0; i < IAP_NQ; ++i) {
    const size_t th = (size_t)min(t + i / IAP_NH, T - 1) * H + h0 + i % IAP_NH;
    __global const float* rr = r + th * NREL;
    sk[i] = sink[th];
    r0[i] = lane < NREL ? rr[lane] : 0.0f;
    r1[i] = lane + 16 < NREL ? rr[lane + 16] : 0.0f;
    q8[i] = vload8(lane, q + th * INK_D);
    m[i] = 0.0f, z[i] = 1.0f;  // (the zero sink logit)
    acc[i] = (float8)0.0f;
  }
  // (2026-12-12: keys IAP_KB at a time, their K / V rows loaded first, then each key's step in order with the same
  //  sums: bit for bit, as ink_attn_dec's IAD_KB. A group's tail past pe loads pe's row again and skips its step)
  for (int ub = lo; ub <= pe; ub += IAP_KB) {  // (uniform over the sub-group)
    uint4 kr[IAP_KB], vr[IAP_KB];
#pragma unroll
    for (int j = 0; j < IAP_KB; ++j) {
      const size_t row = ((size_t)kvh * cap + min(ub + j, pe) % cap) * INK_D;
      kr[j] = vload4(lane, (__global const uint*)(kc + row));
      vr[j] = vload4(lane, (__global const uint*)(vc + row));
    }
#pragma unroll
    for (int j = 0; j < IAP_KB; ++j) {
      const int u = ub + j;
      if (u > pe) break;  // (uniform)
      const float8 kv = vload_half8(0, (__private const half*)&kr[j]);
      const float8 vv = vload_half8(0, (__private const half*)&vr[j]);
#pragma unroll
      for (int k = 0; k < IAP_NR; ++k) {
        const int dist = pos + k - u;
#if IAP_NR > 1
        if (dist < 0 || (window > 0 && dist >= window)) continue;  // (not a key of this row; uniform)
#endif
        float b0 = 0.0f, b1 = 0.0f;
        if (dist < ext) {  // (ink_attn's table: bias[dist] . r inside ext, 0 past it; uniform)
          __global const float* br = bias + (size_t)dist * NREL;
          if (lane < NREL) b0 = br[lane];
          if (lane + 16 < NREL) b1 = br[lane + 16];
        }
#pragma unroll
        for (int i = k * IAP_NH; i < (k + 1) * IAP_NH; ++i) {
          float pd = q8[i].s0 * kv.s0;
          pd += q8[i].s1 * kv.s1;
          pd += q8[i].s2 * kv.s2;
          pd += q8[i].s3 * kv.s3;
          pd += q8[i].s4 * kv.s4;
          pd += q8[i].s5 * kv.s5;
          pd += q8[i].s6 * kv.s6;
          pd += q8[i].s7 * kv.s7;
          float part = pd * inv;
          if (dist < ext) part += (lane < NREL ? b0 * r0[i] : 0.0f) + (lane + 16 < NREL ? b1 * r1[i] : 0.0f);
          const float s = sub_group_reduce_add(part) - sk[i];
          const float mn = fmax(m[i], s), corr = exp(m[i] - mn), e = exp(s - mn);
          z[i] = z[i] * corr + e;
          acc[i] = acc[i] * corr + e * vv;
          m[i] = mn;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < IAP_NQ; ++i) {
    if (t + i / IAP_NH >= T) break;  // (uniform)
    const size_t o = ((size_t)(t + i / IAP_NH) * H + h0 + i % IAP_NH) * INK_D;
    const float8 g8 = vload8(lane, gate + o);
    vstore8(acc[i] / z[i] * (1.0f / (1.0f + exp(-g8))), lane, out + o);
  }
}

// ---- ARC_ATTN_PLAN=tile=1 / 2 (opt-in, 2026-12-15): ink_attn_pp with 16 keys a tile. ink_attn_pp takes two exp() and
// rescales every sum for each key; here a tile's 16 scores come first (one sub_group_reduce_add a key and head, lane j
// keeps key j's), then one online-softmax step for all of them (TILE_SM_STEP's, the scores in the log2 domain), then
// the tile's V rows times their weights. Static count of the loop, ocloc 26.40, 3 heads, issue cycles a key and head:
// bmg-g21 108 -> 55, dg2-g10 158 -> 90. Another order of sums and native_exp2: KL-checked, not bit for bit. The same
// arguments, work-groups and IAP_NH as ink_attn_pp; one row a sub-group.
// Keys past the row's own position in the last tile: their rows are loaded again from the last key's slot, their score
// is -INFINITY and their weight 0 (set, not computed), so they add nothing to z or the sums.
// IAT_PF (tile=2): the tile's V rows fetched into L1 beside its K rows, 256 bytes a message, where the compiler has the
// block prefetch. Alchemist's has none; a fetch a lane there spilled (dg2-g10, 256 registers: 664 scratch messages).
#if defined(IAT_PF) && defined(cl_intel_subgroup_buffer_prefetch)
#define IAT_FETCH(p) intel_sub_group_block_prefetch_ui4(p)
#else
#define IAT_FETCH(p)
#endif
#ifndef IAT_KB
#define IAT_KB 4  // (rows loaded together, a divisor of 16)
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink_attn_pt(__global const float* q, __global const float* r, __global const float* sink,
                          __global const float* gate, __global const half* kc, __global const half* vc,
                          __global const float* bias, int ext, int NREL, __global float* out, int H, int HKV, int pos0,
                          int window, int cap, int T, int RW) {
  const int G = H / HKV, SGR = G / IAP_NH, sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int kvh = get_group_id(0) % HKV, t = (get_group_id(0) / HKV) * RW + sg / SGR;
  const int h0 = kvh * G + sg % SGR * IAP_NH;  // (the sub-group's first query head)
  if (sg >= SGR * RW || t >= T) return;  // (no barrier below: a sub-group may leave)
  const int pos = pos0 + t, lo = window > 0 ? max(0, pos - window + 1) : 0;
  const float l2e = 1.44269504f, inv = rsqrt((float)INK_D) * l2e;
  __global const half* kh = kc + (size_t)kvh * cap * INK_D;
  __global const half* vh = vc + (size_t)kvh * cap * INK_D;
  float sk[IAP_NH], r0[IAP_NH], r1[IAP_NH], m[IAP_NH], z[IAP_NH];
  float8 q8[IAP_NH], acc[IAP_NH];
#pragma unroll
  for (int i = 0; i < IAP_NH; ++i) {
    const size_t th = (size_t)t * H + h0 + i;
    __global const float* rr = r + th * NREL;
    sk[i] = sink[th] * l2e;
    r0[i] = lane < NREL ? rr[lane] * l2e : 0.0f;
    r1[i] = lane + 16 < NREL ? rr[lane + 16] * l2e : 0.0f;
    q8[i] = vload8(lane, q + th * INK_D) * inv;
    m[i] = 0.0f, z[i] = 1.0f;  // (the zero sink logit)
    acc[i] = (float8)0.0f;
  }
  for (int ub = lo; ub <= pos; ub += 16) {  // (uniform over the sub-group)
    const int slot = ub % cap, last = min(15, pos - ub);  // (cap >= 16: a tile wraps at most once)
    float sv[IAP_NH];
#pragma unroll
    for (int i = 0; i < IAP_NH; ++i) sv[i] = -INFINITY;
#pragma unroll
    for (int jb = 0; jb < 16; jb += IAT_KB) {
      uint4 kr[IAT_KB];
#pragma unroll
      for (int j = 0; j < IAT_KB; ++j) {
        int s = slot + min(jb + j, last);
        s = s >= cap ? s - cap : s;
        kr[j] = vload4(lane, (__global const uint*)(kh + (size_t)s * INK_D));
        IAT_FETCH((__global const uint*)(vh + (size_t)s * INK_D));
      }
#pragma unroll
      for (int j = 0; j < IAT_KB; ++j) {
        const float8 kv = vload_half8(0, (__private const half*)&kr[j]);
        const int dist = pos - (ub + jb + j);
        float b0 = 0.0f, b1 = 0.0f;
        if (dist >= 0 && dist < ext) {  // (bias[dist] . r inside ext, 0 past it; uniform)
          __global const float* br = bias + (size_t)dist * NREL;
          if (lane < NREL) b0 = br[lane];
          if (lane + 16 < NREL) b1 = br[lane + 16];
        }
#pragma unroll
        for (int i = 0; i < IAP_NH; ++i) {
          float pd = b0 * r0[i];
          pd += b1 * r1[i];
          pd += q8[i].s0 * kv.s0;
          pd += q8[i].s1 * kv.s1;
          pd += q8[i].s2 * kv.s2;
          pd += q8[i].s3 * kv.s3;
          pd += q8[i].s4 * kv.s4;
          pd += q8[i].s5 * kv.s5;
          pd += q8[i].s6 * kv.s6;
          pd += q8[i].s7 * kv.s7;
          const float s = sub_group_reduce_add(pd) - sk[i];
          if (lane == jb + j && dist >= 0) sv[i] = s;
        }
      }
    }
    float pk[IAP_NH];
#pragma unroll
    for (int i = 0; i < IAP_NH; ++i) {
      const float tm = sub_group_reduce_max(sv[i]);
      if (tm > m[i]) {
        const float corr = TILE_EXP2(m[i] - tm);
        z[i] *= corr, acc[i] *= corr, m[i] = tm;
      }
      pk[i] = lane <= last ? TILE_EXP2(sv[i] - m[i]) : 0.0f;
      z[i] += sub_group_reduce_add(pk[i]);
    }
#pragma unroll
    for (int jb = 0; jb < 16; jb += IAT_KB) {
      uint4 vr[IAT_KB];
#pragma unroll
      for (int j = 0; j < IAT_KB; ++j) {
        int s = slot + min(jb + j, last);
        s = s >= cap ? s - cap : s;
        vr[j] = vload4(lane, (__global const uint*)(vh + (size_t)s * INK_D));
      }
#pragma unroll
      for (int j = 0; j < IAT_KB; ++j) {
        const float8 vv = vload_half8(0, (__private const half*)&vr[j]);
#pragma unroll
        for (int i = 0; i < IAP_NH; ++i) acc[i] = mad((float8)sub_group_broadcast(pk[i], jb + j), vv, acc[i]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < IAP_NH; ++i) {
    const size_t o = ((size_t)t * H + h0 + i) * INK_D;
    const float8 g8 = vload8(lane, gate + o);
    vstore8(acc[i] / z[i] * (1.0f / (1.0f + exp(-g8))), lane, out + o);
  }
}

#endif  // INK_D == 128

// ---- ARC_INK_ATTN_DEC=1 (opt-in, 2026-11-24): ink_attn's decode form, for a few rows (generation, DSpark's
// verification), in one launch as ink_attn (engine_inkling.h ink_attn_dec). skipzx-lab's B60 (#45): ink_attn 37.6 % of a
// token's GPU time, 339 us a launch at 512-640 positions and 690 at 2,200, with one work-group a (row, head): 24 groups
// for a token, a whole key row dotted serially by each work-item, ~14 barriers every 128 keys, and the bias table
// built again by every group. Here the keys of each row are cut into chunks over many work-groups, each for one KV
// head: its IAD_G = H / HKV query heads one sub-group each (16 lanes along D, 8 values a lane), every sub-group walking
// all the chunk's keys in order (the same K / V rows read by the G sub-groups, the second and third from L1), the dot
// by sub_group_reduce_add, an online softmax; the bias of only the distances the chunk's keys have (inside ext; past
// it the table's 0), built once by the work-group; each sub-group's chunk partial m / z / acc straight to part;
// ink_attn_merge, the next launch, merges the chunks. The same scores and softmax; another order of sums: KL-checked,
// not bit for bit.
// Registers, 128 GRF (the user: "I want it to fit GRF 128"): per lane q 8, acc 8, the K and V words 8 + 8, m and z:
// ~34 live floats, ~68 registers on Xe-HPG's 32-byte ones (a SIMD16 float is 2), ~34 on Xe2's; nothing private
// indexed at run time. Local: the bias, IAD_G x tn floats (sized at the launch, below). Run and KL-checked on the
// laptop's 125H, 2026-12-01 (engine_inkling.h ink_attn_dec_env)
#if INK_D == 128
#ifndef IAD_G
#define IAD_G 3  // (query heads a KV head: H / HKV, -DIAD_G from engine_inkling.h; Inkling 2 Mini's 24 / 8)
#endif
// (IAD_SG: the sub-group's lanes, 16, or 32 on Panther Lake's Xe3 (2026-12-02, the user: "make sure to use simd32 for
//  xe3 igpu"; engine_inkling.h ink_attn_dec_sg): 4 values of D a lane, the dot's lanes summed in another order than
//  16's: KL-checked against the 16-lane form)
#ifndef IAD_SG
#define IAD_SG 16
#endif
#ifndef IAD_MB
#define IAD_MB 8  // (the merge's chunks read ahead)
#endif
#define IAD_V (INK_D / IAD_SG)  // (values of D a lane: 8 at 16 lanes, 4 at 32)
// part[((t H + h) nch + c) (INK_D + 2) + ...]: chunk c's m, z, then acc[INK_D] (unnormalized), for its keys lo + c ck ..
// min(pos, lo + (c + 1) ck - 1); an empty chunk m -inf, z 0.
// grid (IAD_SG IAD_G nch, T HKV), local (IAD_SG IAD_G, 1): sub-group g the KV head's query head g
// ltab: the bias at this chunk's distances, from d_lo, tn = min(ck, ext) a head (a chunk's keys have no more): up to
// 4,096 keys 768 bytes a work-group. Before 2026-12-29 a fixed 1,025 a head, 12.3 KB, which can limit how
// many work-groups run at once
__attribute__((intel_reqd_sub_group_size(IAD_SG)))
__kernel void ink_attn_dec(__global const float* q, __global const float* r, __global const float* sink,
                           __global const half* kc, __global const half* vc, __global const float* bias, int ext,
                           int NREL, int H, int HKV, int pos0, int window, int cap, int ck, int nch,
                           __global float* part, __local float* ltab, int tn) {
  const int c = get_group_id(0), tk = get_group_id(1), t = tk / HKV, kvh = tk % HKV;
  const int g = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0), nl = get_local_size(0);
  const int h = kvh * IAD_G + g;
  const int pos = pos0 + t, lo = window > 0 ? max(0, pos - window + 1) : 0;
  const int u0 = lo + c * ck, u1 = min(pos, lo + (c + 1) * ck - 1);
  // (the distances inside ext this chunk's keys have: pos - u1 .. pos - u0, cut to 0 .. ext - 1; none when empty)
  const int d_lo = max(0, pos - u1), d_hi = min(ext - 1, pos - u0), nd = u0 <= u1 ? max(0, d_hi - d_lo + 1) : 0;
  for (int i = lid; i < IAD_G * nd; i += nl) {
    const int gg = i / nd, e = d_lo + i % nd;
    __global const float* rr = r + ((size_t)t * H + kvh * IAD_G + gg) * NREL;
    float b = 0.0f;
    for (int j = 0; j < NREL; ++j) b += bias[(size_t)e * NREL + j] * rr[j];
    ltab[gg * tn + e - d_lo] = b;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv = rsqrt((float)INK_D), sk = sink[(size_t)t * H + h];
  float qv[IAD_V], acc[IAD_V], m = -INFINITY, z = 0.0f;
#if IAD_SG == 32
  const float4 q4 = vload4(lane, q + ((size_t)t * H + h) * INK_D);
  qv[0] = q4.s0, qv[1] = q4.s1, qv[2] = q4.s2, qv[3] = q4.s3;
#else
  const float8 q8 = vload8(lane, q + ((size_t)t * H + h) * INK_D);
  qv[0] = q8.s0, qv[1] = q8.s1, qv[2] = q8.s2, qv[3] = q8.s3, qv[4] = q8.s4, qv[5] = q8.s5, qv[6] = q8.s6, qv[7] = q8.s7;
#endif
#pragma unroll
  for (int i = 0; i < IAD_V; ++i) acc[i] = 0.0f;
#if IAD_SG == 32
  // one key u of the chunk, in order (K row kv, V row vv: this lane's 4 values of D)
#define IAD_STEP(u, kv, vv)                                                                           \
  {                                                                                                   \
    float pd = qv[0] * kv.s0;                                                                         \
    pd += qv[1] * kv.s1;                                                                              \
    pd += qv[2] * kv.s2;                                                                              \
    pd += qv[3] * kv.s3;                                                                              \
    const int dist = pos - (u);                                                                       \
    const float s = sub_group_reduce_add(pd) * inv + (dist < ext ? ltab[g * tn + dist - d_lo] : 0.0f) - sk; \
    const float mn = fmax(m, s), corr = exp(m - mn), e = exp(s - mn);                                 \
    z = z * corr + e;                                                                                 \
    acc[0] = acc[0] * corr + e * vv.s0;                                                               \
    acc[1] = acc[1] * corr + e * vv.s1;                                                               \
    acc[2] = acc[2] * corr + e * vv.s2;                                                               \
    acc[3] = acc[3] * corr + e * vv.s3;                                                               \
    m = mn;                                                                                           \
  }
#define IAD_RAW uint2
#define IAD_LOADRAW(p) vload2(lane, (__global const uint*)(p))
#define IAD_CVT(r) vload_half4(0, (__private const half*)&(r))
#define IAD_LOADH(p) vload_half4(lane, (p))
#define IAD_FV float4
#else
  // one key u of the chunk, in order (K row kv, V row vv: this lane's 8 values of D)
#define IAD_RAW uint4
#define IAD_LOADRAW(p) vload4(lane, (__global const uint*)(p))
#define IAD_CVT(r) vload_half8(0, (__private const half*)&(r))
#define IAD_LOADH(p) vload_half8(lane, (p))
#define IAD_FV float8
#define IAD_STEP(u, kv, vv)                                                                           \
  {                                                                                                   \
    float pd = qv[0] * kv.s0;                                                                         \
    pd += qv[1] * kv.s1;                                                                              \
    pd += qv[2] * kv.s2;                                                                              \
    pd += qv[3] * kv.s3;                                                                              \
    pd += qv[4] * kv.s4;                                                                              \
    pd += qv[5] * kv.s5;                                                                              \
    pd += qv[6] * kv.s6;                                                                              \
    pd += qv[7] * kv.s7;                                                                              \
    const int dist = pos - (u);                                                                       \
    /* (ink_attn's table: bias[dist] . r - sink inside ext, - sink past it) */                        \
    const float s = sub_group_reduce_add(pd) * inv + (dist < ext ? ltab[g * tn + dist - d_lo] : 0.0f) - sk; \
    const float mn = fmax(m, s), corr = exp(m - mn), e = exp(s - mn);                                 \
    z = z * corr + e;                                                                                 \
    acc[0] = acc[0] * corr + e * vv.s0;                                                               \
    acc[1] = acc[1] * corr + e * vv.s1;                                                               \
    acc[2] = acc[2] * corr + e * vv.s2;                                                               \
    acc[3] = acc[3] * corr + e * vv.s3;                                                               \
    acc[4] = acc[4] * corr + e * vv.s4;                                                               \
    acc[5] = acc[5] * corr + e * vv.s5;                                                               \
    acc[6] = acc[6] * corr + e * vv.s6;                                                               \
    acc[7] = acc[7] * corr + e * vv.s7;                                                               \
    m = mn;                                                                                           \
  }
#endif  // IAD_SG
#ifndef IAD_KB
#define IAD_KB 1
#endif
#if IAD_KB > 1
  // (keys IAD_KB at a time: their K and V rows loaded together first, so the loads wait once a group, not once a key;
  //  the steps then in the same order with the same sums: bit for bit. The rows kept as raw words, 16 bytes a lane
  //  each, converted at their step. A group's tail past u1 loads u1's row again (a valid address) and skips its step)
  for (int ub = u0; ub <= u1; ub += IAD_KB) {
    IAD_RAW kr[IAD_KB], vr[IAD_KB];
#pragma unroll
    for (int j = 0; j < IAD_KB; ++j) {
      const size_t row = ((size_t)kvh * cap + min(ub + j, u1) % cap) * INK_D;
      kr[j] = IAD_LOADRAW(kc + row);
      vr[j] = IAD_LOADRAW(vc + row);
    }
#pragma unroll
    for (int j = 0; j < IAD_KB; ++j) {
      if (ub + j <= u1) {  // (uniform)
        const IAD_FV kv = IAD_CVT(kr[j]), vv = IAD_CVT(vr[j]);
        IAD_STEP(ub + j, kv, vv)
      }
    }
  }
#else
  for (int u = u0; u <= u1; ++u) {  // (every key of the chunk in order, the same for a sub-group's lanes: uniform)
    const size_t row = ((size_t)kvh * cap + u % cap) * INK_D;
    const IAD_FV kv = IAD_LOADH(kc + row), vv = IAD_LOADH(vc + row);
    IAD_STEP(u, kv, vv)
  }
#endif
#undef IAD_STEP
#undef IAD_RAW
#undef IAD_LOADRAW
#undef IAD_CVT
#undef IAD_LOADH
#undef IAD_FV
  {  // (this sub-group's head: the chunk's partial straight to part)
    __global float* pp = part + (((size_t)t * H + h) * nch + c) * (INK_D + 2);
    if (lane == 0) pp[0] = m, pp[1] = z;
#pragma unroll
    for (int i = 0; i < IAD_V; ++i) pp[2 + lane * IAD_V + i] = acc[i];
  }
}
// ink_attn_dec's chunks merged, a launch of its own after it: one work-item an output (t, h, d), each output's chunks
// in order from the zero sink logit (m 0, z 1), divided, then the sigmoid gate, as ink_attn ends. Until 2026-12-13 the
// last work-group of a (row, KV head) to finish merged inside ink_attn_dec, by a counter; on an A770 it could miss
// parts other threads wrote (#125). The chunks' m / z / acc are read IAD_MB chunks ahead: one chunk's loads at a time,
// ~nch x 8 waits a work-item, were most of the launch on that A770. grid T x H x INK_D, any local size
__kernel void ink_attn_merge(__global const float* part, __global const float* gate, __global float* out, int nch,
                             int n) {
  const int o = get_global_id(0);
  if (o >= n) return;
  const int dd = o % INK_D;
  float mm = 0.0f, zz = 1.0f, aa = 0.0f;  // (the zero sink logit)
  __global const float* pp = part + (size_t)(o / INK_D) * nch * (INK_D + 2);
  for (int c0 = 0; c0 < nch; c0 += IAD_MB, pp += IAD_MB * (INK_D + 2)) {
    float mv[IAD_MB], zv[IAD_MB], av[IAD_MB];
#pragma unroll
    for (int j = 0; j < IAD_MB; ++j)
      if (c0 + j < nch) {
        __global const float* pj = pp + j * (INK_D + 2);
        mv[j] = pj[0], zv[j] = pj[1], av[j] = pj[2 + dd];
      }
#pragma unroll
    for (int j = 0; j < IAD_MB; ++j) {
      if (c0 + j >= nch || zv[j] == 0.0f) continue;  // (past the last chunk; an empty chunk)
      const float zc = zv[j], mc = mv[j], mn = fmax(mm, mc), a = exp(mm - mn), b = exp(mc - mn);
      zz = zz * a + zc * b;
      aa = aa * a + av[j] * b;
      mm = mn;
    }
  }
  out[o] = aa / zz * ink_sigmoid(gate[o]);
}
#endif  // INK_D == 128

// situ on a fused gate-up row pair (any size): out[i] = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb), g and u the
// expert's outputs times its scale (llama: the scale on the matmul's output, before the activation). gu: rows of 2F
// (gate F, then up F) per (token, slot); sc: the experts' gate-up scales (indexed by ids[row]), or has_scale 0
__kernel void ink_situ(__global const float* gu, __global const int* ids, __global const float* sc, int has_scale,
                       __global float* out, int F, int rows, float beta, float lb) {
  const int i = get_global_id(0);
  if (i >= F * rows) return;
  const int row = i / F, f = i % F;
  const float s = has_scale ? sc[ids[row]] : 1.0f;
  const float g = gu[(size_t)row * 2 * F + f] * s, u = gu[(size_t)row * 2 * F + F + f] * s;
  const float a = beta * tanh(g / beta) * ink_sigmoid(g);
  out[i] = a * (lb > 0.0f ? lb * tanh(u / lb) : u);
}

// The experts on their GGUF rows, read exactly (the correctness path, I1.5; the fast one goes through the engine's MoE
// kernels later): out[row][n] = sum_k W_e[n][k] x[row][k], e = ids[row], one work-item per (row, n) (any size). W: the
// tensor's raw bytes, expert e's row n at (e N + n) rb; type 40 NVFP4 (per 16 exactly, as ggml's dequantize_row_nvfp4,
// no per-32 fold), 30 BF16, 8 Q8_0, 0 F32. kv: kvalues_mxfp4 (16 bytes)
inline float ink_ue4m3(uint x) {
  if (x == 0u || x == 0x7Fu) return 0.0f;
  const uint e = (x >> 3) & 15u, m = x & 7u;
  return e == 0u ? ldexp((float)m, -10) : ldexp((float)(8u + m), (int)e - 11);
}
__kernel void ink_expert_mv(__global const uchar* W, int type, ulong rb, int N, int K, __global const int* ids,
                            __global const float* x, int xdiv, __global float* out, int rows,
                            __global const char* kv) {
  const size_t i = get_global_id(0);
  if (i >= (size_t)rows * N) return;
  const int row = (int)(i / N), n = (int)(i % N);
  __global const uchar* w = W + ((size_t)ids[row] * N + n) * rb;
  __global const float* xr = x + (size_t)(row / xdiv) * K;  // (xdiv: rows sharing an input, a token's NU experts)
  float acc = 0.0f;
  if (type == 40) {
    for (int b = 0; b < K / 64; ++b) {
      __global const uchar* p = w + (size_t)b * 36;
      for (int s = 0; s < 4; ++s) {
        const float d = ink_ue4m3(p[s]);
        float part = 0.0f;
        for (int j = 0; j < 8; ++j) {
          const uint c = p[4 + 8 * s + j];
          part += (float)kv[c & 15u] * xr[64 * b + 16 * s + j] + (float)kv[c >> 4] * xr[64 * b + 16 * s + 8 + j];
        }
        acc += d * part;
      }
    }
  } else if (type == 30) {
    __global const ushort* h = (__global const ushort*)w;
    for (int k = 0; k < K; ++k) acc += as_float((uint)h[k] << 16) * xr[k];
  } else if (type == 8) {
    for (int b = 0; b < K / 32; ++b) {
      __global const uchar* p = w + (size_t)b * 34;
      const float d = vload_half(0, (__global const half*)p);
      float part = 0.0f;
      for (int j = 0; j < 32; ++j) part += (float)(char)p[2 + j] * xr[32 * b + j];
      acc += d * part;
    }
  } else {
    __global const float* f = (__global const float*)w;
    for (int k = 0; k < K; ++k) acc += f[k] * xr[k];
  }
  out[i] = acc;
}

// the weighted sum of a token's experts (any size): y[t][i] = sum_k w[t][k] scale[ids[t][k]] de[t][k][i] (llama: the
// down matmul's output times the expert's scale, then times the router weight); scale: per expert, or has_scale 0
__kernel void ink_expert_sum(__global const float* de, __global const int* ids, __global const float* w,
                             __global const float* scale, int has_scale, __global float* y, int E, int NU, int T) {
  const int i = get_global_id(0);
  if (i >= E * T) return;
  const int t = i / E, e = i % E;
  float acc = 0.0f;
  for (int k = 0; k < NU; ++k) {
    const int id = ids[(size_t)t * NU + k];
    acc += w[(size_t)t * NU + k] * (has_scale ? scale[id] : 1.0f) * de[((size_t)t * NU + k) * E + e];
  }
  y[i] = acc;
}

// the router for one token per work-group (explicit local size INK_LS >= NE): sigmoid of the logits, the selection
// adds the bias, the top NU by selection (ties: the lower index, as a stable descending sort), weights
// prob / (sum + 1e-20) x wscale (wscale 0 or 1: none). ids / w: T x NU
__kernel void ink_route(__global const float* logits, __global const float* bias, int has_bias, int NE, int NU,
                        float wscale, __global int* ids, __global float* w) {
  __local float prob[INK_LS];
  __local float sel[INK_LS];
  const int t = get_group_id(0), l = get_local_id(0);
  if (l < NE) {
    prob[l] = ink_sigmoid(logits[(size_t)t * NE + l]);
    sel[l] = prob[l] + (has_bias ? bias[l] : 0.0f);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (l == 0) {
    float sum = 0.0f;
    int pick[64];
    for (int k = 0; k < NU && k < 64; ++k) {
      int best = -1;
      for (int e = 0; e < NE; ++e) {
        bool used = false;
        for (int j = 0; j < k; ++j) used = used || pick[j] == e;
        if (!used && (best < 0 || sel[e] > sel[best])) best = e;
      }
      pick[k] = best;
      sum += prob[best];
    }
    for (int k = 0; k < NU && k < 64; ++k) {
      float wk = prob[pick[k]] / (sum + 1e-20f);
      if (wscale != 0.0f && wscale != 1.0f) wk *= wscale;
      ids[(size_t)t * NU + k] = pick[k];
      w[(size_t)t * NU + k] = wk;
    }
  }
}

// ---- small helpers

// RMS norm with a weight, one work-group per row (explicit local size INK_LS): out[t] = x[t] / rms(x[t]) * w (x rows at
// xstride floats; out rows of E; in place when out == x)
__kernel void ink_rmsnorm(__global const float* x, int xstride, __global const float* w, __global float* out, int E,
                          float eps) {
  __local float red[INK_LS];
  const int t = get_group_id(0), l = get_local_id(0), n = get_local_size(0);
  __global const float* a = x + (size_t)t * xstride;
  float ss = 0.0f;
  for (int i = l; i < E; i += n) ss += a[i] * a[i];
  const float r = rsqrt(ink_wg_sum(ss, red) / (float)E + eps);
  for (int i = l; i < E; i += n) out[(size_t)t * E + i] = a[i] * r * w[i];
}

// (I2 step 1, 2026-11-24) ink_rmsnorm, then the next GEMM's quantization of its rows, in one launch: row m's norm as
// ink_rmsnorm computes it (work-groups of 256, ink_wg_sum), written to out (in place allowed), then its superblocks
// quantized from out as swiglu_quant does (quant_store16, per-32 or per-256 scales by act32); rows >= M_valid quantize
// as zeros and write no f32 row, as quant_rows' pad rows. grid (256, Mp), local (256, 1)
// (the row t of ink_rmsnorm_quant, shared with ink_rmsnorm_quant3: the same code either way)
inline void ink_rnq_row(int t, __global const float* x, int xstride, __global const float* w, __global float* out,
                        int E, float eps, int M, int M_valid, __global char* aq, __global float* asc,
                        __global ushort* absum, int act32, __local float* red) {
  const int l = get_local_id(0), n = get_local_size(0), lane = get_sub_group_local_id();
  const bool valid = t < M_valid;
  __global const float* a = x + (size_t)t * xstride;
  __global float* gr = out + (size_t)t * E;
#ifdef INK_E  // (as ink_r2q_row's)
  float r = 0.0f;
  if (valid) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < INK_E; i += 256) ss += a[i + l] * a[i + l];
    r = rsqrt(ink_sum_first(ss, red) / (float)E + eps);
  }
#else
  if (valid) {  // (the work-group's own row: the same branch for all of it)
    float ss = 0.0f;
    for (int i = l; i < E; i += n) ss += a[i] * a[i];
    const float r = rsqrt(ink_wg_sum(ss, red) / (float)E + eps);
    for (int i = l; i < E; i += n) gr[i] = a[i] * r * w[i];
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
#endif
  for (int s = get_sub_group_id(); s < E / 256; s += get_num_sub_groups()) {
    float v[16];
    if (!valid) {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    } else {
#ifdef INK_E
      const int i = s * 256 + 16 * lane;
      ink_norm16(a + i, w + i, r, gr + i, v);
#else
      const float16 g = vload16(0, gr + s * 256 + 16 * lane);
      const float gv[16] = {g.s0, g.s1, g.s2, g.s3, g.s4, g.s5, g.s6, g.s7, g.s8, g.s9, g.sa, g.sb, g.sc, g.sd, g.se, g.sf};
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = gv[i];
#endif
    }
    quant_store16(v, s, t, M, E, aq, asc, absum, act32);
  }
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_rmsnorm_quant(__global const float* x, int xstride, __global const float* w, __global float* out, int E,
                                float eps, int M, int M_valid, __global char* aq, __global float* asc,
                                __global ushort* absum, int act32) {
  __local float red[INK_LS + 1];
  ink_rnq_row(get_group_id(1), x, xstride, w, out, E, eps, M, M_valid, aq, asc, absum, act32, red);
}
// (2026-12-14: three inputs' norms in one launch, grid (256, 3 M): work-groups [c M, (c + 1) M) input c's rows into
//  its own out / aq / asc / absum (the sources may be the same buffer: they are only read);
//  each row as in ink_rmsnorm_quant)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ink_rmsnorm_quant3(__global const float* x0, __global const float* w0, __global float* out0,
                                 __global char* aq0, __global float* asc0, __global ushort* absum0,
                                 __global const float* x1, __global const float* w1, __global float* out1,
                                 __global char* aq1, __global float* asc1, __global ushort* absum1,
                                 __global const float* x2, __global const float* w2, __global float* out2,
                                 __global char* aq2, __global float* asc2, __global ushort* absum2, int xstride, int E,
                                 float eps, int M, int M_valid, int act32) {
  __local float red[INK_LS + 1];
  const int g = get_group_id(1), c = g / M, t = g % M;
  if (c == 0) ink_rnq_row(t, x0, xstride, w0, out0, E, eps, M, M_valid, aq0, asc0, absum0, act32, red);
  else if (c == 1) ink_rnq_row(t, x1, xstride, w1, out1, E, eps, M, M_valid, aq1, asc1, absum1, act32, red);
  else ink_rnq_row(t, x2, xstride, w2, out2, E, eps, M, M_valid, aq2, asc2, absum2, act32, red);
}

// out = a + b, element-wise (any size; in place allowed)
__kernel void ink_add(__global const float* a, __global const float* b, __global float* out, int n) {
  const int i = get_global_id(0);
  if (i < n) out[i] = a[i] + b[i];
}

// out[t] = src[t][j] of a [T][nq][E] mix output (any size)
__kernel void ink_take(__global const float* src, int nq, int j, __global float* out, int E, int T) {
  const int i = get_global_id(0);
  if (i >= E * T) return;
  out[i] = src[((size_t)(i / E) * nq + j) * E + i % E];
}

// y[t][n] = sum_k W[n][k] x[t][k] with an f32 W (any size; one work-item per (t, n)): the matrices whose shapes the
// int8 GEMM does not take (N not a multiple of 16 or K of 256: the sinks' 24 rows, the controllers' rank-64 inputs)
// and the router, kept f32 as llama.cpp keeps it (expert_router_f32)
// (I2 step 2, 2026-11-24) the same product with one 16-lane sub-group per output: the lanes take every 16th value of
// the row and the sub-group sums their parts (sub_group_reduce_add). Another order of the sums than ink_mm_f32's: KL,
// not bit for bit. For the few-row matrices (the 24-row sinks, the 128-row router), where one work-item per output left
// the GPU nearly idle: 24 / 128 work-items each running 2,304 multiply-adds in a row. grid: N T 16 (rounded up to the
// work-group), local 64
// (-DMROUTE, the router's one token: the experts' routing after the logits, moe.cl's mroute block in front)
// (-DINK_F32_AHEAD, 2026-12-27: the whole row and its input asked for before the loop, which then waits for memory once
//  and not once a step; and block reads, where a lane gets the same every 16th value. The same sum bit for bit)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink_mm_f32_sg(__global const float* W, __global const float* x, __global float* y, int N, int K,
                            int T MR_ARG) {
  const int o = get_global_id(0) / 16, lane = get_sub_group_local_id();
  if (o >= N * T) return;  // (a whole sub-group: o is the same for its 16 lanes)
  const int t = o / N, n = o % N;
  __global const float* w = W + (size_t)n * K;
  __global const float* xr = x + (size_t)t * K;
  float acc = 0.0f;
  int k = lane;
#if defined(INK_F32_AHEAD) && defined(cl_intel_subgroup_buffer_prefetch)
#pragma unroll 4
  for (int p = 0; p + 128 <= K; p += 128) {
    intel_sub_group_block_prefetch_ui8((__global const uint*)(w + p));
    intel_sub_group_block_prefetch_ui8((__global const uint*)(xr + p));
  }
#endif
  // (2026-12-12: 16 steps' loads issued before their multiply-adds, which stay in the same order: the same sum bit for
  //  bit. One load at a time was the time: ~60 us a launch on an A770 for its 24 or 128 outputs; 8 steps: 18 us)
  for (; k + 15 * 16 < K; k += 16 * 16) {
#ifdef INK_F32_AHEAD
    __global const uint* wb = (__global const uint*)(w + (k - lane));
    __global const uint* xb = (__global const uint*)(xr + (k - lane));
    float8 wv[2], xv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      wv[h] = as_float8(intel_sub_group_block_read8(wb + h * 128));
      xv[h] = as_float8(intel_sub_group_block_read8(xb + h * 128));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      acc += wv[h].s0 * xv[h].s0;
      acc += wv[h].s1 * xv[h].s1;
      acc += wv[h].s2 * xv[h].s2;
      acc += wv[h].s3 * xv[h].s3;
      acc += wv[h].s4 * xv[h].s4;
      acc += wv[h].s5 * xv[h].s5;
      acc += wv[h].s6 * xv[h].s6;
      acc += wv[h].s7 * xv[h].s7;
    }
#else
    float wv[16], xv[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) wv[u] = w[k + u * 16], xv[u] = xr[k + u * 16];
#pragma unroll
    for (int u = 0; u < 16; ++u) acc += wv[u] * xv[u];
#endif
  }
  for (; k < K; k += 16) acc += w[k] * xr[k];
  acc = sub_group_reduce_add(acc);
  if (lane == 0) y[o] = acc;
  MR_EPI(y, o, 1)
}
__kernel void ink_mm_f32(__global const float* W, __global const float* x, __global float* y, int N, int K, int T) {
  const int i = get_global_id(0);
  if (i >= N * T) return;
  const int t = i / N, n = i % N;
  __global const float* w = W + (size_t)n * K;
  __global const float* xr = x + (size_t)t * K;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += w[k] * xr[k];
  y[i] = acc;
}

// the logits past the vocabulary (the head's padding rows, 201,024 for 200,058 tokens) to -inf, so that nothing samples
// them (llama.cpp drops them); rows of nl logits (any size)
__kernel void ink_mask_logits(__global float* logits, int nl, int nv, int rows) {
  const int i = get_global_id(0), pad = nl - nv;
  if (i >= pad * rows) return;
  logits[(size_t)(i / pad) * nl + nv + i % pad] = -INFINITY;
}

// ---- DSpark drafting (I2 step 6, docs/inkling2.md "DSpark drafting: design"; zero/engine_dspark.h)

// the conv states after a verification pass: each (state, its saved inputs) entry moved on by the first `rows` of the
// pass's inputs, as ink_conv_state would have moved it by those rows alone (in place, ascending, reads only entries
// not yet written). One launch for every visit's four states: grid (max C rounded, entries); tab: (state offset, save
// offset, C) per entry, in floats of the two arenas
__kernel void ink_conv_commit(__global float* states, __global const float* saves, __global const int* tab, int n,
                              int rows, int NC) {
  const int c = get_global_id(0), e = get_global_id(1);
  if (e >= n) return;
  const int C = tab[3 * e + 2];
  if (c >= C) return;
  __global float* s = states + tab[3 * e] + (size_t)c * (NC - 1);
  __global const float* cur = saves + tab[3 * e + 1];
  for (int k = 0; k < NC - 1; ++k) {
    const int tt = rows - (NC - 1) + k;
    s[k] = tt >= 0 ? cur[(size_t)tt * C + c] : s[k + rows];
  }
}

// rows 1 .. B-1 of the draft block: the mask embedding (row 0, the anchor, is written by the host)
// (mrows: mask's rows, 1 (every slot the one row) or B - 1 (slot k > 0 its row k - 1: the DSpark file's second layout))
__kernel void dsp_block_init(__global float* x, __global const float* mask, int E, int B, int mrows) {
  const int i = get_global_id(0);
  if (i >= E * (B - 1)) return;
  x[(size_t)E + i] = mask[mrows > 1 ? i : i % E];
}

// a head's RMS norm (weights w, eps) and its rotary position (NeoX halves, theta = pos base^(-2i / D)) in the
// work-group (INK_D items, one per value); returns this item's value
inline float dsp_norm_rope1(float v, __global const float* w, int pos, float eps, float base, __local float* red,
                            __local float* y) {
  const int d = get_local_id(0), h2 = INK_D / 2;
  const float ss = ink_wg_sum(v * v, red);
  y[d] = v * rsqrt(ss / (float)INK_D + eps) * w[d];
  barrier(CLK_LOCAL_MEM_FENCE);
  const int i = d < h2 ? d : d - h2;
  const float th = (float)pos * pow(base, -2.0f * (float)i / (float)INK_D), cs = cos(th), sn = sin(th);
  const float o = d < h2 ? y[d] * cs - y[d + h2] * sn : y[d] * cs + y[d - h2] * sn;
  barrier(CLK_LOCAL_MEM_FENCE);
  return o;
}
// q or k rows of the block in place: [rows][nh][D], row r at position pos0 + r; one work-group of INK_D per (row, head)
__kernel void dsp_qk(__global float* x, int nh, __global const float* w, int pos0, float eps, float base) {
  __local float red[INK_D], y[INK_D];
  const int g = get_group_id(0), r = g / nh, d = get_local_id(0);
  __global float* p = x + (size_t)g * INK_D;
  p[d] = dsp_norm_rope1(p[d], w, pos0 + r, eps, base, red, y);
}
// the context's K (normed, rotated) and V of `rows` committed tokens into a layer's f16 cache, at (pos0 + r) % cap
__kernel void dsp_kv_store(__global const float* kk, __global const float* vv, int nkv, __global const float* w,
                           int pos0, float eps, float base, __global half* kc, __global half* vc, int cap) {
  __local float red[INK_D], y[INK_D];
  const int g = get_group_id(0), r = g / nkv, h = g % nkv, d = get_local_id(0);
  const float k = dsp_norm_rope1(kk[(size_t)g * INK_D + d], w, pos0 + r, eps, base, red, y);
  const size_t o = ((size_t)h * cap + (pos0 + r) % cap) * INK_D + d;
  vstore_half(k, o, kc);
  vstore_half(vv[(size_t)g * INK_D + d], o, vc);
}
// the block's attention, one work-group of INK_D per (row, head): its keys the context's cn - clo cached ones (u % cap)
// and the block's B rows, every row seeing all of them (not causal), scale 1 / sqrt(D); online softmax over tiles of
// INK_D keys, as ink_attn
__kernel void dsp_attn(__global const float* q, __global const float* kb, __global const float* vb,
                       __global const half* kc, __global const half* vc, int cap, int clo, int cn,
                       __global float* out, int H, int HKV, int B) {
  __local float qs[INK_D], p[INK_D], red[INK_D];
  const int g = get_group_id(0), t = g / H, h = g % H, kvh = h / (H / HKV), d = get_local_id(0);
  qs[d] = q[((size_t)t * H + h) * INK_D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nctx = cn - clo, nk = nctx + B;
  const float inv = rsqrt((float)INK_D);
  float m = -INFINITY, z = 0.0f, acc = 0.0f;
  for (int base = 0; base < nk; base += INK_D) {
    const int j = base + d;
    float s = -INFINITY;
    if (j < nk) {
      float dot = 0.0f;
      if (j < nctx) {
        __global const half* kr = kc + ((size_t)kvh * cap + (clo + j) % cap) * INK_D;
        for (int i = 0; i < INK_D; ++i) dot += qs[i] * vload_half(i, kr);
      } else {
        __global const float* kr = kb + ((size_t)(j - nctx) * HKV + kvh) * INK_D;
        for (int i = 0; i < INK_D; ++i) dot += qs[i] * kr[i];
      }
      s = dot * inv;
    }
    const float mt = ink_wg_max(s, red);
    const float mn = fmax(m, mt), corr = m == -INFINITY ? 0.0f : exp(m - mn);
    const float e = j < nk ? exp(s - mn) : 0.0f;
    p[d] = e;
    z = z * corr + ink_wg_sum(e, red);
    acc *= corr;
    const int n = min(INK_D, nk - base);
    for (int k = 0; k < n; ++k) {
      const int jj = base + k;
      const float v = jj < nctx ? vload_half(((size_t)kvh * cap + (clo + jj) % cap) * INK_D + d, vc)
                                : vb[((size_t)(jj - nctx) * HKV + kvh) * INK_D + d];
      acc += p[k] * v;
    }
    m = mn;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  out[((size_t)t * H + h) * INK_D + d] = acc / z;
}
// the taps' mix of a row: out[r] = RMS(sum_t f[t] tap_t[r0 + r], w), f the fuse row (softmaxed at load); taps at
// tstride floats apart, rows of E. One work-group of 256 per row
__kernel void dsp_mix(__global const float* taps, int ntap, long tstride, int r0, __global const float* f,
                      __global const float* w, __global float* out, int E, float eps) {
  __local float red[INK_LS];
  const int r = get_group_id(0), l = get_local_id(0), n = get_local_size(0);
  float ss = 0.0f;
  for (int i = l; i < E; i += n) {
    float v = 0.0f;
    for (int t = 0; t < ntap; ++t) v += f[t] * taps[(size_t)t * tstride + (size_t)(r0 + r) * E + i];
    out[(size_t)r * E + i] = v;
    ss += v * v;
  }
  const float rs = rsqrt(ink_wg_sum(ss, red) / (float)E + eps);
  for (int i = l; i < E; i += n) out[(size_t)r * E + i] = out[(size_t)r * E + i] * rs * w[i];
}
// the Markov head's input: z = [state (R), markov_w1[last] (R), h (E), f (E)]
__kernel void dsp_cat(__global float* z, __global const float* state, __global const float* w1, __global const float* h,
                      __global const float* f, int R, int E) {
  const int i = get_global_id(0);
  if (i >= 2 * (R + E)) return;
  z[i] = i < R ? state[i] : i < 2 * R ? w1[i - R] : i < 2 * R + E ? h[i - 2 * R] : f[i - 2 * R - E];
}
// its gates (g: joint_proj z, b its bias): keep = sigmoid, update = tanh, latent = tanh; state = keep state +
// (1 - keep) update
__kernel void dsp_gate(__global const float* g, __global const float* b, __global float* state, __global float* lat,
                       int R) {
  const int i = get_global_id(0);
  if (i >= R) return;
  const float keep = 1.0f / (1.0f + exp(-(g[i] + b[i])));
  const float upd = tanh(g[R + i] + b[R + i]);
  lat[i] = tanh(g[2 * R + i] + b[2 * R + i]);
  state[i] = keep * state[i] + (1.0f - keep) * upd;
}
// ---- the chain on the GPU (2026-11-24): the head folded into hidden_out at load (F = lm_head hidden_out, V x R f16;
//  fb = lm_head b_h), each row's top-K candidates of its base logits, then per row the candidates' corrections
//  F[c] . latent + fb[c] and their argmax, which also fetches markov_w1[argmax] for the next row: no host wait a row

// F[c][r0 + j] = rows[j][c] (the head's outputs for columns r0 .. r0 + m - 1 of hidden_out), f16
__kernel void dsp_fold(__global const float* rows, int nl, int r0, int m, __global half* F, int R, int V) {
  const int i = get_global_id(0);
  if (i >= V * m) return;
  const int c = i / m, j = i % m;
  vstore_half(rows[(size_t)j * nl + c], (size_t)c * R + r0 + j, F);
}
// markov_w1[tok] (f16 rows of R) into w1row (f32)
__kernel void dsp_w1_gather(int tok, __global const half* w1, __global float* w1row, int R) {
  const int r = get_global_id(0);
  if (r < R) w1row[r] = vload_half((size_t)tok * R + r, w1);
}
// each row's K largest logits among the first nv (one work-group of 256 a row): every lane its DSP_TL largest of a
// strided share, then a bitonic sort of the 256 DSP_TL in local memory; values un-capped (cap tanh(x / cap) is the
// head's softcap: x = cap atanh(v / cap)), indices -1 past the candidates found. A candidate list, not exact: a lane
// holding more than DSP_TL of a row's top K would lose some (drafts only)
#define DSP_TL 8
#define DSP_TN (256 * DSP_TL)
__kernel void dsp_topk(__global const float* lg, int nl, int nv, float cap, int K, __global int* idx,
                       __global float* val) {
  __local float sv[DSP_TN];
  __local int si[DSP_TN];
  const int row = get_group_id(0), l = get_local_id(0);
  __global const float* x = lg + (size_t)row * nl;
  float tv[DSP_TL];
  int ti[DSP_TL];
  for (int k = 0; k < DSP_TL; ++k) tv[k] = -INFINITY, ti[k] = -1;
  for (int c = l; c < nv; c += 256) {
    const float v = x[c];
    if (!(v > tv[DSP_TL - 1])) continue;
    int k = DSP_TL - 1;
    while (k > 0 && tv[k - 1] < v) { tv[k] = tv[k - 1]; ti[k] = ti[k - 1]; --k; }
    tv[k] = v;
    ti[k] = c;
  }
  for (int k = 0; k < DSP_TL; ++k) sv[l * DSP_TL + k] = tv[k], si[l * DSP_TL + k] = ti[k];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int size = 2; size <= DSP_TN; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int t = l; t < DSP_TN / 2; t += 256) {
        const int i = 2 * stride * (t / stride) + t % stride, j = i + stride;
        const bool up = (i & size) == 0;  // (the last pass: every pair up, so the whole list descending)
        const float a = sv[i], b = sv[j];
        if (up ? a < b : a > b) {
          sv[i] = b, sv[j] = a;
          const int q = si[i];
          si[i] = si[j], si[j] = q;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  for (int k = l; k < K; k += 256) {
    const float v = sv[k];
    val[(size_t)row * K + k] = cap > 0.0f && v > -INFINITY ? cap * atanh(clamp(v / cap, -0.999999f, 0.999999f)) : v;
    idx[(size_t)row * K + k] = si[k];
  }
}
// row `row`'s draft: its K candidates' corrected logits (base + F[c] . lat + fb[c]), the argmax (the lowest k on a tie,
// the larger base logit), written to ids[row], and markov_w1[that token] into w1row. One work-group of 64 (K <= 64)
__kernel void dsp_select(__global const int* idx, __global const float* val, int row, int K, __global const half* F,
                         int R, __global const float* fb, __global const float* lat, __global int* ids,
                         __global const half* w1, __global float* w1row) {
  __local float bv[64];
  __local int bc[64], bk[64];
  const int k = get_local_id(0);
  float v = -INFINITY;
  int c = -1;
  if (k < K) {
    c = idx[(size_t)row * K + k];
    if (c >= 0) {
      float s = val[(size_t)row * K + k] + fb[c];
      for (int r = 0; r < R; ++r) s += vload_half((size_t)c * R + r, F) * lat[r];
      v = s;
    }
  }
  bv[k] = v, bc[k] = c, bk[k] = k;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1) {
    if (k < s) {
      const bool take = bv[k + s] > bv[k] || (bv[k + s] == bv[k] && bk[k + s] < bk[k]);
      if (take) bv[k] = bv[k + s], bc[k] = bc[k + s], bk[k] = bk[k + s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const int best = bc[0] < 0 ? 0 : bc[0];
  if (k == 0) ids[row] = best;
  for (int r = k; r < R; r += 64) w1row[r] = vload_half((size_t)best * R + r, w1);
}
// a tensor split's row `row` (Engine::dsp_draft_split): each of the K candidates' corrected logit as dsp_select scores
// it, on the GPU holding its vocabulary row (idx: that row here, -1 another GPU's: -INFINITY); the host picks the best
__kernel void dsp_score(__global const int* idx, __global const float* val, int row, int K, __global const half* F,
                        int R, __global const float* fb, __global const float* lat, __global float* score) {
  const int k = get_global_id(0);
  if (k >= K) return;
  const int c = idx[(size_t)row * K + k];
  float v = -INFINITY;
  if (c >= 0) {
    float s = val[(size_t)row * K + k] + fb[c];
    for (int r = 0; r < R; ++r) s += vload_half((size_t)c * R + r, F) * lat[r];
    v = s;
  }
  score[k] = v;
}

// u = u + b (+ h where has_h): the correction's vector, hidden_out lat + its bias (+ the row's own h: the exact chain)
__kernel void dsp_addb(__global float* u, __global const float* b, __global const float* h, int has_h, int E) {
  const int i = get_global_id(0);
  if (i >= E) return;
  u[i] = u[i] + b[i] + (has_h ? h[i] : 0.0f);
}
