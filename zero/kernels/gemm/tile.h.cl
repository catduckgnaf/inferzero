// The shared tile functions (docs/design-shared-gemm.md 3.6; Phase 2 item 5, slice 5, 2026-12-05): the pieces the
// attention and chunked DeltaNet kernels had each written for themselves, in one place.
//   - the online softmax's step over a tile (TILE_SM_STEP) and its exp2 (TILE_EXP2);
//   - P quantized to 8 bits and packed for DP4a (tile_pack_p, tile_p_quant, tile_pv4, TILE_PDOT);
//   - the 8-row reductions over a sub-group and P's 8-row A operand (tile_rmax8, tile_rsum8, tile_p_pair);
//   - the DPAS products: int8 / u8 x int8 at 4 and 8 rows, f16 at 16 and 8 lanes, with their emulation by shuffles
//     (-DTILE_EMU, or the kernels' own -DATTN_XMX_EMU / -DGDN_XMX_EMU), and f16's hi / lo split.
// Each is the code it replaces, the same operations in the same order: the kernels' results are bit for bit what they
// were. Put in front of the kernels that use it: an ops part before ops_attn.cl (zero/clrt.h KernelParts::kOps), and
// in front of attn_x.cl, attn_fx.cl and gdn_x.cl (zero/engine_setup.h kernel()). Kernels that use it: attn_q8, attn_ps,
// attn_split, attn_decode, attn_dsplit (ops_attn.cl), attn_q8 on XMX (attn_x.cl), attn_fx, gdn_chunk_x / _x8.
// Not here yet: the 2D block loads, the register-tile accumulation of the GEMMs, the tile sizes from the planner.
#ifndef TILE_H_CL
#define TILE_H_CL
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#if defined(ATTN_XMX_EMU) || defined(GDN_XMX_EMU)
#define TILE_EMU
#endif

// ---- the online softmax

#define TILE_EXP2 native_exp2
// One row's online-softmax step over a 16-key tile (lane = key). Scores are in the log2 domain (log2(e) is folded into
// the q scales). The row's ND output values o[0..ND) and its sum lp are rescaled only when the running max mx grows (a
// uniform branch). Leaves pk = this key's weight relative to the running max (0 for an invalid key) and pb = exp2(tile
// max - running max) >= pk, the bound P is quantized against. sv: this lane's score, -INFINITY for an invalid key.
#define TILE_SM_STEP(mx, lp, o, ND, pk, pb, sv, valid)                                  \
  {                                                                                     \
    const float tm_ = sub_group_reduce_max(sv);                                         \
    if (tm_ > (mx)) {                                                                   \
      const float corr_ = TILE_EXP2((mx) - tm_);                                        \
      (lp) *= corr_;                                                                    \
      _Pragma("unroll") for (int i_ = 0; i_ < (ND); ++i_) (o)[i_] *= corr_;             \
      (mx) = tm_;                                                                       \
    }                                                                                   \
    (pk) = (valid) ? TILE_EXP2((sv) - (mx)) : 0.0f;                                     \
    (lp) += (pk);                                                                       \
    (pb) = TILE_EXP2(tm_ - (mx));                                                       \
  }

// ---- P for the P . V product on DP4a

// P is quantized to 0..255 (unsigned x signed DP4a) or, with -DP7, to 0..127 (signed DP4a).
#ifdef P7
#define TILE_PQMAX 127.0f
#define TILE_PDOT(p, v) dot_4x8packed_ss_int(p, v)
#define TILE_PDOT_ACC(p, v, a) dot_acc_sat_4x8packed_ss_int(p, v, a)
#else
#define TILE_PQMAX 255.0f
#define TILE_PDOT(p, v) dot_4x8packed_us_int(p, v)
#define TILE_PDOT_ACC(p, v, a) dot_acc_sat_4x8packed_us_int(p, v, a)
#endif
// Packs P (lane = key, values 0..255) of a 16-key tile into 4 words held by every lane: word w = keys 4w..4w+3.
inline uint4 tile_pack_p(int q) {
  uint x = (uint)(q & 0xFF) << (8 * (get_sub_group_local_id() & 3));
  x |= intel_sub_group_shuffle_xor(x, 1);
  x |= intel_sub_group_shuffle_xor(x, 2);
  return (uint4)(intel_sub_group_shuffle(x, 0), intel_sub_group_shuffle(x, 4), intel_sub_group_shuffle(x, 8),
                 intel_sub_group_shuffle(x, 12));
}
// P x this key's V scale quantized against the row's bound pm (tile max weight x the tile's largest V scale), packed
inline uint4 tile_p_quant(float pk, float vs, float pm) {
  return tile_pack_p(convert_int_rte(pk * vs * (pm > 0.0f ? TILE_PQMAX / pm : 0.0f)));
}
// one output dim's P . V over the tile's 16 keys: P's 4 words (tile_pack_p) against the dim's 4 V words
inline int tile_pv4(uint4 p, uint4 v) {
  int a = TILE_PDOT(p.x, v.x);
  a += TILE_PDOT(p.y, v.y);
  a += TILE_PDOT(p.z, v.z);
  a += TILE_PDOT(p.w, v.w);
  return a;
}

#ifdef V4R
// ---- ARC_KV_V4R: the int8 cache's V in 4 bits (written by ops_attn.cl attn_prep -DV4R)
// A V block holds 8 bytes per dim for its 16 keys (one uint2 a dim, half of the int8 block's uint4): byte b (0..7)
// holds key b in its low nibble and key b + 8 in its high nibble, each as the code n = q + 8 of a value q in -7..7
// (15 levels; code 0, -8, is never written). The readers turn a dim's uint2 (x, y) back into the int8 block's uint4
// (word w = keys 4w..4w+3, byte j = key 4w + j) as they load it, so every DP4a / DPAS product after the load is the
// int8 one: word 0 = keys 0-3 = the low nibbles of x, word 1 = keys 4-7 = the low nibbles of y, word 2 = keys 8-11 =
// the high nibbles of x, word 3 = keys 12-15 = the high nibbles of y.
// V4R_L: each byte's low nibble n to the signed byte n - 8. n + 0x78 stays below 0x100 (no carry into the next byte),
// and flipping bit 7 of 0x78 + n gives n - 8 in two's complement (n < 8: 0xF8..0xFF; n >= 8: 0x00..0x07).
#define V4R_L(w) ((((w) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u)
#define V4R_H(w) V4R_L((w) >> 4)
#define V4R_UNPACK(u2) ((uint4)(V4R_L((u2).x), V4R_L((u2).y), V4R_H((u2).x), V4R_H((u2).y)))
#endif

// ---- 8 rows a sub-group (a DPAS's rows)

// The 8 rows' reduction over the 16 lanes at once (a transposing butterfly: 4 + 2 + 1 + 1 shuffles, then 8 to give
// every lane all rows; 8 separate sub-group reductions take ~32). After the butterfly lane l holds row (l >> 1)'s result.
#define TILE_RED8_DEF(name, OP)                                                                   \
  inline float8 name(float8 v) {                                                                \
    const uint l = get_sub_group_local_id();                                                    \
    const bool b3 = (l & 8) != 0, b2 = (l & 4) != 0, b1 = (l & 2) != 0;                         \
    float c[4], d[2];                                                                           \
    c[0] = OP(b3 ? v.s4 : v.s0, intel_sub_group_shuffle_xor(b3 ? v.s0 : v.s4, 8));             \
    c[1] = OP(b3 ? v.s5 : v.s1, intel_sub_group_shuffle_xor(b3 ? v.s1 : v.s5, 8));             \
    c[2] = OP(b3 ? v.s6 : v.s2, intel_sub_group_shuffle_xor(b3 ? v.s2 : v.s6, 8));             \
    c[3] = OP(b3 ? v.s7 : v.s3, intel_sub_group_shuffle_xor(b3 ? v.s3 : v.s7, 8));             \
    d[0] = OP(b2 ? c[2] : c[0], intel_sub_group_shuffle_xor(b2 ? c[0] : c[2], 4));             \
    d[1] = OP(b2 ? c[3] : c[1], intel_sub_group_shuffle_xor(b2 ? c[1] : c[3], 4));             \
    float e = OP(b1 ? d[1] : d[0], intel_sub_group_shuffle_xor(b1 ? d[0] : d[1], 2));          \
    e = OP(e, intel_sub_group_shuffle_xor(e, 1));                                               \
    return (float8)(intel_sub_group_shuffle(e, 0), intel_sub_group_shuffle(e, 2), intel_sub_group_shuffle(e, 4), \
                    intel_sub_group_shuffle(e, 6), intel_sub_group_shuffle(e, 8), intel_sub_group_shuffle(e, 10), \
                    intel_sub_group_shuffle(e, 12), intel_sub_group_shuffle(e, 14));             \
  }
#define TILE_ADD(a, b) ((a) + (b))
TILE_RED8_DEF(tile_rmax8, fmax)
TILE_RED8_DEF(tile_rsum8, TILE_ADD)
// rows r, r + 1 of P (lane = key, 0..255) of two 16-key blocks, as A operand halves: lane l < 8 keys 2l, 2l + 1 of
// block 0, lanes 8..15 keys 2(l - 8), 2(l - 8) + 1 of block 1; low byte the even key, row r in the low 16 bits
inline uint tile_p_pair(int a0, int b0, int a1, int b1, int lane) {
  const uint w0 = (uint)a0 | ((uint)b0 << 16), w1 = (uint)a1 | ((uint)b1 << 16);
  const uint e0 = w0 | (intel_sub_group_shuffle_xor(w0, 1) << 8), e1 = w1 | (intel_sub_group_shuffle_xor(w1, 1) << 8);
  const int src = (2 * lane) & 15;
  const uint g0 = intel_sub_group_shuffle(e0, src), g1 = intel_sub_group_shuffle(e1, src);
  return lane < 8 ? g0 : g1;
}

// ---- DPAS

// int8 / u8 x int8, 16 lanes, k = 32: tile_i8_r4 / tile_u8_r4 at 4 rows (a: short4 / ushort4), tile_i8_r8 / tile_u8_r8
// at 8 (short8 / ushort8). b: lane n = column n, its 32 values as 8 words; the result: component r = row r, lane =
// column. Integer sums: exact, as DP4a's.
#ifdef TILE_EMU
// (the 4-row forms emulated: a: lane l holds row r's values 2l (low byte), 2l + 1 (high). Each lane's two bytes are
//  taken apart before they are shuffled, as whole ints: a shuffled word shifted by 8 * (k & 1) in the unrolled loop
//  gave wrong sums on the 125H's GPU compiler (2026-11-09: every output of attn_q8's check apart), while the CPU's
//  OpenCL got it right; split first, both agree)
inline int4 tile_i8_r4(short4 a, int8 b, int4 acc) {
  const int bw[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  int c[4] = {acc.x, acc.y, acc.z, acc.w};
  const int a0[4] = {(int)(char)(a.x & 0xFF), (int)(char)(a.y & 0xFF), (int)(char)(a.z & 0xFF), (int)(char)(a.w & 0xFF)};
  const int a1[4] = {(int)(char)((a.x >> 8) & 0xFF), (int)(char)((a.y >> 8) & 0xFF), (int)(char)((a.z >> 8) & 0xFF),
                     (int)(char)((a.w >> 8) & 0xFF)};
#pragma unroll
  for (int p = 0; p < 16; ++p) {  // (values 2p, 2p + 1: lane p's low and high byte)
    const int b0 = (int)(char)(bw[(2 * p) >> 2] >> (8 * ((2 * p) & 3)));
    const int b1 = (int)(char)(bw[(2 * p + 1) >> 2] >> (8 * ((2 * p + 1) & 3)));
#pragma unroll
    for (int r = 0; r < 4; ++r) c[r] += intel_sub_group_shuffle(a0[r], p) * b0 + intel_sub_group_shuffle(a1[r], p) * b1;
  }
  return (int4)(c[0], c[1], c[2], c[3]);
}
inline int4 tile_u8_r4(ushort4 a, int8 b, int4 acc) {
  const int bw[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  int c[4] = {acc.x, acc.y, acc.z, acc.w};
  const int a0[4] = {a.x & 0xFF, a.y & 0xFF, a.z & 0xFF, a.w & 0xFF};
  const int a1[4] = {(a.x >> 8) & 0xFF, (a.y >> 8) & 0xFF, (a.z >> 8) & 0xFF, (a.w >> 8) & 0xFF};
#pragma unroll
  for (int p = 0; p < 16; ++p) {
    const int b0 = (int)(char)(bw[(2 * p) >> 2] >> (8 * ((2 * p) & 3)));
    const int b1 = (int)(char)(bw[(2 * p + 1) >> 2] >> (8 * ((2 * p + 1) & 3)));
#pragma unroll
    for (int r = 0; r < 4; ++r) c[r] += intel_sub_group_shuffle(a0[r], p) * b0 + intel_sub_group_shuffle(a1[r], p) * b1;
  }
  return (int4)(c[0], c[1], c[2], c[3]);
}
// (8 rows: two 4-row halves)
inline int8 tile_i8_r8(short8 a, int8 b, int8 acc) {
  return (int8)(tile_i8_r4(a.lo, b, acc.lo), tile_i8_r4(a.hi, b, acc.hi));
}
#else
#define tile_i8_r4(a, b, acc) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (acc))
#define tile_u8_r4(a, b, acc) intel_sub_group_u8_i8_matrix_mad_k32((a), (b), (acc))
#define tile_i8_r8(a, b, acc) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (acc))
#define tile_u8_r8(a, b, acc) intel_sub_group_u8_i8_matrix_mad_k32((a), (b), (acc))
#endif
// int8 x int8 at 8 lanes, k = 32, 8 rows (a: int8, component r = row r, lane l = its values 4l .. 4l + 3; b: lane n =
// column n). Emulated with -DDBG_NOBCAST a wrong one, which a start check must refuse
#ifdef TILE_EMU
inline int tile_i8_sg8_row(uint a, int8 b, int acc) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
#ifdef DBG_NOBCAST
    acc += dot_4x8packed_ss_int(a, (uint)((int*)&b)[k]);
#else
    acc += dot_4x8packed_ss_int(intel_sub_group_shuffle(a, k), (uint)((int*)&b)[k]);
#endif
  }
  return acc;
}
inline int8 tile_i8_sg8(int8 a, int8 b, int8 c) {
  return (int8)(tile_i8_sg8_row((uint)a.s0, b, c.s0), tile_i8_sg8_row((uint)a.s1, b, c.s1),
                tile_i8_sg8_row((uint)a.s2, b, c.s2), tile_i8_sg8_row((uint)a.s3, b, c.s3),
                tile_i8_sg8_row((uint)a.s4, b, c.s4), tile_i8_sg8_row((uint)a.s5, b, c.s5),
                tile_i8_sg8_row((uint)a.s6, b, c.s6), tile_i8_sg8_row((uint)a.s7, b, c.s7));
}
inline int8 tile_i8u8_sg8(int8 a, uint8 b, int8 c) {  // (b unsigned)
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int k = 0; k < 8; ++k)
      ((int*)&c)[r] += dot_4x8packed_su_int(intel_sub_group_shuffle((uint)((int*)&a)[r], k), ((uint*)&b)[k]);
  return c;
}
#else
#define tile_i8_sg8(a, b, acc) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (acc))
#define tile_i8u8_sg8(a, b, acc) intel_sub_group_i8_u8_matrix_mad_k32((a), (b), (acc))
#endif

// f16 x f16, f32 sums, k = 16, 8 rows: tile_f16_r8 at 16 lanes (a: short8, lane l = A[r][l] in component r; b: lane n =
// column n, its 16 values as 8 half pairs, k = 2i low, 2i + 1 high), tile_f16_sg8 at 8 lanes (a: int8, lane l holds
// values 2l, 2l + 1 of each row as a half pair; b: 8 columns). The result: component r = row r, lane = column.
#ifdef TILE_EMU
// (emulated as gemm_x16.cl's X16_EMU (and with X16_SG8): the same products, the sums in another order than DPAS)
inline float8 tile_f16_r8(short8 a, int8 b, float8 acc) {
  const int bw[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  float c[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
  const uint ar[8] = {as_ushort(a.s0), as_ushort(a.s1), as_ushort(a.s2), as_ushort(a.s3),
                      as_ushort(a.s4), as_ushort(a.s5), as_ushort(a.s6), as_ushort(a.s7)};
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const half2 bh = as_half2(bw[k >> 1]);
    const float bk = (k & 1) ? (float)bh.s1 : (float)bh.s0;
#pragma unroll
    for (int r = 0; r < 8; ++r) c[r] = fma((float)as_half((ushort)intel_sub_group_shuffle(ar[r], k)), bk, c[r]);
  }
  return (float8)(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
}
// (4 rows: tile_f16_r8's products and sums, rows 0-3; DPAS at repeat count 4, gdn_ahead.cl -DGS_R=4)
inline float4 tile_f16_r4(short4 a, int8 b, float4 acc) {
  const int bw[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  float c[4] = {acc.s0, acc.s1, acc.s2, acc.s3};
  const uint ar[4] = {as_ushort(a.s0), as_ushort(a.s1), as_ushort(a.s2), as_ushort(a.s3)};
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const half2 bh = as_half2(bw[k >> 1]);
    const float bk = (k & 1) ? (float)bh.s1 : (float)bh.s0;
#pragma unroll
    for (int r = 0; r < 4; ++r) c[r] = fma((float)as_half((ushort)intel_sub_group_shuffle(ar[r], k)), bk, c[r]);
  }
  return (float4)(c[0], c[1], c[2], c[3]);
}
inline float8 tile_f16_sg8(int8 a, int8 b, float8 acc) {
  const int bw[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};
  float c[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
  const uint ar[8] = {(uint)a.s0, (uint)a.s1, (uint)a.s2, (uint)a.s3, (uint)a.s4, (uint)a.s5, (uint)a.s6, (uint)a.s7};
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const half2 bh = as_half2(bw[k >> 1]);
    const float bk = (k & 1) ? (float)bh.s1 : (float)bh.s0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const half2 ah = as_half2(intel_sub_group_shuffle(ar[r], k >> 1));
      c[r] = fma((k & 1) ? (float)ah.s1 : (float)ah.s0, bk, c[r]);
    }
  }
  return (float8)(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
}
#else
#define tile_f16_r8(a, b, acc) intel_sub_group_f16_f16_matrix_mad_k16((a), (b), (acc))
#define tile_f16_r4(a, b, acc) intel_sub_group_f16_f16_matrix_mad_k16((a), (b), (acc))
#define tile_f16_sg8(a, b, acc) intel_sub_group_f16_f16_matrix_mad_k16((a), (b), (acc))
#endif
// x = hi + lo in f16, ~22 bits (A operands: 8 values a lane; B operands: 16 values a lane as 8 pairs)
inline short8 tile_hi8(float8 x) { return as_short8(convert_half8_rte(x)); }
inline short8 tile_lo8(float8 x) { return as_short8(convert_half8_rte(x - convert_float8(convert_half8_rte(x)))); }
inline short4 tile_hi4(float4 x) { return as_short4(convert_half4_rte(x)); }
inline short4 tile_lo4(float4 x) { return as_short4(convert_half4_rte(x - convert_float4(convert_half4_rte(x)))); }
inline int8 tile_hi16(float16 x) { return as_int8(convert_half16_rte(x)); }
inline int8 tile_lo16(float16 x) { return as_int8(convert_half16_rte(x - convert_float16(convert_half16_rte(x)))); }
// acc += a b with both split, through the product MAD (tile_f16_r8 or tile_f16_sg8): hi*hi + hi*lo + lo*hi
#define TILE_MAD3(MAD, acc, ah, al, bh, bl) acc = MAD((al), (bh), MAD((ah), (bl), MAD((ah), (bh), (acc))))

#endif  // TILE_H_CL
