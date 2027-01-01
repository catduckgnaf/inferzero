// C[M][ldc] (+)= A[M][K] * W[N][K]^T (written at column offset c_off): quantized weights x int8 activations,
// DP4a on Intel Xe-LPG. Compiled once per weight layout with -DQTYPE=<id> (and optionally -DACT32).
// -DXMX (GPUs with XMX matrix engines and 16-lane DPAS: Xe2 / Xe3, chosen at start by the engine and checked against
// the DP4a kernel on random data): the int8 dot products of 8 tokens x 16 columns x 32 values per instruction
// (cl_intel_subgroup_matrix_multiply_accumulate). Integer sums are exact either way, and the scales are applied by
// the same code in the same order, so the results are the DP4a kernel's bit for bit.
//
// Weight layouts (see src/quants.h and kernels/decode.cl), per 16-column group g and 256-superblock s:
//   native Q4_K(12) / Q5_K(13) / Q6_K(14) / Q8_0(8): repacked GGUF blocks
//   W8 (100..103): int8 q + per-16 int8 scales (+ per-16 mins), decoded just in time from any GGUF type.
//     100 = per-16 scales, 101 = per-32 scales, 102 = per-16 scales + mins, 103 = per-32 scales + mins
// Activations: aq [M][K] int8; asc [K/256][M] f32 (or [K/32][M] with -DACT32); absum [K/16][M] int16.
// accumulate: 0 = store, 1 = add to C, 2 = C = silu(C) * result (fused SwiGLU).
//
// -DMOE_TILES (mixture-of-experts prompt chunks, -DACT32 only): W holds the decoded experts [e0, e1) stacked
// (N rows each); the work is the slot tiles (expert, first slot, rows) of those experts, tiles tstart[e0] ..
// tstart[e1] of the tile list (kernels/moe.cl moe_scan), one 16-column group x one tile per work-group, looping
// over the tiles with the launch's y size as stride. Activation row of slot r: rowmap[r] (use_map) or r itself;
// C row r (row stride ldc); rowscale[r] multiplies the result (use_scale: the routing weight).

// the fused FFN's activation of the gate g: silu, or with -DFFN_GELU the exact gelu, as ops.cl's silu and gelu_erf
#ifdef FFN_GELU
#define FFN_ACT(g) (0.5f * (g) * (1.0f + erf((g) * 0.70710678118654752f)))
#else
#define FFN_ACT(g) ((g) / (1.0f + exp(-(g))))
#endif

#define SG 16
#ifndef TM
#define TM 16  // tokens per sub-group (16 or 32)
#endif
#if TM != 16 && TM != 32
#error "TM must be 16 or 32"
#endif
#define TMV (TM / 16)
#ifndef CG
#define CG 1  // 16-column groups per work-group
#endif
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))
#ifdef DBG_NOBCAST
#define BCASTA(x, i) (x)
#else
#define BCASTA(x, i) BCAST(x, i)
#endif

#define Q4_K 12
#define Q5_K 13
#define Q6_K 14
#define Q8_0 8
// Q8_16 (QTYPE 9, 2026-11-24, -DACT32 only): the Q8_0 form with a scale per 16 values: int8 q as Q8_0's, a header of 16
// f32 per superblock (decode.cl -DW8_NV16: NVFP4 decoded exactly per 16, each 16-value half's UE4M3 scale as it is,
// no fold per 32). Each 64-value chunk's four exact int32 DP4a sums, each times its own weight scale and the 32-block's
// activation scale, added in K order. The expert tiles (MOE_TILES) and the dense GEMM alike
#define Q8_16 9
// Q8_M (QTYPE 7, 2026-12-24): the Q8_0 form with a min per 32 values, w = d q + m (Q4_1 / Q5_1 as the file has them,
// decode.cl PMIN): q = 0..31 as int8, a header of 8 words, each block's f16 d (low half) and f16 m. The min's term is
// m x the block's activation sum (absum) x the activation scale. Dense tiles only, no MOE_TILES
#define Q8_M 7
#define F32S (QTYPE == Q8_0 || QTYPE == Q8_16 || QTYPE == Q8_M)
// (float weight scales in the header, applied per block)

#if QTYPE == 110 || QTYPE == 111
// H8 (QUEUE 31.12, kernels/h8.cl): weights and activations Hadamard-rotated, int8 with one scale per superblock each:
// the W8 values layout, a header of one float per superblock, no per-16 / per-32 scales or mins; activations with
// per-256 scales (never ACT32). The superblock's 256-value dot product is one integer sum.
// 111 (H8R): one scale per column (wh[column]) and per token (asc[token]) over the whole of K, so a split's whole dot
// product is one integer sum (|sum| <= 127 * 127 * K, within int32 up to K = 133,000); on XMX the DPAS accumulates it
// itself, with no add of its own per token.
#define W8 1
#define H8 1
#if QTYPE == 111
#define H8R 1
#endif
#define SC32 1
#define HAS_MIN 0
#define DPJ 16
#define HDR 1
#ifdef ACT32
#error "H8 takes per-256 activation scales"
#endif
#elif QTYPE >= 100
#define W8 1
#define SC32 (QTYPE & 1)
#define HAS_MIN (QTYPE >= 102)
#define DPJ 16
#define HDR 10
#elif QTYPE == Q4_K
#define SC32 1
#define HAS_MIN 1
#define DPJ 8
#define HDR 6
#elif QTYPE == Q5_K
#define SC32 1
#define HAS_MIN 1
#define DPJ 10
#define HDR 6
#elif QTYPE == Q6_K
#define SC32 0
#define HAS_MIN 0
#define DPJ 12
#define HDR 5
#elif QTYPE == Q8_0
#define SC32 1
#define HAS_MIN 0
#define DPJ 16
#define HDR 8
#elif QTYPE == Q8_M
#define SC32 1
#define HAS_MIN 0
#define DPJ 16
#define HDR 8
#ifdef MOE_TILES
#error "Q8_M: no expert tiles"
#endif
#elif QTYPE == Q8_16
#define SC32 0
#define HAS_MIN 0
#define DPJ 16
#define HDR 16
#ifndef ACT32
#error "Q8_16 needs -DACT32"
#endif
#else
#error "unsupported QTYPE"
#endif

#ifndef TP  // tokens per step of the dot-product loop (divides TM)
#if defined(W8) && HAS_MIN && !defined(W8M_TP_KEEP)
// (the layouts with mins, 102 / 103, carry the min sums too (tmn[TM], the per-16 activation sums): at TP 16 103 spilled
//  86 scratch messages with -DACT32 and 46 without, at 256 registers (the laptop's driver 32.0.101.9175; a Q4_K / Q5_K
//  prompt chunk, 2026-12-07), and 102 -DACT32 at TP 8 89. TP 8 / 4 spill nothing. Each token's sums keep their terms
//  and order, so the results are the same bit for bit. -DW8M_TP_KEEP (the host, on the kinds with 64-byte registers,
//  where they never spilled): the former TP below)
// (MOE_TILES, the two-pass down's expert tile, TP 2: at TP 4 103 / 102 spilled 132 / 115 scratch messages on mtl-h and
//  128 / 97 on arl-h at 256 registers, TP 2 none (ocloc 26.40, 2026-12-09); the same sums, bit for bit)
#if defined(MOE_TILES)
#define TP 2
#elif SC32
#define TP 8
#elif defined(ACT32)
#define TP 4
#else
#define TP 8
#endif
#elif defined(W8)
#if defined(FOUR_SEQ)  // (ARC_MOE_FOUR_SEQ, the DP4a expert tile of four scales a 64: one part of 16 values after the
                       //  other, so a token has one live sum, not 4, and 16 tokens fit without spills)
#define TP 16
#else
#define TP (SC32 && TM >= 16 ? 16 : 8)  // 27B prompt GEMM, IQ3: TP 16 +3-7 % vs one token at a time; 8 for 4 scales (16 spills)
#endif
#else
#define TP 1  // native types: Q8_0 is already scheduled well, the K types spill with TP > 1
#endif
#endif

#if QTYPE == Q4_K || QTYPE == Q5_K
#define DOT(a, w) dot_4x8packed_su_int((a), (w))
#else
#define DOT(a, w) dot_4x8packed_ss_int((a), (w))
#endif

#ifdef XMX
#if TP != 8
#error "XMX: 8 tokens per step (the DPAS tile's rows)"
#endif
// A: 8 token rows x 32 int8 (lane l holds values 2l, 2l + 1 of each row); B: 32 x 16 (lane n = column n = weight row
// n, its 32 values as 8 words of 4); C: int32, component r = token r, lane = column
#ifdef TILE_EMU  // (tests without XMX: gemm/tile.h.cl's emulation, put in front; signed weights only)
#define XMAD(a, b) tile_i8_r8((a), as_int8(b), (int8)(0))
#elif QTYPE == Q4_K || QTYPE == Q5_K
#define XMAD(a, b) intel_sub_group_i8_u8_matrix_mad_k32((a), (b), (int8)(0))
#else
#define XMAD(a, b) intel_sub_group_i8_i8_matrix_mad_k32((a), as_int8(b), (int8)(0))
#endif
#define XMADA(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), as_int8(b), (c))
#define XUNPACK(v, c) { c[0] = v.s0; c[1] = v.s1; c[2] = v.s2; c[3] = v.s3; c[4] = v.s4; c[5] = v.s5; c[6] = v.s6; c[7] = v.s7; }
#endif

// W8: int32 sum x weight scale (int8), activation sum (|b| <= 2048) x min (0..255) as 32x16 and 16x16-bit
// multiplies: one instruction each, where the 32x32-bit multiply is emulated (mul + mach). Same products.
// The native types keep the plain multiply (their compiled schedule depends on it; not measured yet).
#if defined(W8)
#define MULS(x, sc) ((x) * (short)(sc))
#define MULMIN(b, mn) ((short)(b) * (short)(mn))
#else
#define MULS(x, sc) ((sc) * (x))
#define MULMIN(b, mn) ((mn) * (b))
#endif

#define SBYTE(u, k) ((int)(char)(((u) >> (8 * (k))) & 0xFF))
#define UBYTE(u, k) ((int)(((u) >> (8 * (k))) & 0xFF))

#ifndef W8_INLINE  // (decode.cl, in front of this file there, has it)
// Per-byte (q - 32) for 6-bit unsigned values packed in a uint, without cross-byte borrows.
inline uint sub32_bytes(uint q) { return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u; }
#endif

// -DW8_INLINE (kit (C), 2026-12-19, ARC_MOE_W8_INLINE; with MOE_TILES, the engine's "gemmw8i" program: decode.cl in
// front, built with -DQT=<the experts' GGUF type>, -DW8I_NSB=<K / 256> and -DW8I_WY=<sub-groups>): the expert tile
// decodes its weights itself instead of reading decode_w8's copy. A work-group is one 16-column group of one expert
// and W8I_WY sub-groups: they decode the group's K x 16 weights into local memory with decode.cl's w8_decode_sb (the
// words and headers decode_w8 writes), then each sub-group takes every W8I_WY-th slot tile of the expert, reading the
// weights from there in place of global memory. The same words, scales and order of sums: decode_w8 + the tile's
// results bit for bit. The tile count is read on the GPU: an expert with none leaves before any barrier
// -DW8I_REG (with W8_INLINE, ARC_MOE_XUNPACK=1, 2026-12-21; built with -DW8I_NT=<tiles>, -DW8_AS=__private, -DGL=1):
// no local copy. Each sub-group takes W8I_NT tiles of the expert at a time; per superblock each lane decodes its own
// column's superblock into registers (w8_decode_sb at lane 0 of a 1-lane group: the 64 words and the header decode_w8
// writes for that lane), then the W8I_NT tiles' sums over it run in turn, each as the tile computes them. So a
// superblock is decoded once per W8I_NT tiles, read from no memory, and the results are decode_w8 + the tile's, bit
// for bit. No TILE_AHEAD (its next rows cross tiles)
#if defined(W8I_REG) && (!defined(W8_INLINE) || !defined(W8I_NT) || defined(TILE_AHEAD) || GL != 1)
#error "W8I_REG: with W8_INLINE, W8I_NT and GL 1; not TILE_AHEAD"
#endif
// -DW8I_LOAD (ARC_MOE_XGROUP=NT, 2026-12-21; with MOE_TILES, -DW8I_NT and -DW8I_WY, no W8_INLINE): the same tile groups
// over decode_w8's words. A work-group is one column group of one expert and W8I_WY sub-groups, as the decoding tile's;
// per superblock each lane loads its column's words and header (block reads, the lane's word l of each 16) into
// registers once for W8I_NT tiles, not once a tile. The same words and sums: decode_w8 + the tile bit for bit
#if defined(W8I_LOAD) && (!defined(MOE_TILES) || defined(W8_INLINE) || !defined(W8I_NT) || !defined(W8I_WY) || \
                          defined(TILE_AHEAD) || defined(TILE_2D) || defined(WPF) || defined(MOE_SITU) || \
                          (QTYPE != 100 && QTYPE != 101 && QTYPE != 102 && QTYPE != 103 && QTYPE != Q8_0))
#error "W8I_LOAD: the expert tile (MOE_TILES) of layouts 100-103 and 8, W8I_NT and W8I_WY; not W8_INLINE / 2D / SITU"
#endif
#if defined(W8I_REG) || defined(W8I_LOAD)
#define W8I_TG 1  // (the tile groups: W8I_NT tiles over a superblock's words in registers)
#endif
#ifdef W8_INLINE
#if !defined(MOE_TILES) || !defined(W8I_NSB) || !defined(W8I_WY) || defined(WPF) || defined(TILE_2D) || \
    defined(MOE_SITU) || (QTYPE != 100 && QTYPE != 101 && QTYPE != 102 && QTYPE != 103 && QTYPE != Q8_0) || \
    defined(IQ3T) || (defined(SGN_MASKS) && QT == IQ3_S)
#error "W8_INLINE: the expert tile (MOE_TILES) of layouts 100-103 and 8, W8I_NSB and W8I_WY; not WPF / TILE_2D / SITU"
#endif
// (the weights' reads from local memory: block reads where the driver has cl_intel_subgroup_local_block_io, else lane l
//  takes word l + 16 i of a group of 16 i words, the same words; W8I_REG: the lane's own words, one after another)
#ifdef W8I_REG
#define WRD(p) (*(p))
#define WRD2(p) vload2(0, p)
#define WRD4(p) vload4(0, p)
#define WRD8(p) vload8(0, p)
#define WS 1
#elif defined(cl_intel_subgroup_local_block_io)
#define WRD(p) intel_sub_group_block_read(p)
#define WRD2(p) intel_sub_group_block_read2(p)
#define WRD4(p) intel_sub_group_block_read4(p)
#define WRD8(p) intel_sub_group_block_read8(p)
#else
#define WRD(p) ((p)[get_sub_group_local_id()])
#define WRD2(p) ((uint2)(WRD(p), WRD((p) + SG)))
#define WRD4(p) ((uint4)(WRD(p), WRD((p) + SG), WRD((p) + 2 * SG), WRD((p) + 3 * SG)))
#define WRD8(p) ((uint8)(WRD4(p), WRD4((p) + 4 * SG)))
#endif
#define WAS __local
#elif defined(W8I_LOAD)
#define WRD(p) (*(p))
#define WRD2(p) vload2(0, p)
#define WRD4(p) vload4(0, p)
#define WRD8(p) vload8(0, p)
#define WS 1
#define WAS __global
#else
#define WRD(p) intel_sub_group_block_read(p)
#define WRD2(p) intel_sub_group_block_read2(p)
#define WRD4(p) intel_sub_group_block_read4(p)
#define WRD8(p) intel_sub_group_block_read8(p)
#define WAS __global
#endif
#ifndef WS
#define WS SG  // (the step from a weight or header word to the next of the same lane: SG, or 1 in registers)
#endif

// (MOE_TILES: one tile slot per lane, the tokens broadcast from it, and no m0 for the min terms)
// (-DMOE_SITU with MOE_TILES, Inkling 2, I1.7 step 3: the fused up pass takes situ instead of SwiGLU, after the
//  expert's gate-up scale esc_gu[e] on both the stored gate and the up output: kernels/decode_moe.cl says the same for
//  moe_rg and moe_gateup_q. -DSITU_B / -DSITU_LB as float literals; the table the last argument)
#if defined(MOE_SITU) && defined(MOE_TILES)
#if !defined(SITU_B) || !defined(SITU_LB)
#error "MOE_SITU needs -DSITU_B and -DSITU_LB"
#endif
#define GEMM_SITU_ARG , __global const float* esc_gu
// (-DSITU_NATIVE: the same function from three native_exp, tanh(x) = 1 - 2 / (1 + exp(2x)), instead of two tanh and one
//  exp at full precision; timed in bench/pp_kit_ink.h only, no engine path sets it)
inline float gemm_situ(float g, float u) {
#ifdef SITU_NATIVE
  const float tg = 1.0f - native_divide(2.0f, 1.0f + native_exp(g * (2.0f / SITU_B)));
  const float a = SITU_B * tg * native_recip(1.0f + native_exp(-g));
  if (SITU_LB <= 0.0f) return a * u;
  return a * (SITU_LB * (1.0f - native_divide(2.0f, 1.0f + native_exp(u * (2.0f / SITU_LB)))));
#else
  const float a = SITU_B * tanh(g / SITU_B) * (1.0f / (1.0f + exp(-g)));
  return a * (SITU_LB > 0.0f ? SITU_LB * tanh(u / SITU_LB) : u);
#endif
}
#else
#define GEMM_SITU_ARG
#endif
// (MOE_TILES with mins, 102 / 103, 2026-12-09: a two-pass model's Q4_K / Q5_K down projection, the per-16 sums gathered
//  per lane by its slot as the scales are (moe_quant -DMSUM); DP4a only, no XMX check covers that tile)
#if defined(MOE_TILES) && (TM != 16 || !defined(ACT32))
#error "MOE_TILES needs TM 16 and -DACT32"
#endif
#if defined(MOE_TILES) && HAS_MIN && defined(XMX)
#error "MOE_TILES with mins: DP4a only"
#endif
// (the XMX expert tile with fewer instructions around its DPAS, 2026-12-18, W8 layouts 100 / 101 (and -DTILE_RD64
//  for the Q8_0 form); timed in bench/pp_kit_moe.h, set by the engine's ARC_MOE_LEAN (zero/gemm/strategies/expert.h
//  moe_lean_form). Each alone or together, the same results bit for bit:
//  -DTILE_RD64: a slot's 64 bytes of a chunk in one read instead of two of 32
//  -DTILE_2D:   8 slots' 64 bytes in one 2D block read (cl_intel_subgroup_2d_block_io): only where the activation rows
//               lie in slot order (use_map 0); rows past the tile's end are its neighbours', computed and not stored
//  -DTILE_FSC:  a sum times its weight scale in f32 instead of int32 (two instructions with a 16-bit factor). Layout
//               101 rounds the one product once either way. 100: the first product has to be exact, |sum x scale| <=
//               2^24 with |sum| <= 16 * 127 * max |q|: always for scales up to 65, and for every type that takes this
//               layout but Q2_K, whose requantized values and scales both reach 127)
#if (defined(TILE_2D) || defined(TILE_FSC)) && !(defined(MOE_TILES) && defined(XMX) && (QTYPE == 100 || QTYPE == 101))
#error "TILE_2D / TILE_FSC: the XMX expert tile of layouts 100 / 101"
#endif
// (-DTILE_RD64 also for the native Q8_0 form (QTYPE 8, Inkling's per-32 experts), whose load is the same; 2026-12-18)
#if defined(TILE_RD64) && !(defined(MOE_TILES) && defined(XMX) &&                                               \
                            (QTYPE == 100 || QTYPE == 101 || QTYPE == Q8_0 || QTYPE == Q8_16))
#error "TILE_RD64: the XMX expert tile of layouts 100 / 101 / 8 / 9"
#endif
// (-DTILE_AHEAD, 2026-12-19, ARC_MOE_TILE_AHEAD: with TILE_RD64, the next step's 8 activation rows read before this
//  step's DPAS and its scales, across the chunks j and the slot halves mg and into the next superblock (its first
//  step at s + 1, clamped to the last superblock at the end: a read of rows already read). ocloc 26.40 bmg-g21: the
//  a + b tile issued a step's rows ~25 instructions before its DPAS, which waited on them every step, 8 a
//  superblock. The same values in the same terms: bit for bit)
#if defined(TILE_AHEAD) && !(defined(TILE_RD64) && !defined(TILE_2D) && !defined(X2D))
#error "TILE_AHEAD: the XMX expert tile with TILE_RD64, not TILE_2D"
#endif
#ifdef TILE_AHEAD
#define TILE_AROWS(d, sb, jj, mm)                                                                                 \
  _Pragma("unroll") for (int p = 0; p < 8; ++p) d[p] = intel_sub_group_block_read_us2(                           \
      (__global const ushort*)(aq + (size_t)BCAST(tokl, (mm) + p) * K + (sb) * 256 + (jj) * 64));
#endif

// (W8I_TG: W8I_NT tiles a pass, their slots' tokens; a group's tiles past the expert's last repeat it, never
//  computed. Opens the tiles' loop, closed after the epilogue)
#define W8I_GROUPS                                                                                    \
  for (int tg = t_beg + sgi * W8I_NT; tg < t_end; tg += W8I_WY * W8I_NT) {                            \
    const int nt = min(W8I_NT, t_end - tg);                                                           \
    int toku[W8I_NT];                                                                                 \
    _Pragma("unroll") for (int u = 0; u < W8I_NT; ++u) {                                              \
      const int t = tg + min(u, nt - 1), rl = tiles[2 + 3 * t] + min(lane, tiles[3 + 3 * t] - 1);     \
      toku[u] = use_map ? rowmap[rl] : rl;                                                            \
    }

__attribute__((intel_reqd_sub_group_size(SG)))
#if defined(W8_INLINE)
// (grid (N, (e1 - e0) x W8I_WY), local (16, W8I_WY); raw: the experts' GGUF rows, expert e's at e x N rows, or with
//  -DXCACHE each in its record at xaddr[e] + xoff)
__kernel void gemm(__global const uchar* restrict raw, __global const uint* restrict tabs,
                   __global const char* restrict aq, __global const float* restrict asc,
                   __global const ushort* restrict absum, __global float* restrict C,
                   int M, int N, int K, int ldc, int accumulate, __global const int* restrict tiles,
                   __global const int* restrict tstart, int e0, int e1, __global const int* restrict rowmap,
                   int use_map, __global const float* restrict rowscale, int use_scale
#ifdef XCACHE
                   , __global const ulong* xaddr, int xoff
#endif
                   ) {
#if HDR != HSTR
#error "W8_INLINE: the tile's header (HDR) is not decode.cl's (HSTR)"
#endif
  const int nsb = W8I_NSB, s_begin = 0, s_end = nsb, lane = get_sub_group_local_id();
  const int gc = get_group_id(0), e = e0 + get_group_id(1), sgi = get_local_id(1);
  // (the expert's tiles, read once: the same for the whole work-group, which leaves together before any barrier)
  const int t_beg = tstart[e], t_end = tstart[e + 1];
  if (t_beg == t_end) return;
#ifdef GRID_OFF
  __local uint lgrid[GRID_N];
  for (int i = get_local_id(1) * SG + lane; i < GRID_N; i += SG * W8I_WY) lgrid[i] = tabs[GRID_OFF + i];
  const uint* grid = lgrid;
#else
  const uint* grid = tabs;
#endif
#ifdef AUX_OFF
  __local uint laux[AUX_N];
  for (int i = get_local_id(1) * SG + lane; i < AUX_N; i += SG * W8I_WY) laux[i] = tabs[AUX_OFF + i];
  const uint* aux = laux;
#else
  const uint* aux = tabs;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  // (row 16 gc + lane's superblock s: its GGUF bytes)
#ifdef XCACHE
#define W8I_SRC(s) \
  ((__global const uint*)((__global const uchar*)xaddr[e] + xoff + ((size_t)(gc * SG + lane) * nsb + (s)) * BBP))
#else
#define W8I_SRC(s) ((__global const uint*)(raw + (((size_t)e * N + gc * SG + lane) * nsb + (s)) * BBP))
#endif
#ifdef W8I_REG
  W8I_GROUPS
#else
  // the column group's K x 16 weights: superblock s of row (16 gc + lane) by sub-group s % W8I_WY
  __local uint wl[W8I_NSB * 4 * DPJ * SG], hl[W8I_NSB * HDR * SG];
  for (int s = sgi; s < nsb; s += W8I_WY) {
    uint sbu[BBP / 4];
    __global const uint* src = W8I_SRC(s);
#pragma unroll
    for (int i = 0; i < BBP / 8; ++i) {
      const uint2 v = vload2(i, src);
      sbu[2 * i] = v.x;
      sbu[2 * i + 1] = v.y;
    }
    w8_decode_sb((const uchar*)sbu, grid, aux, wl + s * 4 * DPJ * SG, hl + s * HDR * SG, lane);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int t = t_beg + sgi; t < t_end; t += W8I_WY) {
  const int r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
  const int rl = r0 + min(lane, nr - 1);   // this lane's slot (rows past the tile repeat its last slot)
  const int tokl = use_map ? rowmap[rl] : rl;
#endif
#elif defined(W8I_LOAD)
// (grid (N, (e1 - e0) x W8I_WY), local (16, W8I_WY); wq / wh decode_w8's words and headers of experts e0..e1 - 1)
__kernel void gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                   __global const char* restrict aq, __global const float* restrict asc,
                   __global const ushort* restrict absum, __global float* restrict C,
                   int M, int N, int K, int ldc, int accumulate, __global const int* restrict tiles,
                   __global const int* restrict tstart, int e0, int e1, __global const int* restrict rowmap,
                   int use_map, __global const float* restrict rowscale, int use_scale) {
  const int nsb = K / 256, s_begin = 0, s_end = nsb, lane = get_sub_group_local_id();
  const int gc = get_group_id(0), e = e0 + get_group_id(1), sgi = get_local_id(1);
  const int t_beg = tstart[e], t_end = tstart[e + 1];
  const size_t g = (size_t)(e - e0) * (N / SG) + gc;  // (column group in the stacked decoded experts)
  __global const uint* wqg = wq + g * nsb * (4 * DPJ * SG);
  __global const uint* whg = wh + g * nsb * (HDR * SG);
  W8I_GROUPS
#elif defined(MOE_TILES)
__kernel void gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                   __global const char* restrict aq, __global const float* restrict asc,
                   __global const ushort* restrict absum, __global float* restrict C,
                   int M, int N, int K, int ldc, int accumulate, __global const int* restrict tiles,
                   __global const int* restrict tstart, int e0, int e1, __global const int* restrict rowmap,
                   int use_map, __global const float* restrict rowscale, int use_scale GEMM_SITU_ARG
#ifdef TILE_TWO
                   , __global const char* restrict aq1, __global const float* restrict asc1
#endif
                   ) {
#ifdef TILE_TWO
  // (-DTILE_TWO, ARC_MOE_TILE_TWO: a two-pass model's values and their residual (aq1, asc1) in one launch, each weight
  //  read once for both; the passes' sums stay apart and are added at the end, as the second launch adds them)
#if !defined(XMX) || !defined(TILE_RD64) || !defined(TILE_FSC) || defined(TILE_AHEAD) || defined(TILE_2D) || HAS_MIN
#error "TILE_TWO: the lean XMX tile, form a + b, only"
#endif
  __global const char* const aqp[2] = {aq, aq1};
  __global const float* const ascp[2] = {asc, asc1};
#endif
  const int nsb = K / 256, s_begin = 0, s_end = nsb, lane = get_sub_group_local_id();
  // (a work-group may hold several sub-groups: along x the next column groups of the same tile (its activation rows
  //  shared through L1), along y the next tiles (mostly the same expert's: its weight columns shared). Each output is
  //  computed as with one sub-group per work-group, bit for bit)
  const int gc = get_global_id(0) / SG, t_end = tstart[e1];
  for (int t = tstart[e0] + get_global_id(1); t < t_end; t += get_global_size(1)) {
  const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
  const int g = (e - e0) * (N / SG) + gc;  // column group in the stacked decoded experts
  const int rl = r0 + min(lane, nr - 1);   // this lane's slot (rows past the tile repeat its last slot)
  const int tokl = use_map ? rowmap[rl] : rl;
#ifdef TILE_2D
  const int slot0 = r0;  // (r0: a weight chunk's words inside the loops below)
#endif
#else
__kernel void gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                   __global const char* restrict aq, __global const float* restrict asc,
                   __global const ushort* restrict absum, __global float* restrict C,
                   int M, int N, int K, int ldc, int c_off, int accumulate, int rgroup, int s_begin, int s_end) {
  // Work-group w covers CG*16 columns x (WGY * TM) tokens: its sub-groups share weight columns (along y) and
  // activation rows (along x) through L1. Groups of `rgroup` token rows are swept together column block by
  // column block, so a weight slice is reused by rgroup rows while it is still in L3.
  // grid (N * rows, WGY), local (16 * CG, WGY), rows = M / (TM * WGY); N/16 must be a multiple of CG.
  const int NC = N / (SG * CG), rows = M / (TM * (int)get_local_size(1));
  const int w = get_group_id(0), grp = w / (rgroup * NC), rem = w % (rgroup * NC);
  const int rin = min(rgroup, rows - grp * rgroup);
  const int g = (rem / rin) * CG + (int)get_local_id(0) / SG, row = grp * rgroup + rem % rin;
  const int m0 = (row * (int)get_local_size(1) + (int)get_local_id(1)) * TM;
  const int nsb = K / 256;
#endif

#if defined(W8I_TG)
  // (the weights: wpv / hpv in the superblock loop)
#elif defined(W8_INLINE)
  __local const uint* wqp = wl;
  __local const uint* whp = hl;
#else
  __global const uint* wqp = wq + (size_t)g * nsb * (4 * DPJ * SG);
  __global const uint* whp = wh + (size_t)g * nsb * (HDR * SG);
#endif
#ifndef MOE_TILES
  __global const char* ap = aq + (size_t)m0 * K;
#endif

#ifdef W8I_TG
  float resu[W8I_NT][TM];
#pragma unroll
  for (int u = 0; u < W8I_NT; ++u)
#pragma unroll
    for (int m = 0; m < TM; ++m) resu[u][m] = 0.0f;
#else
  float res[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) res[m] = 0.0f;
#ifdef TILE_TWO
  float res1[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) res1[m] = 0.0f;
#endif
#endif
#if defined(H8R) && defined(XMX)
  int8 xacc[TM / 8];
#pragma unroll
  for (int v = 0; v < TM / 8; ++v) xacc[v] = (int8)(0);
#elif defined(H8R)
  // (-DH8R_RUN: every DP4a adds to the token's one sum, over the whole of K: no zeroing and no add a 64-value chunk.
  //  The same int32 total: no partial sum passes 127 * 127 * K, 364 million at K = 22,528 (the models' longest rows are
  //  17-22K) of int32's 2,147 million, and the host refuses a piece over 133,000 values, engine_h8.h
  //  h8_matmul1. One sum, not one for each 32-value half, since 2026-12-28: half the sums' registers, no spill on
  //  Xe-LPG, and still 13-19 instructions between two DP4a of one sum, as the 16 tokens take turns)
  int isum[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) isum[m] = 0;
#endif

  // superblocks [s_begin, s_end) of K (split-K: later splits accumulate into C)
#ifdef TILE_AHEAD
  ushort2 nrw[8];  // (the next step's rows)
  TILE_AROWS(nrw, s_begin, 0, 0)
#endif
  for (int s = s_begin; s < s_end; ++s) {
#ifdef W8I_REG
    uint wpv[4 * DPJ], hpv[HDR];  // (this lane's column: the words and header decode_w8 writes for it)
    {
      uint sbu[BBP / 4];
      __global const uint* src = W8I_SRC(s);
#pragma unroll
      for (int i = 0; i < BBP / 8; ++i) {
        const uint2 v = vload2(i, src);
        sbu[2 * i] = v.x;
        sbu[2 * i + 1] = v.y;
      }
      w8_decode_sb((const uchar*)sbu, grid, aux, wpv, hpv, 0);
    }
    const uint* hp = hpv;
#elif defined(W8I_LOAD)
    uint wpv[4 * DPJ], hpv[HDR];  // (this lane's column: decode_w8's words and header for it)
#pragma unroll
    for (int q = 0; q < 4 * DPJ / 8; ++q) {
      const uint8 v = intel_sub_group_block_read8(wqg + ((size_t)s * 4 * DPJ + 8 * q) * SG);
      wpv[8 * q] = v.s0, wpv[8 * q + 1] = v.s1, wpv[8 * q + 2] = v.s2, wpv[8 * q + 3] = v.s3;
      wpv[8 * q + 4] = v.s4, wpv[8 * q + 5] = v.s5, wpv[8 * q + 6] = v.s6, wpv[8 * q + 7] = v.s7;
    }
#pragma unroll
    for (int k = 0; k < HDR; ++k) hpv[k] = intel_sub_group_block_read(whg + ((size_t)s * HDR + k) * SG);
    const uint* hp = hpv;
#else
    WAS const uint* hp = whp + s * HDR * SG;
#endif
    // ---- per-superblock weight header
#if defined(H8R)
    // (none: one scale per column, read after the loop)
#elif defined(H8)
    const float d = as_float(WRD(hp));
#elif defined(W8)
    const uint2 hd = WRD2(hp);
    const float d = as_float(hd.s0), dmin = as_float(hd.s1);
    const uint4 hs4 = WRD4(hp + 2 * WS);
    const uint hsc[4] = {hs4.s0, hs4.s1, hs4.s2, hs4.s3};
#if HAS_MIN
    const uint4 hm4 = WRD4(hp + 6 * WS);
    const uint hmn[4] = {hm4.s0, hm4.s1, hm4.s2, hm4.s3};
#endif
#elif QTYPE == Q4_K || QTYPE == Q5_K
    const uint4 h = WRD4(hp);
    const uint2 h2 = WRD2(hp + 4 * SG);
    const float d = as_float(h.s0), dmin = as_float(h.s1);
#elif QTYPE == Q6_K
    const float d = as_float(WRD(hp));
    const uint4 h = WRD4(hp + SG);
    const uint hsc[4] = {h.s0, h.s1, h.s2, h.s3};
#elif QTYPE == Q8_16
    const uint8 ha = WRD8(hp), hb = WRD8(hp + 8 * SG);
    const float d16[16] = {as_float(ha.s0), as_float(ha.s1), as_float(ha.s2), as_float(ha.s3),
                           as_float(ha.s4), as_float(ha.s5), as_float(ha.s6), as_float(ha.s7),
                           as_float(hb.s0), as_float(hb.s1), as_float(hb.s2), as_float(hb.s3),
                           as_float(hb.s4), as_float(hb.s5), as_float(hb.s6), as_float(hb.s7)};
#elif QTYPE == Q8_M
    const uint8 h = WRD8(hp);
    const uint hw[8] = {h.s0, h.s1, h.s2, h.s3, h.s4, h.s5, h.s6, h.s7};
    float d8[8], m8[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const uint lo16 = hw[b] & 0xFFFFu, hi16 = hw[b] >> 16;
      d8[b] = vload_half(0, (const __private half*)&lo16);
      m8[b] = vload_half(0, (const __private half*)&hi16);
    }
#else
    const uint8 h = WRD8(hp);
    const float d8[8] = {as_float(h.s0), as_float(h.s1), as_float(h.s2), as_float(h.s3),
                         as_float(h.s4), as_float(h.s5), as_float(h.s6), as_float(h.s7)};
#endif

#ifdef W8I_TG
#pragma unroll
    for (int u = 0; u < W8I_NT; ++u) {
    if (u >= nt) break;
    const int tokl = toku[u];
    float res[TM];  // (tile u's sums so far)
#pragma unroll
    for (int m = 0; m < TM; ++m) res[m] = resu[u][m];
#endif
#if defined(ACT32) && !F32S
    // activation-scaled partial sums of this superblock; the weight scale d (and dmin) is applied once at the end
    float tq[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) tq[m] = 0.0f;
#ifdef TILE_TWO
    float tq1[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) tq1[m] = 0.0f;
#endif
#if HAS_MIN
    float tmn[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) tmn[m] = 0.0f;
#endif
#endif
#if !defined(ACT32) && !defined(H8R)
#if QTYPE == Q8_0 || QTYPE == Q8_M
    float isum[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) isum[m] = 0.0f;
#else
    int isum[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) isum[m] = 0;
#endif
#endif

#if defined(H8R) && defined(H8R_RD2)
    uint2 aw2[TM];
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#ifdef W8I_TG
      const uint* dp = wpv + j * DPJ;
#else
      WAS const uint* dp = wqp + (s * 4 + j) * DPJ * SG;
#endif
      // ---- decode this 64-element chunk into 16 int8x4 words: lo = elements 0..31, hi = 32..63
      uint lo[8], hi[8];
#if defined(W8) || F32S
      const uint8 r0 = WRD8(dp), r1 = WRD8(dp + 8 * WS);
#if defined(WPF) && defined(XMX)
      // (ARC_GEMM_WPF=n, zero/gemm/switches.h: the weights n 64-value chunks ahead into the cache, within this column
      //  group's own superblocks [.., s_end); the loads above unchanged, so the results too)
      if (s * 4 + j + WPF < s_end * 4) {
        intel_sub_group_block_prefetch_ui8(dp + WPF * DPJ * SG);
        intel_sub_group_block_prefetch_ui8(dp + WPF * DPJ * SG + 8 * SG);
      }
#endif
      lo[0] = r0.s0; lo[1] = r0.s1; lo[2] = r0.s2; lo[3] = r0.s3; lo[4] = r0.s4; lo[5] = r0.s5; lo[6] = r0.s6; lo[7] = r0.s7;
      hi[0] = r1.s0; hi[1] = r1.s1; hi[2] = r1.s2; hi[3] = r1.s3; hi[4] = r1.s4; hi[5] = r1.s5; hi[6] = r1.s6; hi[7] = r1.s7;
#else
      const uint8 rw8 = WRD8(dp);
      const uint r[8] = {rw8.s0, rw8.s1, rw8.s2, rw8.s3, rw8.s4, rw8.s5, rw8.s6, rw8.s7};
#if QTYPE == Q5_K
      const uint2 hb = WRD2(dp + 8 * SG);
#elif QTYPE == Q6_K
      const uint4 hb4 = WRD4(dp + 8 * SG);
      const uint hb[4] = {hb4.s0, hb4.s1, hb4.s2, hb4.s3};
#endif
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        lo[w] = r[w] & 0x0F0F0F0Fu;
        hi[w] = (r[w] >> 4) & 0x0F0F0F0Fu;
#if QTYPE == Q5_K
        lo[w] |= ((hb.s0 >> w) & 0x01010101u) << 4;
        hi[w] |= ((hb.s1 >> w) & 0x01010101u) << 4;
#elif QTYPE == Q6_K
        lo[w] = sub32_bytes(lo[w] | (((hb[w >> 2] >> (2 * (w & 3))) & 0x03030303u) << 4));
        hi[w] = sub32_bytes(hi[w] | (((hb[2 + (w >> 2)] >> (2 * (w & 3))) & 0x03030303u) << 4));
#endif
      }
#endif

      // ---- integer weight scales for the 16-blocks 4j..4j+3 (or the 32-blocks 2j, 2j+1)
#if QTYPE == Q4_K || QTYPE == Q5_K
      const uint scw = (j < 2) ? h.s2 : h.s3;
      const int sc0 = UBYTE(scw, 2 * (j & 1)), sc2 = UBYTE(scw, 2 * (j & 1) + 1);
      const uint mnw = (j < 2) ? h2.s0 : h2.s1;
      const int mn0 = UBYTE(mnw, 2 * (j & 1)), mn2 = UBYTE(mnw, 2 * (j & 1) + 1);
      const int mn1 = mn0, mn3 = mn2;
#elif QTYPE == Q8_0 || QTYPE == Q8_M
      const float dlo = d8[2 * j], dhi = d8[2 * j + 1];
#elif QTYPE == Q8_16
      const float dq0 = d16[4 * j], dq1 = d16[4 * j + 1], dq2 = d16[4 * j + 2], dq3 = d16[4 * j + 3];
#elif defined(H8)
      // (no scales inside a superblock)
#else
      const int sc0 = SBYTE(hsc[j], 0), sc1 = SBYTE(hsc[j], 1), sc2 = SBYTE(hsc[j], 2), sc3 = SBYTE(hsc[j], 3);
#if HAS_MIN
      const int mn0 = UBYTE(hmn[j], 0), mn1 = UBYTE(hmn[j], 1), mn2 = UBYTE(hmn[j], 2), mn3 = UBYTE(hmn[j], 3);
#endif
#endif

#ifdef TILE_TWO
#pragma unroll
      for (int pl = 0; pl < 2; ++pl) {
      __global const char* aq = aqp[pl];
      __global const float* asc = ascp[pl];
#endif
#ifdef ACT32
      // per-32 activation scales (lane = token) and, for min types, per-16 activation sums
      float avl[TMV], avh[TMV];
#pragma unroll
      for (int v = 0; v < TMV; ++v) {
#ifdef MOE_TILES
        avl[v] = asc[((size_t)s * 8 + 2 * j) * M + tokl];
        avh[v] = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl];
#else
        avl[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j) * M + m0 + 16 * v)));
        avh[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j + 1) * M + m0 + 16 * v)));
#endif
      }
#if HAS_MIN
      // per-16 activation sums as int (shuffling 16-bit values is emulated and slow)
      int b0[TMV], b1[TMV], b2[TMV], b3[TMV];
#pragma unroll
      for (int v = 0; v < TMV; ++v) {
#ifdef MOE_TILES  // (moe_quant -DMSUM's [K / 64][M][4]: the lane's slot's four sums in one 8-byte read)
        const ushort4 q4 = vload4(0, absum + (((size_t)s * 4 + j) * M + tokl) * 4);
        b0[v] = (short)q4.s0;
        b1[v] = (short)q4.s1;
        b2[v] = (short)q4.s2;
        b3[v] = (short)q4.s3;
#else
        b0[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 0) * M + m0 + 16 * v);
        b1[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 1) * M + m0 + 16 * v);
        b2[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 2) * M + m0 + 16 * v);
        b3[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 3) * M + m0 + 16 * v);
#endif
      }
#endif
#endif

#if QTYPE == Q8_M
      // (each token's activation sum over the 32-blocks 2j and 2j + 1, from the per-16 sums)
      int bl[TMV], bh[TMV];
#pragma unroll
      for (int v = 0; v < TMV; ++v) {
        bl[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 0) * M + m0 + 16 * v) +
                (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 1) * M + m0 + 16 * v);
        bh[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 2) * M + m0 + 16 * v) +
                (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 3) * M + m0 + 16 * v);
      }
#endif

      // TP tokens at a time: their activation words are loaded first, then their dot products run side by side
      // (2 or 4 * TP independent DP4a chains). Written out explicitly because for some kernels the compiler keeps
      // this source order, and one token at a time leaves 2 chains and 1-3 loads in flight (3x slower).
#pragma unroll
      for (int mg = 0; mg < TM; mg += TP) {
#ifdef XMX
#if defined(H8R)
      // (the sums stay in the DPAS accumulators)
#elif SC32
      int c0[TP], c1[TP];
#else
      int c0[TP], c1[TP], c2[TP], c3[TP];
#endif
      {
#if defined(X2D) && !defined(MOE_TILES)
        // (QUEUE 31.8: the 8 rows x 64 bytes in one 2D block load, two 32-byte blocks: d[0..7] the rows' bytes 0..31,
        //  d[8..15] bytes 32..63, each lane the 2 bytes at 2 * lane, as the DPAS A operand takes them. The surface is
        //  aq itself: K bytes wide and its pitch, M rows; X2D_PF also asks for the next 64 bytes of those rows)
        ushort d[16];
        intel_sub_group_2d_block_read_8b_8r32x2c(aq, K, M, K, (int2)(s * 256 + j * 64, m0 + mg), d);
#ifdef X2D_PF
        intel_sub_group_2d_block_prefetch_8b_8r32x2c(aq, K, M, K, (int2)(s * 256 + j * 64 + 64, m0 + mg));
#endif
        const short8 al = as_short8((ushort8)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
        const short8 ah = as_short8((ushort8)(d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]));
#elif defined(TILE_2D)
        ushort d[16];
#ifdef TILE_EMU
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const ushort2 rw = intel_sub_group_block_read_us2(
              (__global const ushort*)(aq + (size_t)min(slot0 + mg + p, M - 1) * K + s * 256 + j * 64));
          d[p] = rw.s0, d[8 + p] = rw.s1;
        }
#else
        intel_sub_group_2d_block_read_8b_8r32x2c(aq, K, M, K, (int2)(s * 256 + j * 64, slot0 + mg), d);
#endif
        const short8 al = as_short8((ushort8)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
        const short8 ah = as_short8((ushort8)(d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]));
#else
        short ta[8], tb[8];  // this chunk's values 0..31 and 32..63 of the 8 tokens' rows
#pragma unroll
        for (int p = 0; p < 8; ++p) {
#if defined(MOE_TILES)
          __global const char* rp = aq + (size_t)BCAST(tokl, mg + p) * K + s * 256 + j * 64;
#else
          __global const char* rp = ap + (size_t)(mg + p) * K + s * 256 + j * 64;
#endif
#ifdef TILE_AHEAD
          const ushort2 rw = nrw[p];
          (void)rp;
          ta[p] = as_short(rw.s0), tb[p] = as_short(rw.s1);
#elif defined(TILE_RD64)
          const ushort2 rw = intel_sub_group_block_read_us2((__global const ushort*)rp);
          ta[p] = as_short(rw.s0), tb[p] = as_short(rw.s1);
#else
          ta[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
          tb[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
#endif
        }
#ifdef TILE_AHEAD
        {  // (the next step: the other slot half, else the next chunk, else the next superblock's first)
          const bool nh = mg + TP < TM, nc = j < 3;
          TILE_AROWS(nrw, nh || nc ? s : min(s + 1, s_end - 1), nh ? j : nc ? j + 1 : 0, nh ? mg + TP : 0)
        }
#endif
        const short8 al = (short8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
        const short8 ah = (short8)(tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]);
#endif
#if defined(H8R)
        xacc[mg / 8] = XMADA(ah, ((uint8)(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7])),
                             XMADA(al, ((uint8)(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])), xacc[mg / 8]));
#elif SC32
        const int8 r0 = XMAD(al, ((uint8)(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])));
        const int8 r1 = XMAD(ah, ((uint8)(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7])));
        XUNPACK(r0, c0)
        XUNPACK(r1, c1)
#else
        // (per-16 scales: each half of a 32-block alone, the other half's weights zero)
        const int8 r0 = XMAD(al, ((uint8)(lo[0], lo[1], lo[2], lo[3], 0u, 0u, 0u, 0u)));
        const int8 r1 = XMAD(al, ((uint8)(0u, 0u, 0u, 0u, lo[4], lo[5], lo[6], lo[7])));
        const int8 r2 = XMAD(ah, ((uint8)(hi[0], hi[1], hi[2], hi[3], 0u, 0u, 0u, 0u)));
        const int8 r3 = XMAD(ah, ((uint8)(0u, 0u, 0u, 0u, hi[4], hi[5], hi[6], hi[7])));
        XUNPACK(r0, c0)
        XUNPACK(r1, c1)
        XUNPACK(r2, c2)
        XUNPACK(r3, c3)
#endif
      }
#else
      uint aw[TP];
#if defined(H8R) && defined(H8R_RD2)
      // (-DH8R_RD2: a token's activations of two 64-value chunks in one read, kept for the second one)
#pragma unroll
      for (int p = 0; p < TP; ++p) {
        if (!(j & 1))
          aw2[mg + p] =
              intel_sub_group_block_read2((__global const uint*)(ap + (size_t)(mg + p) * K + s * 256 + j * 64));
        aw[p] = j & 1 ? aw2[mg + p].s1 : aw2[mg + p].s0;
      }
#else
#pragma unroll
      for (int p = 0; p < TP; ++p) {
        const int m = mg + p;
#if defined(MOE_TILES)
        aw[p] = intel_sub_group_block_read((__global const uint*)(aq + (size_t)BCAST(tokl, m) * K + s * 256 + j * 64));
#else
        aw[p] = intel_sub_group_block_read((__global const uint*)(ap + (size_t)m * K + s * 256 + j * 64));
#endif
      }
#endif
#if defined(H8R) && defined(H8R_RUN)
#pragma unroll
      for (int w = 0; w < 8; ++w)
#pragma unroll
        for (int p = 0; p < TP; ++p) {
          isum[mg + p] += DOT(BCASTA(aw[p], w), lo[w]);
          isum[mg + p] += DOT(BCASTA(aw[p], w + 8), hi[w]);
        }
#elif SC32
      int c0[TP], c1[TP];
#pragma unroll
      for (int p = 0; p < TP; ++p) c0[p] = c1[p] = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
#pragma unroll
        for (int p = 0; p < TP; ++p) {
          c0[p] += DOT(BCASTA(aw[p], w), lo[w]);
          c1[p] += DOT(BCASTA(aw[p], w + 8), hi[w]);
        }
#elif defined(FOUR_SEQ)
      // (each part's sums are finished and scaled before the next part's start: the same integers, 16 tokens at a time)
      int plq[TP], phq[TP];
#define FOUR_PART(A0, wd, W0, STORE)                                                                   \
  {                                                                                                    \
    int cq[TP];                                                                                        \
    _Pragma("unroll") for (int p = 0; p < TP; ++p) cq[p] = DOT(BCAST(aw[p], A0), wd[W0]);              \
    _Pragma("unroll") for (int w = 1; w < 4; ++w)                                                      \
      _Pragma("unroll") for (int p = 0; p < TP; ++p) cq[p] += DOT(BCAST(aw[p], (A0) + w), wd[(W0) + w]); \
    _Pragma("unroll") for (int p = 0; p < TP; ++p) STORE;                                              \
  }
      FOUR_PART(0, lo, 0, plq[p] = MULS(cq[p], sc0))
      FOUR_PART(4, lo, 4, plq[p] += MULS(cq[p], sc1))
      FOUR_PART(8, hi, 0, phq[p] = MULS(cq[p], sc2))
      FOUR_PART(12, hi, 4, phq[p] += MULS(cq[p], sc3))
#undef FOUR_PART
#else
      int c0[TP], c1[TP], c2[TP], c3[TP];
#pragma unroll
      for (int p = 0; p < TP; ++p) c0[p] = c1[p] = c2[p] = c3[p] = 0;
#pragma unroll
      for (int w = 0; w < 4; ++w)
#pragma unroll
        for (int p = 0; p < TP; ++p) {
          c0[p] += DOT(BCAST(aw[p], w), lo[w]);
          c1[p] += DOT(BCAST(aw[p], w + 4), lo[w + 4]);
          c2[p] += DOT(BCAST(aw[p], w + 8), hi[w]);
          c3[p] += DOT(BCAST(aw[p], w + 12), hi[w + 4]);
        }
#endif
#endif  // XMX
#if !(defined(H8R) && (defined(XMX) || defined(H8R_RUN)))
#pragma unroll
      for (int p = 0; p < TP; ++p) {
        const int m = mg + p;
#if SC32
        const int acc0 = c0[p], acc1 = c1[p];
#if QTYPE == Q8_0
#ifdef ACT32
        res[m] = fma(BCAST(avl[m / 16], m % 16) * dlo, (float)acc0, fma(BCAST(avh[m / 16], m % 16) * dhi, (float)acc1, res[m]));
#else
        isum[m] = fma(dlo, (float)acc0, fma(dhi, (float)acc1, isum[m]));
#endif
#elif QTYPE == Q8_M
        const float tlo = fma(dlo, (float)acc0, m8[2 * j] * (float)BCAST(bl[m / 16], m % 16));
        const float thi = fma(dhi, (float)acc1, m8[2 * j + 1] * (float)BCAST(bh[m / 16], m % 16));
#ifdef ACT32
        res[m] = fma(BCAST(avl[m / 16], m % 16), tlo, fma(BCAST(avh[m / 16], m % 16), thi, res[m]));
#else
        isum[m] += tlo + thi;
#endif
#elif defined(H8)
        const int plo = acc0, phi = acc1;
#elif defined(TILE_FSC)
        const float plo = (float)acc0 * (float)sc0, phi = (float)acc1 * (float)sc2;
#else
        const int plo = MULS(acc0, sc0), phi = MULS(acc1, sc2);
#endif
#elif QTYPE == Q8_16
        // (each 16-value sum exact in int32, times its own weight scale and the 32-block's activation scale)
        const float al = BCAST(avl[m / 16], m % 16), ah = BCAST(avh[m / 16], m % 16);
        res[m] = fma(al * dq0, (float)c0[p], fma(al * dq1, (float)c1[p],
                 fma(ah * dq2, (float)c2[p], fma(ah * dq3, (float)c3[p], res[m]))));
#else
#if defined(FOUR_SEQ)
        const int plo = plq[p], phi = phq[p];
#else
        const int acc0 = c0[p], acc1 = c1[p], acc2 = c2[p], acc3 = c3[p];
#ifdef TILE_FSC
        const float plo = fma((float)acc1, (float)sc1, (float)acc0 * (float)sc0);
        const float phi = fma((float)acc3, (float)sc3, (float)acc2 * (float)sc2);
#else
        const int plo = MULS(acc0, sc0) + MULS(acc1, sc1), phi = MULS(acc2, sc2) + MULS(acc3, sc3);
#endif
#endif  // FOUR_SEQ
#endif
#if !F32S
#if defined(TILE_TWO)
        if (pl) tq1[m] = fma(BCAST(avl[0], m), plo, fma(BCAST(avh[0], m), phi, tq1[m]));
        else tq[m] = fma(BCAST(avl[0], m), plo, fma(BCAST(avh[0], m), phi, tq[m]));
#elif defined(ACT32)
        tq[m] = fma(BCAST(avl[m / 16], m % 16), (float)plo, fma(BCAST(avh[m / 16], m % 16), (float)phi, tq[m]));
#if HAS_MIN
        const int mlo = MULMIN(BCAST(b0[m / 16], m % 16), mn0) + MULMIN(BCAST(b1[m / 16], m % 16), mn1);
        const int mhi = MULMIN(BCAST(b2[m / 16], m % 16), mn2) + MULMIN(BCAST(b3[m / 16], m % 16), mn3);
        tmn[m] = fma(BCAST(avl[m / 16], m % 16), (float)mlo, fma(BCAST(avh[m / 16], m % 16), (float)mhi, tmn[m]));
#endif
#else
        isum[m] += plo + phi;
#endif
#endif
      }
#endif  // !(H8R && (XMX || H8R_RUN))
      }
#ifdef TILE_TWO
      }  // (pl)
#endif
    }

#if defined(ACT32) && !F32S
#pragma unroll
    for (int m = 0; m < TM; ++m) {
#if HAS_MIN
      res[m] = fma(d, tq[m], fma(-dmin, tmn[m], res[m]));
#else
      res[m] = fma(d, tq[m], res[m]);
#ifdef TILE_TWO
      res1[m] = fma(d, tq1[m], res1[m]);
#endif
#endif
    }
#endif
#ifdef W8I_TG
#pragma unroll
    for (int m = 0; m < TM; ++m) resu[u][m] = res[m];
    }
#endif
#if !defined(ACT32) && !defined(H8R)
    // ---- superblock epilogue: activation scale (and the min term)
    float av[TMV];
#pragma unroll
    for (int v = 0; v < TMV; ++v) av[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + (size_t)s * M + m0 + 16 * v)));
#if HAS_MIN
    int bs[16][TMV];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
      for (int v = 0; v < TMV; ++v) bs[b][v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + b) * M + m0 + 16 * v);
    int mnv[16];
#if QTYPE == Q4_K || QTYPE == Q5_K
#pragma unroll
    for (int b = 0; b < 16; ++b) mnv[b] = UBYTE((b < 8) ? h2.s0 : h2.s1, (b / 2) & 3);
#else
#pragma unroll
    for (int b = 0; b < 16; ++b) mnv[b] = UBYTE(hmn[b / 4], b & 3);
#endif
#endif
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const float a_s = BCAST(av[m / 16], m % 16);
#if QTYPE == Q8_0 || QTYPE == Q8_M
      res[m] = fma(a_s, isum[m], res[m]);
#else
      res[m] = fma(a_s * d, (float)isum[m], res[m]);
#if HAS_MIN
      int msum = 0;
#pragma unroll
      for (int b = 0; b < 16; ++b) msum += mnv[b] * BCAST(bs[b][m / 16], m % 16);
      res[m] = fma(-a_s * dmin, (float)msum, res[m]);
#endif
#endif
    }
#endif
  }

#ifdef H8R
  // ---- the one epilogue: the column's scale x each token's
  const float dcol = as_float(intel_sub_group_block_read(wh + (size_t)g * SG));
  float av[TMV];
#pragma unroll
  for (int v = 0; v < TMV; ++v)
    av[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + m0 + 16 * v)));
#ifdef XMX
  int isum[TM];
#pragma unroll
  for (int v = 0; v < TM / 8; ++v) {
    const int8 x = xacc[v];
    isum[8 * v + 0] = x.s0; isum[8 * v + 1] = x.s1; isum[8 * v + 2] = x.s2; isum[8 * v + 3] = x.s3;
    isum[8 * v + 4] = x.s4; isum[8 * v + 5] = x.s5; isum[8 * v + 6] = x.s6; isum[8 * v + 7] = x.s7;
  }
#endif
#pragma unroll
  for (int m = 0; m < TM; ++m) res[m] = BCAST(av[m / 16], m % 16) * dcol * (float)isum[m];
#endif

#ifdef W8I_TG
#pragma unroll
  for (int u = 0; u < W8I_NT; ++u) {
  if (u >= nt) break;
  const int t = tg + u, r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t], rl = r0 + min(lane, nr - 1);
  float res[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) res[m] = resu[u][m];
#endif
#ifdef MOE_TILES
  const float rsc = use_scale ? rowscale[rl] : 1.0f;
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    if (m >= nr) break;
    __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * ldc + gc * SG);
    float v = res[m] * BCAST(rsc, m);
#ifdef TILE_TWO
    v = fma(res1[m], BCAST(rsc, m), v);
#endif
#else
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    __global uint* cp = (__global uint*)(C + c_off + (size_t)(m0 + m) * ldc + g * SG);
    float v = res[m];
#endif
    if (accumulate == 1) {
      v += as_float(intel_sub_group_block_read(cp));
    } else if (accumulate == 2) {  // fused SwiGLU: C holds the gate projection, v the up projection
      const float gate = as_float(intel_sub_group_block_read(cp));  // (not g: the column group's index above)
#if defined(MOE_SITU) && defined(MOE_TILES)  // (Inkling 2: the gate-up scale on both, then situ)
      const float es = esc_gu[e];
      v = gemm_situ(gate * es, v * es);
#else
      v *= FFN_ACT(gate);
#endif
    }
    intel_sub_group_block_write(cp, as_uint(v));
  }
#ifdef W8I_TG
  }
#endif
#ifdef MOE_TILES
  }
#endif
}
