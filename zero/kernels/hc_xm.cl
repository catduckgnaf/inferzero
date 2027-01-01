// Taken over from inferzero-140V (MarkusSecundus, Apache License 2.0; NOTICE), written for the Arc 140V. Changed here:
// hx_quant writes the input sums too (absum), which the dense products of types with a minimum read.
// The hyper-connection mixers of a prompt chunk on the matrix units of Xe2, in 16-bit floats (Qwen4 on the Arc 140V,
// fast mode; ARC_HC_XM). ops_flashnext.cl's prompt form writes and reads ~840 MB a mixer of a 4,096-token chunk
// (streams, normed values, gates, all as floats) between products of 10 - 40 MB. Here
//  - the residual streams are halves in tiles of 16 tokens: x [t / 16][stream][k / 16][16 tokens][16 values], a piece
//    of 512 bytes, which is what a product on the units takes and what every kernel here reads and writes at once;
//  - hx_down: the output of the block before added to the streams, each stream's 1 / rms and the down projection; the
//    normed values are never stored: the norm's weights are in the down projection's staged rows (hx_stage), 1 / rms is
//    applied to its sums (hx_lo);
//  - hx_up: the up projection, its gates and the mean over the streams in registers.
// The products are 16-bit float ones: no rounding of the inputs to int8, no second pass.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
// (E: values a stream, LR: the low rank; Qwen4 35B-A3B 2,048 and 256, Qwen3.8 Flash Next 2,560 and 320)
#ifndef E
#define E 2048
#endif
#define HC 4
#ifndef LR
#define LR 256
#endif
#define NGR (LR / 16 + 1)  // (groups of 16 outputs of the down projection: the low-rank ones and the inject logits)
// piece q (of E / 16) of stream c of token tile t, in halves
#define HX_AT(t, c, q) (((size_t)(t) * HC + (c)) * (E / 16) + (q)) * 256
#define H16(v) as_half16(v)
inline ushort16 rd16(__global const ushort* p) { return (ushort16)(intel_sub_group_block_read_us8(p),
    intel_sub_group_block_read_us8(p + 128)); }
inline void wr16(__global ushort* p, ushort16 v) { intel_sub_group_block_write_us8(p, v.lo);
    intel_sub_group_block_write_us8(p + 128, v.hi); }

#ifdef HX_CONV
// float rows [T][HC E] into tiles of halves, and back. grid (16 * HC, T / 16), local (16, 1). Rows past T: zeros
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_in(__global const float* x, __global ushort* xh, int T) {
  const int c = get_group_id(0), t = get_group_id(1);
  for (int q = 0; q < E / 16; ++q) {
    half16 h = 0;
    _Pragma("unroll") for (int i = 0; i < 16; ++i)
      if (t * 16 + i < T) ((half*)&h)[i] = convert_half(as_float(intel_sub_group_block_read((__global const uint*)x
          + ((size_t)(t * 16 + i) * HC + c) * E + q * 16)));
    wr16(xh + HX_AT(t, c, q), as_ushort16(h));
  }
}
__attribute__((intel_reqd_sub_group_size(16)))
// (rows r0 .. r0 + T - 1 as rows `to` ..)
__kernel void hx_out(__global float* x, __global const ushort* xh, int r0, int T, int to) {
  const int c = get_group_id(0), t = get_group_id(1);
  if (t * 16 + 15 < r0 || t * 16 >= r0 + T) return;
  for (int q = 0; q < E / 16; ++q) {
    const half16 h = H16(rd16(xh + HX_AT(t, c, q)));
    _Pragma("unroll") for (int i = 0; i < 16; ++i)
      if (t * 16 + i >= r0 && t * 16 + i < r0 + T) intel_sub_group_block_write((__global uint*)x + ((size_t)(t * 16 + i
          - r0 + to) * HC + c) * E + q * 16, as_uint(convert_float(((half*)&h)[i])));
  }
}
#endif

#ifdef HX_ADD
// x += g [token][stream] out [token][E] floats: where no mixer follows at once (else hx_down does it, -DHX_PEND).
// grid (16 * HC, T / 16), local (16, 1)
#define HX_OR(t, i, q) as_float8(intel_sub_group_block_read8((__global const uint*)out + (size_t)((t) * 16 + (i)) * E \
    + (q) * 16))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_add(__global ushort* xh, __global const float* out, __global const float* g) {
  const int c = get_group_id(0), t = get_group_id(1), lane = get_sub_group_local_id();
  const float gl = g[(size_t)(t * 16 + lane) * HC + c];
  __attribute__((opencl_unroll_hint(1))) for (int q = 0; q < E / 16; q += 8) {
    half16 x[8];
    _Pragma("unroll") for (int j = 0; j < 8; ++j) x[j] = H16(rd16(xh + HX_AT(t, c, q + j)));
    _Pragma("unroll") for (int i = 0; i < 16; ++i) {
      const float8 o = HX_OR(t, i, q);
      const float gi = sub_group_broadcast(gl, i);
      _Pragma("unroll") for (int j = 0; j < 8; ++j) ((half*)&x[j])[i] = convert_half(fma(gi, ((float*)&o)[j],
          convert_float(((half*)&x[j])[i])));
    }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) wr16(xh + HX_AT(t, c, q + j), as_ushort16(x[j]));
  }
}
#endif

// ---- products of halves: 8 rows by 16 outputs over 16 values. a: 8 rows of 16 halves (4 registers), w: 16 outputs'
// pairs (8 registers)
#define HX_DEF4(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define HX_LD1(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" : "=rw"(v) \
    : "rw"((ulong)(p)));
#define HX_LD(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" :: "rw"(v), \
    "rw"((ulong)(p)));
// 16 rows (a: 8 registers) by 16 outputs: c 8 registers of halves [row][output]
#define HX_MUL(c, a, w)                                                                                         \
  __asm__ volatile("{\n.decl CL v_type=G type=hf num_elts=128 alias=<%0,0>\n" \
                   ".decl CH v_type=G type=hf num_elts=128 alias=<%0,256>\n" \
          ".decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n.decl AH v_type=G type=ud num_elts=64 alias=<%1,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n"                                               \
          "dpas.hf.hf.8.8 (M1_NM, 16) CL.0 CL.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.hf.hf.8.8 (M1_NM, 16) CH.0 CH.0 WU.0 AH(0,0)\n}\n" :: "rw"(c), "rw"(a), "rw"(w));

#ifdef HX_DOWN
// 16 tokens' 16 floats, x of them in: rows of E floats
#define HX_STR1(x) #x
#define HX_STR(x) HX_STR1(x)
#define HX_YW HX_STR(HX_YB) ",0xF," HX_STR(HX_YB)
#define HX_PFY(p, x) __asm__ volatile("lsc_load_block2d.ugm.ca.ca (M1_NM, 1) %%null:d32.16x16nn flat[%0," HX_YW \
    ",%1,0x0]\n" :: "rw"((ulong)(p)), "rw"(x));
#define HX_LDY(v, p, x) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32.16x16nn flat[%1," HX_YW ",%2,0x0]\n" \
    : "=rw"(v) : "rw"((ulong)(p)), "rw"(x));
// (token n's 16 values, four registers of sums in turn: computed in floats and rounded once, as hx_add does)
#define HX_MR(r, a, n, v) \
  "mov (M1_NM, 16) TV(" #v ",0)<1> XV(" #r "," #a ")<1;1,0>\n" \
  "mad (M1_NM, 16) TV(" #v ",0)<1> YV(" #n ",0)<1;1,0> GV(0," #n ")<0;1,0> TV(" #v ",0)<1;1,0>\n" \
  "mov (M1_NM, 16) DV(" #r "," #a ")<1> TV(" #v ",0)<1;1,0>\n"
#define HX_MADS HX_MR(0, 0, 0, 0) HX_MR(0, 16, 1, 1) HX_MR(1, 0, 2, 2) HX_MR(1, 16, 3, 3) HX_MR(2, 0, 4, 0) \
  HX_MR(2, 16, 5, 1) HX_MR(3, 0, 6, 2) HX_MR(3, 16, 7, 3) HX_MR(4, 0, 8, 0) HX_MR(4, 16, 9, 1) HX_MR(5, 0, 10, 2) \
  HX_MR(5, 16, 11, 3) HX_MR(6, 0, 12, 0) HX_MR(6, 16, 13, 1) HX_MR(7, 0, 14, 2) HX_MR(7, 16, 15, 3)
#define HX_YD(d, \
    x) "{\n.decl DV v_type=G type=hf num_elts=256 alias=<" d ",0>\n.decl XV v_type=G type=hf num_elts=256 alias=<" x \
    ",0>\n"
// d = x + g y, x and d halves. g: a float a lane, the lane's token's
#define HX_PLUS1(d, x, y, g) __asm__ volatile(HX_YD("%0", "%1") \
    ".decl YV v_type=G type=f num_elts=256 alias=<%2,0>\n.decl GV v_type=G type=f num_elts=16 alias=<%3,0>\n" \
    ".decl TV v_type=G type=f num_elts=64 align=GRF\n" HX_MADS "}\n" : "=rw"(d) : "rw"(x), "rw"(y), "rw"(g));
// s [token][16] += x^2 in floats
#define HX_SR(r, a, \
    n) "mad (M1_NM, 16) SV(" #n ",0)<1> XV(" #r "," #a ")<1;1,0> XV(" #r "," #a ")<1;1,0> SV(" #n ",0)<1;1,0>\n"
#define HX_SQ(s, \
    x) __asm__ \
    volatile("{\n.decl SV v_type=G type=f num_elts=256 alias=<%0,0>\n" \
             ".decl XV v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
  HX_SR(0, 0, 0) HX_SR(0, 16, 1) HX_SR(1, 0, 2) HX_SR(1, 16, 3) HX_SR(2, 0, 4) HX_SR(2, 16, 5) HX_SR(3, 0, 6) HX_SR(3, \
      16, 7) \
  HX_SR(4, 0, 8) HX_SR(4, 16, 9) HX_SR(5, 0, 10) HX_SR(5, 16, 11) HX_SR(6, 0, 12) HX_SR(6, 16, 13) HX_SR(7, 0, \
      14) HX_SR(7, 16, 15) "}\n" :: "rw"(s), "rw"(x));
#define HX_MZ(n) "mov (M1_NM, 32) SV(" #n ",0)<1> 0x0:f\n"
#define HX_SQ0(s) __asm__ volatile("{\n.decl SV v_type=G type=f num_elts=256 alias=<%0,0>\n" HX_MZ(0) HX_MZ(2) \
    HX_MZ(4) HX_MZ(6) HX_MZ(8) HX_MZ(10) HX_MZ(12) HX_MZ(14) "}\n" : "=rw"(s));
#define HX_MC(n) "mov (M1_NM, 32) DV(" #n ",0)<1> SV(" #n ",0)<1;1,0>\n"
#define HX_SQGET(d, s) float16 d; \
    __asm__ volatile("{\n.decl SV v_type=G type=f num_elts=256 alias=<%1,0>\n" \
                     ".decl DV v_type=G type=f num_elts=256 alias=<%0,0>\n" \
  HX_MC(0) HX_MC(2) HX_MC(4) HX_MC(6) HX_MC(8) HX_MC(10) HX_MC(12) HX_MC(14) "}\n" : "=rw"(d) : "rw"(s));
#define HX_SAME(d, \
    x) __asm__ \
    volatile("{\n.decl DV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
             ".decl SV v_type=G type=f num_elts=128 alias=<%1,0>\n" HX_MC(0) HX_MC(2) HX_MC(4) HX_MC(6) "}\n" : \
        "=rw"(d) : "rw"(x));

// p [t / 16][stream][16 outputs' group][16 tokens][16 outputs] halves: the down projection's sums over each stream
// alone (x, whose 1 / rms comes after). w: the staged rows, [output group of 16][stream][k / 16][8][16] pairs of
// halves, the norm's weights in them. rinv [token][stream]: 1 / rms of the streams.
// -DHX_PEND: hx_add's work first, bit for bit: the output of the block before, floats [token][E] (out, its weights g),
// added to the streams, which are written back. HX_YB: out's row in bytes less 1.
// A work-group of LR / 64 threads (4, 5) takes 64 tokens of a stream. The first four read 16 of them each, add, write
// them back in their place and leave them in local memory (their own 16 times the inject outputs besides); then each
// multiplies all 64 by its 64 outputs: a piece of the streams is read from memory once, and a piece of the rows
// serves 64 tokens. One thread for 16 tokens and all outputs took 2.27 ms instead of 1.69: four times the rows' bytes
// from the L2 cache; two launches, hx_add and the product, 1.56 + 1.05. grid (tiles of 64 tokens * HC * LR / 4),
// local LR / 4
#define HX_ZERO(g) HX_DEF4(c##g##0) HX_DEF4(c##g##1) HX_DEF4(c##g##2) HX_DEF4(c##g##3)
#define HX_CA(g) ushort16 c##g##0, c##g##1, c##g##2, c##g##3; HX_ZERO(g)
#define HX_WL1(s, g) HX_LD1(w##s, wp + (size_t)(g) * WG, "0x0")
#define HX_WN(s, g) HX_LD(w##s, wp + (size_t)(g) * WG + 256, "0x0")
#define HX_SLD(v, p, o) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a32\n" : "=rw"(v) \
    : "rw"((uint)(p)));
#define HX_SST(v, p) __asm__ volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d64x64t\n" :: "rw"(v), "rw"((uint)(p)));
#define HX_PO(g) wr16(pp + (g0 + g) * 256, as_ushort16(c##g##0)); wr16(pp + (HC * NGR + g0 + g) * 256, \
    as_ushort16(c##g##1)); \
  wr16(pp + (2 * HC * NGR + g0 + g) * 256, as_ushort16(c##g##2)); wr16(pp + (3 * HC * NGR + g0 + g) * 256, \
      as_ushort16(c##g##3));
#define HX_R4(g) HX_MUL(c##g##0, b0, w##g) HX_MUL(c##g##1, b1, w##g) HX_MUL(c##g##2, b2, w##g) HX_MUL(c##g##3, b3, w##g)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_down(__global ushort* xh, __global const ushort* w, __global ushort* p,
                      __global const float* out, __global const float* g, __global float* rinv, float eps) {
  __local ushort sl[2 * 4 * 256] __attribute__((aligned(64)));
  const int th = get_sub_group_id(), me = min(th, 3), lane = get_sub_group_local_id(), c = get_group_id(0) % HC, g0 = th
      * 4;
  const bool rd = LR == 256 || th < 4;
  const int t = get_group_id(0) / HC * 4;
  const size_t WG = (size_t)HC * (E / 16) * 256;
  __global ushort *x0 = xh + HX_AT(t + me, c, 0), *pp = p + (size_t)(t * HC + c) * NGR * 256;
  __global const ushort* wp = w + (size_t)g0 * WG + (size_t)c * (E / 16) * 256;
  __global const float* yt = out + (size_t)(t + me) * 16 * E;
  ushort16 xn, w0, w1, w2, w3, w4;
  HX_LD1(xn, x0, "0x0")
#ifdef HX_PEND
  const float gl = g[(size_t)((t + me) * 16 + lane) * HC + c];
  const int y0 = 0;
  HX_PFY(yt, y0)
#endif
  HX_WL1(0, 0) HX_WL1(1, 1) HX_WL1(2, 2) HX_WL1(3, 3) HX_WL1(4, NGR - 1 - g0)
  HX_CA(0) HX_CA(1) HX_CA(2) HX_CA(3)
  ushort16 ci;
  HX_DEF4(ci)
  float16 s0;
  HX_SQ0(s0)
  const uint sb = (uint)(ulong)sl;
  __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < E / 16; ++k) {
    if (rd) {
      half16 a;
#ifdef HX_PEND
      // (out's piece, 16 registers: no room for them beside b0 .. b3, so the piece after it is asked into the L1 cache)
      const int yx = k * 16, yp = min(yx + 16, E - 16);
      float16 y;
      HX_LDY(y, yt, yx)
      HX_PFY(yt, yp)
      HX_PLUS1(a, xn, y, gl)
      wr16(x0, as_ushort16(a));
#else
      HX_SAME(a, xn)
#endif
      HX_SST(a, sb + (k & 1) * 2048 + me * 512)
      x0 += 256;
      HX_LD(xn, x0, "0x0")
      HX_SQ(s0, a)
      HX_MUL(ci, a, w4) HX_WN(4, NGR - 1 - g0)
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ushort16 b0, b1, b2, b3;
    const uint sk = sb + (k & 1) * 2048;
    HX_SLD(b0, sk, "0x0") HX_SLD(b1, sk, "0x200") HX_SLD(b2, sk, "0x400") HX_SLD(b3, sk, "0x600")
    HX_R4(0) HX_WN(0, 0) HX_R4(1) HX_WN(1, 1) HX_R4(2) HX_WN(2, 2) HX_R4(3) HX_WN(3, 3)
    wp += 256;
  }
  HX_PO(0) HX_PO(1) HX_PO(2) HX_PO(3)
  if (!rd) return;
  wr16(pp + (size_t)(me * HC * NGR + NGR - 1) * 256, as_ushort16(ci));
  HX_SQGET(d, s0)
  float r = 0;
  _Pragma("unroll") for (int j = 0; j < 16; ++j) { const float v = sub_group_reduce_add(((const float*)&d)[j]); r =
      lane == j ? v : r; }
  rinv[(size_t)((t + me) * 16 + lane) * HC + c] = rsqrt(r * (1.0f / E) + eps);
}
#endif

#ifdef HX_LO
// a [t / 16][k / 16][16 tokens][16]: silu(lo / HC) of the low-rank values, lo the streams' sums times their 1 / rms; g
// [token][stream] = 2 sigmoid(inject / HC), hx_add's. grid (16, T / 16), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_lo(__global const ushort* p, __global const float* rinv, __global ushort* a, __global float* g,
    int T) {
  const int t = get_group_id(1), lane = get_sub_group_local_id();
  float r[HC];
  _Pragma("unroll") for (int c = 0; c < HC; ++c) r[c] = t * 16 + lane < T ? rinv[(size_t)(t * 16 + lane) * HC + c]
      * (1.0f / HC) : 0.0f;
  for (int n = 0; n < NGR; ++n) {
    float16 s = 0;
    _Pragma("unroll") for (int c = 0; c < HC; ++c) {
      const half16 v = H16(rd16(p + ((size_t)(t * HC + c) * NGR + n) * 256));
      _Pragma("unroll") for (int i = 0; i < 16; ++i) ((float*)&s)[i] += convert_float(((half*)&v)[i])
          * sub_group_broadcast(r[c], i);
    }
    if (n < NGR - 1) {
      s = s * native_recip(1.0f + native_exp(-s));
      wr16(a + ((size_t)t * (LR / 16) + n) * 256, as_ushort16(convert_half16(s)));
    } else if (lane < HC) {
      _Pragma("unroll") for (int i = 0; i < 16; ++i) g[(size_t)(t * 16 + i) * HC + lane] = 2.0f / (1.0f
          + exp(-((float*)&s)[i]));
    }
  }
}
#endif

#ifdef HX_UP
// mixed [t / 16][e / 16][16 tokens][16] halves = the mean over the streams of x rinv nw sigmoid(w a). w: the staged
// rows, [stream][e / 16][k / 16][8][16] pairs of halves; nw [HC][E]: the norm's weights. An item is 64 tokens x 32
// values. grid (groups * 512), local 512
#define HX_G2(M) M(0) M(1)
#define HX_ACC(g) ushort16 c##g##0, c##g##1, c##g##2, c##g##3;
#define HX_ZERO(g) HX_DEF4(c##g##0) HX_DEF4(c##g##1) HX_DEF4(c##g##2) HX_DEF4(c##g##3)
#define HX_ROW4(g) HX_MUL(c##g##0, a0, w##g) HX_MUL(c##g##1, a1, w##g) HX_MUL(c##g##2, a2, w##g) HX_MUL(c##g##3, a3, \
    w##g)
// (the sums as they are now: to the compiler they never change)
#define HX_GET(v, c) half16 v; \
    __asm__ volatile("{\n.decl SV v_type=G type=ud num_elts=128 alias=<%1,0>\n" \
                     ".decl DV v_type=G type=ud num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> SV(0,0)<1;1,0>\nmov (M1_NM, 32) DV(2,0)<1> SV(2,0)<1;1,0>\n" \
  "mov (M1_NM, 32) DV(4,0)<1> SV(4,0)<1;1,0>\nmov (M1_NM, 32) DV(6,0)<1> SV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#define HX_ADD4(m, \
    y) __asm__ \
    volatile("{\n.decl MV v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
             ".decl YV v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
  "add (M1_NM, 32) MV(0,0)<1> MV(0,0)<1;1,0> YV(0,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(1,0)<1> MV(1,0)<1;1,0> YV(1,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(2,0)<1> MV(2,0)<1;1,0> YV(2,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(3,0)<1> MV(3,0)<1;1,0> YV(3,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(4,0)<1> MV(4,0)<1;1,0> YV(4,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(5,0)<1> MV(5,0)<1;1,0> YV(5,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(6,0)<1> MV(6,0)<1;1,0> YV(6,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(7,0)<1> MV(7,0)<1;1,0> YV(7,0)<1;1,0>\n}\n" :: "rw"(m), "rw"(y));
#define HX_EPI(g, i)                                                                                            \
  {                                                                                                             \
    HX_GET(z, c##g##i)                                                                                          \
    half16 x;                                                                                                   \
    HX_LD1(x, xh + HX_AT(t + i, c, e0 + g), "0x0")                                                              \
    const half16 s = native_recip(1.0h + native_exp(-z));                                                       \
    half16 y;                                                                                                   \
    _Pragma("unroll") for (int j = 0; j < 16; ++j) ((half*)&y)[j] = ((half*)&x)[j] * nw##g * ((half*)&s)[j] \
        * sub_group_broadcast(r##i, j); \
    HX_ADD4(m##g##i, y)                                                                                         \
  }
#define HX_PUT(g, i) { HX_GET(v, m##g##i) wr16(mixed + ((size_t)(t + i) * (E / 16) + e0 + g) * 256, as_ushort16(v)); }
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_up(__global const ushort* xh, __global const ushort* w, __global const ushort* a,
    __global const float* rinv,
                    __global const float* nw, __global ushort* mixed, int tiles) {
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id();
  const size_t WG = (LR / 16) * 256, AS = (LR / 16) * 256;
  for (int q = get_sub_group_id();; q += nsg) {
    // (a core takes 16 items of a tile of 64 tokens together; a quarter of the values for all tiles first: its rows, 1
    //  MB, stay in the L2 cache)
    const int vi = (q / 16 * ng + get_group_id(0)) * 16 + q % 16;
    if (vi >= tiles * (E / 32)) break;
    const int t = vi / 16 % tiles * 4, e0 = (vi / 16 / tiles * 16 + vi % 16) * 2;
    ushort16 m00, m01, m02, m03, m10, m11, m12, m13;  // (the means, changed in place as the sums are)
    HX_DEF4(m00) HX_DEF4(m01) HX_DEF4(m02) HX_DEF4(m03) HX_DEF4(m10) HX_DEF4(m11) HX_DEF4(m12) HX_DEF4(m13)
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < HC; ++c) {
      __global const ushort *wp = w + ((size_t)c * (E / 16) + e0) * WG, *ap = a + (size_t)t * AS;
      ushort16 a0, a1, a2, a3, w0, w1;
      HX_G2(HX_ACC)
      HX_LD1(a0, ap, "0x0") HX_LD1(a1, ap + AS, "0x0") HX_LD1(a2, ap + 2 * AS, "0x0") HX_LD1(a3, ap + 3 * AS, "0x0")
      HX_LD1(w0, wp, "0x0") HX_LD1(w1, wp + WG, "0x0")
      HX_G2(HX_ZERO)
      __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < LR / 16; ++k) {
        ap += 256, wp += 256;
        HX_ROW4(0) HX_LD(w0, wp, "0x0") HX_ROW4(1) HX_LD(w1, wp + WG, "0x0")
        HX_LD(a0, ap, "0x0") HX_LD(a1, ap + AS, "0x0") HX_LD(a2, ap + 2 * AS, "0x0") HX_LD(a3, ap + 3 * AS, "0x0")
      }
#define HX_RI(i) const half r##i = convert_half(rinv[(size_t)((t + i) * 16 + lane) * HC + c] * (1.0f / HC));
#define HX_NW(g) const half nw##g = convert_half(as_float(intel_sub_group_block_read((__global const uint*)nw + c * E \
    + (e0 + g) * 16)));
      HX_RI(0) HX_RI(1) HX_RI(2) HX_RI(3) HX_NW(0) HX_NW(1)
      HX_EPI(0, 0) HX_EPI(1, 0) HX_EPI(0, 1) HX_EPI(1, 1) HX_EPI(0, 2) HX_EPI(1, 2) HX_EPI(0, 3) HX_EPI(1, 3)
    }
    HX_PUT(0, 0) HX_PUT(1, 0) HX_PUT(0, 1) HX_PUT(1, 1) HX_PUT(0, 2) HX_PUT(1, 2) HX_PUT(0, 3) HX_PUT(1, 3)
  }
}
#endif

#ifdef HX_QUANT
// The block's input: mixed's rows as int8 with a scale every 32 values, as ops.cl quant_store16 (act32) leaves them: aq
// [token][E], asc [E / 32][M]. Rows T .. M - 1: zeros. grid (16 * E / 128, M / 16), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_quant(__global const ushort* mixed, __global char* aq, __global float* asc, __global ushort* absum,
                       int M, int T) {
  const int c = get_group_id(0) * 128, t = get_group_id(1), lane = get_sub_group_local_id();
  half16 x[8];
  _Pragma("unroll") for (int j = 0; j < 8; ++j) x[j] = H16(rd16(mixed + ((size_t)t * (E / 16) + c / 16 + j) * 256));
  _Pragma("unroll") for (int i = 0; i < 16; ++i) {
    const int m = t * 16 + i;
    if (m >= M) break;
    uchar8 q;
    float4 s;
    int8 ab;
    _Pragma("unroll") for (int b = 0; b < 4; ++b) {
      const half u = m < T ? ((half*)&x[2 * b])[i] : 0.0h, v = m < T ? ((half*)&x[2 * b + 1])[i] : 0.0h;
      const float a = convert_float(sub_group_reduce_max(fmax(fabs(u), fabs(v))));
      const float r = a > 0.0f ? 127.0f / a : 0.0f;
      ((float*)&s)[b] = a * (1.0f / 127.0f);
      const char i0 = convert_char_rte(convert_float(u) * r), i1 = convert_char_rte(convert_float(v) * r);
      ((uchar*)&q)[2 * b] = as_uchar(i0), ((uchar*)&q)[2 * b + 1] = as_uchar(i1);
      ((int*)&ab)[2 * b] = sub_group_reduce_add((int)i0), ((int*)&ab)[2 * b + 1] = sub_group_reduce_add((int)i1);
    }
    intel_sub_group_block_write_uc8((__global uchar*)aq + (size_t)m * E + c, q);
    if (lane < 8) absum[(size_t)(c / 16 + lane) * M + m] = (ushort)(short)((const int*)&ab)[lane];
    if (lane < 4) asc[(size_t)(c / 32 + lane) * M + m] = lane == 0 ? s.x : lane == 1 ? s.y : lane == 2 ? s.z : s.w;
  }
}
#endif

// ==== A pass of 1 - 8 rows (TR): generation, a check of drafts. The projections' rows lie 16 side by side (dword x of
// the group's row r at x * 16 + r; zero/gemm/strategies/mixer_xm.h turns them at load): down Q8_0 (68 dwords for 256
// values: 8 half scales, the values), up the file's Q6_K (54: low nibbles, upper pairs of bits, 16 int8 scales, d). The
// streams stay floats. Two launches a mixer, three from five rows on; the block output's step into the streams is in
// the first two
// (slices of SL values, 256 or 512, that the down projection's sums are made in: KS, KC a stream. A thread has 16 rows
//  of one, so the shorter ones are for a GPU with threads for all of them)
#ifndef SL
#define SL 512
#endif
#define KS (HC * E / SL)
#define KC (KS / HC)
#define DNR (LR + 16)      // (the down projection's rows)
#define HX_STR_(x) #x
#define HX_STR(x) HX_STR_(x)
#if defined(HX1_DOWN) || defined(HX1_UP) || defined(HX_STAGET)
#ifndef TR
#define TR 1
#endif
#if TR == 1
typedef half hr_t;
#elif TR == 2
typedef half2 hr_t;
#elif TR <= 4
typedef half4 hr_t;
#else
typedef half8 hr_t;
#endif
// sums of TR rows by 16 outputs over 16 values: a: TR rows of 16 halves, w: 16 outputs' pairs
#define HX_MULR(c, a, \
    w) __asm__ \
    volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n" \
             ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
  "dpas.hf.hf.8." HX_STR(TR) " (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n}\n" : "+rw"(c) : "rw"(a), "rw"(w));
// two registers of pairs from four bytes of 16 rows: v(b0, b1), v(b2, b3) as halves less OFF (1536 + b by its bits),
// times the rows' scale s (each twice). BT: the bytes' type
#define HX_PAIRS(o, r, s, BT, BIAS, \
    OFF) __asm__("{\n.decl RB v_type=G type=" BT \
    " num_elts=64 alias=<%1,0>\n.decl P0 v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
  ".decl P1 v_type=G type=hf num_elts=32 alias=<%0,64>\n.decl U0 v_type=G type=w num_elts=32 alias=<%0,0>\n" \
  ".decl U1 v_type=G type=w num_elts=32 alias=<%0,64>\n" \
  ".decl SC v_type=G type=hf num_elts=32 alias=<%2,0>\n"                                                        \
  "add (M1_NM, 32) U0(0,0)<1> RB(0,0)<4;2,1> " BIAS ":w\nadd (M1_NM, 32) U1(0,0)<1> RB(0,2)<4;2,1> " BIAS ":w\n"  \
  "add (M1_NM, 32) P0(0,0)<1> P0(0,0)<1;1,0> " OFF ":hf\nadd (M1_NM, 32) P1(0,0)<1> P1(0,0)<1;1,0> " OFF ":hf\n"  \
  "mul (M1_NM, 32) P0(0,0)<1> P0(0,0)<1;1,0> SC(0,0)<1;1,0>\n" \
  "mul (M1_NM, 32) P1(0,0)<1> P1(0,0)<1;1,0> SC(0,0)<1;1,0>\n}\n" : "=rw"(o) : "rw"(r), "rw"(s));
inline uint hx_2h(half v) { return upsample(as_ushort(v), as_ushort(v)); }
inline float xm_halff(uint v) { return vload_half(0, (const __private half*)&v); }
// (a stream's squares, from its slices')
inline float hx_ss(__global const float* q) {
#if KC == 4
  const float4 v = vload4(0, q);
  return v.x + v.y + v.z + v.w;
#elif KC == 8
  const float8 v = vload8(0, q);
  const float4 u = v.lo + v.hi;
  return u.x + u.y + u.z + u.w;
#else
  float s = 0;
  _Pragma("unroll") for (int i = 0; i < KC; ++i) s += q[i];
  return s;
#endif
}
#endif

#ifdef HX1_DOWN
// p [t][KS][DNR]: the sums over each slice; sq [t][KS]: the streams' squares over it; gw [t][HC]: the weights of the
// block's output in the streams (2 sigmoid(inject / HC), 0 with add 0), kept for hx1_up. An item is 16 rows of w x a
// slice. grid (groups * L), local L
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx1_down(__global const float* x, __global const float* out, __global const float* inj,
    __global const float* nw, __global const uint* w,
                       __global float* p, __global float* sq, __global float* gw, int add) {
  const int ng = get_num_groups(0), lane = get_sub_group_local_id();
  for (int vi = get_group_id(0) + get_sub_group_id() * ng; vi < NGR * KS; vi += ng * get_num_sub_groups()) {
    const int g = vi % NGR, s = vi / NGR, c = s / KC, k0 = s * SL, e0 = k0 % E;
    __global const uint* wp = w + ((size_t)g * (HC * E / 256) + s * (SL / 256)) * 68 * 16;
    // (asked for before the inputs are made)
    uint8 r0 = intel_sub_group_block_read8(wp + 64), r1 = intel_sub_group_block_read8(wp + 192);
    uint4 sc = intel_sub_group_block_read4(wp);
    hr_t a[SL / 16];
    _Pragma("unroll") for (int t = 0; t < TR; ++t) {
      const float gg = add ? 2.0f / (1.0f + exp(-inj[t * DNR + LR + c] * (1.0f / HC))) : 0.0f;
      float ss = 0;
      _Pragma("unroll") for (int q = 0; q < SL / 128; ++q) {
        float8 v = as_float8(intel_sub_group_block_read8((__global const uint*)x + (size_t)t * HC * E + k0 + q * 128));
        if (add) v += gg * as_float8(intel_sub_group_block_read8((__global const uint*)out + (size_t)t * E + e0 + q
            * 128));
        const half8 h = convert_half8(v * as_float8(intel_sub_group_block_read8((__global const uint*)nw + k0 + q
            * 128)));
        _Pragma("unroll") for (int j = 0; j < 8; ++j) ((half*)&a[q * 8 + j])[t] = ((half*)&h)[j];
        if (g == 0) { const float8 y = v * v; const float4 z = y.lo + y.hi; ss += z.x + z.y + z.z + z.w; }
      }
      if (g == 0) {
        ss = sub_group_reduce_add(ss);
        if (lane == 0) sq[t * KS + s] = ss;
        if (lane == 0 && s % KC == 0) gw[t * HC + c] = gg;
      }
    }
    hr_t acc = 0;
    _Pragma("unroll") for (int b = 0; b < SL / 32; ++b) {  // (32 values: a scale, 8 dwords)
      const uint sw = ((uint*)&sc)[b % 8 / 2];
      const uint s2 = hx_2h(as_half((ushort)(b & 1 ? sw >> 16 : sw)));
      const uint8 rr = b & 1 ? r1 : r0;
      if (b & 1) {
        const int n = b + 1;
        if (n < SL / 32) {
          const int at = (n / 8 * 68 + 4 + n % 8 * 8) * 16;
          r0 = intel_sub_group_block_read8(wp + at), r1 = intel_sub_group_block_read8(wp + at + 128);
          if (n == 8) sc = intel_sub_group_block_read4(wp + 68 * 16);
        }
      }
      _Pragma("unroll") for (int h = 0; h < 2; ++h) {
        uint8 pw;
        uint2 q0, q1, q2, q3;
        HX_PAIRS(q0, ((uint*)&rr)[4 * h], s2, "b", "0x6600", "0xE600") HX_PAIRS(q1, ((uint*)&rr)[4 * h + 1], s2, "b",
            "0x6600", "0xE600")
        HX_PAIRS(q2, ((uint*)&rr)[4 * h + 2], s2, "b", "0x6600", "0xE600") HX_PAIRS(q3, ((uint*)&rr)[4 * h + 3], s2,
            "b", "0x6600", "0xE600")
        pw = (uint8)(q0, q1, q2, q3);
        HX_MULR(acc, a[b * 2 + h], pw)
      }
    }
    _Pragma("unroll") for (int t = 0; t < TR; ++t) intel_sub_group_block_write((__global uint*)p + ((size_t)t * KS + s)
        * DNR + g * 16, as_uint(convert_float(((half*)&acc)[t])));
  }
}
#endif

#ifdef HX1_UP
// mp [t][stream][E] floats: each stream's part of the block's input; x: the streams with the block's output in them
// (add); lo's inject logits into inj for the next step. A work-group makes the up projection's input once. An item is
//  16 rows of w. grid (groups * L), local L
// (the 16 rows' values of a stream: the block's output added, normed, gated)
// -DHX_QEND=n (one row to four): a work-group has n outputs (64, 128 or 256) of all four streams, so it adds the
// streams itself and makes the block's input as hx1_quant does (mixed, aq, asc, absum; rows T .. M - 1 are left as they
// are); mp is not written. hx1_quant's launch and the wait for it go. grid (E / n * L), local L = n * HC: a thread for
// 16 rows of w
#ifdef HX_QEND
#define QG (HX_QEND / 16)  // (a stream's threads in a work-group)
#define HX_OUTV(val) \
  intel_sub_group_block_write((__local uint*)ms + (size_t)(t * HC + c) * HX_QEND + e % HX_QEND, as_uint(val))
#define HX_QARG , __global float* mixed, __global char* aq, __global float* asc, __global ushort* absum, int M
#else
#define HX_OUTV(val) intel_sub_group_block_write((__global uint*)mp + ((size_t)t * HC + c) * E + e, as_uint(val))
#define HX_QARG
#endif
#define HX_EPILOGUE \
  const int c = vi / (E / 16), e = vi % (E / 16) * 16; \
  const float nwv = as_float(intel_sub_group_block_read((__global const uint*)nw + c * E + e)) * (1.0f / HC); \
  float rc[TR]; \
  _Pragma("unroll") for (int t = 0; t < TR; ++t) rc[t] = rsqrt(hx_ss(sq + t * KS + c * KC) / E + eps); \
  _Pragma("unroll") for (int t = 0; t < TR; ++t) { \
    __global float* xp = x + ((size_t)t * HC + c) * E + e; \
    float v = as_float(intel_sub_group_block_read((__global const uint*)xp)); \
    if (add) { \
      v += gw[t * HC + c] * as_float(intel_sub_group_block_read((__global const uint*)out + (size_t)t * E + e)); \
      intel_sub_group_block_write((__global uint*)xp, as_uint(v)); \
    } \
    HX_OUTV(v * rc[t] * nwv / (1.0f + exp(-convert_float(((half*)&acc)[t])))); \
  }
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx1_up(__global float* x, __global const float* out, __global float* inj, __global const float* nw,
    __global const uint* w, __global const float* p,
                     __global const float* sq, __global const float* gw, __global float* mp, float eps,
                         int add HX_QARG) {
  __local ushort la[TR * LR];
#ifdef HX_QEND
  __local float ms[TR * HC * HX_QEND];
#endif
  const int ng = get_num_groups(0), nsg = get_num_sub_groups(), sg = get_sub_group_id(), lane =
      get_sub_group_local_id();
  for (int i = sg; i < TR * NGR; i += nsg) {
    const int t = i / NGR, n = i % NGR;
    float r4[HC];
    _Pragma("unroll") for (int c = 0; c < HC; ++c) r4[c] = rsqrt(hx_ss(sq + t * KS + c * KC) / E + eps);
    float v = 0;
    _Pragma("unroll") for (int s = 0; s < KS; ++s) v += r4[s / KC]
        * as_float(intel_sub_group_block_read((__global const uint*)p + ((size_t)t * KS + s) * DNR + n * 16));
    if (n < NGR - 1) {
      v *= 1.0f / HC;
      intel_sub_group_block_write_us(la + t * LR + n * 16, as_ushort(convert_half(v / (1.0f + exp(-v)))));
    } else if (get_group_id(0) == 0 && lane < HC) inj[t * DNR + LR + lane] = v;
  }
  // (the rows asked for before the wait)
#ifdef HX_QEND
  const int vi = sg / QG * (E / 16) + get_group_id(0) * QG + sg % QG;
#else
  const int vi = get_group_id(0) + sg * ng;
#endif
  __global const uint* wp = w + (size_t)vi * 54 * 16;
  const bool on = vi < HC * E / 16;
  uint8 l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0;
  uint4 sd = 0;
  uint dw = 0;
  if (on) {
    sd = intel_sub_group_block_read4(wp + 48 * 16), dw = intel_sub_group_block_read(wp + 52 * 16);
    l0 = intel_sub_group_block_read8(wp), l1 = intel_sub_group_block_read8(wp + 128), l2 =
        intel_sub_group_block_read8(wp + 256), l3 = intel_sub_group_block_read8(wp + 384);
    h0 = intel_sub_group_block_read8(wp + 512), h1 = intel_sub_group_block_read8(wp + 640);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (!on) return;
  hr_t acc = 0;
  const float d = xm_halff(dw);
  _Pragma("unroll") for (int q = 0; q < 16; ++q) {  // (16 values: quarter u of a half n of the block)
    const int n = q / 8, u = q % 8 / 2, h = q % 2;
    const uint8 L = n ? (u & 1 ? l3 : l2) : (u & 1 ? l1 : l0), H = n ? h1 : h0;
    const uint s2 = hx_2h(convert_half(d * convert_float((char)(((uint*)&sd)[q / 4] >> (8 * (q % 4))))));
    hr_t a;
    _Pragma("unroll") for (int t = 0; t < TR; ++t) ((half*)&a)[t] = as_half(intel_sub_group_block_read_us(la + t * LR
        + q * 16));
    uint2 o[4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
      const uint c = ((((uint*)&L)[4 * h + i] >> (u >= 2 ? 4 : 0)) & 0x0F0F0F0Fu) | (((((uint*)&H)[4 * h + i] >> (2
          * u)) & 0x03030303u) << 4);
      HX_PAIRS(o[i], c, s2, "ub", "0x6600", "0xE620")
    }
    const uint8 pw = (uint8)(o[0], o[1], o[2], o[3]);
    HX_MULR(acc, a, pw)
  }
  HX_EPILOGUE
#ifdef HX_QEND
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = sg; i < TR * (QG / 2); i += nsg) {  // (32 values of a row)
    const int t = i / (QG / 2), b = i % (QG / 2), e0 = get_group_id(0) * HX_QEND + b * 32;
    float2 v = 0;
    _Pragma("unroll") for (int c = 0; c < HC; ++c) v += as_float2(intel_sub_group_block_read2((__local const uint*)ms
        + (t * HC + c) * HX_QEND + b * 32));
    intel_sub_group_block_write2((__global uint*)mixed + (size_t)t * E + e0, as_uint2(v));
    const float a = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y))), r = a > 0.0f ? 127.0f / a : 0.0f;
    const int i0 = convert_int_rte(v.x * r), i1 = convert_int_rte(v.y * r), s0 = sub_group_reduce_add(i0), s1 =
        sub_group_reduce_add(i1);
    intel_sub_group_block_write_uc2((__global uchar*)aq + (size_t)t * E + e0, (uchar2)((uchar)(i0 & 255),
        (uchar)(i1 & 255)));
    if (lane == 0) absum[(size_t)(e0 / 16) * M + t] = (ushort)(short)s0, absum[(size_t)(e0 / 16 + 1) * M + t] =
        (ushort)(short)s1, asc[(size_t)(e0 / 32) * M + t] = a * (1.0f / 127.0f);
  }
#endif
}
#endif

#ifdef HX1_QUANT
// the block's input: mixed [t][E] floats = the sum of mp's streams, and as int8: aq / asc a scale every 32 values (rows
// T .. M - 1 zeros), as ops.cl quant_store16 leaves them. grid (E / 8, M), local (E / 8, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx1_quant(__global const float* mp, __global float* mixed, __global char* aq, __global float* asc,
    __global ushort* absum, int M, int T) {
  const int m = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int c0 = sg * 128;  // (E / 128 threads of 128 values)
  float8 v = 0;
  if (m < T) {
    _Pragma("unroll") for (int c = 0; c < HC; ++c) v += as_float8(intel_sub_group_block_read8((__global const uint*)mp
        + ((size_t)m * HC + c) * E + c0));
    intel_sub_group_block_write8((__global uint*)mixed + (size_t)m * E + c0, as_uint8(v));
  }
  uchar8 q;
  float4 s;
  int8 ab;  // (each 16 values' sum: the K-quants' minimums)
  _Pragma("unroll") for (int b = 0; b < 4; ++b) {
    const float u0 = ((float*)&v)[2 * b], u1 = ((float*)&v)[2 * b + 1];
    const float a = sub_group_reduce_max(fmax(fabs(u0), fabs(u1))), r = a > 0.0f ? 127.0f / a : 0.0f;
    ((float*)&s)[b] = a * (1.0f / 127.0f);
    const int i0 = convert_int_rte(u0 * r), i1 = convert_int_rte(u1 * r);
    ((uchar*)&q)[2 * b] = (uchar)(i0 & 255), ((uchar*)&q)[2 * b + 1] = (uchar)(i1 & 255);
    ((int*)&ab)[2 * b] = sub_group_reduce_add(i0), ((int*)&ab)[2 * b + 1] = sub_group_reduce_add(i1);
  }
  intel_sub_group_block_write_uc8((__global uchar*)aq + (size_t)m * E + c0, q);
  if (lane < 8) absum[(size_t)(c0 / 16 + lane) * M + m] = (ushort)(short)(lane < 4 ? (lane < 2 ? (lane ? ab.s1 : ab.s0)
      : (lane == 2 ? ab.s2 : ab.s3)) : (lane < 6 ? (lane == 4 ? ab.s4 : ab.s5) : (lane == 6 ? ab.s6 : ab.s7)));
  if (lane < 4) asc[(size_t)(c0 / 32 + lane) * M + m] = lane == 0 ? s.x : lane == 1 ? s.y : lane == 2 ? s.z : s.w;
}
#endif

#ifdef HX_STAGET
// The projections' rows as pairs of halves for a chunk's products, from the turned rows (made again for a chunk: 4.5
// and 4.2 MB, kept they would take 0.7 GB). down: times the norm's weights nw [HC][E], grid (16 * NGR, HC * E / 256);
// up: grid (HC * E, 1). local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_stage_down(__global const uint* w, __global const float* nw, __global ushort* o) {
  const int g = get_group_id(0), s = get_group_id(1), c = s / (E / 256), s0 = s % (E / 256);
  __global const uint* wp = w + ((size_t)g * (HC * E / 256) + s) * 68 * 16;
  const uint4 sc = intel_sub_group_block_read4(wp);
  _Pragma("unroll") for (int q = 0; q < 16; ++q) {
    const uint sw = ((uint*)&sc)[q / 4], s2 = hx_2h(as_half((ushort)(q / 2 & 1 ? sw >> 16 : sw)));
    const uint4 r = intel_sub_group_block_read4(wp + 64 + q * 64);
    const float n = as_float(intel_sub_group_block_read((__global const uint*)nw + s * 256 + q * 16));
    uint2 p[4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
      HX_PAIRS(p[i], ((uint*)&r)[i], s2, "b", "0x6600", "0xE600")
      _Pragma("unroll") for (int j = 0; j < 2; ++j) {
        const half2 m = (half2)(convert_half(sub_group_broadcast(n, 4 * i + 2 * j)), convert_half(sub_group_broadcast(n,
            4 * i + 2 * j + 1)));
        ((uint*)&p[i])[j] = as_uint(as_half2(((uint*)&p[i])[j]) * m);
      }
    }
    intel_sub_group_block_write8((__global uint*)(o + (((size_t)g * HC + c) * (E / 16) + s0 * 16 + q) * 256),
        (uint8)(p[0], p[1], p[2], p[3]));
  }
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_stage_up(__global const uint* w, __global ushort* o) {
  const int g = get_group_id(0);
  __global const uint* wp = w + (size_t)g * 54 * 16;
  const uint4 sd = intel_sub_group_block_read4(wp + 48 * 16);
  const float d = xm_halff(intel_sub_group_block_read(wp + 52 * 16));
  _Pragma("unroll") for (int q = 0; q < 16; ++q) {
    const int n = q / 8, u = q % 8 / 2, h = q % 2;
    const uint4 L = intel_sub_group_block_read4(wp + (n * 16 + (u & 1) * 8 + h * 4) * 16), H =
        intel_sub_group_block_read4(wp + (32 + n * 8 + h * 4) * 16);
    const uint s2 = hx_2h(convert_half(d * convert_float((char)(((uint*)&sd)[q / 4] >> (8 * (q % 4))))));
    uint2 p[4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
      const uint c = ((((uint*)&L)[i] >> (u >= 2 ? 4 : 0)) & 0x0F0F0F0Fu) | (((((uint*)&H)[i] >> (2 * u)) & 0x03030303u)
          << 4);
      HX_PAIRS(p[i], c, s2, "ub", "0x6600", "0xE620")
    }
    intel_sub_group_block_write8((__global uint*)(o + ((size_t)g * 16 + q) * 256), (uint8)(p[0], p[1], p[2], p[3]));
  }
}
#endif
