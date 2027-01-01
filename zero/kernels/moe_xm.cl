// Taken over from inferzero-140V (MarkusSecundus, Apache License 2.0; NOTICE), written for the Arc 140V.
// A prompt chunk's IQ4_XS / Q4_K experts on the matrix units of Xe2 with one scale a weight row and one an input row
// (Qwen4 on the Arc 140V, fast mode; ARC_MOE_XM). The form before it kept the file's scale of every 32 weights and the
// input's of every 32 values beside the sums, ~24 instructions for each product instruction and a table lookup a
// weight: 7 % of the units' speed. Here
//  - the weights are decoded to int8 with one scale a row (its bound from a table made once, xm_rows), the codebook as
//    a polynomial;
//  - so a product is a chain of int8 products over the whole row, for 32 output rows and a tile of up to 64 slots at
//    once.
// The registers are placed by hand (inline vISA) as in neutrino_x.cl's nt_mm: sums, inputs and codes are defined once
// and changed in place, the next inputs and codes asked for as soon as the ones before have been read (only for what
// inline code alone reads: to the compiler such a register never changes). 256 registers.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// -DXM_GU: gate and up, IQ4_XS, K 2048: an item is 16 gate rows and the same 16 up rows, out silu(gate) up as halves
// [slot][N]. else the down projection, Q4_K, K 512: 32 rows, out halves [slot][N] times the slot's routing weight
#ifdef XM_GU
#define KK 2048
#define NN 512
#define SBB 136      // (a superblock: d, scales_h, scales_l[4], qs[128])
#define SBQ 2        // (its codes' first dword)
#define PM1 "0x43F"  // (a row's bytes less one)
#define ROWS 16      // (an item's outputs)
#define PARTS 2
typedef uint2 hdr_t;
#define HDW_ 2
#else
#define KK 512
#define NN 2048
#define SBB 144      // (d, dmin, scales[12], qs[128])
#define SBQ 4
#define PM1 "0x11F"
#define ROWS 32
#define PARTS 1
typedef uint4 hdr_t;
#define HDW_ 4
#endif
#define SBD (SBB / 4)
#define RB (KK / 256 * SBB)

// (a small scale is a denormal half)
inline float xm_half(uint v) { return vload_half(0, (const __private half*)&v); }
#define XM_CAT(a, b) XM_CAT_(a, b)
#define XM_CAT_(a, b) a##b
#ifdef XM_PL  // (records with 16 rows side by side: dword x of row r at x * 16 + r of the rows' block)
#define XM_SZ_2 "16"
#define XM_SZ_4 "32"
#define XM_SZ_8 "64"
#define XM_2D1(v, p, x, n) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x" XM_CAT(XM_SZ_, n) "t flat[%1]:a64\n" \
    : "=rw"(v) : "rw"((ulong)(p) + (ulong)((x) * 64)));
#define XM_2D(v, p, x, n) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x" XM_CAT(XM_SZ_, \
    n) "t flat[%1]:a64\n" :: "rw"(v), "rw"((ulong)(p) + (ulong)((x) * 64)));
#define XM_PF(p, x) __asm__ volatile("lsc_load.ugm.ca.ca (M1_NM, 1) %%null:d64x64t flat[%0]:a64\n" :: "rw"((ulong)(p) \
    + (ulong)((x) * 64)));

#else
#define XM_2D1(v, p, x, n) XM_2D1_(v, p, x, n)
#define XM_2D(v, p, x, n) XM_2D_(v, p, x, n)
#define XM_2D1_(v, p, x, \
    n) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32." #n "x16tn flat[%1," PM1 ",0xF," PM1 ",%2,0x0]\n" \
    : "=rw"(v) : "rw"((ulong)(p)), "rw"(x));
#define XM_2D_(v, p, x, \
    n) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32." #n "x16tn flat[%1," PM1 ",0xF," PM1 ",%2,0x0]\n" :: \
    "rw"(v), "rw"((ulong)(p)), "rw"(x));
#endif
// 64 bytes of 16 rows into the core's cache (x: the first byte)
#define XM_PRE(p, x) { const int x_ = x; \
    __asm__ volatile("lsc_load_block2d.ugm.ca.ca (M1_NM, 1) %%null:d8.64x16nn flat[%0," PM1 ",0xF," PM1 ",%1,0x0]\n" \
    :: "rw"((ulong)(p)), "rw"(x_)); }

// ---- the rows' scales
#ifdef XM_GU
inline float xm_d(hdr_t h) { return xm_half(h.s0); }
inline float xm_ls(hdr_t h, int ib) { return convert_float((int)(((h.s1 >> (4 * ib)) & 15) | (((h.s0 >> (16 + 2
    * ib)) & 3) << 4)) - 32); }
// (d may be negative; code 0 is -127.7: it must not become 128)
inline float xm_bound(hdr_t h, int ib) { return fabs(xm_ls(h, ib) * xm_d(h)) * 1.008f; }
inline uint xm_2h(float v) { const ushort h = as_ushort(convert_half(v)); return upsample(h, h); }
inline uint3 xm_m(hdr_t h, int ib, float f) { const float m = xm_ls(h, ib) * f; return (uint3)(xm_2h(m * 11.370617f),
    xm_2h(m * 0.058629f), xm_2h(m * 0.082371f)); }
#else
// (d sc and dmin m of block ib: 6 bits each, the upper two of blocks 4-7 beside blocks 0-3's)
inline float2 xm_dm(hdr_t h, int ib) {
  const int s = 8 * (ib & 3);
  const uint a = (h.s1 >> s) & 255, b = (h.s2 >> s) & 255, c = (h.s3 >> s) & 255;
  const uint sc = ib < 4 ? a & 63 : (c & 15) | (a >> 6 << 4), mn = ib < 4 ? b & 63 : (c >> 4) | (b >> 6 << 4);
  return (float2)(xm_half(h.s0) * convert_float(sc), xm_half(h.s0 >> 16) * convert_float(mn));
}
inline float xm_d(hdr_t h) { return 1.0f; }
inline float xm_bound(hdr_t h, int ib) { const float2 v = xm_dm(h, ib); return fmax(fabs(v.y), fabs(15.0f * v.x - v.y))
    * (1.0f / 127.0f); }
inline uint2 xm_m(hdr_t h, int ib, float f) {  // (the codes come as 16 + q)
  const float2 v = xm_dm(h, ib) * f;
  const ushort a = as_ushort(convert_half(v.x)), b = as_ushort(convert_half(-v.y - 16.0f * v.x));
  return (uint2)(upsample(a, a), upsample(b, b));
}
#endif

#ifdef XM_ROWS
// xs [expert][part][NN]: each row's scale, the largest value a block of it can hold / 127, as halves times 4,096. grid
// (16 * PARTS * NN / 16, NE), local (16, 1); ids: the experts to do, n of them
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_rows(__global const ulong* xaddr, int xo0, int xo1, __global ushort* xs, __global const int* ids) {
  const int g = get_group_id(0), e = ids[get_group_id(1)], pt = g / (NN / 16), b = g % (NN / 16);
  __global const uchar* p = (__global const uchar*)xaddr[e] + (pt ? xo1 : xo0) + (size_t)b * 16 * RB;
  float m = 1e-7f;
  _Pragma("unroll") for (int s = 0; s < KK / 256; ++s) {
    hdr_t h;
    const int x = s * SBD;
    XM_2D1(h, p, x, HDW_)
    _Pragma("unroll") for (int i = 0; i < 8; ++i) m = fmax(m, xm_bound(h, i));
  }
  intel_sub_group_block_write_us(xs + ((size_t)e * PARTS + pt) * NN + b * 16, as_ushort(convert_half(m * (4096.0f
      * 1.0005f))));
}
#endif

#if defined(XM_MM) || defined(XM_ONE)
// ---- 32 values of 16 rows: R registers of 4-bit codes, W the 8 registers of int8 words. A half's low byte after
// adding 1536 is the rounded value. The codes become halves without a conversion, which takes three instructions: 64 +
// q is 0x5400 | q << 4. A word of codes has four: EL its value 0's low one, EH the high one, FL / FH those of value 1;
// a register then holds two values of 16 rows
#define XM_DECL                                                                                                 \
  "{\n.decl R v_type=G type=uw num_elts=256 alias=<%1,0>\n.decl WH v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
  ".decl WB v_type=G type=ub num_elts=512 alias=<%0,0>\n"                                                       \
  ".decl X v_type=G type=hf num_elts=256 align=GRFx2\n.decl XW v_type=G type=uw num_elts=256 alias=<X,0>\n" \
  ".decl XB v_type=G type=ub num_elts=512 alias=<X,0>\n" \
  ".decl T v_type=G type=uw num_elts=32 align=GRF\n"
#ifdef XM_GU
#define XM_CODE(v, r, op, \
    n) op " (M1_NM, 32) T(0,0)<1> R(" r ",0)<1;1,0> " n ":uw\nbfn.xF8 (M1_NM, 32) XW(" v \
    ",0)<1> T(0,0)<1;1,0> 0xF0:uw 0x5400:uw\n"
#define XM_EL(v, r) XM_CODE(v, r, "shl", "0x4")
#define XM_EH(v, r) "bfn.xF8 (M1_NM, 32) XW(" v ",0)<1> R(" r ",0)<1;1,0> 0xF0:uw 0x5400:uw\n"
#define XM_FL(v, r) XM_CODE(v, r, "shr", "0x4")
#define XM_FH(v, r) XM_CODE(v, r, "shr", "0x8")
// (IQ4_XS's 16 values as y (C1 + y (C2 + y C3)), y = q - 7.9375, at most 0.75 of 127 off, 0.5 on average; the rows'
// factors in the coefficients: %2 - %4, each twice)
#define XM_DECC \
    ".decl C1 v_type=G type=hf num_elts=32 alias=<%2,0>\n.decl C2 v_type=G type=hf num_elts=32 alias=<%3,0>\n" \
    ".decl C3 v_type=G type=hf num_elts=32 alias=<%4,0>\n"
#define XM_3(d, y, p)                                                                                           \
  "add (M1_NM, 32) X(" y ",0)<1> X(" y ",0)<1;1,0> 0xD47F:hf\n"                                                  \
  "mad (M1_NM, 32) X(" p ",0)<1> X(" y ",0)<1;1,0> C3(0,0)<1;1,0> C2(0,0)<1;1,0>\n"                              \
  "mad (M1_NM, 32) X(" p ",0)<1> X(" p ",0)<1;1,0> X(" y ",0)<1;1,0> C1(0,0)<1;1,0>\n"                           \
  "mad (M1_NM, 32) " d "<1> X(" p ",0)<1;1,0> X(" y ",0)<1;1,0> 0x6600:hf\n"
#define XM_JOIN(w, p) "mov (M1_NM, 32) WB(" w ",1)<2> XB(" p ",0)<2;1,0>\n"
// (register r of the codes: words w and w4 = w + 4 of the block: its values 0-15 are in the low codes, 16-31 in the
//  high ones)
#define XM_REG(r, w, w4)                                                                                        \
  XM_EL("0", r) XM_FL("2", r) XM_EH("4", r) XM_FH("6", r)                                                       \
  XM_3("WH(" w ",0)", "0", "1") XM_3("X(3,0)", "2", "3") XM_3("WH(" w4 ",0)", "4", "5") XM_3("X(7,0)", "6", "7") \
  XM_JOIN(w, "3") XM_JOIN(w4, "7")
#define XM_DEC0(w, r, h, f, ib) { const uint3 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC               \
  XM_REG("0", "0", "4") XM_REG("1", "1", "5") XM_REG("2", "2", "6") XM_REG("3", "3", "7") "}\n" :: "rw"(w), "rw"(r), \
      "rw"(m_.s0), "rw"(m_.s1), "rw"(m_.s2)); }
#define XM_DEC1(w, r, h, f, ib) { const uint3 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC               \
  XM_REG("4", "0", "4") XM_REG("5", "1", "5") XM_REG("6", "2", "6") XM_REG("7", "3", "7") "}\n" :: "rw"(w), "rw"(r), \
      "rw"(m_.s0), "rw"(m_.s1), "rw"(m_.s2)); }
#else
// (as 16 + q, 0x4C00 | q << 6: the offset, which takes the 16 out again, keeps a quarter's precision)
#define XM_CODE(v, r, op, \
    n) op " (M1_NM, 32) T(0,0)<1> R(" r ",0)<1;1,0> " n ":uw\nbfn.xF8 (M1_NM, 32) XW(" v \
    ",0)<1> T(0,0)<1;1,0> 0x3C0:uw 0x4C00:uw\n"
#define XM_EL(v, r) XM_CODE(v, r, "shl", "0x6")
#define XM_EH(v, r) XM_CODE(v, r, "shl", "0x2")
#define XM_FL(v, r) XM_CODE(v, r, "shr", "0x2")
#define XM_FH(v, r) XM_CODE(v, r, "shr", "0x6")
#define XM_DECC ".decl M v_type=G type=hf num_elts=32 alias=<%2,0>\n.decl O v_type=G type=hf num_elts=32 alias=<%3,0>\n"
#define XM_1(p) "mad (M1_NM, 32) X(" p ",0)<1> X(" p ",0)<1;1,0> M(0,0)<1;1,0> O(0,0)<1;1,0>\n"
#define XM_REG(w, E, F)  /* (codes of one kind: word w of a block's 32 values) */                              \
  E("0", w) F("1", \
      w) XM_1("0") XM_1("1") "add (M1_NM, 32) WH(" XM_W(w) \
      ",0)<1> X(0,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) X(1,0)<1> X(1,0)<1;1,0> 0x6600:hf\n" \
  "mov (M1_NM, 32) WB(" XM_W(w) ",1)<2> XB(1,0)<2;1,0>\n"
#define XM_W(w) w
#define XM_ALL(E, F) XM_REG("0", E, F) XM_REG("1", E, F) XM_REG("2", E, F) XM_REG("3", E, F) XM_REG("4", E, \
    F) XM_REG("5", E, F) XM_REG("6", E, F) XM_REG("7", E, F)
#define XM_DEC0(w, r, h, f, ib) { const uint2 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC XM_ALL(XM_EL, \
    XM_FL) "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1)); }
#define XM_DEC1(w, r, h, f, ib) { const uint2 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC XM_ALL(XM_EH, \
    XM_FH) "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1)); }
#endif

#endif

#ifdef XM_MM
// ---- the sums, inputs and products, as neutrino_x.cl's
#define XM_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define XM_HEX(g) XM_HEX_(g)
#define XM_HEX_(g) XM_HEX##g
#define XM_HEX0 "0x0"
#define XM_HEX2 "0x200"
#define XM_HEX4 "0x400"
#define XM_HEX6 "0x600"
#define XM_ASK1(g, g1, w) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" XM_HEX(g) "]:a64\n" \
    : "=rw"(a##g) : "rw"((ulong)ap));
#define XM_ASK(g, g1, \
    w) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" XM_HEX(g) "]:a64\n" :: "rw"(a##g), \
    "rw"((ulong)ap));
#define XM_MUL(cx, cy, g, w)                                                                                    \
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
                   ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n"                                               \
          "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n"                                              \
          :: "rw"(cx), "rw"(cy), "rw"(a##g), "rw"(w));
#define XM_LO(g, g1, w) XM_MUL(c##g, c##g1, g, w)
#define XM_HI(g, g1, w) XM_MUL(d##g, d##g1, g, w)
#define XM_G2(M, x) M(0, 1, x)
#define XM_G4(M, x) XM_G2(M, x) M(2, 3, x)
#define XM_G6(M, x) XM_G4(M, x) M(4, 5, x)
#define XM_G8(M, x) XM_G6(M, x) M(6, 7, x)
#define XM_ACCS int8 c0, int8 c1, int8 c2, int8 c3, int8 c4, int8 c5, int8 c6, int8 c7, int8 d0, int8 d1, int8 d2, \
    int8 d3, int8 d4, int8 d5, int8 d6, int8 d7
#define XM_REFS c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7
#ifndef AHEAD
#ifdef XM_PL
#define AHEAD 0
#else
#define AHEAD 4  // (lines of 64 bytes the rows are fetched ahead of their use; a step of 64 columns takes ~half of one)
#endif
#endif
// pa, pb: the item's two blocks of 16 rows; ap: the tile's inputs, SS bytes a piece of 32 columns; ia, ib: the rows' 1
// / scale
#define XM_TILEG(G)                                                                                             \
  inline __attribute__((always_inline)) void xm_tile##G(__global const uchar* pa, __global const uchar* pb, \
      __global const uchar* ap, \
                                                        const int nr, const float ia, const float ib, XM_ACCS) { \
    const int SS = nr * 32;                                                                                     \
    ushort16 a0, a2, a4, a6;                                                                                    \
    int8 wa, wb;                                                                                                \
    uint8 ra, rb;                                                                                               \
    hdr_t ha = 0, hb = 0, na, nb;                                                                               \
    float fa_ = 0, fb_ = 0;                                                                                     \
    int x = 0, xq = SBQ;                                                                                        \
    XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_) XM_2D1(ra, pa, xq, 8) XM_2D1(rb, pb, xq, 8)                   \
    _Pragma("unroll") for (int l = 1; l < AHEAD; ++l) { XM_PRE(pa, l * 64) XM_PRE(pb, l * 64) }                  \
    XM_G##G(XM_ASK1, 0)                                                                                         \
    XM_DEF(wa) XM_DEF(wb)                                                                                       \
    __attribute__((opencl_unroll_hint(1))) for (int t = 0; t < KK / 64; ++t) {                                  \
      const int i2 = 2 * (t & 3);                                                                               \
      if (i2 == 0) { /* (a superblock's header: the next one asked for) */                                      \
        ha = na, hb = nb, fa_ = xm_d(ha) * ia, fb_ = xm_d(hb) * ib, x += SBD;                                   \
        XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_)                                                           \
      }                                                                                                         \
      if (AHEAD > 0 && (t & 1) == 0) { const int l = t * SBD / 128 + AHEAD; if (l * 64 < RB) { XM_PRE(pa, l \
          * 64) XM_PRE(pb, l * 64) } } \
      XM_DEC0(wa, ra, ha, fa_, i2) XM_DEC0(wb, rb, hb, fb_, i2)                                                  \
      XM_G##G(XM_LO, wa) XM_G##G(XM_HI, wb) ap += SS; XM_G##G(XM_ASK, 0)                                           \
      XM_DEC1(wa, ra, ha, fa_, i2 + 1) XM_DEC1(wb, rb, hb, fb_, i2 + 1)                                          \
      xq += i2 == 6 ? 8 + SBQ : 8;                                                                              \
      XM_2D(ra, pa, xq, 8) XM_2D(rb, pb, xq, 8)                                                                 \
      XM_G##G(XM_LO, wa) XM_G##G(XM_HI, wb) ap += SS; XM_G##G(XM_ASK, 0)                                           \
    }                                                                                                           \
  }
XM_TILEG(2)
XM_TILEG(4)
XM_TILEG(6)
XM_TILEG(8)
#define XM_RUN(G) xm_tile##G(pa, pb, ap, nr, 1.0f / xa, 1.0f / xb, XM_REFS);

// ---- the output, a group's 8 rows in one message
#define XM_FLT(v, c)                                                                                            \
    __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
                     ".decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
      "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                 \
      "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#ifdef XM_GU
typedef ushort8 out_t;
#ifdef XM_DBG
#define XM_SET(o, i, x, y) ((ushort*)&o)[i] = as_ushort(convert_half(XM_DBG ? (y) : (x)));
#else
#define XM_SET(o, i, x, y) { const float g_ = x; ((ushort*)&o)[i] = as_ushort(convert_half(g_ * (y) \
    * native_recip(1.0f + native_exp(-g_)))); }
#endif
#define XM_ST8(o, x, \
    y) __asm__ volatile("lsc_store_block2d.ugm (M1_NM, 1) flat[%0,0x3FF,0xFFFFFF,0x3FF,%1,%2] %3:d16.16x8nn\n" :: \
    "rw"((ulong)out), "rw"(x), "rw"(y), "rw"(o));
#define XM_ST1(o, i, at) intel_sub_group_block_write_us(out + (at), ((ushort*)&o)[i]);
#define XM_FA(slot) fa[ix[slot]]
#else
typedef ushort16 out_t;
#define XM_SET(o, i, x, y) ((ushort*)&o)[2 * i] = as_ushort(convert_half(x)), ((ushort*)&o)[2 * i + 1] = \
    as_ushort(convert_half(y));
#define XM_ST8(o, x, \
    y) __asm__ volatile("lsc_store_block2d.ugm (M1_NM, 1) flat[%0,0xFFF,0xFFFFFF,0xFFF,%1,%2] %3:d16.32x8nn\n" :: \
    "rw"((ulong)out), "rw"(x), "rw"(y), "rw"(o));
#define XM_ST1(o, i, at) intel_sub_group_block_write_us2(out + (at), (ushort2)(((ushort*)&o)[2 * i], ((ushort*)&o)[2 \
    * i + 1]));
#define XM_FA(slot) fa[slot] * fb[slot]
#endif
#define XM_GOUT(g, g1, x) XM_GOUT1(g) XM_GOUT1(g1)
#define XM_GOUT1(g)                                                                                             \
  if (g * 8 < nr) {                                                                                             \
    float8 v, u;                                                                                                \
    out_t o;                                                                                                    \
    const int h = min(8, nr - g * 8), y = r0 + g * 8;                                                           \
    XM_FLT(v, c##g) XM_FLT(u, d##g)                                                                             \
    const float f = XM_FA(y + min(lane, h - 1));                                                                \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                                             \
      const float fi = sub_group_broadcast(f, i);                                                               \
      XM_SET(o, i, ((float*)&v)[i] * (xa * fi), ((float*)&u)[i] * (xb * fi))                                    \
    }                                                                                                           \
    if (h == 8) { XM_ST8(o, x0, y) }                                                                            \
    else _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < h) XM_ST1(o, i, (size_t)(y + i) * NN + x0)        \
  }
// xaddr: the experts' records, xo0 / xo1 where the part (the gate, the up) starts in one; tiles: their number, then
// expert, first slot, slots; act: the tiles' inputs [piece of 32][slot of the tile][32]; fa: the input rows' scales (by
// ix[slot]), fb the slots' weights; xs: the weight rows' scales (xm_rows). grid (groups * 512), local 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_mm(__global const ulong* xaddr, int xo0, int xo1, __global const int* tiles, __global const uchar* act,
                    __global ushort* out, __global const float* fa, __global const int* ix, __global const float* fb,
                    __global const ushort* xs) {
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id(), nbl = NN / ROWS;
  // (a core takes 24 items of a tile at a time: its threads share the tile's inputs in its cache)
  for (int q = get_sub_group_id();; q += nsg) {
    const int vi = (q / 24 * ng + get_group_id(0)) * 24 + q % 24;
    if (vi >= tiles[0] * nbl) break;
    const int ti = vi / nbl, b = vi % nbl, x0 = b * ROWS;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2];
    __global const uchar* rec = (__global const uchar*)xaddr[e];
#ifdef XM_GU
    __global const uchar *pa = rec + xo0 + (size_t)x0 * RB, *pb = rec + xo1 + (size_t)x0 * RB;
    __global const ushort *xp = xs + (size_t)e * 2 * NN + x0, *xq1 = xp + NN;
#else
    __global const uchar *pa = rec + xo0 + (size_t)x0 * RB, *pb = pa + 16 * RB;
    __global const ushort *xp = xs + (size_t)e * NN + x0, *xq1 = xp + 16;
#endif
    const float xa = convert_float(as_half(intel_sub_group_block_read_us(xp))) * (1.0f / 4096.0f), xb =
        convert_float(as_half(intel_sub_group_block_read_us(xq1))) * (1.0f / 4096.0f);
    int8 c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7;
    XM_DEF(c0) XM_DEF(c1) XM_DEF(c2) XM_DEF(c3) XM_DEF(c4) XM_DEF(c5) XM_DEF(c6) XM_DEF(c7)
    XM_DEF(d0) XM_DEF(d1) XM_DEF(d2) XM_DEF(d3) XM_DEF(d4) XM_DEF(d5) XM_DEF(d6) XM_DEF(d7)
    __global const uchar* ap = act + (size_t)r0 * KK;
    if (nr > 48) { XM_RUN(8) } else if (nr > 32) { XM_RUN(6) } else if (nr > 16) { XM_RUN(4) } else { XM_RUN(2) }
    XM_G8(XM_GOUT, 0)
  }
}
#endif

#if defined(XM_ONE) || defined(XM_SIDE4)
// ---- A pass of 1 - 8 rows (generation, a check of drafts): tiles of up to TMX slots (1, 2, 4 or 8), an expert read
// once whatever rows use it. The inputs lie as the tokens' rows. A work-group's threads run through the items: 128
// registers, all the threads a core has.
#define XM_STR_(x) #x
#define XM_STR(x) XM_STR_(x)
#if TMX == 1
#define TMX8 8
#elif TMX == 2
#define TMX8 16
#elif TMX == 4
#define TMX8 32
#else
#define TMX8 64
#endif
// (registers of TMX rows by 16 outputs, and of eight: defined whole; a copy of what inline code has changed)
#define XM_M_(n, r, s) "mov (M1_NM, 16) " n "(" r ",0)<1> " s "\n"
#if TMX == 1
#define XM_EACHR(M) M("0")
#elif TMX == 2
#define XM_EACHR(M) M("0") M("1")
#elif TMX == 4
#define XM_EACHR(M) M("0") M("1") M("2") M("3")
#else
#define XM_EACHR(M) M("0") M("1") M("2") M("3") M("4") M("5") M("6") M("7")
#endif
#define XM_R0(r) XM_M_("DV", r, "0x0:d")
#define XM_RC(r) XM_M_("DV", r, "SV(" r ",0)<1;1,0>")
#define XM_ZEROS(c) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" XM_EACHR(XM_R0) "}\n" \
    : "=rw"(c));
#define XM_COPY(v, \
    c) __asm__ \
    volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
             ".decl SV v_type=G type=d num_elts=128 alias=<%1,0>\n" XM_EACHR(XM_RC) "}\n" : "=rw"(v) : "rw"(c));
#define XM_DEF1(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// (two registers' 16 bytes each, lanes 0-15 of b0 then of b1, as the 32 bytes of a row)
inline ushort XM_PAIR(uchar b0, uchar b1) { ushort v;
    __asm__("{\n.decl PB v_type=G type=ub num_elts=32 alias=<%0,0>\nmov (M1_NM, 16) PB(0,0)<1> %1(0,0)<1;1,0>\n"
            "mov (M1_NM, 16) PB(0,16)<1> %2(0,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(b0), "rw"(b1)); return v; }
#if TMX == 1
typedef int acc_t; typedef ushort act_t;
#elif TMX == 2
typedef int2 acc_t; typedef ushort2 act_t;
#elif TMX == 4
typedef int4 acc_t; typedef ushort4 act_t;
#else
typedef int8 acc_t; typedef ushort8 act_t;
#endif
// (c: TMX rows by 16 outputs, changed in place; a: TMX rows of 32 inputs)
#define XM_MULS(c, a, \
    w) __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=" XM_STR(TMX8) \
    " alias=<%1,0>\n.decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
          "dpas.s8.s8.8." XM_STR(TMX) " (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n}\n" :: "rw"(c), "rw"(a), "rw"(w));
// The activation is kept in 16-bit floats, times this, until its scale is known. It was 64: everything above 1,023
// became infinite and the pass NaN. Some texts' first tokens give 8,000 to 33,000 ("# How inferzero works",
// 2026-12-29); the int8 values after it need far less than what 1/16 leaves of small ones
#define XM_HS 0.0625f
// a tile's expert, its first slot, its slots and its record: from the routing's list and the address table, or with
// -DXM_XD (one token whose experts the CPU has read, ARC_MOE_ADDR bit 2) from the arguments: xd_n tiles, each its
// slot | expert << 8 and its record's address. As decode.cl's -DMOE_XD
#ifdef XM_XD
#define XM_XARG , int xd_n, int8 xd_at, ulong8 xd_rec
inline int xd_int(int8 v, int i) {
  const int4 a = i & 4 ? v.hi : v.lo;
  const int2 b = i & 2 ? a.hi : a.lo;
  return i & 1 ? b.y : b.x;
}
inline ulong xd_ulong(ulong8 v, int i) {
  const ulong4 a = i & 4 ? v.hi : v.lo;
  const ulong2 b = i & 2 ? a.hi : a.lo;
  return i & 1 ? b.y : b.x;
}
#define XM_NT xd_n
#define XM_TE(ti) (xd_int(xd_at, ti) >> 8)
#define XM_TR(ti) (xd_int(xd_at, ti) & 255)
#define XM_TN(ti) 1
#define XM_TILE(ti) const int xd_t = xd_int(xd_at, ti), e = xd_t >> 8, r0 = xd_t & 255, nr = 1;
#define XM_REC(e, ti) ((__global const uchar*)xd_ulong(xd_rec, ti))
#define XM_REC0(on, ti) XM_REC(0, on ? ti : 0)  // (the first tile's where there is no tile ti)
#else
#define XM_XARG
#define XM_NT tiles[0]
#define XM_TE(ti) tiles[1 + 3 * (ti)]
#define XM_TR(ti) tiles[2 + 3 * (ti)]
#define XM_TN(ti) tiles[3 + 3 * (ti)]
#define XM_TILE(ti)                            \
  __global const int* tl = tiles + 1 + 3 * ti; \
  const int e = tl[0], r0 = tl[1], nr = tl[2];
#define XM_REC(e, ti) ((__global const uchar*)xaddr[e])
#define XM_REC0(on, ti) ((__global const uchar*)xaddr[on ? tiles[1 + 3 * ti] : tiles[1]])
#endif
#ifdef XM_SIDE4
#elif defined(XM_GU)
// gate and up: g, u [slot][2][NN] floats, the sums alone (xm_dn1 makes the activation). act [token][KK] int8, fa its
// scales by token. An item is 16 rows of the gate or of the up. grid (threads * 16), local (16 * threads a group)
// -DXM_HALF (few items for the GPU's threads): two threads take an item, each half of its inputs, and add their sums,
// whole numbers, in local memory: the same bits. An even number of threads a group, two or more for each item
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_gu1(__global const ulong* xaddr, int xo0, int xo1, __global const int* tiles,
    __global const uchar* act, __global float* out,
                     __global const float* fa, __global const int* stok, __global const ushort* xs XM_XARG) {
#ifdef XM_HALF
  __local uint hs[32 * TMX * 16];
  const int pr = get_sub_group_id() / 2, hf = get_sub_group_id() % 2, t0 = hf * (KK / 128), t1 = t0 + KK / 128;
  const int vi = get_group_id(0) + pr * get_num_groups(0);
  const bool on = vi < XM_NT * 2 * (NN / 16);
  acc_t s = 0;
  float fx[TMX];
  if (on) {
#else
  const int step = get_num_sub_groups() * get_num_groups(0), t0 = 0, t1 = KK / 64;
  for (int vi = get_group_id(0) + get_sub_group_id() * get_num_groups(0); vi < XM_NT * 2 * (NN / 16); vi += step) {
#endif
    const int ti = vi / (2 * (NN / 16)), b = vi % (2 * (NN / 16)), pt = b / (NN / 16), r = b % (NN / 16);
    XM_TILE(ti)
    __global const uchar* p = XM_REC(e, ti) + (pt ? xo1 : xo0) + (size_t)r * 16 * RB;
    const float xa = convert_float(as_half(intel_sub_group_block_read_us(xs + ((size_t)e * 2 + pt) * NN + r * 16)))
        * (1.0f / 4096.0f), ia = 1.0f / xa;
    __global const ushort* ar[TMX];
    float f[TMX];
    _Pragma("unroll") for (int i = 0; i < TMX; ++i) { const int tk = stok[r0 + min(i, nr - 1)]; ar[i] =
        (__global const ushort*)(act + (size_t)tk * KK), f[i] = fa[tk]; }
    int8 w;
    uint8 raw;
    hdr_t h = 0, n;
    acc_t ac;
    float d = 0;
    int x = t0 / 4 * SBD, xq = x + SBQ;
    XM_2D1(n, p, x, HDW_) XM_2D1(raw, p, xq, 8)
    XM_DEF1(w)
    XM_ZEROS(ac)
    act_t a0, a1;
#define XM_IN(t) _Pragma("unroll") for (int i = 0; i < TMX; ++i) { const ushort2 v = \
    intel_sub_group_block_read_us2(ar[i] + (t) * 32); ((ushort*)&a0)[i] = v.x, ((ushort*)&a1)[i] = v.y; }
    XM_IN(t0)
    __attribute__((opencl_unroll_hint(1))) for (int t = t0; t < t1; ++t) {
      const int i2 = 2 * (t & 3);
      // (the reads ahead stop at the last block: the item's own again, not what lies behind the matrix)
      if (i2 == 0) { h = n, d = xm_d(h) * ia, x = min(x + SBD, (t1 / 4 - 1) * SBD); XM_2D1(n, p, x, HDW_) }
      XM_DEC0(w, raw, h, d, i2)
      XM_MULS(ac, a0, w)
      XM_DEC1(w, raw, h, d, i2 + 1)
      xq += t + 1 == t1 ? 0 : i2 == 6 ? 8 + SBQ : 8;
      XM_2D(raw, p, xq, 8)
      XM_MULS(ac, a1, w)
      XM_IN(min(t + 1, t1 - 1))
    }
#ifdef XM_HALF
    XM_COPY(s, ac)
    _Pragma("unroll") for (int i = 0; i < TMX; ++i) fx[i] = xa * f[i];
    if (hf) _Pragma("unroll") for (int i = 0; i < TMX; ++i)
      intel_sub_group_block_write(hs + (pr * TMX + i) * 16, as_uint(((int*)&s)[i]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (on && !hf) {
    const int ti = vi / (2 * (NN / 16)), b = vi % (2 * (NN / 16)), r0 = XM_TR(ti), nr = XM_TN(ti);
    _Pragma("unroll") for (int i = 0; i < min(TMX, nr); ++i) {
      const int v = ((int*)&s)[i] + as_int(intel_sub_group_block_read(hs + (pr * TMX + i) * 16));
      intel_sub_group_block_write((__global uint*)out + (size_t)(r0 + i) * 2 * NN + b * 16,
                                  as_uint(convert_float(v) * fx[i]));
    }
  }
}
#else
    acc_t s;
    XM_COPY(s, ac)
    _Pragma("unroll") for (int i = 0; i < TMX; ++i)
      if (i < nr) intel_sub_group_block_write((__global uint*)out + ((size_t)(r0 + i) * 2 + pt) * NN + r * 16,
          as_uint(convert_float(((int*)&s)[i]) * (xa * f[i])));
  }
}
#endif
#else
// the down projection: gu [slot][2][KK] floats, h = silu(gate) up in int8 with one scale made by each item itself; out
// [slot][NN] floats times the slots' weights. An item is 32 rows
// -DXM_COMB (one row, eight experts): a work-group's 64 threads take 256 rows of all eight, and it adds them and the
// shared expert itself, into hco, as moe.cl moe_combine does after it (the same sums in the same order); out is not
// written. grid (8 * 1024), local 1024
#ifdef XM_COMB
#define XM_CARG , __global const float* sh, __global const float* sgate, __global const int* inv, __global float* hco
#else
#define XM_CARG
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_dn1(__global const ulong* xaddr, int xo0, __global const int* tiles, __global const float* gu,
    __global float* out,
                     __global const float* fb, __global const ushort* xs XM_CARG XM_XARG) {
#ifdef XM_COMB
  __local float ys[8 * 256];
  const int sg = get_sub_group_id();
  {
    const int ti = sg / 8, x0 = (get_group_id(0) * 8 + sg % 8) * 32;
#else
  const int step = get_num_sub_groups() * get_num_groups(0);
  for (int vi = get_group_id(0) + get_sub_group_id() * get_num_groups(0); vi < XM_NT * (NN / 32); vi += step) {
    const int ti = vi / (NN / 32), x0 = vi % (NN / 32) * 32;
#endif
    XM_TILE(ti)
    __global const uchar *pa = XM_REC(e, ti) + xo0 + (size_t)x0 * RB, *pb = pa + 16 * RB;
    const ushort2 xv = intel_sub_group_block_read_us2(xs + (size_t)e * NN + x0);
    const float xa = convert_float(as_half(xv.x)) * (1.0f / 4096.0f), xb = convert_float(as_half(xv.y))
        * (1.0f / 4096.0f), ia = 1.0f / xa, ib = 1.0f / xb;
    int8 wa, wb;
    uint8 ra, rb;
    hdr_t ha = 0, hb = 0, na, nb;
    int x = 0, xq = SBQ;
    XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_) XM_2D1(ra, pa, xq, 8) XM_2D1(rb, pb, xq, 8)
    ushort16 q[TMX];  // (a slot's 512 values: component j the piece of 32 j)
    float f[TMX];
    _Pragma("unroll") for (int i = 0; i < TMX; ++i) {
      const int s = r0 + min(i, nr - 1);
      half16 hv[2];
      half m = 0;
      _Pragma("unroll") for (int j = 0; j < 4; ++j) {
        const float8 g = as_float8(intel_sub_group_block_read8((__global const uint*)gu + (size_t)s * 2 * KK + j
            * 128)),
                     u = as_float8(intel_sub_group_block_read8((__global const uint*)gu + ((size_t)s * 2 + 1) * KK + j
                         * 128));
        const half8 v = convert_half8(g * u * native_recip(1.0f + native_exp(-g)) * XM_HS);
        _Pragma("unroll") for (int l = 0; l < 8; ++l) ((half*)&hv[j / 2])[j % 2 * 8 + l] = ((half*)&v)[l], m = fmax(m,
            fabs(((half*)&v)[l]));
      }
      const float am = fmax(convert_float(sub_group_reduce_max(m)), 1e-6f), rr = 127.0f / am;
      f[i] = am * (1.0f / (127.0f * XM_HS)) * fb[s];
      // (32 values: lanes 0-15 of one block of 16, then of the next: bytes in the order a product's row takes them)
      _Pragma("unroll") for (int j = 0; j < 16; ++j) {
        const half u0 = ((half*)&hv[j / 8])[j % 8 * 2], u1 = ((half*)&hv[j / 8])[j % 8 * 2 + 1];
        const uchar b0 = as_uchar(convert_char_rte(convert_float(u0) * rr)), b1 =
            as_uchar(convert_char_rte(convert_float(u1) * rr));
        ((ushort*)&q[i])[j] = XM_PAIR(b0, b1);
      }
    }
    XM_DEF1(wa) XM_DEF1(wb)
    acc_t ca, cb;
    XM_ZEROS(ca) XM_ZEROS(cb)
    float da = 0, db = 0;
    _Pragma("unroll") for (int t = 0; t < KK / 64; ++t) {
      const int i2 = 2 * (t & 3);
      act_t a0, a1;
      _Pragma("unroll") for (int i = 0; i < TMX; ++i) ((ushort*)&a0)[i] = ((ushort*)&q[i])[2 * t], ((ushort*)&a1)[i] =
          ((ushort*)&q[i])[2 * t + 1];
      if (i2 == 0) { ha = na, hb = nb, da = ia, db = ib, x += SBD; if (t == 0) { XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb,
          x, HDW_) } }
      XM_DEC0(wa, ra, ha, da, i2) XM_DEC0(wb, rb, hb, db, i2)
      XM_MULS(ca, a0, wa) XM_MULS(cb, a0, wb)
      XM_DEC1(wa, ra, ha, da, i2 + 1) XM_DEC1(wb, rb, hb, db, i2 + 1)
      if (t + 1 < KK / 64) { xq += i2 == 6 ? 8 + SBQ : 8; XM_2D(ra, pa, xq, 8) XM_2D(rb, pb, xq, 8) }
      XM_MULS(ca, a1, wa) XM_MULS(cb, a1, wb)
    }
    acc_t sa, sb;
    XM_COPY(sa, ca) XM_COPY(sb, cb)
#ifdef XM_COMB
    intel_sub_group_block_write2((__local uint*)ys + r0 * 256 + sg % 8 * 32,
        as_uint2((float2)(convert_float(((int*)&sa)[0]) * (xa * f[0]), convert_float(((int*)&sb)[0]) * (xb * f[0]))));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < 8) {
    const int x0 = get_group_id(0) * 256 + sg * 32;
    float2 v = 0.0f;
    _Pragma("unroll") for (int k = 0; k < 8; ++k) v += as_float2(intel_sub_group_block_read2((__local const uint*)ys
        + inv[k] * 256 + sg * 32));
    const float2 s0 = as_float2(intel_sub_group_block_read2((__global const uint*)sh + x0));
    intel_sub_group_block_write2((__global uint*)hco + x0, as_uint2(0.0f + (v + sgate[0] * s0)));
  }
}
#else
    _Pragma("unroll") for (int i = 0; i < TMX; ++i)
      if (i < nr) intel_sub_group_block_write2((__global uint*)out + (size_t)(r0 + i) * NN + x0,
                                              as_uint2((float2)(convert_float(((int*)&sa)[i]) * (xa * f[i]),
                                                  convert_float(((int*)&sb)[i]) * (xb * f[i]))));
  }
}
#endif
// a slot's input of the down projection, silu(gate) up of its KK values (gu: the gate's, then the up's), as int8 in
// local memory in the order a product's rows take them; returns its scale
inline float xm_slot_in(__global const float* gu, __local ushort* in) {
  half16 hv[2];
  half m = 0;
  _Pragma("unroll") for (int j = 0; j < 4; ++j) {
    const float8 a = as_float8(intel_sub_group_block_read8((__global const uint*)gu + j * 128)),
                 u = as_float8(intel_sub_group_block_read8((__global const uint*)gu + KK + j * 128));
    const half8 v = convert_half8(a * u * native_recip(1.0f + native_exp(-a)) * XM_HS);
    _Pragma("unroll") for (int l = 0; l < 8; ++l) ((half*)&hv[j / 2])[j % 2 * 8 + l] = ((half*)&v)[l],
                                                  m = fmax(m, fabs(((half*)&v)[l]));
  }
  const float am = fmax(convert_float(sub_group_reduce_max(m)), 1e-6f), rr = 127.0f / am;
  _Pragma("unroll") for (int j = 0; j < 16; ++j) {
    const half u0 = ((half*)&hv[j / 8])[j % 8 * 2], u1 = ((half*)&hv[j / 8])[j % 8 * 2 + 1];
    const uchar b0 = as_uchar(convert_char_rte(convert_float(u0) * rr)),
                b1 = as_uchar(convert_char_rte(convert_float(u1) * rr));
    intel_sub_group_block_write_us(in + j * 16, XM_PAIR(b0, b1));
  }
  return am * (1.0f / (127.0f * XM_HS));
}
#if TMX == 1
// xm_dn1 for one row on a GPU of 16 cores or more: the same bits. A work-group (a core) takes 128 outputs of up to
// eight experts: each expert's input made once there, not once an item of 32 outputs, and an item shared by two
// threads, each half of its inputs, whose sums, whole numbers, are added in local memory. grid (16 * 1024), local 1024
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_dn1c(__global const ulong* xaddr, int xo0, __global const int* tiles, __global const float* gu,
                      __global float* out, __global const float* fb, __global const ushort* xs XM_XARG) {
  __local ushort in[8 * KK / 2];
  __local float fs[8];
  __local uint hs[32 * 32];
  const int sg = get_sub_group_id(), ti = sg / 8, it = sg / 2, hf = sg % 2, t0 = hf * (KK / 128), t1 = t0 + KK / 128;
  const int x0 = get_group_id(0) * 128 + sg % 8 / 2 * 32, nt = XM_NT;
  const bool on = ti < nt;
  const int r0 = on ? XM_TR(ti) : 0;
  __global const uchar *pa = XM_REC0(on, ti) + xo0 + (size_t)x0 * RB,
                       *pb = pa + 16 * RB;
  int x = t0 / 4 * SBD, xq = x + SBQ;
  // (this thread's first weights on their way while the inputs are made)
  if (on) { XM_PF(pa, xq) XM_PF(pb, xq) }
  if (sg < nt) {
    const int s = XM_TR(sg);
    const float am = xm_slot_in(gu + (size_t)s * 2 * KK, in + sg * (KK / 2));
    if (get_sub_group_local_id() == 0) fs[sg] = am * fb[s];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  acc_t sa = 0, sb = 0;
  float xa = 0, xb = 0;
  if (on) {
    const ushort2 xv = intel_sub_group_block_read_us2(xs + (size_t)XM_TE(ti) * NN + x0);
    xa = convert_float(as_half(xv.x)) * (1.0f / 4096.0f), xb = convert_float(as_half(xv.y)) * (1.0f / 4096.0f);
    const float ia = 1.0f / xa, ib = 1.0f / xb;
    int8 wa, wb;
    uint8 ra, rb;
    hdr_t ha = 0, hb = 0, na, nb;
    XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_) XM_2D1(ra, pa, xq, 8) XM_2D1(rb, pb, xq, 8)
    XM_DEF1(wa) XM_DEF1(wb)
    acc_t ca, cb;
    XM_ZEROS(ca) XM_ZEROS(cb)
    _Pragma("unroll") for (int c = 0; c < KK / 128; ++c) {  // (a block of 256 inputs: its scales are read once)
      const int i2 = 2 * (c & 3);
      const ushort2 v = intel_sub_group_block_read_us2(in + ti * (KK / 2) + (t0 + c) * 32);
      act_t a0 = v.x, a1 = v.y;
      if (i2 == 0) ha = na, hb = nb;
      XM_DEC0(wa, ra, ha, ia, i2) XM_DEC0(wb, rb, hb, ib, i2)
      XM_MULS(ca, a0, wa) XM_MULS(cb, a0, wb)
      XM_DEC1(wa, ra, ha, ia, i2 + 1) XM_DEC1(wb, rb, hb, ib, i2 + 1)
      if (c + 1 < KK / 128) { xq += 8; XM_2D(ra, pa, xq, 8) XM_2D(rb, pb, xq, 8) }
      XM_MULS(ca, a1, wa) XM_MULS(cb, a1, wb)
    }
    XM_COPY(sa, ca) XM_COPY(sb, cb)
    if (hf) intel_sub_group_block_write2(hs + it * 32, as_uint2((int2)(sa, sb)));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (on && !hf) {
    const int2 v = (int2)(sa, sb) + as_int2(intel_sub_group_block_read2((__local const uint*)hs + it * 32));
    const float f = fs[ti];
    intel_sub_group_block_write2((__global uint*)out + (size_t)r0 * NN + x0,
                                 as_uint2(convert_float2(v) * (float2)(xa * f, xb * f)));
  }
}
#if KK != 512
#error "xm_dn1c: a thread's half is one block of 256 inputs"
#endif
#endif
// The same for a pass of 2 - 4 rows, and the experts' sum with the shared expert's (moe.cl moe_combine's, the same
// bits). A work-group (a core) takes 256 outputs of every tile. xm_dn1 made a slot's input anew in each of an expert's
// 64 items, always for TMX slots though two thirds of the experts serve one, with 256 registers and so half the
// threads: 78 % of the bus. Here a slot's input is made once a core, the threads take the same number of steps of 64
// columns (an item on the border of two threads is summed in two parts, whole numbers), 128 registers. grid (8 * 1024),
// local 1024. tiles: eight at least (a token's experts)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_dn4(__global const ulong* xaddr, int xo0, __global const int* tiles, __global const float* gu,
    __global const float* fb,
                     __global const ushort* xs, __global const float* sh, __global const float* sgate,
                         __global const int* inv,
                     __global float* hco, int T) {
  __local ushort in[TMX * 8 * KK / 2];  // (a slot's 512 values as int8)
  __local float fs[TMX * 8];            // (their scales times the slots' weights)
  __local uint ys[TMX * 8 * 256];
  const int g = get_group_id(0), sg = get_sub_group_id(), nt = tiles[0], CS = KK / 64;
  int at = sg * nt;
  const int to = at + nt;
  {  // (this thread's first weights on their way while the inputs are made)
    const int it = at / CS, x = at % CS / 4 * SBD + SBQ + at % CS % 4 * 8;
    __global const uchar* p = (__global const uchar*)xaddr[tiles[1 + 3 * (it / 8)]] + xo0 + (size_t)(g * 256 + it % 8
        * 32) * RB;
    XM_PF(p, x) XM_PF(p + 16 * RB, x)
  }
  if (sg < T * 8) {
    const float am = xm_slot_in(gu + (size_t)sg * 2 * KK, in + sg * (KK / 2));
    if (get_sub_group_local_id() == 0) fs[sg] = am * fb[sg];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  acc_t resta, restb;
  float2 rx;
  float rf[TMX];
  int ro = -1, rn = 0;  // (the item left open at the end: its place in ys, its rows)
  while (at < to) {
    const int it = at / CS, c0 = at % CS, c1 = min(CS, c0 + to - at), ti = it / 8, xl = it % 8 * 32, x0 = g * 256 + xl;
    at += c1 - c0;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2];
    __global const uchar *pa = (__global const uchar*)xaddr[e] + xo0 + (size_t)x0 * RB, *pb = pa + 16 * RB;
    const ushort2 xv = intel_sub_group_block_read_us2(xs + (size_t)e * NN + x0);
    const float xa = convert_float(as_half(xv.x)) * (1.0f / 4096.0f), xb = convert_float(as_half(xv.y))
        * (1.0f / 4096.0f), ia = 1.0f / xa, ib = 1.0f / xb;
    int8 wa, wb;
    uint8 ra, rb;
    hdr_t ha = 0, hb = 0, na, nb;
    int x = c0 / 4 * SBD, xq = x + SBQ + c0 % 4 * 8;
    XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_) XM_2D1(ra, pa, xq, 8) XM_2D1(rb, pb, xq, 8)
    XM_DEF1(wa) XM_DEF1(wb)
    acc_t ca, cb;
    XM_ZEROS(ca) XM_ZEROS(cb)
    if (c0 % 4) { ha = na, hb = nb, x += SBD; XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_) }
    __attribute__((opencl_unroll_hint(1))) for (int t = c0; t < c1; ++t) {
      const int i2 = 2 * (t & 3);
      act_t a0, a1;
      _Pragma("unroll") for (int i = 0; i < TMX; ++i) {
        const ushort2 v = intel_sub_group_block_read_us2(in + (r0 + min(i, nr - 1)) * (KK / 2) + t * 32);
        ((ushort*)&a0)[i] = v.x, ((ushort*)&a1)[i] = v.y;
      }
      if (i2 == 0) { ha = na, hb = nb, x += SBD; XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_) }
      XM_DEC0(wa, ra, ha, ia, i2) XM_DEC0(wb, rb, hb, ib, i2)
      XM_MULS(ca, a0, wa) XM_MULS(cb, a0, wb)
      XM_DEC1(wa, ra, ha, ia, i2 + 1) XM_DEC1(wb, rb, hb, ib, i2 + 1)
      xq += i2 == 6 ? 8 + SBQ : 8;
      XM_2D(ra, pa, xq, 8) XM_2D(rb, pb, xq, 8)
      XM_MULS(ca, a1, wa) XM_MULS(cb, a1, wb)
    }
    acc_t sa, sb;
    XM_COPY(sa, ca) XM_COPY(sb, cb)
    if (!c0 && c1 < CS) {
      resta = sa, restb = sb, rx = (float2)(xa, xb), ro = r0 * 256 + xl, rn = nr;
      _Pragma("unroll") for (int i = 0; i < TMX; ++i) rf[i] = fs[r0 + min(i, nr - 1)];
    } else {
      _Pragma("unroll") for (int i = 0; i < TMX; ++i)
        if (i < nr) {
          const int2 v = (int2)(((int*)&sa)[i], ((int*)&sb)[i]);
          const float f = fs[r0 + i];
          intel_sub_group_block_write2(ys + (r0 + i) * 256 + xl, c0 ? as_uint2(v) : as_uint2(convert_float2(v)
              * (float2)(xa * f, xb * f)));
        }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ro >= 0)
    _Pragma("unroll") for (int i = 0; i < TMX; ++i)
      if (i < rn) {
        const int2 v = (int2)(((int*)&resta)[i], ((int*)&restb)[i])
            + as_int2(intel_sub_group_block_read2((__local const uint*)ys + ro + i * 256));
        intel_sub_group_block_write2(ys + ro + i * 256, as_uint2(convert_float2(v) * (float2)(rx.x * rf[i], rx.y
            * rf[i])));
      }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < T * 8) {
    const int t = sg / 8, xl = sg % 8 * 32;
    float2 v = 0.0f;
    _Pragma("unroll") for (int k = 0; k < 8; ++k) v += as_float2(intel_sub_group_block_read2((__local const uint*)ys
        + inv[t * 8 + k] * 256 + xl));
    const size_t o = (size_t)t * NN + g * 256 + xl;
    const float2 s0 = as_float2(intel_sub_group_block_read2((__global const uint*)sh + o));
    intel_sub_group_block_write2((__global uint*)hco + o, as_uint2(0.0f + (v + sgate[t] * s0)));
  }
}
#endif
#endif

#ifdef XM_SMALL
// ---- Around the products. A chunk's expert input as the norm wrote it (aq [token][KI] int8, asc [KI / 32][M] a scale
// every 32 values): each token's one scale (the largest of its 64: fs [token]) and the others as parts of it (rt
// [token][KI / 32] halves). grid (T)
#ifndef KI
#define KI 2048
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_scale(__global const float* asc, int M, __global float* fs, __global half* rt) {
  const int t = get_global_id(0);
  float a[KI / 32], m = 1e-30f;
  _Pragma("unroll") for (int b = 0; b < KI / 32; ++b) a[b] = asc[(size_t)b * M + t], m = fmax(m, a[b]);
  fs[t] = m;
  const float r = 1.0f / m;
  _Pragma("unroll") for (int b = 0; b < KI / 32; b += 16) vstore_half16((float16)(a[b], a[b + 1], a[b + 2], a[b + 3],
      a[b + 4], a[b + 5], a[b + 6],
      a[b + 7], a[b + 8], a[b + 9], a[b + 10], a[b + 11], a[b + 12], a[b + 13], a[b + 14], a[b + 15]) * r, 0, rt
          + (size_t)t * (KI / 32) + b);
}

// The slots' input rows at their tokens' one scale, a tile (of up to 64 slots) after the other: out + r0 KI: [piece of
// 32][slot of the tile][32], and span [slot] {the tile's first slot, its slots}. A work-group makes eight slots, their
// pieces side by side in one message. grid (16, tiles there can be * 8), local (16, 1)
inline ushort xm_rq(ushort q, half r) { return as_ushort(convert_char2_rte(convert_half2(as_char2(q)) * r)); }
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_gather(__global const uchar* aq, __global const half* rt, __global const int* stok,
    __global const int* tiles,
                        __global uchar* out, __global int2* span) {
  const int ti = get_global_id(1) / 8, i0 = get_global_id(1) % 8 * 8, lane = get_sub_group_local_id();
  if (ti >= tiles[0]) return;
  const int r0 = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti], n = min(8, nr - i0);
  if (n <= 0) return;
  out += (size_t)r0 * KI;
  const int row = stok[r0 + i0 + min(lane, n - 1)];
  if (lane < n) span[r0 + i0 + lane] = (int2)(r0, nr);
  __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < KI / 32; c += 8) {
    ushort8 v[8];
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {
      const int t = sub_group_broadcast(row, i);
      const ushort8 q = intel_sub_group_block_read_us8((__global const ushort*)(aq + (size_t)t * KI) + c * 16);
      const half8 r = vload8(0, rt + (size_t)t * (KI / 32) + c);
      v[i] = (ushort8)(xm_rq(q.s0, r.s0), xm_rq(q.s1, r.s1), xm_rq(q.s2, r.s2), xm_rq(q.s3, r.s3), xm_rq(q.s4, r.s4),
          xm_rq(q.s5, r.s5),
                       xm_rq(q.s6, r.s6), xm_rq(q.s7, r.s7));
    }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      __global ushort* o = (__global ushort*)(out + ((size_t)(c + j) * nr + i0) * 32);
      if (n == 8) {
        ushort8 w;
        _Pragma("unroll") for (int i = 0; i < 8; ++i) ((ushort*)&w)[i] = ((ushort*)&v[i])[j];
        intel_sub_group_block_write_us8(o, w);
      } else {
        _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < n) intel_sub_group_block_write_us(o + i * 16,
            ((ushort*)&v[i])[j]);
      }
    }
  }
}

// The down projection's input: h [slot][KD] halves to int8 with one scale a slot (fs), laid out as xm_gather's (its
// tiles, span). grid (16, slots / 8), local (16, 1)
#ifndef KD
#define KD 512
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_quant(__global const ushort* h, __global const int2* span, int slots, __global uchar* out,
    __global float* fs) {
  const int s = get_global_id(1), lane = get_sub_group_local_id();
  if (s >= slots) return;
  h += (size_t)s * KD;
  ushort8 v[KD / 128];
  half m = 0.0h;
  _Pragma("unroll") for (int c = 0; c < KD / 128; ++c) {
    v[c] = intel_sub_group_block_read_us8(h + c * 128);
    const half8 a = fabs(as_half8(v[c]));
    const half4 b = fmax(a.lo, a.hi);
    const half2 d = fmax(b.lo, b.hi);
    m = fmax(m, fmax(d.x, d.y));
  }
  const float am = fmax(convert_float(sub_group_reduce_max(m)), 1e-7f), r = 127.0f / am;
  if (lane == 0) fs[s] = am * (1.0f / 127.0f);
  const int2 sp = span[s];
  out += (size_t)sp.x * KD + (s - sp.x) * 32;
  // (a piece of 32 values: two blocks of 16 lanes, their bytes in order)
  _Pragma("unroll") for (int c = 0; c < KD / 128; ++c)
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {
      const uchar2 q = as_uchar2(convert_char2_rte(convert_float2(as_half2((ushort2)(((ushort*)&v[c])[2 * j],
          ((ushort*)&v[c])[2 * j + 1]))) * r));
      intel_sub_group_block_write_uc2(out + (size_t)(c * 4 + j) * sp.y * 32, q);
    }
}

// A token's output: its NU slots' halves (their routing weights already in them) and the gated shared expert's. out
// [token][NO] floats
// -DXM_OT: halves in tiles of 16 tokens by 128 values instead, as hc_xm.cl hx_add -DHX_OUTT reads them
// -DXM_SHH: the shared expert's output as halves (moe_xe.cl xs_mm)
// grid (16 * NO / 256, T), local (16, 1)
#ifndef NO
#define NO 2048
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_combine(__global float* out, __global const float* sh, __global const float* sgate,
    __global const ushort* y,
                         __global const int* inv) {
  const int c = get_group_id(0) * 256, t = get_global_id(1);
  const float g = sgate[t];
  const int8 s = vload8(0, inv + t * 8);
#ifdef XM_SHH
  __global const ushort* sp = (__global const ushort*)sh + (size_t)t * NO + c;
  float8 a = convert_float8(as_half8(intel_sub_group_block_read_us8(sp))) * g, b =
      convert_float8(as_half8(intel_sub_group_block_read_us8(sp + 128))) * g;
#else
  float8 a = as_float8(intel_sub_group_block_read8((__global const uint*)sh + (size_t)t * NO + c)) * g,
         b = as_float8(intel_sub_group_block_read8((__global const uint*)sh + (size_t)t * NO + c + 128)) * g;
#endif
  _Pragma("unroll") for (int k = 0; k < 8; ++k) {
    __global const ushort* p = y + (size_t)((int*)&s)[k] * NO + c;
    a += convert_float8(as_half8(intel_sub_group_block_read_us8(p))), b +=
        convert_float8(as_half8(intel_sub_group_block_read_us8(p + 128)));
  }
#ifdef XM_OT
  __global ushort* o = (__global ushort*)out + ((size_t)(t / 16) * (NO / 128) + c / 128) * 2048 + t % 16 * 128;
  intel_sub_group_block_write_us8(o, as_ushort8(convert_half8(a)));
  intel_sub_group_block_write_us8(o + 2048, as_ushort8(convert_half8(b)));
#else
  intel_sub_group_block_write8((__global uint*)out + (size_t)t * NO + c, as_uint8(a));
  intel_sub_group_block_write8((__global uint*)out + (size_t)t * NO + c + 128, as_uint8(b));
#endif
}
#endif

#ifdef XM_SIDE4
// moe_side1 for a check of 2 - TR rows of drafts: six launches one after the other in one (moe_route, moe_scan,
// moe_scatter, moe.cl moe_row_quant, swiglu_quant and the shared down projection). Group 0: each row's experts, then
// the slots by expert (then by row) and a tile an expert, as moe_scan and moe_scatter leave them (counts, offs, cursor
// are not used); group 1: the rows' input in int8, one scale a row; the others: 128 rows of w (Q8_0, 512 columns) for
// all rows of the check on the matrix units; in float arithmetic, as moe_side1, they kept the routing waiting: 20 us,
// not 12. grid (256 * (2 + N / 128)), local (256)
#ifndef KI
#define KI 2048
#endif
#define NE 256
#define NU 8
#define ST (TR * NU)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_side4(__global const float* logits, int ldl, int T, __global int* ids, __global float* wts,
    __global float* sgate, __global int* tiles,
                        __global int* stok, __global float* swt, __global int* inv, __global const float* x,
                            __global uchar* a1, __global float* f1,
                        __global const float* gu, int ldg, int F, __global const uchar* w, int N, __global float* out) {
  __local float hs[TR * 256], as[TR * 16];
  __local uchar av[TR * 512];
  __local int id[ST], first[ST];
  const int grp = get_group_id(0), sg = get_sub_group_id(), l = get_sub_group_local_id(), li = get_local_id(0);
  if (grp == 0) {
    if (sg < T) {  // (as moe_route)
      __global const float* lg = logits + (size_t)sg * ldl;
      float v[16], mx = -INFINITY;
      _Pragma("unroll") for (int i = 0; i < 16; ++i) {
        v[i] = lg[i * 16 + l];
        mx = fmax(mx, v[i]);
      }
      mx = sub_group_reduce_max(mx);
      int sel[NU];
      float p[NU], sum = 0.0f;
      _Pragma("unroll") for (int k = 0; k < NU; ++k) {
        float bv = -INFINITY;
        int bi = NE;
        _Pragma("unroll") for (int i = 0; i < 16; ++i)
          if (v[i] > bv) { bv = v[i]; bi = i * 16 + l; }
        const float gv = sub_group_reduce_max(bv);
        const int gi = sub_group_reduce_min(bv == gv ? bi : NE);
        _Pragma("unroll") for (int i = 0; i < 16; ++i)
          if (i * 16 + l == gi) v[i] = -INFINITY;
        sel[k] = min(gi, NE - 1);
        p[k] = exp(gv - mx);
        sum += p[k];
      }
      _Pragma("unroll") for (int k = 0; k < NU; ++k)
        if (l == k) {
          id[sg * NU + k] = sel[k], hs[sg * NU + k] = p[k] / sum;
          // (read where some experts are not in the GPU's memory)
          ids[sg * NU + k] = sel[k], wts[sg * NU + k] = p[k] / sum;
        }
      if (l == 0) sgate[sg] = 1.0f / (1.0f + exp(-lg[NE]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n = T * NU;
    int e = 0, lt = 0, eq = 0, before = 0;
    if (li < n) {
      e = id[li];
      for (int j = 0; j < n; ++j) {
        const int o = id[j];
        lt += o < e, eq += o == e, before += o == e && j < li;
      }
      const int s = lt + before;
      stok[s] = li / NU, swt[s] = hs[li], inv[li] = s;
      first[li] = before == 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (li < n && first[li]) {
      int ti = 0, all = 0;
      for (int j = 0; j < n; ++j) ti += first[j] && id[j] < e, all += first[j];
      __global int* tp = tiles + 1 + 3 * ti;
      tp[0] = e, tp[1] = lt, tp[2] = eq;
      if (li == 0) tiles[0] = all;  // (choice 0 is always its expert's first)
    }
    return;
  }
  if (grp == 1) {  // (four sub-groups a row)
    const int t = sg / 4;
    float8 v[KI / 512];
    float m = 0;
    if (t < T) {
      _Pragma("unroll") for (int c = 0; c < KI / 512; ++c) {
        v[c] = as_float8(intel_sub_group_block_read8((__global const uint*)x + (size_t)t * KI + sg % 4 * (KI / 4) + c
            * 128));
        const float8 b = fabs(v[c]);
        const float4 d = fmax(b.lo, b.hi);
        m = fmax(m, fmax(fmax(d.x, d.y), fmax(d.z, d.w)));
      }
      m = sub_group_reduce_max(m);
      if (l == 0) hs[sg] = m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t < T) {
      __local const float* q = hs + t * 4;
      m = fmax(fmax(fmax(q[0], q[1]), fmax(q[2], q[3])), 1e-30f);
      const float r = 127.0f / m;
      if (sg % 4 == 0 && l == 0) f1[t] = m * (1.0f / 127.0f);
      _Pragma("unroll") for (int c = 0; c < KI / 512; ++c)
        intel_sub_group_block_write_uc8(a1 + (size_t)t * KI + sg % 4 * (KI / 4) + c * 128,
            as_uchar8(convert_char8_rte(v[c] * r)));
    }
    return;
  }
  // (the activation once a work-group: a thread 32 values of each row, int8 with their scale as swiglu_quant's)
  _Pragma("unroll") for (int t = 0; t < TR; ++t) {
    __global const uint* gp = (__global const uint*)gu + (size_t)min(t, T - 1) * ldg + sg * 32;
    const float2 a = as_float2(intel_sub_group_block_read2(gp)), v = a / (1.0f + exp(-a))
        * as_float2(intel_sub_group_block_read2(gp + F));
    const float m = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y))), r = m > 0.0f ? 127.0f / m : 0.0f;
    if (l == 0) as[t * 16 + sg] = m * (1.0f / 127.0f);
    intel_sub_group_block_write_uc2(av + t * 512 + sg * 32, as_uchar2(convert_char2_rte(v * r)));
  }
  // 16 rows of w by half of the columns a thread. Their words come transposed from memory (a 2D load), as the matrix
  // units take them
  const int rb = sg / 2, hf = sg % 2, n0 = ((grp - 2) * 8 + rb) * 16;
  __global const uchar* p = w + (size_t)n0 * 544;
#define S4_LD(v, x, \
    n) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32." #n "x16tn flat[%1,0x21F,0xF,0x21F,%2,0x0]\n" \
    : "=rw"(v) : "rw"((ulong)p), "rw"((int)(x)));
  uint8 cur, nxt;
  uint4 sc;
  S4_LD(sc, hf * 68, 4) S4_LD(nxt, hf * 68 + 4, 8)
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc[TR], ai[TR];
  _Pragma("unroll") for (int t = 0; t < TR; ++t) acc[t] = 0.0f, ai[t] =
      as_float(intel_sub_group_block_read((__local const uint*)as + t * 16));
  _Pragma("unroll") for (int k = 0; k < 8; ++k) {
    cur = nxt;
    if (k < 7) S4_LD(nxt, hf * 68 + 4 + (k + 1) * 8, 8)
    act_t a;
    _Pragma("unroll") for (int t = 0; t < TR; ++t) ((ushort*)&a)[t] =
        intel_sub_group_block_read_us((__local const ushort*)av + t * 256 + (hf * 8 + k) * 16);
    acc_t c;
    __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=" XM_STR(TMX8)
        " alias=<%1,0>\n.decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n"
                     "dpas.s8.s8.8." XM_STR(TMX) " (M1_NM, 16) %0.0 %%null.0 WU.0 AL(0,0)\n}\n" : "=rw"(c) : "rw"(a),
                         "rw"(cur));
    const uint sw = ((const uint*)&sc)[k / 2];
    const float ws = convert_float(as_half((ushort)(k & 1 ? sw >> 16 : sw)));
    _Pragma("unroll") for (int t = 0; t < TR; ++t) acc[t] += convert_float(((const int*)&c)[t]) * (ws
        * sub_group_broadcast(ai[t], hf * 8 + k));
  }
  _Pragma("unroll") for (int t = 0; t < TR; ++t) intel_sub_group_block_write((__local uint*)hs + ((rb * 2 + hf) * TR
      + t) * 16, as_uint(acc[t]));
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = sg; i < 8 * TR; i += 16) {
    const int r = i / TR, t = i % TR;
    const float v = as_float(intel_sub_group_block_read((__local const uint*)hs + (r * 2 * TR + t) * 16))
        + as_float(intel_sub_group_block_read((__local const uint*)hs + ((r * 2 + 1) * TR + t) * 16));
    if (t < T) intel_sub_group_block_write((__global uint*)out + (size_t)t * N + ((grp - 2) * 8 + r) * 16, as_uint(v));
  }
}
#endif
