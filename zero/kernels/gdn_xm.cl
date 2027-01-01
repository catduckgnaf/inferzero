// Taken over from inferzero-140V (MarkusSecundus, Apache License 2.0; NOTICE), written for the Arc 140V. Changed here:
// gx_fuse reads its rows as the dense products write them, 32-bit floats, and gx_norm has the SiLU gate too.
// The DeltaNet of a prompt chunk on the matrix units of Xe2, in blocks of 16 tokens and 16-bit floats (ARC_GDN_XM,
// zero/gemm/strategies/gdn_xm.h). ops.cl's gdn_recur sweeps the state twice a token in
// f32; here a block's 16 steps are solved at once. For one v head (state S [128 v][128 k], decays l_t, gates b_t, a
// block's tokens t = 0 .. 15), with r_jt = l_(j+1) .. l_t and c_t = r of the state before the block:
//   P = S K', Q' = S Q', G = K K', H = K Q'                    products on the units
//   d_t = b_t (v_t - c_t P_t - sum_(j<t) r_jt G_jt d_j)        the step's update vector: D = (V - c P) M, M = b (I + (r
//   G) b)^-1, a 16 x 16
//                                                              triangular inverse in f32, the same for all 128 v
//   o_t = c_t Q'_t + sum_(j<=t) r_jt H_jt d_j                  O = c Q' + D (r H)
//   S  <- c_15 S + sum_j r_j15 d_j k_j'                        S = c S + (D r) K
// The same recurrence, not bit for bit (sums in another order, products of halves).
//
// y [channel group 64][t / 16][16 tokens][128] halves: the conv's q (unit length: gx_norm puts 1 / sqrt(128) back), k,
// v rows, zeros past the chunk's end. g [v head][t / 16][2][16]: the sums of log2 decay from the block's start, the
// gates. o [v head][t / 16][64 pairs of v][16 tokens]{v, v + 1}.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#ifndef NV
#define NV 32
#endif
#ifndef NK
#define NK 16
#endif
#define C ((2 * NK + NV) * 128)
#define TB 2048  // (halves of a tile of 16 tokens by 128 channels)

#ifdef GX_GATES
// a block's sums of log2 decay from its start and its gates grid (16, tiles), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_gates(__global const float* ab, __global const float* dt, __global const float* sa, __global float* g,
    int T, int tiles) {
  const int b = get_group_id(1), lane = get_sub_group_local_id(), t = b * 16 + lane;
  const bool on = t < T;
  for (int h = 0; h < NV; ++h) {
    const float a = on ? ab[(size_t)t * 2 * NV + h] + dt[h] : 0.0f, z = on ? ab[(size_t)t * 2 * NV + NV + h] : 0.0f;
    const float l = on ? (a > 20.0f ? a : log(1.0f + exp(a))) * sa[h] * M_LOG2E_F : 0.0f;
    intel_sub_group_block_write2((__global uint*)g + ((size_t)h * tiles + b) * 32,
        as_uint2((float2)(sub_group_scan_inclusive_add(l), on ? 1.0f / (1.0f + exp(-z)) : 0.0f)));
  }
}
#endif

#ifdef GX_FUSE
#define GX_8(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
// (registers changed in place are read by inline code only: the compiler takes them for unchanged. gx_cp: a copy it may
//  read)
inline ushort16 gx_cp(ushort16 v) {
  ushort16 r;
  __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n"
                   ".decl SV v_type=G type=d num_elts=128 alias=<%1,0>\n"
                   "mov (M1_NM, 32) DV(0,0)<1> SV(0,0)<1;1,0>\nmov (M1_NM, 32) DV(2,0)<1> SV(2,0)<1;1,0>\n"
                   "mov (M1_NM, 32) DV(4,0)<1> SV(4,0)<1;1,0>\nmov (M1_NM, 32) DV(6,0)<1> SV(6,0)<1;1,0>\n}\n"
                       : "=rw"(r) : "rw"(v));
  return r;
}
#define GX_CP(d, \
    s) __asm__ \
    volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
             ".decl SV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> SV(0,0)<1;1,0>\nmov (M1_NM, 32) DV(2,0)<1> SV(2,0)<1;1,0>\n" \
  "mov (M1_NM, 32) DV(4,0)<1> SV(4,0)<1;1,0>\nmov (M1_NM, 32) DV(6,0)<1> SV(6,0)<1;1,0>\n}\n" : "=rw"(d) : "rw"(s));
#define GX_ZERO(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// c [16 rows][16 lanes] += a [16 rows][16] x w (16 values by 16 lanes, in pairs)
#define GX_MUL(c, a, w)                                                                                         \
  __asm__ volatile("{\n.decl CL v_type=G type=hf num_elts=128 alias=<%0,0>\n" \
                   ".decl CH v_type=G type=hf num_elts=128 alias=<%0,256>\n" \
          ".decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n.decl AH v_type=G type=ud num_elts=64 alias=<%1,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n"                                               \
          "dpas.hf.hf.8.8 (M1_NM, 16) CL.0 CL.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.hf.hf.8.8 (M1_NM, 16) CH.0 CH.0 WU.0 AH(0,0)\n}\n" :: "rw"(c), "rw"(a), "rw"(w));
// s *= f (one half)
#define GX_SCL(s, f)                                                                                            \
  __asm__ volatile("{\n.decl SV v_type=G type=hf num_elts=256 alias=<%0,0>\n"                                   \
          "mul (M1_NM, 32) SV(0,0)<1> SV(0,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(1,0)<1> SV(1,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(2,0)<1> SV(2,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(3,0)<1> SV(3,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(4,0)<1> SV(4,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(5,0)<1> SV(5,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(6,0)<1> SV(6,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(7,0)<1> SV(7,0)<1;1,0> %1(0,0)<0;1,0>\n}\n" :: "rw"(s), "rw"(f));
// The state is s 2^ex, ex one float a head in (-1, 0], so that a block only ever halves s, which is exact (but for
// values under 6.1e-5, by 3e-8 at most). Multiplied by the block's decay as a half, s was rounded: a decay near 1
// became 1 or the next half below it, and the error grew with the prompt. The true state's largest values are at most
// doubled in s.
// gx_step: after a block whose decays sum to Ll (a power of 2; -100 at least: a decay of 0 is -inf), ex is the new one,
// up what a value added to the state is multiplied by to be added to s; returns what s is multiplied by
inline half gx_step(float Ll, float* ex, float* up) {
  const float e = fmax(*ex + Ll, -100.0f), w = floor(-e);
  *ex = e + w, *up = native_exp2(-*ex);
  return convert_half(native_exp2(-w));
}
#define GX_DECAY(L) native_exp2((L) + ex)
#define GX_NEXT float up; const half cl = gx_step(Ll, &ex, &up); \
    const ushort16 D2 = as_ushort16(D * convert_half(rl * up));
#define GX_OUT(x) (convert_float(x) * native_exp2(ex))

// The convolution and the recurrence in one: the rows between them stay in local memory, 128 of the DeltaNet's 304 MB a
// layer. A work-group: a k head's 8 slices of 16 channels for each of the v heads that use it (h = kh, kh + NK ..).
// Each thread convolves two slices of 16 channels: one of q's or k's and its own of v (floats, as the dense products
// write them). A step b: block b + 1 to unit length and into local memory, block b + 2 convolved and its part of the
// rows' squares left there, block b's recurrence. Local memory, two blocks' [q rows: 8 slices][16 tokens][16 channels],
// k's rows, k's rows in pairs of tokens [8 slices][8 pairs][16 channels]{t, t + 1}, v's rows [thread]; then the squares
// [2][q, k][8 slices][16 tokens]
#define FS_T (NV / NK * 8)            // (threads a work-group)
#define FS_B (12288 + FS_T * 512)
#define FS_S (2 * FS_B)
#define FS_N (FS_S + 2048)
// 16 tokens (row 0 of p's surface on) by 16 channels of the rows [T][C] floats, as halves; and the same asked for
#if NV == 32
#define FX_W "0x7FFF"  // (a row's bytes less one)
#elif NV == 48
#define FX_W "0x9FFF"
#endif
#define FX_RD(v, p, i) { uint16 u_; const int x_ = 16 * (i); \
    __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32.16x16nn flat[%1," FX_W ",0xF," FX_W ",%2,0x0]\n" \
        : "=rw"(u_) : "rw"((ulong)(p)), "rw"(x_)); \
    half16 h_; _Pragma("unroll") for (int i_ = 0; i_ < 16; ++i_) \
        ((half*)&h_)[i_] = convert_half(as_float(((const uint*)&u_)[i_])); v = as_ushort16(h_); }
#define FX_AHEAD(p, i) { const int x_ = 16 * (i); \
    __asm__ volatile("lsc_load_block2d.ugm.ca.ca (M1_NM, 1) " \
                     "%%null:d32.16x16nn flat[%0," FX_W ",0xF," FX_W ",%1,0x0]\n" \
        :: "rw"((ulong)(p)), "rw"(x_)); }
#define FX_ST(v, p) { const uint p_ = (p); \
    __asm__ volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d64x64t\n" :: "rw"(v), "rw"(p_)); }
#define FX_LD(v, p, o) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a32\n" : "=rw"(v) : "rw"(p));
// rows [16 tokens][16 channels] as 8 pairs of channels by 16 tokens (a lane a token)
#define FX_LDT(v, p, o) __asm__ volatile("lsc_load.slm (M1_NM, 16) %0:d32x8 flat[%1+" o "]:a32\n" : "=rw"(v) : "rw"(p));
#define FX_Q0 "0x0"
#define FX_K0 "0x1000"
#define FX_V0 "0x2000"
#define FX_Q1 "0x200"
#define FX_K1 "0x1200"
#define FX_V1 "0x2200"
#define FX_Q2 "0x400"
#define FX_K2 "0x1400"
#define FX_V2 "0x2400"
#define FX_Q3 "0x600"
#define FX_K3 "0x1600"
#define FX_V3 "0x2600"
#define FX_Q4 "0x800"
#define FX_K4 "0x1800"
#define FX_V4 "0x2800"
#define FX_Q5 "0xA00"
#define FX_K5 "0x1A00"
#define FX_V5 "0x2A00"
#define FX_Q6 "0xC00"
#define FX_K6 "0x1C00"
#define FX_V6 "0x2C00"
#define FX_Q7 "0xE00"
#define FX_K7 "0x1E00"
#define FX_V7 "0x2E00"
// (q and k as halves a sixteenth of their size: a product of two rows stays below 65,504 up to a length of 4,000)
#define FX_SC 0.0625f
// a slice's 4 taps as halves, each for two tokens at once; its history: rows 1 - 3 of 4
#define FX_CONV_INIT(n, hg) half8 w##n; half4 hist_##n = 0; { const float4 f_ = vload4(0, cw + (size_t)((hg) * 128 \
    + sl * 16 + lane) * 4); \
  _Pragma("unroll") for (int j = 0; j < 4; ++j) { const half q_ = convert_half(((const float*)&f_)[j]); \
      ((half*)&w##n)[2 * j] = q_, ((half*)&w##n)[2 * j + 1] = q_; } \
  _Pragma("unroll") for (int j = 0; j < 3; ++j) ((half*)&hist_##n)[j + 1] = \
      convert_half(as_float(intel_sub_group_block_read((__global const uint*)cstate + (size_t)j * C + (hg) * 128 + sl \
      * 16))); }
// y [16 tokens][16 channels] = a / (1 + e^-a), a = the 4 taps over rows t - 3 .. t of (hist: 4 rows, then x: 16).
// Registers hold two rows: tokens t, t + 1 from rows t + 1 .. t + 5 of X
#define FX_C2(g, r0, r1, r2, \
    r3) "mul (M1_NM, 32) A(" g ",0)<1> X(" r0 ")<1;1,0> W(0,0)<1;1,0>\nmad (M1_NM, 32) A(" g ",0)<1> X(" r1 \
    ")<1;1,0> W(1,0)<1;1,0> A(" g ",0)<1;1,0>\n" \
  "mad (M1_NM, 32) A(" g ",0)<1> X(" r2 ")<1;1,0> W(2,0)<1;1,0> A(" g ",0)<1;1,0>\nmad (M1_NM, 32) A(" g ",0)<1> X(" \
      r3 ")<1;1,0> W(3,0)<1;1,0> A(" g ",0)<1;1,0>\n"
#define FX_MAD4(a, x, h, \
    w) __asm__("{\n.decl A v_type=G type=hf num_elts=256 align=GRF\n" \
               ".decl R v_type=G type=hf num_elts=256 alias=<%0,0>\n.decl X v_type=G type=hf num_elts=320 align=GRF\n" \
    ".decl XI v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
  ".decl HI v_type=G type=hf num_elts=64 alias=<%2,0>\n.decl W v_type=G type=hf num_elts=128 alias=<%3,0>\n" \
  "mov (M1_NM, 32) X(0,0)<1> HI(0,0)<1;1,0>\nmov (M1_NM, 32) X(1,0)<1> HI(1,0)<1;1,0>\n" \
  FX_X("2", "0") FX_X("3", "1") FX_X("4", "2") FX_X("5", "3") FX_X("6", "4") FX_X("7", "5") FX_X("8", "6") FX_X("9", \
      "7") \
  FX_C2("0", "0,16", "1,0", "1,16", "2,0") FX_C2("1", "1,16", "2,0", "2,16", "3,0") FX_C2("2", "2,16", "3,0", "3,16", \
      "4,0") FX_C2("3", "3,16", "4,0", "4,16", "5,0") \
  FX_C2("4", "4,16", "5,0", "5,16", "6,0") FX_C2("5", "5,16", "6,0", "6,16", "7,0") FX_C2("6", "6,16", "7,0", "7,16", \
      "8,0") FX_C2("7", "7,16", "8,0", "8,16", "9,0") \
  FX_Y("0") FX_Y("1") FX_Y("2") FX_Y("3") FX_Y("4") FX_Y("5") FX_Y("6") FX_Y("7") "}\n" : "=rw"(a) : "rw"(x), "rw"(h), \
      "rw"(w));
#define FX_X(d, s) "mov (M1_NM, 32) X(" d ",0)<1> XI(" s ",0)<1;1,0>\n"
#define FX_Y(g) "mov (M1_NM, 32) R(" g ",0)<1> A(" g ",0)<1;1,0>\n"
#define FX_CONV(r, n, y) { half16 a_; FX_MAD4(a_, r, hist_##n, w##n) const half16 x_ = as_half16(r); \
    _Pragma("unroll") for (int i = 0; i < 16; ++i) { const half v = ((const half*)&a_)[i]; ((half*)&y)[i] = v \
        * native_recip(1.0h + native_exp2(v * -1.44269504h)); } hist_##n = (half4)(0.0h, x_.sd, x_.se, x_.sf); }
// s: lane t the sum of register t of a's 16
#define FX_T1(d, s) "add (M1_NM, 16) Q1(" d ",0)<1> AV(" s ",0)<16;8,1> AV(" s ",8)<16;8,1>\n"
#define FX_TREE(s, \
    a) __asm__("{\n.decl AV v_type=G type=f num_elts=256 alias=<%1,0>\n" \
               ".decl Q1 v_type=G type=f num_elts=128 align=GRF\n.decl Q2 v_type=G type=f num_elts=64 align=GRF\n" \
    ".decl Q3 v_type=G type=f num_elts=32 align=GRF\n" \
  FX_T1("0", "0") FX_T1("1", "2") FX_T1("2", "4") FX_T1("3", "6") FX_T1("4", "8") FX_T1("5", "10") FX_T1("6", \
      "12") FX_T1("7", "14") \
  "add (M1_NM, 16) Q2(0,0)<1> Q1(0,0)<8;4,1> Q1(0,4)<8;4,1>\n" \
  "add (M1_NM, 16) Q2(1,0)<1> Q1(2,0)<8;4,1> Q1(2,4)<8;4,1>\n" \
  "add (M1_NM, 16) Q2(2,0)<1> Q1(4,0)<8;4,1> Q1(4,4)<8;4,1>\n" \
  "add (M1_NM, 16) Q2(3,0)<1> Q1(6,0)<8;4,1> Q1(6,4)<8;4,1>\n" \
  "add (M1_NM, 16) Q3(0,0)<1> Q2(0,0)<4;2,1> Q2(0,2)<4;2,1>\n" \
  "add (M1_NM, 16) Q3(1,0)<1> Q2(2,0)<4;2,1> Q2(2,2)<4;2,1>\n" \
  "add (M1_NM, 16) %0(0,0)<1> Q3(0,0)<2;1,0> Q3(0,1)<2;1,0>\n}\n" : "=rw"(s) : "rw"(a));
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(FS_T * 16, 1, 1)))
__kernel void gx_fuse(__global const float* qkv, __global const float* cstate, __global const float* cw,
    __global const float* g, __global const float* S, __global ushort* o, __global float* Sout,
                      int T, int tiles, float eps) {
  __local ulong8 slm[FS_N / 64];
  const uint sb = (uint)(ulong)slm;
  const int kh = get_group_id(0), sg = get_sub_group_id(), sl = sg % 8, h = kh + sg / 8 * NK, lane =
      get_sub_group_local_id();
  // the convolution's two slices: channels 16 a.. of q (sg < 8) or k, and the item's own v
  const int qk = sg < 16, ha = (sg / 8) * NK + kh, hv = 2 * NK + h;
  FX_CONV_INIT(a, ha) FX_CONV_INIT(v, hv)
  __global const float *xa = qkv + ha * 128, *xv = qkv + hv * 128;
#define GX_SV(i) ushort16 s##i;
  GX_8(GX_SV)
  __global const float* sp = S + ((size_t)h * 128 + sl * 16) * 128;
  {
#define GX_TV(i) half16 a##i;
    GX_8(GX_TV)
    _Pragma("unroll") for (int j = 0; j < 16; ++j) {
      const half8 r = convert_half8(as_float8(intel_sub_group_block_read8((__global const uint*)sp + j * 128)));
#define GX_IN(i) ((half*)&a##i)[j] = r.s##i;
      GX_8(GX_IN)
    }
#define GX_CI(i) GX_CP(s##i, as_ushort16(a##i))
    GX_8(GX_CI)
  }
  __global const uint* gp = (__global const uint*)g + (size_t)h * tiles * 32;
  __global ushort* op = o + (size_t)h * tiles * TB + sl * 256;
  float ex = 0.0f;  // (the state is s 2^ex: gx_step)
  __attribute__((opencl_unroll_hint(1))) for (int b = -1; b < tiles; ++b) {
    if (b + 1 < tiles) {  // block b + 1 convolved, into local memory; its rows' squares, this slice's part
      const uint to = sb + ((b + 1) & 1) * FS_B;
      if (b + 3 < tiles) { FX_AHEAD(xa + (size_t)(b + 3) * 16 * C, sl) FX_AHEAD(xv + (size_t)(b + 3) * 16 * C, sl) }
      ushort16 ra, rv;
      FX_RD(ra, xa + (size_t)(b + 1) * 16 * C, sl) FX_RD(rv, xv + (size_t)(b + 1) * 16 * C, sl)
      // (rows past the chunk's end hold whatever the buffer held: their gates are 0, but 0 x inf is NaN, in the state)
      if ((b + 2) * 16 > T) {
        _Pragma("unroll") for (int i = 0; i < 16; ++i) {
          const bool on = (b + 1) * 16 + i < T;
          ((ushort*)&ra)[i] = on ? ((const ushort*)&ra)[i] : 0, ((ushort*)&rv)[i] = on ? ((const ushort*)&rv)[i] : 0;
        }
      }
      half16 y;
      if (qk) {
        float16 y2;
        FX_CONV(ra, a, y)
        _Pragma("unroll") for (int i = 0; i < 16; ++i) { const float v = convert_float(((const half*)&y)[i]);
            ((float*)&y2)[i] = v * v; }
        y *= (half)FX_SC;
        float s;
        FX_TREE(s, y2)
        intel_sub_group_block_write((__local uint*)((__local uchar*)slm + FS_S + ((b + 1) & 1) * 1024 + sg * 64),
            as_uint(s));
        FX_ST(as_ushort16(y), to + sg * 512)
        if (sg >= 8) {
          uint8 p;
          _Pragma("unroll") for (int j = 0; j < 8; ++j) ((uint*)&p)[j] = as_uint((half2)(((const half*)&y)[2 * j],
              ((const half*)&y)[2 * j + 1]));
          FX_ST(p, to + 8192 + sl * 512)
        }
      }
      FX_CONV(rv, v, y)
      FX_ST(as_ushort16(y), to + 12288 + sg * 512)
    }
    if (b >= 0) {
    ushort16 p, u, gg, hh;
    GX_ZERO(p) GX_ZERO(u) GX_ZERO(gg) GX_ZERO(hh)
    uint8 vt;  // (a register 16 tokens of a pair of v)
    const uint from = sb + (b & 1) * FS_B, tk = from + lane * 32, tv = tk + 12288 + sg * 512, ps = sb + FS_S + (b & 1)
        * 1024;
    FX_LDT(vt, tv, "0x0")
    float nq, nk;  // (lane t: what token t's q and k rows are to be multiplied by to have length 1)
    {
      uint8 sq, sk;
      FX_LD(sq, ps, "0x0") FX_LD(sk, ps, "0x200")
#define FX_N(s) (1.0f / FX_SC) * rsqrt(((as_float(s.s0) + as_float(s.s1)) + (as_float(s.s2) + as_float(s.s3))) \
    + ((as_float(s.s4) + as_float(s.s5)) + (as_float(s.s6) + as_float(s.s7))) + eps)
      nq = FX_N(sq), nk = FX_N(sk);
    }
    const float2 lb = as_float2(intel_sub_group_block_read2(gp));
#define GX_KV(i) ushort16 kv##i;
    GX_8(GX_KV)
#define GX_L(i) ushort16 kt##i, qt##i, kr##i; FX_LDT(kt##i, tk, FX_K##i) FX_LDT(qt##i, tk, FX_Q##i) FX_LD(kr##i, from, \
    FX_K##i) FX_LD(kv##i, from, FX_V##i)
#define GX_M(i) GX_MUL(p, s##i, kt##i) GX_MUL(u, s##i, qt##i) GX_MUL(gg, kr##i, kt##i) GX_MUL(hh, kr##i, qt##i)
    GX_L(0) GX_L(1) GX_M(0) GX_L(2) GX_M(1) GX_L(3) GX_M(2) GX_L(4) GX_M(3) GX_L(5) GX_M(4) GX_L(6) GX_M(5) GX_L(7)
        GX_M(6) GX_M(7)
    const half16 P = as_half16(gx_cp(p)), U = as_half16(gx_cp(u)), G = as_half16(gx_cp(gg)), H = as_half16(gx_cp(hh));
    // the block's 16 x 16 system
    // (nk: k's rows at unit length, in the factors that multiply them)
    const float L = lb.x, be = lb.y, c = GX_DECAY(L), Ll = sub_group_broadcast(L, 15), rl = native_exp2(Ll - L) * nk,
        bk = be * nk, Lk = L - log2(nk);
    float n[16];
    uint8 mv, hv;
    {
      float ab[16];
      half hr[16];
      _Pragma("unroll") for (int j = 0; j < 16; ++j) {
        const float r = native_exp2(L - sub_group_broadcast(Lk, j));
        ab[j] = lane > j ? r * bk * convert_float(((const half*)&G)[j]) : 0.0f;
        hr[j] = lane >= j ? convert_half(r * nq * convert_float(((const half*)&H)[j])) : 0.0h;
      }
      _Pragma("unroll") for (int j = 15; j >= 0; --j) {
        n[j] = lane == j ? 1.0f : 0.0f;
        _Pragma("unroll") for (int i = j + 1; i < 16; ++i) n[j] = fma(-sub_group_broadcast(ab[j], i), n[i], n[j]);
      }
      _Pragma("unroll") for (int j = 0; j < 8; ++j) {
        const half m0 = convert_half(sub_group_broadcast(be, 2 * j) * n[2 * j]), m1 =
            convert_half(sub_group_broadcast(be, 2 * j + 1) * n[2 * j + 1]);
        ((uint*)&mv)[j] = as_uint((half2)(m0, m1));
        ((uint*)&hv)[j] = as_uint((half2)(hr[2 * j], hr[2 * j + 1]));
      }
    }
    half16 R;
    const half ch = convert_half(c * nk), cq = convert_half(c * nq);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      const half2 v2 = as_half2(((const uint*)&vt)[j]);
      ((half*)&R)[2 * j] = fma(-ch, ((const half*)&P)[2 * j], v2.x), ((half*)&R)[2 * j + 1] = fma(-ch,
          ((const half*)&P)[2 * j + 1], v2.y);
    }
    ushort16 d, ou;
    GX_ZERO(d)
    GX_MUL(d, as_ushort16(R), mv)
    const half16 D = as_half16(gx_cp(d));
    GX_CP(ou, as_ushort16(U * cq))
    GX_MUL(ou, as_ushort16(D), hv)
    const half16 O = as_half16(gx_cp(ou));
    uint8 ow;
    _Pragma("unroll") for (int j = 0; j < 8; ++j) ((uint*)&ow)[j] = as_uint((half2)(((const half*)&O)[2 * j],
        ((const half*)&O)[2 * j + 1]));
    intel_sub_group_block_write8((__global uint*)op, ow);
    gp += 32, op += TB;
    GX_NEXT
#define GX_U(i) GX_SCL(s##i, cl) GX_MUL(s##i, D2, kv##i)
    GX_8(GX_U)
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  {
#define GX_CO(i) const half16 e##i = as_half16(gx_cp(s##i));
    GX_8(GX_CO)
    __global float* so = Sout + ((size_t)h * 128 + sl * 16) * 128;
    _Pragma("unroll") for (int j = 0; j < 16; ++j) {
      float8 r;
#define GX_OT(i) r.s##i = GX_OUT(((const half*)&e##i)[j]);
      GX_8(GX_OT)
      intel_sub_group_block_write8((__global uint*)so + j * 128, as_uint8(r));
    }
  }
}
#endif

#ifdef GX_NORM
#ifdef GATE_SIGMOID
#define GX_GATED(x, z) ((x) / (1.0f + native_exp(-(z))))
#else  // (SiLU)
#define GX_GATED(x, z) ((x) * (z) / (1.0f + native_exp(-(z))))
#endif
// a token's 128 values of a head: v to unit root mean square, times the norm's weights, times the gate of z
inline float8 gx_gate_row(float8 v, float8 wv, float8 zv, float eps) {
  const float ss = sub_group_reduce_add(dot(v.lo, v.lo) + dot(v.hi, v.hi)) * (1.0f / 128.0f);
  const float r = rsqrt(ss / 128.0f + eps) * rsqrt(128.0f);
  return GX_GATED(v * r * wv, zv);
}
#ifdef GX_INT8
// A token's 128 values of head h as ops.cl quant_store16 leaves them with a scale per 32 values: the int8 row, and for
// lane t of sc / sum the scales and the sums of 16 values of token t of the tile. The rest the int8 values miss goes
// back in v (the residual's pass, -DQ2_AQ). Component c, lane l of v: value 16 c + l
inline void gx_quant(float8* v, __global uchar* row, int t, float4* sc, int4* sum) {
  const int lane = get_sub_group_local_id();
  uchar8 k;
  _Pragma("unroll") for (int i = 0; i < 4; ++i) {
    const float2 x = (float2)(((float*)v)[2 * i], ((float*)v)[2 * i + 1]);
    const float amax = sub_group_reduce_max(fmax(fabs(x.x), fabs(x.y))), inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int2 q = convert_int2_rte(x * inv);
    // (two sums, each within 16 x 127, in one: the high one takes the low one's borrow, undone where they are stored)
    const int s = sub_group_reduce_add(q.x + q.y * 65536);
    ((uchar*)&k)[2 * i] = (uchar)q.x, ((uchar*)&k)[2 * i + 1] = (uchar)q.y;
    if (lane == t) ((float*)sc)[i] = amax / 127.0f, ((int*)sum)[i] = s;
    ((float*)v)[2 * i] = x.x - (float)q.x * (amax / 127.0f);
    ((float*)v)[2 * i + 1] = x.y - (float)q.y * (amax / 127.0f);
  }
  intel_sub_group_block_write_uc8(row, k);
}
// a tile's scales [NV 4][M] and sums [NV 8][M], lane t: token t
inline void gx_quant_end(__global float* asc, __global ushort* absum, int h, int b, int M, float4 sc, int4 sum) {
  _Pragma("unroll") for (int i = 0; i < 4; ++i) {
    const int s = ((const int*)&sum)[i], lo = (int)(short)s;
    intel_sub_group_block_write((__global uint*)asc + (size_t)(h * 4 + i) * M + b * 16,
                                as_uint(((const float*)&sc)[i]));
    intel_sub_group_block_write_us(absum + (size_t)(h * 8 + 2 * i) * M + b * 16, (ushort)lo);
    intel_sub_group_block_write_us(absum + (size_t)(h * 8 + 2 * i + 1) * M + b * 16, (ushort)((s - lo) >> 16));
  }
}
#endif
// The rows of ssm_out's input: o to unit root mean square over a head times the norm's weights times the gate of z,
// zeros from T on. Floats [M][NV 128] (what engine_h8.h's rotation reads); -DGX_INT8: gated_norm_quant's int8 rows with
// a scale per 32 values, and with -DQ2_AQ their residual's (the modes of two passes), for the products that read those.
// grid (16 * NV, M / 16), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_norm(__global const ushort* o, __global const float* z, __global const float* w,
#ifdef GX_INT8
    __global uchar* aq, __global float* asc, __global ushort* absum, int M,
#else
    __global float* out,
#endif
    int T, int tiles, float eps) {
  const int h = get_group_id(0), b = get_group_id(1);
#ifdef GX_INT8
  float4 sc = 0.0f;
  int4 sum = 0;
#ifdef Q2_AQ
  float4 sc2 = 0.0f;
  int4 sum2 = 0;
#endif
  for (int tt = max(b * 16, T); tt < b * 16 + 16; ++tt) {
    intel_sub_group_block_write_uc8(aq + (size_t)tt * NV * 128 + h * 128, (uchar8)0);
#ifdef Q2_AQ
    intel_sub_group_block_write_uc8(aq + Q2_AQ + (size_t)tt * NV * 128 + h * 128, (uchar8)0);
#endif
  }
  if (b < tiles) {
#else
  for (int tt = max(b * 16, T); tt < b * 16 + 16; ++tt)
    intel_sub_group_block_write8((__global uint*)out + (size_t)tt * NV * 128 + h * 128, (uint8)0);
  if (b >= tiles) return;
  {
#endif
  const float8 wv = as_float8(intel_sub_group_block_read8((__global const uint*)w));
  __global const ushort* op = o + ((size_t)h * tiles + b) * TB;
  _Pragma("unroll") for (int q = 0; q < 2; ++q) {  // (8 tokens: 4 pieces of 32 v each, a register of 16 pairs a token)
    ushort16 a[4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
      const int x = 8 * q, yy = 16 * i;
      ushort16 r;
      __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32.8x16tn flat[%1,0x3F,0x3F,0x3F,%2,%3]\n" : "=rw"(r)
          : "rw"((ulong)op), "rw"(x), "rw"(yy));
      a[i] = r;
    }
    _Pragma("unroll") for (int t = 0; t < 8; ++t) {
      const int tt = b * 16 + q * 8 + t;
      if (tt < T) {
        // (a register holds a token's 32 consecutive v)
        float8 v;
        _Pragma("unroll") for (int i = 0; i < 4; ++i) {
          ((float*)&v)[2 * i] = convert_float(as_half(((const ushort*)&a[i])[2 * t])), ((float*)&v)[2 * i + 1] =
              convert_float(as_half(((const ushort*)&a[i])[2 * t + 1]));
        }
        const float8 zv = as_float8(intel_sub_group_block_read8((__global const uint*)z + (size_t)tt * NV * 128 + h
            * 128));
#ifdef GX_INT8
        float8 y = gx_gate_row(v, wv, zv, eps);
        gx_quant(&y, aq + (size_t)tt * NV * 128 + h * 128, tt & 15, &sc, &sum);
#ifdef Q2_AQ
        gx_quant(&y, aq + Q2_AQ + (size_t)tt * NV * 128 + h * 128, tt & 15, &sc2, &sum2);
#endif
#else
        intel_sub_group_block_write8((__global uint*)out + (size_t)tt * NV * 128 + h * 128,
                                     as_uint8(gx_gate_row(v, wv, zv, eps)));
#endif
      }
    }
  }
  }
#ifdef GX_INT8
  gx_quant_end(asc, absum, h, b, M, sc, sum);
#ifdef Q2_AQ
  gx_quant_end(asc + Q2_SC, absum + Q2_AB, h, b, M, sc2, sum2);
#endif
#endif
}

#ifdef GX_ROT
// gx_norm and the rotation of its rows (h8.cl h8r_act -DH8F; kernels/rot.cl in front) in one launch: the int8 rows
// h8_aq_ [M][NV 128] and a scale a token, the same bits as the two. A rotation block of 1,024 values is 8 heads of a
// token: a sub-group holds it, lane l the values 16 j + l (h8r_act: 4 values of each 64), so a head's sum needs no
// other sub-group, the rows leave as they lie and only the blocks' largest values meet in local memory. Each value
// goes through the ten stages in h8r_act's order (bits 0, 1, 6 .. 9, 2 .. 5 of its place): the same sums.
// grid (16 * NV / 8, M / 4), local (16 * NV / 8, 1): 4 tokens, a sub-group a block
#if HB != 1024 || NV % 8
#error "gx_norm_rot: rotation blocks of 1,024 values, 8 heads each"
#endif
inline void gx_rot_lanes(float* v, uint h) {
  const uint l = get_sub_group_local_id();
  _Pragma("unroll") for (int j = 0; j < 64; ++j) {
    const float o = intel_sub_group_shuffle_xor(v[j], h);
    v[j] = (l & h) ? (o - v[j]) : (v[j] + o);
  }
}
inline void gx_rot_regs(float* v, int h) {
  _Pragma("unroll") for (int j = 0; j < 64; ++j) if ((j & h) == 0) {
    const float a = v[j], c = v[j + h];
    v[j] = a + c, v[j + h] = a - c;
  }
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_norm_rot(__global const ushort* o, __global const float* z, __global const float* w,
    __global uchar* aqh, __global float* asch, int T, int tiles, float eps) {
  __local float red[4 * (NV / 8)];
  const int m = get_group_id(1) * 4, bk = get_sub_group_id(), lane = get_sub_group_local_id();
  const float8 wv = as_float8(intel_sub_group_block_read8((__global const uint*)w));
  // (two tokens a read: head i / 2, its values 64 (i % 2) + 16 c + lane of the read's token u: component 4 u + c)
  ushort8 a[16];
  _Pragma("unroll") for (int t = 0; t < 4; ++t) {
    if (t % 2 == 0 && m + t < T) {
      _Pragma("unroll") for (int i = 0; i < 16; ++i) {
        __global const ushort* op = o + ((size_t)(bk * 8 + i / 2) * tiles + m / 16) * TB;
        const int x = (m + t) % 16, yy = 32 * (i % 2);
        ushort8 r;
        __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32.2x32tn flat[%1,0x3F,0x3F,0x3F,%2,%3]\n" : "=rw"(r)
            : "rw"((ulong)op), "rw"(x), "rw"(yy));
        a[i] = r;
      }
    }
    __global uchar* row = aqh + ((size_t)(m + t) * NV + bk * 8) * 128;
    if (m + t >= T) {  // (past the chunk's end: zeros, whatever o and z hold there)
      _Pragma("unroll") for (int i = 0; i < 4; ++i) intel_sub_group_block_write_uc16(row + 256 * i, (uchar16)0);
      if (bk == 0 && lane == 0) asch[m + t] = 0.0f;
      continue;
    }
    float v[64];
    _Pragma("unroll") for (int h = 0; h < 8; ++h) {
      float8 y;
      _Pragma("unroll") for (int c = 0; c < 8; ++c)
        ((float*)&y)[c] = convert_float(as_half(((const ushort*)&a[2 * h + c / 4])[4 * (t % 2) + c % 4]));
      const float8 zv = as_float8(intel_sub_group_block_read8(
          (__global const uint*)z + ((size_t)(m + t) * NV + bk * 8 + h) * 128));
      y = gx_gate_row(y, wv, zv, eps);
      _Pragma("unroll") for (int c = 0; c < 8; ++c) v[8 * h + c] = rot_sign(((const float*)&y)[c],
          128 * h + 16 * c + lane);
    }
    gx_rot_lanes(v, 1), gx_rot_lanes(v, 2);
    gx_rot_regs(v, 4), gx_rot_regs(v, 8), gx_rot_regs(v, 16), gx_rot_regs(v, 32);
    gx_rot_lanes(v, 4), gx_rot_lanes(v, 8);
    gx_rot_regs(v, 1), gx_rot_regs(v, 2);
    float amax = sub_group_reduce_max(rot_amax(v));
    if (lane == 0) red[t * (NV / 8) + bk] = amax;
    barrier(CLK_LOCAL_MEM_FENCE);
    amax = 0.0f;
    _Pragma("unroll") for (int i = 0; i < NV / 8; ++i) amax = fmax(amax, red[t * (NV / 8) + i]);
    if (bk == 0 && lane == 0) asch[m + t] = rot_scale(amax);
    const float iv = amax > 0.0f ? 127.0f / amax : 0.0f;
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
      uchar16 k;
      _Pragma("unroll") for (int c = 0; c < 16; ++c)
        ((uchar*)&k)[c] = (uchar)clamp((int)rint(v[16 * i + c] * iv), -127, 127);
      intel_sub_group_block_write_uc16(row + 256 * i, k);
    }
  }
}
#endif
#endif
