// The shared GEMM layer, Phase 1 (docs/design-shared-gemm.md 3.1, step 1; docs/plan-2026-11-30.md item 4): the
// description of one product (GemmOp), the routes today's code has (Route), the GPU kinds (Kind) and the catalogs that
// list each kind's routes (zero/gemm/catalog.h). Plain types, outside the Engine class; the layer itself, the calls
// the model files make, is a part of the Engine class (zero/gemm/layer.h).
// Phase 1 wraps today's kernels and choices unchanged: a GemmOp is run by the same functions the model files called
// before (matmul, gemv_gu, xw_gu_matmul, ...), so every result is bit for bit as before, with ARC_GEMM_SHARED on or off.
// The planner that chooses a route from the catalog comes with Phase 2.
#pragma once
#include "../clrt.h"  // (cl_mem)
#include "kind.h"     // (Kind, kind_name, kind_of)
#include "kind_defaults.h"  // (the per-kind entries: GpuDefaults, defaults_for)
#include "attn_plan.h"      // (the attention strategy's plan: AttnPlan, plan_attention)
#include "float_attn.h"     // (the float attention's forms: FloatAttn, plan_float_attn)
#include "float_attn_sets.h"  // (... over two key sets: FloatAttn, plan_float_attn_sets)
#include "moe_plan.h"       // (the one-token MoE layer's keys: MoePlan, plan_moe)
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <source_location>

struct GpuWeight;

namespace gemm {

// What a product is (design 3.1's helpers): a dense layer's matrix, a stacked or fused gate and up, one MoE part, or
// one of the f32 / bf16 products, or an encoder's f16 GEMM; an attention (the attention strategy, zero/gemm/attn_plan.h)
enum class OpKind : int { Dense, GateUp, Experts, F32, F16, Attn };

// Today's routes, each a branch of today's code (design 3.3's strategies before they are merged; docs/routes.md has
// every kernel's row). Recorded per launch while the layer runs a product, so the catalog's spill record (branch 5)
// and ARC_GEMM_PLAN name the route as well as the kernel
enum class Route : int {
  None,
  HostCpuGemv,  // matmul1: a matrix in host memory computed by the CPU (ARC_HOST_CPU, zero/cpu/engine_hostcpu.h)
  Gemv,         // matmul1, T = 1: decode.cl gemv / gemv_v (+ SPLITK, Q2F, host pieces)
  GemvGu,       // gemv_gu: gate and up in one gemv launch (ARC_GEMV_GU)
  GemvMt,       // matmul1, T 2-8: gemv_mt / gemv_mt_v
  H8,           // h8_matmul: the H8R GEMM (gemm_xw / gemm_xw8, or gemm.cl QTYPE 110 / 111)
  XwGu,         // xw_gu_matmul / xw_gu_matmul8: gate + up + SwiGLU in one wide-tile launch
  X16,          // x16_matmul: the f16 XMX GEMM (gemm_x16.cl, ARC_X16)
  Tile,         // matmul1, T > 8: gemm_kernel (gemm.cl DP4a or -DXMX, gemm_x8.cl on 8-lane XMX) on the W8 form
  ExpertSmall,  // layer_moe: the per-tile expert kernels (decode_moe.cl moe_gateup_q / moe_down_q)
  ExpertRg,     // moe_rg: the expert GEMM decoding the raw rows itself (+ RG_XMX, zero/gemm/strategies/expert_x.h)
  ExpertGemm,   // moe_gemm: decode_w8 then gemm.cl -DMOE_TILES (gemm_x8.cl on 8-lane XMX)
  ExpertTile,   // layer_moe, GSQ experts (not moe_std): moe.cl moe_gateup / moe_down over the tiles
  ExpertCpu,    // xcpu_run: expert-cache misses computed by the CPU (ARC_XCPU)
  F32,          // gemv_bf16 / hc_gemm_f32 / ink_mm_f32
  VitF16,       // the vision / audio encoders on f16 rows: ops_vit.cl vit_gemm_f16, vit_x.cl vit_gemm_x (XMX)
  // (the attention routes, gemm::AttnRoute's: zero/gemm/attn_plan.h, the Qwen models' attention)
  AttnQ8,       // attn_q8 (ops_attn.cl, DP4a; with Flash Next / Qwen4's sparse masks -DQSA)
  AttnQ8x,      // attn_q8 with attn_x.cl in front: its int8 dot products as DPAS (16-lane XMX)
  AttnPs,       // attn_ps: the head dims split over sub-groups
  AttnFx,       // attn_fx (attn_fx.cl): flash attention on XMX (16-lane XMX)
  AttnFxq,      // attn_fxq (attn_fxq.cl): attn_fx with the sparse masks of Qwen4 / Flash Next's fast mode (opt-in)
  AttnFa,       // attn_fa: the float attention (Qwen4 / Flash Next precise, -DFA_QSA)
  AttnDec,      // up to 8 rows: attn_decode / attn_split / attn_dsplit + attn_combine
  VitAttn,      // the vision / audio encoders' attention: ops_vit.cl vit_attn_rows, vit_x.cl vit_attn_x (XMX)
  Count
};
inline const char* route_name(Route r) {
  switch (r) {
    case Route::None: return "-";
    case Route::HostCpuGemv: return "host_cpu_gemv";
    case Route::Gemv: return "gemv";
    case Route::GemvGu: return "gemv_gu";
    case Route::GemvMt: return "gemv_mt";
    case Route::H8: return "h8";
    case Route::XwGu: return "xw_gu";
    case Route::X16: return "x16";
    case Route::Tile: return "tile";
    case Route::ExpertSmall: return "expert_small";
    case Route::ExpertRg: return "expert_rg";
    case Route::ExpertGemm: return "expert_gemm";
    case Route::ExpertTile: return "expert_tile";
    case Route::ExpertCpu: return "expert_cpu";
    case Route::F32: return "f32";
    case Route::VitF16: return "vit_f16";
    case Route::AttnQ8: return "attn_q8";
    case Route::AttnQ8x: return "attn_q8x";
    case Route::AttnPs: return "attn_ps";
    case Route::AttnFx: return "attn_fx";
    case Route::AttnFxq: return "attn_fxq";
    case Route::AttnFa: return "attn_fa";
    case Route::AttnDec: return "attn_dec";
    case Route::VitAttn: return "vit_attn";
    default: return "?";
  }
}

// The shape classes (design 3.5): the rows a product runs over, one bit each, so a catalog entry lists the classes it
// serves. One token; 2-8 rows (drafts' verification, batched slots); a short prompt chunk; a long one
enum Shape : uint32_t { T1 = 1, T2_8 = 2, T9_255 = 4, T256 = 8, TChunk = T9_255 | T256, TAny = 15 };
inline Shape shape_of(int T) { return T <= 1 ? T1 : T <= 8 ? T2_8 : T < 256 ? T9_255 : T256; }
inline const char* shape_name(Shape s) {
  switch (s) {
    case T1: return "1";
    case T2_8: return "2-8";
    case T9_255: return "9-255";
    case T256: return ">=256";
    default: return "?";
  }
}

// The route's parameters (design 3.5; Phase 2's second part): what its kernel is built with and launched over, chosen
// by the planner (Engine::plan_dense, zero/gemm/layer.h) with today's rules, so the route function only reads them.
// One token's GEMV (gemv / gemv_v). Its kernel and values are kept on the weight at their first use, as before
struct GemvParams {
  bool vk = false;      // gemv_v (the codebook and super-block types), else gemv
  int rows = 1;         // rows per sub-group: the plain form's (gemv1_rows) ...
  int srows = 1;        // ... and with split-K (ARC_GEMV_SPLITK), the launch's own
  int split = 1;        // sub-groups sharing a row group (1: no split-K)
  bool fused = false;   // the two-pass form (-DQ2F: both passes over one read of the weights)
  bool grf256 = false;  // the large register file (ARC_GEMV_GRF=256)
  int pf = 0;           // the reads ahead: 0 none, 1 -DGEMV_DB, 2 -DGEMV_PF, 3 -DGEMV_DEEP (gemv_pf_kind)
  bool head = false;    // the output head: its softcap and argmax in the epilogue (-DSOFTCAP, -DHEAD_AMAX), no split-K
  bool ink_conv = false;  // Inkling 2's attention output: ink_conv1 and its add in the epilogue (-DINK_CONV)
  bool mroute = false;    // the stacked router: the token's experts chosen in the epilogue (-DMROUTE, moe.cl)
  bool gdn_conv = false;  // a DeltaNet layer's stacked qkvz: gdn_conv and its state update in the epilogue (-DGDN_CONV)
  bool pair64 = false;    // Q4_K / Q5_K: 64 values a lane, four superblocks a step (-DGEMV_PAIR64, plan_pair64)
};
// 2-8 rows' GEMV (gemv_mt / gemv_mt_v)
struct GemvMtParams {
  bool vk = false;      // gemv_mt_v, else gemv_mt
  int rows = 1;         // rows per sub-group
  int tb = 0;           // the rows the kernel is built for (twice the tokens in the two-pass form)
  bool fused = false;   // the two-pass form (-DQ2F, the residuals as TB further rows)
  bool grf256 = false;  // the large register file (gemv_mt_grf256)
  bool head = false;    // the output head: its softcap in the epilogue (-DSOFTCAP)
  bool pair64 = false;  // one token's step of 64 values a lane for each row (-DMT_PAIR64), where one token has it
  bool stack = false;   // ARC_MT_STACK / GpuDefaults::mt_stack: stacked T=2..8 projections in one launch (-DMT_SPLIT)
};
// (ARC_MT_STACK=1, 2026-12-18, opt-in, off by default: a 2-8 row pass's stacked projections in one gemv_mt launch,
//  decode.cl -DMT_SPLIT. MtSplitScope (zero/gemm/strategies/gemv.h) arms it around one linear call and mm_gemv_mt
//  reads it; rows [n1, s1) are not stored, [s1, s2) write C1 (ldc1) and [s2, N) C2 (ldc2), [0, n1) C as before)
struct MtSplit {
  cl_mem C1 = nullptr;
  int ldc1 = 0;
  cl_mem C2 = nullptr;
  int ldc2 = 0;
  int n1 = 0, s1 = 0, s2 = 0;
  bool used = false;  // set by mm_gemv_mt; MtSplitScope throws if the linear call bypassed mm_gemv_mt
};
// a prompt chunk's GEMM on the W8 form (gemm.cl, gemm_x8.cl)
struct TileParams {
  int form = -1;   // -1 the GPU's default (DP4a, or XMX where on); the 140T preset: 1 XMX 32-token, 0 DP4a 16-token;
                   // 2 the wide 8-lane XMX tile (gemm_w8x.cl, strategies/w8_wide.h)
  int tm = 16;     // tokens a tile
  int cg = 1;      // 16-column groups a work-group (ARC_GEMM_CG); form 2: a sub-group
  int splits = 1;  // split-K pieces (ARC_GEMM_SPLIT: ~17 superblocks a piece over K > 8192)
  int wgy = 1;     // token tiles a work-group (up to ARC_GEMM_WGY)
  int rgroup = 4;  // token rows swept together per weight slice (ARC_GEMM_RG)
  bool g128 = false;  // the default form built at 128 registers (hc_down: ARC_HC_DOWN_GRF, Engine::hc_down_grf128)
};

// (a tile's kernel and its grid for one product: Engine::tile_launch, zero/gemm/strategies/tile.h)
struct TileLaunch {
  cl_kernel k = nullptr;
  size_t gws[2] = {}, lws[2] = {};
};

// The f32 / BF16 strategy's product (design 3.3 `f32_small`; zero/gemm/strategies/f32.h): C[rows][ldc] = the f32 input
// rows times the exact rows w [N][K] (f32 or BF16), f32 sums. Its two forms: gemv_bf16 (each weight row read once for
// every row of the chunk; 1 x 1 rows and tokens a sub-group up to 8 rows, 4 x 4 beyond) and hc_gemm_f32's tiles of 16
// rows (which also take silu(in / hc_n) of the first hc_lr inputs, lo_in). Each caller says from how many rows the
// tiles take over (tiles_from), as today's code decided it per product: the HC mixers always (0), the PLE block from 9
// rows, the router and DeltaNet's alpha / beta never
struct F32In {
  cl_mem in = nullptr;   // the f32 input rows
  int ld_in = 0, K = 0;  // their stride and length (gemv_bf16: ld_in == K)
  int lo_in = 0;         // hc_gemm_f32: the input's first hc_lr columns as silu(in / hc_n)
  cl_mem w = nullptr;    // the rows
  int wtype = 0;         // their GGML type: F32 or BF16 (hc_gemm_f32: another type is its default form)
  int N = 0;             // the rows of w
  cl_mem C = nullptr;    // the output and its row stride
  int ldc = 0;
  int T = 0, Mp = 0;     // the chunk's rows and its padded rows (the tiles run over Mp)
  int tiles_from = 0;    // hc_gemm_f32's tiles from this many rows (0: always; a large value: never)
};
struct F32Params {
  int form = 0;        // 0 gemv_bf16, 1 hc_gemm_f32, 2 gemm_f32_x (XMX)
  int rt = 1, tt = 1;  // gemv_bf16: rows and tokens a sub-group (-DRT, -DTT)
  bool swap = false;   // gemv_bf16: token on global id 0, row on global id 1 (-DGEMV_SWAP, ARC_F32_SWAP)
  int rows = 16;       // hc_gemm_f32: rows a work-group (-DHCF_ROWS, ARC_HCF_ROWS)
  int nb = 1;          // hc_gemm_f32: output columns a work-item (-DHCF_NB, ARC_HCF_NB)
  int lanes = 16;      // gemm_f32_x: DPAS lanes (-DLN) and tokens a sub-group (-DTM)
  int tm = 32;
};

// The f16 strategy's product (design 3.3 `f16_encoder`; zero/gemm/strategies/f16.h), the vision and audio encoders':
// C[m][c_off + n] (+)= A[m][0..K) . w[n] for the n valid of M padded rows, f32 in and out, the file's f16 weights
struct F16In {
  cl_mem A = nullptr;  // the f32 input rows and their stride
  int lda = 0;
  cl_mem w = nullptr;  // the f16 rows [N][K]
  int K = 0, N = 0;
  cl_mem C = nullptr;  // the output, its row stride and the first column written
  int ldc = 0, c_off = 0;
  bool acc = false;    // added to C
  int M = 0, n = 0;    // the padded rows (a multiple of 16) and the valid ones
  bool kind_xmx = false;  // an encoder the GPU kind's default for the XMX form was measured with (KindEntry::vit_xmx)
};
struct F16Params {
  int lanes = 0;        // 0 vit_gemm_f16; 16 / 8 vit_gemm_x with sub-groups of that many lanes
  int rows = 16;        // rows a sub-group
  int wgy = 8;          // row tiles a work-group, halved until it divides theirs
};

// The encoders' attention (zero/gemm/strategies/vit_attn.h): out[m][h * hd + d] over n rows that all see each other
struct VitAttnIn {
  // f16 [nh][Mp][hd], q scaled; 64 bytes of room past the last row. The XMX form rewrites rows 0 .. n - 1 of k and v
  cl_mem q = nullptr, k = nullptr, v = nullptr;
  cl_mem out = nullptr;                          // f32
  int n = 0, Mp = 0, nh = 0, hd = 64;            // the valid and the padded rows, the heads and their dims
  int keys = 4;                                  // vit_attn_rows's keys a softmax step: 4 or 8
  bool kind_xmx = false;                         // as F16In's, for KindEntry::vit_attn_xmx
};
struct VitAttnParams {
  int lanes = 0;  // 0 vit_attn_rows; 16 / 8 vit_attn_x with sub-groups of that many lanes
  int grf = 256;  // its registers
};

// A MoE layer's experts over one chunk (design-qwen4 item 3, ExpertTiles; zero/gemm/strategies/expert.h): the
// routes of gate / up and of the down projection, and what their kernels are built with and launched over. Planned
// once a layer by plan_experts with today's rules (layer_moe's before), so the route functions only read them
struct ExpertParams {
  int tm = 16;               // slots a tile (-DTM): 1 one token, 2 / 4 / 8 for 2-8 rows, 16 prompt chunks
  int n = 0;                 // the slots: tokens x experts used
  size_t max_tiles = 0;      // the tiles launched for (their count is known on the GPU only: extra work-groups exit)
  bool q2f = false;          // two passes fused per tile (-DQ2F)
  bool q2g = false;          // two passes through moe_rg
  Route gu = Route::None;    // gate / up's route
  Route dn = Route::None;    // the down projection's
  bool use_rg = false;       // gate / up on moe_rg
  bool use_gemm = false;     // gate / up and down through decode + GEMM (the standard experts' form)
  bool use_gemm_gu = false;  // gate / up through decode + GEMM (that, Inkling's, or the padded experts' gate / up)
  bool rg_down = false;      // the down projection on moe_rg
  bool ink_g = false;        // Inkling's gate / up through decode + GEMM (ARC_INK_MOE_GEMM) ...
  bool ink_dn = false;       // ... and its down projection
  bool down_tile = false;    // Inkling's prompt down projection per tile (ARC_INK_DOWN_TILE)
  bool q2gemm = false;       // a two-pass model's chunk through decode + GEMM, both passes on one decode (ARC_MOE_Q2_GEMM)
  bool q2dn = false;         // ... and its down projection (ARC_MOE_Q2_DOWN): Q4_K / Q5_K with their mins (gemm.cl 103)
  bool q2dn_mins = false;    //     where q2dn_mins, else (=2) a type without mins on the plain tile
  bool rgx = false;          // the layer's moe_rg on XMX (ARC_MOE_RG_XMX), where decode + GEMM ran
  int gu_rows = 1;           // the per-tile kernels' rows a sub-group: gate / up (ARC_MOE_GR_GU) ...
  int dn_rows = 4;           // ... and down at this chunk's rows (ARC_MOE_GR_DN one token, _DN_S 2-8 rows, 1 prompts)
  int gu_rl = 1;             // one token: groups of those rows a sub-group takes in turn, gate / up (ARC_MOE_RL_GU) ...
  int dn_rl = 1;             // ... and down (ARC_MOE_RL_DN); the grid that many times smaller (-DGU_RL / -DDN_RL)
  // (a launch over fewer experts than the token's NU, the expert cache's split (ARC_XSPLIT: hits, then misses; or the
  //  hits alone with ARC_XCPU): gu_rows / gu_rl / dn_rl / dn_rows without the kind's moe_hc_* rows, which measure
  //  faster only over a whole layer's experts. Switches set by hand win as above; bit for bit either way)
  int gu_rows_part = 1, gu_rl_part = 1, dn_rl_part = 1, dn_rows_part = 4;
  bool dn_qin = false;       // one token: the down kernel quantizes h itself, no moe_quant launch (ARC_MOE_DN_QIN)
  bool asct = false;         // the activation scales transposed first (prompt tiles, ARC_MOE_ASCT)
  bool t1_ahead = false;     // one token: gate / up's loop unrolled, Q4_K / Q5_K on vblock (ARC_MOE_T1_AHEAD)
  bool t1_ahead_dn = false;  // one token: the down's Q4_K / Q5_K on vblock (ARC_MOE_T1_AHEAD)
  int rows_ahead = 0;        // 2-4 rows, one pass: a loop by the slots a tile holds (ARC_MOE_ROWS_AHEAD)
  bool gu2 = false;          // gate then up in passes over K (-DGU_TWO, ARC_MOE_GU2) ...
  int gu_mc = 0;             // ... with this many slots a pass (-DGU_MC, ARC_MOE_GU_MC; 0 the kernel's 4)
  bool gu_grf256 = false;    // the per-tile kernels' register file: gate / up ...
  bool dn_grf256 = false;    // ... and down (ARC_MOE_GRF=256, or the fused two passes)
  bool nv_fold = false;      // NVFP4's two scales folded per 32 (ARC_NVFP4_FOLD)
  int rg_ny = 0;             // moe_rg's tile work-groups (ARC_MOE_RG_NY; 0: max_tiles)
  int rg_tm = 16;            // moe_rg's XMX form: slots a tile, 16 / 32 / 64 (ARC_MOE_RG_TM; moe_scan -DTM2) ...
  size_t rg_max_tiles = 0;   // ... and its tiles launched for
  bool rg_imul = false;      // moe_rg -DRG_IMUL (ARC_RG_IMUL)
  int cg = 1;                // moe_gemm: 16-column groups a work-group (ARC_MOE_CG) ...
  int wy = 1;                // ... and tile rows a work-group (ARC_MOE_WY)
  // moe_gemm's tiles decode their weights themselves, no decode_w8 (gemm.cl -DW8_INLINE, ARC_MOE_W8_INLINE), with
  // that many sub-groups a work-group (ARC_MOE_W8I_WY), where moe_gemm_w8i_ok takes the matrix
  bool w8_inline = false;
  int w8i_wy = 8;
  // ... the down projection's sub-groups (w8i_wy for gate / up), and whether the slab route asked for it (ARC_MOE_PLAN
  // slab: 256 registers, its first launch per form checked against decode_w8 + the tile)
  int w8i_wy_dn = 8;
  bool slab = false;
  // ... into registers, a superblock at a time for w8i_nt tiles (gemm.cl -DW8I_REG, ARC_MOE_XUNPACK, _NT)
  bool w8i_reg = false;
  bool w8_inline_own = false;  // (the decoding tile asked for by itself, ARC_MOE_W8_INLINE or the kind: not by w8i_reg)
  int w8i_nt = 4;
  // moe_gemm's matrices with one scale a column and a token (moe_one.cl, ARC_MOE_ONE; expert.h moe_one)
  bool one = false;
  // moe_gemm's tile reading decode_w8's words once for xgroup tiles (gemm.cl -DW8I_LOAD, ARC_MOE_XGROUP); 0 off
  int xgroup = 0;
};

// The planner's pick for one product (design 3.5): the route, the shape class it was chosen for, why, and the route's
// parameters (the one of gemv / gemv_mt / tile / f32 / ex its route reads). Phase 2 starts with the pick and the values
// today's code makes, so the results stay bit for bit
struct Plan {
  Route route = Route::None;
  Shape shape = T1;
  const char* why = "";
  GemvParams gemv;
  GemvMtParams mt;
  TileParams tile;
  F32Params f32;
  F16Params f16;
  VitAttnParams vit_attn;
  ExpertParams ex;
};

// The activation bytes of one planned product (design 3.8's activation-bytes budget): the int8 activations with their
// per-32 scales it reads (K + K / 32 * 4 bytes a row) and the f32 output it writes (N * 4 a row, read too when it adds:
// acc), as --prof's gemv_bytes / gemm_bytes count them, without the weights. The rows are the route's: the one-token
// GEMV one (two in the two-pass form), 2-8 rows T (2T two-pass), the tile and H8 the padded Mp. A tile split over K
// adds into its output once a later piece: each piece after the first reads and writes it again. H8 is counted as the
// tile without split (its rotated int8 activations are as many bytes). The CPU's share (HostCpuGemv) as the GEMV
inline uint64_t act_bytes(const Plan& p, uint64_t K, uint64_t N, uint64_t T, uint64_t Mp, int acc) {
  uint64_t rows = Mp, outs = acc ? 2 : 1;
  switch (p.route) {
    case Route::HostCpuGemv: rows = T; break;
    case Route::Gemv: rows = p.gemv.fused ? 2 : 1; break;
    case Route::GemvMt: rows = p.mt.fused ? 2 * T : T; break;
    case Route::Tile: outs += 2ull * (uint64_t)(p.tile.splits > 1 ? p.tile.splits - 1 : 0); break;
    default: break;
  }
  return rows * (K + K / 32 * 4) + rows * N * 4 * outs;
}
// (the f32 strategy's: f32 input rows, K * 4 bytes each, and f32 outputs; gemv_bf16 over the chunk's T rows,
//  hc_gemm_f32's tiles over the padded Mp)
inline uint64_t act_bytes_f32(const Plan& p, uint64_t K, uint64_t N, uint64_t T, uint64_t Mp) {
  const uint64_t rows = p.f32.form == 1 ? Mp : T;
  return rows * K * 4 + rows * N * 4;
}
// (ARC_LAUNCH_STATS=1: the planned products' activation bytes so far, all engines; runz prints them a token and a
//  prompt chunk, tests/launch_budget.txt keeps a row's)
inline std::atomic<uint64_t> act_bytes_n{0};

// One product (design 3.1). Phase 1 carries what today's calls take; the fields Phase 2's planner needs (batching,
// epilogue kinds, exactness) are added as the routes move
struct GemmOp {
  OpKind op = OpKind::Dense;
  const char* name = "";         // the profile's row (gemm_q, gemm_gate, ...)
  const GpuWeight* w = nullptr;  // the weight (GateUp: the gate)
  const GpuWeight* w2 = nullptr; // GateUp: the up
  int Mp = 0;                    // the padded rows (tokens)
  cl_mem C = nullptr;            // the output
  int ldc = 0, c_off = 0;        // its row stride and first column
  int acc = 0;                   // 0 store, 1 add, 2 SwiGLU (today's matmul acc)
  bool act32 = false;            // per-32 activation scales
  bool fused = false;            // GateUp: the prompt form (gate's output and SwiGLU in up's epilogue)
  Route route = Route::None;     // Experts / F32 / F16: the branch of today's code that runs (gemm_run notes it)
  void (*body)(void*) = nullptr; // Experts / F32 / F16: today's code for the product, unchanged (Phase 1)
  void* ctx = nullptr;           // its captures
  const F32In* f32 = nullptr;    // F32 on the f32 strategy (no body): its operands
  const F16In* f16 = nullptr;    // F16 (the f16 strategy): its operands
  const Plan* plan = nullptr;    // Experts: the layer's plan (plan_experts), for the check mode's line
  const std::source_location* from = nullptr;  // the model file's line (ARC_GEMM_PLAN)
};

}  // namespace gemm
