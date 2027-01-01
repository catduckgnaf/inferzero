// The catalogs, one per GPU kind (design 3.5; plan item 4): Phase 1's are today's routes as they stand, each with the
// kernels it can build on that kind. Today's code still decides between them (matmul1, layer_moe and the switches in
// zero/gemm/switches.h), unchanged; the catalog is the inventory the layer checks a route against and keeps each
// form's spill record in (branch 5), and the place Phase 2's per-kind strategies, parameters and measurements go.
// A route a kind cannot build (an XMX kernel on a GPU without XMX) has no entry there.
#pragma once
#include "gemm_op.h"

namespace gemm {

// (Phase 2's first part: each entry's selector, the product kinds and shape classes it serves (design 3.5's
//  "selector"). The planner's pick must find an entry of its route whose selector covers the product, or the layer
//  says so once (gemm_check_plan, zero/gemm/layer.h). The weight types and the restrictions come with the per-kind
//  strategies)
struct Entry {
  Route route;
  const char* kernels;  // the kernel files and kernels the route builds on this kind
  uint32_t ops;         // the product kinds it serves (OpKind bits, op_bit)
  uint32_t shapes;      // the shape classes it serves (Shape bits)
};
inline constexpr uint32_t op_bit(OpKind k) { return 1u << (int)k; }
struct Catalog {
  Kind kind;
  const Entry* entries;
  int n;
  bool has(Route r) const { return find(r) != nullptr; }
  // the entry of route r, or (with op / shape) the one of route r whose selector covers that product; null: none
  const Entry* find(Route r) const {
    for (int i = 0; i < n; ++i)
      if (entries[i].route == r) return &entries[i];
    return nullptr;
  }
  const Entry* find(Route r, OpKind op, Shape s) const {
    for (int i = 0; i < n; ++i)
      if (entries[i].route == r && (entries[i].ops & op_bit(op)) && (entries[i].shapes & s)) return &entries[i];
    return nullptr;
  }
};
constexpr uint32_t kDense = op_bit(OpKind::Dense), kGateUp = op_bit(OpKind::GateUp), kExperts = op_bit(OpKind::Experts),
                   kF32 = op_bit(OpKind::F32), kF16 = op_bit(OpKind::F16), kAttn = op_bit(OpKind::Attn);

// (the routes every kind has: the GEMVs, the DP4a forms, the experts' kernels without XMX, the CPU's and the f32 ones.
//  ExpertSmall / ExpertTile / ExpertCpu serve every shape class: layer_moe's own rules choose between them per chunk
//  (step 2 of the migration moves them into the planner). F32 and VitF16 likewise: one route over every row count.
//  The attention's routes without XMX too (2026-12-05, zero/gemm/attn_plan.h): attn_q8 and attn_ps for prompt chunks,
//  attn_fa for the float attention, the decode for up to 8 rows; the 16-lane XMX kinds add AttnQ8x,
//  AttnFx and AttnFxq)
#define GEMM_COMMON_ENTRIES                                                                                            \
  {Route::HostCpuGemv, "the CPU (zero/cpu/engine_hostcpu.h)", kDense, T1 | T2_8},                                      \
  {Route::Gemv, "decode.cl gemv, gemv_v", kDense, T1},                                                                 \
  {Route::GemvGu, "decode.cl gemv / gemv_v -DGU2", kGateUp, T1},                                                       \
  {Route::GemvMt, "decode.cl gemv_mt, gemv_mt_v", kDense, T2_8},                                                       \
  {Route::ExpertSmall, "decode_moe.cl moe_gateup_q, moe_down_q", kExperts, TAny},                                      \
  {Route::ExpertTile, "moe.cl moe_gateup, moe_down (GSQ experts)", kExperts, TAny},                                    \
  {Route::ExpertCpu, "the CPU (zero/cpu/engine_xcpu.h)", kExperts, TAny},                                              \
  {Route::F32, "decode.cl gemv_bf16; ops_flashnext.cl hc_gemm_f32; Inkling's ink_mm_f32", kF32, TAny},       \
  {Route::VitF16, "ops_vit.cl vit_gemm_f16; on XMX vit_x.cl vit_gemm_x", kF16, TAny},                                  \
  {Route::AttnQ8, "ops_attn.cl attn_q8 (DP4a; -DQSA with sparse masks)", kAttn, TChunk},                               \
  {Route::AttnPs, "ops_attn.cl attn_ps", kAttn, TChunk},                                                               \
  {Route::AttnFa, "ops_attn.cl attn_fa (-DFA_QSA: Qwen4 / Flash Next precise)", kAttn, TAny},                          \
  {Route::AttnDec, "ops_attn.cl attn_decode, attn_split, attn_dsplit, attn_combine (9-16 rows: Qwen4's KV8 ring)",    \
   kAttn, T1 | T2_8 | T9_255},                                                                                         \
  {Route::VitAttn, "ops_vit.cl vit_attn_rows; on XMX vit_x.cl vit_attn_x", kAttn, TAny}

// ---- Xe-LP: Iris Xe / UHD (no XMX, no 256-register mode)
inline const Entry kXeLP[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm.cl QTYPE 110 / 111 (DP4a)", kDense, TChunk},
    {Route::Tile, "gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (DP4a)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES", kExperts, TAny},
};
// ---- Xe-LPG: Meteor Lake, Arrow Lake-S / U without XMX (the laptop's 125H)
inline const Entry kXeLPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm.cl QTYPE 110 / 111 (DP4a)", kDense, TChunk},
    {Route::Tile, "gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (DP4a)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES", kExperts, TAny},
};
// ---- Xe-LPG+: Arrow Lake-H's Arc 140T (8-lane XMX)
inline const Entry kXeLPGPlus[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw8.cl; gemm.cl QTYPE 110 / 111", kDense, TChunk},
    {Route::XwGu, "gemm_xw8.cl -DXW_GU", kGateUp, TChunk},
    {Route::X16, "gemm_x16.cl", kDense, TChunk},
    {Route::Tile, "gemm_w8x.cl; gemm_x8.cl gemm_x8; gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm_x8.cl / gemm.cl -DMOE_TILES", kExperts, TAny},
};
// ---- Xe2-LPG: Lunar Lake's Arc 140V (16-lane XMX)
inline const Entry kXe2LPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111", kDense, TChunk},
    {Route::XwGu, "gemm_xw.cl -DXW_GU", kGateUp, TChunk},
    {Route::X16, "gemm_x16.cl", kDense, TChunk},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES", kExperts, TAny},
    {Route::AttnQ8x, "attn_x.cl + ops_attn.cl attn_q8 -DATTN_XMX", kAttn, TChunk},
    {Route::AttnFx, "attn_fx.cl attn_fx", kAttn, TChunk},
    {Route::AttnFxq, "attn_fxq.cl attn_fxq", kAttn, TChunk},
};
// ---- Xe3-LPG: Panther Lake's Arc B390 (16-lane XMX)
inline const Entry kXe3LPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111", kDense, TChunk},
    {Route::XwGu, "gemm_xw.cl -DXW_GU", kGateUp, TChunk},
    {Route::X16, "gemm_x16.cl", kDense, TChunk},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES", kExperts, TAny},
    {Route::AttnQ8x, "attn_x.cl + ops_attn.cl attn_q8 -DATTN_XMX", kAttn, TChunk},
    {Route::AttnFx, "attn_fx.cl attn_fx", kAttn, TChunk},
    {Route::AttnFxq, "attn_fxq.cl attn_fxq", kAttn, TChunk},
};
// ---- Xe-HPG: Alchemist (8-lane XMX)
inline const Entry kXeHPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw8.cl; gemm.cl QTYPE 110 / 111", kDense, TChunk},
    {Route::XwGu, "gemm_xw8.cl -DXW_GU", kGateUp, TChunk},
    {Route::X16, "gemm_x16.cl", kDense, TChunk},
    {Route::Tile, "gemm_w8x.cl; gemm_x8.cl gemm_x8; gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm_x8.cl / gemm.cl -DMOE_TILES", kExperts, TAny},
};
// ---- Xe2-HPG: Battlemage (16-lane XMX)
inline const Entry kXe2HPG[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111", kDense, TChunk},
    {Route::XwGu, "gemm_xw.cl -DXW_GU", kGateUp, TChunk},
    {Route::X16, "gemm_x16.cl", kDense, TChunk},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES", kExperts, TAny},
    {Route::AttnQ8x, "attn_x.cl + ops_attn.cl attn_q8 -DATTN_XMX", kAttn, TChunk},
    {Route::AttnFx, "attn_fx.cl attn_fx", kAttn, TChunk},
    {Route::AttnFxq, "attn_fxq.cl attn_fxq", kAttn, TChunk},
};
// ---- Xe-HPC: Data Center GPU Max (16-lane XMX; presets only, zero/gemm/switches.h xehpc_on)
inline const Entry kXeHPC[] = {
    GEMM_COMMON_ENTRIES,
    {Route::H8, "gemm_xw.cl; gemm.cl QTYPE 110 / 111", kDense, TChunk},
    {Route::XwGu, "gemm_xw.cl -DXW_GU", kGateUp, TChunk},
    {Route::X16, "gemm_x16.cl", kDense, TChunk},
    {Route::Tile, "gemm.cl gemm -DXMX; gemm.cl gemm (DP4a)", kDense, TChunk},
    {Route::ExpertRg, "moe.cl moe_rg (+ RG_XMX)", kExperts, TAny},
    {Route::ExpertGemm, "decode.cl decode_w8_*; gemm.cl gemm -DMOE_TILES", kExperts, TAny},
    {Route::AttnQ8x, "attn_x.cl + ops_attn.cl attn_q8 -DATTN_XMX", kAttn, TChunk},
    {Route::AttnFx, "attn_fx.cl attn_fx", kAttn, TChunk},
    {Route::AttnFxq, "attn_fxq.cl attn_fxq", kAttn, TChunk},
};
#undef GEMM_COMMON_ENTRIES

template <size_t N>
constexpr Catalog make_catalog(Kind k, const Entry (&e)[N]) { return Catalog{k, e, (int)N}; }
inline const Catalog& catalog(Kind k) {
  static const Catalog c[(int)Kind::Count] = {
      make_catalog(Kind::XeLP, kXeLP),       make_catalog(Kind::XeLPG, kXeLPG),   make_catalog(Kind::XeLPGPlus, kXeLPGPlus),
      make_catalog(Kind::Xe2LPG, kXe2LPG),   make_catalog(Kind::Xe3LPG, kXe3LPG), make_catalog(Kind::XeHPG, kXeHPG),
      make_catalog(Kind::Xe2HPG, kXe2HPG),   make_catalog(Kind::XeHPC, kXeHPC)};
  return c[(int)k < 0 || (int)k >= (int)Kind::Count ? 0 : (int)k];
}

}  // namespace gemm
