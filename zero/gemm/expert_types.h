// The expert weight types that decode + GEMM (zero/gemm/strategies/expert.h moe_gemm) takes, as plain functions of the
// types and of ARC_MOE_GEMM_Q8's value (q8), so tests/test_expert_types.cpp checks them without a GPU.
#pragma once
#include "../../src/quants.h"

namespace gemm {
// The types ARC_MOE_GEMM_Q8=1 / 2 lets in: the GEMM's native Q8_0 form (QTYPE 8), which decode_w8 writes exactly for
// them (MXFP4: integers of -12 .. 12 times a power of two per 32). Not NVFP4 (folded per 32 there) nor the types
// with mins (Q4_1, Q5_1)
inline bool moe_q8_type(uint32_t t, int q8) {
  return q8 != 0 && (t == GGML_Q8_0 || t == GGML_Q4_0 || t == GGML_IQ4_NL || t == GGML_Q5_0 ||
                     t == GGML_MXFP4);
}
// One matrix (gate, up or down) in a one-pass model
inline bool moe_gemm_type(uint32_t t, int q8) {
  // (the per-tile GEMM has no min term)
  return is_w8_type(t) && (w8_variant(t) < 2 || moe_q8_type(t, q8));
}
// Gate and up in a two-pass model (Qwen4's precise mode): only the W8 layouts decode_w8 gives exactly. Never the types
// of moe_q8_type: their tile in two passes is not checked, so such a layer stays on moe_rg whole
inline bool moe_q2_gemm_types(uint32_t gate, uint32_t up) {
  return moe_gemm_type(gate, 0) && moe_gemm_type(up, 0) && !w8_requant(gate) && !w8_requant(up);
}
// The down projection in a two-pass model through decode + GEMM (ARC_MOE_Q2_DOWN, expert.h q2dn), the mode's bits:
// 1 the Q4_K / Q5_K down with its mins (gemm.cl 103, DP4a tiles); 2 the types without mins that decode_w8 gives
// exactly, as moe_q2_gemm_types' gate / up (IQ2_XS, IQ2_S and the other W8 types: the plain tile, XMX where it is
// on); 3 both. Returns 0 (stays on moe_rg), 1 (with its mins), 2 (without)
inline int moe_q2_down_form(uint32_t down, int mode) {
  if ((mode & 1) && (down == GGML_Q4_K || down == GGML_Q5_K)) return 1;
  if ((mode & 2) && moe_gemm_type(down, 0) && !w8_requant(down)) return 2;
  return 0;
}
// ARC_MOE_GEMM_Q8=1: a layer whose gate or up is Q8_0 goes through moe_rg at every chunk size
inline bool moe_q8_rg(uint32_t gate, uint32_t up, int q8) { return q8 == 1 && (gate == GGML_Q8_0 || up == GGML_Q8_0); }
}  // namespace gemm
