// The expert types decode + GEMM takes (zero/gemm/expert_types.h): the switch off as before it existed, what it adds,
// and two-pass models left as they were whatever its value; the two-pass down's forms (ARC_MOE_Q2_DOWN). No GPU needed.
//   .\build.ps1 tests\test_expert_types.cpp; .\bin\test_expert_types.exe   (ALL OK)
#include "../zero/gemm/expert_types.h"
#include <cstdio>

static int fails = 0, cases = 0;
static void check(const char* what, bool ok, uint32_t a, uint32_t b, int q8) {
  ++cases;
  if (!ok) printf("FAIL %s: %s / %s, ARC_MOE_GEMM_Q8=%d\n", what, ggml_type_name(a), ggml_type_name(b), q8), ++fails;
}
// (the rule before ARC_MOE_GEMM_Q8, release 2026.12.18.01)
static bool before(uint32_t t) { return is_w8_type(t) && t != GGML_Q8_0 && t != GGML_Q4_0 && w8_variant(t) < 2; }

int main() {
  const uint32_t added[] = {GGML_Q8_0, GGML_Q4_0, GGML_IQ4_NL, GGML_Q5_0, GGML_MXFP4};
  for (uint32_t t = 0; t < 64; ++t)
    for (int q8 : {0, 1, 2}) {
      bool is_added = false;
      for (uint32_t a : added) is_added |= t == a;
      check("one pass", gemm::moe_gemm_type(t, q8) == (before(t) || (q8 != 0 && is_added)), t, t, q8);
      // (the two-pass down, ARC_MOE_Q2_DOWN's bits: 0 none; 1 Q4_K / Q5_K only, as before =2; 2 the two-pass gate / up
      //  rule's types only, never an added one; 3 both)
      const bool kq = t == GGML_Q4_K || t == GGML_Q5_K;
      const bool plain = before(t) && !w8_requant(t);
      check("down, mode 0", gemm::moe_q2_down_form(t, 0) == 0, t, t, q8);
      check("down, mode 1", gemm::moe_q2_down_form(t, 1) == (kq ? 1 : 0), t, t, q8);
      check("down, mode 2", gemm::moe_q2_down_form(t, 2) == (plain && !kq ? 2 : 0), t, t, q8);
      check("down, mode 3", gemm::moe_q2_down_form(t, 3) == (kq ? 1 : plain ? 2 : 0), t, t, q8);
      check("down, mode 3, an added type", !(gemm::moe_q2_down_form(t, 3) == 2 && gemm::moe_q8_type(t, q8)), t, t, q8);
      for (uint32_t u = 0; u < 64; ++u) {
        // (two passes: the older rule whatever the switch, so a type it adds never gets there, in gate or up)
        const bool two = gemm::moe_q2_gemm_types(t, u);
        check("two passes", two == (before(t) && before(u) && !w8_requant(t) && !w8_requant(u)), t, u, q8);
        check("two passes, an added type", !(two && (gemm::moe_q8_type(t, q8) || gemm::moe_q8_type(u, q8))), t, u, q8);
        check("Q8_0 on moe_rg", gemm::moe_q8_rg(t, u, q8) == (q8 == 1 && (t == GGML_Q8_0 || u == GGML_Q8_0)), t, u, q8);
      }
    }
  printf("%d cases, %d failed\n", cases, fails);
  if (fails == 0) printf("ALL OK\n");
  return fails ? 1 : 0;
}
