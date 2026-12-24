// The accuracy classes (zero/gemm/accuracy.h): only the two test switches give a two-pass model one pass. Every model
// of the table against every combination of the switches, with the tile / GEMV routes and H8 at the passes they would
// run with; then the passes against the rule they replaced (q2_init, main 9751a120, copied below as it was): the same
// for every switch. No GPU needed.
//   ./build.sh test_accuracy && bin/test_accuracy   (ALL OK)
#include "../zero/gemm/accuracy.h"
#include <cstdio>

using namespace gemm;
static int fails = 0, cases = 0;
static void check(bool ok, const char* what, const char* model, const AccuracyEnv& e) {
  ++cases;
  if (ok) return;
  ++fails;
  printf("FAIL %s: %s (ARC_G4_ONE %d, ARC_G4_Q2MM %d, ARC_Q3_Q2 %d, ARC_NB_Q2 %d)\n", model, what, e.g4_one, e.g4_q2mm,
         e.q3_q2, e.nb_q2);
}

// Before: q2_init's q2mm_ (without Flash Next's own switch)
static bool two_before(const AccuracyModel& m, const AccuracyEnv& e) {
  const bool g4_one = m.gemma && ((m.gemma_ple && !(e.g4_q2mm > 0)) || e.g4_one > 0);
  const bool q3_one = e.q3_q2 == 0;
  return (m.gemma && !g4_one) || (m.qwen3 && !q3_one);
}

int main() {
  const struct { const char* name; AccuracyModel m; Accuracy need; bool h8; } models[] = {
      {"Gemma 4 12B / 26B / 31B", {true, false, false}, Accuracy::TwoPass, false},
      {"Gemma 4 E2B / E4B", {true, true, false}, Accuracy::OnePass, false},
      {"Qwen3 dense", {false, false, true}, Accuracy::TwoPass, false},
      {"Nanbeige4.3", {false, false, false, true}, Accuracy::OnePass, true},
      {"the other models", {false, false, false}, Accuracy::OnePass, true},
  };
  for (const auto& t : models)
    for (int one = -1; one <= 1; ++one)
      for (int q2 = -1; q2 <= 1; ++q2)
        for (int q3 = -1; q3 <= 1; ++q3)
        for (int nb = -1; nb <= 1; ++nb) {
          const AccuracyEnv e{one, q2, q3, nb};
          const bool nb_two = t.m.nanbeige && nb == 1;  // (ARC_NB_Q2=1: two passes, and H8 off with them)
          const Accuracy run = accuracy_run(t.m, e);
          const bool test = accuracy_test(t.m, e) != nullptr;
          const bool asked = t.need == Accuracy::TwoPass && (t.m.gemma ? one == 1 : q3 == 0);
          check(accuracy_of(t.m) == t.need, "its class", t.name, e);
          check(h8_model_ok(t.m) == t.h8, "H8", t.name, e);
          check(test == asked, "a test switch missed, or one seen that is not set", t.name, e);
          check(test ? run == Accuracy::OnePass : (int)run >= (int)t.need, "its passes", t.name, e);
          check((run == Accuracy::TwoPass) == (two_before(t.m, e) || nb_two), "differs from before", t.name, e);
          check(h8_run_ok(t.m, e) == (t.h8 && !nb_two), "H8 with these switches", t.name, e);
          const bool one_ok = t.need == Accuracy::OnePass;
          // (the class matmul1 holds the routes to: one pass under a test switch)
          check(accuracy_ok(t.m, run, false, (int)run), "its own tile or GEMV refused", t.name, e);
          check(accuracy_ok(t.m, t.need, false, 1) == one_ok, "a tile or GEMV run once", t.name, e);
          // (H8: never on Gemma 4 or Qwen3 dense, a test switch set or not)
          for (int passes = 1; passes <= 2; ++passes)
            check(accuracy_ok(t.m, run, true, passes) == (t.h8 && !nb_two), "an H8 route", t.name, e);
        }
  printf("test_accuracy: %d cases, %d failed\n%s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails != 0;
}
