// How precise a model's int8 activations must be (docs/design-shared-gemm.md, "Accuracy classes"): one int8 rounding is
// too coarse for some models whatever kernel runs it, so the class is a property of the model, and the planner refuses
// a route below it. No GPU kind's default, preset or user switch goes under a model's class: a lower one needs a change
// here, with its KL run in docs/before-after.md. Test switches do, ARC_G4_ONE=1 and ARC_Q3_Q2=0, so that a KL
// bisect can tell one pass from two; the log says so. A plain header without the runtime, so
// tests/test_accuracy.cpp tries every model, switch and route on any PC.
#pragma once

namespace gemm {

// the int8 passes a model's dense and expert products need at least
enum class Accuracy : int {
  OnePass = 1,  // each activation rounded to int8 once
  TwoPass = 2,  // the value and its rounding residual, each in int8, the two products added
};

// the model, as far as its class depends on it
struct AccuracyModel {
  bool gemma = false;      // Gemma 4 ...
  bool gemma_ple = false;  // ... with per-layer embeddings (E2B, E4B)
  bool qwen3 = false;      // Qwen3 dense, and Qwen3-ASR's text model
  bool nanbeige = false;   // Nanbeige4.3, its 22 layers run twice
};
// the switches that ask for a number of passes: -1 not set
struct AccuracyEnv {
  int g4_one = -1;   // ARC_G4_ONE: 1 one pass on any Gemma 4 (a test switch)
  int g4_q2mm = -1;  // ARC_G4_Q2MM: 1 two passes on E2B / E4B
  int q3_q2 = -1;    // ARC_Q3_Q2: 0 one pass on Qwen3 dense (a test switch)
  int nb_q2 = -1;    // ARC_NB_Q2: 1 two passes on Nanbeige4.3, 0 one (test switches)
};

// KL against f32, one pass / two: Gemma 4 12B 0.064 / 0.00001 (480 tokens), 26B-A4B 0.0985 / 0.0042; the 31B 0.0103
// with one, its top token 514 of 536. E4B, by design at one: 0.00075. Qwen3 dense 0.0093 / < 0.00001 (decode), where
// speech has a limit of 0.01. The other models: one pass (Flash Next's and Qwen4's precise modes ask for two
// themselves, q2_init).
// Nanbeige4.3, 44 layer runs, Q6_K, 480 positions (2026-12-25), one pass and the int8 attention: code 0.0171 / 0.0101
// (A770 / B580), 96.5 / 96.9 % the same top token, prose 0.0141, 96.1 % (A770), just over the limits. One pass until
// two (ARC_NB_Q2=1) and the float attention (ARC_NB_FLOAT=1) are measured
inline Accuracy accuracy_of(const AccuracyModel& m) {
  return (m.gemma && !m.gemma_ple) || m.qwen3 ? Accuracy::TwoPass : Accuracy::OnePass;
}
// Whether H8 (one pass by construction) may run at all: no Gemma 4 and no Qwen3 dense, whatever ARC_H8 or a test switch
// says (with ARC_G4_ONE=1 the 12B's KL went from 0.063 to 0.091 with it, 480 tokens; a bisect's one pass is the
// tile's), E2B / E4B included
inline bool h8_model_ok(const AccuracyModel& m) { return !m.gemma && !m.qwen3; }

// The test switch that puts a two-pass model on one pass, by name; null: none set (every model as its class says)
inline const char* accuracy_test(const AccuracyModel& m, const AccuracyEnv& e) {
  if (accuracy_of(m) != Accuracy::TwoPass) return nullptr;
  return m.gemma && e.g4_one > 0          ? "ARC_G4_ONE=1"
         : m.qwen3 && e.q3_q2 == 0        ? "ARC_Q3_Q2=0"
         : m.nanbeige && e.nb_q2 == 0     ? "ARC_NB_Q2=0"
                                          : nullptr;
}
// The passes the model's products run with, and the class its routes are held to: its own, two where a switch asks for
// more, one under a test switch
inline Accuracy accuracy_run(const AccuracyModel& m, const AccuracyEnv& e) {
  if (accuracy_test(m, e)) return Accuracy::OnePass;
  if (m.nanbeige && e.nb_q2 > 0) return Accuracy::TwoPass;
  // (E2B / E4B: ARC_G4_Q2MM=1 raises them to two, ARC_G4_ONE=1 with it keeps their one, as before)
  return m.gemma_ple && e.g4_q2mm > 0 && e.g4_one <= 0 ? Accuracy::TwoPass : accuracy_of(m);
}

// Whether H8 may run with these switches: not on Nanbeige4.3 with two passes either (Gemma 4 E2B / E4B: never)
inline bool h8_run_ok(const AccuracyModel& m, const AccuracyEnv& e) {
  return h8_model_ok(m) && !(m.nanbeige && accuracy_run(m, e) == Accuracy::TwoPass);
}

// Whether a planned dense product is precise enough. passes: how many the engine runs it with (the GEMVs and the tile
// are launched once a pass, or fused with both). h8: an H8 route, one int8 plane of its own whatever the passes
inline bool accuracy_ok(const AccuracyModel& m, Accuracy need, bool h8, int passes) {
  return (!h8 || h8_model_ok(m)) && (need == Accuracy::OnePass || (!h8 && passes >= 2));
}

}  // namespace gemm
