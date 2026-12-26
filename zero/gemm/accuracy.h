// How precise a model's int8 activations must be (docs/design-shared-gemm.md, "Accuracy classes"): one int8 rounding is
// too coarse for some models whatever kernel runs it, so the class is a property of the model, and the planner refuses
// a route below it. No GPU kind's default, preset or user switch goes under a model's class: a lower one needs a change
// here, with its KL run in docs/before-after.md. One test switch does, ARC_Q3_Q2=0, so that a KL bisect can
// tell one pass from two; the log says so. A plain header without the runtime, so tests/test_accuracy.cpp tries every
// model, switch and route on any PC.
#pragma once

namespace gemm {

// the int8 passes a model's dense and expert products need at least
enum class Accuracy : int {
  OnePass = 1,  // each activation rounded to int8 once
  TwoPass = 2,  // the value and its rounding residual, each in int8, the two products added
};

// the model, as far as its class depends on it
struct AccuracyModel {
  bool qwen3 = false;  // Qwen3 dense, and Qwen3-ASR's text model
};
// the switches that ask for a number of passes: -1 not set
struct AccuracyEnv {
  int q3_q2 = -1;  // ARC_Q3_Q2: 0 one pass on Qwen3 dense (a test switch)
};

// KL against f32, one pass / two: Qwen3 dense 0.0093 / < 0.00001 (decode), where speech has a limit of 0.01. The other
// models: one pass (Flash Next's and Qwen4's precise modes ask for two themselves, q2_init)
inline Accuracy accuracy_of(const AccuracyModel& m) {
  return m.qwen3 ? Accuracy::TwoPass : Accuracy::OnePass;
}
// Whether H8 (one pass by construction) may run at all: not on Qwen3 dense, whatever ARC_H8 or a test switch says
inline bool h8_model_ok(const AccuracyModel& m) { return !m.qwen3; }

// The test switch that puts a two-pass model on one pass, by name; null: none set (every model as its class says)
inline const char* accuracy_test(const AccuracyModel& m, const AccuracyEnv& e) {
  if (accuracy_of(m) != Accuracy::TwoPass) return nullptr;
  return m.qwen3 && e.q3_q2 == 0 ? "ARC_Q3_Q2=0" : nullptr;
}
// The passes the model's products run with, and the class its routes are held to: its own, one under a test switch
inline Accuracy accuracy_run(const AccuracyModel& m, const AccuracyEnv& e) {
  return accuracy_test(m, e) ? Accuracy::OnePass : accuracy_of(m);
}

// Whether a planned dense product is precise enough. passes: how many the engine runs it with (the GEMVs and the tile
// are launched once a pass, or fused with both). h8: an H8 route, one int8 plane of its own whatever the passes
inline bool accuracy_ok(const AccuracyModel& m, Accuracy need, bool h8, int passes) {
  return (!h8 || h8_model_ok(m)) && (need == Accuracy::OnePass || (!h8 && passes >= 2));
}

}  // namespace gemm
