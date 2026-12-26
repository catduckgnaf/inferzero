// The three modes of every model (docs/design-three-modes.md): 0 fast, 1 precise, 2 balanced (the default);
// --mode, ARC_FN_PRECISE. One table, a model's kind and a mode -> the form that runs: the K/V cache, the int8
// passes and the experts' weights. The engine and its plans read the form, not the model. A mode that a model has no
// form of its own for names the one it runs instead (ModeForm::runs), and the load says so.
// The accuracy classes (accuracy.h) stay the floor under modes 1 and 2: a form asks for more passes than a model's
// class, never for fewer. Mode 0 may go below a class only by a row here with its KL in the design's ledger; none does.
// A plain header without the runtime, so tests/test_modes.cpp holds it to the rules it replaced.
#pragma once

namespace gemm {

enum class ModeKind : int {
  Qwen4,      // Qwen4-35B-A3B
  FlashNext,  // Qwen3.8 Flash Next
  NemoChonk,  // residual streams with small matrices
  NemotronH,  // one mixer a layer
  Other,      // one form for every mode so far
};
struct ModeModel {
  bool hc = false;         // Flash Next's blocks, Qwen4's too ...
  bool qwen4 = false;      // ... at Qwen4's shapes
  bool hc_lin = false;     // NemoChonk
  bool one_mixer = false;  // Nemotron-H
};
inline ModeKind mode_kind(const ModeModel& m) {
  return m.one_mixer ? ModeKind::NemotronH
         : m.hc      ? (m.qwen4 ? ModeKind::Qwen4 : ModeKind::FlashNext)
         : m.hc_lin  ? ModeKind::NemoChonk
                     : ModeKind::Other;
}

enum class KvForm : int {
  Own,         // the model's own rows: int8 with one scale a row, Gemma 4's rings, or a float attention's
  Int8Blocks,  // int8, four scale blocks a row, and the last 128 tokens in f16 as well
  F16,         // f16 rows and float scores
};
struct ModeForm {
  int runs;        // the mode whose form this is
  KvForm kv;
  bool two_pass;   // every product twice, the second on what int8 rounded off; the small rows as the file has them
  bool one_scale;  // the prompt's experts with one weight scale a column, where the GPU kind's defaults have it
};

// (nc_two: ARC_FN_Q2=1 on NemoChonk, its two-pass form of before 2026-12-26, no mode's any more)
inline ModeForm mode_form(ModeKind k, int mode, bool nc_two = false) {
  constexpr ModeForm kQwen4[3] = {
      {0, KvForm::Own, false, true}, {1, KvForm::F16, true, true}, {2, KvForm::Int8Blocks, true, true}};
  // (not one_scale: its experts are padded to 768 rows, which that tile does not take)
  constexpr ModeForm kFlashNext[3] = {
      {0, KvForm::Own, false, false}, {1, KvForm::F16, true, false}, {2, KvForm::Int8Blocks, true, false}};
  // (NemoChonk: one pass passes mode 1's limits too, so it is every mode's form. UD-IQ2_XXS, 2,304 positions, a B580
  //  and an A770: KL 0.0027 prose, 0.0029 code, 99.0 / 98.9 % the same top token; the two passes 0.0002-0.0004)
  constexpr ModeForm kNemoChonk = {2, KvForm::Own, false, false};
  constexpr ModeForm kNemoChonkTwo = {2, KvForm::F16, true, false};
  // (Nemotron-H: one pass gave KL 0.0405 on 480 tokens of code, 92.2 % the same top token; mode 0's candidate)
  constexpr ModeForm kNemotronH = {2, KvForm::Own, true, false};
  constexpr ModeForm kOther = {2, KvForm::Own, false, false};
  const int i = mode < 0 || mode > 2 ? 2 : mode;
  switch (k) {
    case ModeKind::Qwen4: return kQwen4[i];
    case ModeKind::FlashNext: return kFlashNext[i];
    case ModeKind::NemoChonk: return nc_two ? kNemoChonkTwo : kNemoChonk;
    case ModeKind::NemotronH: return kNemotronH;
    default: return kOther;
  }
}
// The mode a model runs when none is asked for: 2, but on Flash Next, whose int8 cache's KL has not been measured on
// the real model: 1, and 2 with ARC_FN_QWEN4=1 (qwen4_forms)
inline int mode_default(ModeKind k, bool qwen4_forms) {
  return k == ModeKind::FlashNext && !qwen4_forms ? 1 : 2;
}

}  // namespace gemm
