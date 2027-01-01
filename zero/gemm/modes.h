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
  Qwen35Moe,  // Qwen3.6 35B-A3B and the other files of its architecture
  Nanbeige,   // Nanbeige4.3, its 22 layers run twice
  Other,      // one form for every mode so far
};
struct ModeModel {
  bool hc = false;         // Flash Next's blocks, Qwen4's too ...
  bool qwen4 = false;      // ... at Qwen4's shapes
  bool hc_lin = false;     // NemoChonk
  bool one_mixer = false;  // Nemotron-H
  bool qwen35moe = false;  // the GGUF architecture of Qwen3.6 35B-A3B
  bool nanbeige = false;   // Nanbeige4.3
};
inline ModeKind mode_kind(const ModeModel& m) {
  return m.one_mixer ? ModeKind::NemotronH
         : m.hc      ? (m.qwen4 ? ModeKind::Qwen4 : ModeKind::FlashNext)
         : m.hc_lin    ? ModeKind::NemoChonk
         : m.qwen35moe ? ModeKind::Qwen35Moe
         : m.nanbeige  ? ModeKind::Nanbeige
                       : ModeKind::Other;
}

enum class KvForm : int {
  Own,         // the model's own rows: int8 with one scale a row, or a float attention's
  Int8Blocks,  // int8, four scale blocks a row (one where the rows are rotated, Engine::kv8r), and the last 128
               // tokens in f16 as well
  F16,         // f16 rows and float scores
};
// The matrices whose prompt products may run in H8, where the GPU kind has it (ARC_H8_PARTS: the same numbers)
enum class H8Parts : int {
  All,     // every one it takes
  NoDown,  // not the FFN's down product
  GateUp,  // the FFN's gate and up products only
};
struct ModeForm {
  int runs;        // the mode whose form this is
  KvForm kv;
  bool two_pass;   // every product twice, the second on what int8 rounded off; the small rows as the file has them
  bool one_scale;  // the prompt's experts with one weight scale a column, where the GPU kind's defaults have it
  bool h8_dense = false;  // a one-pass prompt's larger dense products in H8 (h8_dense.h), likewise
  H8Parts h8 = H8Parts::All;
  bool head_two_pass = false;  // the output head alone on two passes, in a form with one pass for the rest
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
  // (H8 dense, UD-IQ4_XS on an A770, 2,048 tokens of code / prose: KL 0.0108 / 0.0099 and 97.6 / 97.4 % the same top
  //  token, inside mode 2's limits. Not mode 1's 98 %; its form of today reads 97.2 / 97.3 %, short of it too)
  constexpr ModeForm kQwen35Moe[3] = {{2, KvForm::Own, false, false, true},
                                      {1, KvForm::Own, false, false, false},
                                      {2, KvForm::Own, false, false, true}};
  // Nanbeige4.3, q and K rotated before int8 (ARC_KV_V8R=2) in every mode. Q6_K, 2,048 positions, prose / code, the top
  // token without near-ties; prompts of 4,096 tokens there and back (2026-12-25, a B580 and an A770; the other GPU
  // kinds take the same rows unmeasured; docs/design-three-modes.md has the forms not taken):
  //  2: all in H8, one pass: KL 0.0107 / 0.0130, 97.2 / 97.3 % on the B580, 0.0114 / 0.0114, 96.7 / 97.8 % on the A770;
  //     3,941 and 4,351-4,378 tok/s, as fast as without the rotation (3,948, 4,340-4,382)
  //  1: two passes, which leave H8 off: 0.0078, 98.7 % on code (2,048), 0.0091, 99.4 % on prose (480), both read before
  //     the rotation. No one-pass form measured reaches 98 % on prose: H8 but for the FFN's down 96.8 %, on gate and up
  //     only 97.4 %. The int8 cache stays: f16 rows cannot be saved or batched
  //  0: 2's form: without the rotation it is less exact and no faster
  constexpr ModeForm kNanbeige[3] = {{2, KvForm::Own, false, false},
                                     {1, KvForm::Own, true, false},
                                     {2, KvForm::Own, false, false}};
  constexpr ModeForm kOther = {2, KvForm::Own, false, false};
  const int i = mode < 0 || mode > 2 ? 2 : mode;
  switch (k) {
    case ModeKind::Qwen4: return kQwen4[i];
    case ModeKind::FlashNext: return kFlashNext[i];
    case ModeKind::NemoChonk: return nc_two ? kNemoChonkTwo : kNemoChonk;
    case ModeKind::NemotronH: return kNemotronH;
    case ModeKind::Qwen35Moe: return kQwen35Moe[i];
    case ModeKind::Nanbeige: return kNanbeige[i];
    default: return kOther;
  }
}
// The mode every model runs when none is asked for (Flash Next too since 2026-12-27, its int8 cache's KL measured on
// prose and code, #308)
constexpr int kModeDefault = 2;

// The end of the folder name of a mode's saved states (the server's system prompts and conversations): a chat never
// goes on from another mode's state. The default and the fast modes keep the names they had. F16 rows are in folders of
// their own besides (Engine::f16_layout).
inline const char* mode_states(ModeKind k, int mode) {
  const ModeForm f = mode_form(k, mode);
  return f.kv == KvForm::Int8Blocks ? "-kv8" : f.runs == 1 ? "-precise" : "";
}

// Whether Flash Next takes the forms that were Qwen4's alone (Engine::q4_forms). env: ARC_FN_QWEN4, -1 unset, 0 off, 1
// on in every mode; kind: the GPU kind's default (GpuDefaults::fn_qwen4), for the two-pass modes only: in the fast mode
// their H8 products cost half again the KL (docs/design-three-modes.md)
inline bool fn_takes_qwen4(int env, bool kind, const ModeForm& f) { return env >= 0 ? env != 0 : kind && f.two_pass; }
// (... and what their saved states' folder name ends in, after the mode's)
constexpr const char* kFnQwen4States = "-q4";

}  // namespace gemm
