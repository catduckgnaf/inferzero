// The table of the three modes (zero/gemm/modes.h) against the rules it replaced (Engine::fn_mode and its readers, main
// 14142504, copied below as they were): for every kind of model, every value of ARC_FN_PRECISE and ARC_FN_QWEN4, the
// same passes, K/V cache, exact rows and expert form. NemoChonk's rows changed since (2026-12-26): one pass in every
// mode, the fast mode's form of before; its precise one is ARC_FN_Q2=1's. No GPU needed.
//   ./build.sh test_modes && bin/test_modes   (ALL OK)
#include "../zero/gemm/accuracy.h"
#include "../zero/gemm/modes.h"
#include <cstdio>

using namespace gemm;

struct Out {  // what the engine makes of a mode
  bool q2, f16_kv, kv8, exact, mins, one, batch;
  bool operator==(const Out& o) const {
    return q2 == o.q2 && f16_kv == o.f16_kv && kv8 == o.kv8 && exact == o.exact && mins == o.mins && one == o.one &&
           batch == o.batch;
  }
};
static constexpr int kOwn = 3;  // (Engine::kFnPreciseOwn)

static Out before(const ModeModel& m, int env, bool qwen4_env, bool kv16) {
  const bool q4_forms = m.qwen4 || (m.hc && qwen4_env), streams = m.hc || m.hc_lin;
  const int mode = m.one_mixer ? 1 : env >= 0 && env != kOwn ? env : q4_forms ? 2 : 1;
  const bool precise = mode != 0, two_model = streams || m.one_mixer;
  const bool kv8 = m.hc && mode == 2 && !kv16;
  const bool f16 = streams && ((precise && !kv8) || kv16);
  return {two_model && precise, f16, kv8, two_model && precise, two_model && precise, m.qwen4, m.hc && precise};
}
static Out now(const ModeModel& m, int env, bool qwen4_env, bool kv16, bool q2 = false) {
  const ModeKind k = mode_kind(m);
  const ModeForm f = mode_form(k, env >= 0 && env != kOwn ? env : mode_default(k, qwen4_env), q2);
  const bool streams = m.hc || m.hc_lin, kv8 = f.kv == KvForm::Int8Blocks && !kv16;
  return {f.two_pass, streams && (f.kv != KvForm::Own || kv16) && !kv8, kv8, f.two_pass, f.two_pass, f.one_scale,
          m.hc && f.two_pass};
}

int main() {
  int fails = 0, cases = 0;
  const struct { const char* name; ModeModel m; ModeKind k; } models[] = {
      {"Qwen4", {true, true, false, false}, ModeKind::Qwen4},
      {"Flash Next", {true, false, false, false}, ModeKind::FlashNext},
      {"NemoChonk", {false, false, true, false}, ModeKind::NemoChonk},
      {"Nemotron-H", {false, false, false, true}, ModeKind::NemotronH},
      {"the other models", {}, ModeKind::Other},
  };
  auto check = [&](bool ok, const char* model, const char* what, int env, int more) {
    ++cases;
    if (ok) return;
    ++fails;
    printf("FAIL %s: %s (ARC_FN_PRECISE %d, %d)\n", model, what, env, more);
  };
  for (const auto& t : models) {
    check(mode_kind(t.m) == t.k, t.name, "its kind", -1, 0);
    for (int env = -1; env <= kOwn; ++env)
      for (int s = 0; s < 4; ++s)
        check(before(t.m, t.k == ModeKind::NemoChonk ? 0 : env, s & 1, s & 2) == now(t.m, env, s & 1, s & 2), t.name,
              "differs from before", env, s);
    for (int mode = 0; mode <= 2; ++mode) {
      // (the mode a row names has the same form: a substitute is never itself one)
      const ModeForm f = mode_form(t.k, mode), r = mode_form(t.k, f.runs);
      check(r.runs == f.runs && r.kv == f.kv && r.two_pass == f.two_pass && r.one_scale == f.one_scale, t.name,
            "the row it names is another form", mode, f.runs);
    }
    for (int q = 0; q < 2; ++q)
      check(mode_form(t.k, mode_default(t.k, q)).runs == mode_default(t.k, q), t.name,
            "its default is a substitute", -1, q);
  }
  // (ARC_FN_Q2=1: NemoChonk's precise mode of before, in every mode; no other row moves by it)
  for (const auto& t : models)
    for (int env = -1; env <= 2; ++env)
      check(now(t.m, env, false, false, true) == (t.k == ModeKind::NemoChonk ? before(t.m, 1, false, false)
                                                                             : now(t.m, env, false, false)),
            t.name, "ARC_FN_Q2=1", env, 0);
  // (Nemotron-H on one pass: KL 0.0405, so never in modes 1 and 2; its class is OnePass, the table asks for two)
  for (int mode = 1; mode <= 2; ++mode)
    check(mode_form(ModeKind::NemotronH, mode).two_pass, "Nemotron-H", "one pass outside mode 0", mode, 0);
  // (the models whose class asks for two passes, Gemma 4 and Qwen3 dense, are "other": no mode lowers them)
  for (const AccuracyModel& m : {AccuracyModel{true, false, false}, AccuracyModel{false, false, true}})
    check(accuracy_of(m) == Accuracy::TwoPass, "Gemma 4, Qwen3 dense", "their class", -1, 0);
  printf("test_modes: %d cases, %d failed\n%s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails != 0;
}
