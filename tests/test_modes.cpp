// The table of the three modes (zero/gemm/modes.h) against the rules it replaced (Engine::fn_mode and its readers, main
// 14142504, copied below as they were): for every kind of model, every value of ARC_FN_PRECISE and ARC_FN_QWEN4, the
// same passes, K/V cache, exact rows and expert form. No GPU needed.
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

static Out before(const ModeModel& m, int env, bool kv16) {
  const bool streams = m.hc || m.hc_lin;
  const int mode = m.one_mixer ? 1 : env >= 0 && env != kOwn ? env : m.hc ? 2 : 1;  // (Flash Next: 2 since 2026-12-27)
  const bool precise = mode != 0, two_model = streams || m.one_mixer;
  const bool kv8 = m.hc && mode == 2 && !kv16;
  const bool f16 = streams && ((precise && !kv8) || kv16);
  return {two_model && precise, f16, kv8, two_model && precise, two_model && precise, m.qwen4, m.hc && precise};
}
static Out now(const ModeModel& m, int env, bool kv16) {
  const ModeKind k = mode_kind(m);
  const ModeForm f = mode_form(k, env >= 0 && env != kOwn ? env : kModeDefault);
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
      for (int s = 0; s < 2; ++s)
        check(before(t.m, env, s != 0) == now(t.m, env, s != 0), t.name, "differs from before",
              env, s);
    for (int mode = 0; mode <= 2; ++mode) {
      // (the mode a row names has the same form: a substitute is never itself one)
      const ModeForm f = mode_form(t.k, mode), r = mode_form(t.k, f.runs);
      check(r.runs == f.runs && r.kv == f.kv && r.two_pass == f.two_pass && r.one_scale == f.one_scale, t.name,
            "the row it names is another form", mode, f.runs);
    }
    check(mode_form(t.k, kModeDefault).runs == kModeDefault, t.name, "its default is a substitute", -1, 0);
  }
  // (Nemotron-H on one pass: KL 0.0405, so never in modes 1 and 2; its class is OnePass, the table asks for two)
  for (int mode = 1; mode <= 2; ++mode)
    check(mode_form(ModeKind::NemotronH, mode).two_pass, "Nemotron-H", "one pass outside mode 0", mode, 0);
  // (the model whose class asks for two passes, Qwen3 dense, is "other": no mode lowers it)
  check(accuracy_of(AccuracyModel{true}) == Accuracy::TwoPass, "Qwen3 dense", "its class", -1, 0);
  printf("test_modes: %d cases, %d failed\n%s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails != 0;
}
