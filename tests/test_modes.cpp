// The table of the three modes (zero/gemm/modes.h) against the rules it replaced (Engine::fn_mode and its readers, main
// 14142504, copied below as they were): for every kind of model, every value of ARC_FN_PRECISE and ARC_FN_QWEN4, the
// same passes, K/V cache, exact rows and expert form. NemoChonk's rows changed since (2026-12-26): one pass in every
// mode, the fast mode's form of before; its precise one is ARC_FN_Q2=1's. No GPU needed.
//   ./build.sh test_modes && bin/test_modes   (ALL OK)
#include "../zero/gemm/accuracy.h"
#include "../zero/gemm/modes.h"
#include <cstdio>
#include <cstring>
#include <string>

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
static Out now(const ModeModel& m, int env, bool kv16, bool q2 = false) {
  const ModeKind k = mode_kind(m);
  const ModeForm f = mode_form(k, env >= 0 && env != kOwn ? env : kModeDefault, q2);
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
      {"Qwen3.6 35B-A3B", {false, false, false, false, true}, ModeKind::Qwen35Moe},
      {"Nanbeige4.3", {false, false, false, false, false, true}, ModeKind::Nanbeige},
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
        if (t.k != ModeKind::Nanbeige || env != 1)  // (its two passes came with the table: checked below)
          check(before(t.m, t.k == ModeKind::NemoChonk ? 0 : env, s != 0) == now(t.m, env, s != 0), t.name,
                "differs from before", env, s);
    for (int mode = 0; mode <= 2; ++mode) {
      // (the mode a row names has the same form: a substitute is never itself one)
      const ModeForm f = mode_form(t.k, mode), r = mode_form(t.k, f.runs);
      check(r.runs == f.runs && r.kv == f.kv && r.two_pass == f.two_pass && r.one_scale == f.one_scale &&
                r.h8_dense == f.h8_dense && r.h8 == f.h8 && r.head_two_pass == f.head_two_pass,
            t.name, "the row it names is another form", mode, f.runs);
    }
    check(mode_form(t.k, kModeDefault).runs == kModeDefault, t.name, "its default is a substitute", -1, 0);
  }
  // (H8 on part of the matrices and the head alone on two passes: switches so far, no row takes them)
  for (const auto& t : models)
    for (int mode = 0; mode <= 2; ++mode) {
      const ModeForm f = mode_form(t.k, mode);
      check(f.h8 == H8Parts::All && !f.head_two_pass, t.name, "H8's parts, the head", mode, 0);
    }
  // (Nanbeige4.3: one pass by default, two in its precise mode only; the int8 cache in both, for its saved states)
  for (int mode = 0; mode <= 2; ++mode) {
    const ModeForm f = mode_form(ModeKind::Nanbeige, mode);
    check(f.two_pass == (mode == 1) && f.kv == KvForm::Own, "Nanbeige4.3", "its passes, its cache", mode, 0);
  }
  // (ARC_FN_Q2=1: NemoChonk's precise mode of before, in every mode; no other row moves by it)
  for (const auto& t : models)
    for (int env = -1; env <= 2; ++env)
      check(now(t.m, env, false, true) == (t.k == ModeKind::NemoChonk ? before(t.m, 1, false)
                                                                      : now(t.m, env, false)),
            t.name, "ARC_FN_Q2=1", env, 0);
  // (Nemotron-H on one pass: KL 0.0405, so never in modes 1 and 2; its class is OnePass, the table asks for two)
  for (int mode = 1; mode <= 2; ++mode)
    check(mode_form(ModeKind::NemotronH, mode).two_pass, "Nemotron-H", "one pass outside mode 0", mode, 0);
  // (H8 dense by the mode alone: Qwen3.6's fast and balanced ones; Qwen4's and Inkling 2's follow the kind's defaults)
  for (const auto& t : models)
    for (int mode = 0; mode <= 2; ++mode)
      check(mode_form(t.k, mode).h8_dense == (t.k == ModeKind::Qwen35Moe && mode != 1), t.name, "H8 dense", mode, 0);
  // (two modes with states that can be saved and other results: never one folder, which mixed Qwen3.6 35B-A3B's
  //  precise and balanced chats until 2026-12-28)
  for (const auto& t : models)
    for (int a = 0; a <= 2; ++a)
      for (int b = 0; b <= 2; ++b) {
        const ModeForm x = mode_form(t.k, a), y = mode_form(t.k, b);
        const bool same = !strcmp(mode_states(t.k, a), mode_states(t.k, b));
        if (x.runs == y.runs) check(same, t.name, "one form, two folders of states", a, b);
        else if (x.kv != KvForm::F16 && y.kv != KvForm::F16) check(!same, t.name, "two modes share states", a, b);
      }
  check(!strcmp(mode_states(ModeKind::Qwen4, 2), "-kv8") && !*mode_states(ModeKind::Qwen4, 0) &&
            !*mode_states(ModeKind::Qwen35Moe, 2) && !*mode_states(ModeKind::Other, 2),
        "all", "a folder name of the releases before changed", -1, 0);
  // (Flash Next with Qwen4's forms: the switch in every mode and on every kind; unset, the kind's default in the two
  //  two-pass modes, never in fast)
  for (int mode = 0; mode <= 2; ++mode)
    for (int kind = 0; kind < 2; ++kind) {
      const ModeForm f = mode_form(ModeKind::FlashNext, mode);
      check(!fn_takes_qwen4(0, kind != 0, f), "Flash Next", "ARC_FN_QWEN4=0 leaves Qwen4's forms on", mode, kind);
      check(fn_takes_qwen4(1, kind != 0, f), "Flash Next", "ARC_FN_QWEN4=1 does not take them", mode, kind);
      check(fn_takes_qwen4(-1, kind != 0, f) == (kind != 0 && mode != 0), "Flash Next", "their default", mode, kind);
    }
  // (... whose states are in a folder no mode of Flash Next has without them)
  for (int a = 0; a <= 2; ++a)
    for (int b = 0; b <= 2; ++b)
      check(std::string(mode_states(ModeKind::FlashNext, a)) + kFnQwen4States != mode_states(ModeKind::FlashNext, b),
            "Flash Next", "states with and without Qwen4's forms share a folder", a, b);
  // (the model whose class asks for two passes, Qwen3 dense, is "other": no mode lowers it)
  check(accuracy_of(AccuracyModel{true}) == Accuracy::TwoPass, "Qwen3 dense", "its class", -1, 0);
  printf("test_modes: %d cases, %d failed\n%s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails != 0;
}
