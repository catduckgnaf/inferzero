// The float attention over two key sets, its plain part: a query reads the last `window` keys, from this pass's rows
// and a ring of the rows before them, and then rows of a second set chosen for it (kernels/ops_attn_g.cl -DFA_SETS; the
// Engine side: zero/gemm/strategies/attn_float_sets.h). DeepSeek-V4.1 runs it. The forms and their sizes, as
// float_attn.h has them for one cache; the choices of one Shared launch do not change its bits.
#pragma once
#include "float_attn.h"

namespace gemm {

// What the plan asks beyond FloatAttn (whose window and cap are both the ring's rows)
struct FloatSetKeys {
  int most = 0;     // the longest list a row of the launch can have, both sets together (0: no split form)
  bool i8 = false;  // the key rows in int8, a scale per 128 values behind each row (else f16 / f32, FloatAttn::kf16)
  bool kv = false;  // the first set alone, f32 K and V in rows of their own that hold every kv head's values (-DFA_KV)
  bool block = false;  // kv: every row's window starts where the launch's first row's does (-DFA_BLOCK_WIN)
  bool gate = false;   // kv: a gate value a head on the output (-DFA_GATE)
};
constexpr int kSetSplits = 8;  // (the split form's splits a row at most: -DFA_SMAX, the partials' buffer)
inline size_t float_set_row_bytes(int hd, bool kf16, bool i8) {
  return i8 ? (size_t)hd + hd / 32 : (size_t)hd * (kf16 ? 2 : 4);
}
// up to 8 rows with keys.most set, and any number with keys.kv: the split form, else the prompt chunks' form; Plain:
// no form for these heads
inline FloatLaunch plan_float_attn_sets(const FloatAttn& a, int n, const FloatAttnEnv& env, FloatSetKeys keys = {}) {
  auto opt = [](const char* k, int v) { return " -D" + std::string(k) + "=" + std::to_string(v); };
  const int hd = a.hd, hpg = a.hpg();
  const std::string big = "-cl-intel-256-GRF-per-thread -DFA_SETS";
  const std::string kdef = keys.i8 ? " -DK_I8" : a.kf16 ? " -DK_F16" : "";
  FloatLaunch l;
  if (keys.i8 && hd % 128) return l;
  if (keys.kv && (keys.most < 1 || keys.i8 || a.kf16 || a.nh % a.nkv)) return l;
  if ((n <= 8 && keys.most > 0) || keys.kv) {
    // (the lists are short, a few hundred keys: splits of at least 2 blocks of 16, not 8)
    if (hd % 256 && !(keys.kv && hd == 128)) return l;
    const int gq = float_gq(hpg, env.gq ? env.gq : hd >= 512 ? 2 : 4), bps = 2;
    l.form = FloatForm::Split;
    l.splits = std::clamp(((keys.most + 15) / 16 + bps - 1) / bps, 1, kSetSplits);
    l.defs = big + " -DFA_G -DFA_SPLIT" + opt("HD", hd) + opt("GQ", gq) + opt("FA_SMAX", kSetSplits) +
             opt("FA_BPS", bps) + kdef + (keys.kv ? " -DFA_KV" : "") +
             (keys.kv && keys.block ? " -DFA_BLOCK_WIN" : "") + (keys.kv && keys.gate ? " -DFA_GATE" : "");
    l.gws[0] = 16, l.gws[1] = (size_t)(a.nh / gq), l.gws[2] = (size_t)n * l.splits;
    l.lws[0] = 16, l.lws[1] = l.lws[2] = 1;
    return l;
  }
  // FS sub-groups a work-group; each lane holds `dims` output values of each of its q heads, at most 64 floats, so a kv
  // head with many q heads goes to several work-groups (512 values, 64 q heads: 8 sub-groups, 16 heads)
  const int fs = env.fs ? env.fs : hd >= 512 ? 8 : hd >= 256 ? 4 : 2, dims = hd / fs / 16;
  if (hd % (fs * 16) || (dims != 4 && dims != 8 && dims != 16)) return l;  // (Plain: no form for this head size)
  const int hl = env.hl > 0 && hpg % env.hl == 0 ? std::min(env.hl, hpg) : float_gq(hpg, 64 / dims);
  l.form = FloatForm::Shared;
  l.defs = big + " -DFA_GH" + opt("HD", hd) + opt("HPG", hpg) + opt("FS", fs) +
           opt("GR", 1) + (hl < hpg ? opt("HL", hl) : "") + opt("KB", 1) + kdef;
  l.gws[0] = l.lws[0] = (size_t)16 * fs;
  l.gws[1] = (size_t)a.nkv * (hpg / hl), l.gws[2] = (size_t)n;
  l.lws[1] = l.lws[2] = 1;
  return l;
}

}  // namespace gemm
