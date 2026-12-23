// The float attention's plain part: which form a launch takes, its build options and its grid, from a layer's shape
// and the number of query rows (Engine side: zero/gemm/strategies/attn_float.h). f32 queries against the float K / V
// rows attn_prep_g writes (kernels/ops_attn_g.cl). Gemma 4 and Qwen3 dense run it: models whose KL needs more than the
// int8 attention's one rounding. A plain header without the runtime, so tests/test_float_attn.cpp checks its choices
// against the two models' own expressions it replaced, on any PC. Every form gives the same bits.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <string>

namespace gemm {

// One layer's shape: q heads, kv heads, head size, the cache's rows a kv head (key p at row p % cap), the sliding
// window (a query at p sees p - window + 1 .. p; 0: every key before it), f16 K rows (else f32)
struct FloatAttn {
  int nh = 0, nkv = 0, hd = 0, cap = 0;
  int window = 0;
  bool kf16 = false;
  bool vf32 = false;  // (f32 V rows, else f16)
  int hpg() const { return nh / nkv; }  // (q heads a kv head)
};

// the build options of the K / V rows' types (the prep writes them, the attention reads them)
inline std::string float_kv_defs(const FloatAttn& a) {
  return std::string(a.kf16 ? " -DK_F16" : "") + (a.vf32 ? " -DV_F32" : "");
}

// Positions processed without the causal mask in this pass (an image's rows see each other); lo < 0: none
struct FloatSpan {
  int lo = -1, hi = -1;
};

// ARC_FA_*: the forms by hand (0: the rules below), for sweeps; every choice is bit-identical
struct FloatAttnEnv {
  int rows = 0;       // ARC_FA_ROWS: attn_fa_g's query rows a work-group
  int gq = 0;         // ARC_FA_GQ: attn_fa_g's q heads a sub-group
  int fs = 0;         // ARC_FA_FS: attn_fa_gh's sub-groups a work-group
  int gr = 0;         // ARC_FA_GR: its query rows a work-group
  int kb = 0;         // ARC_FA_KB: its blocks of 16 keys a step
  int hl = 0;         // ARC_FA_HL: its q heads a work-group, fewer than the kv head has
  int qb = 1;         // ARC_FA_QB: chunks of 16 dims a query read
  bool gh = true;     // ARC_FA_GH=0: prompt chunks through attn_fa_g
  bool split = true;  // ARC_FA_SPLIT=0: up to 8 rows without the key split
};
inline FloatAttnEnv float_attn_env_read() {
  auto num = [](const char* k, int unset, int least) {
    const char* v = getenv(k);
    return v ? std::max(least, atoi(v)) : unset;
  };
  auto on = [](const char* k) { return !getenv(k) || atoi(getenv(k)) != 0; };
  FloatAttnEnv e;
  e.rows = num("ARC_FA_ROWS", 0, 1), e.gq = num("ARC_FA_GQ", 0, 1), e.fs = num("ARC_FA_FS", 0, 1);
  e.gr = num("ARC_FA_GR", 0, 1), e.kb = num("ARC_FA_KB", 0, 1), e.hl = num("ARC_FA_HL", 0, 0);
  e.qb = num("ARC_FA_QB", 1, 0), e.gh = on("ARC_FA_GH"), e.split = on("ARC_FA_SPLIT");
  return e;
}

enum class FloatForm : int {
  Split,   // up to 8 rows: flash-decoding, the keys in splits over many sub-groups (attn_fa_g), then attn_fa_gc
  Shared,  // prompt chunks: each key row read once for the q heads of its kv head (attn_fa_gh)
  Plain    // attn_fa_g, a sub-group for each row and group of q heads over every key
};
struct FloatLaunch {
  FloatForm form = FloatForm::Plain;
  std::string defs;  // (the kernel's build options)
  int splits = 0;    // (Split only)
  size_t gws[3] = {}, lws[3] = {};
};

// The keys rows p0 .. p0 + n - 1 read, first and last position, all rows together
inline int float_key_lo(const FloatAttn& a, int p0) { return a.window > 0 ? std::max(0, p0 - a.window + 1) : 0; }
inline int float_key_hi(int p0, int n, FloatSpan s) {
  const int last = p0 + n - 1;
  return s.hi >= p0 && s.lo <= last ? std::max(last, s.hi) : last;
}

// the largest number of q heads <= most that divides hpg (a sub-group reads one kv head)
inline int float_gq(int hpg, int most) {
  for (int g = std::min(hpg, most); g > 1; --g)
    if (hpg % g == 0) return g;
  return 1;
}

inline FloatLaunch plan_float_attn(const FloatAttn& a, int n, int p0, FloatSpan s, const FloatAttnEnv& env) {
  auto opt = [](const char* k, int v) { return " -D" + std::string(k) + "=" + std::to_string(v); };
  const std::string big = "-cl-intel-256-GRF-per-thread", kdef = float_kv_defs(a);
  const int hd = a.hd, hpg = a.hpg();
  // (head 512: 2 q heads a sub-group instead of 4, 11.4 KB spill -> less)
  const int gq = float_gq(hpg, env.gq ? env.gq : hd >= 512 ? 2 : 4);
  FloatLaunch l;
  if (env.split && n <= 8) {
    // (the splits of the launch: those of its widest row, as the kernel computes them)
    const int nb = float_key_hi(p0, n, s) / 16 - float_key_lo(a, p0) / 16 + 1;
    l.form = FloatForm::Split;
    l.splits = std::min(64, (nb + 7) / 8);
    l.defs = big + " -DFA_G -DFA_SPLIT" + opt("HD", hd) + opt("GQ", gq) + kdef;
    l.gws[0] = 16, l.gws[1] = (size_t)(a.nh / gq), l.gws[2] = (size_t)n * l.splits;
    l.lws[0] = 16, l.lws[1] = l.lws[2] = 1;
    return l;
  }
  // Prompt chunks: FS sub-groups a work-group, each lane holding `dims` output dims of every q head, at most 64
  // floats (with 4 sub-groups the 12B's 16 q heads held 128: 6.4 KB spilled, its global attention 3.4 -> 4.4-4.9 s
  // for a 4K prompt)
  const int fs = env.fs ? env.fs : hd >= 512 ? 8 : hd >= 256 ? 4 : 2, dims = hd / fs / 16;
  if (env.gh && n > 8 && hd >= 128 && hpg * dims <= 64 && hd % (fs * 16) == 0 &&
      (dims == 4 || dims == 8 || dims == 16)) {
    // GR query rows a work-group, each key and value row read once for all of them: as many as fit 64 output floats
    // a lane (E4B, 4 q heads a kv head: 4 rows, 13,921 tokens 59.8 -> 47.2 s)
    const int gr = env.gr ? env.gr : std::clamp(64 / (hpg * dims), 1, 4);
    // KB key blocks a step, each q load used for all of them: 2 for heads under 512 with at most 8 q rows (sliding
    // attention, 11K-token prompt: 26B 8.7 -> 7.1 s, 12B 19.0 -> 15.7 s; the head-512 layers slower, 15.3 -> 23.6 s)
    const int kb = env.kb ? env.kb : hd < 512 && hpg * gr <= 8 ? 2 : 1;
    // (HL: fewer q heads a work-group, each key row read hpg / HL times; QB: 2 or 4 query chunks a read. Both opt-in:
    //  the 12B's 32K prompt was slower with either, docs/before-after.md 2026-11-11 and 11-12)
    const int hl = env.hl > 0 && env.hl < hpg && hpg % env.hl == 0 ? env.hl : hpg;
    const int qb = kb == 1 && (env.qb == 2 || env.qb == 4) ? env.qb : 1;
    l.form = FloatForm::Shared;
    l.defs = big + " -DFA_GH" + opt("HD", hd) + opt("HPG", hpg) + opt("FS", fs) + opt("GR", gr) +
             (hl < hpg ? opt("HL", hl) : "") + opt("KB", kb) + (qb > 1 ? opt("FA_QB", qb) : "") + kdef;
    l.gws[0] = l.lws[0] = (size_t)16 * fs;
    l.gws[1] = (size_t)a.nkv * (hpg / hl), l.gws[2] = (size_t)(n + gr - 1) / gr;
    l.lws[1] = l.lws[2] = 1;
    return l;
  }
  // (32 rows a work-group share each key block in local memory; it copies f32 K rows as words: one row with f16 K)
  const int rows = n <= 8 || a.kf16 ? 1 : env.rows ? env.rows : hd >= 512 ? 1 : 32;
  l.form = FloatForm::Plain;
  l.defs = big + " -DFA_G" + opt("HD", hd) + opt("GQ", gq) + (rows > 1 ? opt("FA_ROWS", rows) : "") + kdef;
  l.gws[0] = 16, l.gws[1] = (size_t)(a.nh / gq), l.gws[2] = (size_t)(n + rows - 1) / rows * rows;
  l.lws[0] = 16, l.lws[1] = 1, l.lws[2] = (size_t)rows;
  return l;
}

}  // namespace gemm
