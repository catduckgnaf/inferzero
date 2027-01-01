// The shared GEMM layer's per-kind entries (zero/gemm/kind_defaults.h) against the expressions of the GPU's traits they
// replaced (zero/gemm/switches.h and the W8 tile's switches before Phase 2's third part, copied below as they were):
// every kind with its real hardware's traits; DPAS offered or not (ARC_NO_XMX=1 is "not": the driver's DPAS hidden);
// dense and MoE; 1,024 / 1,280 / 2,048 threads; two matrix heights; and the switches that override a default, each
// alone and a few together. The values compared are the ones a GPU gets: the one-token GEMV's reads ahead, the GEMVs'
// rows by thread count (one token and 2-8 rows), the register files, the W8 tile's values, and the experts' (the
// per-tile rows a sub-group, moe_gemm's column groups and register file; Phase 2 item 3). No GPU needed.
//   .\build.ps1 tests\test_gemm_params.cpp; .\bin\test_gemm_params.exe   (ALL OK)
#include "../zero/gemm/kind_defaults.h"
#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

static int fails = 0, cases = 0;

// A kind's real hardware (zero/gemm/kind.h's IDs): integrated, 8-lane sub-groups, a Max by name
struct Hw {
  const char* what;
  uint32_t id;
  bool igpu, sg8, xehpc;
};

// The switches a default yields to, as the engine reads them (unset: -1 / "" / false)
struct Env {
  const char* what = "none";
  int gemv_db = -1, gemv_pf = -1;  // ARC_GEMV_DB, ARC_GEMV_PF (0 / 1)
  int gv_probe = 0;                // ARC_GV_PROBE (1 / 2)
  int gemv_deep = 0;               // ARC_GEMV_DEEP (2..16)
  int gemv_wave = -1;              // ARC_GEMV_WAVE (0 / 1)
  bool wave_mt_off = false;        // ARC_GEMV_WAVE_MT=0
  bool gvrows = false;             // ARC_GVROWS set
  bool xmx_try = false;            // ARC_XMX_TRY set
  std::string mt_grf, gemm_grf;    // ARC_GEMV_MT_GRF, ARC_GEMM_GRF ("128" / "256")
  int gemm_cg = 0, gemm_tm = 0;    // ARC_GEMM_CG (1 / 2 / 4 / other), ARC_GEMM_TM (16 / 32 / other)
  int gemm_split = -1, gemm_rg = 0, gemm_wgy = -1;  // ARC_GEMM_SPLIT, ARC_GEMM_RG, ARC_GEMM_WGY (set: >= 0 / > 0)
  bool wgy_set = false;
  int moe_gr_gu = 0, moe_gr_dn = 0, moe_cg = 0;  // ARC_MOE_GR_GU, ARC_MOE_GR_DN, ARC_MOE_CG (0: unset)
  std::string moe_grf;                           // ARC_MOE_GRF ("128" / "256")
};

struct Got {
  int pf, t1_threads, mt_threads, t1_round;
  bool grf128, mt_grf256, gemm_grf256;
  int tm, cg, split_sb, rgroup, wgy_max;
  int moe_gu, moe_dn, moe_cg;  // the experts' per-tile rows (gate / up, one token's down) and moe_gemm's CG
  int moe_hc_gr_gu_2p, moe_hc_rl_dn, moe_hc_rl_gu_1p;
  bool moe_grf256;             // moe_gemm's tiles in 256 registers
  bool operator==(const Got& o) const {
    return pf == o.pf && t1_threads == o.t1_threads && mt_threads == o.mt_threads && t1_round == o.t1_round &&
           grf128 == o.grf128 && mt_grf256 == o.mt_grf256 && gemm_grf256 == o.gemm_grf256 && tm == o.tm && cg == o.cg &&
           split_sb == o.split_sb && rgroup == o.rgroup && wgy_max == o.wgy_max && moe_gu == o.moe_gu &&
           moe_dn == o.moe_dn && moe_cg == o.moe_cg && moe_hc_gr_gu_2p == o.moe_hc_gr_gu_2p &&
           moe_hc_rl_dn == o.moe_hc_rl_dn && moe_hc_rl_gu_1p == o.moe_hc_rl_gu_1p &&
           moe_grf256 == o.moe_grf256;
  }
};
// (the experts' switches' own parts: clamped as plan_experts reads them)
static int moe_gu_env(const Env& e) { return e.moe_gr_gu ? std::clamp(e.moe_gr_gu, 1, 8) : 0; }
static int moe_dn_env(const Env& e) { return e.moe_gr_dn ? std::clamp(e.moe_gr_dn, 1, 8) : 0; }
static int moe_cg_env(const Env& e) { return e.moe_cg ? std::clamp(e.moe_cg, 1, 4) : 0; }

// the switches' own parts, the same before and after (they read the switch, then a default)
static int cg_env(const Env& e, int N) {  // tile_cg_for with ARC_GEMM_CG set: on any GPU (asked)
  const int c = e.gemm_cg == 1 || e.gemm_cg == 2 || e.gemm_cg == 4 ? e.gemm_cg : 1;
  return (N / 16) % c == 0 ? c : 1;
}
static int tm_env(const Env& e) { return e.gemm_tm == 16 || e.gemm_tm == 32 ? e.gemm_tm : 16; }
static bool mt_grf256(const Env& e, bool grf128) {
  if (e.mt_grf == "128") return false;
  return !(grf128 && e.mt_grf != "256");
}
static bool gemm_grf256(const Env& e, bool grf128) {
  if (e.gemm_grf == "128") return false;
  return !(grf128 && e.gemm_grf != "256");
}
static int pf_kind(const Env& e, bool db_default, bool on_default) {  // gemv_pf_kind's switches
  if (e.gemv_deep >= 2 && e.gv_probe != 2) return 3;
  const bool probe = e.gv_probe != 0, pf_set = e.gemv_pf >= 0;
  const bool db = !probe && (e.gemv_db < 0 ? (db_default && !pf_set) : e.gemv_db == 1);
  const bool on = e.gemv_pf < 0 ? on_default : e.gemv_pf == 1;
  return db ? 1 : on ? 2 : 0;
}

// Before: the expressions of the traits (switches.h, 2026-12-04 main 7081c443; xe2: the xe2_ switches on)
static Got before(const Hw& h, bool xmx, bool moe, int threads, int N, const Env& e) {
  const bool xe2 = true;
  Got g{};
  const bool rules = xmx && !h.sg8 && !h.igpu;
  // (Alchemist's dense models read a window ahead since 2026-12-13, its MoE models too since 2026-12-27)
  const bool alch = gemm::kind_of(h.id, h.igpu, h.xehpc, h.sg8) == gemm::Kind::XeHPG;
  g.pf = pf_kind(e, (rules && !moe) || alch, rules || alch);
  const bool wave = e.gemv_wave < 0 ? rules : e.gemv_wave == 1;
  const int gt = wave ? threads : 0;
  const bool xehpc_on = !h.igpu && !h.sg8 && h.xehpc;
  const bool bseries = gemm::kind_of(h.id, h.igpu, h.xehpc, h.sg8) == gemm::Kind::Xe2HPG;
  const bool t1280 = !h.igpu && xmx && !h.sg8 && !xehpc_on && threads > 0 && threads <= 1280;
  g.t1_threads = e.gvrows || xehpc_on || (e.gemv_wave < 0 && t1280) ? 0 : gt;
  g.mt_threads = e.wave_mt_off ? 0 : gt;
  g.grf128 = xe2 && (!h.sg8 || e.xmx_try);
  g.mt_grf256 = mt_grf256(e, g.grf128);
  g.gemm_grf256 = gemm_grf256(e, g.grf128);
  g.cg = e.gemm_cg ? cg_env(e, N) : ((xe2 && (N / 16) % 1 == 0) ? 1 : 1);
  g.tm = e.gemm_tm ? tm_env(e) : 16;
  g.split_sb = e.gemm_split >= 0 ? std::clamp(e.gemm_split, 0, 4096) : 17;
  g.rgroup = e.gemm_rg ? std::max(1, e.gemm_rg) : 4;
  g.wgy_max = e.wgy_set ? e.gemm_wgy : 8;
  // (the experts' defaults before 2026-12-05: engine_moe.h's xehpc_on expressions and switches.h xe2_moe_grf)
  g.moe_gu = moe_gu_env(e) ? moe_gu_env(e) : xehpc_on ? 4 : 1;
  g.moe_dn = moe_dn_env(e) ? moe_dn_env(e) : xehpc_on ? 8 : 4;
  g.moe_cg = moe_cg_env(e) ? moe_cg_env(e) : xehpc_on ? 4 : 1;
  g.moe_hc_gr_gu_2p = bseries && threads > 0 && threads < 1280 ? 0 : bseries ? 4 : 0;
  g.moe_hc_rl_dn = g.moe_hc_gr_gu_2p;
  if (bseries && threads == 1024) g.moe_hc_gr_gu_2p = 8, g.moe_hc_rl_dn = 2;  // (a Pro B50, #303)
  g.moe_hc_rl_gu_1p = bseries ? 4 : 0;
  // (one token's rows by rounds, 2026-12-31: the B-series, Lunar and Panther Lake)
  g.t1_round = (bseries && threads > 0) || h.id == 0x64A0 || h.id == 0xB080 ? 2 : 0;
  // (Lunar and Panther Lake: the B50's rows, 2026-12-26)
  if (h.id == 0x64A0 || h.id == 0xB080) g.moe_hc_gr_gu_2p = 8, g.moe_hc_rl_dn = 2, g.moe_hc_rl_gu_1p = 4;
  const bool moe128 = !e.moe_grf.empty() ? e.moe_grf == "128" : (!h.igpu && xmx && !h.sg8 && !xehpc_on);
  g.moe_grf256 = !(xe2 && moe128);
  return g;
}
// After: the kind's entry, read the way the engine's helpers and plan_tile read it now
static Got after(const Hw& h, bool xmx, bool moe, int threads, int N, const Env& e) {
  const bool xe2 = true;
  const gemm::Kind k = gemm::kind_of(h.id, h.igpu, h.xehpc, h.sg8);
  const gemm::GpuDefaults d = gemm::defaults_for(k, xmx, threads, moe);
  Got g{};
  g.pf = pf_kind(e, d.gemv_pf == 1, d.gemv_pf != 0);
  const bool wave = e.gemv_wave < 0 ? d.gemv_wave : e.gemv_wave == 1;
  const int gt = wave ? threads : 0;
  g.t1_threads = e.gvrows || d.t1_by_type < 0 || (e.gemv_wave < 0 && d.t1_by_type > 0) ? 0 : gt;
  g.mt_threads = e.wave_mt_off ? 0 : gt;
  g.grf128 = xe2 && (d.grf128 || e.xmx_try);
  g.mt_grf256 = mt_grf256(e, g.grf128);
  g.gemm_grf256 = gemm_grf256(e, g.grf128);
  const int cg_def = d.tile_cg > 0 && (N / 16) % d.tile_cg == 0 ? d.tile_cg : 1;
  g.cg = e.gemm_cg ? cg_env(e, N) : cg_def;
  g.tm = e.gemm_tm ? tm_env(e) : d.tile_tm;
  const int sk_env = e.gemm_split >= 0 ? std::clamp(e.gemm_split, 0, 4096) : -1;
  g.split_sb = sk_env >= 0 ? sk_env : d.tile_split_sb;
  const int rg_env = e.gemm_rg ? std::max(1, e.gemm_rg) : 0;
  g.rgroup = rg_env > 0 ? rg_env : d.tile_rgroup;
  g.wgy_max = e.wgy_set ? e.gemm_wgy : d.tile_wgy_max;
  // (plan_experts and moe_gemm_grf, zero/gemm/strategies/expert.h)
  g.moe_gu = moe_gu_env(e) ? moe_gu_env(e) : d.moe_gr_gu;
  g.moe_dn = moe_dn_env(e) ? moe_dn_env(e) : d.moe_gr_dn;
  g.moe_cg = moe_cg_env(e) ? moe_cg_env(e) : d.moe_cg;
  g.moe_hc_gr_gu_2p = d.moe_hc_gr_gu_2p;
  g.moe_hc_rl_dn = d.moe_hc_rl_dn;
  g.moe_hc_rl_gu_1p = d.moe_hc_rl_gu_1p;
  g.t1_round = d.gemv_round;
  const bool moe128 = !e.moe_grf.empty() ? e.moe_grf == "128" : d.moe_grf128;
  g.moe_grf256 = !(xe2 && moe128);
  return g;
}

static Env env(const char* what) { Env e; e.what = what; return e; }

int main() {
  const Hw hws[] = {
      {"Iris Xe (Tiger Lake)", 0x9A49, true, true, false},  {"DG1 (discrete Xe-LP)", 0x4905, false, true, false},
      {"Meteor Lake 125H", 0x7D55, true, true, false},      {"Arrow Lake-H 140T", 0x7D51, true, true, false},
      {"Lunar Lake 140V", 0x64A0, true, false, false},      {"Panther Lake B390", 0xB080, true, false, false},
      {"A770", 0x56A0, false, true, false},                 {"B580", 0xE20B, false, false, false},
      {"Pro B60 / B65 (1,280 threads)", 0xE211, false, false, false}, {"Pro B70", 0xE223, false, false, false},
      {"Data Center GPU Max", 0x0BD5, false, false, true},  {"unknown discrete, 16 lanes", 0x1234, false, false, false},
  };
  std::vector<Env> envs;
  envs.push_back(env("none"));
  { Env e = env("ARC_GEMV_DB=0"); e.gemv_db = 0; envs.push_back(e); }
  { Env e = env("ARC_GEMV_DB=1"); e.gemv_db = 1; envs.push_back(e); }
  { Env e = env("ARC_GEMV_PF=0"); e.gemv_pf = 0; envs.push_back(e); }
  { Env e = env("ARC_GEMV_PF=1"); e.gemv_pf = 1; envs.push_back(e); }
  { Env e = env("ARC_GV_PROBE=1"); e.gv_probe = 1; envs.push_back(e); }
  { Env e = env("ARC_GEMV_DEEP=4"); e.gemv_deep = 4; envs.push_back(e); }
  { Env e = env("ARC_GEMV_DEEP=4 ARC_GV_PROBE=2"); e.gemv_deep = 4, e.gv_probe = 2; envs.push_back(e); }
  { Env e = env("ARC_GEMV_WAVE=0"); e.gemv_wave = 0; envs.push_back(e); }
  { Env e = env("ARC_GEMV_WAVE=1"); e.gemv_wave = 1; envs.push_back(e); }
  { Env e = env("ARC_GEMV_WAVE_MT=0"); e.wave_mt_off = true; envs.push_back(e); }
  { Env e = env("ARC_GVROWS=1"); e.gvrows = true; envs.push_back(e); }
  { Env e = env("ARC_XMX_TRY=1"); e.xmx_try = true; envs.push_back(e); }
  { Env e = env("ARC_GEMV_MT_GRF=128"); e.mt_grf = "128"; envs.push_back(e); }
  { Env e = env("ARC_GEMV_MT_GRF=256"); e.mt_grf = "256"; envs.push_back(e); }
  { Env e = env("ARC_GEMM_GRF=128"); e.gemm_grf = "128"; envs.push_back(e); }
  { Env e = env("ARC_GEMM_GRF=256"); e.gemm_grf = "256"; envs.push_back(e); }
  { Env e = env("ARC_GEMM_CG=2"); e.gemm_cg = 2; envs.push_back(e); }
  { Env e = env("ARC_GEMM_CG=4"); e.gemm_cg = 4; envs.push_back(e); }
  { Env e = env("ARC_GEMM_CG=3 (not supported)"); e.gemm_cg = 3; envs.push_back(e); }
  { Env e = env("ARC_GEMM_TM=32"); e.gemm_tm = 32; envs.push_back(e); }
  { Env e = env("ARC_GEMM_TM=24 (not supported)"); e.gemm_tm = 24; envs.push_back(e); }
  { Env e = env("ARC_GEMM_SPLIT=0"); e.gemm_split = 0; envs.push_back(e); }
  { Env e = env("ARC_GEMM_SPLIT=8"); e.gemm_split = 8; envs.push_back(e); }
  { Env e = env("ARC_GEMM_RG=2"); e.gemm_rg = 2; envs.push_back(e); }
  { Env e = env("ARC_GEMM_WGY=2"); e.gemm_wgy = 2, e.wgy_set = true; envs.push_back(e); }
  { Env e = env("ARC_GEMM_WGY=0"); e.gemm_wgy = 0, e.wgy_set = true; envs.push_back(e); }
  { Env e = env("ARC_GEMV_WAVE=1 ARC_GEMV_DB=0 ARC_GEMM_CG=2"); e.gemv_wave = 1, e.gemv_db = 0, e.gemm_cg = 2; envs.push_back(e); }
  { Env e = env("ARC_GEMV_PF=0 ARC_GEMV_WAVE=0 ARC_XMX_TRY=1"); e.gemv_pf = 0, e.gemv_wave = 0, e.xmx_try = true; envs.push_back(e); }
  { Env e = env("ARC_MOE_GR_GU=2"); e.moe_gr_gu = 2; envs.push_back(e); }
  { Env e = env("ARC_MOE_GR_GU=12 (clamped)"); e.moe_gr_gu = 12; envs.push_back(e); }
  { Env e = env("ARC_MOE_GR_DN=1"); e.moe_gr_dn = 1; envs.push_back(e); }
  { Env e = env("ARC_MOE_CG=2"); e.moe_cg = 2; envs.push_back(e); }
  { Env e = env("ARC_MOE_CG=9 (clamped)"); e.moe_cg = 9; envs.push_back(e); }
  { Env e = env("ARC_MOE_GRF=128"); e.moe_grf = "128"; envs.push_back(e); }
  { Env e = env("ARC_MOE_GRF=256"); e.moe_grf = "256"; envs.push_back(e); }
  { Env e = env("ARC_MOE_GR_GU=4 ARC_MOE_GR_DN=8 ARC_MOE_CG=4 ARC_MOE_GRF=256"); e.moe_gr_gu = 4, e.moe_gr_dn = 8, e.moe_cg = 4, e.moe_grf = "256"; envs.push_back(e); }
  for (const Hw& h : hws) {
    int bad = 0, n = 0;
    for (int xmx = 0; xmx < 2; ++xmx)  // (0: no DPAS offered, as ARC_NO_XMX=1 makes it)
      for (int moe = 0; moe < 2; ++moe)
        for (int threads : {0, 1024, 1280, 2048})
          for (int N : {4096, 2064})  // (2064: 129 column groups, which 2 and 4 do not divide)
            for (const Env& e : envs) {
              const Got a = before(h, xmx, moe, threads, N, e), b = after(h, xmx, moe, threads, N, e);
              ++n, ++cases;
              if (!(a == b)) {
                if (++bad <= 4)
                  printf("FAIL %s: dpas %d moe %d threads %d N %d, %s: before pf %d t1 %d mt %d grf128 %d tile %d/%d, "
                         "after pf %d t1 %d mt %d grf128 %d tile %d/%d\n",
                         h.what, xmx, moe, threads, N, e.what, a.pf, a.t1_threads, a.mt_threads, (int)a.grf128, a.tm,
                         a.cg, b.pf, b.t1_threads, b.mt_threads, (int)b.grf128, b.tm, b.cg);
              }
            }
    const gemm::Kind k = gemm::kind_of(h.id, h.igpu, h.xehpc, h.sg8);
    printf("%s %-32s %-12s %d / %d cases equal\n", bad ? "FAIL" : "ok  ", h.what, gemm::kind_name(k), n - bad, n);
    fails += bad;
  }
  printf("(%zu switch settings: none and each override, alone and together; DPAS on and off, ARC_NO_XMX's case)\n",
         envs.size());
  printf(fails ? "%d of %d FAILED\n" : "ALL OK (%d cases)\n", fails ? fails : cases, cases);
  return fails ? 1 : 0;
}
