// The shared GEMM layer's GPU kinds (zero/gemm/kind.h): one device ID a kind, DG1 and the 140T included, and the
// traits only for an ID the table does not know. No GPU needed.
//   .\build.ps1 tests\test_gemm_kind.cpp; .\bin\test_gemm_kind.exe   (ALL OK)
#include "../zero/gemm/kind.h"
#include "../zero/gemm/kind_defaults.h"
#include <cstdio>
#include <cstring>

static int fails = 0;
static void check(const char* what, uint32_t id, bool igpu, bool hpc, bool sg8, gemm::Kind want) {
  const gemm::Kind got = gemm::kind_of(id, igpu, hpc, sg8);
  const bool ok = got == want;
  printf("%s %-44s 0x%04X -> %s%s%s\n", ok ? "ok  " : "FAIL", what, id, gemm::kind_name(got), ok ? "" : ", want ",
         ok ? "" : gemm::kind_name(want));
  fails += !ok;
}

int main() {
  using K = gemm::Kind;
  check("Iris Xe (Tiger Lake)", 0x9A49, true, false, true, K::XeLP);
  check("UHD 770 (Raptor Lake)", 0xA780, true, false, true, K::XeLP);
  check("DG1 (discrete Xe-LP, 8 lanes)", 0x4905, false, false, true, K::XeLP);
  check("Meteor Lake 125H", 0x7D55, true, false, true, K::XeLPG);
  check("Arrow Lake-S", 0x7D67, true, false, true, K::XeLPG);
  check("Arrow Lake-H 140T", 0x7D51, true, false, true, K::XeLPGPlus);
  check("Arrow Lake-H 140T, XMX off (traits alike)", 0x7DD1, true, false, true, K::XeLPGPlus);
  check("Lunar Lake 140V", 0x64A0, true, false, false, K::Xe2LPG);
  check("Lunar Lake, 8 lanes said (ID wins)", 0x6420, true, false, true, K::Xe2LPG);
  check("Panther Lake B390", 0xB080, true, false, false, K::Xe3LPG);
  check("A770", 0x56A0, false, false, true, K::XeHPG);
  check("A380", 0x56A5, false, false, true, K::XeHPG);
  check("B580", 0xE20B, false, false, false, K::Xe2HPG);
  check("Pro B70", 0xE223, false, false, false, K::Xe2HPG);
  check("Data Center GPU Max (ID)", 0x0BD5, false, false, false, K::XeHPC);
  check("Data Center GPU Max (by name)", 0x1234, false, true, false, K::XeHPC);
  check("unknown discrete, 8 lanes", 0x1234, false, false, true, K::XeHPG);
  check("unknown discrete, 16 lanes", 0x1234, false, false, false, K::Xe2HPG);
  check("unknown iGPU", 0x1234, true, false, true, K::XeLP);
  check("no ID read (0), iGPU", 0, true, false, true, K::XeLP);
  // every kind has a label of its own
  for (int a = 0; a < (int)K::Count; ++a)
    for (int b = a + 1; b < (int)K::Count; ++b)
      if (!strcmp(gemm::kind_name((K)a), gemm::kind_name((K)b))) { printf("FAIL two kinds, one label\n"); ++fails; }
  // the defaults that go by the card's threads or kind (2026-12-12): the fast gate / up's row groups for every expert
  // type up to 1,280 threads of the B-series, Alchemist's dense rows, the 140T's register file
  const auto def = [](const char* what, bool ok) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    fails += !ok;
  };
  const auto d = [](K k, int threads) { return gemm::defaults_for(k, true, threads, false); };
  def("B60 (1,280 threads): R 4 for every type", d(K::Xe2HPG, 1280).moe_hc_rl_gu_any);
  def("B70 (2,048 threads): not", !d(K::Xe2HPG, 2048).moe_hc_rl_gu_any && d(K::Xe2HPG, 2048).moe_hc_rl_gu_1p == 4);
  def("B-series, threads not known: not", !d(K::Xe2HPG, 0).moe_hc_rl_gu_any);
  def("precise expert forms start at 1,280 threads",
      d(K::Xe2HPG, 1024).moe_hc_gr_gu_2p == 0 && d(K::Xe2HPG, 1024).moe_hc_rl_dn == 0 &&
          d(K::Xe2HPG, 1280).moe_hc_gr_gu_2p == 4 && d(K::Xe2HPG, 1280).moe_hc_rl_dn == 4 &&
          d(K::Xe2HPG, 2048).moe_hc_gr_gu_2p == 4 && d(K::Xe2HPG, 2048).moe_hc_rl_dn == 4);
  def("fast gate / up expert form stays 4 at every thread count",
      d(K::Xe2HPG, 0).moe_hc_rl_gu_1p == 4 && d(K::Xe2HPG, 1024).moe_hc_rl_gu_1p == 4 &&
          d(K::Xe2HPG, 1280).moe_hc_rl_gu_1p == 4 && d(K::Xe2HPG, 2048).moe_hc_rl_gu_1p == 4);
  def("Xe2HPG unknown thread count keeps precise expert forms",
      d(K::Xe2HPG, 0).moe_hc_gr_gu_2p == 4 && d(K::Xe2HPG, 0).moe_hc_rl_dn == 4);
  def("the prompt's moe_rg on XMX and folded on the B-series and Xe3-LPG only",
      d(K::Xe2HPG, 1280).moe_rg_xmx && d(K::Xe2HPG, 1280).moe_rg_fold && d(K::Xe3LPG, 0).moe_rg_xmx &&
          d(K::Xe3LPG, 0).moe_rg_fold && d(K::Xe3LPG, 0).moe_rg_kq && d(K::Xe3LPG, 0).hc_upmix &&
          !d(K::Xe2LPG, 0).moe_rg_xmx && !d(K::Xe2LPG, 0).moe_rg_fold && !d(K::XeLPG, 896).moe_rg_xmx &&
          !d(K::XeLPG, 896).moe_rg_fold && !d(K::XeHPG, 4096).moe_rg_xmx);
  def("2 rows on Alchemist only", d(K::XeHPG, 4096).gemv_v_rows == 2 && d(K::Xe2HPG, 1280).gemv_v_rows == 0 &&
                                      d(K::XeLPG, 896).gemv_v_rows == 0);
  def("the one-token GEMV at 256 on the 140T only",
      d(K::XeLPGPlus, 1024).gemv_grf256 && !d(K::XeLPG, 896).gemv_grf256 && !d(K::XeHPG, 4096).gemv_grf256);
  def("the rotary table on Alchemist and the B-series, not on the iGPUs",
      d(K::XeHPG, 4096).rope_tab && d(K::Xe2HPG, 1280).rope_tab && d(K::Xe2HPG, 2048).rope_tab &&
          !d(K::XeLPG, 896).rope_tab && !d(K::XeLPGPlus, 1024).rope_tab && !d(K::Xe3LPG, 0).rope_tab);
  def("hc_down1 without its last work-group on the B-series above 1,280 threads only",
      d(K::Xe2HPG, 2048).hc_down_wave && !d(K::Xe2HPG, 1280).hc_down_wave && !d(K::Xe2HPG, 1024).hc_down_wave &&
          !d(K::Xe2HPG, 0).hc_down_wave && !d(K::XeHPG, 4096).hc_down_wave && !d(K::XeLPG, 896).hc_down_wave);
  def("Inkling's GEMV window ahead and 3 keys at a time on Alchemist, the other kinds' as before",
      d(K::XeHPG, 4096).ink_gemv_pf == 1 && d(K::XeHPG, 4096).ink_dec_kb == 3 &&
          d(K::Xe2HPG, 2048).ink_gemv_pf == d(K::Xe2HPG, 2048).gemv_pf && d(K::Xe2HPG, 2048).ink_dec_kb == 4 &&
          d(K::XeLPG, 896).ink_gemv_pf == d(K::XeLPG, 896).gemv_pf && d(K::XeLPG, 896).ink_dec_kb == 4);
  def("the GEMV's window ahead on Alchemist's dense models, not its MoE models or the iGPUs",
      d(K::XeHPG, 4096).gemv_pf == 1 && gemm::defaults_for(K::XeHPG, true, 4096, true).gemv_pf == 0 &&
          d(K::Xe2HPG, 2048).gemv_pf == 1 && gemm::defaults_for(K::Xe2HPG, true, 2048, true).gemv_pf == 2 &&
          d(K::XeLPG, 896).gemv_pf == 0 && d(K::XeLPGPlus, 1024).gemv_pf == 0);
  def("same_tp_die accepts identical PCI device IDs",
      gemm::same_tp_die(0xE212, 0xE212) && gemm::same_tp_die(0x56A0, 0x56A0) && gemm::same_tp_die(0, 0));
  def("same_tp_die accepts mixed BMG-G21 cards (B60/B50/B580/B570)",
      gemm::same_tp_die(0xE211, 0xE212) && gemm::same_tp_die(0xE20B, 0xE212) &&
          gemm::same_tp_die(0xE212, 0xE20C));
  def("same_tp_die accepts mixed BMG-G31 cards (B65/B70)", gemm::same_tp_die(0xE222, 0xE223));
  def("same_tp_die rejects cross-die Battlemage cards (G21 vs G31)",
      !gemm::same_tp_die(0xE211, 0xE223) && !gemm::same_tp_die(0xE212, 0xE223));
  def("same_tp_die rejects cross-architecture and zero/non-matching pairs",
      !gemm::same_tp_die(0xE211, 0x56A0) && !gemm::same_tp_die(0xE212, 0x7D55) &&
          !gemm::same_tp_die(0xE211, 0));
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
