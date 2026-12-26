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
  def("a B50's (1,024 threads) one-token rows: 8 gate / up in two passes, 2 groups down",
      d(K::Xe2HPG, 1024).moe_hc_gr_gu_2p == 8 && d(K::Xe2HPG, 1024).moe_hc_rl_dn == 2 &&
          !d(K::XeHPG, 1024).moe_hc_gr_gu_2p && !d(K::XeHPG, 1024).moe_hc_rl_dn);
  def("precise expert forms of 4 start at 1,280 threads",
      d(K::Xe2HPG, 1152).moe_hc_gr_gu_2p == 0 && d(K::Xe2HPG, 1152).moe_hc_rl_dn == 0 &&
          d(K::Xe2HPG, 1280).moe_hc_gr_gu_2p == 4 && d(K::Xe2HPG, 1280).moe_hc_rl_dn == 4 &&
          d(K::Xe2HPG, 2048).moe_hc_gr_gu_2p == 4 && d(K::Xe2HPG, 2048).moe_hc_rl_dn == 4);
  def("the precise one-token rows of 8 down, 2 groups gate / up: 1,280 threads only",
      d(K::Xe2HPG, 1280).moe_hc_gr_dn_2p == 8 && d(K::Xe2HPG, 1280).moe_hc_rl_gu_2p == 2 &&
          !d(K::Xe2HPG, 1024).moe_hc_gr_dn_2p && !d(K::Xe2HPG, 2048).moe_hc_gr_dn_2p &&
          !d(K::Xe2HPG, 2048).moe_hc_rl_gu_2p && !d(K::Xe2HPG, 0).moe_hc_gr_dn_2p &&
          !d(K::XeHPG, 1280).moe_hc_gr_dn_2p);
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
  def("the DeltaNet's products made ahead on the B-series only, in pieces of 2,048",
      d(K::Xe2HPG, 1280).gdn_ahead == 2048 && d(K::Xe2HPG, 2048).gdn_ahead == 2048 && !d(K::Xe3LPG, 0).gdn_ahead &&
          !d(K::Xe2LPG, 0).gdn_ahead && !d(K::XeHPG, 4096).gdn_ahead && !d(K::XeLPG, 896).gdn_ahead &&
          !d(K::XeLPGPlus, 1024).gdn_ahead && !d(K::XeLP, 0).gdn_ahead && !d(K::XeHPC, 0).gdn_ahead);
  bool f32x_rest = false;
  for (int k = 0; k < (int)K::Count; ++k) f32x_rest = f32x_rest || ((K)k != K::Xe2HPG && d((K)k, 0).f32_xmx);
  def("a prompt chunk's f32 products on XMX on the B-series only (2026-12-24)",
      d(K::Xe2HPG, 1024).f32_xmx && d(K::Xe2HPG, 2048).f32_xmx && !f32x_rest);
  bool one_rest = gemm::defaults_for(K::Xe2HPG, false, 1024, true).moe_one_fast ||
                  gemm::defaults_for(K::Xe2HPG, false, 1280, true).moe_one_fast;
  for (int k = 0; k < (int)K::Count; ++k) one_rest = one_rest || ((K)k != K::Xe2HPG && d((K)k, 1280).moe_one_fast);
  for (int th : {0, 1152, 2048}) one_rest = one_rest || d(K::Xe2HPG, th).moe_one_fast;
  def("Qwen4's fast mode: the experts with one scale a column and a token on a B50, B580 and B60 only",
      d(K::Xe2HPG, 1024).moe_one_fast && d(K::Xe2HPG, 1280).moe_one_fast && !one_rest);
  bool prec_rest = gemm::defaults_for(K::Xe2HPG, false, 1024, true).precise_one ||
                   gemm::defaults_for(K::Xe2HPG, false, 1280, true).precise_one;
  for (int k = 0; k < (int)K::Count; ++k)
    if ((K)k != K::Xe2HPG && (K)k != K::XeHPG)
      prec_rest = prec_rest || d((K)k, 1280).precise_one || d((K)k, 4096).precise_one;
  for (int th : {0, 1152, 2048}) prec_rest = prec_rest || d(K::Xe2HPG, th).precise_one;
  bool prec_alch = true;
  for (int th : {0, 1024, 1280, 3584, 4096}) prec_alch = prec_alch && d(K::XeHPG, th).precise_one;
  def("Qwen4's precise mode with one-scale experts and two weight planes: B50, B580, B60 "
      "and every Alchemist card with DPAS",
      d(K::Xe2HPG, 1024).precise_one && d(K::Xe2HPG, 1280).precise_one && prec_alch && !prec_rest &&
          !gemm::defaults_for(K::XeHPG, false, 4096, false).precise_one &&
          !gemm::defaults_for(K::XeHPG, false, 1024, false).precise_one);
  bool one_dn = false;
  for (int k = 0; k < (int)K::Count; ++k)
    if ((K)k != K::XeHPG) one_dn = one_dn || d((K)k, 4096).hc_w8_one || d((K)k, 1280).hc_w8_one;
  bool one_alch = true;
  for (int th : {0, 1024, 1280, 3584, 4096}) one_alch = one_alch && d(K::XeHPG, th).hc_w8_one;
  def("Qwen4's fast mode: the mixers' down projection in one pass on every Alchemist card with DPAS (2026-12-25)",
      one_alch && !one_dn && !gemm::defaults_for(K::XeHPG, false, 4096, true).hc_w8_one &&
          !gemm::defaults_for(K::XeHPG, false, 1024, false).hc_w8_one);
  bool others = false;
  for (int k = 0; k < (int)K::Count; ++k)
    if ((K)k != K::Xe2HPG)
      others = others || d((K)k, 0).vit_attn_xmx ||
               (d((K)k, 0).vit_xmx && (K)k != K::XeLPGPlus && (K)k != K::XeHPG);
  def("the encoders' XMX forms: both on the B-series; the products also on the 140T and Alchemist (2026-12-22)",
      d(K::Xe2HPG, 1024).vit_xmx && d(K::Xe2HPG, 2048).vit_xmx && d(K::Xe2HPG, 1280).vit_attn_xmx &&
          d(K::XeLPGPlus, 1024).vit_xmx && d(K::XeHPG, 4096).vit_xmx && !others);
  {  // (2026-12-18, release .05: the lean expert tile, H8_DENSE and MOE_GEMM_Q8's 1, the B-series with DPAS only;
     //  the lean tile also on Xe3-LPG since 2026-12-20; H8_DENSE also on Alchemist with DPAS since 2026-12-23)
    bool rest = false;
    for (int k = 0; k < (int)K::Count; ++k)
      if ((K)k != K::Xe2HPG)
        rest = rest || ((K)k != K::Xe3LPG && d((K)k, 0).moe_lean) ||
               ((K)k != K::XeHPG && d((K)k, 0).h8_dense) || d((K)k, 0).moe_gemm_q8 != 0;
    const gemm::GpuDefaults nod = gemm::defaults_for(K::Xe2HPG, false, 2048, false);
    const gemm::GpuDefaults nod_alch = gemm::defaults_for(K::XeHPG, false, 4096, false);
    def("the lean expert tile and MOE_GEMM_Q8=1 on the B-series; H8_DENSE on the B-series and Alchemist with DPAS",
        d(K::Xe2HPG, 1024).moe_lean && d(K::Xe2HPG, 2048).h8_dense && d(K::XeHPG, 4096).h8_dense &&
            d(K::Xe2HPG, 1280).moe_gemm_q8 == 1 && !rest &&
            !nod.moe_lean && !nod.h8_dense && !nod_alch.h8_dense && nod.moe_gemm_q8 == 0);
  }
  {  // (2026-12-18, release .06: the lean tile's Q8_0 form off everywhere; H8_DENSE for Inkling alone also on
     //  Alchemist, and the 140T since 2026-12-19; Inkling's deep expert prefetch off on Alchemist only; all with DPAS)
    bool q8 = false, ink = false, xd = false;
    for (int k = 0; k < (int)K::Count; ++k) {
      q8 = q8 || d((K)k, 0).moe_lean_q8;
      if ((K)k != K::Xe2HPG && (K)k != K::XeHPG && (K)k != K::XeLPGPlus) ink = ink || d((K)k, 0).h8_dense_ink;
      if ((K)k != K::XeHPG) xd = xd || d((K)k, 0).xdeep_off_ink;
    }
    const gemm::GpuDefaults nod = gemm::defaults_for(K::XeHPG, false, 4096, false);
    def("the lean Q8_0 form off by default; Inkling's H8_DENSE on the B-series, Alchemist and the 140T; its deep "
        "prefetch off on Alchemist",
        !q8 && !ink && !xd && d(K::Xe2HPG, 2048).h8_dense_ink && d(K::XeHPG, 4096).h8_dense_ink &&
            d(K::XeLPGPlus, 1024).h8_dense_ink && !gemm::defaults_for(K::XeLPGPlus, false, 1024, false).h8_dense_ink &&
            d(K::XeHPG, 4096).h8_dense && !nod.h8_dense && d(K::XeHPG, 4096).xdeep_off_ink && !nod.h8_dense_ink);
  }
  {  // (switch, --compare's choice, the kind's default, an encoder it holds for, DPAS offered)
    const auto m = gemm::encoder_xmx_mode;
    def("an encoder's XMX form: the kind's default for the encoders it was measured with, with DPAS only",
        m(-1, -1, true, true, true) == 1 && m(-1, -1, true, false, true) == 0 && m(-1, -1, false, true, true) == 0 &&
            m(-1, -1, true, true, false) == 0);
    def("an encoder's XMX form: the switch over the default, --compare over both",
        m(0, -1, true, true, true) == 0 && m(1, -1, false, false, true) == 1 && m(1, -1, false, false, false) == 0 &&
            m(2, -1, false, false, false) == 2 && m(-1, 0, true, true, true) == 0 && m(1, 0, true, true, true) == 0 &&
            m(2, 0, true, true, true) == 0 && m(0, 1, false, false, true) == 1 && m(2, 1, false, false, false) == 2 &&
            m(-1, 1, false, false, false) == 0);
  }
  def("the encoders' XMX attention, heads of 64: 256 registers on a B50 only",
      !d(K::Xe2HPG, 1024).vit_attn_grf128 && d(K::Xe2HPG, 1152).vit_attn_grf128 &&
          d(K::Xe2HPG, 1280).vit_attn_grf128 && d(K::Xe2HPG, 2048).vit_attn_grf128 &&
          d(K::Xe2HPG, 0).vit_attn_grf128 && d(K::Xe3LPG, 0).vit_attn_grf128);
  def("2 rows on Alchemist only", d(K::XeHPG, 4096).gemv_v_rows == 2 && d(K::Xe2HPG, 1280).gemv_v_rows == 0 &&
                                      d(K::XeLPG, 896).gemv_v_rows == 0);
  const auto sp = gemm::moe_tiles_spill_ok;
  def("expert tiles kept at 128 with a spill on the B-series: Inkling's 8, every model's gate / up of 100",
      sp(K::Xe2HPG, 8, true, true) && sp(K::Xe2HPG, 8, false, true) && sp(K::Xe2HPG, 100, true, true) &&
          sp(K::Xe2HPG, 100, true, false) && !sp(K::Xe2HPG, 100, false, true) && !sp(K::Xe2HPG, 100, false, false) &&
          !sp(K::Xe2HPG, 8, true, false) && !sp(K::Xe2HPG, 14, true, true) &&
          !sp(K::Xe3LPG, 100, true, true) && !sp(K::XeHPC, 8, true, true) && !sp(K::XeHPG, 100, true, true));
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
  def("Inkling's small prompt steps with a sub-group a row on Xe-LPG, the B-series and Alchemist",
      d(K::XeLPG, 896).ink_sg == 3 && d(K::XeLPGPlus, 1024).ink_sg == 0 && d(K::XeLP, 0).ink_sg == 0 &&
          d(K::XeHPG, 4096).ink_sg == 3 && d(K::Xe2HPG, 1280).ink_sg == 3 && d(K::Xe2HPG, 2048).ink_sg == 3 &&
          d(K::Xe3LPG, 0).ink_sg == 0);
  def("the two-pass experts' gate / up through decode + GEMM on Xe-LPG, the 140T, the 140V, Alchemist, the B-series",
      d(K::XeLPG, 896).moe_q2_gemm && d(K::XeLPGPlus, 1024).moe_q2_gemm && d(K::XeHPG, 4096).moe_q2_gemm &&
          d(K::Xe2HPG, 1280).moe_q2_gemm && d(K::Xe2LPG, 0).moe_q2_gemm && !d(K::Xe3LPG, 0).moe_q2_gemm &&
          !d(K::XeLP, 0).moe_q2_gemm);
  def("the two-pass experts' down without mins through decode + GEMM on the B-series and Alchemist only",
      d(K::Xe2HPG, 1280).moe_q2_down == 2 && d(K::Xe2HPG, 2048).moe_q2_down == 2 &&
          d(K::XeHPG, 4096).moe_q2_down == 2 && d(K::XeLPG, 896).moe_q2_down == 0 &&
          d(K::XeLPGPlus, 1024).moe_q2_down == 0 && d(K::Xe2LPG, 0).moe_q2_down == 0 &&
          d(K::Xe3LPG, 0).moe_q2_down == 0 && d(K::XeLP, 0).moe_q2_down == 0);
  def("the GEMV's window ahead on Alchemist's dense models, not its MoE models or the iGPUs",
      d(K::XeHPG, 4096).gemv_pf == 1 && gemm::defaults_for(K::XeHPG, true, 4096, true).gemv_pf == 0 &&
          d(K::Xe2HPG, 2048).gemv_pf == 1 && gemm::defaults_for(K::Xe2HPG, true, 2048, true).gemv_pf == 2 &&
          d(K::XeLPG, 896).gemv_pf == 0 && d(K::XeLPGPlus, 1024).gemv_pf == 0);
  def("hc_down at 128 registers on the 140T alone (2026-12-19)",
      d(K::XeLPGPlus, 1024).hc_down_grf128 && !d(K::XeLPG, 896).hc_down_grf128 && !d(K::XeHPG, 4096).hc_down_grf128 &&
          !d(K::Xe2HPG, 2048).hc_down_grf128 && !d(K::Xe3LPG, 0).hc_down_grf128 && !d(K::XeLP, 0).hc_down_grf128);
  def("32-token tiles for f32 activations on the 140T alone (2026-12-20)",
      d(K::XeLPGPlus, 1024).tile_tm_act32 == 32 && d(K::XeLPGPlus, 1024).tile_tm == 16 &&
          d(K::XeLPG, 896).tile_tm_act32 == 0 && d(K::XeHPG, 4096).tile_tm_act32 == 0 &&
          d(K::Xe2HPG, 2048).tile_tm_act32 == 0 && d(K::Xe2LPG, 0).tile_tm_act32 == 0 &&
          d(K::Xe3LPG, 0).tile_tm_act32 == 0 && d(K::XeLP, 0).tile_tm_act32 == 0);

  def("a verification pass's GDN gates fused on Alchemist and the 140T (2026-12-20)",
      d(K::XeHPG, 4096).gdn_spec_fuse && d(K::XeLPGPlus, 1024).gdn_spec_fuse && !d(K::XeLPG, 896).gdn_spec_fuse &&
          !d(K::Xe2HPG, 2048).gdn_spec_fuse && !d(K::Xe2LPG, 0).gdn_spec_fuse && !d(K::Xe3LPG, 0).gdn_spec_fuse &&
          !d(K::XeLP, 0).gdn_spec_fuse);
  def("hc_up1 quantizes its rows on Xe-LPG and the B-series (2026-12-19), Alchemist (2026-12-22)",
      d(K::XeLPG, 896).hc_up1_quant && d(K::Xe2HPG, 2048).hc_up1_quant && !d(K::XeLPGPlus, 1024).hc_up1_quant &&
          d(K::XeHPG, 4096).hc_up1_quant && !d(K::Xe3LPG, 0).hc_up1_quant && !d(K::XeLP, 0).hc_up1_quant);
  {
    bool rest = false;
    for (int k = 0; k < (int)K::Count; ++k)
      if ((K)k != K::XeHPG) rest = rest || d((K)k, 0).ze_unordered || gemm::ze_unordered_default((K)k);
    def("unordered kernel lists by default on Alchemist alone (2026-12-22)",
        d(K::XeHPG, 4096).ze_unordered && gemm::ze_unordered_default(K::XeHPG) && !rest);
  }
  def("one token's experts ahead: every type on Xe-LPG, Q4_K alone on the B-series (2026-12-19)",
      d(K::XeLPG, 896).moe_t1_ahead && !d(K::XeLPG, 896).moe_t1_ahead_q4k && !d(K::Xe2HPG, 2048).moe_t1_ahead &&
          d(K::Xe2HPG, 2048).moe_t1_ahead_q4k && !d(K::XeHPG, 4096).moe_t1_ahead_q4k &&
          !d(K::XeLPGPlus, 1024).moe_t1_ahead_q4k && !d(K::Xe3LPG, 0).moe_t1_ahead_q4k);
  def("the expert tile ahead on per-16 gate / up and the 2D down on the B-series alone (2026-12-19)",
      d(K::Xe2HPG, 2048).moe_tile_ahead_gu16 && d(K::Xe2HPG, 2048).moe_lean_dn2d &&
          !d(K::Xe2HPG, 2048).moe_tile_ahead &&
          !d(K::XeHPG, 4096).moe_tile_ahead_gu16 && !d(K::XeHPG, 4096).moe_lean_dn2d &&
          !d(K::XeLPG, 896).moe_tile_ahead_gu16 && !d(K::XeLPG, 896).moe_lean_dn2d && !d(K::Xe3LPG, 0).moe_lean_dn2d);
  {  // (2026-12-20: Xe3-LPG's lean expert tile, form a + b with the rows ahead, at 128 registers in every pass)
    const gemm::GpuDefaults nod = gemm::defaults_for(K::Xe3LPG, false, 0, false);
    def("the lean expert tile ahead at 128 registers on Xe3-LPG, the B-series' rule kept (2026-12-20)",
        d(K::Xe3LPG, 0).moe_lean && d(K::Xe3LPG, 0).moe_tile_ahead && !d(K::Xe3LPG, 0).moe_lean_dn2d && !nod.moe_lean &&
            gemm::moe_lean_grf128(K::Xe3LPG, true, false) && gemm::moe_lean_grf128(K::Xe3LPG, false, false) &&
            !gemm::moe_lean_grf128(K::Xe2HPG, true, false) && gemm::moe_lean_grf128(K::Xe2HPG, false, false) &&
            !d(K::XeHPG, 4096).moe_tile_ahead && !d(K::XeLPG, 896).moe_tile_ahead && !d(K::Xe2LPG, 0).moe_lean);
  }
  {  // (ARC_BATCH's default: zrt::batch_default_kind's rule)
    using M = gemm::Kmd;
    def("kernels recorded by default: Alchemist, the 140T, and every kind under Linux's i915 (2026-12-23)",
        gemm::batch_default(K::XeLPG, true, false, M::I915) == 64 &&
            gemm::batch_default(K::XeLPG, true, false, M::Xe) == 0 &&
            gemm::batch_default(K::XeLPG, true, false, M::Other) == 0 &&
            gemm::batch_default(K::XeLPGPlus, true, true, M::Other) == 64 &&
            gemm::batch_default(K::XeHPG, false, true, M::Other) == 64 &&
            gemm::batch_default(K::XeHPG, false, true, M::Xe) == 64 &&
            gemm::batch_default(K::Xe2HPG, false, false, M::I915) == 64 &&
            gemm::batch_default(K::XeLP, true, true, M::I915) == 64 &&
            gemm::batch_default(K::XeLP, false, true, M::I915) == 64 &&
            gemm::batch_default(K::XeHPC, false, false, M::I915) == 64 &&
            gemm::batch_default(K::XeLP, true, true, M::Xe) == 0 &&
            gemm::batch_default(K::XeLP, true, true, M::Other) == 0 &&
            gemm::batch_default(K::Xe2HPG, false, false, M::Xe) == 0 &&
            gemm::batch_default(K::Xe2LPG, true, false, M::Xe) == 0 &&
            gemm::batch_default(K::Xe3LPG, true, false, M::Xe) == 0);
  }
  def("hc_cnorm_vec on Xe-LPG, Alchemist and the B-series only (2026-12-23)",
      d(K::XeLPG, 896).hc_cnorm_vec && d(K::XeHPG, 4096).hc_cnorm_vec && d(K::Xe2HPG, 2048).hc_cnorm_vec &&
          !d(K::XeLPGPlus, 1024).hc_cnorm_vec && !d(K::Xe2LPG, 0).hc_cnorm_vec &&
          !d(K::Xe3LPG, 0).hc_cnorm_vec && !d(K::XeLP, 0).hc_cnorm_vec && !d(K::XeHPC, 0).hc_cnorm_vec);
  {
    bool other_tm = false;
    for (int k = 0; k < (int)K::Count; ++k)
      if ((K)k != K::XeHPG) other_tm = other_tm || d((K)k, 0).hc_upmix_tm != 0;
    def("hc_upmix_tm is 8 on Alchemist and 0 on every other kind (2026-12-23)",
        d(K::XeHPG, 4096).hc_upmix_tm == 8 && !other_tm);
  }
  {
    bool other_d2 = false;
    for (int k = 0; k < (int)K::Count; ++k)
      if ((K)k != K::XeHPG) other_d2 = other_d2 || d((K)k, 0).hc_down2;
    def("hc_down2 on Alchemist with DPAS only (2026-12-23)",
        d(K::XeHPG, 4096).hc_down2 && !gemm::defaults_for(K::XeHPG, false, 4096, false).hc_down2 && !other_d2);
  }
  {
    bool other_ux8 = false;
    for (int k = 0; k < (int)K::Count; ++k)
      if ((K)k != K::XeHPG) other_ux8 = other_ux8 || d((K)k, 0).hc_upmix_x8;
    def("hc_upmix_x8 on Alchemist with DPAS only (2026-12-23)",
        d(K::XeHPG, 4096).hc_upmix_x8 && !gemm::defaults_for(K::XeHPG, false, 4096, false).hc_upmix_x8 && !other_ux8);
  }
  {
    bool other_p64 = false;
    for (int k = 0; k < (int)K::Count; ++k)
      if ((K)k != K::XeHPG) other_p64 = other_p64 || d((K)k, 4096).gemv_pair64 != 0;
    def("gemv_pair64 at 4+ rows a sub-group on Alchemist only (2026-12-25)",
        d(K::XeHPG, 4096).gemv_pair64 == 4 && gemm::defaults_for(K::XeHPG, false, 4096, false).gemv_pair64 == 4 &&
            !other_p64);
  }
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
