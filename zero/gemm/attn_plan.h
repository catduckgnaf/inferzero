// The attention strategy's plain part (the prompt-attention tuning plan's step A, 2026-12-05): which kernel a Qwen
// model's attention runs, and with what values, from the GPU kind's entry (zero/gemm/kind_defaults.h KindAttn) and the
// switches. The Engine's part (zero/gemm/strategies/attn.h) builds the plan once an engine, and the route functions
// (engine_qwen.h layer_attn / qsa_attention / qsa_float_attention, engine.h attn_decode_rows, the XMX forms' set-up in
// zero/gemm/switches.h) only read it. A plain header without the runtime, so tests/test_attn_plan.cpp checks it
// against the expressions it replaced on any PC. Today's values on every kind, so the same kernels, options and
// launches as before, bit for bit. The float attention of Qwen3 dense and
// Nemotron-H has a plan of its own (float_attn.h); Inkling's attention (ink_attn) reads neither.
//
// ARC_ATTN_PLAN="route,key=value,...": the plan's values by hand, for sweeps (bench) and owners' tests. Every part is
// optional; a key set here wins over the older switches below. Route (prompt chunks of a plain causal int8 attention):
//   q8   attn_q8 on DP4a (as ARC_ATTN_FX=0 ARC_ATTN_XMX=0)
//   q8x  attn_q8 on XMX, its int8 dot products as DPAS (ARC_ATTN_FX=0 ARC_ATTN_XMX=1; 16-lane XMX only)
//   fx   attn_fx, flash attention on XMX (ARC_ATTN_FX=1; 16-lane XMX only; not bit-identical to attn_q8: KL)
//   ps   attn_ps, the head dims split over sub-groups (needs pns, phg, ptt, ptpw; bit-identical to attn_q8)
//   auto the GPU kind's choice (the same as no route)
// Keys: hs, tpw (attn_q8's q heads a sub-group and tokens a work-group), k4 (attn_q8 on DP4a: K's tile read as uint4,
// 0 / 1, bit-identical; 4 q heads a sub-group or more), buf (attn_q8's tile in 1 or 2 SLM buffers, bit-identical);
// pns, phg, ptt, ptpw, from (attn_ps); nt, nh,
// pf, pfd, grf, qre (attn_fx); gq (attn_fa's q heads a sub-group); fz (attn_fa's sub-groups a work-group, 1 / 2 / 4 /
// 8 / 16, bit-identical); fcomb (attn_fa's decode split combined by its last split, 0 / 1, no attn_combine launch);
// fgate (attn_fa's output gated and quantized in attn_fa, 0 / 1, no attn_gate_quant launch); on Inkling 2 gq, rows
// and grf are its prompt attention's (ink_attn_pp's q heads and rows a sub-group, bit-identical, and its registers);
// tile there: 16 keys a tile (ink_attn_pt, 0 off / 1 / 2 with V fetched ahead / 3 on 16-lane XMX, ink_attn_x; KL, not
// bit-identical);
// dsg, dsmax, dgrf, kw8 (the decode split's target
// sub-groups, keys a split at most, register file 128 / 256, 8-word K reads); qsl (QSA's decode split: 0 the earlier one,
// 1 over the seen tiles, 2 that with a check), qsh (a tensor shard's own target for that split, 0 off),
// rk (the f16 ring's keys a split, 0 the earlier form); ds, dslen, dsfrom (attn_dsplit: -1 the rules /
// 0 never / 1 every Qwen model, its keys a split, the position it starts at for fewer than 8 q heads a kv head).
// qfx: the sparse masks' prompt chunks (Qwen4 / Flash Next's fast mode) through attn_fxq, attn_fx with QSA's mask, on
// 16-lane XMX (0 / 1; the default 1 for Qwen4 on the B-series, else 0; KL, not bit-identical), with attn_fx's nt, nh,
// pf, grf.
// The prep (AttnPrep, 2026-12-19): attn_prep as Qwen3.5 has it, 256-dim heads with NEOX RoPE on their first dims; any
// other head size, NORM RoPE, layers without RoPE or with a sliding window and a ring (Muse Glimmer: 128 dims, NORM,
// its sliding layers in rings, its full-attention layers without RoPE) take attn_prep sized to the model (-DPREP_HD,
// -DROPE_NORM, -DPREP_RING), and then attn_q8 and the decode kernels built for the head size, which take the window:
// attn_ps and the XMX forms are left out there until they are checked at other sizes (attn_fx has no window).
// A value the kernels cannot take is left out with a note. The older switches are its aliases and keep working, with a
// one-line note: ARC_QWEN_PS="pns,phg,ptt,tpw[,from]" (ps keys), ARC_ATTN_FX_WG="NT,NH" (nt, nh), ARC_ATTN_FA_GQ=n (gq)
#pragma once
#include "kind_defaults.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace gemm {

// The attention routes (the catalog's Attn* routes, zero/gemm/catalog.h)
enum class AttnRoute : int {
  Q8,   // attn_q8 (ops_attn.cl, DP4a); with Flash Next / Qwen4's sparse masks attn_q8 -DQSA
  Q8x,  // attn_q8 built from attn_x.cl in front: its int8 dot products as DPAS, bit-identical to attn_q8
  Ps,   // attn_ps: the head dims split over sub-groups, bit-identical to attn_q8
  Fx,   // attn_fx (attn_fx.cl): flash attention on XMX, 8 tokens a sub-group
  Fxq,  // attn_fxq (attn_fxq.cl): attn_fx with the sparse masks (qfx)
  Fa,   // attn_fa: the float attention (Qwen4 / Flash Next's precise mode, -DFA_QSA)
  Dec   // up to 8 rows: attn_decode / attn_split / attn_dsplit + attn_combine (QSA: attn_decode -DQSA)
};
// The prep of a layer_attn model's q / K / V rows (the norms, RoPE, int8 copies, the cache), both attn_prep: Fixed, its
// Qwen3.5 form (256-dim heads, NEOX on the first n_rot dims, V4R, M-RoPE, ARC_ROPE_TAB, every route), or Sized, built
// for the model's heads (-DPREP_HD: any head size a multiple of 64; -DROPE_NORM: consecutive pairs; n_rot 0 in a
// layer without RoPE; -DROPE_HALVES: NEOX RoPE over each layer's own count of dims; -DPREP_RING: K / V in a ring;
// -DGATE_SEP: the output gate a matrix of its own, -DGATE_HEAD: one value a head), whose routes are attn_q8 and the
// decode kernels. Either without a gate (-DGATE_NONE) or with q and k as projected (-DNO_QKNORM)
enum class AttnPrep : int { Fixed, Sized };
// The output gate, a sigmoid factor of the attention's output: Joined, its values beside q's in the file's q matrix
// (Qwen3.5: q | gate per head); Own, a matrix of its own (Muse Glimmer); None (Nanbeige4.3, NemoChonk, Nemotron-H);
// Head, a matrix of its own with one row a head (Spark-X)
enum class AttnGate : int { Joined, Own, None, Head };
// A layer's attention as the model's header describes it (Hparams::attn_layers, Layer::att): a sliding window of
// `window` keys (a query at p sees p - window + 1 .. p; 0: every key before it), its K / V in a ring (key p at slot
// p % cap, the cap the window and a prompt chunk: Engine::att_cap) rather than a row a position, RoPE or not, its base
// and count of dims (0: the model's). Muse Glimmer: 39 sliding layers with RoPE in rings, 13 full ones without RoPE;
// Spark-X: 27 sliding layers in rings and 9 full ones, each kind with its own base and count of dims
struct AttnLayer {
  int window = 0;
  bool ring = false;
  bool rope = true;
  float rope_base = 0.0f;
  int n_rot = 0;
};
inline const char* attn_prep_name(AttnPrep p) { return p == AttnPrep::Sized ? "sized" : "fixed"; }
inline const char* attn_route_name(AttnRoute r) {
  switch (r) {
    case AttnRoute::Q8: return "attn_q8";
    case AttnRoute::Q8x: return "attn_q8x";
    case AttnRoute::Ps: return "attn_ps";
    case AttnRoute::Fx: return "attn_fx";
    case AttnRoute::Fxq: return "attn_fxq";
    case AttnRoute::Fa: return "attn_fa";
    case AttnRoute::Dec: return "attn_dec";
    default: return "?";
  }
}

// The switches the plan reads, as the engine read them before (unset: the values below)
struct AttnEnv {
  std::string plan;           // ARC_ATTN_PLAN
  bool qwen_ps_set = false;   // ARC_QWEN_PS (an alias of the ps keys)
  std::string qwen_ps;
  bool fx_wg_set = false;     // ARC_ATTN_FX_WG (an alias of nt, nh)
  std::string fx_wg;
  bool fa_gq_set = false;     // ARC_ATTN_FA_GQ (an alias of gq; used when > 0)
  int fa_gq = 0;
  int fx = -1;                // ARC_ATTN_FX: -1 unset, else its value (0 off; 1, 2 on)
  int xmx = -1;               // ARC_ATTN_XMX: -1 unset, 0 off, 1 on
  bool fx_pf = true;          // ARC_ATTN_FX_PF=0: no L1 prefetch
  int fx_pfd = 0;             // ARC_ATTN_FX_PFD (0 unset)
  bool fx_grf_set = false;    // ARC_ATTN_FX_GRF ("128": the default register file)
  std::string fx_grf;
  int fx_qre = -1;            // ARC_ATTN_FX_QRE: -1 unset, 0, 1
  bool dec_grf128 = false;    // ARC_ATTN_DEC_GRF=128
  bool dec_sg_set = false;    // ARC_ATTN_DEC_SG
  int dec_sg = 0;
  bool dec_smax_set = false;  // ARC_ATTN_DEC_SMAX
  int dec_smax = 0;
  bool dec_kw8 = false;       // ARC_ATTN_DEC_KW8=1
  int ds = -1;                // ARC_QWEN_DSPLIT: -1 unset, else its value (1: every Qwen model; any other: never)
  bool ds_from_set = false;   // ARC_QWEN_DSPLIT_FROM
  int ds_from = 0;
  bool ds_len_set = false;    // ARC_QWEN_DS_S
  int ds_len = 0;
};
inline AttnEnv attn_env_read() {
  AttnEnv e;
  auto s = [](const char* n) { return getenv(n); };
  if (const char* v = s("ARC_ATTN_PLAN")) e.plan = v;
  if (const char* v = s("ARC_QWEN_PS")) e.qwen_ps_set = true, e.qwen_ps = v;
  if (const char* v = s("ARC_ATTN_FX_WG")) e.fx_wg_set = true, e.fx_wg = v;
  if (const char* v = s("ARC_ATTN_FA_GQ")) e.fa_gq_set = true, e.fa_gq = atoi(v);
  if (const char* v = s("ARC_ATTN_FX")) e.fx = atoi(v);
  if (const char* v = s("ARC_ATTN_XMX")) e.xmx = atoi(v) != 0 ? 1 : 0;
  if (const char* v = s("ARC_ATTN_FX_PF")) e.fx_pf = atoi(v) != 0;
  if (const char* v = s("ARC_ATTN_FX_PFD")) e.fx_pfd = std::clamp(atoi(v), 1, 4);
  if (const char* v = s("ARC_ATTN_FX_GRF")) e.fx_grf_set = true, e.fx_grf = v;
  if (const char* v = s("ARC_ATTN_FX_QRE")) e.fx_qre = atoi(v) != 0 ? 1 : 0;
  if (const char* v = s("ARC_ATTN_DEC_GRF")) e.dec_grf128 = std::string(v) == "128";
  if (const char* v = s("ARC_ATTN_DEC_SG")) e.dec_sg_set = true, e.dec_sg = atoi(v);
  if (const char* v = s("ARC_ATTN_DEC_SMAX")) e.dec_smax_set = true, e.dec_smax = atoi(v);
  if (const char* v = s("ARC_ATTN_DEC_KW8")) e.dec_kw8 = atoi(v) != 0;
  if (const char* v = s("ARC_QWEN_DSPLIT")) e.ds = atoi(v);
  if (const char* v = s("ARC_QWEN_DSPLIT_FROM")) e.ds_from_set = true, e.ds_from = atoi(v);
  if (const char* v = s("ARC_QWEN_DS_S")) e.ds_len_set = true, e.ds_len = atoi(v);
  return e;
}

// What the plan depends on: the GPU and the model's attention shape
struct AttnIn {
  Kind kind = Kind::XeLPG;
  bool dpas = false;        // the driver offers DPAS (ClRt::xmx)
  bool xmx16 = false;       // ... with 16-lane sub-groups, or emulated for tests (Inkling's tile=3)
  bool xmx8 = false;        // ... with 8-lane ones (Alchemist, the 140T), or emulated so (Inkling's tile=3 as x8)
  bool integrated = false;  // an iGPU
  int hpg = 1;              // q heads a kv head
  int hd = 256;             // the head's dims (attn_ps: 256 only)
  int slm = 0;              // the GPU's local memory a work-group, bytes (zrt::slm_bytes); 0: not known, not checked
  int fx_hd = 256;          // attn_fx's head dims (Engine::attn_hd, as attnfx_defs)
  bool inkling = false;     // Inkling 2 (the plan's ink_gq; the Qwen routes are not read)
  bool qwen4 = false;       // Qwen4 (attn_fxq's KL was checked on it alone: the kind's qfx)
  bool flash_next = false;  // Qwen3.8 Flash Next (its own keys a split of the balanced mode's f16 window)
  bool qwen3 = false;       // Qwen3 dense (the float route, layer_float_attn: the prep is not read)
  bool rope_norm = false;   // RoPE on consecutive pairs (LLAMA_ROPE_TYPE_NORM: Muse Glimmer), not NEOX's halves
  bool nope = false;        // some layers without RoPE (Muse Glimmer's full-attention layers)
  bool window = false;      // some layers with a sliding window (AttnLayer::window: attn_q8 and the decode take it)
  bool ring = false;        // ... their K / V in a ring (AttnLayer::ring: attn_prep -DPREP_RING)
  AttnGate gate = AttnGate::Joined;  // the output gate's form (none: no matter to the routes)
  bool fx_sized = false;     // attn_fx is the kind's default at the sized prep too: a model whose KL and speed with it
                             // were measured (Nanbeige4.3, 128 dims)
  bool rope_halves = false;  // NEOX RoPE over each layer's own count of dims (Spark-X)
#ifdef _WIN32
  bool os_linux = false;    // Linux (a kind's fa_gq_linux; the driver differs by OS)
#else
  bool os_linux = true;
#endif
};

// The plan: one an engine, read by the route functions. The XMX forms' defaults need the start-up checks' result on an
// iGPU (Engine::xmx_), which comes after the plan: fx / q8x say "the kind's default" (-1) and the engine resolves it
struct AttnPlan {
  AttnPrep prep = AttnPrep::Fixed;  // attn_prep's form, from the model's heads alone
  AttnRoute route = AttnRoute::Q8;  // ARC_ATTN_PLAN's route for plain prompt chunks: Q8 / Q8x / Fx / Ps forced, or
  bool route_set = false;           // not set (the kind's choice)
  // attn_q8 / attn_q8x (and the QSA prompt form): q heads a sub-group, sub-groups a token, tokens a work-group;
  // a work-group is 16 x nsp x tpw work-items (512 by default)
  int hs = 1, nsp = 1, tpw = 32;
  bool hs_set = false, tpw_set = false;  // (taken from ARC_ATTN_PLAN: the engine's note where a cache overrides them)
  // attn_q8 on DP4a (the Qwen routes, the QSA form included): K's SLM tile read as uint4 (-DQ8_K4, bit for bit)
  bool k4 = false;
  // ... and its K / V tile in two SLM buffers in turns, one barrier a tile (-DDOUBLE_BUF, bit for bit)
  bool buf2 = false;
  // attn_ps for chunks ending past ps_from; pns 0: never
  int ps_pns = 0, ps_phg = 0, ps_ptt = 0, ps_tpw = 0, ps_from = 0;
  // attn_fx: -1 the kind's default (fx_kind, an iGPU only where XMX passed its checks), 0 off, 1 on
  int fx = -1;
  bool fx_kind = false;
  int fx_nt = 16, fx_nh = 2, fx_pfd = 1;  // token groups of 8 and q heads a work-group; the prefetch's distance
  bool fx_pf = true, fx_grf128 = false, fx_qre = false;
  // the sparse masks' prompt chunks through attn_fxq, not attn_q8 -DQSA: the kind's default for Qwen4 (KindAttn::qfx)
  bool qfx = false;
  // attn_q8 on XMX (attn_x.cl): -1 the kind's default (q8x_kind, as fx), 0 off, 1 on
  int q8x = -1;
  bool q8x_kind = false;
  int fa_gq = 1;  // attn_fa: q heads a sub-group
  bool fa_vb = false;  // attn_fa: value rows read and the output written as sub-group blocks (-DFA_VB, bit for bit)
  // attn_fa: sub-groups a work-group along rows x splits (the launch's z), 1 / 2 / 4 / 8 / 16 (feat/attn-dec3 1a,
  // 2026-12-11). Its sub-groups share no local memory and wait on no barrier, so any value is bit for bit; a work-group
  // runs on one Xe core, and one token's attention at ~512 keys was 2-4 work-groups of 16 on a card of 20 cores
  int fa_fz = 16;
  // (the same for a prompt chunk, more than 8 rows: 16 on every kind, or a hand-set fz=N, 2026-12-13)
  int fa_fz_pp = 16;
  int fa_fz_from = 0;  // (a prompt chunk that ends past this many keys takes fa_fz instead, KindAttn; 0: none does)
  int fa_fz_of(int rows, int keys) const {
    return rows <= 8 || (fa_fz_from > 0 && keys > fa_fz_from) ? fa_fz : fa_fz_pp;
  }
  // attn_fa's decode split (FA_QSA_SPLIT): its parts combined inside attn_fa by the last split of each row and head
  // group to finish (a device-scope counter, reset by that split), in place of the qsa_fa_combine launch (1b)
  bool fa_fcomb = false;
  // attn_fa's output gated and quantized inside attn_fa (attn_gate_quant's work: by the sub-group that ends each head
  // group's heads, the split's last with fcomb), in place of the attn_gate_quant launch (1c); the engine takes it only
  // where attn_gate_quant would run: one sequence, no H8 output rotation
  bool fa_fgate = false;
  bool fa_u1 = false;  // attn_fa: its key and value loops one row at a time (-DFA_U1, bit for bit): above 6 q heads a sub-group (Alchemist: 2)
  // Inkling's prompt attention (ink_attn_pp): q heads and consecutive rows a sub-group, which share its K / V loads
  // (bit for bit), and its register file: above one query 256 by default on the kinds with 32-byte registers, above
  // three on the others
  int ink_gq = 1, ink_rows = 1, ink_kb = 2;  // (ink_kb: the keys loaded together, IAP_KB)
  bool ink_grf256 = false;
  // (16 keys a tile, ink_attn_pt, the kind's ink_pp_tile: 0 off, 1 on, 2 with the tile's V rows fetched into L1 beside
  //  its K rows, only on the kinds with 64-byte registers, whose compiler has the block prefetch; one row a sub-group;
  //  3 on 16-lane XMX, ink_attn_x, the B-series' default since 2026-12-18; ARC_ATTN_PLAN=tile=2 the form before;
  //  on 8-lane XMX ink_attn_x8 (ink_x8), Alchemist's default since 2026-12-22, where tile 1 is the form before)
  int ink_tile = 0;
  bool ink_x8 = false;
  // up to 8 rows (attn_decode_rows): the key split's target sub-groups and longest split, the register file, 8-word K
  // reads; attn_dsplit: ds (-1 the rules, 0 never, 1 every Qwen model in the 2-head form), from ds_hpg q heads a kv
  // head, its keys a split, and below ds_hpg from position ds_from (-1 never)
  int dec_sg = 512, dec_smax = 256;
  bool dec_grf128 = false, dec_kw8 = false;
  int ds = -1, ds_hpg = 8, ds_len = 256, ds_from = -1;
  // QSA's key split for up to 8 rows (precise mode's attn_fa -DFA_QSA_SPLIT): 1 over the list of seen tiles, its
  // split count toward dec_sg sub-groups (-DFA_QLIST, 2026-12-09); 0 the earlier split, equal shares of every tile, 8
  // tiles a split up to 64 (the way back, and A B B A); 2 the list, each decode step's list checked against the mask
  // on the host (slow: a test)
  int qsl = 1;
  // (qsl 1 / 2 on a tensor split's shard: its own target of sub-groups in flight in place of dec_sg, 0 (the default) dec_sg.
  //  A shard has 1 / N of the heads, so dec_sg alone gives it N times the splits of one GPU, each fewer keys: on two
  //  A770s at 4K, 128 splits of 2 tiles against the earlier split's 32 of 8 (#151, 2026-12-10). Opt-in until an owner's run
  //  shows the cost; one GPU never reads it)
  int qsh = 0;
  // (qsl with the int8 KV cache's f16 ring, attn_decode: the ring's keys a split, 16, 32, 64 or 128 (-DRING_KEYS,
  //  2026-12-26); 0: the earlier form, one split for the whole ring and the older keys by position. The kind's entry,
  //  KindAttn::dec_rk, Flash Next's dec_rk_fn)
  int rk = 32;
};

// (the q heads a sub-group of attn_decode and the QSA decode: the largest of 3, 2, 1 dividing hpg with a power-of-two
//  quotient <= 32; attn_q8 takes 4 where that divides as well, attn_hs_q8)
inline int attn_hs_for(int hpg) {
  for (int h : {3, 2, 1})
    if (hpg % h == 0 && ((hpg / h) & (hpg / h - 1)) == 0 && hpg / h <= 32) return h;
  return 1;
}
// attn_q8's (Qwen): 4 q heads a sub-group where the GQA ratio allows, despite a few spilled registers (16K prompt,
// bench/attn_bench: 8 q heads a kv head (the 35B) 544 -> 479 ms a layer, 4 (the 9B) 531 -> 468; 6 (the 27B) stays at 3:
// 6 a sub-group spills, slower)
inline int attn_hs_q8(int hpg) {
  if (hpg % 4 == 0 && hpg / 4 <= 32 && ((hpg / 4) & (hpg / 4 - 1)) == 0) return 4;
  return attn_hs_for(hpg);
}
// the largest number of q heads <= cap that divides hpg (attn_fa's GQ)
inline int attn_gq_div(int hpg, int cap) {
  for (int g = std::min(hpg, cap); g > 1; --g)
    if (hpg % g == 0) return g;
  return 1;
}
inline bool attn_pow2(int v) { return v > 0 && (v & (v - 1)) == 0; }
// The most work-items a work-group of attn_q8 / attn_ps (built with the 256-register file) takes: a 256-register
// thread holds half an execution unit's slots, so 32 sub-groups of 16 (Xe-LPG refused attn_q8's 1,024, the 27B with
// tpw=32, 2026-12-05). The backstop of the plan; the built kernel's own limit is read before its first launch
// (zero/gemm/strategies/attn.h attn_q8_kernel / attn_ps_kernel)
inline constexpr int kAttnWg256 = 512;
// The local memory of a work-group, bytes, as the kernels declare it (2026-12-23: neither was checked, and a hand-set
// shape past the GPU's limit failed at the build or the launch). attn_ps: K's and V's 16-key tile, and the partial
// scores sp[row groups][pns][rows a sub-group][16] of 4 bytes, which is 64 x q heads x tokens x pns whatever phg and
// ptt. attn_fx16: q in f16, short8 qsl[nt x nh][hd / 16][16]. The variant runner (bench) prunes by the same two
inline long attn_ps_slm(int hd, int hpg, int pns, int ptpw) { return 32L * hd + 64L * hpg * ptpw * pns; }
inline long attn_fx16_slm(int hd, int nt, int nh) { return 16L * 16 * (hd / 16) * nt * nh; }

// The plan for one engine. notes: what was set by hand and what was left out (said once by the engine)
inline AttnPlan plan_attention(const AttnIn& in, const AttnEnv& env, std::string* notes = nullptr) {
  const KindAttn& k = kind_entry(in.kind).attn;
  AttnPlan p;
  auto note = [&](const std::string& s) {
    if (notes) *notes += (notes->empty() ? "" : "; ") + s;
  };
  const int hpg = std::max(1, in.hpg);
  // ---- ARC_ATTN_PLAN's parts (applied after the defaults and the older switches below)
  struct Kv {
    bool set = false;
    int v = 0;
  };
  Kv hs, tpw, k4, pns, phg, ptt, ptpw, from, nt, nh, pf, pfd, grf, qre, gq, vb, u1, fz, fcomb, fgate, dsg, dsmax;
  Kv dgrf, kw8, ds, dslen, dsfrom, qsl, qsh, rk;
  Kv qfx, buf;
  Kv rows, tile;  // (Inkling's)
  {
    const struct { const char* n; Kv* kv; } keys[] = {
        {"hs", &hs},   {"tpw", &tpw},   {"k4", &k4},     {"pns", &pns},   {"phg", &phg},   {"ptt", &ptt},     {"ptpw", &ptpw},
        {"from", &from}, {"nt", &nt},   {"nh", &nh},     {"pf", &pf},     {"pfd", &pfd},     {"grf", &grf},
        {"qre", &qre}, {"gq", &gq},     {"vb", &vb},    {"u1", &u1},    {"fz", &fz},     {"fcomb", &fcomb}, {"fgate", &fgate}, {"dsg", &dsg},   {"dsmax", &dsmax}, {"dgrf", &dgrf}, {"kw8", &kw8},
        {"ds", &ds},   {"dslen", &dslen}, {"dsfrom", &dsfrom}, {"qsl", &qsl}, {"qsh", &qsh}, {"rk", &rk}, {"buf", &buf},
        {"rows", &rows}, {"tile", &tile}, {"qfx", &qfx}};
    size_t i = 0;
    const std::string& s = env.plan;
    while (i <= s.size() && !s.empty()) {
      size_t j = s.find(',', i);
      if (j == std::string::npos) j = s.size();
      std::string t = s.substr(i, j - i);
      while (!t.empty() && t.front() == ' ') t.erase(t.begin());
      while (!t.empty() && t.back() == ' ') t.pop_back();
      i = j + 1;
      if (t.empty()) continue;
      const size_t eq = t.find('=');
      if (eq == std::string::npos) {
        if (t == "q8") p.route = AttnRoute::Q8, p.route_set = true;
        else if (t == "q8x") p.route = AttnRoute::Q8x, p.route_set = true;
        else if (t == "fx") p.route = AttnRoute::Fx, p.route_set = true;
        else if (t == "ps") p.route = AttnRoute::Ps, p.route_set = true;
        else if (t == "fa") note("route fa left out: the float attention is the model's precision (Qwen4 / Flash Next precise), not a choice here");
        else if (t != "auto") note("route '" + t + "' not known (q8, q8x, fx, ps, auto)");
        continue;
      }
      const std::string key = t.substr(0, eq), val = t.substr(eq + 1);
      char* end = nullptr;
      const long v = strtol(val.c_str(), &end, 10);
      bool found = false;
      for (const auto& kk : keys)
        if (key == kk.n) {
          found = true;
          if (val.empty() || !end || *end) note(key + "=" + val + " left out: not a number");
          else kk.kv->set = true, kk.kv->v = (int)v;
        }
      if (!found) note("key '" + key + "' not known");
    }
  }

  // ---- attn_q8: hs, nsp, tpw
  p.hs = attn_hs_q8(hpg);
  if (hs.set) {
    if (hs.v >= 1 && hpg % hs.v == 0 && attn_pow2(hpg / hs.v) && hpg / hs.v <= 32) p.hs = hs.v, p.hs_set = true;
    else note("hs=" + std::to_string(hs.v) + " left out: it must divide " + std::to_string(hpg) + " q heads into a power of two of sub-groups, at most 32");
  }
  p.nsp = hpg / p.hs;
  p.tpw = 32 / p.nsp;
  if (tpw.set) {
    const int lsz = 16 * p.nsp * tpw.v;
    if (tpw.v >= 1 && attn_pow2(lsz) && lsz <= kAttnWg256) p.tpw = tpw.v, p.tpw_set = true;
    else note("tpw=" + std::to_string(tpw.v) + " left out: 16 x " + std::to_string(p.nsp) + " sub-groups x tpw must be a power of two up to " + std::to_string(kAttnWg256) + " (the 256-register file)");
  }
  // (k4 from 4 q heads a sub-group: with 3 (the 27B) the K4 form spilled 416 bytes on the laptop's driver and 384 with
  //  ocloc 26.40 on arl-h / dg2, 2026-12-06)
  p.k4 = k4.set ? k4.v != 0 : k.q8_k4;
  if (p.k4 && p.hs < 4) {
    if (k4.set) note("k4=1 left out: " + std::to_string(p.hs) + " q heads a sub-group (the K4 form needs 4 or more)");
    p.k4 = false;
  }
  // (by default only with the K4 form and heads of up to 256 dims, as timed: 512 decoded 1.5x slower with two)
  p.buf2 = buf.set ? buf.v == 2 : k.q8_buf2 && p.k4 && in.hd <= 256;
  if (buf.set && buf.v != 1 && buf.v != 2) note("buf=" + std::to_string(buf.v) + " taken as 1: 1 or 2 buffers");

  // ---- attn_ps (Qwen, 256 dims): the kind's values, ARC_QWEN_PS, then the keys; checked as qwen_ps did
  if (in.hd == 256) {
    p.ps_pns = k.ps_pns, p.ps_phg = k.ps_phg, p.ps_ptt = k.ps_ptt, p.ps_tpw = k.ps_tpw, p.ps_from = k.ps_from;
    bool given = false;
    if (env.qwen_ps_set) {
      int a[5] = {0, 0, 0, 0, 0};
      const int n = sscanf(env.qwen_ps.c_str(), "%d,%d,%d,%d,%d", &a[0], &a[1], &a[2], &a[3], &a[4]);
      p.ps_pns = a[0], p.ps_phg = a[1], p.ps_ptt = a[2], p.ps_tpw = a[3], p.ps_from = a[4];
      given = true;
      if (n < 4) p.ps_pns = 0;  // (all four fields given, else off: a missing or 0 phg / ptt divided by zero, BUGS.md 8)
    }
    if (pns.set) p.ps_pns = pns.v, given = true;
    if (phg.set) p.ps_phg = phg.v, given = true;
    if (ptt.set) p.ps_ptt = ptt.v, given = true;
    if (ptpw.set) p.ps_tpw = ptpw.v, given = true;
    if (from.set) p.ps_from = from.v, given = true;
    if (given && (p.ps_phg <= 0 || p.ps_ptt <= 0 || p.ps_tpw <= 0 || (p.ps_pns && (hpg % p.ps_phg || p.ps_tpw % p.ps_ptt)))) {
      if (p.ps_pns) note("attn_ps left out: pns, phg, ptt, ptpw must be positive, phg divide the q heads, ptt divide ptpw");
      p.ps_pns = 0;
    }
    // (its work-group: 16 x head groups x a sub-group's token rows x dim groups, as layer_attn launches it)
    if (given && p.ps_pns) {
      const long lsz = 16L * (hpg / p.ps_phg) * (p.ps_tpw / p.ps_ptt) * p.ps_pns;
      if (lsz > kAttnWg256) {
        note("attn_ps left out: its work-group " + std::to_string(lsz) + " is past " + std::to_string(kAttnWg256) + " (the 256-register file)");
        p.ps_pns = 0;
      }
    }
    if (p.ps_pns && in.slm > 0 && attn_ps_slm(in.hd, hpg, p.ps_pns, p.ps_tpw) > in.slm) {
      note("attn_ps left out: its local memory " + std::to_string(attn_ps_slm(in.hd, hpg, p.ps_pns, p.ps_tpw)) +
           " bytes is past this GPU's " + std::to_string(in.slm));
      p.ps_pns = 0;
    }
  } else if (pns.set || env.qwen_ps_set) {
    note("attn_ps left out: 256-dim Qwen heads only");
  }
  if (p.route_set && p.route == AttnRoute::Ps && !p.ps_pns) {
    note("route ps left out: it needs pns, phg, ptt, ptpw");
    p.route_set = false;
  }

  // ---- attn_fx: on by default where the kind has 16-lane XMX (an iGPU where XMX passed its checks: the engine)
  p.fx_kind = k.fx;
  p.fx = env.fx < 0 ? -1 : env.fx != 0 ? 1 : 0;
  // (32 sub-groups, every thread slot of an Xe-core with 256 registers; two q heads where the GQA ratio is even: a
  //  B70's 27B 16K prompt, attention 965 ms at 4 x 6, 772 at 5 x 6, 707 at 16 x 2, 710 at 32 x 1)
  {
    const int cap = std::max(1, k.fx_sgs);
    int fnh = hpg % k.fx_nh == 0 ? k.fx_nh : 1, fnt = cap / fnh;
    if (env.fx_wg_set) sscanf(env.fx_wg.c_str(), "%d,%d", &fnt, &fnh);
    if (nt.set) fnt = nt.v;
    if (nh.set) fnh = nh.v;
    if (fnh < 1 || hpg % fnh) fnh = hpg;
    while (fnh > 1 && fnt * fnh > cap) {  // (at most 32 sub-groups: the largest divisor of the GQA ratio that fits)
      int d = fnh - 1;
      while (hpg % d) --d;
      fnh = d;
    }
    if (fnt < 1 || fnt * fnh > cap) fnt = std::max(1, cap / fnh);
    p.fx_nt = fnt, p.fx_nh = fnh;
  }
  p.fx_pf = pf.set ? pf.v != 0 : env.fx_pf;
  p.fx_pfd = pfd.set ? std::clamp(pfd.v, 1, 4) : env.fx_pfd ? env.fx_pfd : k.fx_pfd;
  // (ARC_ATTN_FX_GRF=128: the default register file on any GPU; a Max's default since 2026-11-24, hibagus #48)
  p.fx_grf128 = grf.set ? grf.v == 128 : env.fx_grf_set ? env.fx_grf == "128" : k.fx_grf128;
  p.fx_qre = qre.set ? qre.v != 0 : env.fx_qre < 0 ? k.fx_qre : env.fx_qre == 1;

  p.qfx = qfx.set && (qfx.v == 0 || qfx.v == 1) ? qfx.v == 1 : k.qfx && in.qwen4;
  if (qfx.set && qfx.v != 0 && qfx.v != 1) note("qfx=" + std::to_string(qfx.v) + " left out: 0 or 1");

  // ---- attn_q8 on XMX: on by default where attn_fx is (16-lane XMX)
  p.q8x_kind = k.q8x;
  p.q8x = env.xmx;

  // ---- the route by hand: the XMX forms on or off
  if (p.route_set) {
    if (p.route == AttnRoute::Q8) p.fx = 0, p.q8x = 0;
    else if (p.route == AttnRoute::Q8x) p.fx = 0, p.q8x = 1;
    else if (p.route == AttnRoute::Fx) p.fx = 1;
  }

  // ---- the prep: attn_prep sized to heads other than Qwen3.5's (any size, NORM RoPE, layers without RoPE, sliding
  //      windows and rings, the gate a matrix of its own), whose routes are attn_q8 on DP4a and the decode kernels,
  //      built for the head size, both with the window; attn_ps (256 dims) left out. The XMX forms, at the head size
  //      and with the window, only where asked for (route fx / q8x, ARC_ATTN_FX=1, ARC_ATTN_XMX=1): no kind's default
  //      until the KL and speed of these models are measured (in.fx_sized: Nanbeige4.3's attn_fx was).
  //      Inkling 2 and Qwen3 dense have their own: not read
  if (!in.inkling && !in.qwen3 &&
      (in.hd != 256 || in.rope_norm || in.rope_halves || in.nope || in.window || in.ring ||
       in.gate == AttnGate::Own || in.gate == AttnGate::Head)) {
    p.prep = AttnPrep::Sized;
    if (p.route_set && p.route == AttnRoute::Ps) {
      note("route attn_ps left out: the sized prep's routes are attn_q8, attn_q8x, attn_fx and the decode");
      p.route = AttnRoute::Q8;
    }
    if (!in.fx_sized) p.fx = std::max(p.fx, 0), p.fx_kind = false;
    p.q8x = std::max(p.q8x, 0);
    p.q8x_kind = p.qfx = false, p.ps_pns = 0;
  }

  // ---- attn_fa's q heads a sub-group: the kind's cap (2 on Xe-LPG without DPAS: spills at 4; on Linux its
  //      fa_gq_linux where set: the B-series' 8), or ARC_ATTN_FA_GQ / gq
  {
    int cap = !in.dpas ? k.fa_gq_nodpas : in.os_linux && k.fa_gq_linux > 0 ? k.fa_gq_linux : k.fa_gq;
    if (env.fa_gq_set && env.fa_gq > 0) cap = env.fa_gq;
    if (gq.set) {
      if (gq.v > 0) cap = gq.v;
      else note("gq=" + std::to_string(gq.v) + " left out: at least 1");
    }
    // (Alchemist: at most 4, the most that doesn't spill even with u1 below: ocloc 26.40 dg2-g10, GQ 6 / 8 91-500
    //  scratch messages, 2026-12-10, #125)
    if (in.kind == Kind::XeHPG && cap > 4) {
      note("gq=" + std::to_string(cap) + " lowered to 4 on Alchemist: above 4 q heads a sub-group attn_fa spills");
      cap = 4;
    }
    p.fa_gq = attn_gq_div(hpg, cap);
  }
  // ---- Inkling's prompt attention: gq, tile and grf by hand, else the kind's
  if (in.inkling) {
    p.ink_gq = attn_gq_div(hpg, gq.set ? std::max(1, gq.v) : k.ink_pp_gq);
    if (gq.set && p.ink_gq != gq.v)
      note("gq=" + std::to_string(gq.v) + " taken as " + std::to_string(p.ink_gq) + ": it must divide " +
           std::to_string(hpg) + " q heads");
    p.ink_rows = rows.set ? std::clamp(rows.v, 1, 4) : 1;
    if (rows.set && p.ink_rows != rows.v)
      note("rows=" + std::to_string(rows.v) + " taken as " + std::to_string(p.ink_rows) + ": from 1 to 4");
    // (rows by hand: the form that has them)
    p.ink_tile = tile.set ? std::clamp(tile.v, 0, 3) : p.ink_rows > 1 ? 0 : k.ink_pp_tile;
    if (tile.set && p.ink_tile != tile.v)
      note("tile=" + std::to_string(tile.v) + " taken as " + std::to_string(p.ink_tile) + ": from 0 to 3");
    if (p.ink_tile == 3 && !in.xmx16 && !in.xmx8) {
      if (tile.set) note("tile=3 taken as 2: no XMX on this GPU");
      p.ink_tile = 2;
    }
    if (p.ink_tile == 3 && !tile.set && env.xmx == 0) p.ink_tile = 2;  // (ARC_ATTN_XMX=0: no attention on XMX)
    p.ink_x8 = p.ink_tile == 3 && !in.xmx16;  // (8 lanes: ink_attn_x8, whose fallback is ink_attn_pt at tile 1)
    // (3 heads on 32-byte registers: 217 / 300 scratch messages at 128 on dg2 / mtl, 0 at 256; on Xe2's 64-byte ones 0
    //  at 128, and with 2 rows too 248 at 128, 0 at 256: ocloc 26.40, 2026-12-14 / 15)
    const bool reg64 = in.kind == Kind::Xe2LPG || in.kind == Kind::Xe3LPG || in.kind == Kind::Xe2HPG ||
                       in.kind == Kind::XeHPC;
    if (p.ink_tile > 0 && p.ink_rows > 1) {
      note("rows left out: tile takes one row a sub-group");
      p.ink_rows = 1;
    }
    // (said for a tile set by hand only: Alchemist's default of 3 without XMX comes down to 1 in silence, as a
    //  default lowered to 2 does; it printed this line on an A770 run without XMX, tests/test_attn_plan, 2026-12-23)
    if (p.ink_tile == 2 && !reg64) {
      if (tile.set) note("tile=2 taken as 1: no block prefetch on this GPU");
      p.ink_tile = 1;
    }
    // (more than 3 queries on 32-byte registers spill even at 256: one key at a time spills less. The 125H, pp4096, 3
    //  heads x 2 rows: ink_attn 6,616 ms two keys at a time, 4,959 one, 2026-12-15)
    p.ink_kb = !reg64 && p.ink_gq * p.ink_rows > 3 ? 1 : 2;
    // (the tile form: 0 at 128 on bmg-g21 and at 256 on dg2-g10, spills at 128 there, 3 heads, 2026-12-15)
    p.ink_grf256 = grf.set ? grf.v == 256 : p.ink_gq * p.ink_rows > (reg64 ? 3 : 1) || (p.ink_tile > 0 && !reg64);
  }
  // (its value rows as block reads: the kind's default, or vb=0 / 1)
  p.fa_vb = vb.set ? vb.v != 0 : k.fa_vb;
  // (its sub-groups a work-group: the kind's default for 1-8 rows and deep prompt chunks, else 16, or fz=1 / 2 / 4 /
  //  8 / 16 for all)
  p.fa_fz = k.fa_fz;
  p.fa_fz_from = k.fa_fz_from;
  if (fz.set) {
    if (fz.v == 1 || fz.v == 2 || fz.v == 4 || fz.v == 8 || fz.v == 16) p.fa_fz = p.fa_fz_pp = fz.v;
    else note("fz=" + std::to_string(fz.v) + " left out: 1, 2, 4, 8 or 16");
  }
  // (its decode split combined by its last split: the kind's default, or fcomb=0 / 1)
  p.fa_fcomb = k.fa_fcomb;
  if (fcomb.set) {
    if (fcomb.v == 0 || fcomb.v == 1) p.fa_fcomb = fcomb.v != 0;
    else note("fcomb=" + std::to_string(fcomb.v) + " left out: 0 or 1");
  }
  // (its output gated and quantized in attn_fa: the kind's default, or fgate=0 / 1)
  p.fa_fgate = k.fa_fgate;
  if (fgate.set) {
    if (fgate.v == 0 || fgate.v == 1) p.fa_fgate = fgate.v != 0;
    else note("fgate=" + std::to_string(fgate.v) + " left out: 0 or 1");
  }
  // (its loops one row at a time where 8 q heads a sub-group spill with two: ocloc 26.40 at 256 registers, bmg-g21 /
  //  bmg-g31 / lnl-m / ptl-h, GQ 8 plain / FA_QSA / FA_QSA_SPLIT 169 / 197 / 198 scratch messages, with FA_U1 0; GQ 6
  //  0 either way. The B-series' Linux default, gq 8, 2026-12-08; u1=0 / 1 by hand. Alchemist from 3 q heads: zchef2k's
  //  A770 (#125, 26.05) printed attn_fa spilling 3,296 / 3,456 bytes at GQ 4 with FA_QSA / FA_QSA_SPLIT; ocloc 26.40
  //  dg2-g10 at 256 registers, scratch messages GQ 3 37 / 40 -> 0, GQ 4 128 / 161 -> 0, GQ 6 276 / 361 -> 91 / 161,
  //  GQ 8 797 / 870 -> 386 / 500, GQ 2 0 either way (its default), 2026-12-10)
  p.fa_u1 = u1.set ? u1.v != 0 : p.fa_gq > (in.kind == Kind::XeHPG ? 2 : 6);

  // ---- up to 8 rows
  p.dec_sg = dsg.set ? std::clamp(dsg.v, 1, 512) : env.dec_sg_set ? std::clamp(env.dec_sg, 1, 512) : k.dec_sg;  // (at most 512: apart_ holds that many splits a row)
  // (a power of two, 16 or more: the split halves down from it and must stay whole tiles of 16 keys)
  const auto pow2_16 = [](int v) { return (int)std::bit_ceil((unsigned)std::clamp(v, 16, 1 << 20)); };
  p.dec_smax = dsmax.set ? pow2_16(dsmax.v) : env.dec_smax_set ? pow2_16(env.dec_smax) : k.dec_smax;
  p.dec_grf128 = dgrf.set ? dgrf.v == 128 : env.dec_grf128;
  p.dec_kw8 = kw8.set ? kw8.v != 0 : env.dec_kw8;
  p.ds = ds.set ? ds.v : env.ds;
  p.ds_hpg = k.ds_hpg;
  // (at least 256: apart_ holds ctx / 256 + 1 splits)
  p.ds_len = dslen.set ? (std::max(256, dslen.v) + 15) / 16 * 16 : env.ds_len_set ? (std::max(256, env.ds_len) + 15) / 16 * 16 : k.ds_len;
  // (the kind's start below ds_hpg q heads: discrete cards of the kinds that have one (Alchemist), ARC_QWEN_DSPLIT_FROM
  //  moving it there; dsfrom= sets it on any GPU)
  p.ds_from = k.ds_from >= 0 && !in.integrated ? (env.ds_from_set ? env.ds_from : k.ds_from) : -1;
  if (dsfrom.set) p.ds_from = dsfrom.v;
  if (p.ds_from < 0) p.ds_from = -1;
  p.qsl = qsl.set ? std::clamp(qsl.v, 0, 2) : 1;
  p.qsh = qsh.set ? std::clamp(qsh.v, 0, 512) : 0;
  p.rk = in.flash_next ? k.dec_rk_fn : k.dec_rk;
  if (rk.set) p.rk = rk.v <= 0 ? 0 : rk.v <= 16 ? 16 : rk.v <= 32 ? 32 : rk.v <= 64 ? 64 : 128;
  return p;
}

// The prompt chunk's route of a plain causal int8 attention (not QSA, not float): attn_ps past its start, else the
// flash attention where it was built, else attn_q8 (its XMX form where that was built)
inline AttnRoute attn_prompt_route(const AttnPlan& p, int T, int pos, bool fx_built, bool q8x_built) {

  if (p.ps_pns && pos + T > p.ps_from) return AttnRoute::Ps;
  if (fx_built) return AttnRoute::Fx;
  return q8x_built ? AttnRoute::Q8x : AttnRoute::Q8;
}

// (the plan's values for ARC_GEMM_PLAN's line)
inline std::string attn_plan_text(const AttnPlan& p, AttnRoute r) {
  char b[200];
  switch (r) {
    case AttnRoute::Q8:
      snprintf(b, sizeof b, "hs %d nsp %d tpw %d (work-group %d) k4 %d buf %d", p.hs, p.nsp, p.tpw,
               16 * p.nsp * p.tpw, p.k4 ? 1 : 0, p.buf2 ? 2 : 1);
      break;
    case AttnRoute::Q8x:
      snprintf(b, sizeof b, "hs %d nsp %d tpw %d (work-group %d)", p.hs, p.nsp, p.tpw, 16 * p.nsp * p.tpw);
      break;
    case AttnRoute::Ps:
      snprintf(b, sizeof b, "pns %d phg %d ptt %d tpw %d from %d", p.ps_pns, p.ps_phg, p.ps_ptt, p.ps_tpw, p.ps_from);
      break;
    case AttnRoute::Fx:
      snprintf(b, sizeof b, "nt %d nh %d pf %d pfd %d grf %d qre %d", p.fx_nt, p.fx_nh, p.fx_pf ? 1 : 0, p.fx_pfd,
               p.fx_grf128 ? 128 : 256, p.fx_qre ? 1 : 0);
      break;
    case AttnRoute::Fxq:
      snprintf(b, sizeof b, "nt %d nh %d pf %d grf %d", p.fx_nt, p.fx_nh, p.fx_pf ? 1 : 0, p.fx_grf128 ? 128 : 256);
      break;
    case AttnRoute::Fa:
      snprintf(b, sizeof b, "gq %d vb %d u1 %d fz %d fcomb %d fgate %d qsl %d qsh %d rk %d", p.fa_gq,
               p.fa_vb ? 1 : 0, p.fa_u1 ? 1 : 0, p.fa_fz, p.fa_fcomb ? 1 : 0, p.fa_fgate ? 1 : 0, p.qsl, p.qsh, p.rk);
      break;
    case AttnRoute::Dec:
      snprintf(b, sizeof b, "split sg %d smax %d grf %d kw8 %d | dsplit %s from %d q heads, len %d, else from position %d",
               p.dec_sg, p.dec_smax, p.dec_grf128 ? 128 : 256, p.dec_kw8 ? 1 : 0,
               p.ds < 0 ? "by the rules" : p.ds == 1 ? "every model" : "never", p.ds_hpg, p.ds_len, p.ds_from);
      break;
    default: return "-";
  }
  if (p.prep == AttnPrep::Sized) return std::string("prep ") + attn_prep_name(p.prep) + ", " + b;
  return b;
}

}  // namespace gemm
