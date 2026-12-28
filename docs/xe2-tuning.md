# Tuning on Arc B-series GPUs (Xe2: B580, Pro B60, Pro B70), the B390, the Arc 140T and Alchemist

The defaults per kind of GPU (2026-11-18, the B60's die 2026-11-21, from the code: `zero/gemm/switches.h`, `h8_wide.h`, `zero/engine_h8.h`,
`engine_load.h`, `engine_sessions.h`). "Qwen dense" is Qwen3.5 / 3.6 / 3.8 without experts; MoE models,
Flash Next and Qwen3 keep the plain XMX or DP4a GEMM. An iGPU takes its XMX defaults only where XMX passed its
start-time checks, the speed check included; one that failed runs as a GPU without XMX.

| Switch | B-series (discrete, 16-lane XMX) | B390, Lunar Lake (iGPU, 16-lane XMX) | Arc 140T (iGPU, 8-lane XMX) | Alchemist A770 / A750 / A580 (discrete, 8-lane XMX) | 125H (no XMX) |
|---|---|---|---|---|---|
| XMX for the prompt GEMMs | on (checked bit for bit at start) | on (the same check, since 2026-12-26) | the 140T preset; other models `gemm_x8` (since 2026-12-26) | the 140T preset; other models `gemm_x8` if the speed check finds it faster | none |
| `ARC_140T` (the preset) | – | – | on: Qwen dense, weights decoded just in time | on: Qwen dense; since 2026-11-18 also where the decoded weights would fit (unless `--budget` is given) | – |
| `ARC_H8` | on: Qwen dense, 4 column groups | on: Qwen dense, 1 column group | in the preset (chunks of 512+ tokens) | in the preset | off |
| `ARC_GEMM_XW` | on with H8 (`gemm_xw` 32 x 64; the B60's die, B60 / B580 / B50, 64 x 32 since 2026-11-21; on Linux from compute runtime 26.40 with the lean loop, ARC_GEMM_XW_PFL=1, without which it was 10 % slower there, #19 / #57) | on with H8 (`gemm_xw` 32 x 64) | in the preset (`gemm_xw8` 32 x 16) | in the preset (`gemm_xw8` 32 x 16) | – |
| `ARC_GEMM_XW_WGX` / `_LOCK` | 4 / off (the B60's die: 8 / off) | 1 / off | 2 / off | 2 / off | – |
| `ARC_GEMM_XW_2D` | 1 (a failed check: the plain form) | 0 on iGPUs: Panther Lake (the B390) under Linux had it on for a day (2026-11-22), until both Linux B390s measured the plain form faster on .22.12 / .13 (the 27B 4K: 542-588 against 686, 587-599 against 715-717); -12.8 % under Windows; Lunar Lake -9-15 % | – (16 lanes only) | – | – |
| `ARC_GEMM_XW_PF` / `_PFD` | 3 / 2 with the 2D form (the B60's die: 3 / 1), 1 / 1 without | 1 / 1 | 1 / 1 | 1 / 1 | – |
| `ARC_GEMM_XW_PFL` (the lean prefetch loop, 2026-11-21; =2 its form with the chunk test) | 1 on the B65 (the B70's die with 1,280 threads or fewer: +3-7 % at 4K); 0 elsewhere, the B60 -6.6 % with 1 | 0 (opt-in) | – (16 lanes only) | – | – |
| `ARC_XCPU` (the CPU computes MoE experts missing from the GPU cache, 2026-11-20; on any discrete 16-lane GPU, a Data Center Max too; since 2026-11-21 the same results run to run from the same cache state (the model's `.lru` file; a B60's three runs byte-identical, skipzx-lab #57); before, they moved with the copies' timing) | Flash Next 1 (a B60 on PCIe 3.0 x8: +17 %); other models 0 since 2026-12-10 (a B580, Qwen4 35B-A3B: 41.3 with it, 56.9 without, the GPU idle in its waits) | 0 (no gain: the iGPU reads RAM directly) | 0 | 0 (an A770 on x16: no gain) | 0 |
| `ARC_XSPLIT` (a token's MoE layer with cached and missed experts: the cached ones run while the others are read, then the others; the same results bit for bit) | 1 | 1 | 1 | 0 since 2026-12-10 (1 where `ARC_XCPU` is on): an A770 on PCIe 4.0 x16 (#165), Qwen4 35B precise 87 % hits 24.97 -> 28.21 tok/s off, Tiel-Coder 35B-A3B 67 % hits 17.20 -> 19.30 | 1 |
| `ARC_FN_PRECISE` (Qwen4: 2, the default since 2026-12-22, precise mode with the int8 KV cache, four 64-dim scale blocks a row, or since 2026-12-27 on every GPU with XMX one a row with q, K and V rotated (`ARC_KV_V8R=3`; `0`: the four blocks), which puts its prompt attention on XMX, and a f16 ring of the last 128 tokens for decode; 1 precise, the f16 cache of before; 0 fast; serverz `--mode balanced` / `precise` / `fast`. `ARC_KV8_PRECISE`, the switch of before: =1 as 2, =0 as 1. Flash Next takes the same values since 2026-12-24, `ARC_KV8_PRECISE=1` included (before, 2 ran as 1, the f16 cache): 1 by default, 2 since 2026-12-27, there with the four scale blocks. `on`: 2) | 2 | 2 | 2 | 2: A750, Qwen4 IQ4_XS USAGE KL prompt 0.01107 / 98.0 %, decode 0.00738 / 98.3 %; IQ3 64K precise 33.8-35.0 tok/s vs 25.2-27.3 with 1 | 2 (the laptop's KL 0.00908 / 0.00651 against 0.00560 / 0.00293 with 1) |
| `ARC_GEMM_XW_GU` (gate + up in one launch, 2026-11-20) | 1 (a B60: +3.3 / +3.8 % at 4K / 16K, the same logits) | 0 (opt-in) | – (16 lanes only; the 8-lane form with `=1`) | 1 since 2026-11-23 (8 lanes, the big tile; skipzx-lab's A770, #45) | – |
| `ARC_GEMM_XW_PACK` | – | – | 3 | 3 | – |
| `ARC_GEMM_XW_PTR` (the local-memory forms' copy with its addresses set once before the K loop, gemm_xw8 `-DXW_PTR`, 2026-11-21; bit for bit; WGL needs it) | – | – | 0 (iGPU: `=1` to try) | 1 (discrete 8-lane cards) | – |
| `ARC_GEMM_XW_NC_E` (the n_embd-wide H8 GEMMs at 32 x 32, 2026-11-20; `=2` turns the per-shape tiles off) | – | – | 0 (opt-in) | 0 (opt-in) | – |
| `ARC_GEMM_XW_DB` (the 32-token tiles' reads one step ahead, 2026-11-21; `=2`: every tile, the next weights in place and the loop unrolled by 4, opt-in) | – | – | 0 (opt-in) | 1 (32 x 16 GEMMs: -4 to -10 % each) | – |
| `ARC_GEMM_XW_BIG` / `_EPI2` (32 x 32 through local memory where it fits / the epilogue a row at a time, 2026-11-21) | – | – | 0 (measured 2026-11-23, PascalSoftwares' 140T, #5: the 27B 4K 401 -> 362 tok/s, -10 %, the FFN GEMMs slower: the 32 x 16 tiles stay) | 1 / 1 (the 27B 4K +15.7 %) | – |
| `ARC_140T_BIG` (2026-11-23 opt-in; on by default since 2026-11-30; `=0` off) | – | – | 1: the big tile with the 140T's best settings from PascalSoftwares' sweep (32 x 32, work-groups of 4 x 8 sub-groups, 1 chunk a stage, `EPI2`, `PTR`; `ARC_GEMM_RG` 2 for chunks of 2K tokens or more, 8 below). Measured by three owners, the same logits: PascalSoftwares (#5, Windows, driver 8864) the 27B 4K 405.0 -> 469.9 tok/s (+16 %), 512 +8.5 %; mejoudeh (#84, 255H, Windows, driver 9030) the 27B Q4_K_S +13 % / +14 % at 4K / 8K, Gemma 4 mxfp4 unchanged; tof06 (#11, 285H, Linux, driver 26.40) +8.5 % (329.6 -> 357.7; the big tile alone -7 %, `EPI2` alone -3 %), generation unchanged (5.23-5.26 tok/s). Each switch set by hand still wins | – | – |
| `ARC_GEMM_XW_SLM_WG_GU` (the gate / up GEMMs' big-tile sub-groups, "X,Y", the others keeping `ARC_GEMM_XW_SLM_WG`'s, 2026-11-22; bit for bit) | – | – | – | 4,8 for dense models under Linux since 2026-12-25 (an A770, the 27B 4K +0.7 %), else 4,4 since 2026-12-22, as every GEMM (below); 4,8 from 2026-11-23 (with every GEMM at 4,8 since the split barrier; before it the rest at 4,4, GU fastest at 4,8, #45) | – |
| `ARC_GEMM_XW_SLM_WG_ROLES` ("group=X,Y;...": dn, attn, ffn, down, out, each a group of GEMMs reading one input, 2026-11-23; bit for bit) | – | – | – | unset (a test) | – |
| `ARC_GEMM_XW_SPLIT` (the big tile's stage barrier as arrive / wait, 2026-11-23; bit for bit, the plain barrier where its check fails) | – | – | – | 1 since 2026-11-23, with every GEMM at 4,8 (`ARC_GEMM_XW_SLM_WG`) until 2026-12-22 (4,4 since, below): the 27B 4K 1,594 -> 1,710 tok/s, skipzx-lab, #45 (Linux); Windows 1,653 -> 1,760-1,763 against SPLIT=0, hansong80, #45 | – |
| `ARC_140T_Q8` (the preset's chunks of 512+ tokens with the Q8_0-type weights, a GGUF's Q8_0 and Q6_K, in H8 too, as `ARC_H8=1` runs them, 2026-12-22; other logits) | – | – | 0 (`=1` with the preset to try) | 1 since 2026-12-22: the Qwen3.5 9B UD-Q4_K_XL pp4096 5,105.7 -> 5,489.2 tok/s (+7.5 %, hansong80), the 4B 7,283.7 -> 7,985.1 (+9.6 %, skipzx-lab), #125; the 4B's KL against f32 0.01444 (max 6.10) -> 0.00166 (max 0.023), the laptop with the preset emulated | – |
| `ARC_GEMM_RG` / `ARC_GEMM_XW_SLM_WG` (the H8 / XMX prompt GEMMs' token rows swept together per weight slice / the big tile's column x token sub-groups, every GEMM; bit for bit) | 4 / – | 4 / – | the 140T preset's own (2 from 2K tokens, 8 below / 4,8) | 8 / 4,4 since 2026-12-22 (`gemm::GpuDefaults::prompt_rg`, `xw_wg44`), in place of 4 / 4,8: lact-lab (#125, Windows) the 27B GSQ IQ3_S pp4096 1,974.2 -> 2,056.3 tok/s (+4.2 %), 8K +4.1 %, 16K +3.8 %, 32K +0.5 %, the logits bit for bit; hansong80 (#125, Windows) +3.7 % at 4K, +7.0 % at 32K with four more switches, the same logits; skipzx-lab (#125, Linux) +0.9 % / +0.7 % | – |
| `ARC_GEMM_XW_WGL` (the big tile's operands in its work-group order, 2026-11-22; written by h8r_act / rmsnorm_h8r / h8r_decode, checked bit for bit at start) | – | – | – (with `ARC_GEMM_XW_BIG=1` only) | 1 since 2026-11-23 (xw_peak +6.5 % / +11.8 % on every 27B shape; in the model with the split above, #45) | – |
| `ARC_GEMM_XW_BG` (the big tile's B from global memory, only A in local memory, 2026-11-22; with WGL; bit for bit) | – | – | – | 0 (measured slower: xw_peak 98 / 83 T against 127, #45) | – |
| `ARC_GEMM_XW_SHAPE` (a tile per GEMM shape, 2026-11-20; one GPU only, not on a split model) | – | – | 0 (until measured) | 1: 16 x 32 where N <= n_embd and K <= 8,192, else 32 x 16 WGX 4 | – |
| `ARC_H8_NORM` | on | off | on | on | off |
| `ARC_H8_OUT` (the DeltaNet / attention outputs rotated by the kernels that make them, 2026-11-22; bit for bit) | 1 since 2026-12-26 (a B580, the 27B 4K 2,145 -> 2,198 tok/s) | 1 since 2026-12-26, by architecture | 1 since 2026-12-26, by architecture | 1 since 2026-11-23 (skipzx-lab's A770: h8_act 101 -> 75 ms, the 27B 4K +0.7 %) | – |
| `ARC_H8_GRF` | 128 | 256 | 256 (128 ignored: spills) | 256 (128 ignored) | 256 |
| `ARC_GEMM_SPLIT` (H8 GEMMs) | 34 | 17 | 17 | 17 (since 2026-11-18) | 17 |
| `ARC_GEMM_GRF` / `ARC_GEMV_MT_GRF` | 128 / 128 | 128 / 128 | 256 / 256 | 256 / 256 | 256 / 256 |
| `ARC_MOE_GRF` | 128 | 256 | 256 | 256 | 256 |
| `ARC_ATTN_XMX` / `ARC_ATTN_FX` | on / on | on / on | off / off | off / off | off / off |
| `ARC_MOE_GEMM_PAD` (Flash Next) | on | off | off | off | off |
| `ARC_GEMV_DB` / `ARC_GEMV_PF` | DB for dense models, PF for MoE models | off / off | off / off | DB for dense models (since 2026-12-13) and Inkling 2 / off | off / off |
| `ARC_GEMV_WAVE` / `_MT` | on / on (1,280 GPU threads or fewer, the B60's die and the B65: off / on since 2026-11-21) | off | off | off | off |
| `ARC_GDN_L1PF` | 2 | 0 | 0 | 2 | 0 |
| `ARC_XALL` (MoE) | on | on (since 2026-12-03) | on (since 2026-12-03) | on | on (since 2026-12-03) |
| `ARC_BATCH` (64 on every kind under Linux's i915 driver since 2026-12-23) | off | off | 64 (since 2026-12-09; measured on Linux) | 64 (Windows and Linux) | off |
| `ARC_W8_PARTIAL_GB` | auto (dense models, not split) | auto with a GPU share of 64 GiB+ (no ceiling since 2026-12-03, was 16 GiB), else off | off | off in the preset; auto for other dense models | off |
| `ARC_HOST_KEEP_GB` | automatic (what the model and context need; no cap since 2026-11-23) | – (iGPUs: their own rule) | – | automatic | – |
| `ARC_HOST_CPU` | on (since 2026-11-19) | – | – | on | – |
| `ARC_GEMM_2D` / `_PF` | on where the driver offers them | the same | the same | the same | – |
| MTP drafts a step (the 27B, not a switch) | 3 (1,280 GPU threads or fewer: 4, since 2026-11-21; a Data Center GPU Max: 5 since 2026-11-23, hibagus's Max 1550 +7.5 %) | 7 | 7 | 7 | 7 |

Qwen4 and Flash Next's one-token experts: the two-pass gate / up and the down launch take 4 rows a work-group only from
1,280 hardware threads up (`moe_hc_gr_gu_2p`, `moe_hc_rl_dn`). A Pro B50 (1,024) lost 3.3 % of precise generation with
them (#124) and takes gate / up at 8 rows a sub-group and the down in 2 groups of its rows since 2026-12-24 (#303,
+1.6-3.0 %); a B570 (1,152) is on the same side, not measured. The fast mode's `moe_hc_rl_gu_1p` is 4 on every card.
At exactly 1,280 threads (B580, B60) the precise mode also takes gate / up in 2 groups of its rows and the down launch 8
rows a sub-group (`moe_hc_rl_gu_2p`, `moe_hc_gr_dn_2p`, since 2026-12-23): +1.3-1.6 % on a B580; not measured on a B60.

## The iGPUs with XMX take the cards' forms (2026-12-26)

An Arc 140T / 130T has the 8-lane XMX cores of Alchemist, an Arc 140V / 130V (Lunar Lake) and a B390 / B370 (Panther
Lake) the 16-lane ones of the B-series. Since 2026-12-26 a form that was measured on the card is on by default on the
iGPU with the same XMX: **set by architecture, not measured there**. Where an older row of this page says otherwise for
these iGPUs, this table is the newer one. The kernels are the cards' own, so what moves the logits has the KL measured
on the card. A slower one on your iGPU: set its switch to the value in the last column, and please say so in its issue
(#126 the B390, #127 the 140T, #128 Lunar Lake). `kinds_xmx8` / `kinds_xmx16` in `zero/gemm/kind_defaults.h`.

| Switch | 140T / 130T | 140V / 130V | B390 / B370 | Off |
|---|---|---|---|---|
| `ARC_HC_UPMIX_X8` (Qwen4's mixers on 8-lane DPAS, 8 tokens a tile) | 1 | – | – | 0 |
| `ARC_HC_UPMIX_2D` (their rows in 2D block reads) | – | 1 | 1 | 0 |
| `ARC_HC_DEC` (one token's mixers and a check's rows) | 2 | 3 | 3 | 0 |
| XMX itself, without a speed check against DP4a at start (on 8 lanes also outside the preset: MoE models) | on | on | on | `ARC_XMX_SPEED=1`: DP4a where it is faster |
| `ARC_HC_DOWN2` (both passes of the mixers' down projection in one launch, 8-lane DPAS) | 1 | – | – | 0 |
| `ARC_HC_CNORM` (on before but on Lunar Lake) | 1 | 1 | 1 | 0 |
| `ARC_GEMM_XW_DPASW` (the wide prompt tile on the split DPAS) | 1 | – | – | 0 |
| `ARC_HC_CNORM_VEC` | 1 | 1 | 1 | 0 |
| `ARC_HC_CNORM_ILP` | – | 1 | 1 | 0 |
| `ARC_HC_UP1_QUANT` | 1 | 1 | 1 | 0 |
| `ARC_HC_Q6S` (the mixers' Q6_K rows as 6-bit steps) | 1 | – | – | 0 |
| `ARC_HC_W8_ONE` (fast mode; other logits) | 1 | – | – | 1 (2026-12-27) |
| `ARC_MOE_ONE` (Qwen4's experts with one scale a column; other logits) | precise modes | every mode | every mode | 0 |
| `ARC_H8_DENSE` (other logits), `ARC_H8_W2` (the precise modes' second plane) | 1, 2 | 1, 2 | 1, 2 | 0, 0 |
| `ARC_140T_Q8` (other logits) | 1 | – | – | 0 |
| `ARC_F32_XMX` (a prompt chunk's f32 products) | – | 1 | 1 | 0 |
| `ARC_W8_FAST` | 3 | 3 | 3 | 0 |
| `ARC_H8_OUT` (bit for bit) | 1 | 1 | 1 | 0 |
| a prompt's DeltaNet gates in a launch of their own (bit for bit; Xe-LPG and Alchemist too; not the B-series, which makes them ahead) | on | on | on | `ARC_GDN_FUSE=1` |
| `ARC_MOE_Q2_GEMM` (on before but on the B390) | 1 | 1 | 1 | 0 |
| `ARC_MOE_Q2_DOWN` | 2 | 2 | 2 | 0 |
| `ARC_MOE_RG_XMX`, `ARC_MOE_RG_FOLD` (on before on the B390) | – | 1, 1 | 1, 1 | 0, 0 |
| `ARC_MOE_LEAN`, the down in its 2D form (on before on the B390 without that form, 3.02 -> 2.95 ms in its kit) | – | 1 | 1 | 0 |
| `ARC_MTP_VOCAB` (the drafter's head; with `--mtp` only, about 110 MB on the 35B models, 210 MB on Qwen3.5 9B) | 65536 | 65536 (before) | 65536 | 0 |
| `ARC_MOE_GEMM_Q8` | – | 1 | 1 | 0 |
| `ARC_QSA_PAR` (the sparse attention's key selection, a long chat's 1-8 token passes) | – | from 32,768 blocks | from 32,768 blocks | 0 |
| `ARC_MOE_T1_AHEAD` (Q4_K experts only) | – | 1 | 1 | 0 |
| `ARC_MOE_RL_GU_S`, `ARC_MOE_RL_DN_S` (a check's 2-8 rows) | 2, 2 | 2, 2 | 2, 2 | 1, 1 |
| `ARC_MOE_ROWS_AHEAD` (a check's 2-4 rows; MXFP4 experts only) | – | 1 | 1 | 0 |
| `ARC_MOE_GR_GU` 8, `ARC_MOE_RL_DN` 2 precise; `ARC_MOE_RL_GU` 4 fast (one token of Qwen4, a B50's) | – | on | on | 1, 1, 1 |
| `ARC_MOE_PLAN=qin` | 1 | – | – | `qin=0` |
| `ARC_MT_STACK` | 1 | 1 | 1 | 0 |
| `ARC_ROPE_TAB` | 1 | 1 | 1 | 0 |
| `ARC_GV_REGS` (one token's Q8_0 and IQ4_NL products through `gemv_v`) | 1 (2026-12-28) | 1 | 1 | 1 |
| `ARC_GV_SGNPOP`, `ARC_GEMV_PAIR64`, `ARC_GEMV_MT_Q2F` | 1, 0 (2026-12-27), 1 | – | – | 0, 1 (any rows, 2026-12-26), 1 (2026-12-27) |
| `ARC_DFL_P` (Qwen4's DFlash2) | 0.5 | 0.5 | 0.5 | 0.3 |
| `ARC_ATTN_PLAN` (`vb` on before on the 140T and the B390) | – | `vb=1`, Qwen4 `qfx=1` | Qwen4 `qfx=1` | `vb=0`, `qfx=0` |
| `ARC_INK_Q16_XMX` (Inkling 2: a prompt's NVFP4 experts on XMX) | – | 1 | 1 | 0 |
| `ARC_INK_MIX_BATCH` (Inkling 2: a prompt's block mixing with fewer barriers) | 1 | – | – | 0 |
| Inkling 2: `ARC_INK_SG`, `ARC_INK_F32SG`, its prompt attention on XMX | 3, 2, on | 3, 2, on | 3, 2, on | 0, 0, `ARC_ATTN_XMX=0` |
| `ARC_VIT_XMX`, `ARC_VIT_ATTN_XMX` (the encoders) | 1 (before), 0 | 1, 1 | 1, 1 | 0, 0 |

Left off on purpose:
- **Alchemist does not take it either:** `ARC_VIT_ATTN_XMX` on the 140T.
- **It fills a card's threads:** `ARC_GEMV_ROWS`, `ARC_HC_DOWN_WAVE`, the GEMVs' rows by thread count.
- **It is about the card's own memory:** the GEMVs' reads ahead (`ARC_GEMV_DB`, `ARC_GEMV_PF`), `ARC_QWEN_DSPLIT_FROM`.
- **An owner timed it slower with the very kernel of today:** `ARC_ATTN_PLAN`'s `fz=1` on the 140T (1,894 -> 2,253 ms,
  #127); on the B390 `ARC_GDN_AHEAD` (10.4-11 -> 17.5-18.5 ms a layer, #126; off on Lunar Lake too, not timed there).
  Both stay off (the user, 2026-12-26) until an owner times them faster. Off since before
  for the same reason: the wide tile's 2D block reads on the 140V / B390 (`ARC_GEMM_XW_2D`, two B390s under Windows, -13 and
  -15 %, #49, #75), 8 query heads a sub-group there (`gq=8`, a B390 -2.3 %, a 140V -0.7 %, #126, #128) and
  `ARC_W8_PARTIAL_GB=auto` on iGPUs (a 140T, -50 %, #5). Every new gain of the discrete cards still comes to these
  iGPUs, new DeltaNet and attention forms included.

**On although an owner timed it slower there before.** Those timings came before the wide H8 tile and DPAS / DPASW, so
they do not keep a form off: `ARC_HC_DOWN2` on the 140T (its DP4a form, `hc_down` +32 %, #127) and `ARC_HC_CNORM` with
`ARC_HC_UPMIX` on a 130V (622 -> 600 tok/s, #128). If your laptop's prompt got slower, try `ARC_XMX_SPEED=1` first.

**The split DPAS on the 140T / 130T.** Its driver does not list `cl_intel_subgroup_split_matrix_multiply_accumulate`, so
the kernels declare the function themselves; ocloc 26.40 builds the big tile so for `arl-h` (32 `dpasw`, no `dpas`). An
owner ran the instruction on a 140T: 0 of 128 values wrong, the same rate as `dpas` (Uzlopak, #127, 2026-12-24). This
engine's own tile has not run there. The start check compares it with the plain form bit for bit and drops it where it
differs; `ARC_GEMM_XW_DPASW=0` turns it off. Lunar and Panther Lake have no fused EUs, so no such DPAS.

## Data Center GPU Max (Xe-HPC) defaults (2026-11-21)

A Data Center GPU Max (Ponte Vecchio, device IDs 0x0BD0-0x0BDB) takes the B-series column above, with these
differences, from hibagus's one-stack Max 1550 sweeps (issue #48): `ARC_GVROWS` 1, `ARC_H8_NORM` 0, `ARC_H8_REUSE` 0,
`ARC_GEMM_XW_PF` 2 (PFD 1), `ARC_GEMM_XW_WGX` 8, `ARC_MOE_GR_GU` 4, `ARC_MOE_GR_DN` 8, `ARC_MOE_GRF` 256, `ARC_MOE_CG` 4.
Measured slower there, so not to use: `ARC_GEMV_PF=0 / 1` (-9.4 / -5.6 %), `ARC_GEMV_GRF=256` (-8.6 %),
`ARC_IQ3S_TILE=1` (-5.0 %), `ARC_GDN_CHUNK=1 / 2` (-9 / -15 %), prompt chunks below 4,096.

All the switches (environment variables; each is read once per process):

| Switch | Default | What it does | Section |
|---|---|---|---|
| `ARC_GEMM_GRF=256` | 128 on GPUs with 16-lane XMX (discrete cards, Lunar / Panther Lake) | the dense prompt GEMM's register file | 1 |
| `ARC_MOE_GRF=128` / `256` | 128 on discrete cards with 16-lane XMX since 2026-11-16 (a Pro B70's 35B 8K prompt 5,377 -> 5,612 tok/s, issue #27; a B60 neutral), 256 elsewhere. There the layouts that spill at 128 take 256, but for Inkling 2's layout 8 and every model's gate / up of layout 100, faster at 128 (2026-12-16, #121, #122) | the MoE expert GEMMs' register file (the same logits) | 1 |
| `ARC_MOE_CG` / `ARC_MOE_WY` | 1 / 1 | sub-groups per work-group of the MoE expert GEMM (prompt chunks of 1,280+ tokens): along a tile's columns (its activation rows shared through L1) / along the tiles, mostly one expert's (its weights shared). Bit-identical at every shape. A B60's 35B 16K prompt spent 1.55 s of 5.08 in these GEMMs (+0.26 s `decode_w8`), about 21 TOPS against ~50 for the dense GEMMs; laptop: no gain (2026-11-07) | 1 |
| `ARC_MOE_RL_GU` / `ARC_MOE_RL_DN` = 1..8 | 1 / 1 on every kind, but the B-series on Qwen4 / Flash Next (2026-12-10, #121, three B60s): down 4 in both modes, gate / up 4 in the fast mode; the precise mode's gate / up takes 4 rows a sub-group instead (`ARC_MOE_GR_GU` 4, one token only); precise generation +1.6 % on a B60. The fast gate / up since 2026-12-12: 4 for every type up to 1,280 threads, above (a B70) only for IQ1 / IQ2 / IQ3 experts (#122) | one token's experts (`moe_gateup_q` / `moe_down_q` at TM 1): a sub-group takes R groups of its rows in turn, so the grid is R times smaller and a work-group stages its decode tables once for R times the rows. Bit-identical (the 35B, Qwen4 both modes, Inkling). The laptop, 2026-12-06: the kernels ~7 % faster in `moe_bench` at R 4, but tg256 at 4K / 32K within the drift (the 35B +0.4 / -1.2 %, Qwen4 precise +4.5 / +0.5 %, fast +1.5 / 0 %), so it stays off. Not for NVFP4 down rows (Inkling's form spilled 32 bytes on Meteor Lake). A discrete card to measure | – |
| `ARC_MOE_PLAN=qin=1` (alias `ARC_MOE_DN_QIN=1`) | on Xe-LPG (the 125H) since 2026-12-11 (`kMoeXeLPG`: the laptop's precise tg +0.9 % / +1.4 % after 512 / 4K, the fast mode even) and on Alchemist since 2026-12-24 (`kMoeXeHPG`: an A770, with the routing fold below, the Qwen3.6 35B +2.5 %, Qwen4 +2.6 %); off on every other kind, the 140T included (`zero/gemm/kind_defaults.h` `KindMoe`); `ARC_MOE_PLAN=qin=0` off | one token's `moe_down_q` quantizes its f32 input itself, each 32-value block, and the `moe_quant` launch goes (one fewer a MoE layer). Bit-identical (the 35B, both modes, 512 / 4K). Since 2026-12-11 in the precise mode's two passes too, and on every down type (the K-quants' staged window as well), not padded experts or the down with mins (`qin 1 (not on ...)` in the plan line when asked for there). Its register file and rows from ocloc 26.40's spill scan: the precise mode at 256 (IQ1_S / IQ3_XXS / IQ3_S at 2 rows), the fast mode at the plan's own but Q3_K / Q5_K / Q6_K / IQ2_XS / IQ3_S / IQ2_S at more than 2 rows at 256. The owners' runs: `-MoeDec` (section 0, item 7) | 0 |
| `ARC_MOE_PLAN=wave=1` | off on every kind (`KindMoe` `wave`) | one token's gate / up and down take the row groups a sub-group runs in turn (`GU_RL` / `DN_RL`: 1, 2 or 4) whose launch leaves the least of its last wave idle on this GPU (its hardware threads, half at 256 registers; `gemm::wave_rl`), instead of the kind's `ARC_MOE_RL_*` defaults (plan-b60-generation step 2d). Not where `ARC_MOE_RL_GU` / `_DN` is set, nor NVFP4's down rows. Bit-identical. A kind's default only where its `-MoeDec` sweep measures it faster | 0 |
| `ARC_MOE_PLAN=slab=1` (`slab_gu`, `slab_dn`, `slab_min`) | off on every kind (`KindMoe` `slab`; 16 / 4 / 96) | a prompt chunk's expert products in the tile that decodes its own weights (`gemm.cl -DW8_INLINE`), each expert's weights read once and no `decode_w8`, at 256 registers: where the chunk has `slab_min` tokens an expert or more on average, `slab_gu` sub-groups a work-group for gate / up, `slab_dn` for down (QUEUE row 23). Each form's first launch is checked against `decode_w8` + the tile, bit for bit; a form that differs keeps that path, said in a line. Not where `ARC_MOE_W8_INLINE` is set. From `pp_kit slab` on a B580 (the same bits): -12 to -21 % from 128 tokens an expert, slower at 64. A kind's default only where an owner's prompt A B B A measures it faster | 0 |
| `ARC_GEMM_TM` / `_RG` / `_WGY` / `_SPLIT` / `_CG` | 16 / 4 / 8 / 17 / 1 | the int8 prompt GEMM's tiles | 1 |
| `ARC_NO_XMX=1` | XMX where the GPU has it | DP4a only | 1 |
| `ARC_GEMM_XW_PF=0` / `1` / `2` / `3`, `ARC_GEMM_XW_PFD=1` / `2` / `4` | 16 lanes: 1 / 1 (since 2026-11-14), 3 / 2 with the 2D form (since 2026-11-17, a Pro B70's 27B 4K prompt 2,853 -> 2,897 tok/s); 8 lanes: 1 in the Arc 140T preset (the 140T and Alchemist, since 2026-11-16: the 140T's 27B 8K prompt +2 %), off elsewhere | the wide-tile H8 GEMM prefetches the weights (1), the activations (2: 2D loads on 16 lanes, the packed layout on 8) or both (3) of the chunk `PFD` chunks ahead into L1. The 140T's `xw_peak --probe` (issue #5, 2026-11-16): 85 % of the XMX peak at 32 x 32 with the data in L1, ~33 % in the engine. Bit-identical (checked at start) | 11, 12 |
| `ARC_MOE_RG_XMX=1` / `0` / `ARC_MOE_RG_XEMU=1` | on for the B-series since 2026-12-08 where moe_rg runs anyway (a two-pass model's chunks such as Qwen4's, chunks under 1,152 tokens, down projections; a B60's Qwen4 UD-IQ4_XS precise 4K 805 -> 841 tok/s, #121) and for Xe3-LPG since 2026-12-16 (a B390, #126, the same: 514 -> 589 tok/s) (gemm::KindEntry::moe_rg_xmx; `=0` off); moe_rg in place of decode + GEMM only with `=1`; off elsewhere (**a Pro B70, 2026-11-17: the 35B's 4K prompt 5,177 -> 4,371, 16K 5,435 -> 4,465 tok/s, slower: stays off**, issue #27) | the MoE expert GEMMs of prompt chunks on XMX from the raw expert rows (moe_rg with DPAS for IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS and the per-32 types; since 2026-12-08 Q4_K / Q5_K too on 16 lanes, where `ARC_MOE_RG_KQ` takes them: a Qwen4 UD-IQ4_XS layer's Q4_K down kept the whole layer off XMX), instead of decode + GEMM from 320 tokens a chunk; Flash Next's down projection too. Bit for bit the DP4a moe_rg's and decode + GEMM's results (checked per expert type at its first use). `_XEMU`: DPAS emulated, tests on a GPU without XMX. A B60 / B70 to measure (the plan's X1) | – |
| `ARC_MOE_X8=1` | off (2026-11-24, opt-in until an A770 measures it) | the MoE expert GEMMs of prompt chunks (decode_w8 + the tile GEMM, chunks of 1,152+ tokens) on 8-lane XMX: `gemm_x8.cl -DMOE_TILES`, for Alchemist and the 140T where XMX is on. Checked at start bit for bit against the DP4a tile kernel; a difference keeps DP4a for the tiles only. An A770's 35B spent 52-57 % of its prompt in the DP4a expert GEMMs and decode_w8 (#45): `bench\gpu_sweep` row `ARC_MOE_X8` | – |
| `ARC_MOE_XW8=1` | off (2026-12-08, opt-in until an A770 or the 140T measures it) | the same expert tiles on 8-lane XMX in wide tiles: `moe_xw8.cl`, 16 tokens × 32 columns a sub-group for the layout with one scale per 32 values (101), 16 × 16 for the per-16 layout (100), two column sub-groups a work-group; gemm_x8's tiles are 16 × 8, so each activation load feeds two or four times the columns, at 256 registers without spills (ocloc 26.40, arl-h and dg2-g10: 241 registers in use for 101, 230 for 100). `=16` takes 16 columns for 101 too (228 in use), for the owners' A B. On an 8-lane iGPU whose XMX stays off (the 140T for Qwen4), the switch alone checks and uses these tiles by themselves, the dense GEMMs on DP4a (`ARC_MOE_XW8_TEST=2` / `3` tests that path on a GPU without XMX). Qwen4 reaches them in fast mode's long chunks, and in precise mode with `ARC_MOE_Q2_GEMM=1` (gate / up). The same order of sums as the DP4a tile kernel: checked at start bit for bit against it, per layout, plain and SwiGLU; a difference keeps the other kernels. Takes precedence over `ARC_MOE_X8` for the layouts 100 / 101; `ARC_MOE_RG_XMX` still takes precedence over both where it applies. `bench\gpu_sweep` row `ARC_MOE_XW8` | – |
| `ARC_GEMM_W8X=1` / `16` / `0` | on for Nanbeige's products off H8 (its precise mode, `ARC_140T=0`) on discrete 8-lane cards (Alchemist), where the start check finds it equal to DP4a and 3 % faster (2026-12-25; not measured on a card yet); off elsewhere | the W8 prompt tile without H8 on 8-lane XMX in wide tiles: `gemm_w8x.cl`, 32 tokens × 16 columns a sub-group (`=16`: 16 × 32), two column sub-groups a work-group sharing the token rows (the split DPAS on discrete cards), layouts 100-103 and 8 (Q8_0's form). The min term of 102 / 103 runs on DPAS too. ocloc 26.40, dg2-g10, layout 101: 21 instructions and 1.6 loads a DPAS in the loop, against ~110 and ~13 of `gemm_x8`, which an A770 ran slower than DP4a (4.6 against 2.7 ms, 512 × 17,408 × 5,120). Bit for bit gemm.cl's DP4a, checked at start a layout at a time: one that differs stays on DP4a. `=1` / `=16` skip the timing and take any model | – |
| `ARC_MOE_RG_GRF=256` / `128` | 128 on Lunar Lake since 2026-12-09 (gemm::GpuDefaults::moe_rg_grf128), 256 elsewhere | `moe_rg`'s DP4a form (a prompt chunk's experts) at 128 registers: every form 0 scratch messages at 128 on lnl-m (ocloc 26.40, 8 types, with and without `-DRG_IMUL` / `-DXCACHE`), the same instructions as at 256. A 140V, Qwen4 35B-A3B UD-IQ3_S precise pp4096 195.5 -> 221.6 tok/s with the one-token tile's `fit` (#128). The XMX form, the folded passes and Inkling's up pass stay at 256. Bit for bit | – |
| `ARC_MOE_RG_KQ=1` / `0` | on for Xe-LPG and Alchemist since 2026-12-08, for the 140T since 2026-12-09 (tof06, #127, Qwen4 UD-IQ4_XS precise pp4096 A B B A 203 -> 319 tok/s, +57 %), for Lunar Lake since 2026-12-09 (a 140V, #128, Qwen4 UD-IQ4_XS precise pp4096 147.0 -> 279.0 tok/s, +90 %; with `ARC_HC_W8` 304.2, 2.1x; measured 2026-12-08, missed then), for the B-series and Xe3-LPG since the same day's owners' runs (a B580's experts at 4K 5,767 -> 2,964 ms, #123; a B390 276 -> 460 tok/s, #126) (`=0` off there; gemm::KindEntry::moe_rg_kq); off on the other kinds until measured (`=1` on) | moe_rg for Q4_K / Q5_K experts too, with their mins (`decode_moe.cl` `RG_MIN`), so layers of Unsloth's UD files (Qwen4 35B-A3B UD-IQ4_XS: down Q4_K) take moe_rg instead of the per-tile kernels. DP4a only (not with `ARC_MOE_RG_XMX`'s XMX form). The laptop: Qwen4 precise pp4096 +23 %; KL-checked, not bit for bit (docs/before-after.md 2026-12-08) | – |
| `ARC_HC_DOWN_GRF=128` / `256` | 128 on the 140T since 2026-12-19 (Qwen4 fast pp4096 622 / 637 -> 653.6 / 653.5 tok/s, +2.7 %, #127), 256 elsewhere (opt-in since 2026-12-18) | Qwen4 / Flash Next prompts: the mixers' down product (`hc_down`) on the DP4a tile with 128 registers a thread, every other product as before. A 140T with every GEMM at 128: `hc_down` 747.5 -> 613.5 ms, the prompt 31 % slower (#127); the switch is for that one product. Bit for bit | [before-after.md](before-after.md) |
| `ARC_HC_W8=1` / `0` | on for the B-series, Xe3-LPG, Xe-LPG and the 140T since 2026-12-08, Lunar Lake since 2026-12-09 (a 140V, Qwen4 UD-IQ4_XS precise pp4096 147.0 -> 154.9 tok/s, `hc_gemm_f32` 2,336 -> 125 ms, #128), Alchemist since 2026-12-10 (an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A 809.8 / 809.9 -> 846.9 / 848.4 tok/s, +4.7 %, the mixers 654 -> 432 ms; with `ARC_MOE_Q2_GEMM` 959.1 / 961.6, +18.7 %; a 140T with `ARC_MOE_Q2_GEMM` and the attention plan's vb, Qwen4 precise pp4096 177.2 / 178.9 -> 196.9 / 197.7 tok/s, #127; a B580's mixers at 4K 900 -> 231 ms, #123; a B390 276 -> 289 tok/s, #126; Meteor Lake 125Hs precise pp4096 +10 % and 183.27 -> 199.38 tok/s, #129; gemm::KindEntry::hc_w8; `=0` off), off elsewhere | Qwen4 / Flash Next's mixers of prompt chunks (`hc_down` / `hc_up`, f32 in both modes) as int8 GEMMs on the exact int8 rows (`ARC_HC_Q8EXACT`'s Q8_0 down, Q8S up), the inputs per 256 values in two passes (values, then their rounding residual); `hc_gemm_q8s` for the Q8S rows. DP4a, every GPU. The laptop: precise pp4096 +7 %. KL-checked, not bit for bit (docs/before-after.md 2026-12-08) | – |
| `ARC_HC_W8_ONE=1` / `0` | on for Alchemist since 2026-12-25 (every Alchemist card with DPAS and the 140T / 130T since 2026-12-26; Xe-LPG without XMX since 2026-12-27), off elsewhere | fast mode only: the down projection of `ARC_HC_W8`'s mixers in one int8 pass with activation scales per 32 values, not two passes per 256. KL-checked, not bit for bit: an A770's 4K prompt -4.7 % GPU time, the KL level (rwbautech-coder, #125, #307; docs/before-after.md) | – |
| `ARC_HC_EXACT=1` | off (opt-in, 2026-12-26; the Arc 140T / 130T only) | the mixers' Q4_K matrices (Qwen4 UD-IQ2_XXS: 80 up projections) loaded as their own steps, exact, as on every other GPU, where this kind requantizes them to Q8_0 (`hc_gemm_f32` lost the GPU on f32 rows, #127). Only where the int8 GEMMs can take the matrix, and those then take its prompt chunks even with `ARC_HC_W8=0`, so none reaches `hc_gemm_f32`. Not run on a 140T yet: measured on an A770 with the 140T's defaults (docs/before-after.md) | – |
| `ARC_HC_UPMIX=1` / `0` | on for Xe-LPG (a 125H, Qwen4 UD-IQ4_XS fast pp4096 +6.8 %), the Arc 140T, Alchemist and the B-series since 2026-12-15, Panther Lake (B390) since 2026-12-16 (with `ARC_HC_CNORM`: a B390 +25 % fast, +7 % precise; a 140T +14.6 % fast, +6.1 % precise; an A770 +4.1 % fast, +2.1 % precise; a B580 +10.8 % fast, +6.2 % precise; a Pro B60 +9.7 % fast), Lunar Lake since 2026-12-22 without `ARC_HC_CNORM` (a 130V +9 % fast, +1.4 % precise; a 140V +4.5 % / +1.1 %; #128); off elsewhere until a card measures it | Qwen4 only, with `ARC_HC_W8`'s int8 mixers: the up projection's two passes and the gated mean of a prompt chunk in one launch (`zero/kernels/hc_x.cl`), the gates kept in registers; bit for bit, checked at each form's first use. `=8` / `16` / `32`: on, with so many tokens a sub-group (default 32 with 16-lane XMX, 8 on Alchemist since 2026-12-23 and on Xe-LP, 16 with DP4a elsewhere) | – |
| `ARC_HC_Q6S=1` / `0` | on for Alchemist since 2026-12-24 (`hc_q6s`), off elsewhere | the mixers' Q6_K rows on the GPU as their own 6-bit steps with one f32 and 16 int8 scales (224 bytes a superblock, `-DHC_Q6S` / `-DHX_Q6S`), not as int8 with 16 f32 scales (320): the same sums bit for bit, 60 MiB less for Qwen4 UD-IQ4_XS. An A770: generation +0.7 % fast, +1.0 % in the default mode, prompt -0.1 %. A 245K's iGPU: `hc_up1` 5 % slower. The B-series not measured yet |
| `ARC_HC_UPMIX_2D=1` / `0` | on for the B-series since 2026-12-23 (`hc_upmix_2d`), off elsewhere | `hc_upmix`'s activation rows in 2D block reads on 16-lane XMX (`-DHX_2D`, 128 registers: 8 tokens fast, 16 precise, `wgy` up to 8), each row's scale read once, bit for bit; a form that does not build or differs keeps the single reads. A B580: `hc_upmix` -30 to -45 %, Qwen4 pp4096 fast +3.4 to +4.8 %, precise about +1 % |
| `ARC_HC_UPMIX_X8=1` / `0` | on for Alchemist (with DPAS) since 2026-12-23 (#284, `hc_upmix_x8`), off elsewhere | `hc_upmix` on 8-lane DPAS (`-DHX_XMX8`, 128 registers: 8 tokens fast Q8S/Q4S, 16 precise/Q8_0, `wgy` up to 8; `=0` off; `=2` emulates `-DX8_EMU` on 8-lane GPUs without XMX), bit for bit; on build failure keeps the fused DP4a form | – |
| `ARC_FN_Q2=1` | off | NemoChonk in two int8 passes, its default until 2026-12-26: the experts' second pass, the K/V cache in f16, the router and the small matrices as the file has them. UD-IQ2_XXS: KL 0.0002-0.0004 against 0.0027-0.0046 in one pass, a third of the prompt speed (a Pro B60: 337 against 1,015 tok/s). On Flash Next and Qwen4's fast mode: only the dense products' second pass (a test) | 9 |
| `ARC_FN_QWEN4=1` | off since 2026-12-24 (its KL measured on prose, not on code; the int8 KV cache it also turned on is the default without it since 2026-12-27; fast mode needs `ARC_H8_DENSE=0` with it: `docs/design-three-modes.md`) | Flash Next with the settings that were Qwen4's alone: the GPU kind's `ARC_HC_CNORM` (bit for bit), `ARC_GDN_AHEAD`, in fast mode `ARC_H8_DENSE` and the plan's `qfx`, in the precise modes the dense products in two planes (`ARC_H8_DENSE=1` with `ARC_H8_W2=2`); a DFlash2 drafter's learned mix (`ARC_DFL_MIX`). Each one's own switch still wins. On the synthetic model `ARC_H8_DENSE` causes all of fast mode's higher KL (0.0002 -> 0.0019 over 1,500 tokens, B580 and A770; 0.0002 again with `ARC_H8_DENSE=0`). Left out: `ARC_MOE_ONE` (it does not take Flash Next's padded experts), 4,096-token chunks on a B580 / A770, the image encoder's XMX forms |
| `ARC_HC_CNORM=1` / `0` | on for Qwen4 on Xe-LPG (a 125H, UD-IQ4_XS pp4096 +12 % fast, +3.9 % precise), the Arc 140T, Alchemist and the B-series since 2026-12-15, Panther Lake since 2026-12-16, in the mixers whose `ARC_HC_UPMIX` form reads the streams (`=1`: in all); off on other GPUs until a card measures it, and for Flash Next until `--dump-logits` of `0` and `1` match on a real file (release 2026.12.15.01 had it on there too on Xe-LPG) | Qwen4 / Flash Next: a prompt chunk's combine done inside the next mixer's norm (`hc_norm_quant -DHN_ADD`); with `ARC_HC_UPMIX` (Qwen4) the normed streams are no longer stored either, `hc_upmix` makes them from the streams and their 1 / rms. Bit for bit, no new VRAM | – |
| `ARC_HC_CNORM_ILP=1` / `0` | on for the B-series but the B70 since 2026-12-25 (a B60 +1.2 %, a B580 +0.4-0.9 % prompt, #302); off elsewhere | `hc_cnorm` / `hc_norm` (a prompt chunk's mixer norms): every stream's values read in one loop before the reductions, instead of each stream's reads after the last stream's reduction (`-DHN_HC`). Bit for bit. The laptop's 125H was already at ~95 % of its bandwidth there and measured it a little slower (422 -> 429-440 ms). A B70 is not measured: `--prof`'s `hc_cnorm` line, 0 against 1, A B B A |
| `ARC_QSA_FX16=1` / `2` | off (2026-12-08; slower on two Pro B60s: attention 399 -> 470 ms at 4K, 4,382 -> 8,285 ms at 16K, [#121](https://github.com/rizagp/inferzero/issues/121)) | Qwen4 / Flash Next's precise-mode prompt attention (QSA's selected blocks) as flash attention on XMX in f16 (`zero/kernels/attn_fx16.cl`) instead of `attn_fa`'s f32 FMAs: 8 tokens a sub-group, f16 q / K / V, f32 sums, P in f16. Chunks of more than 8 tokens; decode keeps `attn_fa`. `1` on 16-lane XMX GPUs, `2` with the DPAS emulated on any GPU (the laptop's check, slow). `ARC_QSA_FX16_WG=NT,NH` its work-group (default `4,1`). Heads of 256 dims only. Checked at first use against `attn_fa` on random data (the start line prints the max difference; more than 2e-2 of the output range: `attn_fa`, "please report"). No spills (ocloc 26.24 / 26.40, Xe2 / Xe3). KL-checked, not bit for bit (docs/before-after.md 2026-12-08) | – |
| `ARC_MOE_RG_FOLD=1` / `0` | on for the B-series since 2026-12-08 (a B60's Qwen4 precise 4K 841 -> 912, 16K 733 -> 786 tok/s on top of XMX, #121) and for Xe3-LPG since 2026-12-16 (a B390, #126: 589 -> 616 tok/s on top of XMX) (gemm::KindEntry::moe_rg_fold; `=0` off), off elsewhere | a two-pass model's (Qwen4's) moe_rg in one launch for both passes (`decode_moe.cl -DRG_Q2A / -DRG_Q2S`: each weight block decoded once for both), and Flash Next's silu(gate) x up in the up pass's store instead of `moe_gelu_mul`: 7 launches a layer -> 3 on XMX. Bit for bit. Not Q4_K / Q5_K (their folded DP4a form spills on ptl-h) nor the 8-lane XMX form. The laptop's DP4a: IQ4_XS gate / up 2x slower with it (829 -> 1,764 ms at pp512) | – |
| `ARC_MOE_Q2_GEMM=1` / `0` | on for the B-series since 2026-12-16 (a B580, #123, Qwen4 GSQ-RCO IQ3_S precise, A B B A, equal logits: pp4096 1,331 -> 1,368 tok/s, pp16384 1,248 -> 1,281; nothing for files whose gate / up are Q4_K / Q5_K, such as UD-Q4_K_XL), for Xe-LPG since 2026-12-08 (the laptop's 125H, Qwen4 precise pp4096 238.4 -> 279.2 tok/s) and the 140T (with `ARC_HC_W8` and vb, +10.9 %, #127), Alchemist since 2026-12-10 (an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise pp4096 A B B A 810.4 / 809.3 -> 912.7 / 911.8 tok/s, +12.6 %; with `ARC_HC_W8` 959.1 / 961.6, +18.7 %), Lunar Lake since 2026-12-20 (a1ex4's 140V, #128, Qwen4 UD-IQ4_XS precise pp4096 plain X Y Y X plain 290.8 -> 333.6 tok/s, +14.7 %, `moe_gateup` 4,331 ms on DP4a -> 1,898 on XMX); off on the other kinds until measured (gemm::GpuDefaults::moe_q2_gemm) | a two-pass model's (Qwen4 precise mode's) prompt chunks of 1,280+ tokens: gate / up through decode + GEMM instead of moe_rg, each group of experts decoded once, the GEMM on the values then on their residual, added, silu(gate) x up after both. Gate / up of Q2_K / Q4_K / Q5_K types stay on moe_rg (the GEMM's tiles have no min term), and so does the down projection of every type unless `ARC_MOE_Q2_DOWN=1` (next row). Not where moe_rg is on XMX. KL against f32 as moe_rg's | – |
| `ARC_MOE_Q2_DOWN=1` | off everywhere (2026-12-09: the laptop +1.7 % by GPU time, within its run-to-run drift, for about twice moe_rg's KL) | with `ARC_MOE_Q2_GEMM`, the Q4_K / Q5_K down projection of those chunks through decode + GEMM too, with the mins: the W8 layout 103 / 102 (`decode_w8 -DW8_MINS`) and an expert tile with the min term (`gemm -DMOE_TILES -DQTYPE=103`, TP 2: no spills on mtl-h / arl-h / dg2-g10 / bmg-g21, ocloc 26.40), the per-16 activation sums from `moe_quant -DMSUM` (about 4 MiB more VRAM). The laptop's Qwen4 35B UD-IQ4_XS precise pp4096: `moe_down` ~2,680 -> ~1,965 ms, `decode_w8` ~750 -> ~1,210 ms; KL 0.00350 -> 0.00569 (prose 480, max 0.112), 0.00176 -> 0.00331 (code 480), the same top token 98.1 / 98.7 %. The old route without the mins gave 0.0104. For the owners of Xe-LPG / the 140T to measure (A B B A at 4K) | – |
| `ARC_MOE_Q2_DOWN=2` (`=3`: with `=1`'s) | on for the B-series and Alchemist since 2026-12-23 (the box's B580 and A770, Qwen4 UD-IQ2_XXS precise pp4096 A B B A: +7.6 % / +11.4 %; KL 0.0080 / 0.0062 prose / code against 0.0070 / 0.0066, the same top token 98.0 % against 97.9 %; the B60 / B70 extrapolated), off on the iGPUs | the down projections without mins that `decode_w8` gives exactly (IQ2_XS, IQ2_S and the other W8 types) through decode + GEMM in precise mode's long chunks, two passes as gate / up, on the plain expert tile: XMX where it is on. `moe_rg` has no XMX form for their per-16 scales, so they ran on DP4a: a B580's Qwen4 UD-IQ2_XXS precise pp4096 spent 504 ms in its IQ2_XS / IQ2_S down at 8-10 TOPS, where fast mode's down runs on XMX at 29. The Q4_K / Q5_K down stays on `moe_rg` (`=3`: as with `=1`). Not bit for bit with `moe_rg` (the same operands, the sums in another order) | – |
| `ARC_MOE_RG_TH=8` | off: 16 (the whole tile) on every kind (2026-12-08; gemm::KindEntry::moe_rg_th) | moe_rg's 16-slot tile in two halves of 8 (`decode_moe.cl -DRG_TH=8`): each half over the whole row, half the sums live, the weights decoded twice. Bit for bit. Removes the 32-byte-register kinds' spills with the users' compiler (ocloc 26.40, 256 registers, every expert type with and without XCACHE: arl-h up to 28 scratch messages, dg2-g10 up to 92, mtl-h up to 94 -> 0, but mtl-h Q4_1 10 -> 189). The laptop's 125H, whose driver builds the whole tile without a spill, is slower with it: Qwen4 UD-IQ4_XS pp4096 205 / 215 -> 168 / 176 tok/s (A B B A). Not Xe-LP (tgllp spills with both forms). Where the driver spills the whole tile, the rebuild takes the halves by itself, but on Xe-LPG iGPUs and Alchemist, whose default keeps the whole tile (`GpuDefaults::moe_rg_whole`, 2026-12-25: faster with its spill). `=16`: the whole tile kept on any kind. A 140T to measure | – |
| `ARC_MOE_RG_TM=32` / `64` | off: 16 on every kind (2026-12-08; gemm::KindEntry::moe_rg_tm) | moe_rg's XMX form on 16 lanes (the B-series, Xe2 / Xe3 iGPUs) in tiles of 32 / 64 slots (`decode_moe.cl -DRG_TM`): each expert weight row decoded once for 32 / 64 slots instead of once per 16. `moe_scan -DTM2` writes those tiles as a second list in the same launch; every other kernel, and the DP4a form that checks the XMX one at its first use, keep the 16-slot tiles. Bit for bit (each slot's steps are the 16-slot tile's). 0 scratch messages with the users' compiler (ocloc 26.40, 256 registers, bmg-g21 / bmg-g31 / lnl-m / ptl-h, every XMX expert type, with XCACHE and emulated); the 16-slot forms' code unchanged (the same ISA as before). Where the 8-lane form or `ARC_MOE_RG_TH=8` runs, 16. The B-series and the B390 to measure (pp4096 / pp16384, `ARC_MOE_RG_TM=32` and `=64` against unset), then the default where it wins | – |
| `ARC_VIT_XMX=1` / `2` | on for Qwen's image encoders but Flash Next's on the B-series since 2026-12-18 (a Pro B60 727 -> 420 ms, KL 0.00042; a B580 626 -> 360 ms), on the 140T and Alchemist since 2026-12-22 (a 140T 5,360 -> 3,901 ms, #127; an A770 1,427 -> 1,219 ms, #125; the same tokens), off elsewhere (docs/before-after.md 2026-12-16, 2026-12-18); `=0` off | The image and audio encoders whose weights stay in f16 (Qwen4, the Qwen3.6 35B, Flash Next, Gemma 4; a dense Qwen model only with `ARC_VIT_Q2=0`): their matrix products as f16 DPAS, 16 or 8 lanes by the GPU, instead of f32 multiply-adds (`zero/kernels/vit_x.cl`). Not bit for bit: each input row is rounded to f16 after scaling it by a power of two; the weights are unchanged and the sums stay f32. One picture, 32 tokens, emulated: KL mean 0.0010-0.0090, max 0.075, the same top tokens (docs/before-after.md). Checked at first use against the form without XMX on random data, which stays if they differ. `2`: the DPAS emulated on any GPU, for tests; `ARC_VIT_XMX_LANES=8` / `16` picks its lanes | - |
| `ARC_VIT_ATTN_XMX=1` / `2` | as `ARC_VIT_XMX`, since 2026-12-18 (both: a Pro B60 727 -> 260 ms, a B580 640 -> 226, KL at most 0.0007; a 140T and an A770 are slower with it: docs/before-after.md 2026-12-16, 2026-12-18); `=0` off | The attention of every Qwen image and audio encoder and of Gemma 4's image encoder, the dense models' included, and since 2026-12-25 of NemoChonk's (heads of 128; on by default on the B-series since 2026-12-26, with `ARC_VIT_XMX`: a Pro B60 4,622 -> 821 ms, #283; not on 8 lanes): scores and P . V as f16 DPAS, 16 or 8 lanes, after one launch a layer that lays the whole spans of 16 rows of K and V out for it in place. Not bit for bit: P is rounded to f16. 256 registers, but 128 for heads of 64 at 16 lanes. Checked at first use against `vit_attn_rows`, which stays if they differ. `2` and `ARC_VIT_XMX_LANES`: as above. `pp_kit vit` times it and the products without a model | - |
| `ARC_INK_F32_AHEAD=1` / `0` | on with 16-lane XMX since 2026-12-27 (a B580: a token of UD-IQ4_XS 18.2 -> 17.9 ms); off on Alchemist (an A770 is slower with it) and without XMX | Inkling 2, one token and the drafts' rows: the router and the sinks (`ink_mm_f32_sg`) ask for their whole row of f32 weights before the loop and read it in blocks; bit for bit, no memory | – |
| `ARC_INK_DOWN_RG=1` | off everywhere (2026-12-15) | Inkling 2 on 16-lane XMX: the prompt's expert down projection through moe_rg on the raw rows, in tiles of 64 slots (`ARC_MOE_RG_TM=16` / `32` another size), while gate / up stay on decode + GEMM. Without it the down takes decode + GEMM too, in tiles of 16. Chunks of 320+ tokens, layers whose down is not NVFP4 (moe_rg folds its two scales per 32). Checked against DP4a at a type's first use. A B70 and a B60 to measure (pp4096 / pp16384, unset against `=1`) | – |
| `ARC_W8SB_UNROLL=1` / `0` | on for the kinds with 16-lane sub-groups (B-series, Lunar Lake, Panther Lake, a Max) since 2026-12-08 (gemm::GpuDefaults::w8sb_unroll), off elsewhere | `decode_w8_sb` (the raw rows to W8 before the prompt GEMM, `decode.cl -DW8_UNROLL`) with its superblock loops unrolled. Rolled, they read the superblock's copy at run-time offsets, so it went to private memory: ocloc 26.40 bmg-g21 / bmg-g31 / lnl-m / ptl-h Q6_K 22, IQ4_XS 18, Q4_K with mins 34, requantized Q4_K 82 / Q2_K 62 scratch messages, the same at 256; unrolled 0, with requantized Q4_K / Q2_K at 256 on the B-series and Lunar Lake (`w8sb_q4k256`; Panther Lake 0 at 128). Bit for bit | – |
| `ARC_W8_ROWS=16` / `32` / `64` | 64 on Alchemist (an A770: `decode_w8` 137 -> 125 ms in Qwen4's 4K prompt, fast mode) and, by architecture, the Arc 140T / 130T since 2026-12-27; 16 on every other kind | `decode_w8_sl`: the rows of an expert a work-group decodes, so that more of them share one copy of the type's tables; fewer where they do not fit in 40 KiB of local memory; bit for bit | – |
| `ARC_PROMPT_GRF=128` / `256` | 256 since 2026-12-11: the W8 decode on Alchemist and the Arc 140T (gemm::GpuDefaults::w8dec_grf256), `gated_norm_quant`, `conv_state_update` and `hc_gate_mean_quant` on Alchemist (chunk_grf256); 128 elsewhere (but requantized Q4_K / Q2_K where `w8sb_q4k256` says so) | these prompt kernels' registers a thread, all of them on any kind when set. The W8 decode (`decode_w8_sb` / `_sl` / `_vb`) runs in prompts only; the other three take it over 8 rows, and 1-8 rows keep 128. An A770 (#125), the 27B IQ3_S pp4096: the decode 52.4 -> 15.9 ms; a 140T (#127): 160.9 -> 92.0 ms. Bit for bit | – |

| `ARC_MOE_SMALL_GRF=256` / `128` | 256 on Alchemist since 2026-12-08 (gemm::GpuDefaults::moe_small256); on the 140T only its prompt chunks' tiles since 2026-12-09 (moe_small256_chunks: its 1-8 token forms, built with `-DGU_TWO`, have 0 scratch messages at 128 on arl-h, the chunk tiles 5-174; tof06's 140T, #127, Qwen4 fast `--chunk 128` A B B A: tg16 13.24 / 17.26 / 16.61 / 14.76 tok/s, `--mtp` 16.12 / 17.98 / 17.55 / 16.50), 128 elsewhere | the per-tile expert kernels' smaller forms (`moe_gateup_q` / `moe_down_q`: prompt tiles of 4-8 tokens, MTP's verification, and Q3_K / Q5_K at 1-2 tokens) at 256 registers. With the owners' compiler (26.40) they spill at 128 on the 32-byte-register kinds: an A770's logs (#125) 1,024-1,696 bytes a thread; ocloc 26.40 dg2-g10 / arl-h / mtl-h up to 219 scratch messages, 0 at 256. Bit for bit. The laptop's 125H (Windows driver) 4 % slower with it at 128-token chunks, so not its default | – |
| `ARC_MOE_Q2F_GRF=256` / `fit` | fit on Xe-LPG, the 140T and Lunar Lake since 2026-12-09 (gemm::GpuDefaults::q2f_fit; a 140V's generation moe_down 221.5 -> 181.9 ms over 64 tokens, #128), Alchemist since 2026-12-10 (an A770, #125, Qwen4 35B-A3B UD-IQ4_XS precise `--bench-pp 512 --n 128 --prof-gen` A B B A: tg128 34.64 / 35.44 -> 36.72 / 36.15 tok/s, `moe_gateup` 251.5 -> 225.5 / 222.7 ms, -10.9 %; bit-identical SHA256, 0 spills), 256 elsewhere | precise mode's one-token expert tile (`moe_gateup_q` / `moe_down_q -DQ2F -DTM=1`) at 128 registers for the expert types that spill nothing there on the kind (ocloc 26.40, with and without the expert cache; `q2f_t1_fits128` in `zero/gemm/strategies/expert.h`). Meteor Lake: gate / up Q4_0, Q8_0, IQ2_XXS, IQ3_XXS, IQ4_NL, IQ4_XS; down Q4_0, IQ2_XXS, IQ4_NL, IQ4_XS. 140T / Alchemist: gate / up also Q6_K, down also Q2_K. B-series, Lunar / Panther Lake: the twelve types checked. The laptop's 125H, Qwen4 35B IQ4_XS gate / up 448 / 443 -> 407 / 406 ms over 64 tokens; every 256 form tried was slower ([kernel-limits.md](kernel-limits.md)). The 140T follows the 125H until its owner measures it. Bit for bit | – |
| `ARC_GRF=all=128` / `all=256` / `name=128,name=256,...` | not set: a test, never a default (2026-12-09) | every kernel's register file by hand, over the family switches (`ARC_MOE_GRF`, `ARC_MOE_SMALL_GRF`, the kinds' defaults): `all=` every program, a kernel's build name (`grf-names` lines in runz's `--prof` with `ARC_GRF` set) that kernel only; the names win over `all=`. One start-up line says the overrides. Failsafes: Xe-LP has no 256-register mode, so 256 is ignored there (said); a kernel whose launch asks more work-items than its build at the other register file takes keeps its own build (said); the spill warning still names any form that spills. The register file only: the same logits. `bench\gpu_sweep -Grf` sweeps it per model, phase and kernel ([kernel-limits.md](kernel-limits.md): 256 must beat 128) | – |
| `ARC_MOE_RG_XMX=1` on 8-lane GPUs | off (2026-11-24, opt-in until an A770 measures it) | moe_rg's 8-lane XMX form (`decode_moe.cl -DRG_SG8`): the expert GEMMs of prompt chunks straight from the raw rows, without the decode_w8 pass, for layers whose three expert types have one scale per 32 values (IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, the per-32 types); the same first-use check per type as on 16 lanes. Takes precedence over `ARC_MOE_X8` for those layers | – |
| `ARC_MOE_DPASW=1` | off: on an A770 faster than plain XMX in these kernels, slower than their DP4a default (Qwen3.6 35B-A3B, 4K prompt, GPU ms, 2026-12-26: `gemm_x8` 2,250 -> 1,856, `moe_rg` 2,236 -> 1,800, the default 1,566). Until that day the compiler turned the fused pair off there and the start check kept DP4a (skipzx-lab's A770, #45) | the split DPAS (dpasw, a fused EU pair) in `ARC_MOE_X8` and the 8-lane `ARC_MOE_RG_XMX`; the start check falls back to DP4a | – |
| `ARC_IQ3S_TILE=1` | off (**a Pro B70, 2026-11-18: slower**, 35.24 -> 32.7 tok/s, `gemm_gate` / `up` / `down` 176 / 167 / 173 -> 186 / 185 / 195 ms, hashes equal, issue #27) | dense IQ3_S rows (the 27B GSQ-RCO's FFN) repacked as planes in pairs of superblocks at load, in place; the one-token GEMV reads each lane's bytes by block reads without the local window and its barriers. Bit-identical. The laptop (bandwidth-bound) is no faster; the B70 (decode-bound, FFN GEMVs ~62 % of the bandwidth) to measure (plan G5, issue #27) | – |
| `ARC_MOE_GEMM_PAD=1` / `0` | on on discrete cards with 16-lane XMX since 2026-11-17 (a Pro B70's Flash Next 4K prompt 1,182 -> 1,414 tok/s, issue #27), off elsewhere | MoE models with padded experts (Flash Next: 640 in rows of 768): the gate / up of prompt chunks of 1,152+ tokens through decode + the int8 GEMM (XMX on discrete cards) instead of the per-tile DP4a kernel; down stays on `moe_rg`. Bit-identical (laptop, KL 0.00000). Slower on the laptop (no XMX: the decode of every expert costs more than the GEMM saves); a B70's Flash Next spent 45 % of its 4K prompt in the per-tile gate / up | – |
| `ARC_HOST_KEEP_GB` / `ARC_HOST_WEIGHTS_GB` | automatic (no cap since 2026-11-23) / automatic | a dense model larger than the card (the 27B on a 12 GB B580): the weights past what leaves `ARC_HOST_KEEP_GB` of the card free stay in pinned host memory, read over PCIe (once per prompt chunk, on every token in generation); at most the RAM free less 4 GiB. Automatic since 2026-11-18: the model's buffers and the context's KV cache, the card's whole reported memory. `ARC_HOST_WEIGHTS_GB=N`: N GiB there, 0 none. Bit-identical logits; generation slows with the share | d-dorok's B580 12 GB, PCIe 3.0, Linux, the 27B (issue #37): automatic 1.02 GiB in RAM at 4K (tg 3.53, pp 1,783), 1.63 at 16K (2.58, 1,865); `ARC_HOST_KEEP_GB=0.75` 0.49 GiB at both (4K: 7.08 / 1,877; 16K: 4.77 / 1,890), 12.24 GiB in use of the 11.33 reported with no slowdown at 16K; 0.5 at 4K: the prompt 701 tok/s. **On that card and driver, 0.75 is the setting to use**; the default keeps a margin for drivers that do not take the excess |
| `ARC_HOST_CPU=0` / `1` | on on discrete cards since 2026-11-19 (a B580's 27B 7.11 -> 13.70 tok/s with 0.49 GiB in RAM, 4.54 -> 11.88 with the default 0.85 GiB; d-dorok, issue #37), off on iGPUs | the weights `ARC_HOST_KEEP_GB` / `ARC_HOST_WEIGHTS_GB` put in host memory computed by the CPU for one token (`zero/cpu/engine_hostcpu.h`): each such matrix requantized at load to int8 with a scale per 32 (~1.1 bytes a weight of RAM), its GEMV on the CPU (AVX2, SSSE3 or plain C) against the GPU's int8 activations, only the vectors over the bus; a host wait per matrix. KL-checked, not bit-identical. For cards whose PCIe is slow next to their RAM (a B580 on PCIe 3.0: llama.cpp, which runs the layers it cannot fit on the CPU, 11.4 tok/s on the 27B against 7.1) | the laptop (the GPU reads host memory at full speed there, so no gain is possible): the 4B with 1 / 2 / 4 GiB on the CPU, KL against f32 token by token 0.00138 / 0.00156 / 0.00174 (all on the GPU 0.00336), generation 19.7 -> 13.1 tok/s at 1 GiB; the 27B with 0.5 GiB: the same 48 greedy tokens, 5.03 -> 4.22 tok/s. A B580 to measure (issue #37) |
| `ARC_W8_PARTIAL_GB=auto` / `N` / `0` | auto on discrete cards since 2026-11-16 (dense models whose weights are decoded just in time; not split models, MoE models or the 140T preset); on 16-lane iGPUs with a GPU share of 64 GiB or more since 2026-11-17 (at most 16 GiB until 2026-12-03, the size measured, then the room after the context as on a card, said at start; a B390's 27B 4K prompt 540-552 -> 583-592 tok/s with 16 GiB, issue #1); off on other iGPUs (a 140T's 27B with 26 GiB resident: 357 -> 176 tok/s, issue #5) | the decoded W8 copies of the layer matrices loaded first stay resident in the room the model, its buffers and its context leave, so a prompt chunk decodes only the rest (a Pro B70's 27B 4K prompt 2,490 -> 2,694 tok/s with 15.7 GiB resident, issue #27). `N`: N GB on any GPU. Bit-identical (one decoder) | 3 |
| `ARC_DRIVER_RESERVE_GB=N` | 0.5 on every GPU (1.2 until 2026-11-08) | GPU memory left to the driver in every memory plan (`--ctx auto`, the expert cache, resident weights); 0 to 8; also `--driver-reserve-gb N` | – |
| `ARC_XRAM_GB=N` / `0` | discrete cards: one GPU the free RAM less 16 GiB; a split model at most 32 GiB per GPU and 128 GiB in all (since 2026-11-17); iGPUs none | MoE experts read from the SSD kept in pinned host memory, copied to the card from there on a later miss; also `serverz --expert-ram-gb N` | [multi-gpu.md](multi-gpu.md) |
| `ARC_XPREDICT=1` / `stats` | off on every kind | streamed MoE models in one-token steps: layer l+1's router on layer l's MoE input, its top 8 experts not cached read from the SSD into staging while layer l runs, a record used only if the routing chose its expert (nothing evicted). For qwen35moe only (an allow-list; elsewhere `=1` is off, said once, nothing run; Qwen4's guesses caught 47-49 % of the misses at 2.1-2.7 wasted a caught). `stats`: the guesses' hit rate per layer, no reads, any standard-router MoE model. Bit-identical. The laptop, the 35B, tg128 cold: 4 GB +9.3 %, 8 GB +5.3 %, 14 GB (98 % hits) +0.8 %, mostly off. `ARC_XPREDICT_MIN=N`: engaged while the last 8 tokens missed >= N experts a token (4). `ARC_XPREDICT_BATCH=N`: records read together (2; 1 +5.1 %, 4 +9.6 %, 8 +8.0 % at 4 GB). A card with the RAM tier full to measure | – |
| `ARC_W8_RESIDENT=1` | off | MoE models that stream their experts: the dense matrices' W8 copies stay resident even when the experts do not all fit (an A/B test) | – |
| `ARC_W8_RESIDENT=0` | off | MoE models that stream their experts, on one GPU, with experts smaller than the card's memory (not DeepSeek-V4.1 / Inkling 2, and off elsewhere with a message): the dense matrices' W8 copies are decoded just in time and the expert cache takes their room; the prompt runs in chunks of max_chunk with its checkpoints on the server's token path (zero/engine_setup.h `plan_weights`), as with resident weights. A runz call with more tokens than max_chunk still goes layer by layer, as with no switch. Off elsewhere: said once, nothing changes | – |
| `ARC_X16=1` | off | the f16 XMX GEMM for W8 weights, on discrete cards with XMX and iGPUs with 8-lane DPAS (the 140T: `gemm_x16.cl -DX16_SG8`, since 2026-11-08); taken once its results match DP4a within f16 rounding. `ARC_X16_TRY=1`: on any GPU, DPAS emulated where it has none (tests). **A B60 (manoreken2, 2026-11-14): 27B 4K prompt 1,522 -> 1,522 tok/s, no gain: stays off.** | 6, 8 |
| `ARC_140T=0` | on, on GPUs with 8-lane DPAS (the 140T, Alchemist) for Qwen dense models with weights decoded just in time; Muse Glimmer, Nanbeige4.3 and Spark-X2.6 take it by the same rule (Nanbeige4.3 and Spark-X2.6: KL and speed not measured yet, 2026-12-24) | the Arc 140T preset off: per GEMM, chunks of 512+ tokens take XMX + H8 on `gemm_xw8` (32 x 16, 256 registers, packed operands, `WGX=2`, the norm fused), shorter chunks and resident weights the DP4a default (140T 27B 4K: 214 before `gemm_xw8`, 390 tok/s on release .07). `=1` with `ARC_XMX_TRY=2`: the preset on a GPU without XMX, for tests. Alchemist cards (the same XMX as the 140T) take it since 2026-11-16, and since 2026-11-18 also where their decoded weights would fit and stay resident (an A770's 4B 4K prompt 3,600 -> 4,821 tok/s, KL 0.0039, issue #35; `--budget N` keeps resident DP4a, the log says why the preset is off); an A770's 27B 4K prompt 1,223 tok/s (issue #36). Its weights stay decoded just in time (no `ARC_W8_PARTIAL_GB=auto`) | 8 |
| `ARC_XMX_FORCE=1` | off | on Alchemist: XMX without the start's speed check, still checked against DP4a bit for bit. The iGPUs with XMX skip that speed check by themselves since 2026-12-26 | 8 |
| `ARC_X8_W=1` | off | 8-lane GPUs with `ARC_XMX_FORCE=1`: gemm_x8 with one sub-group for both 8-column halves of a 16-column group, the activations loaded once (ocloc `arl-h`: 28 % fewer memory messages and 17 % fewer instructions per DPAS, no spills at 256 registers and 16 tokens); bit-identical | 8 |
| `ARC_GEMM_GRF=128` on 8-lane GPUs | 256 there | the default register file for gemm_x8 too (no spills at 16 tokens without `ARC_X8_W`; spills with it or with 32 tokens, except H8). Since 2026-11-08 also the DP4a GEMM of iGPUs (it spills there: 6x slower on the 125H) | 8 |
| `ARC_GEMM_CG` on iGPUs | 1 | since 2026-11-08 also the DP4a GEMM of iGPUs without XMX switches, when set (bit-identical) | 8 |
| `ARC_GEMM_WPF=n` | off | the XMX prompt GEMM prefetches its weights n 64-value chunks ahead (4: the next superblock), within its column group; bit-identical (2026-11-08) | 8 |
| `ARC_H8_SWI=0` | on | `swiglu_quant` before an H8 down GEMM again; by default the rotation reads the up GEMM's output (silu(gate) * up in f32) itself and `swiglu_quant` is left out (2026-11-12, the same results: the 27B on the laptop +2-2.5 % a prompt; a B60's 27B 4K prompt with both 1,024.5 -> 1,080.9 tok/s, issue #4) | 8 |
| `ARC_FFN_GELU=1` | off (opt-in, 2026-12-24, not measured yet) | models whose FFN is gated through the exact gelu (Spark-X2.6): prompt chunks compute gelu(gate) * up in the up GEMM, as silu models do, so `swiglu_quant` is left out where the down GEMM is on H8 and `ARC_GEMM_XW_GU` applies | 8 |
| `ARC_H8_OUT=1`, `ARC_ATTN_FX=1`, `ARC_ATTN_XMX=1` for Muse Glimmer, Nanbeige4.3 and Spark-X2.6 | off on every GPU, whatever the kind's default (2026-12-24, not measured yet), but `ARC_ATTN_FX` for Nanbeige4.3: the kind's default since 2026-12-27 (a B580's 4K prompt +47 %, 32K 2.28x) | the attention output rotated by the kernel that gates it (bit for bit); the prompt attention as flash attention on 16-lane XMX, at the model's head size and with its sliding windows and rings (checked against `attn_q8` at start; needs a KL); `attn_q8` on 16-lane XMX (bit for bit) | 8 |
| `ARC_H8_REUSE=0` | on | H8 GEMMs on the same input (q / k / v, gate / up, qkv / z) rotate it before each GEMM again, instead of once (`h8_act`; 2026-11-12, the same results: the 27B on the laptop 400 -> 256 rotations a prompt, -30 % of their time) | 8 |
| `ARC_H8_FUSE=0` | on | H8's weight rotation after `decode_w8` again, instead of in one pass with the decode (`decode.cl h8r_decode`); the same values | 8 |
| `ARC_H8_GRF=128` / `256` | 128 on discrete cards with 16-lane registers since 2026-11-17 (a Pro B70's 27B 4K prompt 2,725 -> 2,772 tok/s, `h8_decode` 61.9 -> 43.7 ms, the same logits; issue #27), 256 on iGPUs | the H8 rotation kernels (`h8r_colmax`, `h8r_weights`, `h8r_act`, `h8r_decode`, `rmsnorm_h8r`) at 128 registers, twice the threads per core, on GPUs whose registers hold 16 floats (Xe2 / Xe3: the B-series, Lunar / Panther Lake); ignored on Xe-LPG (the 125H, 140T, 285H), where 128 spills 8-16 KB. ocloc `bmg` / `ptl` (2026-11-17): no spill in any of them at 128. The register file changes no arithmetic; a B60 / B70 / B390 to measure (`--prof`: `h8_decode`, `h8_act`) | – |
| `ARC_XMX_SPEED=1` | off | the start-time speed check (a model-sized GEMM, XMX against DP4a) on every GPU with XMX, and under `ARC_XMX_TRY` (tests): DP4a then stays where it is faster. Without the switch only Alchemist runs it, for models outside its preset (the iGPUs too until 2026-12-26) | 8 |
| `ARC_XMX_TRY=1` / `2` / `3` | off | tests on a GPU without XMX (or any GPU): the XMX check and switches as if it had XMX; `2` DP4a in place of DPAS (right), `3` a wrong kernel (the check must refuse it). With `ARC_140T=1`: the 140T preset emulated | 8 |
| `ARC_NO_SG8=1` | off | the 16-lane kernels on a GPU with 8-lane sub-groups (tests) | – |
| `ARC_GEMM_2D=0` / `ARC_GEMM_2D_PF=0` | on, where the driver offers them with XMX | the XMX prompt GEMM's activations by 2D block loads (one load for 8 token rows x 64 bytes), with a prefetch of the next 64 bytes; these switches turn them off | 8 |
| `ARC_H8=0` | on for Qwen dense models on GPUs with 16-lane XMX: discrete cards (with `ARC_GEMM_CG=4`) and, since 2026-11-17, iGPUs where XMX passed its checks (the B390, Lunar Lake: 1 column group); and in the 140T preset; since release 2026.11.26.03 also on Xe-LPG iGPUs without XMX (Meteor Lake, Arrow Lake-S: `h8_dp4a_`, every prompt chunk) for Qwen3.5 dense models whose decoded weights stay resident or that have a Q4_K / Q5_K FFN (the 4B's 4K prompt +2-5 % and KL 0.0122 -> 0.0017; the 9B +3-5 % at 4K, -16 to -29 % under 1K tokens; an Arrow Lake-S's 4B +3.9 % at 4K, +4.1 % at 512, #97). Not on Xe-LP (Iris Xe, UHD), whose compiler spills H8's rotation | H8 off (2026-11-08: B60 27B 512 / 4K / 16K 615 / 766 / 706 -> 677 / 1,024 / 937 tok/s with it; a B390's 27B 4K prompt 258-268 -> 546-560 with H8 on `gemm_xw`, KL 0.00175, issue #1) | 8 |
| `ARC_H8_PARTS=0` / `1` / `2` | the model's mode: 0 in every model's so far | the matrices H8 runs on where it is on: all it takes / not the FFN's down product / the FFN's gate and up products only. The others keep a scale every 32 values: more exact, slower prompts (KL and top tokens: docs/design-three-modes.md) | – |
| `ARC_HEAD_Q2=1` / `0` | the model's mode: off in every model's so far | the output head alone on two int8 passes, for a model whose other products run on one. One token reads the head's weights once for both. Not with a logit softcap, on Flash Next, Qwen4 or DeepSeek-V4.1. The greedy token is then found by a launch of its own | – |
| `ARC_H8=1` | off | the H8 GEMM (QUEUE 31.12): weights and activations Hadamard-rotated, int8 with one scale per column and per token; DPAS on XMX, DP4a else; iGPU too. Qwen models rotate the activations from f32 (`ARC_H8_INT=1`: from int8). `ARC_H8_SB=1`: one scale per 256 values, as the B60 ran it on 2026-11-06. `ARC_H8_D=1`: with random signs. On a B60's 27B the fastest so far (918 tok/s against 764); slower than the default on the laptop **A B60 on the 35B-A3B (manoreken2, 2026-11-14): 4K prompt 3,536 -> 3,491 tok/s, generation 73.8 -> 75.5; KL against the default 0.0077 (USAGE.md, 20 chunks), within the limit but no gain: stays off for MoE models.** | 8 |
| `ARC_GEMM_XW=1` | on where H8 is on by default (discrete cards since 2026-11-13, 16-lane iGPUs since 2026-11-17) (gemm_xw 32 x 64: a B60's 27B 512 / 4K / 16K prompts 691 / 1,067 / 979 -> 717 / 1,292 / 1,170 tok/s) and in the Arc 140T preset (gemm_xw8 32 x 16 at 256 registers, 2026-11-11: 27B 4K prompt 214 -> 299 tok/s); off elsewhere; `=0` off | the H8 (per-column / per-token scale) prompt GEMMs through `gemm_xw.cl` (QUEUE 33.4, 2026-11-11): a sub-group holds 32 tokens x 64 columns instead of 16 or 32 x 16, so each 64-value chunk of activations is loaded once for 64 columns and each column group's weights once for 32 tokens (twice the DPAS work per byte loaded). Bit-identical to `gemm.cl` (checked at start bit for bit; the laptop with DPAS emulated: the 4B's logits identical at every shape). `_TM=16/32/64` (32), `_NC=1/2/4` (16-column groups; 4 on 16 lanes, 1 on 8; 6 / 8 on 16 lanes for sweeps), `_GRF=128` (256); `_TRY=1`: on any GPU with H8, DPAS emulated where it has none (tests); `_LANES=16`: the 16-lane kernel on an 8-lane GPU, emulated (tests); `bench\xw_sweep.ps1`. ocloc `bmg`: 32 x 64 at 256 registers no spills (128 DPAS a superblock), at 128 registers 5.6 KB spilled; the smaller shapes no spills at either | 11 |
| `ARC_GEMM_XW_2D` | on on discrete cards since 2026-11-17 (`=0` off; iGPUs `=1`; `=2` the loads only) | a failed start check runs the plain form (a B60 under Windows fails the full form in the add modes, and its loads alone were slower than plain, 1,705 vs 1,726, issue #4; a B60 under Linux passes it, issue #19);  a Pro B70's 27B 4K prompt 2,768 -> 2,853 tok/s, 2,897 with the weights and activations prefetched 2 chunks ahead (then the default with it when `ARC_GEMM_XW_PF` / `_PFD` are unset; without 2D that prefetch is slower, 2,711), logits identical (joshdev-de, issue #27). 16-lane XMX with 2D block loads (B-series, Lunar / Panther Lake): `gemm_xw` reads a chunk's 32 activation rows in one 2D message, a column group's weights in one, and writes C 8 rows a message; the same bytes in the same DPAS operands (ocloc `bmg` / `ptl`: sends 489 -> 77, instructions 7,957 -> 6,866, no spills), checked at start, a failed check keeps the plain form. Not the 32 x 96 tiles (spill). A card to measure (2026-11-17) | - |
| `ARC_GEMM_XW_WGX=1` / `2` / `4` / `8`, `ARC_GEMM_XW_LOCK=1` | 4 on discrete cards with 16-lane XMX (since 2026-11-15: a Pro B70's 27B 4K prompt +3.7 %, issue #27), 2 in the Arc 140T preset, so on the 140T and Alchemist (since 2026-11-17: the 140T's 27B 4K prompt 368 -> 390 tok/s, issue #5), 1 on 16-lane iGPUs (the B390) and other 8-lane GPUs; `LOCK` off everywhere | `WGX` column sub-groups per work-group beside the token ones (the widest count up to it that divides a matrix's column blocks; fewer token sub-groups past 32 a work-group at 256 registers), so the work-group shares its activations in L1 as well as its weights; `LOCK` a split barrier around each 64-value chunk, the work-group in step. 16 lanes since 2026-11-15 (after another engine's prefill GEMM); 8 lanes (`gemm_xw8`) since 2026-11-17, with the packed 32 x 32 tile allowed (`_NC=2`); 8 lanes take 2 or 4 only. Bit-identical (checked at start; the laptop, DPAS emulated: the 4B's and 27B's logits identical; ocloc `arl-h`: no spills); `bench\xw_sweep.ps1 -Group` | 13 |
| `ARC_GEMM_XW_PACK=0` / `1` / `2` / `3` | 3 in the Arc 140T preset (the 140T, Alchemist), 0 elsewhere | 8 lanes: the activations (1), the weights (2) or both (3) written in `gemm_xw8`'s DPAS operand order by the kernels that make them (`h8r_act`, `rmsnorm_h8r`, `h8r_decode`, `h8r_weights`), no repacking pass. The 140T's `xw_peak` (2026-11-13): the 27B's FFN shapes 23.4 -> 25.0 TOPS at 4K. The same values in another order, checked at start | 12 |
| `ARC_GEMM_XW_DPASW=0` / `1` | on on discrete 8-lane cards (Alchemist) since 2026-11-23 (skipzx-lab's A770, the 27B 4K prompt 1,703.7-1,715.0 -> 1,774.4 / 1,772.1 tok/s, gemm_gateup 584.7 -> 538.9 ms, issue #45), off elsewhere | the big prompt tile's DPAS in its split form over fused EU pairs (`dpasw`): each sub-group of a pair reads half of the token operand from local memory. Bit for bit, checked at start; a failed check drops only it | 12 |
| `ARC_H8_NORM=1` / `0` | on in the Arc 140T preset since 2026-11-17 (the 140T's 27B 4K prompt 368 -> 382 tok/s, logits identical, issue #5), on on discrete cards since 2026-11-18 (a Pro B70: 2,890 -> 2,972 tok/s, `h8_act` 88.4 -> 60.3 ms, hashes equal, issue #27; the B60 of 11-14, 1,522 -> 1,509, was before the 128-register default), off on iGPUs except Xe-LPG with H8 for rotation blocks of up to 512 values (since release 2026.11.26.03: the 125H's 4B, `h8_act` + norm 297-305 -> 244-249 ms over a 4K prompt, logits identical; the 1,024-value form spills there and isn't built) | the norm of a layer's input and the H8 rotation of its rows in one kernel (`rmsnorm_h8r`), which leaves the rotated rows for the GEMMs that read them; bit-identical | 13 |
| `ARC_H8_SB`, `ARC_H8_INT`, `ARC_H8_D`, `ARC_H8_HB=N`, `ARC_H8_DEC_PRIV=1`, `ARC_H8_DEC_R=n` | off / off / off / 1024 / off / 4 | tests of H8: one scale per 256 values, the rotation from int8, random signs, the largest rotation block, `h8r_decode` loading each superblock into a lane's registers (as before 2026-11-14) instead of local memory, rotation blocks per work-group (1 / 2 / 4 / 8) | 8 |
| `ARC_GEMV_GU=1` | off | one token: the FFN's gate and up GEMVs in one launch of 2F rows instead of two of F (QUEUE 33.5, 2026-11-11), each row as in its own launch; bit-identical. The laptop: no faster (27B ~3 % slower); `decode_try.ps1` row `GEMV_GU=1` | 7 |
| `ARC_GDN_CONV_EPI=1` | off (2026-12-05) | one token: a DeltaNet layer's short conv and its history update run in the qkv GEMV's last step instead of the separate `gdn_conv` (one launch a layer fewer); not with the two-pass activations (Qwen4 / Flash Next precise), splits, drafts or batches; bit-identical. The laptop: not faster (the 35B-A3B 1.5-3 % slower, `gemm_qkvz` 73.0 -> 64.6 GB/s); B-series to measure | 2 |
| `ARC_GDN_SLOTS=1` / `=0` | the kind's (2026-12-28) | several chats in one step, one token each: a DeltaNet layer's short conv and recurrence (`gdn_conv`, `gdn_recur`) each run once for all of them, each chat on its own state, not once a chat, one after the other; on by default on Alchemist, the B-series, Xe-LPG and the iGPUs with XMX (Qwen3.5 4B with 8 chats, ms a step: an A770 32.5 -> 29.5, a B580 23.8 -> 22.3, a 245K 152.1 -> 149.1; one chat the same; the iGPUs with XMX not timed); bit-identical. Not in a pass that checks drafts |
| `ARC_GDN_NORM_EPI=1` | off (2026-12-07) | one token: a DeltaNet layer's gated norm and int8 quantization (`gated_norm_quant`) run at the end of `gdn_recur` instead of a launch of their own: the last of a superblock's 4 work-groups to finish does them (one launch a layer fewer); any model with DeltaNet, Qwen4's precise mode included; not on splits, drafts, batches or H8's rows; bit-identical. The laptop: flat (launches a token 27B 837 -> 789, 35B-A3B 632 -> 602, Qwen4 892 -> 862); B-series to measure | 2 |
| `ARC_X16_TM` / `_GRF` / `_CG` | 32 / 256 / 1 | its tiles and register file | 6 |
| `ARC_GEMV_GRF=256` / `128` | 128; 256 on the 140T / 130T since 2026-12-12 (Qwen4 fast +2.8 %, #127), and for the fused two-pass GEMV at 4+ rows a sub-group on 8-lane GPUs (2026-12-07) | the single-token GEMV's register file. On Alchemist and Xe-LPG the fused two-pass forms (Qwen4's precise mode, Gemma 4) spilled with 128 (Q5_K 36 scratch messages a thread, ocloc 26.24); with 256 none. `=128` keeps 128 for those too; bit-identical | 2 |
| `ARC_ROPE_TAB=0` / `1` | on on Alchemist and the B-series since 2026-12-12 (an A770's 27B tg128 +2.6 %, a Pro B60's Qwen4 precise +1.1 %; the other cards not measured), off on the iGPUs | the Qwen models' rotary angles from one launch a pass, not in every attention layer (`attn_prep`); not for batched conversations or image rows; 2 MB at a chunk of 8,192; bit-identical | - |
| `ARC_DFL_Q4=0` / `1` | on for Spark-X2.6 on every GPU since 2026-12-25 (with the drafter a B580 +3 to +5 %, an A770 +1 to +5 %; the other cards not measured), off for other models' GGUF drafters | a GGUF drafter's float matrices (`--dflash`: Spark-X2.6's DSpark file is BF16) loaded as Q4_0 rows, not Q8_0, as the safetensors drafters' are: 18 bytes read where Q8_0 has 34, about 47 % less GPU memory for them; the drafts can change, the answers not | - |
| `ARC_KV_BLK=1` | off, not measured yet | prompt chunks of the models on `attn_prep` (Qwen3.5 / 3.6, Muse Glimmer, Nanbeige4.3, Spark-X; not with `ARC_KV_V4R`, nor the float attention): K and V go to the int8 cache a 16-key block at a time, whole cache lines through 4-8 KB of local memory a work-group, where each token's sub-group scattered its words and bytes over the block's lines; no extra VRAM; meant to be bit-identical (`test_fa` compares every byte) | - |
| `ARC_GV_IQ3S=1` | off | single-token IQ3_S weights through `gemv_v` (straight into registers) instead of `gemv`'s local window; bit-identical; the 125H 6 % slower (27B step 210 -> 223 ms), a B60 to measure (2026-11-08) **A B60 (manoreken2, 2026-11-14): generation 23.0 -> 16.3 tok/s, slower: stays off.** | 2 |
| `ARC_MOE_GR_GU` / `ARC_MOE_GR_DN` | 1 / 4 | rows per sub-group of the experts' gate / up and down GEMVs for one token (`bench\decode_try.ps1` rows for MoE models) | 2 |
| `ARC_INK_Q16_XMX=1` / `=0` | Inkling 2 Mini's NVFP4 experts in prompt chunks on XMX: four DPAS a 64-value step, each on one half of a 32-value block with the other half's weights zero, as every 16 values have their own scale (`gemm` QTYPE 9; `gemm_x8` on 8 lanes, opt-in). At 128 registers (`ARC_MOE_GRF=256`: 256). Checked against DP4a at start, bit for bit; another result keeps DP4a. 1 on the B-series since 2026-12-27 (a B580's 4K prompt about +5-7 %), on the 140V / 130V and B390 by their architecture; 0 elsewhere |
| `ARC_INK_MIX_BATCH=1` / `=0` | Inkling 2's block mixing in prompt chunks (`ink_mix_batch`): up to 15 sums behind one barrier in place of 10 barriers a sum, the same additions in the same order, bit for bit. 1 on Alchemist since 2026-12-27 (an A770 150 -> 90 ms of a 4K prompt) and on the 140T / 130T by architecture; 0 elsewhere (a B580 99 -> 105 ms) |
| `ARC_MOE_GEMM_Q8=1` / `=2` / `=0` | 1 on the B-series since 2026-12-18 for the one-pass MoE models (Qwen3.5 / 3.6, Qwen4's and Flash Next's fast mode; a Pro B70, Qwen4 Q8_0 fast pp4096 1,644 -> 1,903 tok/s, +15.8 %, #122), off elsewhere, in the precise modes, for Inkling 2, DeepSeek-V4.1 and Gemma 4 | long prompts of MoE files with Q8_0, Q4_0, IQ4_NL or Q5_0 experts: every layer through `moe_rg` or decode + GEMM, where one such layer kept the whole model on the per-tile kernels. `=1`: Q8_0 layers through `moe_rg` at every chunk size; `=2`: through decode + GEMM. ~78 MB more GPU memory with a 35B. The 125H, 4-layer test files, pp4096: +55-60 % with `=1`. KL-checked, not bit-identical to off. Not for Inkling (its own `ARC_INK_MOE_GEMM`) or several GPUs in a tensor split | [before-after.md](before-after.md) |
| `ARC_MOE_LEAN=0` / `1` / `2` | 1 on the B-series since 2026-12-18 (a Pro B70, Qwen4 fast pp4096 3,863 -> 4,163 tok/s, +7.7 %, #122; a B580's kit 1.13-1.54x a matrix, #123) and on Xe3-LPG (the B390) since 2026-12-20, at 128 registers in every pass there (n005's kit, #126: below), off elsewhere; since 2026-12-18 (later) not for the per-32 experts' form (Inkling's IQ4_NL / Q5_0 / NVFP4 files: a B70 +0.8 / +1.9 % without it, ~0 on another B70 and a B60), which only the switch set by hand takes. `=2` says at the start where its 2D form runs; since 2026-12-19 the down takes the 2D form (c + b) by default on the B-series where the lean tile is on (a B70's kit 0.794 -> 0.771 ms, #122) | the lean expert tile on 16-lane XMX: a slot's 64 bytes in one read and the sum times its scale in f32, the same bits as the tile before; a start check compares it and keeps the old tile on a difference. `=2` (opt-in): also the down projection's 8 slots in one 2D block read with the f32 scale (a B580's kit 1.21x / 1.57x per 32 / 16), its own start check | – |
| `ARC_MOE_TILE_AHEAD=0` / `1` | on the B-series for the per-16 layout's gate / up since 2026-12-19 (a B70's kit: gate 0.817 -> 0.761, up 1.103 -> 1.057 ms; the per-32 gate and the per-16 down slower, #122); on Xe3-LPG for every lean tile since 2026-12-20 (the B390's kit, n005, #126, today's tile -> a + b ahead, both at 128 registers: gate per 32 2.65 -> 1.83, down per 32 3.63 -> 2.78, gate per 16 3.73 -> 2.18, up situ per 16 4.70 -> 2.66 ms); off elsewhere; `=1` every lean tile | the lean expert tile reads the next step's activation rows before this step's DPAS, the same bits (with `ARC_MOE_LEAN`'s forms a and a + b, not its 2D form) | – |
| `ARC_MOE_W8_INLINE=0` / `1` | 0 on every kind | decode + GEMM's expert tile decoding its own weights into local memory, no `decode_w8` pass: 1 the column group's whole K at once (2026-12-19; a Pro B70 slower at every width, #122). Bit for bit with `decode_w8` + the tile (`gemm_check --stage experts` compares them on the card, on a standard MoE model such as Qwen3.6; with `ARC_MOE_RG_MAX=0 ARC_MOE_GEMM_MIN=16` where the card's 1,408-token chunk takes moe_rg). Its slab form (`=2`, 2026-12-21) was deleted the same day (the 140V -13 %, #128); `=2` now takes `=1`. `--prof` prints the tiles per expert |
| `ARC_MOE_FOUR_SEQ=1` / `0` | on for Alchemist (an A770, Qwen4 UD-IQ2_XXS fast, a 4K prompt +10 %) and the 140T / 130T (by architecture, not measured) since 2026-12-26, off elsewhere (a Core Ultra 5 245K's iGPU: the experts 1-2.5 % slower) | decode + GEMM's DP4a expert tile for the types with four scales a 64 values (IQ2_S, IQ2_XS): each part of 16 values summed and scaled before the next, so 16 tokens fit the registers side by side instead of 8. Bit for bit | – |
| `ARC_MOE_W8_CACHE_GB=auto` / `N` | off on every kind | keeps decoded copies of the prompt chunks' experts in GPU memory that the model, the context and the expert cache leave free: `auto` all of it but 1.5 GiB (discrete cards), `N` at most N GiB. For cards where every expert fits the GPU; not for experts with a residual (the default and precise modes' one-scale form). Bit for bit (WitcherWanderer, #305) |
| `ARC_MOE_XUNPACK=0` / `1`, `ARC_MOE_XUNPACK_NT=1`..`8` | 0 on every kind; NT 4 | the same expert tile decoding its weights into registers instead of local memory (2026-12-21): each lane decodes its column's superblock once for NT 16-slot tiles of the expert, then their sums run over it in turn; no local copy, no barrier, no K limit. =1 turns the decoding tile on too. Bit for bit with `decode_w8` + the tile (`gemm_check --stage experts` has a row for it, "into registers"). Its gain is capped at `decode_w8`'s share of a prompt (`--prof`: about 8 % on a Pro B50, 13-15 % on a B70); NT trades decodes for registers (256 a thread). 16-lane XMX and the DP4a form; the 8-lane XMX tile (`gemm_x8.cl`, the 140T and Alchemist) has no such form yet. Only where the tile runs on XMX (emulated XMX too, for the checks); on DP4a the plain tile, said once (2026-12-22: every DP4a reading a loss, the Arc 140T's Qwen4 4K prompt 664 tok/s against 595 / 209 / 544 / 473 at XUNPACK_NT 1 / 2 / 4 / 8, #127). A B580 (#123, Qwen4 IQ3_S fast 4K): -5.9 / -7.8 / -15.8 / -14.3 % at NT 1 / 2 / 4 / 8, `decode_w8` 225.7 -> 11.1 ms but the tiles 339 -> 674-863 ms |
| `ARC_MOE_ONE=0` / `1` / `16` / `32` / `64` | 1 in Qwen4's fast mode on a B580 and a B60 since 2026-12-24, in its precise modes there and on Alchemist since the same day (every Alchemist card with DPAS since 2026-12-26); on the iGPUs with XMX since 2026-12-26, in the modes the cards of the same lanes take it; on Xe-LPG without XMX (DP4a) in every mode since 2026-12-27; off elsewhere | the experts of prompt chunks (XMX of 16 or 8 lanes, else DP4a) with one weight scale a column and one activation scale a token (`moe_one.cl`, its weights from `decode_w8_one`): the sums stay in the DPAS accumulators; 16 slots × that many columns a sub-group (1 = 64). Precise mode runs both passes in one tile. Not bit for bit: KL-checked. Extra VRAM: one more copy of a chunk's expert inputs, ~16 MiB at 4K, twice that in precise mode, and `ARC_MOE_ONE_RES`'s 32 MiB |
| `ARC_MOE_ONE_RES=0` / `1` / `2` / `3` | 3 in the precise modes, 0 in the fast mode (with `ARC_MOE_ONE`) | the matrices whose rounding to one scale is kept in a second plane of 4 bits a value and added in the same tile: 1 the gate and up, 2 the down, 3 all, 0 none. Without it the experts are faster and less accurate |
| `ARC_MOE_ONE_T8=0` / `1` | 1 on Alchemist and the iGPUs with 8-lane XMX since 2026-12-28; 0 elsewhere, not timed there | with `ARC_MOE_ONE`: a tile of 8 slots or fewer skips the products of its empty second 8 rows; bit for bit |
| `ARC_MOE_XGROUP=0`..`8` | 0 on every kind | decode + GEMM's expert tile after `decode_w8` reading each superblock's decoded words and header into registers once for N 16-slot tiles of the expert, not once a tile (2026-12-21): a work-group per column group and expert, `ARC_MOE_W8I_WY` sub-groups (8). At a 4,096-row chunk an expert has ~8 tiles, so its weights are read up to N times less. Bit for bit with the tile (`gemm_check --stage experts`: its row "the tile groups over decode_w8's words"). 256 registers; not with the decoding tile (`ARC_MOE_W8_INLINE` / `ARC_MOE_XUNPACK` win), situ, the lean tile (`ARC_MOE_LEAN`, on by default on the B-series: it wins, one line), or the 8-lane XMX tile. Only where the tile runs on XMX (emulated XMX too, for the checks); on DP4a the plain tile, said once (2026-12-22: every DP4a reading a loss, the Arc 140T's Qwen4 4K prompt 664 tok/s against 595 / 209 / 544 / 473 at XUNPACK_NT 1 / 2 / 4 / 8, #127). Two B70s (#131, `ARC_MOE_LEAN=0`): -11.9 / -15.5 / -31.9 % at N 2 / 4 / 8; a B580 (#123): -12.6 / -15.2 / -18.3 % at N 2 / 4 / 8, the lean tile alone +4.2 % |
| `ARC_MOE_ROUTE_EPI=1` / `0` | on Alchemist since 2026-12-24 (an A770: the Qwen3.6 35B 68.7 -> 72.7 tok/s, Qwen4 56.0 -> 57.9); off on every other kind until measured | one token of a MoE model with a shared expert (Qwen3.5 / 3.6, Qwen4) or of Inkling 2, on one GPU: the routing (`moe_route`) runs in the last step of the launch that writes the router's logits, done by the sub-group that finishes last (one launch a MoE layer fewer); bit for bit |
| `ARC_MOE_ROUTE_ROWS=0` | on, every kind | the expert routing of a check's 2-8 rows (drafting, batched slots) in one launch, `moe_route_rows`, instead of `moe_route`, `moe_scan` and `moe_scatter`; bit for bit; =0 the three launches |
| `ARC_ATTN_DS_ROWS=0` | on, every kind | the decode attention of a check's rows that split their keys alike in one launch, a work-group a row, instead of a launch a row (`attn_dsplit`, `attn_decode`, `attn_combine`); bit for bit; =0 a launch a row |
| `ARC_MOE_RL_GU_S=N` / `ARC_MOE_RL_DN_S=N` | 2 on Alchemist and the B-series since 2026-12-25 (Qwen4 UD-IQ2_XXS with DFlash2, with 4-slot tiles: an A770 +3.9 % on code, +4.6 % on a long prompt; a B580 +3.8 % on a long prompt, +4.4 % on prose); 1 on every other kind until measured | a check's 2-8 rows: the expert gate / up's and down's work-groups take N row groups in turn (1-8), so each stages its decode tables once for all of them; bit for bit. Those kinds' two-pass tiles of 5-8 rows also hold 4 slots instead of 8 (`ARC_MOE_TM_SMALL=8`: as before) |
| `ARC_MOE_ROWS_AHEAD=0/1/2` | 1 on the B-series (and 16-lane iGPUs) for MXFP4 experts since 2026-12-28 (NemoChonk UD-Q4_K_XL on a Pro B60 and four Pro B50s: a drafted pass 31.8-31.9 -> 30.8-30.9 ms); 0 on every other kind and type until measured | a check's 2-4 rows: the expert gate / up and down run a loop by the slots a tile holds (one, two, or up to 4), with a step's activations loaded once for its rows; bit for bit. 1 / 2: any type with a vector decoder, the down's steps unrolled that many at once. 5-8 rows keep their loop (their tiles of 8 slots would spill) |
| `ARC_DFL_ONE=0` | on, every kind | DFlash2's own products in one int8 pass where the model runs two (Qwen4's precise modes); only the drafts can change, the model checks each one in its own passes; =0 the model's passes |
| `ARC_DFL_P=P` | 0.5 for Qwen4 on Alchemist and the B-series since 2026-12-25; 0.3 otherwise | DFlash2 stops drafting where the probability of its path falls below P: higher drafts fewer tokens and checks fewer rows; the text is the same at any value |
| `ARC_DFL_TOPK=0` | on, every kind but a tensor split | DFlash2's candidates found on the GPU instead of whole logits rows read back and searched on the CPU; =0 the whole rows |
| `ARC_MOE_GU_SWQ=1` / `0` | off on every kind | one token of a MoE model with a shared expert (Qwen4, Qwen3.6): the shared expert's SiLU and int8 quantization (`swiglu_quant`) run in the routed experts' gate / up launch (`moe_gateup_q -DGU_SWQ`, one more row of work-groups), one launch less per MoE layer (2026-12-22). The same function (`ops.cl` `swiglu_sb`), so the logits bit for bit; its output goes past the FFN input in the activation buffers, no new memory. Only on the per-tile route (ExpertSmall) without the H8 float copy, not Gemma 4, Inkling 2 or DeepSeek-V4.1 | – |
| `ARC_QSA_SLM=1` / `0` | off on every kind | Qwen4 / Flash Next: `qsa_select`, the sparse attention's top-k of a row's block scores, copies the scores into local memory once and runs its four radix passes, the equal count and the mask from there, not from global memory each pass (2026-12-21). One work-group of 256 a row, as before; the same mask and list bit for bit. Sized per 2,048 blocks of the row; where that does not fit in the GPU's local memory beside 2 KB, today's kernel. At 16K one token's `qsa_select` took 56 us a layer on a B70 (5 % of a token) and it grows with depth |
| `ARC_QSA_PAR=0` / `1` / `N` | from 32,768 blocks on the B-series and the iGPUs with 16-lane XMX (140V / 130V, B390 / B370) since 2026-12-28, off elsewhere | NemoChonk, Qwen4 / Flash Next and the QSA 27B: `qsa_select`, the sparse attention's top-k of a row's block scores, over many work-groups (`qsa_par_hist`, `qsa_par_mask`) in a pass of 1-8 tokens whose rows see at least 32,768 blocks (`=0`: never; `=1`: that limit on any kind; `=N`: N blocks), where no list of seen tiles is written; `qsa_select` has one work-group a row, so one Xe core reads every score several times. Seven short launches instead of one; the same mask bit for bit. NemoChonk after 135K tokens (a block a token) on four B50s and a B60, layer split: a plain token 46.6 -> 38.0 ms; at 4K and 9K no gain, after 18,785 tokens a drafted pass slightly slower (45.4 -> 45.8 ms), after 34,820 both faster (a plain token 36.8 -> 36.1), so the limit |
| `ARC_H8_DENSE=0` / `1` / `2` | on for Inkling 2 and Qwen4's fast mode on the B-series since 2026-12-18 (a Pro B70: Inkling 2 pp4096 / 16K +3.9 / +3.5 %, Qwen4 fast +5.4 / +5.6 %, #122); for Inkling 2 on Alchemist since 2026-12-18 (later) (an A770, GSQ IQ3_S +10.3 %, #125) and Qwen4's fast mode on Alchemist since 2026-12-23 (#125); for Inkling 2 on the 140T since 2026-12-19 (pp4096 323 -> 337.7 tok/s, +4.4 %, generation unchanged, #127); for Qwen3.6 35B-A3B on the B-series and Alchemist since 2026-12-26 (UD-IQ4_XS pp4096: an A770 2,540 -> 2,839-2,919 tok/s, a B580 4,428 -> 4,733), in its fast and balanced modes, not in precise (98 % the same top token asked, 97.4-97.6 % read); off elsewhere (`=1` for Qwen4 fast on the 140T to try; `=2` the DPAS emulated, tests) | the larger dense prompt products in H8 on the XMX wide tile: H8's rounding, so other logits (Qwen4 fast KL 0.0148 -> 0.0182 over all positions, inside its ~0.05; Inkling 2 inside 0.015; Qwen3.6 35B-A3B at most 0.0108 against f32). Not the precise mode, a split model or resident weights | – |
| `ARC_H8_W2=0` / `1` / `2` | 2 in Qwen4's precise modes on a B580 and a B60 since 2026-12-24, and every Alchemist card with DPAS since 2026-12-26 (`ARC_H8_DENSE` is then on there too), off elsewhere | with `ARC_H8_DENSE=1` in Qwen4's precise modes: the rotated weights in two int8 planes, the value and its rounding's residual, so the larger dense prompt GEMMs run as three products (activations x weights, the activations' residual x weights, activations x the weights' residual). `=2`: the three in one launch (`gemm_xw.cl -DXW_W2`), C written once, the same sums as `=1` and C to the last bit (checked at the first use), on 16-lane XMX; on 8 lanes (Alchemist, the 140T) `gemm_xw8.cl -DXW_W2` through local memory, where the activations' residual takes steps of 1/254 of their scale, so that both residuals' products share one sum. The three launches elsewhere | 0 |
| `ARC_XDEEP_MIN=N` | 2,048; Inkling 2 on Alchemist since 2026-12-18 (later): off (an A770, real text, 82 % of the experts streamed: first prompt +9.5 %, warm +6.0 %, generation +2.4 %, #125) | the tokens a prompt chunk needs before the expert cache reads every missing expert of the next layer at once (the deep prefetch); `1000000` turns it off. Other kinds not measured without it | – |
| `ARC_MOE_TM`, `ARC_MOE_TM_SMALL`, `ARC_MOE_RG_MIN` / `_MAX`, `ARC_MOE_GEMM_MIN`, `ARC_MOE_GR_DN_S` | 16, by tokens (2 / 4 / 8), 320 / 1,280 (2,048 on Xe-LPG), 1,152, 4 (8 on Xe-LPG's one-pass form since 2026-12-19, bit for bit) | the MoE kernels' choices: tokens per expert tile, the tiles of 2-8 token steps, the chunk sizes that take `moe_rg` (the int8 GEMM on the raw expert rows) and decode + GEMM, the shared expert's down GEMV rows | – |
| `ARC_GEMV_MT_GRF=256` | 128 on GPUs with 16-lane XMX (discrete cards, Lunar / Panther Lake) | the 2-8 token GEMV's register file (MTP, DFlash2, batches) | 7 |
| `ARC_GVROWS=1/2/4` | by matrix size; 2 on Alchemist for one token of a dense model since 2026-12-12 (two A770s' 27B +1.1 / +1.2 %, #125); 1 on Alchemist without ARC_BATCH since 2026-11-19 (an A770's 27B: gemm_down 395.7 -> 321.2 ms over 32 tokens; in the model unbatched +4.8 %, batched -0.6 %; issue #45) | rows per sub-group of the codebook GEMV (gemv_v's types); bit-identical | 2 |
| `ARC_GEMV_MT_ROWS=1..8` (a test) | the rule (by matrix size); at least 2 on Xe-LPG since 2026-12-19 (not Q6_K; the laptop's Qwen4 `--mtp` +1.6 % fast, +3.9 % precise, bit for bit) | the 2-8-row GEMV's (`gemv_mt`, verification passes) rows a sub-group; not `gemv_mt_v` nor one token | – |
| `ARC_GEMV_PF=1` | on on discrete cards with 16-lane XMX for MoE models (since 2026-11-12: B60 35B 79.93 -> 88.91 tok/s) and for dense models with `ARC_GEMV_DB=0` (dense models took it 2026-11-08 to 11-15: B60 27B 22.33 -> 23.08); off on iGPUs and 8-lane GPUs; `=0` / `=1` force it | the single-token GEMV issues all its rows' reads of a step first (bit-identical; the laptop iGPU, forced: 8 % slower, 5.23 -> 4.82 tok/s on the 27B; a B60, 2026-11-06, best of 2: 27B 22.39 -> 23.11, 35B 84.08 -> 83.88) | 7 |
| `ARC_GEMV_DB=1` / `0` | on on discrete cards with 16-lane XMX for dense models since 2026-11-15 (a Pro B70's 27B 31.9 -> 32.3 tok/s, logits identical, issue #27) and on Alchemist for dense models since 2026-12-13 (an A770's 9B +3.0 %, #125), off elsewhere; setting `ARC_GEMV_PF` (or `ARC_GV_PROBE`) turns the default off | the single-token GEMV's window reads one window ahead (`decode.cl -DGEMV_DB`), in place of the prefetch; bit-identical | 10 |
| `ARC_GEMV_WAVE=0` / `1`, `ARC_GEMV_WAVE_MT=0` | (Alchemist, 2026-11-18: all three GEMV switches slower on an A770, which keeps them off: the 27B 12.77 tok/s default, `WAVE=1` 8.57, `PF=1` 7.53, `DB=1` 7.75, `WAVE=1 PF=1` 10.73; hansong80, issue #35, release .05) on on discrete cards with 16-lane XMX since 2026-11-16, off on iGPUs and 8-lane GPUs | the GEMVs' rows per sub-group from the GPU's thread count (one token: 4 or 1; 2-8 tokens: 3-5, whichever fills the last round best), not by type. A Pro B70's 27B generation 32.3 -> 35.2 tok/s, MTP with 4 drafts 66.0 -> 70.6 (joshdev-de, issue #27); bit-identical. `_MT=0`: only the 2-8 token part off; `ARC_GVROWS` turns it off | 14 |
| `ARC_GEMV_SPLITK=1` (`=2` logs each shape) | off (2026-11-24, hibagus #91) | a single-token GEMV with few rows for the GPU: S sub-groups share a row group, each every S-th step, their sums in a fixed order; G rows and S chosen so the most sub-groups fit one round of the threads, the default rows where none fits. One Max 1550 stack: the 27B +2.7 %; a Pro B70 level. Another order of sums (KL as main, the text the same); `ARC_GEMV_SPLITK_FORCE=S` a test | 14 |
| `ARC_GV_PROBE=1` / `2` | off | a measurement, the output is wrong: `gemv` reads the weights without decoding them (1) or decodes without streaming (2); compare `--prof-gen`'s GEMV rows | 10 |
| `ARC_GDN_CHUNK=1` / `2` / `3` | off (`gdn_recur`; `3` measured on a Pro B70 2026-11-15: `gdn_chunk_x` 295 ms against 244, the 4K prompt -3 %, issue #27) | the DeltaNet of prompt passes (32+ tokens) in chunks of 32 (QUEUE F33.1, 2026-11-09): `1` `gdn_chunk` (vector, 4 work-items per state row, any GPU), `2` its 16-float local reads, `3` on XMX: `gdn_chunk_x` (16-lane DPAS) or `gdn_chunk_x8` (8 lanes, the 140T), checked at start against `gdn_chunk`. Not bit-identical: KL (`bench\f33_sweep.ps1`) | 9 |
| `ARC_GDN_AHEAD=0` / `1` / tokens | **on** (2,048) on the B-series for Qwen3.5 / 3.6 / 3.8 and Qwen4; off for Flash Next and NemoChonk (not KL-checked) and elsewhere | the DeltaNet of prompt passes of 256+ tokens with its small products made ahead (`gdn_ahead.cl`: `gdn_kq`, `gdn_abt`, `gdn_state`), in pieces of 2,048 tokens (`1`, the default) or the given multiple of 32, checked at start against `gdn_chunk`; no extra VRAM. 8-lane XMX (Alchemist, the 140T) has a form of its own (`gdn_ahead8.cl`), and NemoChonk's three updates a token go in blocks of 16 tokens, checked against `gdn_recur`: both opt-in, not run on a GPU yet. Not bit-identical: KL. A Pro B60, one layer of 8,192 tokens without a model (`bench/pp_kit`, #121): `gdn_recur` 9.31 ms, pieces of 2,048 6.98, 1,024 7.08, one piece 7.35; in the engine, Qwen4 fast, A B B A: pp4096 2,425 -> 2,529 tok/s (+4.3 %), pp16384 2,191 -> 2,225 (+1.6 %, noisy) | 9 |
| `ARC_GDN_FAST=0`..`7` | 0 on every kind | `ARC_GDN_AHEAD`'s three kernels staged in local memory, a sum: `1` `gdn_state` (and 4 state rows a sub-group), `2` `gdn_kq`, `4` `gdn_abt` (the key heads' products made once for the value heads that share them). Bit for bit. A Pro B70, Qwen4 UD-IQ4_XS, `7`: the three kernels 83.1 -> 46.3 ms at 4K, the prompt +4.1 % fast, +2.4 % precise (WitcherWanderer, #306) | – |
| `ARC_GDN_XEMU=1` / `8` / `16` | off | with `ARC_GDN_CHUNK=3` or `ARC_GDN_AHEAD`: DPAS emulated on any GPU, in its own / the 8- / 16-lane form (tests) | 9 |
| `ARC_GDN_L1PF=D` | 2 on discrete cards, 0 on iGPUs | `gdn_recur` prefetches token t+D's q / k / v into L1 (`cl_intel_subgroup_buffer_prefetch`; ignored where the driver lacks it). joshdev-de's B70, the 27B IQ3_S 4K prompt: `gdn_recur` 293 -> 263 ms, 2,216 -> 2,247 tok/s; 2 / 4 the same, 8-32 slower. chumbleyjl's B70, the 27B UD-Q5_K_XL: `=8` the lowest `gdn_recur` (253 -> 228 ms), the prompt within noise (issue #27, 2026-11-15). Bit-identical. `=0` or `=1`: off (the kernel already loads one token ahead) | — |
| `ARC_GDN_PF=2` | off | `gdn_recur` holds 2 tokens' operands in registers. A B70: 293 -> 305 ms, slower; spills at 4 (16 lanes) and at 2 on 8-lane iGPUs. Bit-identical. While it is on (2 or more), `ARC_GDN_L1PF` does nothing: the PF loop has no L1 prefetch | — |
| `ARC_GDN_FUSE2=1` | off | `gdn_recur` sweeps the state once a token: token t's update with t + 1's first sum, 8 chains in flight instead of 4 (2026-11-22, for the A770, where 768 threads of it run on 512 EUs). Bit-identical. Slower on the laptop's 125H (throughput-bound there); not with `ARC_GDN_PF`  Measured slower on an A770 (skipzx-lab, #45: gdn_recur 338 -> 392 ms, the 27B 4K -1.9 %): kept off | — |
| `ARC_GEMM_SPLIT=N` | H8 GEMMs: 34 on the B-series, 17 on iGPUs and in the Arc 140T preset (Alchemist since 2026-11-18: an A770's 27B 4K prompt 1,150 -> 1,223 tok/s, KL 0.0011 against 34, issue #36); the W8 / f16 GEMMs 17 | superblocks per split-K piece of a matrix with K > 8,192 (the 27B's FFN down: 2 pieces at 34, 4 at 17, 1 at 0). A B70's 27B 4K prompt: 34 +3.1-3.2 % (`gemm_down` 253 -> 214 ms), 0 +2 %; KL against the plain path 0.00145 / 0.00152 / 0.00155, max 0.039 / 0.052 / 0.090 (17 / 34 / 0; issue #27, 2026-11-15). Not bit-identical | — |
| `ARC_ATTN_FX=0` / `1` / `2` | on on discrete cards (16-lane XMX) since 2026-11-15 and on 16-lane iGPUs where XMX passed its checks since 2026-11-17 (a B390's 27B 4K prompt attention 377 -> 160 ms, issue #1); off on the 140T, Alchemist and the 125H | `attn_fx` (PR #29): the plain causal prompt attention as flash attention on XMX, 8 query tokens a sub-group so every int8 DPAS has 8 rows, 32-key spans read from the int8 cache with an L1 prefetch, 32 sub-groups a work-group. Sliding windows, images, Flash Next's sparse masks and Gemma keep `attn_q8`. A Pro B70's 27B: attention 2.6-2.8x faster, prompt +4 % at 4K, +17 % at 16K, +51 % at 64K; KL 0.00152 -> 0.00146. Checked at start against `attn_q8` (else `attn_q8`). `0` `attn_q8`, `1` forced, `2` without the check (timing tests only); `ARC_ATTN_FX_WG=NT,NH` (an alias of `ARC_ATTN_PLAN=nt=NT,nh=NH` since 2026-12-05), `ARC_ATTN_FX_PF=0`, `ARC_ATTN_FX_PFD=1`-`4` (the prefetch N spans ahead), `ARC_ATTN_FX_GRF=128` (the default register file; both since 2026-11-23 for the Max 1550's sweep, the same results), `ARC_ATTN_FX_QRE=1` (2026-12-04, off by default on every kind until a Windows B60 / B70 A B B A: the query read again each span instead of held, 32 registers fewer, the same results; the Windows drivers spill the default form 2.2-2.5 KB a thread, this one not; the kind's entry `fx_qre`, `zero/gemm/kind_defaults.h`), `ARC_ATTN_FX_DEFS` for tests | 9 |
| `ARC_ATTN_X8=1` / `2` | off (opt-in since 2026-11-20). **Measured slower on both 8-lane GPUs, dead:** the A770 1.4-1.6x slower; PascalSoftwares' Arc 140T (#5, .20) the 27B 4K prompt 395 -> 382 tok/s (-3 %). **Removed on 2026-11-23** (attn_x8.cl and ARC_ATTN_X8 / _WG / _PSH / _LAZY): 8-lane GPUs keep attn_q8 | `attn_x8` (`zero/kernels/attn_x8.cl`, QUEUE A6 / T4): `attn_fx` for 8-lane XMX (the A770 / A750, the Arc 140T), whose prompts otherwise run `attn_q8` on DP4a. The scores computed transposed (keys as the DPAS rows, a token a lane: K read in full cache lines, the softmax in-lane), P turned to the A layout by one 8 x 8 transpose a span; heads of more than 128 dims over two sub-groups that add their integer partial scores through SLM. The same start-up check against `attn_q8`. `=2`: the DPAS emulated by DP4a on any GPU with 8-lane sub-groups (tests: the 125H). `ARC_ATTN_X8_WG=NT,NH` (default: all q heads of a KV head, 16 sub-groups); `ARC_ATTN_FX=0` turns it off too; `ARC_ATTN_FX_DEFS=-DX8_QH` holds q in registers (spills on dg2). `ARC_ATTN_X8_PSH=1` (2026-11-22, opt-in): the softmax made once a head of 256 dims, not by both of its sub-groups (P shared through SLM, one barrier a span), bit for bit (`ARC_ATTN_FX_DEFS` reached the build only from that day) . `ARC_ATTN_X8_LAZY=1` (opt-in, parked): one rounding fewer in the P . V update where no maximum moved, KL 0.00059 (max 0.0157) on the 27B | 9 |
| `ARC_ATTN_XMX=0` | on on discrete cards with 16-lane XMX since 2026-11-10 (B60, 64K prompts: 4B +11.7 %, 9B +8.4 %, 27B +2.1 %, 35B +10.2 %) and on 16-lane iGPUs where XMX passed its checks since 2026-11-16 (a B390 at 65K: 4B 950 -> 1,079, 35B 795 -> 904 tok/s, issue #31); off on 8-lane GPUs and the 125H; `=1` forces it | the prompt attention's integer dot products (`attn_q8`) as int8 DPAS, bit-identical, checked at start bit for bit (QUEUE F33.2, 2026-11-09; 16-lane DPAS, Qwen); `ARC_ATTN_XEMU=1`: emulated (tests) | 9 |
| `ARC_GEMV_SMALL_WG=1` | off (on on discrete cards 2026-11-10 to 11-12: a B60's 27B no gain, 23.71 without against 23.72 tok/s, gemm_ab 13.35 -> 12.72 ms; its 35B 80.35 without against 55.85 tok/s, package 18acafc); `=1` forces it | the single-token GEMV of a matrix with at most 512 sub-groups (DeltaNet's alpha / beta, 96 rows; MoE routers) in work-groups of 4 sub-groups instead of 16, spread over more Xe cores; bit-identical |10 |
| `ARC_WIDE_ROWS=0` | on (every GPU) since 2026-11-10 | the 1-8 token row kernels that quantize for the next GEMV (`swiglu_quant` on the Qwen and MoE paths, `rmsnorm_quant`, `gated_norm_quant`, `attn_gate_quant`) in one work-group per row, as before; by default their superblocks spread over many work-groups; bit-identical |10 |
| `ARC_STREAM_WIDE=0` / `1` | 0 on the B-series and the iGPUs with 16-lane XMX (140V / 130V, B390 / B370) since 2026-12-27, 1 elsewhere | NemoChonk's `stream_read` in a 1-8 token pass. 0: one work-group of 256 a row, each lane 1/256 of the sum, as a prompt's rows run. 1: each superblock a work-group of its own that sums the whole row of all three streams. Four B50s and a B60, layer split: a plain token 35.0-35.3 -> 33.5 ms. Not bit for bit (the sum's order) | – |
| `ARC_ATTN_DEC_GRF=128`, `ARC_ATTN_DEC_SG=N`, `ARC_ATTN_DEC_SMAX=N`, `ARC_QWEN_DSPLIT=0` / `1`, `ARC_QWEN_DSPLIT_FROM=N` | 256 registers, 512, 256, by model (the 35B: on; **on discrete Alchemist cards the other Qwen models from position 16,384 on, since 2026-11-23**), 16,384 (-1: never) | experiments with the generation attention (flash-decoding): its register file, the sub-groups the key split aims for, the most keys per split (attn_decode / attn_split only: `attn_dsplit` keeps its own 256, `ARC_QWEN_DS_S`), `attn_dsplit` for Qwen models (4 q heads a sub-group, the dimensions over 4 sub-groups). skipzx-lab's A770, the 27B at 92K: attention 369.8 / 373.6 -> 307.9 ms, generation 14.64-14.88 -> 15.12 tok/s; KL against the default path at 16K / 32K / 64K max 0.0045, top token 98.8 % (#45) | – |
| `ARC_ATTN_PLAN="route,key=value,..."` | not set: each GPU kind's attention defaults (the rows above; `zero/gemm/kind_defaults.h` `KindAttn`) | the Qwen models' attention plan by hand (2026-12-05, `zero/gemm/attn_plan.h`), for sweeps (`gpu_sweep`'s phase A, section 0). Route for prompt chunks: `q8` (`attn_q8` on DP4a), `q8x` (`attn_q8` on XMX), `fx` (`attn_fx`), `ps` (`attn_ps`), `auto`. Keys: `hs`, `tpw` (`attn_q8`'s q heads a sub-group, tokens a work-group; `hs` also the decode kernels'); `buf` (`attn_q8`'s tile in 1 or 2 local-memory buffers, bit-identical; 2 with `k4` on Xe-LPG since 2026-12-28, 1 elsewhere); `k4` (`attn_q8` on DP4a: K's tile read as uint4, 0 / 1, bit-identical; 4 q heads a sub-group or more; on by default for Meteor Lake only); `pns`, `phg`, `ptt`, `ptpw`, `from` (`attn_ps`); `nt`, `nh`, `pf`, `pfd`, `grf`, `qre` (`attn_fx`); `qfx` (Qwen4 / Flash Next's fast mode: 1 the sparse prompt attention through `attn_fxq`, `attn_fx` with QSA's mask, on 16-lane XMX, with `nt`, `nh`, `pf`, `grf`; 0 `attn_q8`; changes the logits (KL); 1 is the default for Qwen4 on the B-series since 2026-12-16, elsewhere and for Flash Next 0); `gq`, `vb`, `u1` (`attn_fa`: q heads a sub-group; value rows as sub-group block reads, 0 / 1, bit-identical, on by default for Meteor Lake, the 140T and the B390; its loops one row at a time, 0 / 1, bit-identical, on by default above 6 q heads a sub-group (on Alchemist above 2), where two rows at a time spill; on Alchemist `gq` at most 4, a larger value lowered to 4 with a note: above 4 it spills either way); `dsg`, `dsmax`, `dgrf`, `kw8`, `ds`, `dslen`, `dsfrom` (up to 8 rows); `qsl` (Qwen4 / Flash Next QSA's decode split for up to 8 rows: 1, the default since 2026-12-09, over each row's seen tiles toward `dsg` sub-groups; 0 the earlier split, equal shares of every key; 2 the list checked against the mask every decode step, slow, a test); `qsh` (a tensor split's shards: their own target of sub-groups in flight for that split in place of `dsg`, 0 the default; a shard has 1 / N of the heads, so `dsg` alone gives it N times one GPU's splits, each with fewer keys; one GPU never reads it; opt-in, 2026-12-10). A key wins over the older switch; a value the kernels cannot take is left out and the log says so: `attn_q8`'s and `attn_ps`'s work-groups take at most 512 work-items (their 256-register file), and a hand-set value past the driver's limit for the built kernel goes back to the default before its first launch. `ARC_QWEN_PS`, `ARC_ATTN_FX_WG` and `ARC_ATTN_FA_GQ` are its aliases (a one-line note when set). `ARC_GEMM_PLAN=1` prints a `gemm-layer plan: attention` line per route taken. Gemma 4 does not read it. Inkling 2 reads three keys for its prompt attention (`ink_attn_pp`, 2026-12-15), bit-identical at every value: `gq`, the q heads of a KV head in a sub-group (1 or 3; 3 by default on Meteor Lake, Alchemist and the B-series, 1 elsewhere), `rows`, the consecutive prompt rows in it (1 to 4, default 1), all of which then share each K / V load, and `grf` (128 / 256); and a fourth that changes the order of the sums (KL): `tile`, 16 keys a tile (0 off; 1 on, the default on Meteor Lake and Alchemist; 2 also fetches V ahead, on the B-series and the Xe2 / Xe3 iGPUs; 3, the default on the B-series since 2026-12-18 (a Pro B60 +25 / +46 % at 4K / 16K, a B580 +8 / +19 %, #121, #123), by hand on other GPUs with 16-lane XMX: f16 DPAS, `ink_attn_x`, checked against 2 at the first prompt chunk; on 8-lane XMX (Alchemist, the Arc 140T) by hand too since 2026-12-18: `ink_attn_x8`, the keys and values in local memory, 10 groups of 8 rows a work-group, checked against 1 there, and `ARC_ATTN_XEMU=8` emulates it on a GPU without XMX (tests); one row a sub-group; 0 elsewhere, and where `rows` is above 1). `fx` changes the logits (KL). On the laptop, `ps` (the 27B), `hs` / `tpw` (the 35B) and `q8x` (emulated, the 4B) gave the same logits bit for bit as the defaults (2026-12-05); the decode split's keys may change the last bits | – |
| `ARC_XALL=0` | on on discrete cards since 2026-11-09, on iGPUs too since 2026-12-03 (the laptop: the 35B and Inkling 2 Mini all cached, +2-3 %, host waits 41 -> 1 and 49 -> 1 a token, bit for bit); `=1` forces it | MoE models, one token, and since 2026-12-12 passes of 2-8 rows (checking drafts, batched slots): with every expert in the GPU's cache, the layers skip reading their experts' ids on the host (the same tokens; a B60's 35B 78.77 -> 88.05 tok/s, host waits 43 -> 3 a token) | 5 |
| `ARC_XTIER_COMP=0` | on wherever there is a RAM tier (discrete cards; iGPUs have none) since 2026-12-04, where the tier alone cannot hold every expert; `=0` the old tier | MoE models whose experts fit in neither the GPU's cache nor the RAM tier: the tier holds the experts the cache does not (an expert the cache drops copied into it, one the cache takes leaving it, the oldest evicted when full) instead of the ones read first; `ARC_XRAM_FILL=1` is ignored with it. Answers the same bit for bit. B580 12 GB, the 35B Q3_K_M, 35 requests: SSD 815 -> 215 GB, generation median 23.5 -> 41.0 tok/s; B580, Inkling 2 Mini Q4_K_M: generation 6.19 -> 12.23 tok/s, SSD 62.3 -> 20.7 GB; Pro B70, Inkling Q4_K: SSD 196.5 -> 132.3 GB (#133) | 5 |
| `ARC_XTIER_SCAN=0` | on with `ARC_XTIER_COMP` since 2026-12-09 | prompt chunks with the tier full: the demotion is dropped instead of evicting the record demoted longest ago (a chunk touches nearly every expert in layer order, so oldest-first evicted what the next chunk needed, #123); generation still evicts oldest first. `bench/xtrace_sim --tier`, Qwen3.6 35B, 15K-token prompt + 256 tokens, 22 % cache + 63 % tier: SSD reads 17,398 -> 10,242 (prompt 16,300 -> 8,988, generation's second half 338 -> 298). Bit for bit. `=0` the old rule. A B580 owner to measure | – |
| `ARC_XTIER_KEEP=0` | on with `ARC_XTIER_COMP` since 2026-12-24 | prompts: an expert copied from the RAM tier to the GPU keeps its record while the tier has room, so the next layers' experts take its slot without copying it back out first (the same bytes: weights do not change). `=0`: it leaves the tier at once, as generation's do. Bit for bit | [before-after.md](before-after.md) |
| `ARC_XTIER_FILL=0` | on for every kind (since 2026-12-24; opt-in from 2026-12-18) | with `ARC_XTIER_COMP`: the experts the GPU's cache does not hold are read into the RAM tier while the model loads, instead of by the first requests; a tier that holds every expert is filled by the server while no request runs; stops where less than 4 GiB of RAM would stay free. `=0`: the tier starts empty. Bit for bit; a longer load (B580: 6.65 GB in 4.3 s) | [before-after.md](before-after.md) |
| `ARC_XHOST=1` / `2` / `0` | `=2` on discrete cards whose RAM tier holds every expert the GPU's cache does not (since 2026-12-21; the load says so, `=0` turns it off), but Alchemist under Windows (since 2026-12-22: jinjnjn's A770 lost the GPU at the start of a second `--bench-batch 8` process in a row with `=2`, twice; Linux on the same card no hang, #125); off elsewhere (no RAM tier, a tier short of them so that some experts come from the SSD, iGPUs); `=1` opt-in (since 2026-12-13) | `=1`: MoE models on a discrete card whose experts do not all fit in the GPU's cache but all fit in the RAM tier: a one-token step no longer reads each layer's routing back and waits; an expert not on the card is read by the GPU from its pinned RAM-tier record over PCIe, and the experts a token used move onto the card between tokens. **Pins the whole expert file in host memory for as long as the model is loaded:** set `ARC_XRAM_GB` to at least its size (Inkling 2 Mini GSQ-RCO IQ3_S 9.6 GiB, Qwen3.6 35B-A3B UD-IQ4_XS 14.7 GiB; the load prints `expert file N GiB`), with `ARC_XTIER_COMP=0 ARC_XRAM_FILL=1`. A tier smaller than the file leaves `=1` without effect. `=2` (#237, lact-lab): MoE models whose experts overflow the GPU's cache into the RAM tier at its default (`ARC_XTIER_COMP`): the first time a one-token step needs an expert held in the tier, the GPU reads it in place over PCIe instead of copying it onto the card (and pushing another expert out); the second time, it is copied onto the card as before. Needs no larger `ARC_XRAM_GB`. Bit for bit. Two A770s (Windows, PCIe 4.0 x16 + 3.0 x4): Qwen4 35B-A3B with a 6 GiB cache +1.8 % at 1 conversation, +10 % at 8 (34 % fewer copies off the card); Flash Next over 2 GPUs -3.9 % at 1 conversation from a cold start, +7 % at 4, +39 % at 8. A Pro B70 (PCIe 4.0 x4) with Qwen4 Q8_0 fast and 60 % of its experts cached +34 % at 1 conversation, no change with 83 % cached (#122); two B60s at x8 / x8 and a B580 (tiers holding every expert) no clear change (#121, #123); two B60s on a x4 chipset link with a tier 1.6 GiB short, the rest read from the SSD: -5 % at 1 conversation, +2.9 % at 4 and +6.6 % at 8 (#121), hence the default only where the tier holds them all. `=1`: an A770 Inkling 72 % cached tg256 34.1 -> 38.7 tok/s; a B60 flat | [before-after.md](before-after.md) |
| `ARC_BATCH=n` / `0` | 64 on Alchemist: on Windows since 2026-11-18, under Linux since 2026-11-21 (an A750: the 4B 46.0 -> 66.3 tok/s, #72); 64 on the Arc 140T / 130T since 2026-12-09, Windows and Linux (measured on Linux only: Qwen4 UD-Q4_K_XL tg64 14.13 / 14.67 -> 21.17 / 21.18 tok/s, A B B A, pp512 +7 %; the GPU idle 13-15 ms a token unbatched; #127); off elsewhere | kernels recorded in lists of up to n, each list submitted at once: the same commands in the same order, bit-identical. Two A770s on Windows, the 27B's generation 12.67 -> 21.58 and 14.33 -> 22.66 tok/s, a step 78.6 -> 46.1 and 69.4 -> 43.8 ms; the 35B-A3B 24.87 -> 42.00 tok/s (23.3 ms a step, the same logits), its 4K prompt 2,496 -> 2,547 tok/s (+2.0 %, four rounds) (`replay_probe`: 33-44 us a kernel appended alone, 2.5 recorded; hansong80, TheUniKian, issue #45). A B60: no gain (table in section 2) | 5 |
| `ARC_LAUNCH_STATS=1` | off | kernel launches and host time per token; the host's waits and segments per token by cause | 5 |
| `ARC_TP_*` | | the multi-GPU sums and split (`ARC_TP_SUM`, `ARC_TP_RS_MIN`, `ARC_TP_P2P`, `ARC_TP_PIPE`, `ARC_TP_DEVSYNC` (opt-in since 2026-11-24, #90; `ARC_TP_EVSUM` removed, #89), `ARC_TP_OVERLAP`, `ARC_TP_LM`, `ARC_TP_RG_GU`, `ARC_TP_TIMEOUT`, `ARC_TP_ATT_QSPLIT`, `ARC_TP_SIM`) | [multi-gpu.md](multi-gpu.md) |

The tools: `bench\gpu_sweep.ps1` / `.sh` (every prompt, generation, tile and drafting setting one at a time, the best combination, per-kernel profiles), `bin\mgpu_probe.exe` and
`bin\event_probe.exe` (several GPUs), `bin\replay_probe.exe` (kernel launches), `bin\membw_probe.exe` (memory read
bandwidth of the CPU, the GPU and both; docs/speed-progress.md), `bin\clinfo.exe` (what the driver
offers), `bin\gpu_bench.exe` (the matrix engines' int8 / f16 / bf16, the vector engines and memory measured against
the GPU's figures on paper; the launcher's More > Benchmark this GPU; a page in `%USERPROFILE%\.inferzero\bench\gpu`
that compares every result file there).

**Measured with `gpu_bench` (2026-11-11), against EUs x maximum clock x the per-EU rate of the GPU's kind:**

| GPU | INT8 XMX | FP16 XMX | FP32 vector | FP16 vector | INT8 DP4a | Memory read |
|---|---|---|---|---|---|---|
| Core Ultra 5 125H (Xe-LPG, 112 EUs, 2.2 GHz) | none | none | 3.85 of 3.94 TFLOPS (98 %) | 7.69 of 7.88 (98 %) | 12.98 of 15.77 TOPS (82 %) | 76.2 GB/s |
| Arc 140T (Xe-LPG Plus, 128 EUs, 2.35 GHz; issue #5, 2026-11-11) | 76.75 of 77.0 TOPS (100 %) | 38.38 of 38.5 TFLOPS (100 %); BF16 37.56 (98 %) | 4.70 of 4.81 (98 %) | 9.39 of 9.63 (98 %) | 15.07 of 19.25 TOPS (78 %) | 81.5 GB/s |
| Arc B580 (Xe2-HPG, 160 EUs, 2.85 GHz; Reddit, 2026-11-12, driver 101.9175) | 233.21 of 233.47 TOPS (100 %) | 116.60 of 116.74 TFLOPS (100 %); BF16 116.60 (100 %) | 14.52 of 14.59 (99.5 %) | 13.72 of 29.18 (47 %: the FP32 rate, no packed FP16) | 55.24 of 58.37 TOPS (95 %) | 1,149 GB/s, **not valid** (a one-value buffer, 456 on paper; random data since 2026-11-12) |
| Pro B60 (Xe2-HPG, 160 EUs, 2.4 GHz; issue #4, 2026-11-11, driver 101.8976) | 196.36 of 196.61 TOPS (100 %) | 98.18 of 98.30 TFLOPS (100 %); BF16 98.18 (100 %) | 11.80 of 12.29 (96 %) | 11.56 of 24.58 (47 %: the FP32 rate, as the B580) | 46.49 of 49.15 TOPS (95 %) | 1,068 GB/s, **not valid** (the probe before 2026-11-12, as the B580's) |
| Pro B70 (Xe2, 256 EUs, 2.8 GHz; issue #12, 2026-11-13, driver 101.9150) | not posted | not posted | 22.98 / 22.94 TFLOPS (as posted) | 21.41 of 45.88 (47 %; see "f16 vector math" below) | 87.49 / 91.75 TOPS (as posted) | not posted |
| Arc B390 | | | | | | waiting for its owner's run |

The 140T run settles its matrix figures: Intel's 77 int8 TOPS is what its XMX does (a spec database's 154 int8 TOPS and 77 FP16 TFLOPS are twice that), and the engines run at their maximum clock under load. Its 27B prompt (~12 int8 TOPS at 4K) uses about a sixth of them: the room is in the kernels, not the hardware.

The engine was written and tuned on a Core Ultra 5 125H (Xe-LPG iGPU, no XMX). On Xe2 cards the prompt GEMMs use
XMX (DPAS), but their settings are still the iGPU's, and only the owners of these cards can measure what is faster.
Every switch below gives the same results as the default (checked bit for bit on the laptop), except `--act256`,
which changes the numbers and needs a KL check before it could become a default.

The environment switches live in `zero/gemm/` (`switches.h`, `strategies/h8_wide.h`, `strategies/expert_x.h`) and
`zero/engine_h8.h`. They act on GPUs that offer XMX and pass its start-time checks: discrete cards (one card or the
multi-GPU shards on them) and iGPUs with XMX (until 2026-12-26 only where a speed check found XMX faster, or in the
Arc 140T preset). Most defaults that came from a B60 or B70 test `!zrt::integrated()` and 16-lane XMX, so
the iGPUs and Alchemist keep their own (the table at the top). On the 125H (no XMX) every kernel is built exactly as
before (checked: the same kernel builds, bit-identical logits): the tuned iGPU path stays safe from settings meant
for the B-series. (On the 125H iGPU, forced on with
`ARC_XMX_TRY`, 128 registers per thread made the 35B's prompt 2.7-3.5x slower: 519 -> 194 tok/s for the dense GEMMs,
148 with the MoE GEMMs too.)

**Default since 2026-11-02:** the dense prompt GEMM uses 128 registers per thread on discrete cards (B60, 27B:
450 -> 617 tok/s). `ARC_GEMM_GRF=256` goes back to the old build. The MoE expert GEMMs took 128 too on 2026-11-16
(`ARC_MOE_GRF`, a Pro B70's 35B +4.4-5.1 %).

## What the data so far says (1x Arc Pro B60, Qwen3.8 27B IQ3_S)

Measured by manoreken2 (issue #4), the newest release that ran each:

| | B60 | Notes |
|---|---:|---|
| Prompt, 4K | 1,522 tok/s (release 2026.11.14.09, the weight prefetch on by default; 1,322 on .05 before it) | was 450 (2026-11-01), 617 with 128 registers (11-02), 1,024 with H8 (11-08), 1,292 with the wide tiles (11-13): sections 1, 8, 11, 13 |
| Prompt, 512 / 16K | 737 / 1,226 tok/s (2026.11.14.05; 16K with `--chunk 8192`); 512 tokens 867 with the prefetch | |
| Generation, plain | 23.7 tok/s (2026.11.13.11) | was 21.5 (2026-11-02); 11.3 GB read per token |
| Generation, MTP | 51.6 tok/s (2026.11.13.11, 69.2 % of the drafts accepted) | section 2 |
| Qwen3.6 35B-A3B | 4K prompt 3,536 tok/s (2026.11.14.09); generation 82.4, 111.9 with MTP (2026.11.13.11) | |

One Pro B70 (friskens, issue #12, 2026-11-13; the release not stated, 2026.11.13.06 asked for), the same 27B: 4K
prompt 2,107 tok/s, 512 tokens 1,112, generation 32.2 tok/s, 74.9-75.2 with MTP.

## 0. How to sweep a GPU (2026-11-21): `bench\gpu_sweep.ps1`, phase X with `xw_peak --all`

One command measures every switch on any Intel GPU. It can be stopped and run again: it goes on where it stopped.

```powershell
.\bench\gpu_sweep.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
```

- **Phases** `GPXDTKM` by default (`-Phases` picks some): G generation, P the prompt, each with H (logits
  against the defaults) and C (the best combination); A the attention at depth, below, only when asked (`-Phases A`,
  or `-Phases GPAXDTKM` with the others: it adds 16K / 32K prompts to the sweep's time); X the 8-lane XMX GEMM, below;
  D drafting; T the XMX tile per GEMM; K where the time goes; M a MoE model's switches (`-MoeModel`).
- **Contexts** (`-Contexts`, default `512,4096,32768,max`): the prompt lengths that C and X measure, short, medium,
  long and the longest that runs (262144, else 131072, else 65536). Prompts over 4K run once. `-Contexts 512,4096`
  is the short version (and `-Quick`'s default).
- **Going on after a stop**: each finished run is saved in `%USERPROFILE%\.inferzero\gpu-sweep` (one folder per
  model, device and build of runz) and comes back as it was when the sweep runs again. The folder is removed when the
  sweep ends; `-Fresh` starts again.
- **Warm-ups**: every new set of switches first runs a 512-token prompt that is not timed (new kernels build
  there). Inside xw_peak, every timing follows an untimed launch.
- **Other programs**: the sweep waits up to 30 minutes for any runz / serverz / xw_peak already running.

**Phase A** (2026-12-05; the Qwen models: the attention of long prompts and of generation at that depth):

```powershell
.\bench\gpu_sweep.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -MoeModel C:\hf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -Phases A
```

1. A short run with `ARC_GEMM_PLAN=1` reads the model's attention plan: its q heads a kv head, the prompt's route
   (`attn_q8`, `attn_fx` or `attn_fa`) and values, the decode split's values.
2. From it, the candidate `ARC_ATTN_PLAN` values, only those the kernels take:
   - `attn_q8` (DP4a GPUs, Alchemist, the 140T): `hs`, `tpw`, and `attn_ps` (`ps,pns=,phg=,ptt=,ptpw=`);
   - `attn_fx` (16-lane XMX): `nt` / `nh`, `pfd`, `pf`, `grf`, `qre`, `attn_ps`, and the routes `q8x` / `q8`;
   - `attn_fa` (Qwen4 / Flash Next's precise mode): `gq`;
   - the decode split, everywhere but the precise mode: `dsg`, `dsmax`, `dgrf`, `kw8`, `ds`, `dslen`.
   `-AttnAll` takes the whole grid; `-AttnPlans "hs=2;ps,pns=2,phg=3,ptt=2,ptpw=16"` a list of your own (plans
   separated by `;`).
3. Each candidate at each context (`-AttnContexts`, default `4096,16384,32768`) in one run, `runz --bench-pp N --n
   256 --prof` with two prompt passes: the first one's tok/s, the second (profiled) one's attention kernels in ms,
   then 256 tokens generated at that depth (tg256). The plan goes through the environment whole, with its commas.
4. The logits: the same prompt's ids through `--tokens-file`, `--n 8 --dump-logits`. That is the prompt's last
   position and 8 tokens generated at that depth (where the decode split's keys act), hashed. "same": the candidate
   may win on speed alone. "differs": it needs a KL check first (`attn_fx` against `attn_q8` changes the numbers by
   design).
5. A model whose precise mode runs `attn_fa` (Qwen4, Flash Next) is swept again in its fast mode
   (`ARC_FN_PRECISE=0`).
6. The tables per context, the defaults first and last (drift), then the best plan for the prompt and for tg256, and
   the faster plans that need a KL check. `-AttnAbba` runs each candidate as defaults, it, it, defaults, for noisy GPUs
   (iGPUs).

It prints the expected time once the defaults are measured: each candidate costs about two runs of the defaults.

**The attention kit (`-Phases A -AttnKit`, sh `--phases A --attn-kit`).** A short list per GPU kind instead of the
grid, measured where the attention's share of the prompt is large. Run it with the dense model, the MoE model or both:

```powershell
powershell -ExecutionPolicy Bypass -File bench\gpu_sweep.ps1 -Model <Qwen3.8 27B> -MoeModel <35B-A3B or Qwen4> -Phases A -AttnKit
```

```bash
bash bench/gpu_sweep.sh --model <Qwen3.8 27B> --moe-model <35B-A3B or Qwen4> --phases A --attn-kit
```

The GPU kind comes from runz's start line (its PCI id, read by the rules of `zero/gemm/kind.h`). The candidates:

| GPU kind | the prompt's route | candidates |
|---|---|---|
| B-series (B580, B60, B70), Lunar Lake (140V), Panther Lake (B390) | `attn_fx` | `pfd=2`, `pfd=3`, `qre=1`, `grf=128`, `pf=0`, `nt=32,nh=1`, `nt=8,nh=4` (8 q heads a kv head), `q8x` (other logits by design: a KL check first) |
| Alchemist (A770, A750) | `attn_q8` | `k4=1` (4 q heads a sub-group or more), `hs` (each divisor), `tpw=8`, the two `attn_ps` forms of 512 work-items with the most rows a sub-group |
| Data Center GPU Max | `attn_fx` | `grf=256`, `pfd=2`, `pfd=3`, `qre=1`, `nt=32,nh=1` |
| any of the above, Qwen4's precise mode | `attn_fa` | the `gq` values dividing 8 but the default (default 4: 1, 2, 8; default 2: 1, 4; a B-series card on Linux, default 8: 1, 2, 4) |
| any of the above, Qwen4's fast mode | `attn_q8` | `k4=1` (4 q heads a sub-group or more), `hs`, `tpw` |
| Arrow Lake (the 140T) | `attn_q8` | `k4=1`; the shares and the GDN epi |
| Meteor Lake | | none: the shares and the GDN epi only (`k4` is its default) |

`k4=1`: `attn_q8` on DP4a reads K's tile from SLM as one uint4 a lane (16 reads a tile instead of 64), the same sums in
the same order, so the logits must not change. Only with 4 q heads a sub-group or more (with 3, the 27B's, the form
spilled 416 bytes on the laptop). On by default for Meteor Lake since 2026-12-06 (the 35B at 32K:
attention 15.6 -> 14.9 s); the SLM's banks differ by family, so each kind measures it before it becomes its default.

`gq=8` on the B-series, Linux only (since 2026-12-07): `attn_fa` (Qwen4 / Flash Next's precise mode, the prompt
and one-token steps) takes 8 q heads a sub-group instead of 4, the same logits. Linux owners at 32K: a B580 +3.4 % twice
(attention -22 %), two B60s +6.7 % and +7.4 %, a B70 attention -14 / -17 %. Windows keeps 4: on a Windows B580 the
attention took 34 % longer at `gq=8`. The two OSes' drivers build the kernel differently. Windows changes only
when a Windows card measures it faster. `ARC_ATTN_PLAN=gq=4` gives a Linux card the old value. Since 2026-12-08
the kernel at 8 q heads runs its key and value loops one row at a time (`u1`): with two rows it spilled 169-198
scratch messages a thread (ocloc 26.40, bmg-g21 / bmg-g31 / lnl-m / ptl-h), with one none, the same logits. The gains
above were measured with the spills; `ARC_ATTN_PLAN=u1=0` gives the spilling form for an A B B A.

A value equal to the default is left out, and so are the decode split's keys.

The steps:
1. Each candidate's logits once at 4K (the prompt's last position and 8 tokens, hashed).
2. At 16K, each candidate as defaults, it, it, defaults (the prompt only: `--bench-pp 16384 --n 16 --prof`, two
   passes, the first timed). It "wins" when both pairs' gains beat the drift between the two default runs, and at
   least 0.5 %.
3. At 32K the same, only for the winners.
4. Per model, the attention kernels' share of the profiled prompt pass at 16K and 32K, from the defaults' runs (two
   default runs where no candidate runs there).
5. Per DeltaNet model, `ARC_GDN_CONV_EPI=1` as defaults, it, it, defaults: tg128 after a 4K prompt, and its 4K logits,
   which must be the same. It runs in the fast mode for Qwen4: the precise mode keeps the separate `gdn_conv`. Then `ARC_GDN_NORM_EPI=1` the same way.
6. The decode part, on Qwen4 / Flash Next's precise mode (`attn_fa` at one token a step). Its candidates:
   - `fz=1`, `2`, `4`, `8`, `16` but the default: how many sub-groups a work-group holds, over the (head group, split)
     pairs. The default is 16 (the old fixed size; 1 on Xe-LPG, the 125H, and on Alchemist since 2026-12-11), set per
     GPU kind in `zero/gemm/kind_defaults.h`. The default is for passes of 1-8 rows: a prompt chunk stays at 16 unless
     `fz` is set by hand (2026-12-13). The logits must stay the same: each sub-group does the same work in any group.
   - `fcomb` / `fgate` once the build has them: each flipped, then both.

   Each candidate's 4K logits, then tg128 after a 512 and a 4K prompt, as defaults, it, it, defaults, with `--prof-gen`
   for the attention kernels' ms (`attention`, `attn_combine`, `attn_gate_quant`). 32K only for those whose both 4K
   pairs beat the drift. Each row also prints the candidate's decode plan line (`T 1 -> attn_fa`), so a key the
   build left out shows. `-AttnDec` (sh `--attn-dec`) runs this part alone, on `-MoeModel`'s precise mode:

   ```powershell
   powershell -ExecutionPolicy Bypass -File bench\gpu_sweep.ps1 -MoeModel <Qwen4 or Flash Next> -Phases A -AttnDec
   ```

   ```bash
   bash bench/gpu_sweep.sh --moe-model <Qwen4 or Flash Next> --phases A --attn-dec
   ```
7. The MoE layer's one-token part (`docs/plan-b60-generation.md` step 2), on `-MoeModel` in each of its modes (Qwen4 /
   Flash Next: the precise mode and `ARC_FN_PRECISE=0`). Its candidates are the keys of `ARC_MOE_PLAN`
   (`zero/gemm/moe_plan.h`), each flipped from the GPU kind's default, then all of them flipped together where there
   are several. Today one key:
   - `qin`: one token's `moe_down_q` quantizes the slot's f32 input itself (moe_quant's steps, both planes in the
     precise mode), so the `moe_quant` launch goes: one launch fewer a MoE layer, bit for bit.

   Each candidate's 4K logits (they must be the same), then tg128 after a 512 and a 4K prompt (`-Quick`: 512 only), as
   defaults, it, it, defaults, with `--prof-gen` and `ARC_LAUNCH_STATS=1`: tok/s, the MoE kernels' ms and the launches a
   token. Each row prints the candidate's `MoE plan:` lines; a key asked for that a layer form does not take says so
   there (e.g. `qin 1 (not on padded expert rows)`). `-MoeDec` (sh `--moe-dec`) runs this part alone, or with
   `-AttnDec`:

   ```powershell
   powershell -ExecutionPolicy Bypass -File bench\gpu_sweep.ps1 -MoeModel <a MoE model> -Phases A -MoeDec
   ```

   ```bash
   bash bench/gpu_sweep.sh --moe-model <a MoE model> --phases A --moe-dec
   ```

Every run has `--must-fit`. A context that does not fit the GPU is skipped with a line, and the kit goes on. It prints
the expected time once the models are probed, and goes on where it stopped when run again. The estimate comes from
the probe's own numbers: the load, the 512-token prompt's speed, and the generation speed.

On the laptop (Meteor Lake, 2026-12-05), the 27B and the 35B-A3B took 50 minutes:

| model | attention's share of the prompt at 16K | at 32K | `ARC_GDN_CONV_EPI=1`, tg128 after 4K |
|---|---|---|---|
| Qwen3.8 27B | 7.5 % (9.7 of 130 s) | 13.8 % (39.4 of 286 s) | -2.3 % (drift 2.5 %), same logits |
| Qwen3.6 35B-A3B | 16.1 % (3.8 of 23.8 s) | 27.1 % (15.6 of 57.7 s) | -2.5 % (drift 2.4 %), same logits |

**Measured on Xe-LPG, 2026-12-05: the defaults kept** (the laptop, Core Ultra 5 125H).

How it was measured:
- the attention plan's prompt keys only, the prompt only (`--bench-pp 16384 --n 16 --prof`, two passes);
- each candidate as defaults, it, it, defaults (pair 1 = A1 / B1, pair 2 = B2 / A2), the drift being the two default
  runs' difference;
- the attention's time from the profile's `attention` row;
- the logits hashed at 4K: every candidate that ran gave the same logits as the defaults.

`tpw=32` (1,024 work-items) was left out by the driver's limit on both models; the plan now leaves it out itself.

The 27B (6 q heads a kv head; `attn_q8` hs 3, tpw 16). Attention is 7.5-7.8 % of a 16K prompt (9.6-9.9 s of 127 s)
and 1.9 % of a 4K one. The 4K pairs were noise (one form read +4.1 % with slower attention), so only 16K counts:

| candidate | pair 1 | pair 2 | drift | attention (s) |
|---|---|---|---|---|
| `tpw=8` | -1.6 % | -2.7 % | 1.0 % | 9.6 -> 11.1 |
| `ps,pns=2,phg=3,ptt=2,ptpw=16` | -4.1 % | -5.6 % | 0.9 % | 9.7 -> 15.8 |
| `ps,pns=2,phg=6,ptt=1,ptpw=16` | -3.8 % | -5.1 % | 0.7 % | 9.8 -> 15.3 |

At 4K, `hs=6` and the two `ps,pns=4` forms were 2.1-3.2 % slower and did not go on to 16K.

The 35B-A3B (8 q heads a kv head; `attn_q8` hs 4, tpw 16). Attention is 18.3-18.5 % of a 16K prompt (3.8 s of
20.7 s):

| candidate | pair 1 | pair 2 | drift | attention (s) |
|---|---|---|---|---|
| `hs=1` | -25.3 % | -26.3 % | 1.0 % | 3.8 -> 11.1 |
| `hs=2` | -3.1 % | -4.9 % | 2.3 % | 3.8 -> 5.0 |
| `hs=8` | -35.1 % | -34.3 % | 0.0 % | 3.8 -> 14.8 |
| `tpw=8` | -0.3 % | -0.8 % | 0.2 % | 3.8 -> 3.9 |
| `ps,pns=2,phg=1,ptt=4,ptpw=8` | -11.5 % | -11.8 % | 0.2 % | 3.8 -> 6.6 |
| `ps,pns=2,phg=2,ptt=2,ptpw=8` | -11.0 % | -11.6 % | 0.3 % | 3.8 -> 6.5 |
| `ps,pns=2,phg=2,ptt=4,ptpw=16` | -20.2 % | -20.2 % | 0.1 % | 3.8 -> 9.0 |
| `ps,pns=2,phg=4,ptt=1,ptpw=8` | -17.0 % | -17.1 % | 0.1 % | 3.8 -> 8.1 |
| `ps,pns=2,phg=4,ptt=2,ptpw=16` | -16.8 % | -16.7 % | 0.2 % | 3.8 -> 8.0 |
| `ps,pns=2,phg=8,ptt=1,ptpw=16` | -15.7 % | -15.6 % | 0.0 % | 3.8 -> 7.6 |
| `ps,pns=4,phg=2,ptt=4,ptpw=8` | -25.0 % | -25.1 % | 0.0 % | 3.8 -> 10.7 |
| `ps,pns=4,phg=4,ptt=2,ptpw=8` | -22.4 % | -22.7 % | 0.1 % | 3.8 -> 9.8 |
| `ps,pns=4,phg=8,ptt=1,ptpw=8` | -21.3 % | -21.7 % | 0.1 % | 3.8 -> 9.4 |

No candidate beat the drift, so there was no 32K or 64K run. A faster attention on Xe-LPG needs a new kernel form,
not these values.

**The generation's attention at depth, on the laptop (2026-12-06, main 28693463).** `--bench-pp N --n 64
--prof-gen`, the share of the profiled generation's GPU time, the speed against the laptop's measured 73-74 GB/s:

| model (its decode kernel) | depth | attention | its speed | `attn_combine` | step |
|---|---|---|---|---|---|
| Qwen3.6 35B-A3B (`attn_dsplit`, 8 q heads a kv head) | 16K | 5.6 % | 64.7 GB/s, 87 % | 0.6 % | 48.2 ms |
| | 32K | 9.5 % | 72.1 GB/s, 98 % | 1.0 % | 51.8 ms |
| Qwen3.8 27B (`attn_decode` a row at a time, 6 q heads) | 16K | 5.2 % | 55.0 GB/s, 75 % | 0.3 % | 199.9 ms |
| | 32K | 8.3 % | 61.5 GB/s, 83 % | 0.6 % | 223.0 ms |

At 32K the 35B's decode attention already reads at the GPU's bandwidth and the 27B's has about 17 % room (~1.4 % of
a token), so a 32-lane form of the decode kernels (for Xe3's iGPUs) waits for a B390's profile at depth: a later
kit carries a `--prof-gen` at 32K. (The 32-lane form of the prompt's `attn_q8`, branch `phase2/attn-s32`, is kept
as a record and not merged: the B390's prompt attention is `attn_fx` on XMX, the 32-lane DP4a loop was even with
the 16-lane one per key in ocloc 26.40's count, and it spilled on 32-byte-register GPUs.)

**Phase X** (A-series and the Arc 140T: 8-lane XMX; other GPUs skip it):

1. `bin\xw_peak.exe --all` builds every form of the prompt GEMM `gemm_xw8` with both operands packed, about 600:
   - without local memory: TM 16 / 32 / 64 x NC 1 / 2 / 4 x WGX 1 / 2 / 4 x DB 0 / 1 / 2 x EPI2 0 / 1;
   - with local memory: TM x NC x 2 / 4 / 8 sub-groups each way x 1 / 2 / 4 chunks a stage x EPI2, where it fits
     in 64 KB.
2. Stage 0 drops the forms that spill registers or do not build. Stage 1 times every survivor quickly on the 27B's
   GEMM shapes (gate, up + SwiGLU, down, qkv, z, ssm_out) at each chunk size of the contexts (512 and 4096).
3. Stage 2 times the best 10 again and checks each one bit for bit against the plain kernel. Stage 3 tries the best 3
   with `ARC_GEMM_RG` 1 / 2 / 8 and, without local memory, the prefetch.
4. Each winner is written as the engine's switches, for example `ARC_GEMM_XW_BIG=1 ARC_GEMM_XW_SLM_TILE=32x64
   ARC_GEMM_XW_SLM_WG=2,4 ARC_GEMM_XW_SLM_CPS=1 ARC_GEMM_RG=4`.
5. The model then runs with each winner at every context, the defaults first and last (drift). Each winner's logits
   are compared with the defaults'. The last lines give the best per context, with the same logits.

`-XwArgs "..."` passes more options to xw_peak (`bin\xw_peak.exe --help`): `--family slm` (only local memory), `--tm
32`, `--top 20`, or `--limit 40` for a quick look. xw_peak alone:

```powershell
.\bin\xw_peak.exe --all --ms 512,4096 --env-out winners.txt
```

**The engine's switches for the forms** (all opt-in, unset nothing changes):

- `ARC_GEMM_XW_SLM_TILE=TMxCOLS` takes any of 16 / 32 / 64 each.
- A shape that needs more than 64 KB of local memory is refused with a log line, and the default tile is used.
- `ARC_GEMM_XW_DB=1` turns the double buffer on for every tile, as xw_peak measures it (before: only 32-token tiles).

Checked on the laptop with the A770 preset emulated: 16x32 4x4, 32x64 2x4, 16x16 4x4 with 2 chunks a stage and the
default, each byte-identical to the default logits (1,024 tokens).

**Time** (estimates, not measured on a card yet): xw_peak --all is mostly its ~600 kernel builds, likely under an
hour the first time. Phase X in the model adds ~1-2 hours with 32K and the max context.

## 0b. Each kernel's forms at its real launch: `runz --kernel-kit` (2026-12-19)

**Since 2026-12-20, integrated GPUs only:** on discrete cards it hung the GPU (B-series, #123) and refuses there until
the fix is checked on a card. The cause: the prompt's W8 tile was offered with 2 column groups for every product, also
where the product's 16-column groups are odd in number (N 272), which the kernel does not allow: its last work-groups
read and wrote past the buffers. Now only the forms the kernel's rule allows, each named on stderr before its launch.
`ARC_KIT_DISCRETE=1` runs it on a card anyway, for that check.

```powershell
bin\runz.exe MODEL.gguf --text-file docs\architecture.md --kernel-kit
```

One prompt chunk (up to 4,096 tokens) and one generated token of the real model on real text (a MoE model's experts
route as in use). At the first launch of each kind (a kernel build, its grid and its group), before the engine's own
launch, the buffers it may write are copied aside; the engine's build then runs 5 times from that copy, and so does
each other form this GPU kind builds: the other register file (not 256 on Xe-LP), the 8-lane
expert tile's split DPAS on discrete 8-lane cards, the 16-lane expert tile's `TILE_AHEAD` on its form a, and for a
prompt chunk's W8 GEMM (`gemm_qkv`, `hc_down`, ...) DP4a and 8-lane XMX at 16 / 32 tokens a sub-group and 1 / 2 column
groups, each with its own grid. The copy is put back before every run and at the end, so the engine's launch goes on
as if nothing ran (the logits stay the same bit for bit). Attention kernels are timed without other forms for now.

One line a kind: its launches x its median time = its time a pass and share; each form's time, against the default,
and its output against the default's, every written buffer: "same bits" (the fastest marked) or "needs KL" with the
share of words that differ. Then the pass's total, the total with each kind's fastest same-bits form, and the fold
candidates (a launch that takes what the one before wrote: the pair, how often, the bytes passed). A written buffer
over 512 MiB is not replayed (said so); a replay that does not finish within `ARC_GPU_WAIT_S` ends the kit with a line
naming the form: report it, do not run it again. One GPU only. The laptop's 125H, Qwen4 fast: 63 kinds a chunk, the
fastest same-bits forms -6.4 % of a 4K chunk; Inkling 2 -1.5 %.

## 1. Prompt: `bench\gpu_sweep.ps1 -Phases PTK`

```powershell
.\bench\gpu_sweep.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -Phases PTK
```

One setting at a time from the defaults, then the best of each together. New since 2026-11-01:

| Setting | Values | What it changes |
|---|---|---|
| `GRF` (`ARC_GEMM_GRF`) | 256, 128 | registers per thread of the dense GEMM; 128 (the default here since 2026-11-02) allows more threads per core |
| `MOEGRF` (`ARC_MOE_GRF`) | 256, 128 | the same for the MoE expert GEMMs (default 256); swept for MoE models only |
| `CG` (`ARC_GEMM_CG`) | 1, 2, 4 | 16-column groups per work-group (activation rows shared by more columns) |
| `ACT` (`runz --act256`) | 32, 256 | one activation scale per 256 values: much less work after each DPAS, less accuracy; not part of "best of each together" |
| `TM` (`ARC_GEMM_TM`) | 16, 32 | tokens per sub-group: **TM 32 ran DP4a before 2026-11-01** (the XMX check failed at 32), so earlier TM 32 rows did not test XMX |

Before an `ACT=256` result can become a default, its KL must stay within this project's limit (0.015 against
f32). On the laptop's 35B-A3B (where it changes only the attention / DeltaNet inputs: the experts keep per-32
scales) its KL against the default was 0.009 / 0.00001 / 0.026 / 0.0055 at four positions, and the greedy text
changed at the 4th token: probably over the limit against f32, so it stays a switch. A dense 27B quantizes more
matrices this way.

## 2. Generation: `bench\gpu_sweep.ps1 -Phases GDK`

```powershell
.\bench\gpu_sweep.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -Phases GDK -DFlash <the 27B's DFlash2 drafter folder>
```

The same greedy answer (256 tokens of Python) plain, with `--mtp`, `--mtp --mtp-drafts 7`, with the DFlash2
drafter (`--draft auto`), and with `ARC_GEMV_GRF=256` / `ARC_GVROWS=1,2,4` (the single-token GEMV's register file and
rows per sub-group). The drafted runs are likely the largest gain: the B60 logs so far were all plain.

**Measured 2026-11-12 (issue #4, package fffaf1a, one Pro B60):**

| Switch | 27B | 35B-A3B | Taken |
|---|---|---|---|
| plain | 23.72 | 79.93 | |
| `--mtp` | 49.94 (69.2 % accepted) | 110.06 (73.0 %) | (the server's default) |
| `ARC_GEMV_GU=1` | 22.79 | 80.74 | no |
| `ARC_GEMV_PF` (prefetch) | 22.46 without (on for dense) | **88.91 with** | **on for MoE too** |
| `ARC_BATCH=16 / 32 / 128` | 21.25 / 22.67 / 22.02 | 85.11 / 83.42 / 76.66 | no (35B: to measure with the prefetch on) |
| `ARC_GVROWS=1 / 2 / 4` | 20.41 / 23.09 / 22.60 | 79.62 / 80.75 / 80.87 | no |
| `ARC_GEMV_GRF=256` | 21.53 | 78.80 | no |

## 3. Longer chunks and resident weights

```powershell
.\bin\runz.exe C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --bench-pp 8192 --n 64 --chunk 8192
.\bin\runz.exe C:\hf\Qwen3.5-9B-UD-Q4_K_XL.gguf --bench-pp 4096 --n 64 --budget 20
```

`--chunk 8192`: half as many just-in-time weight decodes per prompt. `--budget 20`: models whose raw and decoded
weights fit 20 GB keep the decoded ones (no decode per chunk; 4B and 9B on a 24 GB card).

## 4. Qwen3.6 35B-A3B on several B60s

With `--gpus N` each GPU caches only its share of the experts (1/N), so on 4 cards the whole model fits the GPU
caches and nothing streams from the SSD after the first pass; the RAM tier (`--expert-ram-gb`) covers what does
not fit. See [multi-gpu.md](multi-gpu.md).

Measured on 4x B60 (issue #4). The first runs (2026-11-01, f32 sums) made the prompt **slower** split (3,232 tok/s on
1 GPU, 2,040-2,122 on 2-4): without peer access between the cards on Windows every sum goes through host memory (65-80 %
of the time waiting). Generation gained 19-31 % (77.5 -> 92.2 / 95.3 / 101.7 tok/s). With the f16 reduce-scatter for
prompts (2026-11-02) the split prompt is faster: 4K 3,747 tok/s over 2 and 4,264 over 4 (generation 91.2 / 99.8); a
16K prompt over 4 3,442-3,535 (2026-11-06 / 11-07). Long contexts over 4 (release 2026.11.14.05): 64K 2,187, 131K
1,267, 262K 699 tok/s, generation after them 44.5 / 37.0 tok/s at 131K / 262K ([multi-gpu.md](multi-gpu.md)). So now:
**4 GPUs for long prompts** (one GPU: 3,508 at 4K since 2026-11-10), 2 GPUs for most of the generation gain.

`ARC_TP_ATT_QSPLIT=1` (the attention split by q-head) gave 4,287-4,292 tok/s on a 16K prompt over 4 (2026-11-06), but
the same run generated 13.0 tok/s against 101.6 without it (`tg64`; a slow first step, the median step 8.1 ms; not
explained yet). It stays off.

## 5. Kernel launches per token: would replaying a recorded step help? (`bin\replay_probe.exe`)

vLLM's CUDA graphs (a step recorded once, replayed) gave +72 % generation on a B70. Ours launches every kernel on its
own: 933 per token for the 27B, 692 for the 35B-A3B (`ARC_LAUNCH_STATS=1 runz ... --n 32` prints them and the host
time). On the laptop the host takes 3.6 / 2.6 ms per token, hidden behind the GPU's work, but the GPU idles ~7 us
between kernels (step time against the kernels' own time: 35B 5.2 ms of 51.8, 27B 6.8 of 208.7).

`replay_probe` times 700 dependent kernels appended as the engine does against a recorded list replayed. Laptop:
4,096-float kernels 1.36 -> 1.07 ms, 65,536-float ones 1.95 -> 2.01: a replay saves ~0.4 us a kernel at most, under
1 % of a token. The idle time between kernels is the GPU's own (one kernel finishes before the next starts), so
fewer kernels (fused) is the way there, not a replay. On a B-series card:

```powershell
.\bin\replay_probe.exe --kernels 700 --floats 4096
.\bin\replay_probe.exe --kernels 700 --floats 65536
$env:ARC_LAUNCH_STATS=1; .\bin\runz.exe <35B-A3B gguf> --bench-pp 256 --n 32; Remove-Item Env:ARC_LAUNCH_STATS
```

A replay saving several us a kernel there would make it worth building (35B: up to a third of a 13 ms token).
**A B60, 2026-11-06 (4,096 floats):** 700 kernels 1.790 ms appended, 0.459 ms replayed (2.56 -> 0.66 us a kernel). The
35B takes 632 launches and 2.89 ms of host time per 12.0 ms token (4.6 us a launch). So a replay could save 1.2-2.5 ms
of a token, ~10-20 %, if the host's time is on the token's critical path and a step can be replayed at all: the
experts change every token. Not measured in the engine, not built.
Whatever is built for the B-series goes in `zero/gemm/strategies/` and kernels of its own, chosen on discrete GPUs only: the
iGPU kernels stay as they are.

**Built 2026-11-08, off by default: `ARC_BATCH=n`.** A step cannot be recorded once and replayed as it is, because its
arguments (positions, lengths) change every token. So each step is recorded again, in regular in-order lists of up
to n kernels. Each list is appended to the immediate list as soon as it is full
(`zeCommandListImmediateAppendCommandListsExp`), so the GPU starts on the first list while the host records the next.
The lists start at 4 kernels after each host wait and double up to n. The commands, their order and the list are the
same as before, so the results are bit-identical.

- **The laptop:** the call works. `replay_probe` shows no gain there (as before), and the engine's generation is the
  same on the 4B.
- **The 35B's catch: it waits on the host about 40 times a token**, because every MoE layer reads its experts' ids for
  the expert cache (`ARC_LAUNCH_STATS=1` prints the waits). Between waits there are only ~15 kernels, so the lists
  stay short; on the laptop that was -5 %.
- **`ARC_XALL`** drops those reads when every expert is cached, as on a 24 GB card. The kernels then read the same
  expert addresses with no waits between layers. On the laptop the cache never holds every expert. A B60, 2026-11-09:
  the 35B 78.77 -> 88.05 tok/s, host waits 43 -> 3 a token, the same tokens: **on by default on discrete cards since
  then** (`ARC_XALL=0` off).

`bench\decode_try.ps1` has rows for both and checks that their tokens match plain.

## 6. The f16 XMX prompt GEMM (`ARC_X16=1`, 2026-11-02)

The int8 XMX GEMM (`gemm.cl -DXMX`) was only ~10 % faster than DP4a on a B60 (27B: 450 vs 406 tok/s). Every 16- or
32-value block of a W8 weight row has its own scale, so each int8 DPAS (8 tokens x 16 columns x 32 values) starts
from zero and its 8 results are scaled one by one on the vector unit: about as much work as the DP4a dot products it
replaced. At 617 tok/s the 27B's prompt does ~33 int8 TOPS, about 17 % of the B60's XMX peak.

`kernels/gemm_x16.cl` works like the f16 GEMMs of vLLM and llama.cpp's SYCL backend instead:
- each 16-column group's weights are decoded to f16 once with their scales applied (times 256, so small weights stay
  normal f16) and used for 8 to 32 tokens;
- the activations are made f16 once per GEMM (`act_half`), each row divided by its largest scale, so every value
  stays within +-127 whatever the activations;
- one f32 DPAS accumulator per 8 tokens runs over the whole row (`intel_sub_group_f16_f16_matrix_mad_k16`);
- the row's scale is multiplied back at the end.

It covers the W8 layouts (100..103). That is the 27B's IQ3_S, decoded just in time. Other weight types keep
`gemm.cl`.

The kernel is off until a B60 measures it: `ARC_X16=1` turns it on, on a discrete GPU with XMX only. At start it is
checked against the DP4a kernel on random data: every W8 layout, per-32 and per-256 activation scales, stored,
split-K, added and fused SwiGLU. It is taken only when the error is under 0.5 % of the result's size. f16 rounding
gives ~0.03 %; a wrong layout gives ~100 %.

Changes from the self audit (2026-11-02):
- Weights are decoded times 16, not 256. 256 turned any weight of 256 or more into inf, and its column into NaN.
- The f16 activations' buffer (143 MB for the 27B at 4096-token chunks) is reserved with the other buffers, so the
  memory plan counts it.
- A short chunk (padded to 16 rows) takes 16 or 8 tokens per sub-group instead of falling back to `gemm.cl`.
- The start-up check goes through the engine's own launch, with:
  - a partial row group, a column offset and a row stride wider than N;
  - a matrix whose column groups CG does not divide;
  - activation scales spread over three decades.
- The check's verdict is kept per device, and a GPU wait that gives up during it is not taken as a verdict.
- A fused SwiGLU is never cut into split-K pieces (this also applies to `gemm.cl`; no model does it yet).

`ARC_X16_TRY=1` runs the kernel anywhere, with DPAS emulated by shuffles where the GPU has none. That is how it was
checked on the 125H laptop (Qwen3.8 27B IQ3_S): the check's largest error was 3.1e-4, and the next-token top-10 was
unchanged.

`ARC_X16_CG=2` / `4` (2026-11-02): each sub-group covers 2 or 4 column groups. Their weights are decoded once per
k-step, and each 8-token read of the activations feeds 2 or 4 DPAS instead of one. With one group, every 16
columns read the whole activation block again from L2, about 16 flop per byte, which caps the kernel far below
XMX's rate (inferred). sycl-tla's BMG GEMM uses 32 x 64 per sub-group and 256 x 256 per work-group. Each
accumulator still adds its 16-blocks in the same order, so CG 1 / 2 / 4 give the same logits bit for bit (checked
with DPAS emulated, 27B).

```powershell
.\bench\gpu_sweep.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -Phases P   # the ARC_X16 rows
$env:ARC_X16=1; .\bin\runz.exe C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --bench-pp 4096 --n 64; Remove-Item Env:ARC_X16
```

## 7. Smaller switches (2026-11-02)

- The 2-8 token GEMV (MTP / DFlash2 verification, batched slots) with the default register file (128) instead of 256
  registers per thread: **the default on discrete GPUs since 2026-11-03** (B60, 2026-11-02: 27B MTP 43.3 -> 47.1
  tok/s). `ARC_GEMV_MT_GRF=256` goes back; `bench\decode_try.ps1` has a row for it ("mtp MT_GRF=256"). The iGPUs keep
  256: the 125H, forced to 128 for a test (2026-11-03, 27B `--mtp`, 256 tokens, warm run), went 11.78 -> 9.57 tok/s
  with the same tokens.
- The XMX checks run once per process. A split model's GPUs are the same device, and each shard checked again: 4
  B60s took 8.7-14.9 s to load.

## 8. 2D block loads and H8, measured (issue #4, 2026-11-06, commit 9c18778)

One Pro B60, Qwen3.8 27B IQ3_S, `runz --bench-pp 4096 --n 16 --prof`, the owner's logs:

| Prompt GEMMs | tok/s | GEMMs' GPU time (`gemm_down` / `up` / `gate`, ms) | Rotations |
|---|---|---|---|
| DP4a (`ARC_NO_XMX=1`) | 402 | 2,209 / 2,200 / 2,073 | - |
| XMX | 608 | 1,401 / 1,350 / 1,316 | - |
| XMX + H8 | 570 | 1,133 / 1,087 / 1,033 | 1,575 ms |
| XMX + 2D | 752 | 1,100 / 1,072 / 1,005 | - |
| **XMX + 2D + prefetch (the default now)** | **763** | 1,087 / 1,066 / 982 | - |
| XMX + 2D + H8 | 688 | 824 / 802 / 761 | 1,575 ms |

- **2D block loads with the prefetch are the default on discrete cards.** Generation does not use these kernels (20.5
  tok/s in every row). iGPUs do not get them: the laptop's logits are bit-identical (4B, 16 tokens, `--dump-logits`),
  and an iGPU with XMX has not measured them.
- **What guards them:** at start the kernels are compared with DP4a bit for bit on random data (K = 1024), and the log
  says "with 2D block loads" when they pass. On a B60, 2026-11-07, the 27B's logits on an 11-token prompt and 16 tokens
  were bit-identical with and without them (`fc`), and they ran over 2 and 4 cards. The check:

  ```powershell
  $env:ARC_GEMM_2D=0; .\bin\runz.exe <model.gguf> "<a prompt>" --n 16 --dump-logits off.bin; Remove-Item Env:ARC_GEMM_2D
  .\bin\runz.exe <model.gguf> "<a prompt>" --n 16 --dump-logits on.bin
  fc.exe /b off.bin on.bin
  .\bin\runz.exe <model.gguf> --bench-pp 4096 --n 16 --gpus 4
  ```

- **H8 stays off.** Its GEMMs are ~20 % faster alone and ~40 % with 2D loads, but rotating the weights (1,105 ms) and
  the activations (470 ms) costs more. With rotations costing nothing, 2D + H8 would take 4,278 ms of GPU time, about
  950 tok/s: an upper bound worked out from the table, not a measurement. Fusing the rotations into `decode_w8` and
  the quantization kernels is what could reach part of it.
- **H8's accuracy on the B60:** USAGE.md, 4 x 512: perplexity 6.6371 -> 6.6577; KL against the default path mean
  0.00120, max 0.0777, same top token 98.04 %.
- **H8 over several B60s:** [multi-gpu.md](multi-gpu.md).

**Why that H8 did not gain what another engine's does.** That engine (Apache-2.0, a B70, a
W4A16 checkpoint; `src/kernels/prefill/pf_int8.cl`, `src/runtime/prefill/int8.cc`, spec 5) gains 1.28x over its bf16
prompt, 2,104 tok/s. Its GEMM runs 2.29x faster than the bf16 one (gate || up: 6.08 -> 2.66 ms) at 72-81 % of the int8
DPAS peak, and pays about 50 % of that GEMM's time for its rotations. Ours on the B60 (2D + H8): the GEMM 1.33x, ~60
of ~194 T/s (31 %), the rotations 47 %. So the rotations cost about the same share: the GEMM is what falls short. The
differences its code shows:

| | the other engine | ours before 2026-11-06 | ours now (`ARC_H8=1`) |
|---|---|---|---|
| Scales | one per column, one per token, applied once at the end of K | one per 256 values | the same as the other engine |
| Column scales | computed once per weight | every decode | once per weight |
| Rotation | in registers, 64 floats x 16 lanes; words through local memory once | through local memory, a barrier per stage | in registers |
| Signs before the rotation | random, per K | none | none (`ARC_H8_D=1`: random): no gain measured on our models |
| Activations rotated from | bf16, not rounded before | int8 | f32, but the int8 rounding still runs |
| Weights rotated from | the file's int4, in one kernel | our W8 form, decoded first | the same as before |
| DPAS sums | stay in the DPAS accumulators | each DPAS starts at zero, then an add per token | stay in the accumulators (no B60 run yet) |
| Activations | 2D loads, 32 rows at once | 2D loads, 8 rows at once | the same as before |
| Weights | 2D loads with a prefetch, 32 columns a sub-group | block reads, 16 columns | the same as before |
| Sub-group tile | 32 tokens x 32 columns, a 256 x 128 work-group, a split barrier each 64 values | 16 x 16 | the same as before |
| Registers | not stated for its production kernel (its W4A8 probe: 256) | 128 | the same as before |
| Slabs | rotates and multiplies 1024 columns at a time | a whole matrix at a time | the same as before |
| Fused GEMMs | gate and up in one GEMM, the SiLU in its end; qkv and z in one | separate launches | the same as before |

Its production default since 2026-10-27 is bf16 again, by its operator's decision, with int8 opt-in.

**The iGPU, 2026-11-06, 27B IQ3_S, `--bench-pp 4096 --n 16 --prof`, best of 3 per run, alternated with the default;
KL against the default path on USAGE.md, 4 x 512:**

| Form | tok/s | GEMMs' GPU time | Rotations | 27B KL mean / max | 4B KL mean / max |
|---|---|---|---|---|---|
| Default | 139.9-140.3 | 25.7-26.1 s | - | - | - |
| H8, one scale per 256 values | 111.9 | 25.6 s | 6.64 s | 0.00100 / 0.030 | 0.00403 / 2.41 |
| H8, per column and token, a second rounding pass | 105.7 | 26.8 s | 7.87 s | 0.00198 / 0.094 | 0.00521 / 2.07 |
| H8 in registers, one pass, signs, from int8 | 121.2-122.5 | 25.0-25.3 s | 4.23-4.33 s | 0.00148 / 0.048 | 0.00243 / 0.072 |
| **H8 now: also from f32, no signs** | **115.8-117.2** | not read | 4.24-4.33 s | 0.00154 / 0.064 | 0.00267 / 0.118 |

- On DP4a the scales were not the cost: the GEMMs gained 1-4 %. DP4a runs the same dot products with or without them.
  With the rotations free, H8 could only reach ~+3 % over the default. **It stays off on the iGPU.**
- The rotation in registers: `h8_act` 1.68 -> 0.58 s, `h8_weights` 4.96 -> 3.70 s.
- The signs show no clear gain. Against the default path on USAGE.md the 4B went 0.00310 / max 0.56 without them to
  0.00243 / 0.072 with them, but against f32 below it goes the other way, so they are off (`ARC_H8_D=1`: on).
- 4B (weights resident, rotated once): 846-925 tok/s against 885-900 by default, within the run-to-run spread.
- These are against the default path, not against f32 (the default path: 27B KL 0.0003-0.0004 against f32).
- Split models (`ARC_TP_SIM`, 2 and 4 shards, a 903-token prompt): 27B greedy text equal to one GPU over 16 tokens, KL
  per row at most 0.006. 4B: the text parts at a close choice (one GPU H8, row 3, KL 0.137, the worst seen: 0.66 / 0.23
  against 0.46 / 0.45; 2 and 4 shards, row 6, a tie of 0.31 / 0.30).

**Against f32** (`tools/ref_forward`, 480 tokens of USAGE.md, one chunk; `runz --kl-ref` now also prints the logits'
relative L2, worst cosine and top-5 overlap, each row's mean taken out). "Simulated" is the closest to the other engine's method
on our models: `ref_forward REF_HAD=1024 REF_HAD_D=1`, activations rotated straight from f32, one int8 scale per token
and per weight row. It keeps our weights' quantization (IQ3_S, Q4_K), not its W4A16 file.

| Model, form | KL mean | KL max | Same top token | Relative L2 | Worst cosine | Top-5 |
|---|---|---|---|---|---|---|
| 27B default | 0.00054 | 0.015 | 475 / 480 | 2.55 % | 0.952 | 0.986 |
| 27B H8 per 256 values | 0.00109 | 0.020 | 468 | 3.55 % | 0.936 | 0.977 |
| 27B H8 from int8, signs | 0.00141 | 0.058 | 465 | 5.45 % | 0.790 | 0.976 |
| 27B H8 from int8, no signs | 0.00151 | 0.042 | 470 | 5.46 % | 0.805 | 0.975 |
| 27B simulated | 0.00080 | 0.032 | 476 | 4.59 % | 0.802 | 0.983 |
| 27B simulated, no signs | 0.00083 | 0.026 | 476 | 3.22 % | 0.939 | 0.980 |
| 4B default | 0.00100 | 0.032 | 472 / 480 | 2.46 % | 0.998 | 0.979 |
| 4B H8 per 256 values | 0.00195 | 0.025 | 469 | 3.42 % | 0.992 | 0.974 |
| 4B H8 from int8, signs | 0.00274 | 0.126 | 468 | 4.03 % | 0.989 | 0.968 |
| 4B H8 from int8, no signs | 0.00245 | 0.030 | 468 | 3.98 % | 0.995 | 0.970 |
| 4B simulated | 0.00150 | 0.011 | 471 | 3.15 % | 0.996 | 0.970 |
| 4B simulated, no signs | 0.00155 | 0.039 | 468 | 3.20 % | 0.996 | 0.978 |

| 27B H8 from f32, signs | 0.00133 | 0.127 | 476 | 5.13 % | 0.791 | 0.975 |
| **27B H8 now: from f32, no signs** | **0.00113** | 0.046 | 474 | 4.05 % | 0.828 | 0.977 |
| 4B H8 from f32, signs | 0.00191 | 0.050 | 469 | 3.55 % | 0.995 | 0.974 |
| **4B H8 now: from f32, no signs** | **0.00195** | 0.018 | 464 | 3.63 % | 0.995 | 0.977 |

- Every form is about ten times under the 0.015 limit on the mean.
- **Rotating the activations from f32 instead of their int8 form** lowers the KL: 27B 0.00151 -> 0.00113, 4B 0.00245
  -> 0.00195 (both without signs). It costs ~5 % on the iGPU (122 -> 116-117 tok/s): the quantization kernels write a
  float copy as well (0.99 -> 2.2 s), `h8_act` reads it value by value (0.58 -> 0.99 s), and it takes four more times
  the int8 activations' memory (27B at 4096 tokens: +285 MB). The int8 rounding still runs for the GEMMs H8 does not
  cover and for generation; a chunk's kernels could skip it. It closes part of the gap to the simulation. What is left is not separated yet. The simulation has only the GEMMs' error, where
  the engine also has its attention and its weights first decoded to int8; the default's own 0.00054 / 0.00100 is of
  that size.
- The signs do not earn their place in these runs: the largest row's KL is higher with them in five of six pairs
  (27B from f32 0.127 against 0.046), the means about equal.
- The per-column form has a higher KL than the per-256 one in the engine: coarser scales cost accuracy.
- The other engine publishes no KL for this path. Its 12.0 -> 12.5 % relative L2 (against bf16, the file's own error included)
  means about 3.5 % added, if the errors are independent (worked out here): the same size as ours, 3.2-4.6 %
  in the simulation, but on another model file, prompts and reference.

**The B60, 2026-11-07, commit 515f416, 27B IQ3_S, `--bench-pp 4096 --n 16 --prof`, the owner's log:**

| Form | tok/s | GEMMs' GPU time | Rotations | Quantization kernels |
|---|---|---|---|---|
| Default: 2D + prefetch | 758.7-763.9 | 4,373 ms | - | 166 ms |
| **H8 now** (per column and token, from f32, no signs, DPAS accumulators) | **916.2-918.5** | 2,766 ms | 555 ms | 328 ms |
| H8 now, `ARC_GEMM_TM=32` | 747.6-750.0 | 3,772 ms | 552 ms | 328 ms |
| H8 now, `ARC_GEMM_GRF=256` | 781.8-783.3 | 3,531 ms | 554 ms | 327 ms |

| GPUs | Default: 2D + prefetch | H8 now |
|---|---|---|
| 2 | 1,090-1,097 tok/s, step 27.3 ms | not run |
| 4 | 1,455-1,501 tok/s, step 18.4 ms | 1,546-1,570 tok/s, step 18.3 ms |

- The per-column scales did what they were built for on XMX: the GEMMs are 1.58x the default's (1.33x in the per-256
  form), about 72 T/s on gate + up, ~37 % of the int8 peak (worked out; the other engine's 72-81 % on a B70).
- Against the default path: KL mean 0.00144, max 0.0274, same top token 97.25 %, perplexity 6.6371 -> 6.6501.
- H8 takes 0.34 GiB more GPU memory. Generation is unchanged (20.5 tok/s).
- Over 4 cards H8 adds 5 %: GPU time per card would allow ~1.1 s per chunk and a chunk takes 2.6 s, so the sums limit it.
- Not run yet: H8 on the 35B or on a model with resident weights, so it stays opt-in.

**What the B60 was asked to run first** (the kernels build for Battlemage with ocloc,
and a failure of the start check now only leaves H8 out of the XMX GEMMs, with the rest of XMX kept for runs without
`ARC_H8`):

```powershell
$env:ARC_H8=1; .\bin\runz.exe <27B gguf> --bench-pp 4096 --n 16 --prof
$env:ARC_GEMM_TM=32; .\bin\runz.exe <27B gguf> --bench-pp 4096 --n 16 --prof; Remove-Item Env:ARC_GEMM_TM
$env:ARC_GEMM_GRF=256; .\bin\runz.exe <27B gguf> --bench-pp 4096 --n 16 --prof; Remove-Item Env:ARC_GEMM_GRF
.\bin\runz.exe <27B gguf> --perplexity USAGE.md --ppl-chunks 4 --ppl-kl base.kl; Remove-Item Env:ARC_H8
```

If the GEMMs reach far more than the 1.33x, the next steps are the weights in 2D loads and a wider tile.

**The B60's sweep (2026-11-08, package 4aae0c5).**
- **27B, default path:** 770 tok/s at 4K. No setting was 3 % ahead (column groups 4: 780, no split-K: 781); 256
  registers 514, 32 tokens 679.
- **27B, H8:** 924 tok/s at 4K, and **966 with `ARC_GEMM_CG=4`** (CG 2: 949). At 16K, 892 and 930.
- **But at 512 tokens H8 loses:** 493-500 tok/s against 619 for the default. The rotations do not pay at short
  prompts, so H8 as a default would need a chunk-size floor.
- **Accuracy:** H8's KL against the default is 0.00136 (max 0.024, same top token 97.8 %), perplexity 6.2865 ->
  6.2951. CG 4 gives the same numbers.
- **35B:** `ARC_MOE_WY=4` 3,221 against 3,172 (+1.5 %; WY 2 and 8 alike), bit-identical. `ARC_MOE_CG`, H8 and f16
  XMX: no gain. Chunk 8192 stays best (4096: 2,966; 2048: 2,624).

**Generation (2026-11-08).** One B60, from issue #4's logs:
- **The 27B** generates 22.4 tok/s (44.6 ms a step) and reads 11.3 GB a token, about 57 % of the measured 429
  GB/s; at full bandwidth a step would be ~26 ms (~38 tok/s). With MTP it reaches 47 tok/s.
- **The 35B** generates 84 tok/s and reads 2.4 GB a token (42 %).
- **The laptop's `--prof-gen` of the 27B:** the GEMVs take ~92 % of a step (gate / up / down alone 59 %), the small
  kernels under 10 %.

The levers, largest first:
- **Command-list replay.** `replay_probe` on a B60 measured 2.56 us per kernel on the engine's immediate list
  against 0.66 us replayed. With 632 kernels a token that is ~1.2 ms of the 35B's 12 ms (~10 %), and ~1.8 ms of the
  27B's 44.6 (~4 %). It needs the per-token values (position, context length, KV offsets) in GPU memory, or mutable
  command lists, so the list is recorded once. Not built yet.
- **The IQ3_S GEMV.** It goes through a local window with two barriers a step: `ARC_GV_IQ3S=1` (gemv_v) to measure.
  `ARC_GEMV_PF=1` gave +3 % (22.39 -> 23.11).
- **The MoE per-tile GEMVs:** their rows per sub-group (`ARC_MOE_GR_GU` / `_DN`): one token on Qwen4 / Flash Next
  measured on three B60s and the default since 2026-12-10 (#121, with `ARC_MOE_RL_GU` / `_DN`); prompts and the other
  models unmeasured on a B60.
- `bench\decode_try.ps1` now ends with a `--prof-gen` table per model, the first such profile from a B60.

**Generation (2026-11-09, package 2c132a9, `decode_try.ps1`, 256 tokens, best of 2).** One B60 (of four in the
machine):
- **27B IQ3_S:** plain 23.21 tok/s, MTP 49.31 (69 % accepted). No switch beat plain clearly: GEMV_PF=0 22.45,
  GVROWS 1/2/4 21.99-23.04, GV_IQ3S=1 23.31, BATCH 16/32/128 22.5-23.1 (same tokens), GEMV_GRF=256 21.17. "mtp
  MT_GRF=128" 51.53 runs the default setting, so MTP's run-to-run spread is about ±4 %. The profile: 56 % of 431
  GB/s; gate / up / down 59 % of the GPU time, 837 kernels and 4.4 ms of host time a token (the GPU stays busy: not
  the limit). The ceiling at full bandwidth is ~38 tok/s; ~30 is a realistic target for plain generation.
- **35B-A3B UD-IQ4_XS** (every expert cached): plain 78.77, **XALL=1 88.05** (same tokens), **GEMV_PF=0 85.15**, MTP
  113.73 (mtp7 109.54), BATCH 16/32/128 **49-51** (much slower: command lists do not suit the MoE layers' waits),
  XALL=1 BATCH=32 85.27, MOE_GR_GU / _DN 77.95-78.33. Made defaults: XALL on and GEMV_PF off for MoE models on
  discrete cards (their sum not measured yet).
- **27B prompt, `--prof`:** 512 tokens 669 tok/s, of which `h8_decode` 231 ms (31 %): the H8 weight decode costs the
  same at any prompt length. 4096 tokens 1,018 tok/s: the FFN GEMMs 47 %, `gdn_recur` 7.4 %, `h8_decode` 5.9 %,
  attention 5.0 %, `h8_act` 4.5 %.

**Towards 1,200 tok/s on the 27B (2026-11-08).** At 4K the H8 path with CG 4 takes ~4.2 s of GPU time; 1,200 tok/s
is 3.4 s.
- **Done: the weight rotation in the decode pass** (`h8r_decode`), bit-identical. The B60 spent 561 ms in
  decode_w8 + h8_weights per 4K prompt. On the laptop the fused kernel took a third of the two passes' time, so
  roughly 0.35 s might be saved on a B60 (an estimate).
- **Done: `ARC_GEMM_WPF`**, a weight prefetch switch to measure.
- **Not done: the activation rotation in the norm / SwiGLU kernels** (`h8_act`, 183 ms). The four kernels would need
  a sub-group per rotation block and a row-wide maximum, and the sums would come in another order (not
  bit-identical) for ~4 %.
- **Not done: the SwiGLU / norm quantization in the GEMM epilogue.** It needs each row's largest value over all
  columns, which are spread over many work-groups; the SwiGLU product itself is already fused into the up GEMM.
- **Not done: a wider XMX tile (32 x 64 per sub-group, as sycl-tla and another engine).** The GEMMs run at roughly 80 TOPS
  of int8 (the B60's peak is around 197, from memory). This is the largest lever left, and a rewrite of the XMX
  kernel.

**The B60 sweep run before that (2026-11-07): `bench\b60_sweep.ps1`.** From each of the two best paths, the default (2D loads with
the prefetch, 764 tok/s) and H8 (918), it changes one setting at a time (TM, WGY, RG, CG, registers, split-K, 2D loads;
a winner must be 3 % ahead), puts the winners together (or keeps the single best change if that is faster), then measures default, H8 and both "best" sets at 512, 4K and
16K tokens (16K also in 4K chunks), checks their KL and perplexity against the default over 4 chunks of USAGE.md, and
with `-MoeModel` the 35B's `ARC_MOE_CG` / `ARC_MOE_WY` shapes and H8 there.

**iGPUs with XMX (2026-11-07): the same defaults as the discrete cards, none of it measured on one yet.**

| GPU | XMX GEMM in ocloc 2026.1 | 2D loads | Registers for the GEMM |
|---|---|---|---|
| Lunar Lake (140V), `lnl-m` | real `dpas.8x8` | yes | 128 |
| Panther Lake (B390 and others), `ptl-h` | real `dpas.8x8` in all 19 builds (W8 100-103, Q8_0, Q4_K, Q5_K, Q6_K, each with and without per-32 activations, H8R, the MoE tiles at 128 and 256 registers), no DP4a left, 16 2D loads, **no spills** (read 2026-11-07) | yes | 128 |
| Arrow Lake H (140T), `arl-h` | `gemm_x8.cl`: real `dpas.8x8 (8\|M0)` in all W8 and H8 layouts, no spills (read again 2026-11-07 with the 140T's options, 256 registers: scratch 0 in all ten). For the same 16 DPAS it has ~2,430 instructions against Panther Lake's ~1,890, each DPAS covering 8 columns instead of 16: about 2.5x the vector work per multiply. Native types stay on DP4a | no | 256 (the 16-lane form spilled with 128: its registers are 32 bytes) |

**The start-time speed check on iGPUs with XMX (2026-11-07; no longer by default there since 2026-12-26,
`ARC_XMX_SPEED=1` runs it).** After the bit-for-bit check, an iGPU with 16-lane XMX
times a GEMM of a model's size (512 tokens x 17,408 x 5,120, the 27B's gate: 89 MB of weights, past the caches), as the
engine launches it, 2D loads included. Best of 3 each after a warm-up; XMX is taken only if at least 3 % faster. DP4a is
timed as it would run without XMX: the GPU's own defaults, not the discrete cards' switches (128 registers made the 125H's
DP4a GEMM 4.7x slower in this check, 47 ms against 10). If XMX loses, those switches are dropped as well. The log line is
"XMX speed check (a 512 x 17408 x 5120 GEMM)". Discrete cards skip it (`ARC_XMX_SPEED=1` runs it there);
`ARC_XMX_FORCE=1` skips it. Tested on the 125H only with DP4a in the XMX slot (`ARC_XMX_TRY=2 ARC_XMX_SPEED=1`): DP4a
10.0-10.3 ms, the stand-in 15.6-15.7 ms, DP4a kept, the same greedy text. No iGPU with XMX has run it yet.
| Meteor Lake (125H) | the driver does not offer it | no | unchanged, 256: logits bit-identical |

- **Why a kernel of its own:** the extension says a device whose smallest sub-group is 8 lanes must call DPAS from an
  8-lane sub-group, with an `int8` operand a. `gemm.cl`'s 16-lane `short8` form is undefined there. On a 140T (issue #5,
  commit 515f416, driver 32.0.101.8864) its results differed from DP4a in every layout, and the engine stayed on DP4a. An
  earlier note here called the DPAS "emulated": that came from an ocloc test using the wrong form.
- **`gemm_x8.cl`:** 8 columns per sub-group, so a 16-column group is two sub-groups, with more loads per value. Tested on
  the 125H with DP4a in place of DPAS (`ARC_XMX_TRY=2`, `-DX8_EMU`): logits bit-identical to the DP4a kernel (4B, 27B, H8),
  the same KL against f32, the same greedy text over 2 and 4 simulated shards; a wrong kernel (`ARC_XMX_TRY=3`) is refused.
- **On real DPAS (140T, issue #5, package 911b6fa, 2026-11-07): right but slower.** The start-time check passed and the
  27B's logits were bit-identical to DP4a (`fc`), but its 2K prompt ran at 113-120 tok/s against 178-182 on DP4a: gate /
  up / down 3.54-3.70 s each against 2.25-2.30 s (1.6x). Generation is the same either way (5.9-6.0 tok/s: GEMVs). With
  H8 on top, 106-112 tok/s. The start-time speed check (a 64 x 64 x 1024 GEMM) had found XMX 17 % faster and taken it:
  that small shape stays in the caches, and with 8 columns per sub-group the real GEMMs read activations twice as often.
- **Since then, until 2026-12-26, XMX was off on 8-lane GPUs** (the GPU runs as with `ARC_NO_XMX=1`, which is the 180 tok/s above);
  `ARC_XMX_FORCE=1` takes it, with the bit-for-bit check. The speed check is gone.
- **Variants for the 140T's owner to measure (2026-11-07): `bench\igpu_sweep.ps1`.** `ARC_X8_W=1` (both halves in one
  sub-group), `ARC_GEMM_GRF=128`, and the tiles that already applied (`ARC_GEMM_TM` / `_CG` / `_WGY` / `_RG`), all with
  XMX forced. ocloc for `arl-h`, per DPAS:

  | Build | Instructions | Memory messages | Spills |
  |---|---|---|---|
  | as before (256 registers, 16 tokens) | 152 | 16.6 | none |
  | `ARC_X8_W=1` | 126 | 11.9 | none |
  | `ARC_X8_W=1`, 32 tokens | 116 | 9.7 | per-16 layouts (100, 103) spill |
  | 128 registers | 153 | 16.6 | none |
  | 128 registers with `ARC_X8_W` or 32 tokens | | | spill (except H8) |

  On the 125H with DP4a in place of DPAS (`ARC_XMX_TRY=2`): logits bit-identical to DP4a for X8W, X8W + 32 tokens and
  X8W + 128 registers (4B, 27B; a 512-token chunked prompt), X8W + H8 identical to H8, and a wrong kernel refused. The
  script also measures prompts of real use (512, 2048, 8192 tokens; 8192 in 1024 / 2048-token chunks) for DP4a, XMX and
  the best variant, and the GEMV's switches (`ARC_GEMV_GRF`, `ARC_GVROWS`, `ARC_GEMV_PF`) for generation.
- **The 140T's sweep (2026-11-07, package 6b8fb75, two runs): DP4a stays ahead.** 27B, 2K prompt: DP4a 172-183 tok/s;
  XMX 108-114; the best XMX variant, 128 registers, 162-168 (8-9 % behind DP4a at 512, 2K and 8K tokens alike), then
  32 tokens per sub-group 156-162. `ARC_X8_W=1` did not help (107), and with 128 registers it fell to 88. Column groups,
  work-group heights, row groups and H8: 101-120. So the XMX kernel is held back by how many threads it keeps in flight
  (128 registers: twice the threads) more than by its loads, which X8W cut. Chunk sizes (1K / 2K / 4K for an 8K prompt)
  change nothing. Generation: the GEMV switches within noise (second run 5.89-6.09 tok/s; the first run's low values
  were a stall in the first steps, its median steps 162-168 ms as the second's).
- **Generation on the 140T (2026-11-08):** the 27B makes 6.0 tok/s (~165 ms a token), reading 11.3 GB a token at
  ~85 % of its ~79 GB/s. The bandwidth bound is ~143 ms (~7 tok/s), so the GEMVs have at most ~15 % left.
  - **The lever is drafting:** MTP (the `-mtp` GGUF's own block) and DFlash2 read the weights once for several
    tokens. That took a B60 from 22 to 47 tok/s and the 125H from 4.9 to 18.1; not measured on a 140T yet.
  - **The GEMV switches now act wherever they are set** (`ARC_GEMV_GRF`, `ARC_GEMV_PF`, and `ARC_GEMV_MT_GRF=128`).
    Before, they needed the xe2 switches on, which the 140T no longer has with DP4a prompts, so they were ignored
    there.
  - `bench\decode_try.ps1` covers all of it, with `-DFlash <drafter folder>`.
- **The 140T's `igpu_grf_sweep` (2026-11-08, package 4aae0c5, two runs): XMX wins for the first time, with H8.**
  - **The best set:** XMX + `ARC_GEMM_GRF=128` + `ARC_H8=1` + `ARC_GEMM_TM=32` + `ARC_GEMM_CG=2`, 200.5-200.6 tok/s on
    the 27B's 2K prompt against DP4a's 173-182 (+10 %). KL against DP4a 0.00154 (max 0.064).
  - **Without H8**, XMX with 128 registers and CG 4 only matches DP4a (183).
  - **DP4a has no setting that gains.**
  - **f16 XMX is out on this GPU:** 42-75 tok/s.
  - **That package predates the fused H8 decode (685ff57).** The 140T's 27B weights are decoded just in time, as the
    laptop's, where fusing gave H8 +13 %.
  - **Not yet measured:** short prompts (on a B60, H8 lost at 512 tokens) and the newer package; both are asked for
    before any default changes.
- **f16 XMX at 8 lanes for the 140T (2026-11-08): `ARC_X16=1`, `gemm_x16.cl -DX16_SG8`.**
  - **Why:** the 140T's int8 XMX kernel lost to DP4a mostly in the vector work between DPAS (the per-32 rescaling). In
    f16 the weights are decoded with their scales, and one DPAS accumulator sums the whole row. Strata made the same
    choice for the A770, which is Xe1 with 8-lane XMX like the 140T.
  - **Form:** the extension's 8-lane form (a: `int8`, two halves per lane), two sub-groups per 16-column group, the
    grid of the 16-lane kernel.
  - **ocloc `arl-h`:** real `dpas.8x8` in all four W8 layouts at 8, 16 and 32 tokens per sub-group, and no spills at
    256 or 128 registers. Counted per multiply it has slightly more instructions than the int8 kernel (one f16 DPAS
    covers k = 16, the int8 one k = 32), so only a 140T can say whether it is faster.
  - **On the 125H, DPAS emulated (`ARC_X16_TRY=1`):** the start-time check passes with a largest error of 2.9e-4 of
    the result. KL against DP4a over 4 perplexity chunks: 4B 0.00087 (max 0.048), 27B 0.00069 (max 0.018); 27B
    perplexity 6.2847 -> 6.2797. Results are the same at every TM.
  - **Not done:** MoE experts (Flash Next) on it; they stay on DP4a per tile.
- **Next for the 140T (2026-11-08): `bench\igpu_grf_sweep.ps1`.** Four bases swept: XMX with 128 registers and DP4a
  at its 256, each without and with H8. Each setting (TM, WGY, RG, CG, split-K) is changed alone, the two best are
  crossed, and all gains are put together. Then the other H8 forms (`ARC_H8_SB`, `ARC_H8_D`) on the faster H8 base,
  and KL / perplexity of every best set against DP4a. `ARC_GEMM_GRF=128` and `ARC_GEMM_CG` now also act on the DP4a
  GEMM of iGPUs when asked for (bit-identical; 4B and 27B logits on the 125H, H8 too). DP4a with 128 registers is
  measured once only: ocloc for `arl-h` shows it spilling in every layout (750 scratch messages for the 27B's layout,
  none at 256), and on the 125H it ran 6x slower (27B 120 -> 19 tok/s, 4B 958 -> 160).
- The 140T before, all on DP4a: 27B pp2048 180 tok/s, 6.0 tok/s; with `ARC_H8=1` 160 tok/s, as the rotations (1.56 s)
  cost more than the GEMMs gain (~5 %).

## 9. DeltaNet in chunks and attention on XMX (QUEUE F33.1 / F33.2, 2026-11-09): `bench\f33_sweep.ps1`

The B60's 27B 4K prompt spent 290 ms in `gdn_recur` and 198 ms in `attention` (2026-11-09 profile).

- **`gdn_recur`** walks the tokens one by one, a work-item per state row: nv*128 work-items (6,144 for the 27B's 48
  heads), about 30 % of a B60's threads. **`gdn_chunk`** takes 32 tokens at a time: the chunk's tokens' deltas from
  one forward substitution over a 32 x 32 matrix, the outputs from the chunk's q.k matrix and the state at its start,
  the state moved once. Four work-items per state row: 4x the work-items. **`gdn_chunk_x`** holds the state as DPAS
  accumulators and does all of the chunk's products as f16 DPAS: k.k and q.k (an 8 x 16 tile per sub-group), state x
  k, state x q, the deltas through (I + A)^-1, the outputs and the state update, every operand split into high and
  low halves (~22 bits) after a power-of-two scale that keeps the low halves out of f16's subnormal range (a DPAS
  that flushes them would lose them): 192 DPAS per sub-group and chunk on a B60, no spills. **`gdn_chunk_x8`**: the
  same at 8 lanes for the 140T (264 DPAS). Only (I + A)^-1 (32 rows, one sub-group) stays on the vector units.
- **The vector form `gdn_chunk` is no gain on the laptop:** 4B, 4K prompt, `gdn_recur` 252-272 ms against
  `gdn_chunk` 2,409 ms (16-float reads) / 3,662 ms: its k.k / q.k products and the local-memory reads cost more than
  the extra work-items win back. It stays as `ARC_GDN_CHUNK=1` / `2` for a B60 to measure; `=3` without XMX (or
  with a failed check) runs `gdn_recur`, not it.
- **`attn_q8` on XMX:** its int8 q.k sums (8 DPAS per 16-key tile at 256 dims) and its u8 P x int8 V sums (16 DPAS,
  half of each zero: a tile has 16 keys, a DPAS takes 32) replace 2 x 256 DP4a per tile and head group; everything
  around them is attn_q8's, in the same order. DPAS sums integers exactly, as DP4a does: bit-identical. Not for the
  140T: the attention kernels run 16-lane sub-groups there, and its DPAS takes 8.
- **Checks without XMX (the laptop):** the chunked math in numpy (f32 1e-7 relative); every kernel on the CPU's
  OpenCL (oneAPI) against a double reference (`gdn_chunk` 5.5e-7, both XMX forms with DPAS emulated 4e-6, output);
  ocloc for Meteor Lake, Battlemage and Arrow Lake H: no spills. At start each XMX kernel is compared with its vector
  twin on random data (`gdn_chunk`: 1e-4; `attn_q8`: bit for bit) and not used if they differ.

## 13. Prefill plan (2026-11-13), from a Pro B60's profile

**The data** (manoreken2, issue #4, package 2026.11.13.11, one Pro B60, Qwen3.8 27B IQ3_S): prompts of 512 / 4K / 16K
tokens 736.9 / 1,322.5 / 1,192.9 tok/s. `--prof` at 4K, 3,051 ms of GPU time:

| Group | ms | Share |
|---|---|---|
| GEMMs on XMX (H8, 32 x 64 tiles): down 492, up 476, gate 391, qkv 178, ssm_out 119, z 114, q 71, o 40, k / v / ab 20 | ~1,900 | 62 % |
| `gdn_recur` (DeltaNet, token by token) | 290 | 9.5 % |
| the weights decoded for the prompt: `h8_decode` 231, `h8_weights` 36, `decode_w8` 30 | 297 | 9.7 % |
| `attention` (XMX) | 189 | 6.2 % |
| `h8_act` 137 + `rmsnorm_quant` 95 (the activations rotated and quantized) | 232 | 7.6 % |
| `gated_norm_quant` 55, `gdn_conv` 40, `attn_prep` 28, `attn_gate_quant` 19 | 142 | 4.6 % |

- The FFN GEMMs do ~1.40e14 int8 operations in 1.36 s: ~103 TOPS, about **52 % of the B60's ~197**. The other GEMMs
  are similar. The tile sweep of the same day (wide tiles up to 32 x 128 / 64 x 64) found nothing better than
  32 x 64: the shape is done; what is left is how the kernel feeds the matrix engines.
- **The decode is per chunk** (W8 just in time: the budget of 9 GB is far below the 27B's 11 GB raw + 26 GB int8).
  It does not shrink with the prompt: at 512 tokens it is ~300 of ~700 ms, the largest cost of a chat turn. A 16K
  prompt in chunks of 4,096 decodes four times.
- **Splits decode per chunk too, because the estimate counts the whole model:** `plan_weights()`
  (`zero/engine_setup.h`) sums every tensor of the file, not the shard's share. Over 2 B60s a shard would need
  ~5.7 + ~13 GB, which fits a 24 GB card, but the check compares 37 GB with the budget.

**The steps, ranked by gain per effort** (each bit-identical unless it says otherwise, each opt-in until a B60
measures it; gains are estimates for the 27B on one B60 at 4K):

| # | Step | Estimate | Effort | Check |
|---|---|---|---|---|
| 13.1 | ✅ built 2026-11-13, B60s to measure. **Splits: the residency estimate per shard** (raw + W8 of the shard's columns and rows), so `--budget 20` keeps a split 27B's decoded weights on 2-4 B60s; then a measurement of `--budget 20` with `--gpus 2 / 3 / 4` at 512 / 4K | splits: the decode gone, ~5-10 % at 4K, ~30 % at 512 | small | `ARC_TP_SIM`: resident = just in time, bit for bit |
| 13.2 | ✅ built 2026-11-13, **on by default since 2026-11-14 as PF=1 PFD=1** (manoreken2's B60 sweep: 4K 1,321.7 -> 1,529.0 tok/s, 512 737.3 -> 867.2, identical logits) (`ARC_GEMM_XW_PF` / `_PFD`, a few chunks ahead rather than a superblock: a work-group's 8 sub-groups share its weights, and a superblock ahead would need ~80 KB of L1 per work-group), B60s to measure. **The GEMM's next superblock prefetched** while the current one's DPAS run (`intel_sub_group_2d_block_prefetch` of the activations and weights into L1; then, if registers allow, the next chunk's A / B read into registers before the DPAS: 32 x 64 uses ~176 of 256) | 52 % -> 65-70 % of peak: -250..-350 ms (8-11 %) | medium | bit for bit (the same integer sums); ocloc `bmg` for spills; DPAS emulated here |
| 13.3 | ✅ **2026-11-14: superblocks staged in local memory once per work-group, 4 rotation blocks a work-group, the per-32 types fused too: the laptop's 27B 1,180 -> 876 ms (kernel), bit-identical; the requantized types stay in two passes (not bit-identical fused). A B60 to measure.** (laptop, 2026-11-13, `ARC_H8=1`, 27B 4K: `h8_decode` 936 ms, ~40 of 73 GB/s, 54 %: the kernel itself is slow on both GPUs, so the laptop measures it) **`h8_decode` at the memory's speed**: ~37 GB of reads and writes in 231 ms is ~160 GB/s of the B60's ~430 (37 %); wider stores, more rows per work-item | -100 ms at 4K (3 %), -15 % at 512 | small-medium | bit for bit; its speed measurable on the laptop too (memory-bound there as well, `ARC_H8=1`) |
| 13.4 | **Measured 2026-11-14 (manoreken2's B60): the 27B at 16K, `--chunk 8192` 1,368 tok/s against 1,359 by default, within noise: the default stays.** **Longer chunks on discrete cards**: `--chunk 8192` for prompts of 8K+ (half the decodes, the GEMMs' rows doubled); never measured for the 27B on a B60 | 16K: -5..-8 % | none (a measurement) | logits change with the chunk height only within the kernels' exact sums: check bit for bit |
| 13.5 | **Measured 2026-11-14 (manoreken2's B60, `ARC_H8_NORM=1`): the 27B 4K prompt 1,522 -> 1,509 tok/s, no gain on a B60 (the laptop: 687-694 -> 498-545 ms of GPU time): stays opt-in.** **The norm, the rotation and the quantization in one kernel** (`rmsnorm_quant` + `h8_act`; `gated_norm_quant` + `h8_act` for `ssm_out`): one read of the f32 row instead of three passes | -100..-150 ms (3-5 %) | medium | bit for bit: the same f32 values rotated in the same order |
| 13.6 | ✅ **built 2026-11-14, opt-in `ARC_W8_PARTIAL_GB=x` (the laptop's 27B, 4 GB: 512 tokens +3-5 %, bit-identical); a B60's size to measure. 2026-11-15: `ARC_W8_PARTIAL_GB=auto` sizes it by the room left after the model, its buffers and its context (the same `--ctx auto` context), discrete cards only (a 140T's 27B: 357 -> 176 tok/s with 26 GiB resident); on by default there since 2026-11-16 (a Pro B70's 27B 4K prompt +8.1 % at a 4K context, +4.1 % at 262K, bit-identical; `ARC_W8_PARTIAL_GB=0` off); a Pro B70's 27B with 16 GB: 4K prompt 2,217 -> 2,358 tok/s.** **One B60: part of the layers' decoded weights resident** (as many as fit next to the context asked; the rest just in time) | -1/3 of the decode: ~-100 ms at 4K, more at 512 | medium | bit for bit (resident and just-in-time weights are the same values) |
| 13.7 | **`gdn_recur` (290 ms)**: the chunked DeltaNet on XMX lost on the B60 (918 against 1,087 tok/s, 2026-11-13): find why (its f16 hi / lo split doubles the DPAS work) before trying again | up to -150 ms | high | KL (not bit-identical) |
| 13.8 | **Splits: the sums** (3 B60s waited 2.3 s per 4K prompt in their sums): `ARC_TP_OVERLAP=1` measured; note that the overlap runs only on the just-in-time path, so 13.1 and it have to be measured together | splits | measurement | already bit-identical |
| 13.9 | ✅ built 2026-11-15 (`ARC_GEMM_XW_WGX`, `ARC_GEMM_XW_LOCK`); `WGX=4` the default on discrete cards since 2026-11-15 (a Pro B70: 4K prompt 2,311 -> 2,396 tok/s, bit-identical; `LOCK` no gain), B60s to confirm. **The work-group of the H8 GEMM as another engine's** (its prefill int8 GEMM on a B70: 32 sub-groups over 256 tokens x 128 columns, a split barrier each 64-value chunk, a 2-chunk prefetch shared by the work-group; 72-81 % of the int8 peak against our ~62 % on a B70, issue #27). Ours keeps its 32 x 64 sub-group tile and adds the column sub-groups and the lockstep | B70 62 % -> 70-80 % of peak: up to -190 ms of a 4K prompt (estimate) | small | bit for bit (the same sums per sub-group) |

The DeltaNet (13.7) has less room than first thought: the other engine's chunked form is not faster than `gdn_recur`. Its
`gdn_scan` row (~128 ms at 4K) is only the last of its ten launches; the six recurrence kernels together take ~155 ms
per 2,048 tokens (its probe of 2026-11-10, after its 3n change), ~310 ms at 4K, against `gdn_recur`'s 263 ms on a B70.

Order: 13.1 (a bug, small), 13.2, 13.3, 13.4 (asked with the next package), 13.5, 13.6, then 13.7. Target: the 4K
prompt 1,322 -> ~1,600-1,700 tok/s on one B60, the 512-token prompt 737 -> ~1,000.

## f16 vector math needs 32-lane sub-groups for the full rate (2026-11-13, issue #12)

A Pro B70's `gpu_bench` measured f16 vector multiply-adds at 21.4 of 45.9 TFLOPS. ocloc for Battlemage shows why: in a
16-lane sub-group, an f16 operation covers 16 halves, `mad (16|M0) :hf`, half of a 64-byte Xe2 register, so it runs at
the FP32 rate. Only a 32-lane sub-group gives `mad (32|M0) :hf`, which fills the register (the packed form, 2x). On
Xe-LPG, with 32-byte registers, 16 lanes already fill one (the 125H: 97 % of paper at 16 lanes). The engine's
kernels use 16-lane sub-groups on discrete cards, so any f16 vector math in them runs at the FP32 rate there.
Most of it waits on memory, so it may not matter; a compute-bound f16 kernel would want 32 lanes or float math.
`bin\gpu_bench.exe`'s row "FP16 (vector, 32-wide)" measures the packed rate.

## Not done yet (needs an Xe2 card to develop on)

- XMX for the 2-8 token verification passes of MTP / DFlash2 (now the GEMV-style kernels).
- Several models' worth of GPUs as replicas (one engine per GPU, requests spread over them) and pipeline
  parallelism for prompts.

## 10. Small kernels and matrices of few rows in a generation step (2026-11-10)

A Pro B60's 27B (issue #4, package 2c132a9, `decode_try.ps1`'s `--prof-gen`) against the bytes of each matrix role
in its GGUF (their sum is the 11,321 MB a token runz reports):

| Role | MB a token | ms a token | GB/s | % of 431 GB/s |
|---|---|---|---|---|
| `lm_head` (Q4_K) | 715 | 1.67 | 429 | 99 |
| `ffn_down` | 2,597 | 7.85 | 331 | 77 |
| `ffn_gate` / `ffn_up` (mostly IQ3_XXS, IQ3_S, IQ2) | 2,390 / 2,410 | 8.60 / 8.60 | 278 / 280 | 64 / 65 |
| DeltaNet qkv + z, `ssm_out`, `attn_q`, `attn_output` | 3,098 | 11.03 | 275-301 | 64-70 |
| `attn_k` / `attn_v` (1,024 rows) | 43 / 42 | 0.22 / 0.22 | 194 / 193 | 45 |
| DeltaNet alpha / beta (96 rows, Q8_0) | 25 | 0.42 | 60 | 14 |
| every GEMV | 11,321 | 38.60 | 293 | 68 |

- The GEMV reads at full bandwidth where decoding is cheap and the matrix tall (the Q4_K head): what holds the rest
  back is the codebook formats' decoding, and the matrices with few rows.
- The other kernels took 3.59 ms a token, and the GPU idled ~2.9 ms (a step 45.1 ms, its kernels 42.2).
  `swiglu_quant` took 15 us each (64 a token) and `rmsnorm_quant` 7 us (129 a token): one work-group per row, so one
  Xe core of 20 did each row.
- Another engine (a B70, a W4A16 27B) reaches 78 % of its card's measured bandwidth by the same means: its GEMVs at
  89-97 % per shape, split-K for the matrices with few rows, and its small kernels spread over more sub-groups
  (its norm 16 -> 320 sub-groups, -2.2 ms a token; its alpha / beta GEMV over 128 sub-groups, -1.9 ms).

Since 2026-11-10, both bit-identical:
- **`ARC_WIDE_ROWS`** (every GPU): a 1-8 token pass's `swiglu_quant`, `gated_norm_quant` and `attn_gate_quant` run one
  sub-group per superblock, as Gemma's `swiglu_quant` already did; `rmsnorm_quant` one work-group per 16 superblocks,
  each summing the whole row's squares the same way. `=0` as before.
- **`ARC_GEMV_SMALL_WG`** (discrete cards): the single-token GEMV of a matrix with at most 512 sub-groups in
  work-groups of 64 instead of 256 (alpha / beta: 6 -> 24 work-groups). Off by default again since 2026-11-12 (see
  below); `=1` turns it on.

`decode_try.ps1` had rows for both off (`WIDE_ROWS=0`, `SMALL_WG=0`, `both off`); since 2026-11-12 it has
`WIDE_ROWS=0` and `SMALL_WG=1`, their tokens checked against plain.
**Measured on a B60 (issue #4, package 97d225b):** 27B plain 23.72 tok/s, WIDE_ROWS=0 23.19 (+2.3 % with it),
SMALL_WG=0 23.71 (no gain), both off 23.18; `swiglu_quant` 31.4 -> 8.8 ms per 32 steps, `rmsnorm_quant` 29.0 -> 25.1
(its work-group still sums the whole row: the next lever for it is a two-stage sum).
**Measured on the 35B (2026-11-12, package 18acafc):** plain 55.85 tok/s, SMALL_WG=0 80.35, both off 80.50,
GEMV_PF=1 79.12, all with the same tokens. So `ARC_GEMV_SMALL_WG` is off by default again; why the 64-item
work-groups cost ~5.5 ms a token on the MoE model only (its profile: 10.3 ms of GPU time in a 20.4 ms step) is not
known yet. Left: `attn_k` / `attn_v` (1,024 sub-groups, rows of 20 superblocks), `attn_prep` (23 us
each: its RoPE's `pow` / `cos` / `sin` in 4 lanes), and the codebook GEMVs themselves.

### Against another engine's decode GEMV (2026-11-15)

Its plain 27B decode on a B70 reads 15.54 GB a token at 33.6 tok/s, ~522 GB/s, 88 % of its measured 590 GB/s. That
figure includes a bf16 output head of 2.5 GB at ~97 %; its linears run at 89-97 % alone. Ours: 11.3 GB a token in
30.8 ms, 365 GB/s, 67 % of 547; the FFN GEMVs at ~62 % (issues #12, #27). Its `src/kernels/gemv.cl` does it this way:

| | the other engine's `gemv` | ours `gemv` (IQ3_S, K-quants, Q8_0) / `gemv_v` (IQ3_XXS, IQ4_XS, IQ2, Q6_K) |
|---|---|---|
| Weights | int4, one f16 scale per 64: a mask (or a shift) and a subtract per weight | codebooks: grid lookups in local memory, sign masks, scales per 32 |
| Lane owns | one output column for the whole K range: no reduction across lanes | one 32-value block of two superblocks: a sub-group reduction per row at the end (once per row, cheap) |
| Loads | 16 adjacent columns per word: `block_read8` (512 bytes) or one 2D block read per 64 values, no barriers | `gemv`: the window block-read, stored to local memory, two sub-group barriers per row; `gemv_v`: per-lane vector loads, no barriers |
| Few rows | split-K (S = 4 at N = 5,120: 1,280 sub-groups); partials summed by the next kernel | one sub-group per 1-4 rows: N = 5,120 gives 1,280-2,560 sub-groups (a B70 has 2,048 threads) |

Per 27B shape (K x N), sub-groups on a B70 at today's rules: `attn_output` / `ssm_out` 6,144 x 5,120 and
`ffn_down` 17,408 x 5,120: `gemv` 2,560, `gemv_v` 1,280 (4 rows), IQ4_XS 2,560. Its S = 4 there was worth 2x at
that shape, where at S = 1 it had only 320. qkv + z 5,120 x 16,384 and gate / up 5,120 x 17,408: 4,096-4,352. So our
lane-per-block layout already gives the few-row matrices more sub-groups than its split-K did. Split-K would not be
bit-identical either (it was tried on the laptop before: 512-row matrices 10-15 % faster, no gain overall).

**What the laptop shows** (`ARC_GV_PROBE`, `--prof-gen`, Qwen3.5 4B Q4_K_XL over 128 tokens and the 27B over 32):
- The 4B's GEMVs (Q4_K / Q5_K / Q8_0 on `gemv`) are bound by memory. Without any decode (probe 1), `gemm_gate`
  takes 900 ms against 877. Gate / up stream at ~64 GB/s, this GPU's peak; `lm_head` (Q6_K, `gemv_v`) too.
- The 27B's `gemv` layers (IQ3_S and the K-quants: about a quarter of gate / up, a third of down) are close to
  bound by their decoding. Decoding alone from cache (probe 2) gives `gemm_gate` 1,226 ms against 1,273 and
  `gemm_down` 1,215 against 1,309: decoding costs nearly what streaming does. The laptop's FFN GEMVs still reach
  ~60-64 GB/s.
- A B70 has about 8x this GPU's bandwidth (590 against ~73 GB/s) but only ~4.6-5.8x its vector lanes x clock
  (4,096 lanes against 896, at equal or 2.8 / 2.2 GHz clocks: worked out, not measured). A decode about 1.1x as fast
  as the stream here then holds the GEMV to roughly 60-80 % of the card's bandwidth, around the ~62 % measured. So the gap to the other engine on
  the B-series is mostly the formats' decode cost, not the access pattern. Its int4 g64 costs a few operations a
  weight; IQ3_S costs a grid lookup per 4 weights plus signs and scales.
- `ARC_GEMV_DB=1` (`gemv` reads one window ahead, bit-identical) is neutral on the laptop; on a Pro B70 the 27B gains +1.4 % (31.9 -> 32.3 tok/s, issue #27), so it is the default for dense models on discrete cards since 2026-11-15 (`ARC_GEMV_DB=0`: the prefetch; MoE models keep the prefetch until measured). It helps only
  where loads, not the decode, are what waits; a B60 / B70 can tell (`decode_try.ps1` with `ARC_GEMV_DB=1` against
  the default prefetch).
- Next levers, by this reading: cheaper codebook decoding on Xe2 (more weights per lookup, fewer local-memory reads)
  and, where the GGUF allows, formats with a cheap decode for the hot matrices. Not measured yet: probe 2 for
  `gemv_v`'s types (IQ3_XXS, IQ4_XS), which carry most of the 27B's FFN bytes.

## 11. The H8 GEMMs with wider XMX tiles (QUEUE 33.4, 2026-11-11): `ARC_GEMM_XW=1`, `bench\xw_sweep.ps1`

**A Pro B60, 2026-11-12 (issue #4, package fffaf1a), 27B, tok/s at 512 / 4K / 16K tokens:** default 674.3 / 992.9 /
841.7; 32 x 64 585.2 / 944.6 / 717.3; 32 x 32 524.3 / 804.3 / 693.3; 16 x 64 505.5 / 750.5 / 780.4; 32 x 16 542.3 /
747.2 / 541.9 (all identical logits). The default (gemm.cl's XMX kernel with 2D block loads) won at every size, and
the wide tiles stayed off on discrete cards.

**The same B60, 2026-11-13 (package 2026.11.13.04):** default 691.1 / 1,066.5 / 978.9; 32 x 64 **716.8 / 1,291.7 /
1,169.5**; 32 x 32 739.5 / 1,267.5 / 1,147.6; 16 x 64 598.2 / 940.5 / 871.1; 32 x 16 636.9 / 955.9 / 884.1 (identical
logits). The kernels did not change between the runs (`gemm_xw.cl` and its 2D loads date from 2026-11-11). The
2026-11-12 run was on a slowed card: in that session the default's `--prof` passes fell from 486.6 to 421.3 tok/s and
the measured bandwidth was 316 GB/s (433 on 2026-11-13), and that run's default (992.9) sits below the card's other
runs of the day (1,068-1,081). So 32 x 64 is the default since 2026-11-13 wherever H8 is the default on a discrete
card; the 140T keeps gemm_xw8 32 x 16 (8-lane XMX, no 2D loads).

`gemm.cl`'s XMX kernel gives a sub-group 16 or 32 tokens x 16 columns: each 64-value chunk of a column group's
weights (1 KB) serves 16 / 32 tokens, and the activation rows are loaded again by every column group. `gemm_xw.cl`
gives it 32 tokens x 64 columns (16 DPAS accumulators, 128 registers): per chunk 2 KB of activations and 4 KB of
weights feed 32 DPAS, about 43 int8 operations per byte loaded against ~21. H8R only (one scale per column and per
token, a split's dot product one integer sum), so the epilogue is a single multiply and the results are gemm.cl's
bit for bit (checked at start).

| Tile (`_TM` x 16 `_NC`) | ocloc `bmg`, 256 registers | 128 registers | `ptl-h`, no register option |
|---|---|---|---|
| 32 x 64 (default) | no spills, 128 DPAS a superblock, 473 sends | 5.6 KB spilled | 192 registers, no spills |
| 32 x 32 | no spills | no spills | 128 |
| 16 x 64 | no spills | no spills | 128 |
| 16 x 32, 32 x 16 | no spills | no spills | 96 (10 threads per vector engine) |

**Measured on a Pro B70 (joshdev-de, issue #27, 2026-11-16, Linux, the 27B at 8,192 tokens, best of 3, WGX 4):**
32 x 64 2,726.6 / 2,718.5 tok/s (two runs), 32 x 96 (`ARC_GEMM_XW_NC=6`) 2,534.0, 32 x 32 (`_NC=2`) 2,511.4, 32 x 128
(`_NC=8`) 1,084.4, 64 x 64 (`_TM=64`) 588.6; also `ARC_GEMM_WGY=2` / `4` 2,356.1 / 2,630.0, `ARC_GEMM_RG=2` / `8` 2,698.1 /
2,703.8, chunks of 2,048 / 8,192 2,674.3 / 2,717.8. 32 x 64 stays the tile.

**Beyond 32 x 64 (2026-11-13, for a sweep; `bench\xw_sweep.ps1 -Model <gguf> -Wide`).** The 32 x 64 tile's
accumulators already take 128 of the 256 registers, so the next tile with more area (32 x 128 or 64 x 64) needs all
256 for its accumulators alone. ocloc `bmg-g21`, 256 registers, with `-DX2D`:

| Tile | `ARC_GEMM_XW_TM` / `_NC` | Spills | Loads per DPAS against 32 x 64 |
|---|---|---|---|
| 32 x 64 (default) | 32 / 4 | none | 1 |
| 32 x 96 | 32 / 6 | ~2 bytes | 0.83 |
| 16 x 128 | 16 / 8 | none | 1.25 |
| 64 x 32 | 64 / 2 | none | 1.25 |
| 32 x 128 | 32 / 8 | heavy (~660 scratch lines in the assembly) | 0.75 |
| 64 x 64 | 64 / 4 | heavy (~590) | 0.75 |

32 x 96 is the only wider tile that both fits and loads less per DPAS. The 27B's widths (1024, 5120, 17408) are not
multiples of 96, so with `_NC=6` a GEMM runs its first 96-column blocks with the 96-wide kernel and the rest (a
multiple of 64) with the 64-wide one, from a column offset (`g_base`, `xw_piece`). The others in the table are there so
the sweep reaches the widest tiles that build. Every shape passes the start-up check bit for bit, and with DPAS
emulated on the laptop the 4B's logits are identical to gemm.cl's at every shape; the speed needs a B60.

The 140T's `gemm_xw8` (8 lanes, ocloc `arl-h`, 256 registers) takes 64 tokens and 64 columns too: 16 x 64 does not
spill; 64 x 16 spills plainly but not with `XW_PACKA` + `XW_PACKW` (`bin\xw_peak.exe`'s packed variants); 32 x 64 and
64 x 32 spill. `xw_sweep.ps1 -Wide` adds 16 x 64, 64 x 16 and 32 x 64 to its 140T rows. `xw_peak` lists them all with
the packed forms (one minute: `bin\xw_peak.exe`).

**To measure (a B60):** `.\bench\gpu_sweep.ps1 -Model <27B gguf> -Phases PT`: the prompt at 512 / 4K / 16K tokens for the
default and four tile shapes, each shape's logits against the default's (identical expected), and a `--prof` of the
default and the fastest shape at 4K. Left after that: the weights double-buffered in registers, the W8 and MoE
expert layouts, and an 8-lane form for the Arc 140T.

## 12. The Arc 140T (Xe-LPG Plus): what its XMX is, and where the prompt GEMM loses (2026-11-11)

The 140T (Arrow Lake H, Core Ultra 9 285H) has an improved first-generation Xe GPU with XMX added, the Xe-HPG
(Alchemist) kind: per Xe-core 16 vector engines and 16 matrix engines of 1024 bits, 4,096 int8 or 2,048 f16
operations a clock (Intel's oneAPI GPU optimization guide). 8 cores at up to 2.35 GHz: ~77 int8 TOPS, the figure
Intel gives. Its DPAS takes 8-lane sub-groups (8 x 8 x 32 int8 per instruction, half of a Xe2 DPAS).

- **Where the time goes:** the 27B's prompt on the 140T preset (XMX + H8, 221-231 tok/s) is ~12 int8 TOPS, ~15 % of
  that peak. ocloc `arl-h` for `gemm_x8.cl` H8R: ~110 instructions and ~13 sends per DPAS (preset: 3,517 / 425 / 32
  DPAS; `X8W`: 100 and 11), against `gemm_xw.cl` on a B60 (`bmg`): ~60 instructions and 3.7 sends per DPAS of twice
  the work. The weights go in with one 4-byte read per lane per word (gemm.cl's 16-lane layout read by 8 lanes: 16
  reads per column half and 64 values), the activations with two 32-byte reads per row.
- **Built 2026-11-11 (QUEUE 33.4b, `ARC_GEMM_XW=1`, `gemm_xw8.cl`; 16 x 16 at 128 registers: 90 instructions and 6.3 sends per DPAS):** an 8-lane form of the wide tile for H8R: the weights of both column halves by
  `block_read8` (4 words of both halves a read: 4 reads instead of 32), each activation row by one `block_read2`, and
  more column halves per sub-group. The same values into the same registers: bit-identical. Checked with ocloc
  `arl-h` (spills, sends per DPAS) and on the laptop with DPAS emulated (`ARC_XMX_TRY=2`), its speed on a 140T.
- **f16 DPAS precision (open):** oneDNN says f16 work on GPUs older than Xe-HPC "may accumulate to f16". If the
  140T's f16 DPAS keeps fewer bits inside than f32, that would explain the chunked DeltaNet on XMX missing its
  1e-4 check there (its f16 operands are split into hi + lo halves) with a right layout; the 8-lane form passes on
  the laptop with DPAS emulated (4.45e-07). `f33_sweep` now prints the size of the difference.
- **Toward ~80 % of the XMX peak (2026-11-12, issue #5): `bin\xw_peak.exe`.** With 32 x 16 tiles the 27B's FFN
  GEMMs run at ~23 int8 TOPS (~30 % of the owner's measured 76.75), the whole 4K prompt ~16 TOPS. A 64-value step
  of a sub-group does 16 DPAS and 36 reads (32 activation rows one at a time, 4 weight reads), ~190 bytes per DPAS;
  a 140T Xe-core runs about one DPAS a clock. `xw_peak` times the GEMM alone at the FFN shapes against the peak it
  measures, for the default and variants of `gemm_xw8.cl` (the same bits required):

  | Variant (ocloc `arl-h`, 256 registers) | Spill | Loop instructions per DPAS | Register moves in the loop | Loads per DPAS |
  |---|---|---|---|---|
  | default 32 x 16 | 0 | 11.8 | 399 | ~2.6 |
  | `XW_PACKA` 32 x 16 (activations in the DPAS order) | 0 | 8.8 | 180 | ~1.6 |
  | `XW_PACKW` 32 x 16 (weights in the DPAS order) | 0 | 8.8 | 194 | ~2.5 |
  | both, 32 x 16 | 0 | 5.7 | 0 | ~1.6 |
  | both, 32 x 32 | 0 | 4.1 | 0 | ~1.0 |
  | both, 16 x 32 | 0 | 4.9 | 0 | ~1.6 |
  | plain 32 x 32 (the sweep's slower shape) | 0 | 9.5 | 649 | ~1.5 |

  (Loads: a `block_read8` of 8 lanes, 256 bytes, is two messages of 128.) Not used by the engine yet: the ones that
  win on a 140T go in with the H8 activation kernel and the weight decode writing the packed layouts. The bench also
  prints what the f16 DPAS keeps (products, the 16-term sum, the accumulator), to choose the DeltaNet fix: f32 adds
  of DPAS results from zero if only the accumulator rounds, int8 DPAS on 3-part values if the products do.
- **What the owner's `xw_peak` run showed (PascalSoftwares, 2026-11-13, issue #5).** The f16 DPAS is exact (the
  DeltaNet miss is not precision). The kernels' order, 4K tokens, share of the 76.76 TOPS peak: default 32 x 16 31 %,
  packAW 32 x 16 **33 %** (best), packAW 32 x 32 28 %, 16 x 32 28 %, the 16 x 64 / 64 x 16 / 32 x 64 / 64 x 32 ones
  10-20 %. So fewer instructions and loads per DPAS (4.1 and ~1.0 at 32 x 32) did **not** make it faster: the loop is
  not limited by instruction count.
- **A hypothesis that fits all of it: the first-level cache's read bandwidth.** If a Xe-core takes 64 bytes a clock
  from its L1 into the registers (an assumption, from the Xe-HPG generation's figures, not measured on a 140T), a DPAS
  (8 x 8 x 32, 4,096 operations) of a tile that loads `b` bytes per DPAS can run at most every `b / 64` clocks. Bytes
  per DPAS: 32 x 16 192 (cap 33 % of peak), 32 x 32 128 (50 %), 32 x 64 96 (67 %, spills), 64 x 64 64 (100 %, needs
  2x the registers). The measured 31-35 % at 32 x 16 is the cap. Larger tiles lose to something else (at 256 registers
  a 32 x 32 tile holds 128 of them as accumulators and 128 as operands: no room to load the next chunk while the DPAS
  run, and 4 threads an EU to hide the latency). Local memory would not lift the cap (it reads at the same rate); only
  a larger register tile would, and 256 registers hold at most about 32 x 40. Reaching 80 % would then need another
  operand path, not a better version of this loop.
- **`bin\xw_peak.exe --probe` (2026-11-14) tests that.** The packed loop of 32 x 16, 32 x 32, 16 x 32 and 16 x 16 on
  data that stays in the L1 (every sub-group reads the same 16 chunks), in three modes: the loads and the DPAS; the
  loads only (GB/s and **bytes a clock per Xe-core**); the DPAS only (% of peak with this register footprint). If the
  loads-only figure is ~64 B/clk and the loads+DPAS rows are near it, the cap is the L1 and 50 % is the most this
  loop family can give; if the loads reach far more than 64 B/clk, the limit is latency (software pipelining, the
  next step). Run on the laptop (DPAS emulated) it builds and runs; the numbers there mean nothing.
- **L1 column sharing (2026-11-17, opt-in): `ARC_GEMM_XW_WGX=2 / 4`, `ARC_GEMM_XW_LOCK=1` on 8 lanes.** The probe
  (2026-11-16) put the loop at 85 % of the peak at 32 x 32 with its data in L1, and the engine at ~33 %: the operands
  are not in L1 when the loop needs them. As in `gemm_xw.cl` (+3.7 % on a B70 with WGX 4), a work-group now holds 2
  or 4 column sub-groups side by side (`sx = local id / 8`, `NB = N / (16 * NC * WGX)`, `g0 = (cb * WGX + sx) * NC`):
  they read the same activation chunk, and the second and later reads should come from L1. `XW_LOCK` holds the
  work-group in step around each chunk (a split barrier: arrive before the loads, wait after the DPAS), so the
  shared lines are still there. With the activations' prefetch (`XW_PF & 2`, packed) each column sub-group prefetches
  only every WGX-th token group. Packed 32 x 32 (`ARC_GEMM_XW_NC=2`) is allowed with WGX > 1 only (alone it was
  slower: 28 % against 33 %); a width that is not a multiple of 32 runs at 32 x 16 then (`xw_nc_for`), so a packed
  input is never left to a GEMM `gemm_xw8` declines. Each sub-group computes what it did before, in the same order:
  bit-identical (the laptop with DPAS emulated: `xw_peak --emu` every variant with `--wgx 2`, `--wgx 4 --lock`,
  `--lock`; the 27B's logits the same SHA-256 in the emulated 140T preset with each combination, the start-time check
  passing).

  | ocloc `arl-h`, 256 registers | Spill | DPAS | Sends | Barriers |
  |---|---|---|---|---|
  | 32 x 16 plain, WGX 1 / 2 | 0 | 64 | 363 | 0 |
  | 32 x 16 plain, WGX 4 + lock | 0 | 64 | 375 | 8 |
  | packed 32 x 16, PF 1, WGX 1 / 2 | 0 | 64 | 303 | 0 |
  | packed 32 x 16, PF 3, WGX 4 + lock | 0 | 64 | 363 | 8 |
  | packed 32 x 32, PF 1, WGX 2 | 0 | 128 | 533 | 0 |
  | packed 32 x 32, PF 1, WGX 4 + lock | 0 | 128 | 545 | 8 |
  | packed 32 x 32, PF 3, WGX 2 + lock | 0 | 128 | 593 | 8 |

  (Per 4-chunk superblock of the loop; a barrier pair is one arrive and one wait.) Asked of the owner (issue #5):
  `bin\xw_peak.exe --wgx 2`, `--wgx 4`, each with `--lock`, and the 27B `--bench-pp 4096 --n 0` with
  `ARC_GEMM_XW_WGX=2 / 4` and with `ARC_GEMM_XW_NC=2 ARC_GEMM_XW_WGX=2`.

## 14. The GEMVs' rows per sub-group from the GPU's thread count (2026-11-16, joshdev-de, issue #27)

- **The problem:** the GEMVs chose their rows per sub-group by weight type, so a matrix's sub-groups filled a whole
  number of the GPU's rounds only by chance. A Pro B70 runs T = 2,048 sub-groups at once (256 EUs x 8 threads, from
  Level Zero: `zrt::hw_threads`). The 27B's 5,120-row matrices at 2 rows were 1.25 rounds, its 17,408-row gate / up
  at 4 rows 2.1: the last round mostly empty. In `gemv_bench` the codebook lookups cost only ~5 %, so the decode was
  not the main loss.
- **One token** (`gemv_rows_by_threads`, zero/gemm/strategies/gemv.h): T < N <= 4T rows take 4 rows a sub-group (one round), N > 4T one row (many rounds,
  so the part-filled last one costs little); N <= T and the output heads keep the rule by type. The B70's 27B: 32.3
  -> 35.2 tok/s.
- **2-8 tokens** (`gemv_mt_rows_by_threads`, the MTP verification passes): measured per matrix height with every height at
  one count, the best count is the one that fills the last round: `qkv` (10,240 rows) at 5 is exactly 2,048
  sub-groups, `q` (12,288) at 3 is 4,096, gate / up (17,408) at 3 is 2.83 rounds (2.1 at 4, 1.7 at 5). 6 rows or more
  were slower everywhere (registers); on the 1,024-row `k` / `v` 3-5 rows were much slower, so N <= T keeps its
  rule. Where 4 rows fit one round: 4 below 6 tokens, 3 from 6. MTP with 4 drafts 66.0 -> 70.6 tok/s.
- **Not kept:** K split inside the work-group (oneDNN's few-token Xe2 kernels: 16 rows a thread, K in 4-16 parts).
  Only the 5,120-row matrices gained (70.0 -> 62.8 us a launch at 3 tokens, 80.4 -> 74.0 at 5, none at 8), larger
  ones were 3-12 % slower, 4- and 8-way splits slower still: ~2 % of the GPU time, and a changed summation order.
- **To measure:** a B60 (T = 1,280: 5,120 rows at 4 rows, larger at 1; MTP `qkv` 4 rows, two full rounds there) and
  MoE models' attention and shared matrices (their expert GEMVs are untouched). `ARC_GEMV_WAVE=0` / `ARC_GEMV_WAVE_MT=0`
  for the A/B.

## 15. The Arc B390 (Xe3) on release 2026.11.18.06: the defaults are its best (gee456, issue #1, 2026-11-18)

The 27B IQ3_S 4K prompt, `--bench-pp 4096 --n 0`, one set of three runs for each line. The defaults (H8 on the
wide-tile XMX GEMM, 16 GB of decoded weights resident) gave 613-637 tok/s over four sets.

| Switch | Best of 3 | Against the default's set |
|---|---:|---|
| default | 634.5 / 633.6 / 622.7 / 636.5 | |
| `ARC_H8_GRF=128` | 638.2; 268.0 in another set | the same logits (hashes equal); no gain beyond noise |
| `ARC_GEMM_XW_2D=1` | 629.8 / 621.9 | its start-up check fails on this driver (1,834-9,445 values differ), so the plain form runs: the failsafe works |
| `ARC_GEMM_XW_PF=3`, `ARC_GEMM_XW_PFD=2` | 567.7 (with 2D) / 563.7 | -11 % |
| `ARC_GEMM_XW_WGX=4` | 595.7 / 613.2 | -4 % |
| all of them | 540.9 / 618.9 | slower |

Nothing changed: the B390 keeps the defaults. The 2D-block stores of `gemm_xw`'s output differ on Xe3's driver (the
loads are fine), so the check that turns them off on any GPU where they differ stays. `ARC_H8_GRF=128` gave the same
logits as 256, so it is safe there, but not faster. The 268 tok/s set was probably the GPU throttled by something else
running.

**The NPU on the B390 (issue #31, release 2026.11.18.06):** the 27B 4K prompt, the GPU alone 613-628 tok/s; with
`--npu on` at the default shares 193-197; with `ARC_NPU_SHARE` / `_DOWN` / `_QKV` at 0.12 / 0.08 / 0.08 289-299, 0.2 / 0.15 /
0.15 195-201, 0.4 / 0.35 / 0.35 310-330, 0.5 / 0.45 / 0.45 318-325 (the first run of each compiles the NPU graphs: 28-130).
The NPU turns H8 off (both convert the same weights), and H8 is what doubled this GPU's prompt: without it the GPU
runs the plain XMX path (258-268 tok/s), and no NPU share makes that up. The NPU stays off on the B390; since
2026-11-18 `--npu on` says so where H8 is the GPU's default.

**Release 2026.11.18.07 on the 140T and the A770 (2026-11-18):** an Arc 140T (PascalSoftwares, issue #5), the 27B 4K
prompt best of 3: the defaults (`WGX=2`, `H8_NORM`) 405.0 tok/s, `ARC_GEMM_XW_LOCK=1` 387.2, the old `WGX=1` without `H8_NORM` 370.0.
An Arc A770 (TheUniKian, issue #45), `ARC_H8_NORM` (on by default on discrete cards since .07) off / on, two rounds:
1,210.4 / 1,223.5 and 1,209.7 / 1,211.4 tok/s: no loss, it stays on.

**An Arc B580 against llama.cpp (d-dorok, issue #37, 2026-11-19; NixOS, compute runtime 26.18, inferzero 651efd8,
llama.cpp b1b770d SYCL and Vulkan, `llama-bench -p 4096 -n 64 -ub 1024 -fa 1`), pp4096 / tg64 tok/s:**

| Model | inferzero | llama.cpp SYCL | llama.cpp Vulkan |
|---|---|---|---|
| Qwen3.5 4B Q4_K_M | 7,915 / 92.6 | 1,520 / 95.4 | 2,411 / 79.7 |
| Qwen3.5 9B Q4_K_M | 5,455 / 56.2 | 864 / 61.1 | 1,703 / 53.0 |
| Qwen3.6 35B-A3B UD-IQ4_XS | 2,469 / 84.7 | 535 / 41.9 (`-ncmoe 18`) | 224 / 29.1 |
| Qwen3.8 27B IQ3_S (does not fit 12 GB) | 1,877 / 7.1 (`ARC_HOST_KEEP_GB=0.75`) | 213 / 11.4 (`-ngl 60`) | 486 / 5.3 (`-ngl 61`) |

The 27B's generation loses because its 0.49 GiB of weights in RAM cross PCIe 3.0 every token, where llama.cpp
runs its last layers on the CPU: QUEUE, "Cards too small for the whole model". The 4B / 9B generation is 3-8 %
behind SYCL's.

**An Arc Pro B65 32 GB (teodortomas, issue #47, Linux, release .08):** `ARC_BATCH=64` 21.29 -> 21.47 tok/s on the 27B (2.9 ->
1.4 us a launch, the same logits): on Linux a launch is cheap already, so batching stays an Alchemist-on-Windows default.
Generation is the GEMVs: `gemm_gate` / `gemm_up` / `gemm_down` 62 % of a step at ~45 % of its 599 GB/s, with 160 EUs
against the B70's 256 (which reads ~66 %): decoding IQ3_S likely limits it. Other models, 4K prompt / generation / MTP:
35B-A3B 3,512 / 82.0 / 99.8, 9B 5,226 / 49.2 / 79.0, 4B 7,774 / 81.2 / 115.5. Compute runtime 26.35 from Fedora's packages
aborted at start-up (command_stream_receiver.cpp line 1205), so the 2D-store check stays failed on 26.05.
`ARC_IQ3S_TILE=1` (v2, the loads ahead) on the same B65: 22.05 / 21.97 -> 20.65 / 20.72 tok/s, the same logits; the three
GEMVs 5-8 % slower each. With the B70's 35.24 -> 32.7 (v1), the planar layout loses on both discrete cards measured:
it stays an off-by-default test switch, and the B65's generation gap is not the codebook decode.

## 16. The kernel loops in the compiler's output (the L-audit's L2, 2026-11-21)

The full sweeps found every switch already at its best (the user: "the hidden costs must be in the kernel loop
then"). So the heaviest kernels were compiled offline for each GPU (`tools\kernel_isa.ps1 -Device ... -Loops`, ocloc 2026.1)
and the instructions of their inner loop counted. This needs no GPU. A loop is a branch back to an earlier label; its
body's counts follow. One `dpas.8x8` keeps the systolic array busy about 8 cycles. A thread issues one instruction at
a time, so when a loop has many more instructions than that per DPAS, issuing them is the limit, not the XMX.

| Kernel, GPU (build options as the engine's defaults) | Loop: instructions | DPAS / DP4a | Memory messages | Per DPAS |
|---|---|---|---|---|
| gemm_xw8, A770 (dg2-g10): the big tile, 32 x 32 through local memory, 4 x 4 sub-groups, EPI2 | 410 | 33 DPAS | 46 (37 local) | 12.4 |
| gemm_xw, B390 (ptl-h): 32 x 64, plain loads without -DX2D and without the prefetch (counted 2026-11-21 as the iGPU default; the engine builds it with -DX2D, next row) | 1,323 | 128 DPAS | 320 | 10.3 |
| gemm_xw, B390 (ptl-h): plain loads as the engine builds them (-DX2D, the weights prefetched 1 chunk ahead) | 574 | 128 DPAS | 96 | 4.5 |
| gemm_xw, B390 (ptl-h): 2D block loads, no prefetch | 317 | 128 DPAS | 20 | 2.5 |
| gemm_xw, B390 (ptl-h): 2D block loads, prefetch 1 chunk ahead | 505 | 128 DPAS | 36 | 3.9 |
| gemm_xw, 2D block loads with both parts prefetched 2 chunks ahead (the discrete default; ptl-h with `ARC_GEMM_XW_2D=1`) | 645 (ptl-h), 718 (bmg-g31), 821 (bmg-g21 64 x 32, PFD 1) | 128 DPAS | 52-80 | 5.0 / 5.6 / 6.4 |
| gemv, IQ3_S tiled, A770 (dg2-g10), 1 row a sub-group | 224 | 8 DP4a | 15 | - |
| gemv, the same, 2 rows (`ARC_GVROWS=2`) | 406 | 16 DP4a | 27 | - |
| gdn_recur, A770 (dg2-g10) | 676 | - | 12 | - |

What it shows:
- **Corrected 2026-11-23 (the oneDNN study):** the ~8 cycles a DPAS used below is too low for DG2. The A770's measured
  232 TOPS on 32 Xe-cores at ~2.0-2.4 GHz is ~0.74-0.88 DPAS (8 x 8 x 32) a clock a Xe-core, ~16-21 EU clocks each, so
  at 5.6 instructions a DPAS (since XW_PTR) issuing is no longer the limit. The limit is local-memory traffic: ours
  moves ~152 bytes a DPAS (oneDNN's kernel 93), and skipzx-lab's probe measured 77-99 B a clock a Xe-core of local reads,
  which caps the big tile near 70-83 % of peak before barriers and latency (#45). The plan: 256-B local messages
  (`ARC_GEMM_XW_UL`), the split-matrix DPAS (`dpasw`), 32 x 48 without spills, k32 stages in 4 buffers. Measured on skipzx-lab's A770 (2026-11-23): only `dpasw` gained (+3.6 % on the 27B 4K, now the default); the 256-B reads -9.6 %, k32 -4.3 %, every 32 x 48 form slower, the snake walk within the drift (+0.6 %; with dpasw +0.3 % in both pairs, gemm_down 343.8 -> 338.5 ms, qkv 128.8 -> 127.6: small, consistent): removed.
- **The A770's GEMM is bound by issuing its own loop.** 12.4 instructions a DPAS against ~8 cycles of XMX work caps
  it near 8 / 12.4 = 65 % of peak. That is what hansong80's `xw_peak --probe` measured with the data in cache
  (~65 %, issue #45). The 64 % of the prompt the GEMMs take, at 48 % of peak, is this ceiling plus memory stalls.
  - What fills the loop besides the 33 DPAS: 158 integer instructions, 79 moves, 57 syncs and 36 branches. Each
    global load recomputes its 64-bit address from the K index, about 20 scalar instructions (an `addc` carry chain
    through the accumulator, `shl` / `shr` / `or` to split it). The cooperative fills of local memory sit in SIMD
    branches (`goto` / `join`), one per piece.
  - The next form to build (opt-in, bit-identical: the same bytes in the same DPAS operands): pointers that advance
    by a constant each K step, with 32-bit offsets from a base set once before the loop; and the local-memory fill
    without branches. The target is the 16-lane 2D loop without its prefetch, 2.5 a DPAS; at ~6 the ceiling would pass 100 %.
  - Built the same day as `ARC_GEMM_XW_PTR=1` (gemm_xw8 `-DXW_PTR`, opt-in): **410 -> 184 instructions, 5.6 a DPAS**,
    9 moves instead of 79, 6 branches instead of 36, no spill; with 2 chunks a stage 989 -> 458. Bit for bit in
    xw_peak and the 27B's logits. Its speed on an A770: asked on #45 (xw_peak's "slm 32x32 4x4 e2" against "... e2 p").
- **The prefetch costs more instructions than the loads (recounted the same day with the engine's exact build
  options).** The B390's plain form as the engine builds it (with -DX2D) is 4.5 a DPAS, not the 10.3 first counted
  without -DX2D and without the prefetch, and its 2D form 2.5 without the prefetch but 3.9 with 1 chunk ahead and 5.0
  with both parts 2 ahead. The B-series 2D defaults are 5.6 (bmg-g31) and 6.4 (bmg-g21's 64 x 32): ~3 moves a DPAS
  and 37-69 branches inside the loop, against 105 moves and 1 branch without the prefetch. So the 2D form is not
  the B390's big win on instruction count alone (`ARC_GEMM_XW_2D=1`, asked on #1 and #74, decides), and the leaner
  loop to build is a prefetch whose addresses advance by a constant without tests in the loop (a 2D block
  prefetch is bounds-checked by the hardware), opt-in and bit-identical (a prefetch reads no value into the sums).
  - Built the same day as `ARC_GEMM_XW_PFL=1` (gemm_xw `-DXW_PFL`, opt-in): the B70 / B65 default 718 -> 503 (3.9 a
    DPAS, 1 branch), the B60's 64 x 32 821 -> 464 (3.6), the B390's plain form 574 -> 502; bit for bit emulated on
    the laptop. Its speed: asked on #57, #47 and #1.
- **gdn_recur's L1 prefetch is not in the A770's build.** `-DGDN_L1PF=2` (the discrete default) gives the same code
  as without it on dg2-g10, since the kernel's guard needs `cl_intel_subgroup_buffer_prefetch`. ocloc may define
  fewer extensions than the driver does, so the card's own list decides it (`clinfo --all`). If the A770's driver
  lacks it too, the prefetch has never run there and the B-series' DeltaNet gain cannot come to it this way.
- The IQ3_S GEMV spends 131 of 224 instructions a superblock on integer work decoding the codebook, against 8 DP4a.
  Two rows a sub-group nearly double the loop (406), which is why `ARC_GVROWS=2` gains little.

(The counts come from ocloc's own compiler, which can differ slightly from the one in a user's driver. The B60's
gdn_recur did not build for bmg-g21 offline: "backend compiler failed build", to look at.)

## 16b. Instructions a byte in the one-token GEMVs (the 99 % row's A2, the A770, 2026-12-07)

Generation reaches the card's bandwidth only if each GEMV issues its loop faster than the memory delivers the bytes.
Counted offline, without a GPU, for the A770 (dg2-g10, ocloc 26.24).

**Method.**
- The forms are the ones the laptop's plan picks (`ARC_GEMM_PLAN=1` on the 27B, Qwen4 precise and the 35B): Alchemist
  has the same one-token rules (no GEMV_DB / PF, no wave rows, IQ3T opt-in). The owners' plan lines on #125 confirm
  or correct them.
- Each form is compiled from `decode.cl` + `decode_moe.cl` with the engine's build options and
  `tools\kernel_isa.ps1 -Loops`; its hot loop is the longest loop.
- The bytes a loop pass reads: DP4a count x 64 weights x the block's bytes / 256 (half for `-DQ2F`, two passes).
- **The budget.** 512 EUs x ~2.4 GHz, a 16-lane instruction 2 cycles on the 8-wide EU: ~614 G instructions a second,
  so at the ~390 GB/s an A770 reaches, **~1.57 instructions a byte with perfect issue, ~1.1 at a realistic ~70 %**. A
  form above ~1.1 is issue-bound; below it, memory-bound if its loads are in flight early enough.

| Form (`-DQT`, rows a sub-group), the 27B / Qwen4 / 35B matrices | Hot loop | Bytes | Instructions a byte | With this section's change |
|---|---|---|---|---|
| gemv_v IQ1_M (29, 4): 27B gate | 1,058 | 448 | **2.36** | 1,060 (2.37) |
| gemv_v IQ2_S (22, 4 / 1): gate, up, down, z / k | 683 / 199 | 704 / 176 | 0.97 / 1.13 | 680 / 199 |
| gemv_v IQ2_XXS (16, 4) | 574 | 576 | 1.00 | 549 (0.95) |
| gemv_v IQ2_XS (17, 4) | 614 | 640 | 0.96 | 581 (0.91) |
| gemv IQ3_S (21, 4 / 2 / 1): qkv, gate, up / down, o / k, v | 798 / 411 / 225 | 896 / 448 / 224 | 0.89 / 0.92 / 1.00 | 762 / 400 / 219 (0.85 / 0.89 / 0.98) |
| gemv_v IQ3_XXS (18, 4 / 1) | 636 / 192 | 832 / 208 | 0.76 / 0.92 | 606 / 185 (0.73 / 0.89) |
| moe_gateup_q IQ3_S (21, 1): 35B experts | 474 | 448 | 1.06 | unchanged |
| gemv_v / moe IQ4_XS (23) | 370-747 | | 0.68-0.80 | unchanged |
| gemv Q2_K (10, 4 / 2) | 402 / 228 | 704 / 352 | 0.57 / 0.65 | unchanged |
| gemv Q4_K (12, 1-4), moe_down_q Q4_K | 161-994 | | 0.42-0.56 | unchanged |
| gemv Q5_K Q2F (13, 4): Qwen4 precise qkvz | 716 | 1,408 | 0.51, **36 spill messages** | unchanged |
| gemv_v / moe Q6_K (14) | 238-626 | | 0.28-0.36 | 234 / 618 |
| gemv Q8_0 (8, 1-4) | 101-310 | | 0.14-0.26 | unchanged |

What it shows:
- The codebook types (IQ1-IQ3) sit at or above the ~1.1 line: the 27B IQ3_S's GEMVs are issue-bound on an A770, and
  IQ1_M far over it. The K-quants and Q8_0 are well under it: their limit is memory, so their 99 % needs loads in
  flight, not fewer instructions.
- Where the IQ3_S loop goes (GROWS 4): mov 109, mul 107, send 87, and 80, shl 75, add 56, mach 51 (42 of them vector),
  sync 47. The `mach` come in pairs with `mul`: Xe-HPG and Xe-LPG have no 32 x 32 integer multiply, so each 32-bit
  product is two instructions. Two sources: `apply_signs4`'s spread multiply (`s4 * 0x204081`) and the scale x
  dot-sum products.
- **The change (bit-identical): those multiplies on 16-bit operands on 8-lane GPUs.** Every sign nibble is <= 15 and
  every scale and min at most 8 bits, so a 32 x 16 multiply (one instruction) gives the same product. IQ3_S GROWS 4
  798 -> 762 (-4.5 %), IQ3_XXS 636 -> 606, IQ2_XS 614 -> 581, IQ2_XXS 574 -> 549; the laptop (mtl) and the Arc 140T
  (arl-h) the same. Q2_K keeps its plain scale products (the casts cost it 3 instructions on dg2-g10). Not on Xe2 /
  Xe3 (`-DNO_SG8`): there the casts only added moves (bmg-g31 IQ3_S 849 -> 888), so their kernels are unchanged,
  instruction for instruction (bmg-g31, ptl-h). (Corrected 2026-12-07: this said Xe2 multiplies 32 x 32 natively;
  its IQ3_S loop still pairs 11 of 24 multiplies with `macl`, 16c.)
- Tried and dropped: a shift-add form of the spread multiply (the compiler folds it back into the multiply), reading
  IQ3_S's grid words instead of bytes (798 -> 835).
- Next: the Q5_K Q2F spill on 8-lane GPUs (its own branch), then IQ1_M's loop.

**Why 256 registers lose generation on an A770 (lact-lab, #125, 2026-12-10).** The 27B, A B C C B A:

| Setting | tok/s | Change |
|---|---|---|
| defaults (128 registers for the GEMVs) | 22.93 | |
| `ARC_GEMV_GRF=256` | 21.33 | -7.0 % |
| `ARC_GRF=all=256` | 21.79 | -5.0 % |

- The plain step is shorter than the profiled kernels' sum: by 10.5 ms a token at 128, by 6.0 at 256. Consecutive
  short kernels overlap on the GPU, and fewer of them do with 256 registers (half the threads a core).
- The switches between 128- and 256-register kernels cost only ~1 ms a token. So the loss comes mostly from less
  overlap, not from mixing the two register files.
- Prompt kernels can take 256 (+6 %); they are long enough for overlap not to matter.
- `ARC_GEMV_GRF` stays opt-in on Xe-HPG.

## 16c. Instructions a byte in the one-token GEMVs on a Pro B70 (the 99 % row's B70 tg step, 2026-12-07)

The same count as 16b, for bmg-g31 (ocloc 26.24), the forms as a B70 builds them for the 27B: `-DNO_SG8`, the dense
GEMV with its window read one ahead (`gemv -DGEMV_DB`), rows by the thread count (2,048: N <= 2,048 by type, 2,048 <
N <= 8,192 four rows, more one row). So the 27B's qkv, q, gate and up (10,240-17,408 rows) take 1 row a sub-group,
down, o, z and ssm_out (5,120) 4 rows, k and v (1,024) 1 row. IQ3_S tiling (`ARC_IQ3S_TILE`) is off by default.

**The budget.** 32 Xe-cores x 8 EUs = 256, one 16-lane instruction a clock each at ~2.8 GHz: ~717 G instructions a
second, so at the B70's measured 603 GB/s **~1.19 instructions a byte with perfect issue, ~0.83 at ~70 %**. (Sends and
syncs count as instructions; whether an Xe2 EU issues two instructions of different threads in one clock is not
counted here.)

| Form, rows a sub-group | Hot loop | Bytes | Instructions a byte | Sends (local) / syncs / moves |
|---|---|---|---|---|
| **gemv IQ3_S**, 1 (qkv, q, gate, up) / 4 (down, o, z) | 250 / 900 | 224 / 896 | **1.12 / 1.00** | 23 (17) / 13 / 67; 86 (68) / 56 / 201 |
| gemv IQ3_S tiled (`ARC_IQ3S_TILE=1`), 1 / 4 | 214 / 747 | 224 / 896 | 0.96 / 0.83 | 14 (8) / 0 / 43; 50 (32) / 9 / 141 |
| gemv_v IQ3_S (`ARC_GV_IQ3S=1`), 1 / 4 | 197 / 680 | 224 / 896 | 0.88 / 0.76 | 15 (8) / 0 / 21; 54 (32) / 5 / 46 |
| **gemv_v IQ3_XXS**, 1 / 4 | 185 / 632 | 208 / 832 | **0.89 / 0.76** | 17 (12) / 0 / 33; 62 (48) / 5 / 94 |
| gemv_v IQ2_XXS, 1 / 4 | 174 / 592 | 144 / 576 | 1.21 / 1.03 | |
| gemv_v IQ2_XS, 1 / 4 | 179 / 612 | 160 / 640 | 1.12 / 0.96 | |
| gemv_v IQ2_S, 1 / 4 | 173 / 584 | 176 / 704 | 0.98 / 0.83 | |
| gemv_v IQ1_M, 1 / 4 | 304 / 1,093 | 112 / 448 | **2.71 / 2.44** | |
| gemv_v IQ4_XS, 1 / 4 | 195 / 690 | 272 / 1,088 | 0.72 / 0.63 | |
| gemv Q4_K, 1 / 4 | 184 / 568 | 288 / 1,152 | 0.64 / 0.49 | |
| gemv Q2_K, 1 / 4 | 167 / 508 | 176 / 704 | 0.95 / 0.72 | |
| gemv Q8_0, 1 / 4 | 125 / 400 | 544 / 2,176 | 0.23 / 0.18 | |

What it shows:
- **The default IQ3_S GEMV is at the B70's issue ceiling at 1 row:** 1.12 instructions a byte against ~1.19 with
  perfect issue, so it cannot reach 603 GB/s by streaming alone; at a realistic issue rate it is bound near 70-75 %.
  That fits the FFN GEMVs' measured ~76 % (QUEUE's G6 row, 2026-11-19). IQ3_XXS at 1 row (0.89) and the IQ2 types
  (0.98-1.21) are close behind; IQ1_M is far over. The K-quants and Q8_0 have room: there the reads decide.
- The step 2 change (16b) does not apply here: the B-series builds the same code. Its loop still pairs 11 of 24
  multiplies with `macl` (`apply_signs4`'s `s4 * 0x204081` among them), but taking the masks from a sub-group shuffle
  instead saved only 3 instructions (250 -> 247; 900 -> 891), not worth a form.
- **Where `gemv` loses to `gemv_v`:** 67 moves against 21 at 1 row, mostly bytes widened to dwords and packed back
  after the window's round trip through local memory, plus the two barriers a row. `gemv_v` and the tiled form avoid
  the round trip (-21 % / -14 % instructions) but read differently: `gemv_v` each lane its own blocks, the tiled form
  4 smaller block reads a row. Both lost on B-series cards before: `ARC_GV_IQ3S=1` a B60 23.0 -> 16.3 tok/s
  (2026-11-14, before the rows by thread count); `ARC_IQ3S_TILE=1` a B70 35.24 -> 32.7 (v1, 2026-11-18) and a B65
  -6 % (v2). Neither has been measured on a B70 since the rows by thread count, `GEMV_DB` and the v2 loads.
- So on the B70 the IQ3_S GEMV needs both fewer instructions and `gemv`'s wide block reads. The next form to build
  (bit-identical): `gemv`'s block reads kept in registers (`GEMV_DB` holds them already) and handed to the lanes with
  sub-group shuffles instead of the local-memory window, so no barriers and no byte round trip. Before building it:
  `ARC_IQ3S_TILE=1` and `ARC_GV_IQ3S=1` on a B70 on today's release, against the default, show whether the
  instruction count or the access pattern binds there now.
- The rest of the B70's step (G6's 5.7 of 9.6 ms to the target): the 5,120-row matrices run 1,280 sub-groups (4 rows)
  on 2,048 threads, 5 of 8 threads an EU, at ~53 % of the bandwidth; their forms are the 4-row column above.

**The shuffle form, counted (2026-12-07): rejected.** Built as above (the window's 4 block reads kept in registers,
each lane's bytes taken with `sub_group_shuffle` at its own index), bmg-g31's loop grew 250 -> 348 at 1 row and
900 -> 1,270 at 4: a shuffle whose index differs per lane compiles into a loop with branches on Xe2 (56 / 206 of them).

**What does pay: the same window read as words (`ARC_GV_WORDS=1`, opt-in, 2026-12-07).** decode32's IQ3_S branch
takes the superblock from the local window as 32-bit words (qs words 2 ib and 2 ib + 1, signs word 18 + ib, qh word
16 + ib / 4, scales word 26, d the low half of word 27) instead of byte by byte: the same bytes, so the same values,
bit for bit. `gemv`'s block reads and window stay as they are. Hot loop, ocloc 26.24, spills 0 in every row:

| Form | bmg-g31 / g21 | ptl-h | dg2-g10 | mtl |
|---|---|---|---|---|
| gemv, 1 row | 250 -> **224** (1.00 a byte) | 246 -> **224** | 228 -> 244 | 228 -> 244 |
| gemv, 4 rows | 900 -> **790** (0.88 a byte) | 883 -> **782** | 808 -> 880 | 806 -> 880 |
| gemv -DGU2 (gate + up), 2 rows | 468 -> **413** | 463 -> **408** | 466 -> 498 | 466 -> 498 |
| gemv_v (`ARC_GV_IQ3S=1`) / gemv_mt_v (several tokens) | unchanged: their own IQ3_S read | unchanged | unchanged | unchanged |

The moves fall 67 -> 31 at 1 row on bmg-g31: the bytes are no longer widened one by one after the window. On the
8-lane GPUs the word extracts cost more than they save, so the switch applies only where the sub-group has 16 lanes
(Battlemage, Lunar Lake, Panther Lake; `zero/gemm/strategies/gemv.h` `gv_words_def`). It is a step toward the
budget, not past it: 1.00 instructions a byte at 1 row is still over ~0.83. Whether it pays on a card (the loop is
also bound by the window's barriers and reads) is for a B70 / B60 / B390 to measure: `bench\gemv_probe.ps1`'s
`words` row, or `bench\gemv_bench` with `GB_CMP` on one tensor:

```
$env:GB_TYPE = "21"; $env:GB_CMP = "gemv:-DNO_SG8 -DGROWS=1 -DGEMV_DB"
bin\gemv_bench.exe <27B.gguf> "blk.%d.ffn_up.weight" "-DNO_SG8 -DGROWS=1 -DGEMV_DB -DGV_WORDS" gemv 16 20
```

**The sign masks without the second multiply (every GPU, 2026-12-07).** `apply_signs4` (the codebook types' signs)
made its 0xFF byte masks as `b * 0xFF`; it now makes them as `(b << 8) - b`, the same value modulo 2^32, so the same
code's results. Hot loops, ocloc 26.24, spills 0 in every form; every other one-token form the same code:

| Form, rows a sub-group | bmg-g31 | ptl-h | dg2-g10 | mtl |
|---|---|---|---|---|
| gemv IQ3_S, 1 / 4 | 235 / 849 -> 227 / 810 | 235 / 850 -> 228 / 816 | 219 / 762 -> 208 / 752 | 220 / 757 -> 210 / 745 |
| gemv IQ3_S `-DGV_WORDS`, 1 / 4 | 224 / 790 -> 214 / 750 | | | |
| gemv_v IQ3_XXS, 1 / 4 | 185 / 632 -> 178 / 602 | 187 / 630 -> 179 / 600 | 185 / 606 -> 179 / 586 | 186 / 606 -> 179 / 585 |
| gemv_v IQ2_XXS, 4 | 592 -> 559 | 594 -> 558 | 549 -> 520 | 546 -> 521 |
| gemv_v IQ2_XS, 4 | 612 -> 578 | 612 -> 578 | 581 -> 547 | 574 -> 549 |
| gemv_v IQ2_S, 1 / 4 | 173 / 584 -> 165 / 553 | 173 / 584 -> 165 / 553 | 199 / 680 -> 194 / 650 | 200 / 676 -> 194 / 649 |
| moe_gateup_q IQ3_S | 344 -> 326 | 343 -> 326 | 474 -> 468 | 477 -> 468 |

(The gemv IQ3_S rows here are the laptop's plan forms, without `-DGEMV_DB`, so they differ from the table above.)
On the B70's 27B that is IQ3_XXS gemv_v at 1 row 0.89 -> 0.86 instructions a byte, and with `ARC_GV_WORDS=1` IQ3_S
gemv 1.00 -> 0.96 at 1 row, 0.88 -> 0.84 at 4. Writing the first multiply as shifts (bit k of s4 to bit 8k) cost
30-40 instructions more: it stays.

**The sign masks from a table (`ARC_GV_SGNMASK=1`, opt-in, every GPU, 2026-12-07).** `gemv_v` / `gemv_mt_v` had a
form, `-DSGN_MASKS`, since 2026-10-16 that no plan took: each sign byte's two 0xFF masks staged once a work-group in
local memory beside the codebook (128 entries for the types with a sign table, 256 for IQ3_S / IQ2_S, two words
each: 1-2 KB more a work-group), so a 32-block's signs cost one 8-byte local read per 8 weights in place of the
sign-table byte read and the multiplies. The same masks, so bit-identical. Hot loops, ocloc 26.24, spills 0:

| Form, rows a sub-group | bmg-g31 | ptl-h | dg2-g10 | mtl |
|---|---|---|---|---|
| gemv_v IQ3_XXS, 1 / 4 | 178 / 602 -> **134 / 424** | 179 / 600 -> 139 / 427 | 179 / 586 -> **146 / 426** | 179 / 585 -> 146 / 441 |
| gemv_v IQ3_S, 1 / 4 (`ARC_GV_IQ3S=1`) | 189 / 651 -> **170 / 559** | 190 / 651 -> 170 / 559 | 221 / 774 -> 179 / 572 | 222 / 767 -> 180 / 581 |
| gemv_v IQ2_XXS, 1 / 4 | 166 / 559 -> 124 / 379 | 168 / 558 -> 124 / 379 | 163 / 520 -> 128 / 376 | 164 / 521 -> 127 / 381 |
| gemv_v IQ2_XS, 4 | 578 -> 398 | 578 -> 398 | 547 -> 397 | 549 -> 404 |
| gemv_v IQ2_S, 1 / 4 | 165 / 553 -> 139 / 452 | 165 / 553 -> 140 / 454 | 194 / 650 -> 147 / 473 | 194 / 649 -> 145 / 474 |
| gemv_mt_v IQ3_XXS, 1 / 2 | 188 / 400 -> 143 / 310 | 186 / 401 -> 141 / 311 | 175 / 380 -> 144 / 310 | 183 / 387 -> 140 / 314 |
| gemv_mt_v IQ3_S, 1 | 196 -> 177 | 197 -> 174 | 222 -> 171 | 221 -> 177 |
| gemv_v IQ3_XXS `-DQ2F`, 4 | 671 -> 500 | 671 -> 498 | 661 -> 507 | 669 -> 526 |

On the B70's 27B: the IQ3_XXS gates 0.86 -> **0.64 instructions a byte** at 1 row, under the ~0.83 budget, and IQ3_S
through `gemv_v` (`ARC_GV_IQ3S=1`) 0.73 -> 0.62 at 4 rows, 0.84 -> 0.76 at 1: below `ARC_GV_WORDS`' 0.96 / 0.84. If
the B70 is bound by issue, `ARC_GV_SGNMASK=1 ARC_GV_IQ3S=1` is the form to measure; `gemv_v` lost to `gemv` on
B-series cards before (the reads), which the calibration on #122 and `bench\gemv_probe.ps1`'s `masks_v` row show.
On the A770 the IQ3_XXS gemv_v at 4 rows drops 27 %.

**The same masks in `gemv`, the window path (2026-12-07, under the same switch).** Plain IQ3_S's default form,
`gemv` with its local window, decodes through decode32, whose IQ3_S branches now take the masks from a 256 x 2
table (`IQ3S_SIGNS`, staged as `MASK3_STAGE` beside the codebook: 2 KB more a work-group) when the build has
`-DSGN_MASKS`. Tiled IQ3_S (`ARC_IQ3S_TILE`) keeps its multiplies. Hot loops, ocloc 26.24, spills 0:

| Form, rows a sub-group | bmg-g31 | ptl-h | dg2-g10 | mtl |
|---|---|---|---|---|
| gemv IQ3_S `-DGEMV_DB` (the B-series' form), 1 / 4 | 240 / 860 -> **207 / 725** | 238 / 856 -> 202 / 704 | 220 / 788 -> 196 / 669 | 217 / 784 -> 195 / 673 |
| the same with `-DGV_WORDS`, 1 / 4 | 214 / 750 -> 198 / 689 | 213 / 750 -> 198 / 683 | | |
| gemv IQ3_S (the iGPUs' / A770's form), 1 / 2 / 4 | 227 / 423 / 810 -> 189 / 344 / 676 | 228 / 425 / 816 -> 188 / 353 / 673 | 208 / 385 / 752 -> 188 / 339 / 639 | 210 / 385 / 745 -> 187 / 337 / 645 |
| gemv IQ3_S `-DGEMV_DB -DGU2`, 2 | 448 -> 383 | 447 -> 372 | 448 -> 390 | 448 -> 395 |

(ptl-h and mtl from the prototype, within a few instructions of the branch's code.) On the B70 that is the default
IQ3_S GEMV at 1.07 -> 0.92 instructions a byte at 1 row and 0.96 -> 0.81 at 4 rows (0.88 / 0.77 with `ARC_GV_WORDS=1`
as well), so `ARC_GV_SGNMASK=1` alone now moves every IQ3 matrix of the 27B: the gates (IQ3_XXS, `gemv_v`) and up /
down / qkv (IQ3_S, `gemv`).

## 17. H8 in two passes for exact work (`ARC_H8_Q2=1`, 2026-11-21)

H8's int8 rounding of the rotated activations doubles the KL against f32 on every GPU where it runs (the laptop's 27B,
480 tokens: 0.00056 plain, 0.00112 H8). `ARC_H8_Q2=1` quantizes what that rounding left out into a second int8 plane
with its own per-token scale, and runs each H8 GEMM a second time on it, adding the result. KL 0.00061, top token
474 / 480, the plain path's level. For exact work only: about twice the H8 GEMMs' time (the laptop's 4K prompt
115-120 -> 62.5 tok/s, where the GEMMs are DP4a and most of the prompt), and a second activation buffer. Step 2, one
kernel reading both planes against the same weights, waits on its speed on XMX cards (the 140V, the B390).

## 18. The B60's die: its own prompt tile and GEMV rule (2026-11-21, skipzx-lab #57, MaineTim #19)

Two Pro B60s ran the full sweep on the 27B IQ3_S. The B70's defaults were not the B60's best. The B60's die,
BMG-G21, also makes the B580 and the B50; the engine tells it apart by its PCI device ID, 0xE200-0xE21F (`xe2_g21`,
`zero/gemm/switches.h`; `zrt::bmg_g21`). Not by its core count: a Pro B65 has the B60's 160 EUs on the B70's die
(BMG-G31, 0xE222), and keeps the B70's defaults until it is measured.

- **The prompt GEMM, 64 x 32 tiles, 8 column sub-groups a work-group, the 2D prefetch 1 chunk ahead:** phase X
  (skipzx-lab, Linux, ec99a4a) timed 336 forms of `gemm_xw` alone, then the best six in the model. This one was
  the fastest at every context: 512 / 4K / 32K tokens 1,109.9 / 1,872.5 / 1,619.3 -> 1,171.8 / 1,954.2 / 1,680.0
  tok/s (+5.6 / +4.4 / +3.7 %), the logits the same at each, the two default runs 0.0 % apart. As every form, it is
  checked bit for bit at start; where C's 2D form differs on a driver, the start check rounds the product first
  or takes the plain form, as before.
- **Generation, the one-token GEMVs' rows by type again:** `ARC_GEMV_WAVE` picks rows from the thread count, which
  took a B70 from 32.3 to 35.2 tok/s. On a B60 it costs: `ARC_GEMV_WAVE=0` was +3.5 % (skipzx-lab, 23.29 -> 24.10
  tok/s) and +2.4 % (MaineTim, Windows, 23.36 -> 23.91), the logits the same. Its 2-8-token part, for MTP
  verification, stays on: it was not measured apart.
- **Not changed:** 4 drafts instead of 3 (+2.4 % on one B60, +0.5 % on the other), `ARC_GVROWS=4` (+2.7 %, below
  `WAVE=0`).

Each switch set by hand still wins: `ARC_GEMM_XW_TM=32 ARC_GEMM_XW_NC=4 ARC_GEMM_XW_WGX=4 ARC_GEMM_XW_PF=3
ARC_GEMM_XW_PFD=2 ARC_GEMV_WAVE=1` is the B70's form on a B60.

## 20. A Pro B60 on release 2026.12.02.03: Inkling 2 Mini and `ARC_REPLAY` (a Reddit user, 2026-12-03)

A Pro B60 (24 GB) on Windows 11, driver 32.0.101.8976, with an i5-13500T, 64 GB RAM and the display on the iGPU, so
nothing else ran on the B60. Command: `runz <model> --bench-pp N --n 128`. The 4K runs were each repeated in a
separate process and agreed within ~1 %.

**Inkling 2 Mini (unsloth UD-IQ4_XS):**

| Prompt | Prompt tok/s | Generation tok/s | GPU buffers |
|---|---|---|---|
| 4,096 | 661-693 | 35.3 | 17.89 GiB |
| 4,096, `ARC_REPLAY=1` | 686-691 | 35.3 | |
| 32,768 | 279-281 | 30.2 | 19.01 GiB |
| 32,768, `ARC_REPLAY=1` | 280-285 | 30.3 | |

At 4K, a generation step takes 28.3 ms (median) and reads 3,430 MB of weights, which is 121 GB/s, or 27 % of the
452 GB/s the card measured. The host line reads `routing reads 13030 ms (waiting for the GPU)`: that total is
almost all the 4K prompt, since 128 tokens at 35.3 tok/s take ~3.6 s, and with every expert in VRAM `ARC_XALL`
skips the routing read in generation (corrected 2026-12-03, [design-step-waits.md](design-step-waits.md)).

The B70 generates at 39.4 tok/s with the four Inkling switches (#122). Its bandwidth is 1.3 times the B60's, but its
generation speed is only 1.1 times as high, and both cards stay far below their bandwidth. So Inkling's generation
is not bound by memory. A launch costs ~2.5 us of host time, overlapped with the GPU, so the step's time is mostly
in slow kernels (the decode attention, `ink_mix`, the small GEMVs), the work of [plan](plan-2026-11-30.md) item 7.

**Replay, removed on 2026-12-05 (the user: "can you do housekeeping by deleting these slow replay").** Replay
(`ARC_REPLAY`, `zero/replay.h`) recorded a generated token's step into mutable command lists once and ran them again
each token, updating the kernels' changed arguments, instead of appending every kernel to the immediate list. It was
bit for bit against the immediate list and, from 2026-12-05, kept a list per segment shape so that nothing fell back.
`bench/replay_probe.cpp` had measured a 49 % launch saving in isolation. In the engine it never showed as speed:

| Card, model, release (issue) | Replay on, tok/s | The immediate list, tok/s |
|---|---|---|
| Pro B60, Inkling 2 Mini UD-IQ4_XS, 2026.12.02.03 | 35.32 | 35.37 |
| Pro B60, Qwen3.6-35B-A3B Q4_K_M, 2026.12.02.03 | 94.16 | 95.71 |
| Pro B60, Qwen3.8-27B Q4_0, 2026.12.02.03 | 23.44 | 23.65 |
| Pro B60, Qwen4 Q4_K_M, 2026.12.05.01 (#121) | 44.66 / 45.18 | 46.97 / 46.40 (+3.5 %) |
| Pro B60, Qwen4 IQ4_XS, 2026.12.05.01 (#131) | 44.83 / 44.80 | 45.11 / 45.09 (+0.6 %) |
| Pro B50, Qwen4, 2026.12.05.01 (#124) | 28.12 / 28.58 | 30.14 / 29.86 (+5 %) |

A 35B on an older release was 12 % slower with it. The launches replay saved were already overlapped with the GPU's
work, while each replayed step paid for its argument updates (about 150 host calls a step on the B50's Qwen4).

Its history in short:
- It was on by default on the B-series from 2026-12-03, and off for Qwen4 / Flash Next from 2026.12.05.02.
- On every GPU it was off by default from 2026.12.05.03 ("just use immediate list if it faster").
- With expert-cache misses (a MoE model whose experts are streamed) replayed steps gave wrong output on
  2026.12.05.01 and .05.02. 2026.12.05.03 kept replay off for such steps; the cause was never found.
- It was then removed.

`ARC_REPLAY` now prints one line that it is ignored. `bench/replay_probe.cpp` stays as a standalone probe, so a card
can still be measured; replay would come back only where a card measures it faster than the immediate list. Two fixes
made for it stay, since they apply to every run: the bounce buffer of reads and writes is freed without counting as
a kernel argument's free, and a lock guards it when two threads use one GPU. `ARC_LAUNCH_STATS` now prints the host's
time from a wait's end to the GPU's next kernel (`ARC_REPLAY_PROBE`'s measurement before). Alchemist's batched lists
(`ARC_BATCH`, a separate mechanism) stay on by default there: +70 % generation (an A770's 27B 12.67 -> 21.58 tok/s,
#45; an A750's 4B 46.0 -> 66.3, #72).

**This release against 2026.11.25.01 (4K prompt, the same card):**

| Model | Prompt / generation, 11.25.01 | Prompt / generation, 12.02.03 |
|---|---|---|
| Qwen3.8-27B Q4_0 | 1,794 / 20.7 | 1,855 / 23.6 (+3 % / +14 %) |
| Qwen3.6-35B-A3B Q4_K_M | 3,081 / 95.0 | 3,130 / 95.7 |

## 19. Switches for tests, debugging and tuning (not user options)

These are read by the engine but are not in the options catalog (`scripts/options.tsv`, [options.md](options.md)).
Each is off or at its default unless set. The audit of 2026-11-23 found them documented only in before-after, or
nowhere.

A new opt-in that puts another kernel in a kernel's place gets a profile row of its own name and a start-up line
saying it is on (2026-11-23: `ARC_GDN_SPLIT`'s kernel was profiled as `gdn_recur` and said nothing at start-up, so a
user's log could not show whether it ran).

| Switch | What it does |
|---|---|
| `ARC_COPY_DRAFT=1` | copy drafting without `--copy-draft`: drafts copied from an earlier place in the context where the last tokens appear (`zero/engine_drafters.h`) |
| `ARC_COPY_NGRAM=n` / `ARC_COPY_MIN=m` | copy drafting's match length: the last n tokens (default 8) down to m (default 4) |
| `ARC_QSA_ALWAYS=1` | QSA's sparse attention even where every row sees all its blocks (a test of the sparse path) |
| `ARC_DBG_PLE=file` | Flash Next: the last row's key, value, streams and gated values written to a file, to compare with `tools/ref_forward REF_DBG_PLE` |
| `ARC_WDDM_BUDGET_TEST=A,B` | a test, an integrated GPU on Windows: the budget taken as A GiB before the expert cache is allocated and as B once it is filled, so the cache's give-back runs with RAM to spare |
| `ARC_TEST_DRIVER=x.y.z.w` | the driver-version warning checked as if the driver were that one (a test of the warning) |
| `ARC_HW_THREADS=N` | a developer-only setting on any GPU: `zrt::hw_threads()` reports N GPU threads (EUs x threads per EU), e.g. 1,024 for an A380 on an A750, to the defaults and launch grids that depend on it. It changes no EU, clock, memory or work the GPU runs, so its times are not another card's. Unset, or not a positive integer (a warning line): the GPU's own count. One line says the override |
| `ARC_DS_LM=n` | DeepSeek-V4.1: the layer-major segment's length (0: the default) |
| `ARC_HCF_NB=1/2/4` | Flash Next's f32 HC GEMM: output columns a work-item; bit-identical at any value |
| `ARC_XSPLIT_TAB=0/1/2` | MoE: the split-layer expert table's host wait (1, the default on every GPU since 2026-11-21; 2 only that wait; 0 as before) |
| `ARC_XLIST_SYNC=1` | MoE: the expert hit / miss lists, and the split layer's expert table (since 2026-12-03), written with a blocking write (a test) |
| `ARC_XCPU_KCOPY=1` | `ARC_XCPU`: the CPU's expert rows copied into the GPU's sum by a kernel reading host memory, not an appended copy (no cut a miss; opt-in until a B60 / B70 hashes it bit for bit against `=0`) |
| `ARC_GEMV_DEEP=2..16` | the one-token GEMV with D read windows in flight, in place of `ARC_GEMV_DB` / `_PF`; bit-identical |
| `ARC_GV_DEEP=2..16` | `gemv_v` of IQ3_XXS (a 27B's gate) reads D blocks ahead in a ring of registers; bit-identical |
| `ARC_GEMV_WIDE=1/2` | the one-token `gemv` of plain IQ3_S reads a row's two steps in three wide block reads, every row's at once (2: the next two steps' too), in place of `ARC_GEMV_DB` / `_PF`; bit-identical |
| `ARC_GV_SGNPOP=1` | the GEMVs' sign table computed, not read (IQ2_XXS / IQ2_XS / IQ3_XXS); bit-identical. On for Alchemist's dense models under Linux since 2026-12-25, with `ARC_GEMV_ROWS=2` (`gemv`'s rows a sub-group, one token): an A770's 27B 24.7 -> 25.3 tok/s; `=0` turns either off |
| `ARC_GV_WORDS=1` | plain IQ3_S's one-token `gemv` decodes its superblock from the window as 32-bit words, not bytes (16-lane GPUs only: B-series, Lunar / Panther Lake; 16c); bit-identical |
| `ARC_GV_SGNMASK=1` | `gemv_v` / `gemv_mt_v` of IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S, and `gemv` of plain IQ3_S, take their sign masks from a local table, not multiplies (every GPU; 10-35 % shorter loops, 16c); bit-identical |
| `ARC_MT_STACK=1` / `=0` | a 2-8 row pass's stacked rows (router with the shared gate / up, qkv / z / gates) in one `gemv_mt` launch; on by default on Alchemist (two A770s: +2.3-5.5 % with MTP on the 35B MoE models, #228) and the B-series since 2026-12-22 (two Pro B70s +2.6 % / +1 % with MTP on Qwen4, #122); bit-identical |
| `ARC_GDN_SPEC_FUSE=1` / `=0` | a verification pass's GDN gates fused, its conv history saved in the update (no copies back, fewer launches); on by default on Alchemist and the 140T since 2026-12-20 (A770s: generation with MTP +15-31 %, #223; a 140T +6.3 %, #127); bit-identical |
| `ARC_HC_UPN=0` / `ARC_HC_RINV=0` | Qwen4 / Flash Next's one-token mixers: turn off one of the two forms on by default since 2026-12-07 (every stream's row loaded before the reductions; the next mixer's 1 / rms computed in the combine). Bit-identical either way; measured together with a third form, removed since, faster on the laptop's Xe-LPG (+3.6 % tokens a second), a B580 (the mixers' time -23 %, #123) and a B390 (14.7 -> 20.3 tok/s, #126) |
| `ARC_HC_UP_RT=1` / `=2` | Qwen4 / Flash Next's verification passes (2-8 rows, MTP / DFlash2): hc_up1 in one token's forms, `=1` every stream's dots before the reductions (`-DHC_UPN`), `=2` also the shape as build constants (`-DHC_SHAPE`); bit for bit. Opt-in on every GPU kind (2026-12-18): the laptop's Core Ultra 5 125H 18-20 % slower in hc_up1 (its forms spill at 128 registers and run at 256), the B-series to measure | 0 (`gemm::GpuDefaults::hc_up_rt`) |
| `ARC_HC_FLAT=1` / `=0` | Qwen4 / Flash Next's one-token mixers (`hc_down1`, and `hc_up1` for one row) built with the model's shape as constants: every loop unrolled, each step's reads together; bit-identical. On by default with `ARC_HC_CFUSE`; `=0` turns it off and the fused combine with it, which needs it (since 2026-12-21; before, `=0` did nothing while `ARC_HC_CFUSE` was on, #128) |
| `ARC_HC_DOWN_WAVE=0` / `=1` | Qwen4 / Flash Next's one-token `hc_down1` without its last work-group a slice: the group's 16 rows (Qwen4: the 4 inject rows and padding) go one each to the first sub-group of the other 16 groups, 2,048 sub-groups a launch instead of 2,176, a Pro B70's 2,048 hardware threads; bit-identical. On by default on the B-series above 1,280 hardware threads since 2026-12-13 (a B70 +1.1 %, #122); opt-in elsewhere. Needs `ARC_HC_FLAT` / `ARC_HC_CFUSE` (the default) |
| `ARC_HC_DOWN_AHEAD=1` / `0` | Qwen4 / Flash Next's `hc_down1` (one token and a verification pass's rows, the fixed shape, Q8 / Q8S weights) with each sub-group's weights read into registers before the streams' norm and the slice's activations, instead of after their two barriers (`-DHC_WAHEAD`). Bit for bit. Off on every kind (2026-12-21): the laptop's 125H measured it 13 % slower (321 -> 363 ms with MTP, no spill); no spill on bmg-g21 either. For the B70 / B60: `--prof-gen`'s `hc_down1` line, 0 against 1, A B B A |
| `ARC_GEMV_PAIR64=1` / `0` | one-token `gemv` of Q4_K / Q5_K, 4 superblocks/step, 64 values/lane (`-DGEMV_PAIR64`, rows >= 1,024; Q5_K >= 4 rows/sg). Replaces kind's read-ahead; not `gemv_v`, `-DQ2F`, split-K; `gemv_gu` is left out where it runs. Not bit for bit with it off. Since 2026-12-27 2-8 rows (`gemv_mt`, `-DMT_PAIR64`: 1-2 rows/sg, 256 registers) take it wherever one token does, each row's bits as alone. Off on Alchemist and the 140T / 130T since 2026-12-27 (3-4 rows 4-5 % slower with it on an A770); it was the default there from 4 rows/sg between two releases (`gemm::GpuDefaults::gemv_pair64`, 2026-12-25, #125; A770 9B +2.8-3.0 %, Qwen4 fast +1.3-3.4 %, 27B +0.2 %, Gemma 4 E4B +0.3 %; not dense models under Linux, whose 2 rows/sg are faster; `=0` off, `=1` on), and the default at any rows/sg on Xe-LPG iGPUs since 2026-12-26 (a Core Ultra 5 245K: 9B +24 %, 4B +11 %; a 165U +11-16 % at `ARC_GEMV_ROWS=4`, #296); opt-in elsewhere |
| `ARC_MOE_TILE_TWO=1` | a two-pass model's prompt experts (Qwen4's precise modes): both passes, the activations and their residual, in one launch that reads the weights once (`-DTILE_TWO`, 256 registers); chunks through decode + GEMM on the lean XMX tile. Not bit for bit. Off on every kind (2026-12-24): a Pro B50 +7.4 % at 4K (#301), a B580 +4.6 %; the other kinds to measure |
| `ARC_MOE_COMBINE=1` / `0` | the sum of a token's experts (`moe_combine`): 128 registers and four values a work-item in prompt chunks, one read of a token's rows a sub-group. Bit for bit. Off on every kind (`gemm::GpuDefaults::moe_combine`, 2026-12-25): a Pro B60's `moe_combine` -20 %, generation +0.2-1.5 %, a Pro B50 -10 to -12 %, +0.6-1.0 % (#313); the other kinds to measure: `--bench-pp 4096 --n 128 --prof`, 0 against 1, A B B A |
| `ARC_W8_FAST=1` / `2` / `3` / `0` | the prompt GEMMs' W8 decode: `1` Q4_K / Q5_K / Q2_K with the scale header first and the rows staged in local memory (`-DW8_SL_RQ`), `2` no decode of an expert that no token of the chunk chose (`-DW8_TSTART`; in the one-scale decode too since 2026-12-27), `3` both. Bit for bit. `3` on the B-series and Alchemist since 2026-12-25 (`gemm::GpuDefaults::w8_fast`): a Pro B70 +2.6-4.5 % at 2K-4K in Qwen4's fast mode (#304), an A770 +1.2-3.4 % (#125), a B580 +1.5 % (#302); `0` elsewhere, the other kinds to measure: `--bench-pp`, 0 against 3, A B B A |
| `ARC_MTP_VOCAB_TIER=1` / `N` | with `ARC_MTP_VOCAB` (MTP on one GPU or `--split layer`): a slot whose text uses tokens outside ASCII and the reduced head drafts from the full head for 32 (`N`) rounds; two such tokens close together turn it on. The text is the same either way. Off by default (#281, 2026-12-24): two A770s +1.5 % to +59 % on Japanese, English the same |
| `ARC_HC_DEC=1` / `2` / `3` / `0` | Qwen4's one-token mixers and a verification pass's rows in faster forms: `1` `hc_down1` with a whole stream a work-group and 2 barriers instead of 6 (`-DHC_KS4`; replaces `ARC_HC_DOWN_WAVE` and `ARC_HC_DOWN_AHEAD` where taken), `2` `hc_up1` with its first weights read before the barrier and each weight read once for all rows (`-DHC_UP_OPT`), `3` both. Q8 / Q8S mixer weights (`2`: Q4_K rows too, one token, since 2026-12-27), 4 streams, a low rank of 256. Bit for bit. `3` on the B-series since 2026-12-25 (`gemm::GpuDefaults::hc_dec`; generation +0.6-3.5 % on a B70, B60, B50 and B580, #299, #302), `2` on Alchemist (an A770 +0.2-0.9 %, #125; `1` spills there and loses 2 %), `0` elsewhere; the other kinds to measure: `--prof-gen`, 0 against 3, A B B A |
| `ARC_HC_CFUSE=0` | Qwen4 / Flash Next: turn off the form on by default since 2026-12-08, one row's combine after the attention block done inside the FFN mixer (one launch fewer a layer; implies `ARC_HC_FLAT`, which goes off with it unless `ARC_HC_FLAT=1`). Bit-identical either way; faster on a B60 (tg128 52.54 -> 53.21 tok/s, #121) and the laptop's Xe-LPG (+5 %) |
| `ARC_HC_LFUSE=0` | Qwen4 / Flash Next: turn off the form on by default since 2026-12-09, one row's combine after the FFN block done inside the next layer's attention mixer (the same `-DHC_CMB` kernels; one launch fewer a layer, 852 -> 814 a token for Qwen4; not the last layer, nor the one before the PLE layer). Bit-identical either way; the laptop's Xe-LPG +6 % tok/s (A B B A). The other kinds' owners to measure (`--prof-gen` A B B A), their numbers decide its default per kind . Since 2026-12-24 also in prompts of several chunks: a chunk's FFN combine inside its next layer's `hc_cnorm`, its rows kept in residual buffers idle during the prompt (no VRAM; `HcChunks`, `zero/engine_flashnext.h`); `ARC_HC_LFUSE=1` only outside those|
| `ARC_GPU_MEM_GB=N` | the fit checks (`--ctx auto`, the `--ctx` check, the expert cache's share) count at most N GiB, as on a smaller card. On an integrated GPU they count at most the RAM less max(4 GiB, 1/8 of it) in any case (since 2026-12-04, #127). On Linux they also count at most the RAM available at load less max(2 GiB, 1/16 of the RAM), read once per load, in steps of 0.5 GiB (`src/igpu_share.h`). A line at load says so when either binds. N lowers that further, never raises it |
| `ARC_WDDM_BUDGET=0` | a discrete card on Windows: the fit checks and the automatic expert cache count the card's memory, as before 2026-12-07, not what Windows lets the process keep on it. By default (a model on one GPU; the budget of the GPU's own adapter, matched by its LUID, or of the only Intel card when the driver gives no LUID) they count at most the WDDM budget, read once at load, and the automatic expert cache at most the budget less what the process keeps on the card just before the cache is allocated (#125: a card that drives the displays had its output head placed in system memory). The `memory limit` line shows the budget. An integrated GPU on Windows (since 2026-12-27): the automatic expert cache is held to the budget too, read before the cache is allocated and again once it is filled; the GPU share itself and a cache size given by hand are not |
| `ARC_SYSMAN_VRAM=0` | a discrete card on Linux: use the card's reported memory instead of capping plans to Sysman's cross-process free VRAM. The escape hatch is for a driver that reports an incorrect free-memory number |
| `ARC_IGPU_RAM_CHECK=0` | an integrated GPU on Linux: the expert cache is sized as planned at load, without the check against the RAM available when it is allocated. By default (since 2026-12-07, #127) the cache takes at most the RAM available then, less max(4 GiB, 1/8 of the RAM) kept for the system, less what is still to come beside it and the part of the model's buffers the RAM has not given yet. This applies however the cache is sized (`--expert-cache-gb`, `--expert-cache-pct`, `ARC_XCACHE_GB`, automatic). A line says when it shrinks the cache, and a load where not even one layer's experts fit stops with the figures. Independently, the GPU's share counts at most the RAM available at load less the same floor (max(2 GiB, 1/16) before), and `ARC_GPU_MEM_GB` can only lower it. Windows is unchanged |
| `ARC_LOG_ROLL_KB=n` | the server log's roll within a run at n KB instead of 256 MB (a test, [logging.md](logging.md)) |
| `ARC_TIGHT_SMALL=0` | a small spill to RAM kept as weights in RAM, not traded for 512-token chunks (the tight plan, 2026-11-23) |
| `ARC_HOST_CPU_THREADS=N` | the threads of the CPU's matrix loop for weights in host memory (unset: the CPU's physical cores since 2026-11-23; 0: OpenMP's default) |
| `ARC_HOST_CPU_NATIVE=1` | the CPU's IQ3_S matrices in host memory kept as the file's own blocks and decoded in its dot loop (0.43 bytes a weight), not an int8 copy (1.125); KL-checked; other types keep the copy |
| `ARC_GEMM_XW_DPASW=0` / `1` | the big tile's (8 lanes, DG2) DPAS as the split form over fused EU pairs (`dpasw`, cl_intel_subgroup_split_matrix_multiply_accumulate): sub-groups 2k / 2k + 1 (the same tokens, other columns) each read half of the token operand, so A's local reads halve (26.40, dg2-g10: 24 local reads for 32 DPAS against 32, no spill, the same instructions). **On by default on discrete 8-lane cards (Alchemist) since 2026-11-23** (skipzx-lab's A770, the 27B 4K: +3.6 %, #45); 0 turns it off. Bit for bit, checked at start (the pairing is the driver's); a check that fails drops only it |
| `ARC_GEMM_XW_LSC=N` | the big tile's loads built with the compiler's load cache policy N (1-7, `-igc_opts 'LscLoadCacheControlOverride=N'`), A and B alike; bit for bit |
| `ARC_ATTN_DEC_KW8=1` | the one-token attention (attn_decode) reads a 16-key tile's K in 8-word block reads, not 1-word ones (the Qwen shapes with one scale a row); bit for bit |
| `ARC_XPLACE=0` / `2` / `3` | the placement check (discrete cards, 2026-11-23, #45 / #93): each 1 GiB piece of the expert cache read once after the fill, and the 256 largest of the model's own buffers of 16 MB or more (weights, KV, DeltaNet state); one under 64 GB/s is reported as in system memory, with a smaller `--expert-cache-gb` or a shorter `--ctx`; 0 skips it, 2 prints every piece's rate (also on an iGPU, tests: the laptop's 35B 67-77 GB/s a piece) and each buffer's with where it was made (`engine_alloc.h:164`, the MoE W8 area), 3 also runs both checks again after `--bench-pp`'s prompt runs (since 2026-12-04, #123: a buffer moved to system memory after the load shows only then) and at the end of every `runz` run, after the generation (since 2026-12-16, #125), each time with Windows' memory budget and use beside what they were after the load |
| `ARC_GPU_WAIT_S=s` / `ARC_WAIT_STATS=1` / `ARC_GPU_FAULT_TEST=hang\|lost\|stuck\|noroom` / `ARC_IGNORE_HANG=1` | the GPU failsafe's wait limit, longest-wait report, fault test and marker override ([gpu-failsafe.md](gpu-failsafe.md)) |
