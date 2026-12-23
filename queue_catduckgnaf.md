# catduckgnaf's queue (started 2026-12-22)

Work for catduckgnaf (four Arc Pro B50 16 GB, Linux), in this order. Each item names what it is for, how it is
measured and when it is done. The project's own queue is [QUEUE.md](QUEUE.md); where the two differ, that one wins.
Status: ✅ done · 🔄 in progress · ⏳ queued · ⏸️ held

How every item here is handed in. What helps most is a finding that moves a number, traced to its cause and measured, as lact-lab's A770 runs did ([#125, comment 7939004054](https://github.com/rizagp/inferzero/issues/125#issuecomment-7939004054)): Q4_K mixer rows falling back to f32, found in a profile, +27 % on the prompt; and three bit-identical switches worth +5-8 %.
- **One PR per item**, on current main, in our style ([docs/coding-standards.md](docs/coding-standards.md)); how a
  PR is reviewed and merged: [docs/pull-requests.md](docs/pull-requests.md).
- **Built and run on your cards before the PR:** `build.sh`, the tests the change touches, and the checks of
  [CONTRIBUTING.md](CONTRIBUTING.md) section 2. "Not tested" or "CI is the test" is not enough: this project has no
  CI, and nothing is reviewed before its numbers are in.
- **Numbers:** the default against the change, in the order A B B A, same command, same release. Logits: bit for bit
  (`runz --dump-logits` before and after), or the KL against the f32 reference if the change is meant to move them
  (<= 0.015; fast mode's own limit for a fast-mode change).
- **Defaults:** a setting that wins on the B50 becomes the B50's default (`zero/gemm/kind_defaults.h`, the kind's
  row). Its row goes in `docs/before-after.md` and the CHANGELOG, and the B60 / B70 stay as they are unless their
  owners measured them too.

## 1. Qwen4 35B-A3B on one B50: find what holds it back ⏳

**Targets** (one card, fast mode, `--bench-pp 4096`; generation after `bench/prompts/qwen-prose-3584.ids.txt`):

| | target | why this number | today (owners' runs) |
|---|---|---|---|
| prompt 4K | **3,200 tok/s** | the B60's 4,000 scaled by Xe cores (16 / 20) and clock, less for the B50's 70 W | 1,322-1,324 (UD-IQ4_XS, 2026.12.15.01); 1,052-1,064 (UD-IQ2_XXS, a PCIe 3.0 x2 guest) |
| plain generation | **52 tok/s** | the B60's 105 scaled by memory bandwidth (224 / 456 GB/s) | 43.3-43.6 (UD-IQ4_XS); 48.35 (UD-IQ2_XXS, x2 link) |
| code with MTP | **74 tok/s** | the B70's 200 scaled by memory bandwidth (224 / 608 GB/s) | – |

The targets follow the card's measured bandwidth once step (a) has it.

**The file:** the largest Qwen4 quant whose experts all stay on the card with a 32K context
(`bin/serverz -m MODEL --plan-for 16 --kind b60 --ctx 32768`, the B-series kind at 16 GiB, prints the expert cache's share; it must say 100 %).
UD-IQ4_XS's 16.25 GiB of experts do not fit a 16 GB card, so its numbers above include experts read over PCIe.

**Steps** (the job posted on #124, comment 7935466891):
1. (a) The card's bandwidth and peak: `bin/gpu_bench` (no model), so the targets rest on this card's numbers.
2. (b) Which kernels take the time: `--bench-pp 4096 --prof` and the `--prof-gen` run, in fast mode and in the
   default mode, newest release, no `ARC_*` set.
3. (c) Every setting alone, from the defaults: `bench/gpu_sweep.sh --moe-model QWEN4 --phases MA`, then
   `--phases A --attn-dec --moe-dec`, then `--grf --grf-models QWEN4`, and `bin/pp_kit hc --rows 1,2,3,4,5,6,7,8`
   for the hyper-connection mixers.
4. (d) The winners (2 % or more on their own) in turns, A B B A, at 4K, 16K and generation; then all of them
   together; logits checked.
5. (e) Where a kernel is still far from the card's bandwidth or peak after (d): a kernel PR for it, one kernel a PR,
   with the profile before and after.

**Done when** the three targets are met on one B50 with the release's defaults, or each kernel's remaining gap is
explained by a measurement (its bytes or operations against the card's peak).

## 2. Muse Glimmer 1.5 30B on two B50s ⏳

After item 1. Glimmer is a dense 28B (UD-IQ4_XS 15.7 GB), so on 16 GB cards it runs split by tensors
(`--gpus 2`, up to 4). It drafts with its DFlash2 file and follows every Qwen dense switch and route
(`zero/gemm/strategies/`: whatever Qwen measured faster on the B-series applies to Glimmer too).

**Targets** (two B50s, the same box and file for both engines):
- prompt 4K: **2,500 tok/s** (the 3,000 set for two B60s, scaled by Xe cores);
- generation: **3x llama.cpp's** on the same cards and file, with DFlash2 and the split (for two B60s that was ~71
  against llama.cpp's 23.8).

**Steps:** llama.cpp's numbers first (same file, `-sm row` or its best split, prompt 4K and generation); then the
same (b)-(e) as item 1 on `--gpus 2`, DFlash2 on and off; then `--gpus 3` and `--gpus 4`. A Glimmer kernel change goes
into the shared layer: no Glimmer-only kernel where a Qwen one exists.

**Done when** both targets are met on two B50s, or each gap is explained by a measurement.

## 3. Gemma 4 on the shared design, with every feature, and its open bugs fixed ⏳

After item 2. Gemma 4 (E2B, E4B, 12B, 26B-A4B MoE, 31B; Google's QAT Q4_0 files and the others users run) still runs
on code of its own (`zero/engine_gemma.h`, `engine_load_gemma.h`, its own attention and fusions), from before the
shared layer. It moves onto the shared design, as Muse Glimmer was built: **no Gemma-only path where shared code
exists, and what it needs that the shared layer lacks is added to the shared layer** (the sliding-window rings, the
RoPE skip and the logit softcap are already there from Glimmer: `engine_rings.h`, the attention plan
`zero/gemm/attn_plan.h`). When a part moves, its old Gemma code is deleted.

**Every feature, on every size** ([docs/design-model-parity.md](docs/design-model-parity.md) has Gemma 4's row; the
"no"s become "yes"):
- **the products** on the shared GEMM layer (`zero/gemm/`): the planner's routes per GPU kind, DP4a and XMX; H8 in
  its float form where it passes KL (today `h8_float()` / `h8_auto_wanted()` leave Gemma out);
- **the attention** on the shared plan: global and sliding layers, its head sizes, scaling and softcap, the XMX
  prompt attention (`attnx_wanted()` excludes Gemma today), the decode split;
- **the 26B's experts** on the shared expert strategy (`strategies/expert.h`), its fused gate / up included; the
  expert cache, the RAM tier and `ARC_XCPU` (CPU experts), as for Qwen;
- **PLE** (E2B / E4B) on the shared f32 strategy (`strategies/f32.h`);
- **both splits**, by tensors and by layers, on 2, 3 and 4 GPUs (today a split loads Gemma on one GPU), its drafter
  on both splits. Asked for on 2026-12-23 as the next part after the attention move (#276, #277), a PR of its own:
  today `--gpus 2` is refused for Gemma 4 on every build, so no test of ours covers it;
- **slots** (batched decoding), snapshots, rewinds, saved conversations and prompt checkpoints over the rings, the
  server's prefix cache, bit for bit (`--slots-check`, `--snap-test`, `--ckpt-check`);
- **images and audio** on the shared encoder (`zero/encoder.h`) and on XMX where the card has it;
- **the server:** its chat format, thinking, tool calls; the 140T preset (`p140_wanted()` refuses Gemma today);
  `--ctx auto` and `--plan-for` on the shared memory plan;
- **every weight type** it ships in, checked on a small synthetic Gemma 4 (as `tools/make_tiny_glimmer` does for
  Glimmer) where no real file is at hand.

**Its open bugs, fixed in the move. The first one comes first, before any other part moves:**

0. **On XMX cards Gemma 4's KL goes past 0.015.** This is the main bug. What is known:
   - Gemma 4 is a "two int8 passes" model (`q2_init()`, `zero/engine.h`): one int8 rounding of its activations is too
     coarse. Measured on the 12B against f32, 480 tokens: two passes 0.00001, one pass 0.064, H8 0.155
     (docs/before-after.md, 2026-11-16). E2B / E4B run one pass on purpose (0.0010 measured).
   - So the likely cause is a route on XMX cards that rounds Gemma's activations once: an XMX tile or GEMV without its
     second pass, H8 or another one-pass form picked up by a kind's default, the XMX attention, or f16 where it was
     never KL-checked. The shared design says the planner must refuse any route below a model's class
     (docs/design-shared-gemm.md, "H8 is never a candidate for a two-pass model"); Gemma's own code predates that check.

   **Find it:**
   1. Reproduce on your B50: `tools/ref_forward` (the f32 reference, `REF_ALL`) and `runz --kl-ref` over hundreds of
      positions on the 12B, the 26B and E4B; the default against `ARC_NO_XMX=1`. Post both KLs, max and mean, and the
      share of positions whose top token differs.
   2. Bisect by switch, one at a time from the default: `ARC_NO_XMX=1`, `ARC_ATTN_XMX=0`, `ARC_H8=0`, `ARC_G4_Q2MM=1`
      (E4B), and the kind's other XMX defaults (`ARC_GEMM_PLAN=1` prints the route each product took). The switch that
      brings the KL back names the route.
   3. Then the product: `ARC_CHECK_ROUTES=1` and the gemm check (`zero/gemm_check.h`) compare a route with its exact
      form, layer by layer. Find the first product whose output is off by more than two passes' rounding.

   **Fix it on the shared layer:** a two-pass form of that XMX route (each pass exact, so the pair matches the DP4a
   two-pass numbers), or `tile_f16` if Gemma's own KL run places f16 there. And the class check in the planner, so no
   default, preset or switch can give a two-pass model a one-pass route again, with a test that tries.

   **Done when** every Gemma 4 size is <= 0.015 against f32 (two-pass models near today's DP4a 0.00001) on the B50 and
   on at least one other XMX kind an owner runs (B60 / B70 / A770 / 140T), and the DP4a path is bit for bit unchanged.
1. With `--slots 2` or more a batched pass does not raise the slot's `written_hi`, so after long batched generations
   `rewind()` can take a position whose window the rings already overwrote (QUEUE.md, the Gemma 4 slots row). The
   shared rings set it (`att_wrote`); on the shared design it comes right by itself, and a test shows it.
2. The fused `add_norm_quant` differs from `add_rmsnorm` + `rmsnorm_quant` in the last bits (two A770s: err 0.00164 at
   5120 x 5120). On the shared layer the fused form must equal the unfused chain bit for bit, or be dropped.
3. Looping output from the 26B at 19.5K tokens on a 140T (#84): compared with llama.cpp on the same token ids; fixed
   if ours differs from it.
4. "Gemma forgets after tool calls" (users): the logits after a tool result with the restored ring snapshot against a
   fresh pass over the same text, bit for bit. A difference is a ring restore bug; none means it is the sliding
   window itself, and the docs say so.

**Checks:** KL against the f32 reference (`tools/ref_forward.cpp`) <= 0.015, token by token over hundreds of
positions, for each size; where a part moves without meaning to change anything, the logits before and after bit for
bit; the launch budget (`tests/test_launch_budget`) not over. Speed in turns, A B B A, on your B50s and a second card
kind if an owner runs it; Gemma 4 should be no slower than today on any card where it runs today.

**Done when** Gemma 4's row in the parity table has no "no", the five bugs above are closed with their tests, and its
own code is gone.

## 4. The draft PRs of #262, in this order ⏸️

Held until items 1 and 2 are done. Each one reopened (or opened again on current main) only with its numbers:

1. **#263 + #268, batched MTP decoding and verification for Qwen4** (several slots drafting at once). Needs
   `runz --bench-batch 4` bit for bit against each slot alone, in fast and default mode, and the 4-slot total A B B A.
   The guard it removes (`batch_ok()` for hyper-connection models with MTP) is there because each slot's MTP hidden
   row and QSA state must stay its own: the PR shows they do.
2. **#264, GPU 0's reserve for the image encoder and MTP in a split.** Rebased on the new `--ctx auto` rule (all
   experts on the GPU when they fit with 131K; otherwise at least 75 % with at least 64K; otherwise 64K). It shows the
   cache's share per GPU before and after (`--plan-for --gpus 4`), and generation with 4 slots A B B A.
3. **#266, overlapping the split prompt's sums.** Opt-in first; 16K prefill off / on A B B A on 4 cards, 4K as the
   control, bit for bit.
4. **#265** is replaced by item 5 below.

## 5. KV streaming: one design for every GPU ⏳

After item 4's first PR, or earlier as design and measurement only (steps 1-2). The base is
[docs/design-kv-streaming.md](docs/design-kv-streaming.md); this item widens it so that **one** form serves every
GPU kind, not the B-series alone.

**Rules that stay** (the user's): `--ctx auto` never streams KV by itself; host or peer memory for KV only with an
explicit `--ctx N` past the GPU's room or `--kv-host` / `ARC_KV_HOST_GB`, and the load says so. The attention stays
the model's own (exact for dense layers, the trained indexer's picks for QSA). A context that fits never touches the
host. Nothing on the load or serving path may stop the server: a transport that fails falls back to the next one
with a log line.

**Where an old block can live, and how the GPU reaches it** (the "link"):

| link | where the old blocks are | how they reach the attention | GPUs |
|---|---|---|---|
| `direct` | host RAM (USM host memory) | read in place by the kernel, no copy | iGPUs (Xe-LPG, Lunar Lake, Panther Lake, the 140T): RAM is the GPU's memory |
| `host` | pinned host RAM | the copy engine stages them into a GPU ring, the attention reads the ring; QSA's picked blocks may be read in place | every discrete card: A770 / A750 (Alchemist), B-series, Max |
| `peer` | a peer GPU's spare VRAM | P2P: copied or read over PCIe from the other card (Level Zero peer access; on Linux the kernel's P2PDMA) | two or more discrete cards whose driver allows it (`zeDeviceCanAccessPeer`); Alchemist under Windows has no P2P (`ARC_TP_P2P=0` is its default) |

- **One interface in the shared layer**, the attention plan's: a layer's KV is a list of ranges (GPU ring, host,
  peer), each with its link. The attention kernels take two ranges; nothing model-specific. Qwen4, Flash Next, the
  27B, Glimmer and Inkling (once its global layers are int8) use the same code.
- **The link is chosen at load, measured, as XMX is:** a short timed copy and a scattered read on this machine, the
  fastest working one kept, the choice printed ("KV: 3.1 GiB on the GPU, 8.0 GiB host (link host, 24.1 GB/s)").
  `ARC_KV_LINK=direct|host|peer` overrides it, registered with the other switches.
- **Alchemist:** no XMX-sized margin and often no P2P: the `host` link with the copy engine, the ring sized so a
  4,096 chunk's copy hides behind its attention (DP4a-heavy cards have the larger margin, design doc "The prompt").
- **iGPU:** `direct` only. The win there is a context past the driver's share of RAM; the bound is the RAM's size
  and speed.
- **P2PDMA / peer:** for splits, a GPU with spare VRAM (a split's last stage, or a card the model leaves room on) can
  hold old blocks for another. Only where it measures faster than `host` on that box; the plan counts it.

**Steps:**
1. **Measure** (a bench in `bench/`, no engine change): host-to-device copy speed, scattered 16-key block reads in
   place, copy / compute overlap, and peer copies between two cards, on the B50s (Linux, P2PDMA on and off), on an
   A770 (an owner's run on #125) and on the laptop's iGPU. Posted before any design number moves.
2. **The `direct` form on the iGPU:** two ranges in the attention kernels, the plan's count; KL at 128K / 256K on
   the laptop.
3. **QSA's gather from host memory** (Qwen4 fast mode): the picked blocks read over the `host` link. B50 and A770.
4. **The dense `host` form:** the recent ring with its spill, the staging ring, the softmax state carried across
   ranges; KL against the all-GPU path at a context that fits both ways (32K with the ring forced small);
   `--snap-test`, `--ckpt-check`.
5. **The `peer` form** on two or more B50s, where step 1 showed it pays.
6. **`--plan-for`, `--ctx N`, saved conversations, slots and splits** (each GPU streams its own kv heads or layers);
   `test_plan_for`.
7. **Owners' runs** at 256K, 512K and 1M: B50 / B60 / B70, an A770, an iGPU; generation against the design's bounds
   (`time a token ~ KV off the GPU / link speed + the GPU's own work`), the prompt at depth.

**Done when** Qwen4 (both modes), the 27B and Glimmer run past their GPU's room on a B50, an A770 and an iGPU with
the KL / bit-identity checks above, and the plan's printed bounds match the measured speed within 20 %.
