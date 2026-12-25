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

**The work since 2026-12-24 is speed**, for every model on the shared design and for the speech, picture and audio
encoders. Gemma 4 is finished by the project itself
([docs/gemma4-shared-design.md](docs/gemma4-shared-design.md)).

**The target is 100 % efficiency (the user, 2026-12-24):** every kernel at 100 % of what holds it back on that card, the
measured memory bandwidth or the XMX peak, and no time lost between launches. The numbers below are what that means
for a model, or a step on the way to it.

**Accuracy comes first: no speed is worth a KL past the limit.** 0.015 on average against the f32 reference (speech
models 0.01; the fast mode of Qwen4 and Flash Next about 0.05 on code), over hundreds of positions of prose and of
code, the largest value posted too.

## 1. Qwen4 35B-A3B on one B50 🔄

**Targets** (one card, UD-IQ2_XXS with every expert on the GPU, no drafter, the release's defaults):

| | today (2026.12.23.01-02, #124) | target |
|---|---|---|
| fast, prompt 4K | 1,643-1,704 tok/s | **3,200**, then 100 % |
| fast, prompt 16K | 1,387-1,571 | **2,900** |
| fast, generation | 61-63 | **107** (100 %) |
| default, prompt 4K | 813-829 | **1,600** |
| default, prompt 16K | 727-739 | **1,450** |
| default, generation | 47.6-47.9 | **107** (100 %) |

Where they come from (calculated, not measured):
- **Generation:** a fast-mode token reads 2,023 MB of weights. At this card's measured 217 GB/s, 100 % is 107 tok/s;
  today it is 58 %. The default mode reads the same weights, so its limit is the same as long as its two passes share
  one read.
- **The prompt:** 3,200 is about twice today's speed, the first step. A B580 runs the same file at 3,326-3,397, and the
  B50 has half its bandwidth and gets half its speed. So the B50's prompt is held back by memory, and the target needs
  kernels that move fewer bytes a token, not only faster arithmetic: each expert weight read once, no second write of
  decoded weights. After that, 100 % of the bandwidth or of the XMX peak, kernel by kernel.

**The largest gaps** in the 2026-12-23 profile: in the prompt `moe_gateup` (20 % of the time at 8 % of the XMX peak),
`hc_upmix` (11 % at 7 %) and `moe_down` (10 % at 8 %); in generation `moe_gateup` (54 % of the bandwidth), `hc_down1`
(58 %), `moe_down` (38 %), `hc_up1` (62 %) and the routers (76 %). The settings sweep found little more, so the gain is
in the kernels: their form, or two of them in one launch. One kernel a pull request, with the profile before and after.

**Done when** the targets are met with the release's defaults, or each kernel's remaining gap is explained by a
measurement (its bytes or operations against the card's peak).

## 1b. Cheaper arithmetic for the XMX units ⏳

Next to item 1 (the user, 2026-12-24): look for **a new way to compute the products**, one that needs less work or fewer
bytes for the same answer and keeps the XMX units busier. Not another tile or work-group sweep: a different form of
the arithmetic itself. A large step is what we are after, so an unusual idea is welcome.

**What holds the XMX back today:** mostly not the multiplications.
- On the B50 the experts' products run at about 8 % of the XMX peak, and memory holds the prompt back.
- One `dpas.8x8` keeps the unit busy about 8 cycles, and a thread issues one instruction at a time. Our kernels
  need 2.5 to 12.4 instructions per DPAS ([docs/xe2-tuning.md](docs/xe2-tuning.md) section 16): decoding the weights,
  scales, loads.

So a form wins if it **moves fewer bytes**, or needs **fewer instructions around each DPAS**, or needs **fewer DPAS**.

**Ideas to start from** (none measured on a GPU; better ones of your own come first):
1. **Weights kept narrow up to the DPAS.** The weights are 2 to 4 bits, but we widen them to int8 first. OpenCL C can pass
   4-bit operands: ocloc 26.40 makes one `dpas.8x8` of each form below, for the B-series and the 140V at 16 lanes and
   Alchemist at 8 (compiled on 2026-12-24, **not run**: the speed is the first thing to measure).

   | Builtin | Operands | Products a lane |
   |---|---|---|
   | `intel_sub_group_i8_u8_matrix_mad_k32` (today's) | int8 x uint8 | 32 |
   | `intel_sub_group_i8_u4_matrix_mad_k32` | int8 x uint4 | 32: no more products, but half the weight bytes and no widening |
   | `intel_sub_group_i4_i4_matrix_mad_k64` | int4 x int4 | 64 |

   The middle one suits weights whose codes are plain 4-bit numbers (Q4_K), with a repack at load, and gives the same
   sums bit for bit. IQ4's 16 values are a table and NVFP4's reach +/-12, so those need decoding first; the rotated form
   (`ARC_H8`) has no 4-bit codes left.
2. **Activations in 4-bit digits.** An int8 activation is two 4-bit digits. If idea 1 holds, 4-bit weights times two
   digits cost the same DPAS time as int8 today, with half the weight bytes in the registers. The default mode's two int8
   passes could become three digits (12 bits): about 1.5 passes instead of 2. That one changes the logits, so its KL
   decides.
3. **Fewer multiplications:** one level of Strassen or Winograd on the tiles saves one product in eight. Sums of
   4-bit weights still fit int8 exactly; the activations need one more bit. The extra additions must cost less than
   what is saved.
4. **Scales out of the inner loop:** one scale a column and token, so the sums stay in the DPAS accumulators. The
   rotated form (`ARC_H8`) does this and its rotations cost most of the gain; a cheaper way to the same end is open.

**Tried already:** a byte-pair lookup table for IQ4_XS (slower, twice), and the planar IQ3_S layout (slower on the B65
and the B70).

**How:**
1. **On paper first:** bytes, DPAS and other instructions per 1,000 products, for today's kernel and for the idea.
2. **Then a small probe** in `bench/` (`bench/xw_peak.cpp` is a base), on a B50, against today's form with the same weights.
3. **Then the engine**, only for a form that wins there: in the shared layer, behind a switch.

**Limits:** every expert the model picks is computed, and routing stays as it is. KL within the limits above. No more
VRAM by default.

**Done when** each idea has its count and its probe's numbers, and the winners are pull requests. A negative result
with its reason is worth posting too.

**State (2026-12-24):** the probes of ideas 1, 2 and 4 from PR #297 are on main (`pp_kit narrow`,
`bench/dpas_narrow.cpp`, `ref_forward` `REF_EXPW`), with their numbers in `docs/before-after.md`. Idea 4 with int8
weights is the one to take further: about 2x on the tile on a B50, prose inside the KL limit at 256 positions. Open:
its KL on code and at 480 / 2,048 positions, UD-IQ4_XS, and the engine form, which we write.

## 2. Muse Glimmer 1.5 30B on two B50s ⏳

Glimmer is a dense 28B (UD-IQ4_XS 15.7 GB), so on 16 GB cards it runs split by tensors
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

## 3. Every other model on the shared layer ⏳

Qwen3.8 27B, Qwen3.6 35B-A3B, Qwen3.5 4B / 9B, Inkling 2 Mini, Gemma 4 (every size). Most of what items 1 and 2 find
applies here through the shared layer, so each change is timed on one other model as well. The same targets for all:
- **generation without a drafter:** 100 % of the card's measured bandwidth, `tok/s = 217 GB/s / bytes read a token`
  (`runz` prints the bytes a token);
- **the prompt:** each kernel that takes 5 % or more of the time at 100 % of the XMX peak, or of the bandwidth where
  memory holds it back; 40 % of the peak is the first step.

## 4. Whisper, Qwen3-ASR, and the picture and audio encoders ⏳

No B50 has timed these yet, so the first step is the baseline: Whisper large-v3, Qwen3-ASR 1.7B, and the picture
encoders of Qwen4, Qwen3.8, Glimmer, Inkling 2 and Gemma 4 at full size (~1,100 image tokens) and at ~300. Then:
- **target: half of the baseline's time**, with the products and the attention on XMX; reset once the baseline is in;
- **speech:** KL below 0.01 and the same transcript; **pictures:** the encoder's rows against its f32 form, and the KL
  of the answer;
- **where the code goes:** the encoders' shared forms, `zero/gemm/strategies/f16.h` and `vit_attn.h`. Whisper is moved
  onto the shared design by the project first; until that is merged, only its baseline and profile are useful.

## 5. What each win means on the other B-series cards ⏳

With every change of items 1-4, a short note in the pull request:
1. **What held the kernel back on the B50:** memory, arithmetic, or the launches, from the profile.
2. **What you expect on the B580, B60 and B70, and why.** The B50, B60 and B580 are one die (BMG-G21): 16, 20 and 20
   Xe cores, 224, 456 and 456 GB/s. The B70 is the larger one: 32 Xe cores, 608 GB/s. So a win from fewer bytes should
   shrink on a card with more bandwidth a core, and a win from fewer launches should grow with a card's speed.
3. **Which of its settings depend on the card** (work-groups by thread count, tiles, reads ahead), and what you would
   set there.
4. **One command** an owner can run to check it. The project times the B580 itself; #121 and #122 have the B60 and B70.

## 6. The draft PRs of #262 ⏸️

Held until items 1 and 2 are done, in this order. Each one opened again on current main, only with its numbers:

1. **#263 + #268, batched MTP decoding and verification for Qwen4** (several slots drafting at once). Needs
   `runz --bench-batch 4` bit for bit against each slot alone, in fast and default mode, and the 4-slot total A B B A.
   The guard it removes (`batch_ok()` for hyper-connection models with MTP) is there because each slot's MTP hidden
   row and QSA state must stay its own: the PR shows they do.
2. **#264, GPU 0's reserve for the image encoder and MTP in a split.** Rebased on the new `--ctx auto` rule (all
   experts on the GPU when they fit with 131K; otherwise at least 75 % with at least 64K; otherwise 64K). It shows the
   cache's share per GPU before and after (`--plan-for --gpus 4`), and generation with 4 slots A B B A.
3. **#266, overlapping the split prompt's sums.** Opt-in first; 16K prefill off / on A B B A on 4 cards, 4K as the
   control, bit for bit.
4. **#265** is replaced by item 7 below.

## 7. KV streaming: one design for every GPU ⏸️

After item 6's first PR, or earlier as design and measurement only (steps 1-2). The base is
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
