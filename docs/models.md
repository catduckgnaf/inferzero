# Supported models

(Moved from the README on 2026-10-31.)


| GGUF architecture | Models | Notes |
|---|---|---|
| `qwen35` | Qwen3.5 (0.8B–27B dense), Qwen3.6, Qwen3.8 27B | hybrid Gated DeltaNet + gated attention; MTP speculative decoding; image input with a Qwen3-VL `mmproj` next to the model (encoded on the GPU; Qwen3.5 4B and 9B, Qwen3.8 27B) |
| `qwen35moe` | Qwen3.6-35B-A3B: standard GGUFs (e.g. Unsloth UD-IQ4_XS / UD-Q3_K_M) or ISTA-DASLab GSQ 2-bit | mixture of experts (256 experts, 8 active; pruned versions with 16 to 256 experts load too, since 2026-11-21); standard GGUF experts (IQ / Q3_K / Q4_K / Q5_K / Q6_K / Q8_0 / Q4_0) load as they are; GSQ converted from the safetensors checkpoint with `tools/convert_gsq.cpp`; Unsloth's MTP repository adds speculative decoding and its `mmproj` image input (inferzero: both together; the automatic context reserves 128K tokens of context, then sizes the expert cache: 131K tokens with ~80 % of the UD-IQ4_XS experts cached; up to 262K with `--ctx`, with a smaller cache; context sweep in docs/speed-progress.md) |
| `gemma4` | Gemma 4 12B, Gemma 4 E4B, Gemma 4 26B-A4B, Gemma 4 31B (Google's QAT Q4_0 GGUFs) | sliding-window + global attention, per-layer embeddings (E4B); image and audio input (`mmproj`: 12B gemma4uv / gemma4ua, E4B gemma4v ViT and gemma4a conformer, 26B gemma4v with 72-dim heads, on the GPU); speculative decoding with the Gemma 4 assistant drafters (`mtp-*.gguf`; 12B, E4B, 26B). 26B-A4B: a dense FFN beside 128 routed experts (8 active, GELU, f32 router) streamed from the SSD like the 35B's. Accuracy: float attention (f32 q / K, f16 V; E4B's global layers in prompts read an int8 copy of K / V, `ARC_G4_ATT8=0`: float); 26B and 12B run their matmuls on two int8 passes (value and rounding residual: KL 0.0042 / 0.0002), E4B on one (KL 0.00088) |
| `deepseek41` | DeepSeek-V4.1-Flash (ISTA-DASLab GSQ-RCO GGUFs, ~231 GB with the Engram table; Unsloth's UD-Q8_K_XL, 508 GB in 9 parts: MXFP4 experts, MXFP8 Engram rows) | runs on discrete cards with a large RAM: a user's 1-4 Pro B60s with 1 TB (issue #4; IQ2_XS generation 10.3 tok/s on one card, 17.6 over 4); checked against the f32 reference on synthetic models with the same layout; the real model's accuracy reference is llama.cpp on the same file (docs/deepseek41-spec.md, "Status in the engine"); 4 hyper-connection streams with Sinkhorn mixes, Engram n-gram rows, one 512-wide KV head over a 128-token window plus top-512 compressed rows from an indexer, attention sinks, 384 experts (6 active) streamed like the 35B's, split over several GPUs with `--gpus N`; prompt cache and saved conversations; chats in its own format since 2026-12-16; no slots, drafters or images yet |
| `inkling2`, `inkling2_loop` | Inkling 2 Mini (26B looped MoE, 128 experts; every quant type, Unsloth's NVFP4 UD files included) | since 2026-11-24 in runz and serverz: experts streamed from the SSD like the 35B's; drafts with its own DSpark drafter (`--dspark FILE`, greedy requests only); `reasoning_effort` sets its thinking effort; prompt cache reuse, with checkpoints inside long prompts since 2026-12-16, but one slot only and no saved conversations; images with its `mmproj` since 2026-12-18 (one GPU; its rows match the f32 reference at cosine >= 0.9994); split over several GPUs by tensors (`--gpus N`) and by layers (`--split layer`) since 2026-12-18, DSpark drafting on both, its speed there not measured yet (pictures on a split not yet). KL on unsloth's UD-Q8_K_XL: 0.0048 on the prompt path, 0.0043 token by token (88 positions) |
| `qwen4exp` | Qwen4-35B-A3B (experimental since 2026-12-04; unsloth's UD-IQ4_XS and other GGUFs, `mmproj-BF16` for images, found next to the parts or one folder up; its DFlash2 drafter, incoai/Qwen4-35B-A3B-DFlash2, on request): the same architecture, 40 layers 2,048 wide, runs on Flash Next's path in three modes (`--mode`): Balanced by default since 2026-12-22, two int8 passes with an int8 KV cache, about 0.6 GiB less at 64K than f16 (KL on 480 tokens of USAGE.md 0.01107 on the prompt, 0.00738 token by token on an A750; PR #233); Precise, the f16 KV cache (0.0133 with its sparse attention, 0.0054 with full attention, 2026-12-04); and Fast (0.032, 2026-12-04; on an Arc 130T 0.02377 against Precise's 0.01400 on 480 tokens of USAGE.md, PR #256) | see the next row; the model list and a line at load say it is experimental |
| `qwen4exp` | Qwen3.8 Flash Next (ISTA-DASLab GSQ-RCO IQ3_S, GGUF in 2 parts; Unsloth's UD-Q4_K_XL) | **inferzero only**; 4 hyper-connection streams, Gated DeltaNet + gated attention with QSA sparse attention, 512 experts (10 active) streamed from the SSD, PLE n-gram table read from part 2 per token; no MTP block in the file, but its MTP head as a file of its own (`mtp-Qwen3.8-Flash-Next-Q4_0.gguf` or `-Q8_0.gguf`, `--mtp-model`); split over several GPUs with `--gpus N`; images with an `mmproj-*` next to it (bartowski/Qwen3.8-Flash-Next-GGUF `mmproj-Qwen3.8-Flash-Next-f16.gguf`, 0.9 GB) (incoai/Qwen3.8-Flash-Next-DFlash2 drafts with `--dflash DIR`: same text, ~79 % accepted, no faster on this laptop's SSD: QUEUE F21.16); runs up to 262,144 tokens, accuracy measured up to a 3.5K-token prompt (KL 0.0143 / 0.0147 (363 tokens); 0.0186 / 0.0177 at 3.5K (QSA); `ARC_FN_PRECISE=1` 0.0127 / 0.0132) |
| `nemochonk` | NemoChonk Nano 95B-A7B (Mistral 5 Nano Preview; unsloth's UD GGUFs, its `mtp-*` drafter and `mmproj-*` next to it) | new, not yet run on every card; three residual streams, a DeltaNet with three updates a token, sparse attention (its trained 2,048 keys), 512 experts (10 active) streamed from the SSD; one int8 pass in every mode (KL 0.003 against f32, 99 % the same top token); its drafter (up to 3 drafts); images (Pixtral's encoder, 2,048 tokens an image at most); it always reasons (low / high / max). Its licence: below |
| `muse-glimmer` | Muse Glimmer 1.5 30B, a dense 28B (Unsloth's UD-IQ4_XS and other quants, ISTA-DASLab's GSQ-RCO files) | since 2026-12-20 on the shared layers, with Qwen's switches; KL 0.0019 against the f32 reference; `reasoning_effort` `low` to `xhigh` sets its thinking; images with its `mmproj`; drafts with its DFlash2 drafter (`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, found next to the model or in a `dflash` folder); splits over several GPUs by tensors (2 to 4) and by layers, with drafting on both |
| `nemotron_h_moe` | Nemotron-Labs Cascade 3 30B-A3B (mradermacher's i1-IQ4_XS in the catalog) | Mamba-2, attention and MoE layers, 128 experts streamed like the 35B's; text only; KL at most 0.001 in its default mode on the IQ4_XS file (a B580, an A770 and a Core Ultra 5 245K's iGPU, up to 2,048 tokens of code and prose); drafts with a DFlash2 drafter |

**NemoChonk's licence** is Mistral's own, the "Mistral 5 Ecosystem Open-Weight License"
([its text](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md), read 2026-12-24).
In short, and the text is what counts: using, changing and passing on the weights is allowed, commercially too, with
the copyright and permission notice kept. Two groups need a licence from Mistral first: those who offer the model to
others as a hosted model service, and companies whose revenue, affiliates included, is above US$1 billion in 12
months. inferzero holds none of its weights: the launchers download unsloth's GGUFs from Hugging Face.

**Fine-tunes of these architectures run as they are.** Checked 2026-11-01: Ornith 1.5 35B-A3B (ornith-ai, MIT; a
Qwen 3.5 MoE fine-tune for coding agents; `ornith-ai/Ornith-1.5-35B-A3B-GGUF` Q4_K_M 21.7 GB with its MTP block, and
its `mmproj`). The catalog lists it with MTP and images, the expert file is written once (20.2 GB, 183 s), and it
answers correctly. On the test laptop: pp512 ~370 tok/s; generation 15.9 tok/s plain, 22.5-22.9 with its MTP block
(71 % accepted), 23.7-24.3 with Qwen3.6's DFlash2 drafter picked up for it (83 % accepted); the server's expert
cache at 131K context 56-61 % (its Q4_K_M experts, 18.8 GiB, are 28 % larger than Qwen3.6's UD-IQ4_XS, so slower
than that one). Smaller quants (AtomicChat: IQ4_XS 18.7 GB, a mixed IQ4_XS / IQ3_S 17.6 GB) keep the MTP block in
a separate `mtp-*.gguf`, which inferzero reads only for Gemma 4: with them, DFlash2 drafts alone. Accuracy (KL
against an f32 reference) not measured for it.

**A dense fine-tune without an MTP block can borrow its base model's** (since 2026-11-21, PR #68 by triblax). Some
Qwen3.5 / 3.8 fine-tunes ship without the `nextn` block that MTP drafting needs. `--mtp-model <base model .gguf>`
(runz and serverz) takes the block from the base model's GGUF, e.g. the Qwen3.8 27B's for a 27B fine-tune. The
block is taken only when the two match: the same architecture, width, layer count, expert count, attention heads,
head sizes, FFN width and vocabulary. Drafts are verified, so the output stays the fine-tune's own. How many drafts
are accepted depends on how far the fine-tune moved from its base.

Weight types: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`,
`IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` (mixed per tensor, e.g. Unsloth dynamic or ISTA-DASLab GSQ-RCO quants), plus `F32/F16/BF16`
matrices (requantized to Q8_0 at load); GSQ 2-bit experts (`tools/convert_gsq.cpp`); `Q4_0` drafter matrices (requantized to Q8_0 at load). A MoE
model's experts must be in a quantized type: a BF16 MoE GGUF is refused before its expert file is written
(2026-11-17; Inkling 2 is the exception: its files load in every type, BF16 / F16 / F32 experts included, since
2026-11-24). `MXFP8` rows (Unsloth's DeepSeek-V4.1 Engram table) are read on the CPU. `Q4_1`, `Q5_0` and `Q8_1` run on
the GPU in their own form since 2026-11-23 (before: decoded on the CPU to Q8_0; a Q4_1 copy of the Qwen3.5 4B on the
laptop: GPU memory 7.95 -> 6.60 GiB, generation 15.2 -> 22.2 tok/s). `NVFP4` (Unsloth's Inkling 2 Mini experts) is
read exactly per 16 values since 2026-11-24. A file holding `Q8_K`, `TQ1_0` or `TQ2_0` opens, but a weight in those
types stops the load with a message naming the type. AutoRound's INT4 experts (AR4_128) were removed on 2026-12-10.
Since 2026.12.25.01, `Q4_1` and `Q5_1` weights are exact in the modes that run every product twice (Nemotron-H,
Qwen4 and Flash Next outside fast mode), where they were requantized with one scale a block before.


## Gemma 4 31B on a 32 GB laptop (2026-11-02)

The QAT Q4_0 file is 17.7 GB of weights:
- 60 layers;
- sliding layers with 16 kv-heads of 256;
- global layers with 4 kv-heads of 512 and K shared as V.

It runs as the 12B does: two int8 passes, float attention. Measured on a 536-token code prompt against the f32
reference:
- KL 0.00000 in the prompt path (max 0.00003) and the decode path (max 0.00007);
- the top token agrees 536 / 536.

Speed:
- generation 3.1-3.6 tok/s, ~91 % of the bandwidth; 7.8 tok/s with its Unsloth drafter in the server (2.2x, the
  same text);
- a 2K prompt at ~48 tok/s.

One int8 pass (`ARC_G4_ONE=1`, a test switch) reaches 75.6 tok/s on prompts, but its KL is 0.0103 (max 0.45, top
token 514 / 536), too close to the limit for a default.

What limits it is memory, not speed. Its float sliding-window rings take ~1.2 MB per token, so it gets only a small
context. Engine::plan_tight applies when a dense model's weights fill more than 85 % of an iGPU's share:
- part of the weights go into host memory (the same DRAM, read at ~91 % of device memory's speed, bit-identical
  results, generation within 1 %), as much as the RAM free at load beyond the share less 4 GiB allows;
- prompt chunks of 1024 (no slower than 2048);
- sliding-window rings with a margin of one chunk instead of 4096 rows.

With ~25 GB of RAM free that gives 2,048 tokens of context (1,024 with images), down from 4,096 that did not fit. A
first version that ignored the free RAM put 5.3 GiB in host memory, filled the share with context, and left 2 GB of
RAM: generation fell to 1.2 tok/s. More free RAM (fewer programs open) gives it more context, and the context is
planned again at every start.

## About the results table

The README's results at a glance, measured on a Core Ultra 5 125H:

Gemma 26B / 12B rows measured on 2026-10-23 with the laptop on a cooling pad, E4B without it (two runs each
within 1-2 %; a hot laptop measured up to 25 % slower on long prompts). Images: the Gemma 4 26B encoder takes 7.4 s
for a 1,064-token image (12.7 s before 2026-10-24), E4B 3.1 s, Qwen3.5 9B / Qwen3.8 27B ~2.8 s; since 2026-10-27
the Qwen encoders of the dense models run their matrix products on two int8 passes, 22-30 % faster (a 768-token
image 27B 1.26-1.35 s, 9B 1.28-1.30, 4B 0.96-0.97; the 35B and Flash Next keep the f16 encoder).
KL is the divergence of the next-token distributions from the f32 reference (0 = identical); run-to-run int8
rounding noise is ~0.0003. The limit kept for every model and change is KL < 0.015. Flash Next's default since 2026-11-22 is its Precise mode (BF16
hyper-connection, router and PLE rows, two int8 passes everywhere, Q4_K prompt rows with their mins), under it: 0.0033
on 480 tokens of markdown, 0.0073 on 3,584 of prose. Its Fast mode (`--mode fast`, the model `flash-fast`) reads
prompts about 1.7x as fast and reaches 0.0415 on the markdown (0.0109 on the prose). Qwen4 has the same modes; its
default is Balanced since 2026-12-22 (Precise with an int8 KV cache, held under 0.015), and Fast may reach ~0.05 on
markdown and code. Flash Next takes Balanced too; its KL with it is not measured yet.
How each number was measured, every change with its before and after, and the consistency checks (56 of 56 regression
runs bit-identical): **[docs/before-after.md](before-after.md)**.
