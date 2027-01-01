# Working on inferzero (for coding agents)

Read by Pi, Codex and other agents that load `AGENTS.md`; Claude Code reads it through `CLAUDE.md`. What the
project is: [README.md](README.md). Where things stand and what is next: [QUEUE.md](QUEUE.md) ("Open now" at the top).

## The project in one paragraph

A C++ LLM inference engine for Intel Arc GPUs on Windows and Linux, built on Level Zero, with kernels in OpenCL C:
- `zero/`: the engine;
- `zero/kernels/*.cl`: the kernels;
- `tools/server.cpp`: an HTTP server with a web UI (`webui/index.html`).

It was tuned on a Core Ultra 5 125H iGPU (Xe-LPG: DP4a, no XMX). Discrete Arc B-series cards run it too:
- `zero/gemm/`: the shared GEMM layer: the products' description, the GPU kinds and their defaults, the planner, and
  the strategies (`zero/gemm/strategies/`: the GEMVs, the prompt tile, the f32 products, the MoE experts, the XMX kernels' code) with
  their switches; the remaining switches and defaults per GPU kind (`switches.h`, iGPUs included);
- `zero/mgpu/`: one model over several GPUs;
- `zero/cpu/`: the CPU's shares of a token's work (weights kept in RAM, the expert cache's misses).

Their speed can only be measured by users who have those cards (GitHub issue #4).

## Rules

- **Testing and new models:** [CONTRIBUTING.md](CONTRIBUTING.md) holds the checks:
  - section 2's audit list, run on every change before it is committed: correctness, the logits bit for bit or the KL,
    failsafes, switches and defaults, kernels, both OSes and both PowerShell versions;
  - section 3, for adding a model: what it must support (every weight type, GPU kind, multi-GPU split, memory plan and
    server feature), where its code goes, what not to do, and the order of tests.

  How a change is reviewed and merged: [docs/pull-requests.md](docs/pull-requests.md).
- **Accuracy:** every model's next-token KL against an f32 reference stays at or below **0.015**, with two
  exceptions:
  - speech models stay below 0.01;
  - Qwen4's and Flash Next's fast mode (`--mode fast`, opt-in) may reach ~0.05 on markdown and code; their
    balanced and precise modes stay under 0.015 (what each mode promises, for every model:
    [docs/design-three-modes.md](docs/design-three-modes.md)). A speed change that moves the logits needs a KL check. A change meant to be bit-identical must be
  checked bit for bit (`runz --dump-logits` before and after).
- **Every speed or accuracy change** gets a row in `docs/before-after.md`, measured the same way before and after,
  and a CHANGELOG entry.
- **Where code goes:**
  - multi-GPU code in `zero/mgpu/` and `zero/kernels/tp.cl`;
  - code the CPU runs for the engine (its GEMVs, its expert dot products) in `zero/cpu/`;
  - a GEMM or GEMV's choice (a route, its rows, tile, register file, reads ahead) in the shared layer: the planner and
    its strategy in `zero/gemm/strategies/`, a GPU kind's defaults in its entry, `zero/gemm/kind_defaults.h`; the route
    functions only read the plan;
  - code only for discrete cards or XMX in `zero/gemm/strategies/` and kernel files of its own; a GPU kind's measured
    defaults outside the GEMMs go in `zero/gemm/switches.h`, each kind in a section of its own (until the shared GEMM
    layer's per-kind catalogs replace it);
  - the iGPU path must stay bit-identical when such code is added.
- **Work-group sizes:** a kernel launched without a local size (`run(..., nullptr)`) gets the driver's suggestion
  shrunk until it divides the grid (`zero/clrt.h`), so its group size depends on the data: such a kernel must not
  depend on `get_local_size()` beyond size-agnostic loops (`for (i = get_local_id(0); i < n; i += get_local_size(0))`).
  A kernel whose local memory is laid out per sub-group (`win_all[16]`) gets an explicit size (audit 2026-11-12 #9).
- **Build:** `.\build.ps1 zero\runz.cpp zero\serverz.cpp` (and the other `.cpp` you touched). After any change to
  the engine or kernels, rebuild **both** runz and serverz before testing: a stale serverz looks like a crash.
- **Before any GPU test:** list running `serverz` / `runz` processes (`Get-Process serverz,runz`); a user's server
  running at the same time caused device-lost errors. On the laptop every GPU test runs through
  `bench\gpu_guard.ps1 -TimeoutS N -- program args` (a hung kernel froze its screen, 2026-11-23); after one hang, no
  GPU work until a restart ([docs/gpu-failsafe.md](docs/gpu-failsafe.md)).
- **Multi-GPU without several GPUs:** `ARC_TP_SIM=1` runs a split model's shards on one GPU (correctness only, not
  speed).
- **Messages on stderr** go through the log (`src/log.h`, [docs/logging.md](docs/logging.md)): `LOG_ERR / LOG_WRN /
  LOG_INF / LOG_DBG`, not `fprintf(stderr)`; a line a program reads (`progress:`) through `zlog::raw`. Off in runz and
  the tools, which print as before.
- **Temporary files** (scripts, logs, test outputs) go in a temp folder, never in the repository. Never commit
  `tests/data` recordings. Never delete model files (`.gguf`).
- **Shell:**
  - no heredocs: write a `.ps1` / `.sh` or message file and run that;
  - long runs in the background with a log file;
  - PowerShell that writes text uses `[IO.File]::WriteAllText($p, $s, (New-Object Text.UTF8Encoding $false))` with
    explicit "`n" line ends, and reads with `-Encoding UTF8` (Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI).
- **No Python anywhere in the repository** (the user, 2026-11-21): tools in C++, PowerShell or bash. Every `.ps1` works
  in Windows PowerShell 5.1 and PowerShell 7 (`tests/test_ps_compat.ps1` checks both).
- **Git:** commit and push only when the user asks. Commits use the GitHub noreply address, with no co-author
  trailer (no `Co-Authored-By:` line for an AI or anyone else; the user, 2026-11-07).
- **Docs** are Markdown in English, in plain words. (The user chats in Indonesian.)

## Map

| | |
|---|---|
| `zero/engine.h` | the Engine class: forward passes, dispatch; parts included in its body: setup `engine_setup.h`, `engine_load.h`, `engine_alloc.h`, `engine_stream.h`; slots `engine_slots.h`, `engine_sessions.h`, the shared attention's rings `engine_rings.h`; the server's long prompts `engine_prompt.h` (how they are cut into calls: `src/prompt_plan.h`); layers `engine_qwen.h`, `engine_moe.h`, `engine_drafters.h`, `engine_flashnext.h`, `engine_ds41.h` (DeepSeek-V4.1), `engine_glimmer.h`, `engine_nanbeige.h` and `engine_spark.h` (Muse Glimmer's, Nanbeige4.3's and Spark-X2.6's descriptions: the shared layers run them), `engine_inkling.h` + `engine_dspark.h` (Inkling 2 and its drafter), `engine_nemotron.h` (Nemotron-H: Mamba-2, one mixer a layer), `engine_nemochonk.h` + `engine_streams.h` (NemoChonk and its residual streams), `engine_h8.h` (the H8 prompt GEMMs); the experts' gate / up decoded once a segment `engine_moe_seg.h` (opt-in); the residual's outlier channel kept exact `engine_outch.h` (opt-in); the sampled token's logits compacted on the GPU `engine_compact.h` |
| `zero/gemm/` | the shared GEMM layer: `gemm_op.h` (a product, its routes, the plan's parameters, the activation bytes), `kind.h` / `kind_defaults.h` (the GPU kinds and each one's defaults, the attention's included), `catalog.h`, `accuracy.h` (the int8 passes a model needs, and the routes refused below them), `modes.h` (the three modes, `ARC_FN_PRECISE`: a model's kind and a mode give its K/V cache, passes and expert form), `attn_plan.h` (the Qwen models' attention plan: `plan_attention`, `ARC_ATTN_PLAN`), `moe_plan.h` (the experts' plan) and `expert_types.h` (which expert weight types take which tile), and parts of the Engine class: `layer.h` (`linear`, `linear_gu`, `experts`, `gemm_run`, the planner `plan_dense`, the check mode), `strategies/gemv.h` (one token, 2-8 rows, gate + up: their rules, switches, plans and route functions), `strategies/tile.h` (the prompt chunk's W8 tile), `strategies/f32.h` (the f32 / BF16 products: HC mixers, PLE, the f32 router, `gemm_ab`), `strategies/expert.h` (a MoE layer's experts: the plan `plan_experts`, the per-tile kernels, `moe_rg`, `moe_gemm` and its kernel), `strategies/attn.h` (the attention plan's Engine side: `attn_plan`, `attn_route`, its `ARC_GEMM_PLAN` line), `strategies/expert_xm.h` (Qwen4's experts with one scale a row from turned records, `ARC_MOE_XM`), `strategies/mixer_xm.h` (its mixers in 16-bit floats, `ARC_HC_XM`), `strategies/gdn_xm.h` (the DeltaNet of a prompt chunk in blocks of 16 tokens, `ARC_GDN_XM`), `strategies/mixer.h` (Qwen4's mixers in prompt chunks: the up projection and the gated mean in one launch, `hc_upmix`), `strategies/attn_float.h` (the float attention of Qwen3 dense and Nemotron-H; its plan `float_attn.h`), `strategies/f16.h` and `strategies/vit_attn.h` (the encoders' products and attention), `strategies/ink_attn.h` (Inkling 2's prompt attention on XMX) |
| `zero/gemm/`: defaults and XMX | the per-GPU-kind defaults outside the GEMMs and the XMX code, parts of the Engine class too: `switches.h` (the remaining switches and their defaults for every GPU kind, iGPUs without XMX included; the Arc 140T preset, attention on XMX, the f16 GEMM), `strategies/h8_wide.h` (the wide-tile H8 GEMM), `strategies/expert_x.h` (the MoE expert GEMM on XMX), `strategies/w8_wide.h` (the W8 tile on 8-lane XMX in wide tiles) |
| `zero/mgpu/` | one model over several GPUs: `engine_tp.h` (`TpEngine`, the shards' threads, the sums and their failsafes), `engine_tp_shard.h` (what a shard holds), `tp_rules.h` (how each block kind's weights divide: the split rules as data), `tp_mirror.h` (the server's calls mirrored on every shard), `engine_tp_draft.h` (the tensor split's MTP draft step), `tp_sysman.h` (the cards' free memory in the plans); `engine_pp.h` (the layer split: a stage a GPU) |
| `zero/cpu/` | the CPU's shares, parts of the Engine class too (but `cpu_experts.h`): `engine_hostcpu.h` (one token's GEMV of a matrix kept in RAM, `ARC_HOST_CPU`), `engine_xcpu.h` (one token's expert-cache misses, `ARC_XCPU`), `cpu_experts.h` (the AVX2 dot products on an expert's GGUF blocks) |
| `zero/kernels/ops*.cl` | non-GEMM kernels in parts (`KernelParts`, `zero/clrt.h`): `ops.cl` norms / DeltaNet, `ops_attn.cl`, `ops_attn_g.cl`, `ops_vit.cl`, `ops_flashnext.cl`, `ops_dflash.cl`, `ops_gdn.cl` (chunked DeltaNet), `ops_mamba.cl` (Mamba-2), `ops_ds41.cl` (DeepSeek-V4.1), `ops_inkling.cl` (Inkling 2); `gemm/tile.h.cl`, the shared tile functions (the online softmax's step, P's packing, the DPAS products and their emulation), a part in front of `ops_attn.cl` and put in front of `attn_x.cl`, `attn_fx.cl` and `gdn_x.cl`; `decode.cl` + `decode_moe.cl` likewise; a kernel builds from its part and the ones before. GEMMs: `gemm.cl` (DP4a and 16-lane XMX), `moe.cl` (expert routing and tiles), `moe_one.cl` (the experts with one scale a column and token), `moe_xe.cl` / `moe_xm.cl` (Qwen4's with one scale a row, 16-lane XMX, `ARC_MOE_XM`), `hc_xm.cl` (its mixers in 16-bit floats, `ARC_HC_XM`), `tp.cl` (the multi-GPU sums). XMX kernels in files of their own: `gemm_x8.cl` (8-lane XMX: the 140T, Alchemist), `gemm_xw.cl` / `gemm_xw8.cl` (the wide-tile H8 GEMM, 16 / 8 lanes), `h8.cl` + `rot.cl` (H8's rotation; `rot.cl` is put in front of `h8.cl`, `decode.cl` and `ops.cl` for the H8R kernels), `gdn_x.cl`, `gdn_xm.cl` (the DeltaNet in blocks of 16 tokens), `attn_x.cl` (put in front of the ops parts for `attn_q8`), `attn_fx.cl` (the prompt attention as flash attention), `ink_attn_x.cl` / `ink_attn_x8.cl` (Inkling 2's, 16 / 8 lanes), `f32_x.cl` (the f32 products), `moe_xw8.cl` (the expert tiles, 8 lanes, wide), `gemm_x16.cl`, `vit_x.cl` (the encoders' f16 product and attention), `hc_x.cl` (Qwen4's `hc_upmix`, XMX or DP4a). Speech: `whisper.cl`, `asr.cl` |
| `zero/encoder.h` | the image and audio encoders' transformer layers, written once; each encoder's own file (`zero/vision_*.h`, `zero/audio_*.h`) holds its description and what differs |
| `zero/clrt.h` | the OpenCL-style calls on Level Zero (kernels compiled through OpenCL, cached in `%USERPROFILE%\.inferzero\kernels`) |
| `zero/xcache.h`, `zero/expert_store.h` | MoE experts: the expert file on the SSD, the RAM tier, the GPU cache; `zero/xtrace_replay.h` replays a route trace (`ARC_XTRACE`) through the cache's LRU, for `bench/xtrace_sim.cpp` |
| `zero/runz.cpp` | CLI: `--bench-pp`, `--dump-logits`, `--perplexity`, `--kl-ref`, `--gpus`; `runz --help` |
| `src/log.h`, `src/platform*.h` | the log ([docs/logging.md](docs/logging.md)); files, sockets and child processes on Windows and Linux |
| `src/logits_scan.h` | one pass over a logits row on the CPU, in AVX2: the first maximum, the sum of exponentials, the k largest |
| `tools/ref_forward.cpp` | the f32 CPU reference used for KL |
| `tools/server_plan.h` | `serverz --plan-for`: what `--ctx auto` would load on GPUs of other sizes and kinds, nothing loaded ([docs/plan-for.md](docs/plan-for.md)); `--plan-gpus`: the same for this PC's cards |
| `tools/server_gpus.h` | `serverz --list-gpus`: this computer's GPUs for the launchers' list ([docs/launcher-design.md](docs/launcher-design.md)) |
| `tools/server_live_chats.h` | the web UI's chats on several devices at once |
| `docs/before-after.md` | every change with its numbers; `docs/tuning.md`: every switch and its default per GPU kind, how to sweep a GPU, what helped and what did not |
| `docs/multi-gpu.md` | split models: design, failsafes, switches, what users measured |
| `docs/architecture.md`, `docs/linux-port.md` | how the engine works and the source layout; the Linux port |
| `bench/` | `gpu_sweep.ps1` / `.sh` (every setting, tile and drafting mode on any GPU, the attention plan at depth, with per-kernel profiles), `f33_sweep.ps1`, `website_bench.ps1` / `.sh`, `gpu_bench.cpp`, `xw_peak.cpp`, `pp_kit.cpp` (new forms of two prompt kernels, the DeltaNet's and the expert tiles', timed without a model on 16-lane XMX cards), micro-benchmarks; `task_gen.cpp` / `task_run.cpp` / `task_score.sh` (generated coding tasks: made, asked, scored in a closed box, [docs/design-task-tests.md](docs/design-task-tests.md)) |
| `docker/` | `Dockerfile`, `compose.yaml`, `kubernetes.yaml`, `entrypoint.sh`: the server in a container on Linux (run on Unraid; Kubernetes not tested yet) |
| `build.sh`, `zero-launcher.sh` | the Linux build and the terminal launcher (bash only) |

Measurements from users' cards are in the attachments of GitHub issue #4: read them before concluding how a path
behaves on a B60. For example, the logs show "XMX on for the prompt GEMMs".
