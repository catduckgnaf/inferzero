# The plan calculator: `serverz --plan-for`

What the automatic setup (`--ctx auto`, the launchers' start) would load on GPUs of other memory sizes, without
loading anything. One command, one plan per size:

```powershell
bin\serverz.exe -m C:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --plan-for 8,12,16,24,32 --kind b70
```

```
planned as Arc Pro B70 0xE223, 16 GiB, RAM 31.71 GiB (Windows): a plan only, nothing loaded
  context 114688 tokens (--ctx auto), prompt chunks of 2048 tokens, drafting off
  GPU memory 16.26 of 16.00 GiB: the model and its buffers 2.89, the context's cache 2.78, the experts' cache 8.57, ...
  expert cache 8.57 GiB: 51 % of 16.77 GiB of experts, 5330 slots: 1.70 MB x 5074 (40 layers, 127 a layer); ...
  RAM tier 8.71 GiB (the experts the GPU's cache does not hold); staging 264 MiB in RAM
```

The plans are on stdout; the load's own lines (the `--ctx auto` probes) stay on stderr.

## How it plans

For each size, the server's own load runs as far as its plan:

1. `--ctx auto` chooses the context, the prompt chunk, the drafter and the weights' places, by the same rules as a start
   (the split's, the drafter's, the encoders' reserve, the MoE chunk).
2. One more dry load (`EngineOptions::plan`) with the options chosen sizes the expert cache the way the load does, on a
   cache that is only planned (`Engine::plan_expert_cache`, `zero/engine_stream.h`): the expert file's layout from the
   GGUF (`ExpertStore::layout`), the record sizes and pools (`XCache::plan`), the RAM tier (`xram_size`), the
   segments' buffer, the cache's size (`expert_cache_want`) and pools (`xpools::choose`), the tier fitted to what the
   cache does not hold.

Nothing is allocated on the GPU, launched or built (the test counts the kernel cache's files). The GPU's kind and memory
and the RAM are the planned ones, read where the engine reads its own: `zrt::PlanAs` (the PCI device ID, integrated or
not, 8-lane sub-groups, XMX, 2D block loads), the device's `global_mem`, the Windows budget, and `plat::ram_planned`.
`--ctx auto`'s remembered rows (`ctx-auto.txt`) are neither read nor written.

A Windows build plans Windows and a Linux build plans Linux (the OS is in the first line). On this laptop the plan at
its own size gives what a real load of Qwen4 35B-A3B gives: 131,072 tokens, chunks of 4,096, an expert cache of
11.34 GiB (68 %, 7,074 slots), staging 264 MiB.

## Options

| Option | What it sets |
|---|---|
| `--plan-for 8,12,16` | the sizes, GiB: a card's memory; for an integrated GPU the system RAM |
| `--kind K` | the GPU kind: `b70`, `b60`, `b580`, `a770`, `140t`, `140v`, `b390`, `xe-lpg` (default: this computer's GPU) |
| `--ram GB` | a discrete card's system RAM (default: this computer's) |
| `--plan-ram GB` | the RAM Windows lets the cards map (Task Manager, GPU, "Shared GPU memory"; default: half the RAM). A MoE model's experts kept in RAM and the pinned staging count against it |
| `--trace FILE` | an expert trace (`ARC_XTRACE=file` on a run) replayed through each size's cache |
| `--gpus N` | a tensor split over N cards of that size: GPU 0's share, as `--ctx auto`'s probe (`--split layer` is not planned) |
| others | as for a start: `--mtp`, `--slots`, `--mode fast`, `--ctx N` (that context, not auto), `--mmproj -`, ... |

## This computer's own cards: `--plan-gpus`

```
bin\serverz.exe -m C:\models\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --plan-gpus "0;1;1,0;1,0:layer"
```

One line of JSON, one entry a choice, for the launchers' GPU list. A choice names the cards by the numbers of
`--list-gpus`, the main one first; several share the model by tensors, or by layers with `:layer`.

| Field | What it says |
|---|---|
| `where` | `gpu`: all on the GPU; `ram`: `ram_bytes` of it in RAM; `ssd`: experts are read from the SSD too; `no`: it cannot run, `reason` |
| `busy` | with `no`: only the memory in use now stands in the way; it runs on cards that are free |
| `ctx`, `chunk` | the context and the prompt chunk such a start gets |
| `cards` | the bytes the start takes of each card's memory, the main card first |

- The cards' free memory at that moment counts, so a card another program fills says `no`. `--plan-whole` counts the
  whole memory: for a start that replaces the running server.
- The free RAM counts too, by the load's own rules: one card's experts in RAM grow to what its cache lacks, while a
  layer split's stages share half the RAM free beyond 16 GiB, so a split reads from the SSD sooner.
  `ARC_PP_XRAM=1` (opt-in, each GPU in a context of its own) is not planned: that load can take more RAM than the
  plan says.
- `--gpu-list FILE` takes the cards from a saved `--list-gpus --json`, to test a list without the cards.
- A tensor split gives every card the same share, so it is planned as the card with the least memory.
  Cards of different dies say `no`: only the layer split takes them (a Pro B60 with a Pro B50 is one die).
- Nothing is loaded and no GPU is used. A choice takes about a second.

## Assumptions of `--plan-for`

Said in the lines:

- The RAM free at load is the total less 4 GiB (or a quarter of a smaller RAM).
- Windows' budget for a card is its whole memory: what other programs hold there is not counted.
- The RAM Windows lets the cards map is half the RAM (its usual "Shared GPU memory"), or `--plan-ram`; a split's
  expert tier in RAM is sized from it as on a real start. Before 2026-12-20 it was read from the computer the plan ran
  on: a B60 split planned on a laptop got none.
- An integrated GPU's memory from its driver is a share of the RAM: this computer's share when it is an iGPU, else
  the laptop's (20.4 of 31.7 GiB, 64 %).

## What it prints

- the context, the prompt chunk and the drafter;
- the GPU's memory as the load counts it: the model and its buffers, the context's cache, the experts' cache, the
  snapshots, the encoders' reserve and the driver's share. A load past the GPU's memory is said: the engine's own
  memory line shows it too ("left" below 0);
- weights kept in RAM, if any. That is also the one choice a launcher makes from the GPU's memory: the Windows
  launcher turns drafting off there (`scripts/best-setups.tsv`, `notfit-nomtp`). The other launcher choices go by GPU
  kind and card count, not memory;
- for a MoE model: the expert cache (bytes, share of the experts, each pool's record size, slots and slots a layer),
  the RAM tier and the staging;
- with `--trace`: the trace replayed through each size's pools (`zero/xtrace_replay.h`, as `bench/xtrace_sim`): the
  share of a generated token's experts the cache holds, the experts a token reads from RAM and from the SSD, and the
  prompt's SSD reads. The engine's LRU per pool and its RAM tier (the complement with eviction and the prompt's scan
  rule, the defaults). The cache starts as a load restores a saved state (`XCache::warm_keys`): the trace's starting
  keys put in this plan's pools, then the first experts of every layer. Where the planned run does not draft, the
  MTP head's calls of a trace recorded with drafting are left out (said in a line);
- `refused:` and the reason where the model does not fit, as the start would say it.

## The test

`tests\test_plan_for.ps1` plans every supported model of `serverz --list-models` on the drive of the user's profile
(`-AllDrives`: every drive; `-Models`: those files) for each kind of `-Kinds` (default `b70,xe-lpg`) at each size
(`-Sizes 8,12,16,24,32,48`, an iGPU's `-IgpuSizes 16,32,64`), each run through `bench\gpu_guard.ps1`. It fails on a
missing plan, a refusal after a smaller size planned (or one that is not "does not fit"), every size refused, a MoE
model without its cache's line, a pool with fewer slots than one layer's experts, or a kernel built during the plans.
A size too small for the model, below the first that plans, is a note, as is a plan over the GPU's memory.
