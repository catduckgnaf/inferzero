# Contributing to inferzero

inferzero is far from what Intel's GPUs can do. On every card we have measured, prompt processing and generation
leave a large share of the hardware unused, and the cards and setups we have never seen are the biggest unknowns.
Help of two kinds moves it most: **measurements from your hardware** and **code**.

## Where the speed is still missing

From owners' runs (details in [docs/tuning.md](docs/tuning.md) and
[docs/before-after.md](docs/before-after.md)):

| Hardware | Where it stands (December 2026) | What helps most |
|---|---|---|
| Arc Pro B70 | Qwen4 35B-A3B writes code at 142 tok/s (fast mode, MTP); the goal is 200 | runs of new releases, with and without a drafter |
| Arc Pro B60 | measured often; the goals for Qwen4 are a 4,000 tok/s prompt (fast mode) and 105 tok/s without a drafter | runs with a switch and without it, in turns |
| Arc B580 / B570 / Pro B50 | mixture-of-experts models larger than the card wait for copies of their experts | runs with such models, on PCIe 3, 4 and 5 |
| Arc A770 / A750 / A580 / A380 | an A770 reads a 4K prompt on the 27B at about 2,050 tok/s; the goal is 2,200 | the A750, A580 and A380, and Windows against Linux |
| Core Ultra iGPUs with XMX (140T, 140V, B390) | tuned from a few owners' runs | every laptop: power limits and memory differ |
| Core Ultra iGPUs without XMX (Meteor Lake, Arrow Lake-S) | tuned on one Core Ultra 5 125H | other processors with more or fewer cores |
| Iris Xe / UHD (11th-13th gen Core) | the prompt is behind llama.cpp's Vulkan on the one laptop compared | kernel work: these GPUs have small registers and no XMX |
| Several GPUs | the tensor split wants cards of one kind; drafting on a split is partly done; on Windows the sums go through host memory | runs on 2, 3 and 4 cards, and on slow PCIe slots |

The open work, in order, is in [QUEUE.md](QUEUE.md) ("Open now" at the top) and
[docs/plan-2026-11-30.md](docs/plan-2026-11-30.md).

## 1. Measure on your hardware (no code needed)

This is the most useful thing most people can do: we can only tune for a card someone has measured.

1. Download the latest release ([Windows zip or Linux tar.gz](https://github.com/rizagp/inferzero/releases/latest))
   **and its kit** (`inferzero-<version>-kit-win64.zip` or `-kit-linux-x64.tar.gz`, from the release after 2026.12.18.03): unpack the
   kit over the release's folder. It holds the test tools, the contributor kit's scripts and the sources. Then get a
   model with the launcher (or `setup.cmd`). Close the server or anything else using the GPU.
2. Run the contributor kit. On Windows, open the release folder, type `powershell` in File Explorer's address bar and
   press Enter, then run (with your model's path):
   ```
   powershell -ExecutionPolicy Bypass -File bench\contrib_kit.ps1 -Model C:\models\your-model.gguf
   ```
   On Linux, from the release folder in a terminal: `bash bench/contrib_kit.sh --model ~/models/your-model.gguf`.
   It writes a file named `inferzero-kit-<date>.txt` in the folder, with user and computer names and paths taken out.
   With more than one card, add `-Device 0`, `-Device 1` and so on (`--device N` on Linux), one run per card.
3. Several cards running one model: run these one after another, twice each, alternating, and copy the lines with
   tok/s (`--gpus 3` and `--gpus 4` too if you have the cards; `bin/runz` on Linux):
   ```
   bin\runz.exe C:\models\your-model.gguf --gpus 2 --bench-pp 4096 --n 128
   bin\runz.exe C:\models\your-model.gguf --gpus 1 --bench-pp 4096 --n 128
   ```
4. Post the file in your card's thread, with the card, OS, driver and release, and anything unusual (a VM, a
   container, other programs on the GPU). One thread per card kind: [#121](https://github.com/rizagp/inferzero/issues/121)
   Pro B60, [#122](https://github.com/rizagp/inferzero/issues/122) Pro B70,
   [#123](https://github.com/rizagp/inferzero/issues/123) B580 / B570, [#124](https://github.com/rizagp/inferzero/issues/124)
   Pro B50, [#125](https://github.com/rizagp/inferzero/issues/125) Alchemist (A770, A750, A580, A380),
   [#126](https://github.com/rizagp/inferzero/issues/126) B390 / Panther Lake,
   [#127](https://github.com/rizagp/inferzero/issues/127) 140T / Arrow Lake-H,
   [#128](https://github.com/rizagp/inferzero/issues/128) 140V / Lunar Lake,
   [#129](https://github.com/rizagp/inferzero/issues/129) Meteor Lake and other Xe-LPG iGPUs,
   [#130](https://github.com/rizagp/inferzero/issues/130) Iris Xe / UHD, [#131](https://github.com/rizagp/inferzero/issues/131)
   several cards (step 3). Bugs and crashes go in an issue of their own.

**Accuracy on real work:** the coding task tests show whether a faster mode still solves the task. Your card writes the
answers, we build and test them: [docs/task-tests.md](docs/task-tests.md).

**A real long prompt (up to 1M tokens):** `tests\needle.ps1` builds a prompt of real text from the sources, hides 10
codes at depths from the first to the last 1 %, asks the server for each and reports which were found, with the
prompt's speed, generation's speed at that depth and the memory used. It is the correctness check at lengths no f32
reference reaches:
```
powershell -ExecutionPolicy Bypass -File tests\needle.ps1 -Model C:\models\your-model.gguf -Tokens 1048576 -Gpus 2
```
`bench\long_ctx.ps1 -Text FILE` times prompts and generation at several depths on real text
(`tests\needle.ps1 -Tokens 262144 -WriteText FILE` writes one).

Don't set `ARC_GEMM_SHARED` or use the kit's `-Shared` unless a test ask says so. When a switch is asked for in a
thread, a run with it and one without, alternated, is worth more than a single number.

A mixture-of-experts model that doesn't fit on the card is measured on a real text, as `--bench-pp` alone uses few of its
experts ([why](docs/tuning.md#15-the-benchmarks-prompt-uses-few-experts-17-december-2026)):
`--bench-pp 4096 --n 128 --text-file zero\kernels\decode.cl`, in releases after 2026.12.16.06.

## 2. Code

The engine is C++20 on Level Zero, with kernels in OpenCL C. Start with [AGENTS.md](AGENTS.md): the rules every
change follows, and a map of the source. [docs/coding-standards.md](docs/coding-standards.md) says how the code is
written (layout, switches, kernels, comments, scripts, tests), so a pull request reads like the rest of the engine.

**Build.** Windows: Visual Studio Build Tools (C++), then `.\build.ps1 zero\runz.cpp zero\serverz.cpp`. Linux: g++ 13
or newer, then `./build.sh` ([docs/install.md](docs/install.md)). Rebuild both runz and serverz after any change to
the engine or the kernels.

**The rules a change is held to:**
- **Accuracy.** Every model's next-token KL against the f32 reference (`tools/ref_forward.cpp`, `runz --kl-ref`) stays
  at or below 0.015 (speech models below 0.01). The opt-in fast mode of Flash Next and Qwen4 (`--mode fast`) may reach
  about 0.05 on markdown and code. A change meant to give the same results is checked bit for bit: `runz --dump-logits`
  before and after, the files identical.
- **The shared design comes first** ([docs/design-shared-gemm.md](docs/design-shared-gemm.md)). Matrix products,
  experts and attention are moving into one shared layer, `zero/gemm/`, so a gain reaches every model that uses it:
  - how a product or an attention runs (its route, rows, tile, registers) is chosen by the planner and its strategy in
    `zero/gemm/strategies/` and by the attention plan, not in a model's file;
  - a GPU kind's measured defaults go in its entry, `zero/gemm/kind_defaults.h`.
- **Other code has its place:** multi-GPU code in `zero/mgpu/`, the CPU's shares in `zero/cpu/`, XMX code in
  `zero/gemm/strategies/` and kernel files of its own. The other GPU kinds must stay bit-identical.
- **Every speed or accuracy change** gets a row in [docs/before-after.md](docs/before-after.md) (measured the same way
  before and after) and a CHANGELOG entry. A new switch starts opt-in until a card measures it faster.
- **Memory:** extra VRAM or RAM only opt-in or from the room left free at load, and the load log says what it took.
- **No Python in the repository:** tools are C++, PowerShell or bash.

**Good places to start:**
- the issues labelled [help wanted](https://github.com/rizagp/inferzero/labels/help%20wanted);
- a kernel on a card you own: `bench/` has micro-benchmarks for the GEMMs (`xw_peak`), the GEMVs (`gemv_bench`),
  attention (`attn_bench`) and memory (`bw_bench`); `gpu_sweep.ps1` / `.sh` sweeps every setting and tile with a model;
- Linux: the port works headless (`serverz`); packaging for more distributions, and the Docker / Kubernetes files in
  the repository, are untested by us;
- the web UI (`webui/index.html`, one file) and the launchers (`scripts/`).

**Audit your change before each commit.** We review every pull request against this list. Running it yourself first
saves a round trip; most items take a minute on a small change.
- **Style:** `tests\test_style.ps1` passes on the lines you add (length, tabs, messages outside the log). In a fork,
  fetch this repository and pass its main: `-Base upstream/main`. `tests\test_gxx_syntax.ps1` parses the programs
  with g++ in WSL (skipped without it): g++ refuses what MSVC lets through, such as an `int` in a `bool` field of a
  positional initializer.
- **Correctness:**
  - real bugs: wrong conditions, off-by-one, out-of-bounds reads or writes, integer or size overflow (`int` against
    `size_t`, 32-bit counters on a server that runs for weeks), races between threads or between GPU command lists;
  - context and memory math: buffer sizes, the memory plan, `--ctx` and chunk sizes, and what a new buffer adds to
    VRAM or RAM;
  - **the logits:** with your switch off, the dump is bit for bit the same as before (`runz --dump-logits`, the files'
    hashes equal), and a switch meant to give the same results is checked the same way with it on;
  - **a generation or drafting check uses real text**, not `--bench-pp`'s tokens: `--text-file` with
    `tests/draft_prompt_code.txt` and `tests/draft_prompt_story.txt`. With `--mtp`, its "MTP:" line shows drafts
    both accepted and refused: a text that repeats itself accepts them all and never takes the roll-back;
  - **where your switch changes the numbers**, the accuracy against the f32 reference (`tools/ref_forward.cpp`,
    `runz --kl-ref` and `--kl-decode`), token by token over a few hundred positions of a prompt and a generated answer:
    - the mean KL at or below 0.015, with the max reported;
    - the same top token at 98 % or more of the positions, leaving out the reference's own near-ties (its top two
      within 0.08 nats; the tools print both shares);
    - the greedy text the same as before over the first tokens, or the first position where it differs and why;
    - the tools a model calls, for a model with tool calls: `tests/test_tool_choice.sh` (bash, curl, jq) asks 40
      questions with the old form and the new one. The KL is a mean over ordinary text and can miss a shift in the one
      token that picks the tool (issue #344). `WORSE` holds the merge until both forms are compared with the f32
      reference on the questions it names.
- **Failsafes and robustness:**
  - **failsafe:** what happens when a GPU hangs, a wait times out, one GPU of a split fails, or the driver lacks a call
    or extension. The engine must stop cleanly with a message, never hang or give wrong answers;
  - **try / catch** around allocations, driver calls and file reads that can fail, and the state they leave behind;
  - **guards** on every input and switch value (ranges, null pointers), and a clear refusal for GPUs, models or
    options the change doesn't support;
  - **memory leaks:** every buffer, event, kernel and command list freed on every path, the error and early-return
    paths included;
  - **no state left behind:** a start-up check or a test switch leaves the engine exactly as it found it.
- **Switches and defaults:**
  - a new switch is off by default until a card measures it faster, and on or off where the docs say;
  - a new switch is in the lists: run `scripts\gen-switch-list.ps1` and `scripts\gen-switch-registry.ps1`, then
    `tests\test_switch_list.ps1` and `tests\test_switch_registry.ps1` pass;
  - its start line shows when it is in use, and the log says when it is set but left out (for example when a load-time
    check takes another path);
  - every caller of a changed default is checked, and the other GPUs and models stay unchanged;
  - a gain on a discrete card goes to the iGPUs with the same XMX in the same change, on by architecture and without
    waiting for a timing: Alchemist's to the Arc 140T / 130T, the B-series' to the 140V / 130V and the B390 / B370
    (`kinds_xmx8` / `kinds_xmx16`, `zero/gemm/kind_defaults.h`). If it cannot, the change says why. A gain that needs no
    XMX is tried on an iGPU without it (Meteor Lake, Arrow Lake-S) too, and is on there where it measures faster;
  - your measured runs show the switch's start line, so each number is known to come from the path you meant.
- **The plans' unit tests** (no GPU, seconds; `build.ps1 tests\test_x.cpp` or `./build.sh test_x`, then run it):
  `test_attn_plan`, `test_gemm_kind`, and `test_float_attn` / `test_accuracy` where the tree has them, before every
  merge. A default changed in `zero/gemm/` changes its expectation there in the same commit.
- **Kernels:**
  - a kernel launched without a local size (`run(..., nullptr)`) must not depend on `get_local_size()` beyond
    size-agnostic loops;
  - no barriers in divergent control flow;
  - a new kernel has its row in [docs/routes.md](docs/routes.md) (`tests/test_route_table.ps1`, which also finds a
    removed kernel that is still asked for by name). After removing one, `gemm_check --quick` starts on a small model;
  - local memory sized for an explicit work-group size;
  - register spills counted (ocloc 26.40, `tools/kernel_isa.sh`, for DG2 and BMG) and named in the description; a form
    that spills is fine where it measures faster ([docs/spills.md](docs/spills.md), "The rule");
  - a kernel with the split DPAS (dpasw, Alchemist and the 140T / 130T) has its line in `tests/test_dpasw_pairs.sh`,
    which fails where the compiler turned the fused pair off;
  - **no more kernel launches than the budget:** `tests/test_launch_budget.ps1` (on Linux
    `tests/test_launch_budget.sh`, the same checks and rows) passes on your card's rows
    (`tests/launch_budget.txt`: a generated token's launches and a 512-row prompt chunk's, per model, and one count for
    each feature: a picture, 30 s of audio, Whisper, the drafters' drafts and checks, a card of each split, several chats
    at once, a prompt that reads experts, the modes; `-Feature KEY` / `--feature KEY` runs one). A count above its
    row fails (OVER): a launch was added, and a generated token's launches cost time on the B-series even when its
    kernels are tiny. A count below its row is a gain: lower the row in the same commit;
  - a change to `zero/mgpu/` or to what a shard holds: `tests/test_split_sim.cpp` prints ALL OK (a small one-mixer
    model over 2, 3 and 4 simulated GPUs against one).
- **Platforms and text:**
  - Linux and Windows build and behave alike;
  - every PowerShell script works in Windows PowerShell 5.1 and PowerShell 7 (`tests/test_ps_compat.ps1`), and every
    bash script works under `set -euo pipefail`;
  - comments that the change makes wrong or obsolete are updated;
  - messages go through the log (`LOG_ERR` / `LOG_WRN` / `LOG_INF`, [docs/logging.md](docs/logging.md)), not
    `fprintf(stderr)`.

**Pull requests.** [docs/pull-requests.md](docs/pull-requests.md) says how a change gets in:
- an issue first for anything beyond a small fix;
- one topic per pull request, rebased on `main`;
- what the description must hold (the template asks for it): accuracy, speed measured A B B A, the start lines, spills,
  what wasn't tested;
- how it's reviewed, and what doesn't merge.

We merge after checking the results on the hardware we have, and rewrite the CHANGELOG and docs text in the project's
own format, so don't spend time polishing those; the credit stays yours in the CHANGELOG and the commit.

## 3. A new model

A model in inferzero is more than its forward pass. It runs on every Intel GPU kind the engine supports, from every
weight type the engine reads, on one GPU or split over several, behind the server's features. A new model has to do
all of that before it is listed. This section says what that means, where the code goes, and how it is checked.

**A new model is held to section 2 as well.** Every pull request of it runs the audit list above (correctness,
failsafes and robustness, switches and defaults, kernels, platforms and text) and meets its accuracy rules, on top of
the checks below. [docs/pull-requests.md](docs/pull-requests.md) says how it is reviewed and merged.

### 3.1 Before any code: an issue

Open an issue, not a pull request. In it:
- **the model and why:** how it does against the models inferzero already runs, in real use (coding, reasoning, tool
  calls) rather than only benchmark tables. We decide on quality first: LFM2 (#94) was fast but weaker in use and
  wasn't taken;
- **its graph's source:** where the forward pass is defined (for example llama.cpp's `src/models/<name>.cpp`), and
  the GGUF files people use (the quantizations, the uploaders);
- **what is new in it** against the models here: a layer type, an attention form, an activation, routing;
- **who will test it, and on which cards.** We develop on one laptop with an integrated GPU, so much of a new model's
  testing rests on you and other owners. A model too large for that laptop can't be checked here at all.

Wait for a yes on the issue. A model that differs only in sizes from one inferzero runs (a new Qwen3.5 dense size)
may need no engine code at all: say so in the issue.

### 3.2 What a model must support before it is listed

Each item is checked by the reviewer before the merge. A model may be developed in stages on its branch (3.5),
but it merges only when every row holds, or the issue records an agreed exception with its reason.

#### Weight types

Every type the engine reads today (`src/quants.h`, `is_w8_type`), on every matrix of the model:
- **K-quants:** Q2_K, Q3_K, Q4_K, Q5_K, Q6_K;
- **i-quants:** IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL;
- **block types:** Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_0;
- **4-bit floats:** MXFP4, NVFP4;
- **packed formats:** the GSQ 2-bit experts;
- **plain floats:** BF16, F16 and F32 matrices, which go through Q8_0 or stay f32 where the engine keeps them.

Through the engine's matrix calls, these come for free: a model that calls `linear` gets every type and
every GPU path below. What has to be checked is the model's own steps around them, on the files people actually use.
Test at least the uploaders' common mixes (unsloth's UD-Q4_K_XL / UD-Q8_K_XL, bartowski's or ggml-org's Q4_K_M /
IQ4_XS / Q8_0), and one file per type family the model's own kernels touch.

#### GPU kinds

The model runs on each, with the engine's default path there. Each kind is tested on a contributor's card when we
don't have it (3.5):

| Kind | Examples | What differs |
|---|---|---|
| Xe-LP iGPU | Iris Xe, UHD (Tiger / Alder / Raptor Lake) | DP4a, no 256-register mode (watch for spills) |
| Xe-LPG iGPU | Core Ultra 100 (Meteor Lake), 200S (Arrow Lake-S) | DP4a; H8 on for Qwen3.5-type dense models |
| Xe-LPG Plus | Arc 140T (Arrow Lake-H) | 8-lane XMX, its own preset |
| Xe2 / Xe3 iGPU | Arc 140V (Lunar Lake), B390 (Panther Lake) | 16-lane XMX, H8 from 256-token chunks |
| Alchemist | A770, A750, A580, A380 | 8-lane XMX, `dpasw`, `ARC_BATCH` lists |
| Battlemage | B580, B570, Pro B50 / B60 / B70 | 16-lane XMX, H8, the wide-tile GEMM |
| Data Center | GPU Max, Flex | a few defaults of their own (`xehpc_on`); must load and run correctly |

#### One model over several GPUs

- **Tensor parallel** (`--gpus N`, same cards): N = 2, 3 and 4. Every new tensor of the model is split by a rule of
  its block kind in `zero/mgpu/tp_rules.h` or stays whole on every shard; no if-chain of names in the model's file.
  Its sums go through `tp_sum_into` (`tp.cl`), into whatever buffer the block reads the whole output from.
- **Layer split** (`--gpus N --split layer`): whole layers per GPU, including **unlike cards** (a B60 next to a B70, an
  A770 next to a B580), where tensor parallel is refused.
- **Without several GPUs:** `ARC_TP_SIM=1` runs every shard on one GPU, for correctness. It's how a contributor with
  one card checks both splits. A split's logits are compared with one GPU's: bit for bit where the sums keep their
  order, else by KL.

#### Memory plans

- **Decoded weights resident, decoded just in time per chunk, and part of the weights in host memory** (the plans the
  engine picks by the GPU's memory; `--budget`, `ARC_HOST_WEIGHTS_GB` to force them).
- **`--ctx auto`:** the model's per-token cache size (`ctx_bytes`, `zero/engine_slots.h`) is exact, so the automatic
  context fits on 6 GB to 32 GB cards and on iGPUs.
- **Mixture-of-experts models:** the expert file on the SSD, the RAM tier, the GPU's expert cache, CPU experts
  (`ARC_XCPU`) and the OS file cache rule (`ARC_XBUF`). Never steer routing toward cached experts or skip experts.

#### Server features

- **Several conversations at once** (`serverz --slots N`, batched decoding): `runz --bench-batch N` says the batched
  logits equal each conversation run alone.
- **Prompt cache and saved sessions:** a snapshot restored gives the same next tokens (`runz --snap-test`).
- **Drafting** where the model has a drafter or MTP head: MTP, DFlash2, DSpark, copy drafting. The greedy text with
  drafting equals the text without it.
- **Vision and audio** where the model has encoders: the next section.
- **The chat template, tool calls and thinking** (`--think-budget`), through the OpenAI API and the web UI.
- **The launchers and the model catalog** (`tools/server_catalog.h`, `scripts/model-catalog.ps1`, `zero-launcher.sh`):
  the model is listed, downloads, and starts with the right defaults.

#### Encoders: vision, audio, speech

A model that reads images, audio or speech brings an encoder: a projector file next to the model (`mmproj-*.gguf`),
or a speech model of its own. The ones here are:
- **vision:** Qwen3-VL's ViT (`zero/vision_qwen3vl.h`), Muse Glimmer's (`zero/vision_glimmer.h`) and Inkling 2's
  (`zero/vision_inkling2.h`);
- **audio:** Qwen3's (`zero/audio_qwen3a.h`);
- **speech:** Qwen3-ASR (`zero/asr_qwen3.h`) and Whisper (`zero/whisper_engine.h`).

Their kernels are `ops_vit.cl`, `asr.cl` and `whisper.cl`. A new encoder, or a new model using an existing one, must
support:
- **Every GPU kind** of the table above, and every type the projector files come in (F16, BF16, Q8_0, F32).
- **Several GPUs.** On a split model (`--gpus N`, also `--split layer`) the encoder loads on one GPU, the one with the
  output head, and encodes each picture once; its rows reach the other GPUs through host memory
  (docs/multi-gpu.md; Qwen3.5 / 3.6 / 3.8, Qwen4 and Flash Next since 2026-12-15). A new model with an encoder does the
  same, and its answer about a picture is checked on a split against one GPU (`ARC_TP_SIM=1`, both kinds of split). An
  architecture that cannot be split loads on one GPU.
- **The input side,** on Windows and Linux alike:
  - images: decoding (Windows' imaging component, `ffmpeg` on Linux: `src/image.h`), the resize to the encoder's
    grid (`resize_bicubic`, which matches Pillow), the token budget per image (`fit_size`'s minimum / maximum
    pixels), several images per message, and PDFs as pages;
  - audio: decoding (Media Foundation on Windows, `ffmpeg` on Linux: `src/audio.h`), resampling to the encoder's rate,
    the log-mel features, clips longer than the encoder's window.
- **The context:** an image's or a clip's tokens are counted in `--ctx auto`'s plan and in the per-request limits, so
  a message with images never runs out of context halfway.
- **The server:** OpenAI's `image_url` (data URLs and files) and `input_audio`, the web UI's attachments, and the
  prompt cache and sessions with images in them.
- **Accuracy against an f32 reference of the encoder** (`tools/gemma4v_ref.cpp`, `gemma4a_ref.cpp`, `ref_qwen3a.cpp`,
  `ref_whisper.cpp`, from the model's own modeling code):
  - the encoder's output per token: the relative error, its worst token, the lowest cosine;
  - then the text model's KL over the answer with the image or clip in the prompt, within the limits of
    section 2;
  - **speech models below KL 0.01** (AGENTS.md), and silence and noise transcribed as empty text.
- **Speed:** the encoder's time per image or per second of audio, against llama.cpp's `mtmd` on the same file, in
  `docs/<model>.md`.

#### Switches

There are over 400 `ARC_*` switches (`scripts/switches.tsv` lists them all). A model must work with every switch that
applies to the layer types it uses, or the engine must refuse that switch for it at load, with a message naming the
switch. "Works" means correct output: the same as without the switch where the switch promises bit-identical results,
within the KL limits otherwise. `bench/gpu_sweep.ps1` / `.sh` runs the switches with a model; its runs on the model are
part of the review.

### 3.3 Where the code goes

**A new model is built on the shared design** ([docs/design-shared-gemm.md](docs/design-shared-gemm.md)): the shared
calls do the matrix products, the experts and the attention, and the model's file holds only what is the model's own.
The older models are still moving to this design, so the code around it changes: rebase on `main` often. Where a
shared part lacks something the model needs, ask on the issue before writing a separate version.

Inkling 2 Mini is the example for the file's layout (`zero/engine_inkling.h`). Its
attention kernels are its own; for a new model's attention, follow `zero/engine_qwen.h`.

- **`zero/engine_<model>.h`:** the model's part of the Engine class, included inside the class body. Everything that
  is only this model's lives there: its hyperparameters (`load_hparams_<model>`), its weights, and its layer's forward
  pass.
- **One hook per place outside it,** each a short call under the model's flag (`if (hp.<model>) ...`), all of them
  listed at the top of the model's file:
  - the architecture name in `load_hparams` (`zero/engine_setup.h`);
  - `build_kernels` / `load_weights` (`zero/engine_load.h`);
  - `alloc_buffers` (`zero/engine_alloc.h`);
  - `forward` / `run_layer` (`zero/engine.h`);
  - `ctx_bytes` (`zero/engine_slots.h`).

  Nothing else in those files changes.
- **Several GPUs:** the shard's tensors by the rules in `zero/mgpu/tp_rules.h`, its server calls in `tp_mirror.h`, the
  layer split's stage boundaries where the model needs them.
- **Kernels: reuse first.**
  - **Matrix products** go through the shared GEMM layer (`zero/gemm/`): `linear`, `linear_f32`, and `layer_moe` for
    the experts. It chooses the GEMM / GEMV for each type and GPU, XMX and H8 among them.
  - **Attention** takes its route from the attention plan (`attn_route`, `attn_plan`, `attn_note` in
    `zero/gemm/strategies/attn.h`), as `zero/engine_qwen.h` does.
  - **Settings per GPU kind** go in `zero/gemm/kind_defaults.h`; the model's file has no `if` on a GPU kind.
  - **To check it,** `ARC_GEMM_PLAN=1` prints the route of each product and attention. Each should have a catalog
    entry.
  - **Norms, quantization, attention, DeltaNet, and the MoE routing and expert kernels** exist in `gemm.cl`,
    `decode.cl`, `ops*.cl` and `moe.cl`. Read them before writing one.
  - **Only steps no existing kernel covers** (a new activation, a norm of the model's own) go in a new part,
    `zero/kernels/ops_<model>.cl`, added last to `KernelParts::kOps` (`zero/clrt.h`): a part builds together with
    the parts before it.
  - **XMX or multi-GPU variants** of the model's own kernels: kernel files of their own, their host code in
    `zero/gemm/strategies/` and `zero/mgpu/`.
- **The f32 reference:** `tools/ref_forward.cpp` runs the model (a `tools/ref_<model>.h`, as `ref_inkling2.h`).
  Every accuracy check is measured against it, so a model without one doesn't merge.
- **An encoder:**
  - its transformer layers run on the shared encoder layer, `zero/encoder.h`. The encoder's own file
    (`zero/vision_<name>.h`, `zero/audio_<name>.h`) holds its description (`Encoder::Desc`), what comes before and
    after the layers, and its step from the q / k / v rows to the heads (`heads()`);
  - something the shared layer lacks (another norm, FFN or weight layout) is added there, for every encoder, not
    written a second time in the model's file. The matrix products and the attention go through `linear_f16` and
    `vit_attention` (`zero/gemm/strategies/`), so they get every GPU kind's form, XMX included;
  - a layer of another shape (an audio conformer, with a convolution in each layer) may keep its own chain, on
    the same products;
  - its kernels go in `ops_vit.cl` (vision) or a part of its own;
  - its f32 reference goes in `tools/<name>_ref.cpp`;
  - a model that reuses an existing encoder only adds its projector's type to that encoder's loader.
- **The server:** the chat template and special tokens if they are new; the catalog entry and its model words.
- **`docs/<model>.md`:** the graph's source, what runs, the numbers per GPU kind, and any agreed exception.

### 3.4 What not to do

- **No new GEMM or GEMV kernel, and no copy of an existing kernel with small changes.** If an existing kernel needs a
  variant, add a `-D` build option to it: off by default, and the kernel bit for bit unchanged without it.
- **No change to another model's results.** A Qwen3.5 dense model, a mixture-of-experts model and Muse Glimmer give the
  same logits before and after the branch (`runz --dump-logits`, hashes equal, on one GPU and under `ARC_TP_SIM` with
  `--gpus 2`). The hashes go in the pull request.
- **No new `ARC_*` switch** unless a measurement needs one. Fewer is the goal.
- **No silent gaps.** Whatever doesn't work yet on the branch is refused at load with a clear message, never left to
  give wrong output.
- **Register spills are counted, not forbidden:** the model's kernels with ocloc 26.40 (`tools/kernel_isa.sh`), on
  tgllp, mtl, arl-h, lnl, dg2-g10, dg2-g11, bmg-g21 and bmg-g31. A form that spills stays where it measures faster than
  the ones that don't ([docs/spills.md](docs/spills.md), "The rule").
- **No Python,** conversion scripts included, and no new library dependencies.

### 3.5 Order of work and testing

1. **Correctness on one GPU, on the shared calls:** one conversation, the KL against the f32 reference within the limits of
   section 2 (mean KL at or below 0.015, the max reported, the same top token at 98 % or more of
   positions outside the reference's near-ties), over a prompt and a generated answer of a few hundred tokens each.
2. **Every weight type** of 3.2, file by file: load, KL, `--dump-logits` stable from run to run.
3. **The server features:** slots (`--bench-batch`), snapshots (`--snap-test`), drafting (greedy text equal), the
   template and tool calls.
4. **The encoders,** where the model has them:
   - the encoder against its f32 reference;
   - then the answer's KL with an image or a clip in the prompt;
   - several images per message, a long clip, a PDF;
   - on Windows and Linux, on one GPU and on both kinds of split (`ARC_TP_SIM=1`), or refused there with a clear message.
5. **Several GPUs:** `ARC_TP_SIM=1` with `--gpus 2 / 3 / 4` and `--split layer`, against one GPU. Then on real cards
   (a contributor's, if needed).
6. **Every GPU kind** of 3.2: the KL and a `--bench-pp 4096 --n 128` line per kind, from contributors' cards
   for the kinds we don't have. Ask on the issue; GPU runs go through `bench/gpu_guard.ps1`.
7. **Speed:** after all of the above, in later pull requests: fusing the model's steps, its own tuning per GPU kind.

Large work lands as a series of pull requests on the model's branch, each reviewed. The model is listed in the
launchers and the README only when 3.2 holds.

## Talk

Open an issue for anything: a question, a result, an idea. Measurements that disagree with the docs are especially
welcome; they are how most of the tuning here was found.
