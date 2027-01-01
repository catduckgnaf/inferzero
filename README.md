# inferzero

**Fast local LLMs on Intel GPUs.** A from-scratch inference engine for **the integrated graphics of Core Ultra laptops
(Meteor Lake, Arrow Lake, Lunar Lake, Panther Lake) and for Arc cards (A-series and B-series)**, written in
C++ on **Level Zero**. It loads GGUF files directly, serves an **OpenAI-, Anthropic- and Ollama-compatible API with
a web UI** (web search and voice conversation included), and plugs into the [Pi](https://pi.dev) coding agent with
one command. It began on a Core Ultra 5 125H laptop with 32 GB of RAM.

**[Download](https://github.com/rizagp/inferzero/releases/latest)** · [Features](docs/features.md) · [Usage guide](USAGE.md) · [Install and build](docs/install.md) · [Measured results](docs/before-after.md) · [Changelog](CHANGELOG.md) · **[Contribute](CONTRIBUTING.md)** · **[Support this project](#support-the-project)**

> **🎯 Sponsor goal: a discrete Arc test bench (Arc Pro B60), so every change for Arc cards is measured on real hardware
> before it reaches you.** [❤ Sponsor on GitHub](https://github.com/sponsors/rizagp) · [the goals](#support-the-project)

## Why it is worth a look

- **Prompts 2.7-7.4x faster than llama.cpp** (Vulkan / SYCL) on the same GGUF files and laptop, by building every
  matrix product on the iGPU's int8 DP4a units: a 34K-token code prompt on Qwen3.8 27B takes 5.5 minutes instead
  of 40 (Vulkan).
- **Mixture-of-experts models larger than the GPU memory**, experts streamed from the SSD into a GPU cache while
  the GPU computes: Qwen3.6 35B-A3B with a 131K-262K context, Qwen3.8 Flash Next (52 GB of experts) on a 32 GB laptop.
- **Speculative decoding that never changes the answer**: the model's MTP block and a DFlash2 block drafter guess
  up to 7 tokens per step; Python code on the 35B runs at ~50 tok/s, the text identical to plain decoding.
- **Accuracy measured, not assumed**: every model is checked against an independent f32 CPU implementation, and
  perplexity is at or below llama.cpp's on the same files.
- **Deterministic**: the same prompt gives the same logits bit for bit, run after run, whatever the expert cache
  size or engine, and the drafters give exactly the text of plain decoding. Every speed change is held to that.
- **Built for agents and long documents**: prompt and session caches (a new message only processes itself), system
  prompts kept on disk per project, images and audio input, schema-constrained tool calls, model switching from
  inside Pi, two Pi sessions at once on one model (`--slots 2`): when both are writing, their next tokens run in
  one engine pass (27B prose 7.3 -> 10.5 tok/s together, 35B 20.2 -> 24.7).
- **A web UI that searches and talks**: the model can search the web and read pages (the server fetches them,
  public addresses only), and you can talk to it: the microphone stays open (with
  `--whisper auto` Qwen3-ASR writes your speech down for any model), it answers aloud sentence by sentence,
  can be interrupted, and looks things up while it talks. Speech to text also fills the **Transcripts** menu:
  audio and video files, recordings, and meetings (your microphone and the meeting's sound, written as Me / Others),
  each with a summary. From a phone or anywhere it works through a Cloudflare Tunnel with a password, installable as
  an app ([docs/remote-access.md](docs/remote-access.md)).
- **Long documents read properly**: a document the context takes comes whole; a longer one by its outline, page
  ranges or a search; and for all of it, `digest_file` has the model read it part by part (sections and functions
  kept whole) into notes saved with the chat. Answers say which page they come from.
- **OCR of PDFs and images** with Xiaomi-OCR-0: a PDF read page by page to its last page, saved to a Markdown
  file, tables as tables; a chat model reads that file afterwards.
- **Conversations that keep their cache**: after a long tool result a one-line follow-up only processes itself.

The whole tour, with how to use each feature: **[docs/features.md](docs/features.md)**.

## Try it

You need:
- Windows 11 (64-bit) and Intel's graphics driver;
- an Intel Core Ultra with Arc integrated graphics, or an Arc card;
- 16 GB of RAM for the 4B / 9B models, 32 GB for the 27B-35B ones and Inkling 2 Mini.

Arc cards that run it: the B-series (Xe2: B580, B570, Pro B50 / B60 / B65 / B70), the
A-series (Alchemist: A770, A750, A580, A380) and the Data Center GPU Max. Users run one to four of them in a PC, and
one model can be split over several cards (`--gpus N`). See [Discrete GPUs](#discrete-arc-gpus-experimental).

**Linux** (Ubuntu 24.04 or newer): download `inferzero-<version>-linux-x64.tar.gz` from the same release, unpack it, and
run `./zero-launcher.sh` (a terminal menu that downloads a model and starts the headless server). It needs Intel's GPU
runtime and nothing else (bash, curl): [docs/install.md](docs/install.md#linux). An A-series card or a Meteor Lake /
Arrow Lake iGPU should run on Linux's `xe` kernel driver, not the older `i915` it starts on by default: generation is
much slower on `i915` (an A770 29-33 against 55 tok/s, an Arrow Lake iGPU 4.7 against 16.3 on our test machine, with
a newer kernel and runtime in the same step); the same page says how to check and switch.
A `Dockerfile`, a `compose.yaml` and a
Kubernetes file (not tested yet) are in [docker/](docker).

On Windows:

1. Download `inferzero-<version>-win64.zip` (10 MB) from the
   **[latest release](https://github.com/rizagp/inferzero/releases/latest)** and unpack it anywhere.
2. Double-click `zero-launcher.cmd` (Windows may ask once: "More info", "Run anyway").
3. Pick a model (the one that suits the laptop's RAM is ticked) and "Download and start": the web UI opens at
   `http://127.0.0.1:8090/`.

No compiler and no Python needed. The testers' tools, `bench/`, `tests/` and the sources come in a second download
of the same release, the kit (`inferzero-<version>-kit-win64.zip`, `-kit-linux-x64.tar.gz`), unpacked over the
package's folder: only needed to measure a card for us or to build. From the sources: install Visual Studio Build
Tools (C++), then `.\setup.cmd`
builds everything, downloads the models you pick and connects the [Pi](https://pi.dev) coding agent
([docs/install.md](docs/install.md)). Day-to-day use, the web UI, Pi and the server's options:
**[USAGE.md](USAGE.md)**.

## Results at a glance

One setup per block: open the one you want. Speeds are in tokens a second. Every card and model, the newest runs:
**[the results page](https://rizagp.github.io/inferzero/results.html)**.

<details open>
<summary><b>Core Ultra 5 125H laptop</b>: every model (2026-12-13, release 2026.12.13.02)</summary>

32 GB LPDDR5x-6400 shared by the CPU and the iGPU, Windows 11. A 4K prompt on 2026.12.31.01's code, not in this table:
Qwen3.6 35B-A3B 784-795 tok/s with 19.7-20.2 generated after it, Qwen4 (GSQ-RCO IQ3_S, Fast) 622-670 and 20.1-20.3; on
28 December Qwen3.5 9B 596-598 and 4B 1,094-1,099. Prompt (pp) with
the wait for the first token in brackets; generation (tg) over 256 tokens, plain and with the model's drafters; KL
against an f32 reference on 480 tokens (0 = identical; every model is held under 0.015). Every number marked * is from
2026-11-09, not measured again. The others are the lowest and highest of 2 or more runs on 2026-12-13, with
2026.12.13.01 or .02; the precise Qwen4 prompts are from .02's code. This laptop has a fast and a slow state 10-20 %
apart with the same program; the cause is not known.

| Model | pp 8K (wait) | pp 32K (wait) | pp 131K (wait)* | tg | tg with drafting | KL vs f32* |
|---|---|---|---|---|---|---|
| Qwen4 35B-A3B UD-IQ4_XS, `--mode fast` (MoE, experimental) | 426-510 (16-19 s) | 353-452 (72-93 s) | – | 16.9-19.4 | 30.0-30.3 (MTP) | – |
| Qwen4 35B-A3B UD-IQ4_XS, its default mode | 251-252 (33 s) | 172-197 (2.8-3.2 min) | – | 16.8-17.7 | 22.8-23.4 (MTP) | – |
| Qwen3.6 35B-A3B (MoE, experts on the SSD) | 737-875 (9.4-11 s) | 590-679 (48-56 s) | 324 (6.7 min) | 21.2-22.0 | 36.0-39.7 (DFlash2) | 0.0040 |
| Qwen3.8 Flash Next (MoE, 52 GB of experts on the SSD) | 205 (40 s)* | 174 (3.1 min)* | 146 (15 min) | 6.3* | 7.6 (DFlash2)* | 0.0117 |
| Qwen3.8 27B (dense) | 134-137 (60-61 s) | 117-123 (4.4-4.7 min) | 81 (27 min) | 4.9-5.3 | 14.0-14.2 (DFlash2) | 0.0005 |
| Qwen3.5 9B | 428-473 (17-19 s) | 367-396 (83-89 s) | 278 (7.8 min) | 10.3-10.7 | 19.8-20.3 (MTP) | 0.0014 |
| Qwen3.5 4B | 772-883 (9.3-11 s) | 619-734 (45-53 s) | 366 (6.0 min) | 18.8-21.0 | 33.2-34.5 (MTP) | 0.0010 |

Flash Next's row is its Fast mode. Its Precise mode (KL 0.0033) ran prompts at
about 60 % of that speed (74.8 tok/s at 3.5K); later speedups of that mode are not measured on this laptop.

</details>

<details>
<summary><b>Against llama.cpp</b>: the same files on the same laptop (2026-10-25)</summary>

| | inferzero | llama.cpp Vulkan | llama.cpp SYCL |
|---|---|---|---|
| Qwen3.5 4B, 2K prompt | **911 tok/s** | 242 | 337 |
| Qwen3.8 27B, 2K prompt | **113 tok/s** | 23 | 25 |
| Qwen3.8 27B, 34K code prompt to first token | **327 s** | 2,418 s | 1,624 s |
| Qwen3.8 27B, generation after that prompt | **3.7 tok/s** | 2.1 | 1.1 |
| Perplexity, Qwen3.5 4B / 9B / 27B (lower is better) | **6.056 / 5.417 / 4.274** | 6.141 / 5.499 / 4.311 | 6.138 / 5.497 / 4.310 |

On an Arc Pro B70 under Windows, Qwen4 35B-A3B in Fast mode, both with MTP drafting (2026.12.13.02): code 153.2 tok/s
against 123.8 with llama.cpp Vulkan, a story 93.7 against 65.9. inferzero has reached 187 on code there since.

</details>

<details>
<summary><b>Qwen3.8 27B on Arc cards</b> (December 2026)</summary>

A 4,096-token prompt and generation, default settings, measured by each card's owner.

| Card | Prompt 4K | Generation | Release |
|---|---|---|---|
| Arc Pro B70, Linux (GSQ-RCO IQ3_S) | 3,025 | 34.5 | 2026.12.22.07 |
| Arc Pro B60, Linux | 2,017-2,019 | 24.9-25.1 | 2026.12.16.05 |
| Arc B580 12 GB, Linux (part of the model in RAM; our test machine) | 2,226-2,231 | 19.0; 23.5 with MTP | 2026.12.31.01's code; MTP: 2026.12.30.01's |
| Arc A770 16 GB, Linux (our test machine) | 1,967-1,995 | 25.2 | 2026.12.31.01's code |
| Arc Pro B50 16 GB, Linux | 1,089-1,093 | 13.7 | main, 12-09 |
| Arc 140T (Core Ultra 9 285H), Linux | 399-405 | 5.3-5.4 | 2026.12.11 |
| Core Ultra 5 245K, Linux (GSQ-RCO IQ3_S; our test machine) | 82 | 4.0 | 2026.12.31.01's code |

</details>

<details>
<summary><b>Qwen4 35B-A3B on Arc cards</b> (December 2026, experimental)</summary>

The default mode (Balanced) / Fast (`--mode fast`). Generation after a 512-token prompt where the run gives it.

| Card, file | Prompt 4K | Generation | Release |
|---|---|---|---|
| Arc Pro B70, Linux, UD-IQ4_XS | 2,318 / 4,810 | 89.0 / 117.8 | 2026.12.28.01 |
| Arc Pro B60, Linux, UD-IQ4_XS | 2,715-2,735 / 3,662 | 74.3-75.3 / 84.0-84.5 | Balanced prompt: the code of 2026.12.28.01; the rest 2026.12.25.01's defaults, before the release |
| Arc B580 12 GB, Linux, UD-IQ4_XS (our test machine) | 3,115-3,119 / 4,059-4,078 | 57.6-58.4 / 72.1-72.2 | Balanced: prompt 2026.12.30.01's code, generation 2026.12.25.01; Fast: 2026.12.31.01's code |
| Arc A770 16 GB, Linux, UD-IQ4_XS (our test machine) | 1,449 / 1,890-1,891 | 42.9 / 56.7 | Balanced: prompt 2026.12.30.01's code, generation 2026.12.25.01; Fast: 2026.12.31.01's code |
| Arc A770 16 GB, Linux, UD-IQ2_XXS (our test machine) | – / 3,397-3,401 | – / 76.7-76.9 | 2026.12.31.01's code |
| Arc Pro B50 16 GB, Linux, UD-IQ2_XXS | 1,549-1,559 / 2,317-2,328 | 50.1-50.3 / 61.5-61.6 | 2026.12.25.01's code, before the release |
| Arc B390, Linux, UD-IQ4_XS | – / 981 | – / 30.5 | 2026.12.20.01 |
| Arc 140V (Core Ultra 7 258V), Linux, UD-IQ4_XS | 800-801 / 1,325 | 26.5 / 30.3 | 2026.12.28.01 |
| Arc 130V (Core Ultra 5 228V), Windows, UD-IQ4_XS | 388 / 648-649 | 22.5 / 25.2 | 2026.12.22.05 |
| Arc 140T (Core Ultra 9 285H), Linux, UD-Q4_K_XL | 540-541 / 847 | – / 19.4 | 2026.12.28.01; Balanced its code |
| Core Ultra 5 125H, Windows, UD-IQ4_XS | – / 508-518 | – / 16.9-19.4 | 2026.12.13.02 |
| Core Ultra 5 125H, Windows, GSQ-RCO IQ3_S | – / 622-670 | – / 20.1-20.3 | 2026.12.31.01's code |
| Core Ultra 5 245K, Linux, UD-IQ4_XS (our test machine) | 217 (a 16K prompt) / 485 | – / 20.0 | Balanced: 2026.12.30.01's code; Fast: 2026.12.31.01's |

Our test machine's A770 sits in a PCIe 4.0 x4 slot, its B580 runs at x8. 31 % of UD-IQ4_XS's experts do not fit on the
A770 and cross that slot, so one at x16 should read prompts faster (not measured); the smaller UD-IQ2_XXS fits.
Our test machine's rows and the 140T's read a real code text; they are repeat passes, the first prompt after loading is
slower. The B60's Balanced prompt was timed with the profiler on. With MTP drafting, in Fast mode on code: 187 tok/s on
the B70, 125-135
on a B60, 108 on a B580, 107 on an A770 and 86-94 on a B50, the last four with smaller model files.

</details>

<details>
<summary><b>Inkling 2 Mini on Arc cards</b> (December 2026)</summary>

Plain generation, no drafting; the B-series rows read a real text.

| Card, file | Prompt 4K / 16K | Generation | Release |
|---|---|---|---|
| Arc Pro B70, Windows, IQ4_NL | 2,689-2,691 / 2,806-2,807 | 64.6-64.8 | 2026.12.18.05 |
| Arc Pro B60, Linux, GSQ-RCO IQ3_S | 2,048-2,049 / 1,941-1,942 | 52.9-53.1 | 2026.12.18.05 |
| Arc B580 12 GB, Linux, UD-IQ4_XS (our test machine) | 1,468 / – | 43.7; 46.6 after a 2K prompt | 2026.12.31.01's code |
| Arc A770 16 GB, Linux, UD-IQ4_XS (our test machine) | 1,321-1,324 / – | 40.0 | 2026.12.31.01's code |
| Arc 140T (Core Ultra 9 285H), Linux, UD-Q4_K_XL | 338 / – | 13.2 | 2026.12.18.06 |

</details>

<details>
<summary><b>One model over several cards</b> (December 2026)</summary>

| Setup, model | 1 card: prompt 4K / generation | Split: prompt 4K / generation | Release |
|---|---|---|---|
| 4 × Arc Pro B60, Windows, Qwen4 UD-IQ4_XS | 471 / 45.5 | 2 cards 702 / 48.7-49.1; 4 cards 872 / 51.4-51.5 | 2026.12.05.01 |
| 2 × Arc A770, Linux, a 35B-A3B Q4_K_M | 2,096 / 69.7 | by tensors 3,122 / 64.9; by layers 2,864-2,872 / 71.3-71.6 | 2026.12.09.09 |
| 2 × Arc A770, Windows, Qwen4 UD-IQ4_XS (larger than one card) | 563 / 36.2-37.2 | by layers 1,023 / 48.2-48.3; by tensors 1,216 / 22.7 | 2026.12.17.01 |
| 2 × Arc A770, Linux, Qwen4 UD-Q4_K_M, Fast, a 16K prompt | – | by layers 2,909-2,928 / 58.6-59.1; prompt 4,245-4,256 with `ARC_PP_PIPE=1` | 2026.12.28.01 |
| 2 × Arc Pro B60, Linux, NemoChonk GSQ-RCO IQ3_S, Fast, a 16K prompt | – | by layers 1,514-1,522 / –; prompt 2,364-2,375 with `ARC_PP_PIPE=1` | 2026.12.28.01 |
| Arc Pro B60 and 4 × Pro B50, Linux, NemoChonk UD-Q4_K_XL, Fast, a 2K prompt | – | by layers 784-791 / 26.8-26.9 | 2026.12.30.01's code |
| 2 × Arc Pro B70, Linux, Qwen3.8 27B Q6_K_L | 2,770 / 20.3 | by tensors 3,329 / 35.0-35.1 | 2026.12.16.06 |
| 2 × Arc Pro B70, Linux, Qwen3.6 35B-A3B UD-Q6_K | 5,230 / 116.1 (2026.12.18.05) | by tensors 4,630 / 137.2-138.2 | 2026.12.16.06 |
| 2 × Arc Pro B70, Linux, Qwen4 UD-IQ4_XS | 1,992 / 88.0-88.6 | by tensors 2,591 / 89.2-90.0 | 2026.12.16.06 |

On a slow link, split by layers (`--split layer`): two A770s, one in a PCIe 3.0 x4 slot, generate Qwen4 at 42.0 tok/s
by layers against 16.9 by tensors. MTP drafting runs on both kinds of split (`--mtp`): by layers on two
A770s the 27B goes from 22.6 to 40.8 tok/s on code and 28.3 on a story. Images work on both too.

</details>

How each number was measured, and every change with its before and after: **[docs/before-after.md](docs/before-after.md)**.

## Supported models

| Family | Models | Input | Drafts tokens with |
|---|---|---|---|
| Qwen3.5 / 3.6 / 3.8 | 0.8B-27B dense, 35B-A3B MoE, Flash Next (512 experts) | text, images (`mmproj`) | MTP block, DFlash2 |
| Qwen4 (experimental) | 35B-A3B MoE (unsloth's UD-IQ4_XS), on Flash Next's path; three modes: Fast, Balanced (the default), Precise | text, images (`mmproj-BF16`) | MTP block, DFlash2 on request |
| DeepSeek-V4.1 | Flash (384 experts: ISTA's GSQ-RCO IQ2_XS, Unsloth's UD-Q8_K_XL), one GPU or several | text | |
| Inkling 2 | Mini (26B looped MoE, 128 experts; every quant type, NVFP4 UD files included) | text, images (`mmproj`, one GPU) | DSpark drafter (both file layouts) |
| Muse Glimmer | 1.5 30B, a dense 28B | text, images (`mmproj`, one GPU or several) | DFlash2 (its `.gguf` drafter) |
| Nemotron-H | Nemotron-Labs Cascade 3 30B-A3B: Mamba-2 and MoE layers, 128 experts | text | DFlash2 |
| Spark-X2.6 (new) | 4B, dense, for agents; most layers see a window of 512 tokens | text | DSpark drafter |
| Nanbeige4.3 (new) | 3B, dense, its 22 layers run twice; two modes: Balanced (the default), Precise | text | DFlash2 (its `.gguf` drafter) |
| NemoChonk (new) | Nano 95B-A7B (Mistral 5 Nano Preview; unsloth's UD files), 512 experts; two modes: Fast, Precise | text | |
| OCR | Xiaomi-OCR-0 | images, PDFs | |
| Speech to text | Qwen3-ASR, Whisper large-v3 | audio, video | |

GGUF files as they are (IQ1-IQ4, Q2_K-Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, MXFP4, NVFP4; F16 / BF16 matrices taken as Q8_0 at load, but a MoE
model's experts in quantized types only: a BF16 MoE GGUF is refused before its expert file is written); the architectures, weight types and each
model's details: [docs/models.md](docs/models.md).

Gemma 4 does not run in this version: its code is being written anew. Releases up to 2026.12.25.01 run it.

## The engine

**inferzero** (`zero/`, `bin\serverz.exe`, `bin\runz.exe`) runs OpenCL-compiled kernels through **Level
Zero**. It streams mixture-of-experts weights from the SSD (only the experts in use stay in GPU memory; the next
layer's missing experts are read while the GPU computes the current one), and drafts with the MTP block, a DFlash2
drafter or both. The automatic context gives the 35B and Flash Next 131,072 tokens. On GPUs
without 8-lane sub-groups (Xe2 / Xe3) it builds its 8-lane kernels with 16 lanes, and where the GPU has XMX matrix
engines the prompt GEMMs run on them after a start-up check against the DP4a kernels. A dense model that nearly
fills a discrete card's memory keeps part of its weights in RAM, read over PCIe (`ARC_HOST_KEEP_GB` sets the room
kept on the card): an Arc B580 12 GB runs Qwen3.8 27B that way.

## Discrete Arc GPUs (experimental)

Arc B-series cards (Xe2: B580, B570, Pro B50 / B60 / B65 / B70), A-series cards (Alchemist: A770, A750, A580,
A380) and the Data Center GPU Max (Xe-HPC) run the same engine, with defaults of their own per GPU kind; the laptop's
iGPU path never takes them. Their speed: [Results at a glance](#results-at-a-glance) and
[the results page](https://rizagp.github.io/inferzero/results.html).

One model can be split over several GPUs (`runz` / `serverz --gpus N`):
- by tensors (the default): each GPU holds a share of every layer;
- by layers (`--split layer`): each GPU holds a range of layers, for slow links or cards of different kinds.

Both launchers list the cards by name to choose from, with their free memory, PCIe speed and whether the model fits, or
take them by number (`--main-gpu 1 --gpus 0,2`).

A GPU that hangs makes the request fail and `/health` answer 503 with `"status": "error"`; the server itself stays
up, and new chat requests get a 503 at once, before anything streams (2026.12.20.02, #242). Qwen, Inkling 2, Muse
Glimmer and Nemotron-H split both ways, DeepSeek-V4.1 by tensors only. Images work on a split model (but
Inkling 2's), and so does drafting with MTP, DFlash2 or the model's own drafter.

How to measure on such a card, and every switch: [docs/tuning.md](docs/tuning.md). The split model and
its failsafes: [docs/multi-gpu.md](docs/multi-gpu.md).

## Documentation

| | |
|---|---|
| [docs/features.md](docs/features.md) | the best features: what each is for, how to use it, what it measured |
| [USAGE.md](USAGE.md) | step by step: the launcher, the web UI, Pi, the server's options, troubleshooting |
| [docs/install.md](docs/install.md) | the package, building from source, downloading models, checking the install |
| [docs/server.md](docs/server.md) | running the server by hand (its API, caches, options), Pi, the `runz` CLI |
| [docs/options.md](docs/options.md) | the switches worth trying, one list for the launchers, `zero-server` and Docker |
| [docs/plan-for.md](docs/plan-for.md) | what a model would load on a card you do not have |
| [docs/models.md](docs/models.md) | supported architectures and weight types, notes on the results |
| [docs/architecture.md](docs/architecture.md) | how it works, the source layout, how it is validated |
| [docs/before-after.md](docs/before-after.md) | every speed and accuracy change with its numbers |
| [docs/tuning.md](docs/tuning.md) | every switch and its default per GPU kind, how to measure a GPU, what made inference fast and what did not |
| [docs/npu-experiment.md](docs/npu-experiment.md), [docs/multi-gpu.md](docs/multi-gpu.md) | the NPU next to the GPU; one model over several GPUs |
| [docs/qwen3-asr.md](docs/qwen3-asr.md), [docs/whisper-native.md](docs/whisper-native.md) | speech to text, transcripts and meetings |
| [CHANGELOG.md](CHANGELOG.md), [QUEUE.md](QUEUE.md) | what changed recently; open work and decisions |
| [CONTRIBUTING.md](CONTRIBUTING.md) | where the speed is still missing, how to measure your card, how to send code |

## Support the project

**Support this project so the code can run on real hardware, to make development faster and more accurate.**
inferzero is built by one person on one laptop, with a borrowed test machine since December 2026 (a B580 and an
A770, lent by a user). The Pro cards (B50, B60, B70) and the iGPUs with XMX (B390, 140V, 140T) are still measured
only by the users who own them, so a change for those waits for someone's run. Sponsorship buys test hardware, so
each change can be measured and checked before it reaches you.

> ### 🎯 Goal 1: a discrete Arc test bench ($350 a month)
>
> **An Arc Pro B60 (24 GB) and a USB4 enclosure.** The card most inferzero users on discrete Arc run: tuned on it, a
> change reaches B60 and B580 owners (the same chip) the same day, instead of after days of owners' test runs, and
> its 24 GB fits the larger models whole. Three to four months at the goal pays for it; the receipt is posted in
> [the sponsoring issue](https://github.com/rizagp/inferzero/issues/149).
>
> **Next, goal 2: both Arc generations.** An A770 (Alchemist) next to the B60 (Battlemage), so both generations and
> the two-GPU split are tested directly.
>
> **[❤ Sponsor on GitHub](https://github.com/sponsors/rizagp)**

**Can you lend a card?** If you work at Intel or an Arc card maker and can lend a Pro B70 (or a B60 before goal 1 is
reached), the bench would cover the cards most inferzero users run: please [open an issue](https://github.com/rizagp/inferzero/issues/new) or
get in touch through the sponsor page.

Other ways to help: the website's [Help out page](https://rizagp.github.io/inferzero/help.html#sponsor).

## License

inferzero is licensed under the [Apache License 2.0](LICENSE).

IQ codebook tables and Unicode category tables are generated from ggml / llama.cpp sources (MIT License).
`third_party/` contains minja (MIT) and nlohmann/json (MIT).

inferzero is an independent project, not made or endorsed by Intel. Intel, the Intel logo and Arc are trademarks of
Intel Corporation or its subsidiaries.
