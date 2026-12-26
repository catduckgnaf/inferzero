# The best of inferzero

A tour of what inferzero does well, what each feature is for, how to use it, and what it measured. The numbers
come from [before-after.md](before-after.md) (how each was measured) and the [CHANGELOG](../CHANGELOG.md); the
test laptop is a Core Ultra 5 125H (Arc iGPU, no XMX) with 32 GB of RAM; numbers from other GPUs name the card and
come from their owners' runs. The step-by-step guide is [USAGE.md](../USAGE.md). Speed by date:
[speed-progress.md](speed-progress.md).

## 1. Fast prompts on an iGPU

Every matrix product runs on the iGPU's int8 DP4a units, the weights decoded once per chunk (on GPUs with XMX
matrix engines, on those after a start-up check). Prompts are processed 2.7-7.4x faster than llama.cpp (Vulkan /
SYCL) on the same GGUF files and laptop (measured 2026-10-10 to 10-25).

| Same file, same laptop | inferzero | llama.cpp Vulkan | llama.cpp SYCL |
|---|---|---|---|
| Qwen3.5 4B, 2K prompt | **911 tok/s** | 242 | 337 |
| Qwen3.8 27B, 2K prompt | **113 tok/s** | 23 | 25 |
| Qwen3.8 27B, 34K code prompt to the first token | **327 s** | 2,418 s | 1,624 s |

Why it matters: an agent's prompt (system text, tools, files) is thousands of tokens; on a laptop the prompt, not
the generation, decides how long each answer takes.

## 2. Models larger than the GPU memory

Mixture-of-experts models stream their experts from the SSD into a GPU cache while the GPU computes; only the
experts in use stay in memory. Qwen3.6 35B-A3B runs with a 131K-262K context; Qwen3.8 Flash Next (52 GB of experts)
runs on a 32 GB laptop; Gemma 4 26B-A4B, Qwen4 35B-A3B (experimental) and Inkling 2 Mini likewise.

- **On discrete cards, a RAM tier** keeps experts read from the SSD in RAM too (`--expert-ram-gb N`, sized
  automatically). Since 2026-12-04 it holds the experts the GPU's cache does not (`ARC_XTIER_COMP`, `=0` the old
  tier): on an Arc B580 12 GB with Qwen3.6 35B-A3B Q3_K_M, the SSD read over 35 requests fell from 815 to 215 GB and
  generation went from 23.5 to 41.0 tok/s (median). Its automatic size starts from half the free RAM and
  grows towards those experts where at least 4 GiB stays free (one GPU). In a layer split, RAM one GPU leaves free
  goes to the next one's experts (2026-12-18). Since 2026.12.24.01 an expert copied to the card for a prompt keeps its
  place in RAM while there is room (`ARC_XTIER_KEEP`: an A770 with a 6.1 GiB tier, a 4K Qwen4 prompt 817-819 ->
  1,028-1,030 tok/s, a B580 +4 %), and the tier is filled while the model loads, not by the first requests
  (`ARC_XTIER_FILL`: a B580's first prompt in 1.2 s instead of 2.7).
- **Experts read in place from RAM** (bit for bit): `ARC_XHOST=2` (2026.12.21.03; lact-lab, #237 / #247; the default
  since 2026-12-21 on discrete cards whose RAM tier holds every expert the card's cache lacks: a B70 +34 % with one
  conversation, #122; not on Alchemist under Windows since 2026-12-22, where an A770 lost the GPU, #125) reads a
  RAM-tier expert over PCIe on its first use in a one-token step instead of copying it onto the card, and copies it on
  its second use. On two A770s: Qwen4 35B-A3B +10 % with 8 conversations, Flash
  Next over two GPUs +7 % with 4 and +39 % with 8; one conversation from a cold start -3.9 % (Flash Next) to +1.8 %
  (Qwen4). `ARC_XHOST=1` reads every expert the card lacks from RAM, for PCs whose RAM tier holds them all (an A770
  with Inkling 2 Mini 34.4 -> 38.9 tok/s, #182). Discrete cards only.
- **Planning for another card**: `serverz --plan-for 8,12,16,24 [--kind b70] [--ram GB] [--plan-ram GB]` prints what
  `--ctx auto` would load on cards of those sizes, part by part, with nothing loaded (2026-12-20,
  [plan-for.md](plan-for.md)). For the cards in this PC (since 2026.12.25.01): `serverz --list-gpus` names them
  with their free memory and PCIe link, `--plan-gpus` says how the model would fit on each choice of them.
- **The CPU can compute the experts the card misses** (`ARC_XCPU`): on by default for Flash Next on B-series cards
  (a Pro B60 on PCIe 3.0 x8: 22.66 -> 26.33 tok/s, 2026-11-20), off for other models since 2026-12-10, where the
  GPU waited on it (`--opt xcpu` turns it on).
- **A dense model a little larger than the card** keeps part of its weights in RAM, and since 2026-11-19 the CPU
  computes them for each token (`ARC_HOST_CPU`, on by default on discrete cards): an Arc B580 12 GB runs Qwen3.8 27B
  with 0.49 GiB in RAM at 13.70 tok/s (7.11 when the GPU read them over PCIe; issue #37).
- **How the memory is shared** between weights and context: `--fit auto` (the default since 2026-12-02), `speed`,
  `context` or `weights`. On the laptop the 4B at an 8.5 GiB share gets a 180,224-token context where the old rule
  gave 4,096.

## 3. Speculative decoding that never changes the answer

The model's MTP block, the Gemma 4 assistant drafters and the DFlash2 block drafter guess several tokens; the model
checks them in one pass and keeps only those it would have chosen. Python code on the 35B runs at ~50 tok/s with
DFlash2, and the text is identical to plain decoding.

- **Inkling 2** drafts with its own DSpark drafter (`--dspark FILE`, greedy requests).
- **Copy drafting** (`--copy-draft`, opt-in since 2026-11-21; without `--mtp` too since 2026-12-10): where the last
  tokens appeared earlier in the conversation, it drafts what followed them. On the laptop, a code edit: the 4B
  42.0 -> 58.5 tok/s, the 27B 17.5 -> 22.1.
- **The server drafts only while it is faster** (`ARC_MTP_AUTO`, on by default since 2026-12-10; `=0` drafts at
  every step). On the laptop, Qwen3.6 35B-A3B at temperature 1.3: 10.0-11.6 tok/s drafting at every step, 14.8-15.0
  plain, 13.5-14.2 with the guard; greedy answers within 1 % of before.
- **On a model split over GPUs** DFlash2 drafts on both splits since 2026.12.21.04 (the answers are one GPU's), and MTP
  with `--gpus N --mtp` since 2026-12-10 (the tensor split): on three Pro B50s the
  27B's code edit +43.7 %, the same text as without drafting. Flash Next too since 2026-12-16: on four Pro B50s, code
  37.2 -> 50.6 tok/s. **On a layer split** since 2026-12-16 (`--split layer --mtp`): on two A770s the 27B goes from
  22.6 to 40.8 tok/s on code; Qwen4 and Flash Next lose speed there.
- **Qwen4's DFlash2 drafter** is found in the Hugging Face cache and used on request (`--draft dflash`, the model
  `<id>-df`).
- **DFlash2 drafters as GGUF files**: besides the safetensors folders of Qwen's drafters, `--dflash FILE` reads a
  drafter in the GGUF form llama.cpp uses (`dflash.*` keys; 2026.12.21.03), Muse Glimmer's among them. With `--mtp` the
  server finds one next to the model or in a `dflash` folder beside it. A drafter that cannot be
  read logs one line and the model runs without it. The drafter's own attention is split over the keys and its
  16-row products run as 8-row GEMVs (after 2026.12.21.03): on the laptop Qwen3.6 35B-A3B drafts +48 % faster and the
  27B +7 % on code, flat on prose (`ARC_DFL_ATTN=0` / `ARC_DFL_GEMV=0` bring the old forms back).
- **Drafts from the common tokens**: with `--mtp`, the drafts read only the output head's 65,536 most common tokens
  on the B-series and Core Ultra 100 iGPUs (2026.12.19.01; the verification still checks the whole vocabulary): on a
  Pro B70 Qwen4 fast +9.6 % on a code prompt (#122), on the laptop +17 % on code and +11 % on a story.
- **Faster verification on Alchemist and the Arc 140T**: a verification pass's DeltaNet layers make their gates in
  the plain token's kernel (`ARC_GDN_SPEC_FUSE`, default there since 2026.12.20.02; lact-lab, #223): on A770s
  generation with MTP +15 to +31 % (the Qwen3.5 9B on code 77.3 -> 91.7 tok/s), on a 140T Qwen4 precise +6.3 % (#127).
  Alchemist also fuses a two-pass verification's GEMV passes (`ARC_GEMV_MT_Q2F`, #244: two A770s, Qwen4 precise with
  MTP +5.5 % on code, +6.6 % on a story) and stacks a pass's matrices in one launch (`ARC_MT_STACK`, #227 / #228:
  +2.3 to +5.5 % on the MoE models). The same text bit for bit.

## 4. Accuracy measured, and the same output every time

- Every model is compared with an independent f32 CPU implementation: KL of the next-token distributions under
  0.015 (speech models under 0.01); perplexity at or below llama.cpp's on the same files (Qwen3.5 4B 6.056 against
  6.141). Qwen4 35B-A3B and Flash Next have three modes to choose from (`--mode`, the launchers, the web UI's model
  menu; [USAGE.md](../USAGE.md)). Precise, Flash Next's default: KL 0.0033 on 480 tokens of markdown, Qwen4 0.00560 on
  the prompt and 0.00293 token by token. Balanced, Qwen4's default since 2026-12-22, with an int8 KV cache: about
  0.6 GiB less at 64K, KL 0.00908 / 0.00651 on the laptop (480 tokens of USAGE.md; at 2,048 positions 0.012-0.015,
  docs/before-after.md 2026-12-23), up to ~35 % faster generation on an 8 GB A750 at 64K; not measured yet on Flash
  Next. Fast reads prompts about 1.7x as fast: Flash Next 0.0415 on the markdown, Qwen4 0.032 (on an Arc 130T 0.02377
  against Precise's 0.01400, PR #256).
- The same prompt gives the same logits bit for bit, run after run, whatever the expert cache size; every speed
  change is held to that (56 of 56 regression runs bit-identical).

## 5. Conversations that do not start over

A new message processes only itself:

- **Prompt cache**: the conversation's cached prefix is reused. Qwen's recurrent (DeltaNet) state is kept at the end
  of the prompt, the start of the model's turn and the turn start after the user's last message.
- **Prompt checkpoints** (since 2026-12-09): for models with DeltaNet layers (Qwen4 among them) the server also keeps
  those states in host RAM at the chunk boundaries of a long prompt (`ARC_PROMPT_CKPT_GB`, default 1; 0 turns them
  off), so a request that changes late in a long prompt resumes near the change. Inkling 2 too since 2026-12-16 (its
  short convolutions' states and sliding windows, ~164 MiB a checkpoint on Inkling 2 Mini), Muse Glimmer since
  2026-12-20 (its sliding rings' window, ~42 MB a checkpoint). A model whose weights are decoded just in time keeps
  one every 16,384 tokens, 8,192 where memory is tight (since 2026-12-25; none before), and with DeltaNet layers one
  near the end of each call too, and in its middle from 8,192 tokens on (since 2026-12-26). Qwen4 35B on the laptop,
  a 10K-token system prompt and a growing user message: the sixth request answered after 9.0 s instead of 31.8 s.
- **Qwen4's system and developer messages** count as one system prompt for the cache (2026-12-09): a long system
  message is no longer processed again on every request. A system prompt that quotes a chat template's markers (a
  document about chat formats) resumes at its real end too (2026-12-20): a later question on a 32,592-token document
  took 0.7 s instead of 4.0 s on the laptop's Qwen3.5 4B.
- **Gemma 4** (since 2026-10-31): a tool call is rendered without its reasoning every turn, so the prompt does not
  change before the tool results, and the snapshots keep a copy of the sliding-window rings, so the cache goes back
  further than the rings reach. After a 20K-token tool result, a one-line follow-up on Gemma 4 E4B took 0.8 s
  (38.4 s before).
- **Session cache**: other conversations are saved to disk and loaded when they come back (8 GB for all models
  together by default, set in the launcher or with `-SessionCacheGb`; other models' oldest go first); **system
  prompts** are kept on disk per project (Pi).
- **Counting a prompt** without answering it: `POST /v1/chat/completions/input_tokens`, tools, images and audio
  included (2026-12-17).
- **Two conversations at once** (`--slots 2`, up to 8): their next tokens run in one engine pass (27B prose 7.3 ->
  10.5 tok/s together, Gemma 4 26B 19.8 -> 26.2). Qwen4 in its precise mode batches too since 2026-12-10 (4 slots on
  the laptop: 1.73-1.80x the total speed of one; not yet with `--mtp`). Inkling 2 runs one slot. A batched
  verification holds at most 8 rows, so each answer equals what it gets alone: two MTP conversations (1 + 3 rows
  each) share a pass, DFlash2 conversations take turns (after 2026.12.21.03).

## 6. Long documents, read properly

With **Files** on in the web UI, the model reads the chat's files itself (DOCX, PDF, XLSX, PPTX, text, code,
Markdown, CSV), and every answer says which section or page it comes from:

- A document the model's context takes in one read comes **whole**, in one call (Qwen3.5 4B's 262K context: ~40K
  tokens; a 98 KB, 56-page report in one call).
- A longer one gives its **outline**; the model reads the sections or a range of pages it needs (`pages: "1-20"`),
  or finds passages with `search_file` (BM25).
- For **all** of a long document (a summary, a review, its weak points) **`digest_file`** has the server read it
  part by part with the loaded model, each section (or function, in source files) kept whole, and returns notes of
  every part with their pages. The notes are saved as `<name> (notes).md` in the chat's files, so the next
  question reads them at once. With a 16K context: README.md (57 KB) 3 parts in 3 minutes on Qwen3.5 4B; a 159 KB
  source file 4 parts on Gemma 4 E4B.
- **Scanned PDFs**: the loaded vision model transcribes the pages when they are read, and the text is kept with
  the file.
- The model also **writes** files: DOCX, PDF, RTF and XLSX from Markdown (tables become sheets, Rp amounts and
  dates become values), and any text format as written.

## 7. OCR: PDFs and images to text

An OCR model (Xiaomi-OCR-0, a Qwen3.5 0.8B with an image encoder) is asked the way it was trained, whatever the
client sends. Name the task in Indonesian or English (nothing: the text; `dokumen`: Markdown with OTSL tables shown
as tables; `tabel`, `rumus`, `json: tanggal, total`).

- A **PDF** is rendered by Windows page by page and read 50 pages a turn; the web UI goes on by itself to the last
  page (a 450-page manual in 9 turns).
- **Saved to a .md** (asked with each PDF): each page is appended as it is read, the chat shows a progress bar, and
  a chat model switched to later reads the file. A folder of your own works too (a copy stays in the chat's files).
- **Many files at once:** several images and PDFs sent in one message are read one after another, each under its
  own heading, into one merged .md or one .md per file. The 50-page limit counts over all of them, and the web UI
  goes on by itself to the last file.
- **From a project's folder:** a project's chat picks PDFs and images from the project's folder (several, or all)
  and reads them where they are; the .md files go into the project's `ocr` folder, which every chat of the project
  sees.
- ~1.4 s to encode a 2,000-token page image, 69-73 tok/s for its text.

## 8. Tool calls that stay well formed

While a model writes a tool call, only tokens that keep it valid for the tool's JSON schema are drawn (Qwen and
Gemma 4 formats): no lost required argument, no argument in the wrong place, enum values only. The rest of the call
is the model's own choice. The check runs 4-41x faster since 2026-12-02. A Qwen model's
call counts even when it forgets to close its reasoning first (2026-12-17); when it stops inside its reasoning, the
server closes it and the model goes on to its answer or tool call, never to an empty reply (2026.12.20.02, #215).
DeepSeek-V4.1 chats in its own format
(2026-12-16).

JSON answers (`response_format` `json_schema`) keep to what llama.cpp enforces (2026-12-08, #144): string lengths and
patterns, integer bounds, allOf, prefixItems and the `date` / `time` / `date-time` / `uuid` formats; a schema keyword
that cannot be enforced gets a 400 instead of being ignored. `/v1/messages` takes them too (`output_config.format`). The
web UI's tools: web search and page reading, files, a PowerShell terminal in the chat's folder (each command allowed by
the user), chats search.

## 9. A web UI that searches, talks and transcribes

- **Web search** and page reading through the server (public addresses only). A search asks Brave Search, Bing,
  DuckDuckGo and Wikipedia at once and merges their results as SearXNG does (2026-11-16): a page several engines
  rank high comes first, and one engine's captcha or rate limit leaves the others' results.
- **Downloads**: with Web search on, the model can save a file of any type from the web to the chat's files
  (2026-12-15).
- **Talk**: the microphone stays open, the answer is spoken sentence by sentence, can be interrupted, and looks
  things up while it talks (Gemma 4 E4B / 12B hear the audio themselves; Qwen3-ASR writes it down for any model).
- **Transcripts and Meetings**: audio and video files, recordings from the browser (microphone or a tab, mono or
  stereo, WAV, MP3 or M4A at a chosen bitrate) and meeting recordings, with speakers and times.
- **One chat on several devices** (2026-12-24): an answer is shown on every device while it is written and goes on when
  its page closes; any device can stop it or send the next message (`tools/server_live_chats.h`).
- **Queue and Steer** (2026-11-09): messages typed while the model answers wait and go in order when it ends;
  Steer puts one into the answer under way (before its next tool step, or the answer stops and it goes at once).
- **Speech to text only**: `serverz -m none` runs Qwen3-ASR / Whisper without a chat model (a 2:43 voice message in
  25 s); a chat model loads later on request. On main since 2026-12-25 Whisper runs on the engine's shared matrix
  products, on XMX where the card has it: a 58-second recording at 27.3x real time on a B580 (24.2x before), 5.7x on a
  Core Ultra 5 245K's iGPU (5.4x).
- **From a phone, anywhere** (2026-11-05): through a Cloudflare Tunnel with a password, as an app on the home screen
  ([docs/remote-access.md](remote-access.md)). The terminal and folders stay off remotely unless you allow them.
- **API only** (`serverz --no-webui`, 2026-11-27): no web UI, for use behind a reverse proxy
  (`--trust-local-proxy` when the proxy runs on the same machine).
- **For monitoring**: a log like llama.cpp's and a `GET /metrics` in Prometheus format, as vLLM's (2026-11-12);
  `/health` answers 503 with `"loading"` or `"compiling"` while a model loads or its kernels compile (2026-12-11).
  A split model whose GPU failed answers new chat requests with 503 at once, in each API's own error format, before
  anything streams (2026.12.20.02, #242). A driver call that does not return for 180 s ends the program with an error
  naming the last kernel (exit code 3; `ARC_GPU_WAIT_S` sets the limit, 2026.12.17.01).
- **MCP servers' tools** for the model (`mcp.json`, 2026-11-04).

## 9a. Pictures

Qwen3.5 / 3.6 / 3.8, Qwen4, Flash Next, Gemma 4, Muse Glimmer and Inkling 2 (since 2026-12-18, one GPU) read pictures
with their projector (`mmproj`) next to the model. The encoder runs on the GPU, also when the model is split over
several.

- **On the B-series the Qwen4 and Qwen3.6 35B encoders run their matrix products on XMX** by default since 2026-12-18:
  a 1,200 x 900 picture (1,064 tokens) takes 420 ms instead of 727 on a Pro B60, 360 instead of 626 on a B580.
- **Their attention runs on XMX too** (`ARC_VIT_ATTN_XMX`), the default on the B-series for the Qwen models since
  2026.12.18.03: 260 ms on that B60 with both, 226 on a B580 (#121, #123).
- **On the Arc 140T and Alchemist** the Qwen encoders' matrix products run on XMX since 2026-12-22 (`ARC_VIT_XMX`): a
  140T 5,360 -> 3,901 ms (#127), an A770 1,427 -> 1,219 ms (#125).
- A picture is refused, with both sizes named, when the GPU has no room for the encoder's work.
- DeepSeek-V4.1 reads text only here; Inkling 2 reads pictures on one GPU, not on a split yet.

## 9b. Memory and projects (2026-11-02)

- **Memory:** "remember that …" saves a dated note in `MEMORY.md` in the data folder. Every new chat starts with
  the notes, whatever the model. You can see and edit them in Settings > Memory.
- **Projects**: a project is a folder of yours (a Google Drive folder through Drive for desktop
  too). Its chats read the folder's files, follow its `AGENTS.md`, keep a memory of their own and open the terminal
  there. Paths outside the folder are refused, links and junctions included. ([USAGE.md](../USAGE.md), section 4)

## 10. More hardware

- **NPU next to the GPU** for prompts (`--npu on`): Qwen3.8 27B +15 %, Gemma 4 12B +10 %
  ([npu-experiment.md](npu-experiment.md)).
- **Several GPUs** for one model (`runz` / `serverz --gpus N`):
  - `--split tensor` (the default) cuts every layer over the GPUs: Qwen dense, the 35B-A3B, Flash Next, Qwen4,
    DeepSeek-V4.1-Flash, Inkling 2 (2026-12-18) and Muse Glimmer (2026-12-20). Each GPU reads 1/N of the weights per
    token, and the KL on 2-4 shards matches one GPU's.
  - `--split layer` (since 2026-11-21) gives each GPU a range of layers, for slow links, unlike cards and models one
    card cannot hold: every model but DeepSeek-V4.1, Gemma 4 since 2026.12.24.01 (its 31B on Pro B50s: 1.1 tok/s on one
    card, 9.9 on two, 22.6 with its drafter, #285). Without
    `--tensor-split a,b,...` the shares follow each GPU's free memory (2026-12-10). On two A770s, one in a PCIe 3.0
    x4 slot, Qwen4 generated 42.0 tok/s by layers against 16.9 on the tensor split.
  - batched slots, images (2026-12-15) and MTP drafting (`--mtp`, 2026-12-10 by tensors, 2026-12-16 by layers) work
    over both splits, and DFlash2 since 2026.12.21.04; saved conversations do not yet;
  - the launchers choose the cards by number (`--main-gpu 1`, `--gpus 0,2`), and since 2026.12.25.01 from a list of
    them by name, with the free memory, the PCIe speed and where the model would be;
  - Inkling 2 drafts with DSpark on both splits (2026-12-18; checked on simulated GPUs, its speed there not measured
    yet);
  - failsafes cover a GPU that hangs.

  On two Pro B70s the 27B (Q6_K_L) generates 35 tok/s against 20.3 on one (2026-12-17). On 4 Arc Pro B60s the 27B
  generates 53 tok/s, 2.44x one card in the same run of 2026-10-31 ([multi-gpu.md](multi-gpu.md)).
- **Discrete Arc cards** (experimental): the B-series (B580 / B570 / Pro B50 / B60 / B65 / B70), the A-series
  (Alchemist: A770 / A750 / A580 / A380, on the Arc 140T's preset since 2026-11-16) and the Data Center GPU Max
  (its own defaults since 2026-11-21). The engine tells eight GPU kinds apart by their PCI ID, each with defaults of
  its own (`zero/gemm/kind.h`); XMX for the prompt GEMMs after a start-up check, and scripts that measure each
  setting ([xe2-tuning.md](xe2-tuning.md)). Users measured the 27B's 4K prompt at 2,972 tok/s on a Pro B70
  (2026-11-18), 1,984.6-1,991.8 on a Pro B60 on Linux (2026-11-22), 1,772-1,774 on an A770 on Linux (2026-11-23) and
  2,910 on one stack of a Data Center GPU Max 1550 (2026-11-21); a Pro B60 runs Qwen4 35B-A3B's precise 4K prompt at
  1,110 tok/s (2026-12-08). **Inkling 2 Mini** reads a 4K / 16K prompt at 2,527 / 2,567 tok/s on a Pro B70 and 1,818 /
  1,732 on a Pro B60 since its attention runs on XMX (2026-12-18). README, "Discrete Arc GPUs", has more.
- **Defaults per GPU kind from the owners' runs** (since 2026.12.11.02; each turns off with `=0`, the switches in
  [xe2-tuning.md](xe2-tuning.md)):
  - the B-series: the lean expert tile, the H8 XMX tile for Inkling 2's and Qwen4's fast-mode dense products and the
    Q8_0 experts' fast path (2026.12.18.05, a Pro B70, #122: Qwen4 fast 4K +7.7 %, +5.4-5.6 % and +15.8 % on Q8_0
    files; the fast mode's KL 0.0148 -> 0.0182, inside its limit), four more bit-for-bit ones in 2026.12.19.05
    (generation after 16K +1.1 %, the experts' steps 3-20 % faster), Qwen4 fast's XMX sparse attention (2026.12.16.04:
    a Pro B70 +2.5 % at 4K, +5.3 % at 16K);
  - Alchemist (A770 / A750 / A580): the faster verification above, and Inkling 2's dense prompt products in H8
    (2026.12.18.06, +10.3 %, #125);
  - the Arc 140T: the faster verification, its mixers' down product at 128 registers (Qwen4 fast 4K +2.7 %),
    Inkling 2's prompt products in H8 (+4.4 %) (2026.12.19.05, #127) and 32-token prompt tiles (2026.12.20.02);
  - the Arc 140V: Qwen4's precise prompt on decode + GEMM on XMX, 290.8 -> 333.6 tok/s at 4K (2026.12.20.02, #128);
  - the Arc B390: Qwen4's precise experts on XMX (2026.12.16.02, 514 -> 616 tok/s at 4K) and the lean expert tile
    for long MoE prompts (2026.12.20.02, each expert matrix 23-43 % faster in the kit, #126);
  - Core Ultra 100 iGPUs (the laptop): Qwen4's mixers and expert products in faster forms (2026.12.19.01-.03:
    a 4.5K prompt +8.6 % in fast mode, generation +1.0 to +1.8 % per step);
  - the B580, the B60 and the A770 16 GB in 2026.12.24.01: Qwen4's prompt experts with one scale a column and a token
    (`ARC_MOE_ONE`), read 4,096 tokens a step on the B580 and the A770. A 4K code prompt of UD-IQ4_XS on our test
    machine, with every expert in RAM: 2,862-2,864 tok/s on the B580 and 3,896-3,926 with `--mode fast`, 1,296-1,301 on the
    A770. The B60 has the B580's chip and is not measured yet;
  - Alchemist in 2026.12.24.01: MoE models write 7-9 % faster (two launches fewer a layer, an A770), and Qwen4's mixers
    run on XMX (prompts +2.6 to +5.6 %, lact-lab, #284 / #289);
  - the Pro B50 in 2026.12.24.01: Qwen4 writes up to 3 % faster (catduckgnaf, #303);
  - every Intel GPU on Linux's `i915` driver: the kernels go to the GPU in batches (`ARC_BATCH=64`, 2026.12.24.01): a
    Core Ultra 5 125H from 10.7 to 20.7 tok/s (#129).
- Xe2 / Xe3 iGPUs (Lunar Lake, Panther Lake) build the 8-lane kernels with 16 lanes; XMX engines are used after a
  start-up check where the GPU has them. Panther Lake's Arc B390 takes the discrete cards' H8 prompt path by default:
  the 27B's 4K prompt at 634-637 tok/s (issue #1, release 2026.11.18.06). Arrow Lake-H's Arc 140T reached 469.9 tok/s
  on the 27B's 4K prompt with its big tile, the default since 2026-11-30. Older Iris Xe / UHD iGPUs are told apart
  from Meteor Lake by the launchers.

## 11. Easy to start

A ready-to-use package (no compiler, no Python): unpack, double-click `zero-launcher.cmd`, pick a model that suits the
laptop's RAM, and the web UI opens. The launcher shows each model's memory plan, whether the options set fit, saved
presets and the running server's state and log, in Windows' light or dark mode with a tray icon (minimized, it waits in
the tray); `zero-server` does the same from a terminal (`list`, `start -Preset`, `-DryRun`, `logs`, `doctor`, `pull`);
one command connects the [Pi](https://pi.dev) coding agent. Since 2026-12-03 the launcher's main panel asks only for the
model (since 2026.12.25.01 the context, the prompt chunk and the GPUs are there too, each with a default); the rest
sits under Advanced. The switches worth trying are one list, [options.md](options.md) (`zero-server
start -Opt <id>`, `./zero-launcher.sh --opt <id>`, `OPTIONS` in Docker), and the default preset is the best setup
measured for your GPU. On Linux, `./zero-launcher.sh` is a terminal menu that downloads a model and starts the headless
server, with nothing but bash and curl, and [docker/](../docker) holds Docker files (run on Unraid with a B580 and with
B50s) and a Kubernetes file (not tested yet): [install.md](install.md#linux).
