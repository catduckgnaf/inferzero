# KV streaming for long contexts (design draft, 2026-12-20)

A draft for review, from the queue row "KV streaming for 1M-token contexts" (the user, 2026-12-20: "for 1M ctx..
we haven't tried kv streaming, maybe this is the way. For 1M ctx models we have to make kv streaming"). Nothing is
built yet. The numbers below are worked out from the models' shapes and the cards' link speeds; the link speeds are to
be measured before anything is promised.

**What to expect, plainly:** a dense model generating at 1M tokens on one discrete card runs at about 1-5 tokens a
second, set by PCIe, because every token reads the whole cache and most of it crosses the link. The sparse-attention
models (Qwen4's fast mode, Flash Next) read only the blocks their indexer picks, a few MB a token, and stay near
today's speed at 1M. The prompt at depth keeps the attention's speed either way.

## What it is

Today a model's KV cache lives in GPU memory, and `--ctx auto` stops where that memory ends. With KV streaming the
full-attention layers keep their newest positions on the GPU and their older 16-key blocks in host RAM. The
attention stays the model's own: the dense layers read every block (exact attention, KL <= 0.015, no block skipped);
the sparse layers read the blocks their trained indexer picks, as they do today. On a discrete card the blocks cross
PCIe; on an iGPU they are read from the same RAM.

Sliding-window layers (Glimmer's 39 ring layers, Inkling's 18, Gemma 4's) never stream: their rings hold only a window
and a chunk. DeltaNet layers have a state, not a KV cache. So only the full-attention layers take part:

| model (trained context) | full-attention KV | bytes a position | at its trained context |
|---|---|---|---|
| Qwen4 35B-A3B (1M) | 10 layers x 2 kv heads x 256, int8 | 10,400 K8V8 / 7,840 K8V4R | 10.9 / 8.2 GB at 1M |
| Inkling 2 Mini (1M) | 8 global cache slots (layers 5 and 23, and 11 and 17 three times in the loop) x 8 kv heads x 128, f16 | 32,768 | 34.4 GB at 1M |
| Muse Glimmer 1.5 30B (1M) | 13 layers x 2 x 128, int8 | 6,864 K8V8 / 5,200 K8V4R (V4R at 128 not built yet) | 7.2 / 5.5 GB at 1M |
| Qwen3.8 27B (262,144) | 16 layers x 4 x 256, int8 | 33,280 K8V8 / 25,088 K8V4R | 8.7 / 6.6 GB at 262K |
| Flash Next | 12 layers x 2 x 256, int8 | 12,480 K8V8 | 13.1 GB at 1M |

(K8V8: 2 x head + 8 bytes a head and position; K8V4R: 1.5 x head + 8; f16: 4 x head. 1M = 1,048,576 positions.)

Glimmer: since the kv_est fix its 1M fit one 24 GB B60 with the weights on the card, at the tight form's 1,024 chunk.
Under the user's chunk rule (2026-12-20: chunk 4,096, `--ctx auto` fits what VRAM is left) the 4,096 chunk's
working buffers take more, so its context on one B60 may come out below 1M, which makes it a streaming case too. To
recheck with `--plan-for` once the chunk rule is in.

## Where the blocks live

A full layer's cache becomes two ranges per kv head, in 16-key blocks as today:

- **recent:** the newest R blocks on the GPU, a ring of R block slots, as the shared rings (`engine_rings.h`) keep a
  window today; the newest position's block is always here, so writes go to the GPU only;
- **old:** every block before them, in host RAM (pinned USM host memory the GPU can read, as host weights are).

(The first blocks get no place of their own: with exact attention they have no special role. Kept as an option only
if the bench shows a reason, such as an access pattern.)

When the recent ring is full, its oldest block is copied to the host before its slot is written again: one block a
16 positions per layer and kv head, a copy-engine copy queued with the chunk that overwrites it (a guard like
`att_guard`). Generation moves one block a 16 tokens; a 4,096 prompt chunk moves 256 per layer and head.

R is what the GPU has room for after the weights, the rings, the working buffers and the staging buffers; the plan
sets it, so a conversation that fits never touches the host.

## Dense layers: every old block, through a staging ring

**The copy, not a direct read.** A kernel could read the host blocks over PCIe itself (zero copy). For one token's
attention that reads each block once per kv head, so the link is used as well as by a copy. In the prompt it does not
work: the attention's work-groups read the same keys once per query tile, so a 4,096 chunk would cross the link
dozens of times. So the old blocks come to the GPU over the copy engine, into staging buffers, and the attention reads
them there. (Zero copy stays an A/B switch for generation, where it saves the staging memory.)

**In pieces, with the online softmax carried over.** Staging a layer's whole old range is too big (Inkling at 1M:
~4 GB a slot). The old range is staged in pieces of 128-256 MB in a ring of 2-3 buffers. The attention runs over its
ranges in position order: the staged pieces one after another as each lands, then the recent ring. Each launch
carries the running max, sum and accumulator in a small buffer and the last one writes the output: the split the
decode attention already uses (`attn_dsplit`'s partials and their combine), applied across launches. The result is
KL-checked, not promised bit for bit against the all-GPU path; with streaming off nothing changes.

**One layer ahead.** Layer l+1's first pieces copy while layer l computes (the expert cache's double buffering,
`xcache.h`). The copy and compute engines run at the same time on every Arc card; the queue waits only on the piece
the next launch reads.

## Sparse layers: only the picked blocks

Qwen4's fast mode and Flash Next run QSA on every attention layer: an indexer (4 heads x 128) scores pooled keys (one
per 4 positions) and each token attends to the top 2,048 keys. This is the model's trained attention, not a skip we
add. So on those layers only the picked keys need to reach the GPU:

- **the indexer's pooled keys stay on the GPU:** it scans all of them every token (128 f32 values a 4 positions and
  layer: 1,280 bytes a position over Qwen4's 10 layers, 1.3 GB at 1M);
- **the picked K / V blocks are gathered from host RAM:** 2,048 keys x 2 kv heads x 520 bytes = 2.1 MB a layer and
  token, 21 MB over 10 layers at K8V8. The picks come in groups of 4 keys and the cache's blocks are 16, so at worst
  4x that, 85 MB. These are scattered reads, each used once, which is where a direct read by the attention kernel (zero
  copy) fits better than hundreds of small copies: the kernel reads its picked blocks from host memory over the link;
- **the recent ring on the GPU** as for the dense layers; picks inside it are read there.

At 25 GB/s that is 1-3.5 ms a token of link time, against ~20-40 ms of the token's own work: QSA generation at 1M
stays close to its speed at short contexts. The precise mode (dense attention on the same layers) streams everything,
as the dense models do.

In the prompt a chunk's 4,096 queries pick different blocks, so their union is most of the cache: the prompt streams
the old range as for the dense layers, hidden behind the attention as below.

## What PCIe bounds generation to

One token of a dense layer reads every old block once. The GPU's own work for a token (weights, resident KV) is tens
of milliseconds; at 1M the copy is far longer, so nothing hides it:

**time a token ~ (KV total - KV on the GPU) / link speed + the GPU's own work**

so every GB the GPU keeps saves 40 ms a token at 25 GB/s. Links: B60 PCIe 5.0 x8 (~31.5 GB/s raw, ~25 GB/s expected
for host-to-device copies), A770 PCIe 4.0 x16 (about the same), B580 PCIe 4.0 x8 (~half); the B70's link to check.
All to measure (step 1 below).

| case | streamed a token | at 25 GB/s | tokens/s at most |
|---|---|---|---|
| Qwen4 35B-A3B at 1M, one B60, fast mode (QSA) | 21-85 MB | 1-3.5 ms | near today's |
| Qwen4 at 1M, one B60, precise, ~6 GB of KV on the card: K8V8 / K8V4R | ~5 / ~2.2 GB | ~0.2 / ~0.09 s | ~5 / ~10 |
| Inkling 2 Mini at 1M, one B70, ~8 GB of KV on the card (f16) | ~26 GB | ~1 s | ~1 |
| Inkling 2 Mini at 1M, one B60, ~4 GB on the card | ~30 GB | ~1.2 s | ~0.8 |
| Glimmer at 1M, if its plan keeps ~4 GB of KV on a B60: K8V8 / K8V4R | ~3.2 / ~1.5 GB | ~0.13 / ~0.06 s | ~7 / ~15 |
| 27B at 262K, a 16 GB card (A770), ~3 GB of KV on it: K8V8 / K8V4R | ~5.7 / ~3.6 GB | ~0.23 / ~0.14 s | ~4 / ~7 |

(The "on the card" figures are placeholders until `--plan-for` gives each card's room; the formula is the point.)
K8V4R's 4-bit V cuts what streams by a quarter (Inkling's f16 cache by more, if it gets an int8 form). Two cards with
the tensor split each hold and stream half the kv heads over their own links: the same context at twice the speed.

## The prompt: the copy hides behind the attention

A chunk of T tokens reads each old block once per layer and does 4 x (q heads a kv head) x head x T operations on each
key and value of it. Per byte that crosses the link, at T = 4,096:

- Qwen4 / the 27B (8 / 6 q heads a kv head, 256, int8): 4 x 8 x 256 x 4,096 / 520 = ~65,000 / ~48,000 operations a
  byte;
- Glimmer: 4 x 16 x 128 x 4,096 / 264 = ~127,000;
- Inkling (3 q heads a kv head, 128, f16): 4 x 3 x 128 x 4,096 / 512 = ~12,000.

At ~100 TOPS of int8 XMX in practice and 25 GB/s, the attention needs ~4,000 operations a byte to keep up with the
copy. So a 4,096 chunk's attention takes 3x (Inkling) to 30x (Glimmer) as long as copying its old blocks: the copy
hides, and the prompt at depth keeps the attention's speed, as without streaming. The cost is the staging memory taken
from the recent ring. (DP4a-only cards do ~4x fewer operations a second: a 4x larger margin. Inkling's f16 attention
has the smallest margin; a chunk below ~1,400 tokens would no longer hide it.) The prompt at depth is long either way:
Qwen4's precise attention at 1M depth is ~7 s a 4,096 chunk at 100 TOPS.

## The iGPU

The iGPU reads RAM directly at its full speed, so there is nothing to copy: the cache grows past the GPU's share of
RAM (the driver's limit), its old blocks allocated as host memory the GPU reads. The attention kernels read two ranges
(the GPU share and host memory) without staging. The RAM's speed (the laptop: ~100 GB/s) and size bound it.

## One form for every GPU: where an old block lives

A layer's KV is a list of ranges, each with its link, and the attention kernels take two of them, whatever the model:

| link | where the old blocks are | how they reach the attention | GPUs |
|---|---|---|---|
| `direct` | host RAM | read in place, no copy | iGPUs |
| `host` | pinned host RAM | the copy engine stages them into a GPU ring; QSA's picked blocks may be read in place | every discrete card |
| `peer` | another GPU's spare VRAM | copied or read over PCIe from that card | two or more cards whose driver allows it (`zeDeviceCanAccessPeer`; not Alchemist under Windows) |

The link is chosen at load by a short timed copy and a scattered read on this machine, the fastest working one kept and
printed; a switch overrides it. A transport that fails falls back to the next one with a log line. `peer` only where it
measures faster than `host`.

## The plan, `--ctx auto` and the RAM

- `--plan-for` and `--ctx auto` count the host part and the staging buffers, and print them: "KV: N GiB on the GPU,
  M GiB in host RAM, staging P MB x 3".
- Only when asked (the user, 2026-12-20: "Only when asked"): `--ctx auto` stays on the GPU and never streams KV
  by itself. Host RAM for KV is used only with an explicit `--ctx N` past the GPU's room, or `--kv-host` /
  `ARC_KV_HOST_GB`, and the load says so. The host part is bounded by the free RAM less what the system keeps (as the
  RAM tier and the prompt checkpoints are).
- The chunk stays 4,096 where the user's rule gives it; streaming never shrinks it.

## Snapshots, saved conversations, splits

- **Rewinds and snapshots:** a full layer's positions are append-only, so a snapshot or a rewind is a position, as
  today. Host blocks below it stay valid; blocks above it are written again.
- **Host snapshots and prompt checkpoints:** carry nothing new (the full layers keep every position).
- **Saved conversations:** the saved state's ranges include the host blocks, written from host memory directly; a load
  puts them back into host or GPU blocks by position, as the rings' saved window is put back today.
- **Tensor split:** each GPU holds its kv heads' blocks and streams them over its own link (the shards' mirrored
  calls). **Layer split:** each stage its layers'.
- **Slots:** each slot's old blocks in host RAM; the staging buffers are shared, one slot runs at a time.

## Order of work

1. Measure: host-to-device copy speed, scattered direct reads (the QSA case) and copy / compute overlap on the laptop
   and in an owner's run (B60, B70), with a small bench (`bench/`), before any number goes in the docs.
2. The iGPU form (no copy): two ranges in the attention kernels, the plan's count; KL at 128K / 256K on the laptop.
   Before Inkling 2 streams: its global layers' int8 KV (K8V8, or K8V4R once the shared attention takes Inkling),
   KL-checked, done when Inkling moves onto the shared attention. It halves or more what streams (34.4 GB at 1M in
   f16 to ~17 GB in K8V8) and lifts its prompt margin from 3x to ~6x.
3. QSA's gather from host memory (Qwen4 fast mode): the biggest win for the least code.
4. The dense discrete form: the recent ring with its spill, the staging ring, the carried softmax state; KL against
   the all-GPU path at a context that fits both ways (32K with R forced small), and `--snap-test` / `--ckpt-check`.
5. `--plan-for`, `--ctx auto`, the server's saved conversations; test_plan_for.
6. Owners' runs at 256K, 512K and 1M on a B60 / B70: generation against the bounds above, the prompt at depth.

Not in it: block skipping or any approximate attention beyond a model's own trained sparsity; a CPU share of the
attention (as `ARC_XCPU` does for experts): possible later, measured.
