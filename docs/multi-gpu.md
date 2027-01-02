# Multi-GPU: one model split over several GPUs

`runz --gpus N` splits a dense Qwen3.5 / 3.6 / 3.8 model (the 27B, the 9B, the 4B), the Qwen3.6 35B-A3B MoE
(and fine-tunes of it such as Ornith 1.5 35B), Qwen4 35B-A3B, Qwen3.8 Flash Next or DeepSeek-V4.1-Flash over N GPUs with
tensor parallelism, Inkling 2 and Muse Glimmer 1.5 too; see "Mixture of experts", "Flash Next", "DeepSeek-V4.1-Flash",
"Inkling 2" and "Muse Glimmer" below. Each GPU reads 1/N of the weights per token, so token generation can get up to N
times faster. Generation is bound by memory bandwidth, so this is the only kind of split that speeds it up; a layer
split (`--split layer`) only adds capacity. It takes every model but DeepSeek-V4.1.
The server uses both: `serverz --gpus N` (see "The server" below).

```
.\bin\runz C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --bench-pp 512 --n 64 --gpus 2
.\bin\runz C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --bench-pp 512 --n 64 --gpus 3
.\bin\runz C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --bench-pp 512 --n 64 --gpus 4
```

The output adds:
- **per prompt run:** how many sums the GPUs made and how long GPU 0 waited in them;
- **after generation:** the sums per token (2 per layer: 128 for the 27B) and the milliseconds of each token spent
  waiting for them.

## The switches

Environment variables, read once per process (the one-GPU switches: [tuning.md](tuning.md)).

| Switch | Default | What it does |
|---|---|---|
| `ARC_GPU_ORDER=a,b,...` | from the host links (2026-12-02, #113) | the GPUs in this order, by their numbers in the driver's list (`1,2,0`; `0,1,2` keeps the driver's). One number picks a one-GPU run's card (`1`). Not set, on alike discrete cards: the GPUs are ordered by their copies to and from host memory, timed once at the start (16 MiB each way, the best of 3), so GPU 0, which does the most, is the best-linked card. A split orders the cards it takes; a one-GPU run takes the best-linked of all (since 2026-12-12, #162) and says which. Cards timed while another program used them can rank wrong: delete `gpu_order.txt` to time again. Unlike cards keep the driver's order. Links within 15 % of the best keep the driver's order. The order is kept in `gpu_order.txt` in the data folder until the driver or the GPUs change; the start line says it ("GPU order 1,2,0, from the host links"). In the launchers: `zero-server start -GpuOrder 1,2,0`, the Windows launcher's Advanced > GPU order, `zero-launcher.sh --gpu-order 1,2,0`; or choose the cards: `zero-launcher.sh --main-gpu 1 --gpus 0,2` (`zero-server start -MainGpu 1 -Gpus 0,2`) is `--gpus 3` with `ARC_GPU_ORDER=1,0,2` ("Choosing the cards" below) |
| `ARC_TP_SIM=1` | off | every shard on GPU 0, on its compute queues in turn: correctness only, not speed ("Accuracy" below) |
| `ARC_TP_SUM=f32`, `ARC_TP_RS_MIN=N` | the f16 reduce-scatter from 64 rows | the one-step f32 sum for prompts too; the rows from which the reduce-scatter runs |
| `ARC_TP_P2P=0` / `1` | by the links timed at load, where the driver reports peer access | the sums through host memory always / directly whenever there is peer access ("Sums straight between GPUs") |
| `ARC_TP_PIPE=0`, `ARC_TP_PIPE_PIECES=N` | on, 2-8 pieces of ~2 MB | the prompt sums in pieces that overlap their copies ("The sums in pieces") |
| `ARC_TP_STAGE_PRE=0` | on | each GPU's host staging buffer grown at the first long prompt, as before 2026-11-19, instead of sized at load (4 Data Center GPU Max 1550 stacks: the growth on every shard at once failed 7 runs in 56; PR #48). On main a7ad141 there: 0 of 30 runs failed; the 27B's decode step 19.7-20.0 ms with the sums through host memory, 20.4-20.9 with `ARC_TP_P2P=1` |
| `ARC_TP_DEVSYNC=1` | off (2026-11-24, hibagus #90) | a generated token's direct sums meet on the GPUs: each GPU writes the sum's number into a slot in every receiver's memory after its copies, and waits on its GPU for every sender's (Intel's memory-semaphore calls; 32-bit numbers, zeroed by all GPUs together before they reach 2^31). Set, generated tokens' sums take the direct path; the start line names the form or why it is not used. 2 x Pro B70 with `ARC_TP_P2P=1`: 27B +10.4 %, 35B-A3B +7.2 %, the logits the same; four Max 1550 stacks over Xe Link slower (not there). Linux drivers 25.18 / 26.40 only so far |
| `ARC_TP_EVSUM=1` | removed 2026-11-24 (#89) | the same idea on GPU events: it hung or failed on several drivers (two and four Pro B60s on Windows: the driver's abort at the first generated token; 2 x B70 on 26.40: a hang). Set, it says it was removed |
| `ARC_TP_OVERLAP=1`, `ARC_TP_LM=1` | off | the prompt sums beside the next chunk's work; `LM`: a dense split model with resident weights runs its prompts layer by layer without the overlap (to measure the two apart) |
| `ARC_TP_ATT_QSPLIT=1` | off | a MoE model's attention divided by q-head where it would otherwise stay whole on every GPU, Flash Next and Qwen4 included ("Mixture of experts") |
| `ARC_TP_ATT_KVSPLIT=1` | off | a MoE model's attention divided by kv-head over the first GPUs when there are more GPUs than kv-heads (the 35B over 3); the others skip it ("Mixture of experts"). The launchers' switch "Attention by kv-head (3+ GPUs)" (`-Opt kv_split`, `--opt kv_split`) |
| `ARC_TP_SH_SPLIT=1` | off | a MoE model's shared expert divided by columns, in tiles of 256, where it is at least 512 wide and a multiple of 256 (the Qwen3.5 / 3.6 35B, Qwen4); other widths (Flash Next's 640) stay whole, with a line in the log. With more GPUs than tiles, the last ones hold none of it ("Mixture of experts"; #184 by catduckgnaf) |
| `ARC_TP_WEIGHTS=a,b,...` | even shares | the tensor split's shares by weight, one positive number per GPU in rank order (`1.1,1.1,0.8` or `2,2,1,1,1,1`): each GPU's DeltaNet heads, FFN columns, experts and vocabulary rows in that proportion, for cards with different memory or speed (also works with `ARC_TP_ATT_QSPLIT=1`). A wrong count or value stops the load with an error. `runz --gpus N` prints each GPU's weight bytes per block (2026-12-10, #139 / #137 by catduckgnaf) |
| `ARC_TP_RG_GU=0` | on | a split MoE model's expert gate / up on `moe_rg`; `0`: per tile |
| `ARC_TP_TIMEOUT=s` | 120 (5 to 3,600) | the failsafe's limit for a sum, counted again from each expert read from the SSD ("When a GPU hangs") |
| `ARC_XRAM_GB=N` / `0` | up to 32 GiB per GPU, 128 GiB in all | experts kept in RAM ("Experts in RAM") |
| `ARC_PP_XRAM=1` | off | a layer split: one context a GPU, Windows counts its expert RAM once, not per GPU (#219) |
| `ARC_HYBRID=1` | off (#341) | `--split layer`: a reply's large dense products (passes of 1-8 rows) computed by all the split's GPUs, each a slice of the rows, bit for bit; the slices are held twice. Fast mode, no streamed experts, all GPUs on one Level Zero driver (an A-series beside a B-series card may be on two: left out, said at load); a helper that throws or gives no answer in time costs no request, a driver error ends the program, as elsewhere; not while an `ARC_PP_PIPE` prompt runs |
| `ARC_HYBRID_SHARES=a,b,...` | equal | with `ARC_HYBRID=1`: GPU g's share of the rows; 0 leaves a GPU out |
| `ARC_PP_PIPE=1` | off (#319) | `--split layer` prompt chunk pipeline over all the split's GPUs (bit for bit) |
| `ARC_PP_PIPE_SEG=n` | 8 | with `ARC_PP_PIPE=1` on a server with several slots: a prompt goes in calls of n pieces (2-64) while every expert is cached (a partial expert cache stays at 2). More pieces keep the GPUs busier between two calls, and a request that arrives meanwhile waits longer (16 vs 8 on a 60K prompt: ~17 % less prompt time, against up to 12.7 s in place of 7.2 s for a short request beside it; #341) |
| `ARC_SYSMAN_VRAM=0` | on (Linux discrete GPUs) | disables the cross-process free-VRAM cap (`zesMemoryGetState`) on single-GPU and tensor-split memory plans so plans use the driver's reported card memory instead of the tightest card's free VRAM |
| `ARC_TP_PARALLEL_LOAD=1`, `ARC_TP_LINKS_SIM=1` | off | the shards loaded together; the links timed under `ARC_TP_SIM` (tests) |
| `ARC_TP_HANG`, `ARC_TP_OOM`, `ARC_TP_F16_LIMIT`, `ARC_FAKE_OOM`, `ARC_FAKE_OOM_LIST` | off | failsafe tests ("When a GPU hangs"). `ARC_FAKE_OOM=-N` refuses every N-th launch before it runs, as a real shortage does; `ARC_FAKE_OOM_KERNEL=name` counts only the kernels with that in their name |

## Choosing the cards

**In the launchers' list** (2026-12-25): with two or more GPUs, the window and the Linux menu list them by name with
their free memory, PCIe speed and where the model would be. Tick one, or several and mark the main one, then Tensor or
Layer split; [USAGE.md](../USAGE.md) section 3 has the details. A split over unlike cards needs Layer.

**On the command line** (`--main-gpu`, `--gpus a,b`), which wins over what the list saved:

The launchers write the choice of cards into `--gpus` and `ARC_GPU_ORDER` (first = main = GPU 0 of the split, then the
rest in the order given), so you can pick the main card and tick the others in any order. The cards are numbered as
`ARC_GPU_ORDER` and `--gpu-order` number them: by the driver's list, from 0.

| Launcher | Choice | Written as |
|---|---|---|
| `zero-launcher.sh --main-gpu 1 --gpus 0,2` | main card 1, then 0 and 2 | `--gpus 3`, `ARC_GPU_ORDER=1,0,2` |
| `zero-launcher.sh --gpus 2,0` | cards 2 and 0, in that order | `--gpus 2`, `ARC_GPU_ORDER=2,0` |
| `zero-launcher.sh --main-gpu 2` | one GPU, card 2 | `ARC_GPU_ORDER=2` (as `--gpu-order 2`) |
| `zero-launcher.sh --gpus 3` | as before: three cards | `--gpus 3`, the order from the links |

- `--main-gpu N` is put first, and taken out of the `--gpus` list if it is there; if it is not, it is added first.
- A list has two cards or more, no card twice. A card the system does not show is refused with a message (the
  Intel GPUs found, from `lspci` on Linux and Windows' display adapters; not checked when `ZE_AFFINITY_MASK` is set).
- `--main-gpu` / `--gpus a,b` and `--gpu-order` together are refused: they set the same order. `--gpus N` (a count) and
  `--gpu-order` work as before.
- Windows: `zero-server start -MainGpu 1 -Gpus 0,2` (the launcher window's own GPU order field, Advanced, is the same
  `-GpuOrder`: the list follows it). Checked in Windows PowerShell 5.1 and PowerShell 7 on a computer with one GPU, not yet on several.

## Which split, and balancing VRAM across cards

There are three ways to run one model over several cards. This section says when to try which, and how to move memory
from a full card to one with room.

**Read the numbers as percentages.** They come from different releases, drivers, cards and prompts, and the speeds have
moved since the older ones: three Pro B50s read a 4K prompt of the same 35B at 1,528 tokens/s on 2026-12-04 and at
2,296 on 2026-12-09, with a newer release. Compare the two sides of one row, which ran on the same
machine, never tokens/s between rows. A percentage can change with a release too, so time your own model both ways.

### The three options

| | Option | How | One reply | Long prompts | Memory |
|---|---|---|---|---|---|
| 1 | Tensor split | `--gpus N` (the default) | every card works on every token, and waits for the others' sums after every layer | the sums are large, so the slowest link sets the pace | what a model's rules do not divide is on every card, for some models the context too |
| 2 | Layer split | `--gpus N --split layer` | the cards take turns: about one card's speed | one hand-off a chunk; `ARC_PP_PIPE=1` has all cards work at once | each layer and its context on one card only |
| 3 | Hybrid layer split | option 2 with `ARC_HYBRID=1` and `ARC_PP_PIPE=1` | as 2, but the large dense products are computed by all cards | as 2 with the pipeline | as 2, and the shared slices are held twice (0.75 to 7 GiB in all so far) |

"Hybrid layer" is this page's name for option 3: still a layer split, each layer with its context on one card, but
the other cards compute part of that layer's large products instead of waiting. It is not a tensor split and a layer
split in one model. It is opt-in, and needs fast mode, every expert on the cards and all cards on one driver; the load
says when it is left out. With a DFlash2 drafter the prompt pipeline runs serially.

So far it has only won on Linux with B-series cards. On two A770s under Windows it made replies 41 to 48 % slower, as
each exchange between the cards takes about 0.4 ms there (lact-lab, #341). Leave `ARC_HYBRID` off on such a machine.

### Where to start

| Your setup | Try first | Why |
|---|---|---|
| A dense model (Qwen3.8 27B, Muse Glimmer), two to four alike cards | 1 | nearly all of its weights divide, so each card reads less a token |
| The same, a card on x4, long prompts matter most | 2, or 3 on Linux with B-series cards | the sums of a prompt wait for the slow link; replies may still be faster with 1 |
| A MoE model (Qwen4 35B-A3B, NemoChonk) | 3 on Linux with B-series cards, else 2 | few weights are read a token, so the waits for the sums weigh more |
| The Qwen3.6 35B-A3B and its fine-tunes | 1 and 2, timed | it has gone both ways, see below |
| Cards of different kinds (an A770 with a B580) | 2 | the tensor split needs one kind, or cards of one die such as a Pro B60 with Pro B50s |
| A MoE model that fits one card | one card | a split can be slower; the other card can run a second model |

### Examples

Tensor split against layer split, the same machine and model in each row. Plus: the tensor split is faster.

| Model | Cards | Reply | Prompt | From |
|---|---|---|---|---|
| Muse Glimmer 1.5 30B IQ3_S (dense) | 2 Pro B60, PCIe 5.0 x8 | +71 % | +79 % (128K) | SergeyDevWeb, #121 |
| Muse Glimmer 1.5 30B Q8_0 (dense) | the same | +83 % | +80 % (128K) | SergeyDevWeb, #121 |
| Qwen3.8 27B IQ3_S (dense) | 2 Pro B60, one in an x4 slot | +57 % | -45 % (4K) | MaineTim, #44 |
| Qwen3.6 35B-A3B fine-tune Q4_K_M (MoE) | 3 Pro B50, PCIe 3.0 x8 / x8 / x4 | about +18 % | about -7 % | catduckgnaf, #59 |
| Qwen3.8 35B-A3B distill Q4_K_M (MoE) | 2 A770, PCIe 4.0 x8, Linux | -9 % | +9 % (4K) | zchef2k, #131 |
| Qwen4 35B-A3B UD-IQ4_XS (MoE) | 2 A770, Windows | -53 % | +19 % (4K) | hansong80, #125 |
| Qwen4 35B-A3B UD-Q4_K_M with MTP (MoE) | 2 Pro B60, PCIe 5.0 x8 | -33 % | +13 % (128K) | SergeyDevWeb, #121 |

In the Qwen4 row with MTP fewer drafts were accepted on the tensor split, which is part of the difference.

What hybrid layer adds to a plain layer split (`ARC_HYBRID=1`, replies):

| Model | Cards | Reply | From |
|---|---|---|---|
| NemoChonk UD-Q4_K_XL | Pro B60 and 4 Pro B50 | +61 % | catduckgnaf, #360 |
| A dense Qwen 9B Q8_0 / with MTP | the same | +62 % / +37 % | catduckgnaf, #360 |
| Qwen4 35B-A3B Q4_K_M with MTP | the same | +6 % | catduckgnaf, #360 |
| NemoChonk UD-Q4_K_XL | 2 Pro B70 | +23 % | Chief-Parrott, #360 |
| Qwen3.8 27B IQ3_S (dense) | 2 Pro B70 | +23 % | hibagus, #360 |
| Qwen3.8 27B, Qwen3.5 9B, Qwen4 35B-A3B, Tiel-Coder 35B-A3B | 2 A770, Windows | -41 to -48 % | lact-lab, #341 |

Hybrid layer against the tensor split: NemoChonk UD-Q4_K_XL fine-tune with MTP, a Pro B60 and four Pro B50s (PCIe 3.0,
two of them x4), Linux, one chat of 16,384 (catduckgnaf, #341 and #372):

| Tensor split | Code | Prose | Editing | 12K prompt |
|---|---|---|---|---|
| `ARC_TP_WEIGHTS=2.4,1,1,1,0.5`, 74 % of the B60's experts on the card, same build | +27 % | +20 % | -6 % | +127 % |
| `ARC_TP_WEIGHTS=1.6,1,1,1,1`, every expert on the cards, two days and a build later | +14 % | +18 % | -10 % | +100 % |

Fitting every expert narrowed the gap on code and did not close it. Editing, where most drafts are accepted, is the one
case where the tensor split won. The second row compares two builds, so read it as a direction. For this model the
tensor split also repeats each chat's context on every card: at 2 x 245,760 only 62 to 82 % of a card's experts fit,
while the layer split holds all of them at 4 x 262,144.

### Moving memory between the cards

A drafter, the image encoder and the largest share of the work are on GPU 0, so it fills first. Give it less of the
model:

| Split | Setting | What moves |
|---|---|---|
| Tensor | `ARC_TP_WEIGHTS=0.8,1.2` (an environment variable) | FFN columns, experts, DeltaNet heads, vocabulary rows |
| Layer | `--tensor-split 2,3` | whole layers, each with its context |

`--tensor-split` is for the layer split only, in spite of its name. In both, the first number is GPU 0's, in the order
of `ARC_GPU_ORDER`.

1. Start with a little less on GPU 0 and `--ctx auto`, or with the `--ctx` you need.
2. Read the lines of the load. Each card says what it could hold, and the smallest number is the context you get:

   ```
   --ctx auto: shard 0 (GPU 0, 15.60 GiB): 217088 tokens      (tensor split, with weights set)
   --ctx auto: shard 1 (GPU 1, 15.60 GiB): 204800 tokens
   --ctx auto: stage 0 (GPU 1, layers 0-23): ... tokens       (layer split)
   ```

3. Take work from the card with the smallest number, and stop when they are close.
4. For a MoE model, look at `expert cache ... (100 % of ...)` on every card as well. Below 100 % the rest is read from
   RAM or the SSD. A smaller `--ctx` often gives more speed than a better balance.

What it did on four Pro B50s (Qwen4 35B-A3B Q4_K_M with MTP, tensor split, 4 x 262,144, one run each):
`ARC_TP_WEIGHTS=0.7,1,1,1` raised the experts on GPU 0 from 67 to 90 %, and with them one chat by 6 %, four chats by
8 % and a 16K prompt by 1 %.

**Weights are for memory, not for a slow link.** With one of three Pro B50s on x4 instead of x8, replies were 2 %
slower (35B-A3B, tensor split), and giving that card less work won 1.4 % on prompts and nothing on replies. Put the
x4 card last with `ARC_GPU_ORDER` instead: GPU 0 does the most.

**A layer split can look lopsided and be right.** catduckgnaf's NemoChonk server runs `--tensor-split 3,11,10,9,7`
with the Pro B60, its largest card, first. That card also holds the head, the drafter, the image encoder and the
largest slices of the experts (split experts, #371, not on `main`), so it gets the fewest layers.

## Two ways to split: by tensors or by layers (`--split`, 2026-11-21)

`runz --gpus N --split tensor` (the default) is everything below: each layer's matrices are cut over the GPUs, and
their partial results are summed after every layer. For one request it's the fast form on matching cards with good
links, as every GPU works on every token.

`runz --gpus N --split layer` and `serverz --gpus N --split layer` give each GPU whole layers instead
(`zero/mgpu/engine_pp.h`, a stage engine per GPU). GPU 1 embeds the token and runs the first layers, then hands its
rows to GPU 2, and so on. GPU 0 runs the last layers, the norm and the head. (GPU 0 has the head because the server
drives the stage that has the logits, and its threads work on GPU 0.) There are no sums per layer, only one hand-off
between two GPUs per chunk or token.
- **In the server:** it drives the last stage, and each call that changes a conversation runs on the earlier stages
  first, in layer order: prompt chunks, generation steps, `--slots` and their batched steps, binding a slot, resets
  and snapshots (`zero/mgpu/tp_mirror.h`). `--ctx auto` sizes every stage on its own GPU and takes the smallest
  context that all of them fit. A stopped request stops between prompt chunks, not inside one.
- **What it is for:** links too slow for the sums (PCIe 3.0 without peer access, chipset x4 slots, two A770s on
  Windows), cards of different kinds, and models too big for one card without paging.
- **Unlike cards (2026-11-22):** each stage compiles its kernels for its own GPU (`rcl::device_for` in `zero/clrt.h`)
  and reads that GPU's features (8 or 16 lanes, XMX, 2D loads), so a B60 and an A770 can share a model. GPUs are taken
  GPU 0's kind first, then other discrete cards, then integrated ones. On unlike cards each runs its own kernel forms,
  so the logits are a KL check against one card, not bit for bit. The tensor split allows same-die Battlemage GPUs on
  one driver (BMG-G21 such as Pro B60 + Pro B50, or BMG-G31 such as Pro B65 + Pro B70; exact-ID matches come first
  unless `ARC_GPU_ORDER` is set; `ARC_TP_WEIGHTS` sets each card's share, `--ctx auto` takes the smallest
  context of the shards, each probed on its own card, every card plans with its own free memory, and the smallest card
  decides whether the decoded weights stay resident), and otherwise stays one device ID (its shards share GPU 0's
  kernel target).
- **Two Level Zero drivers:** Linux's compute runtime can list unlike cards on separate drivers (a B60 on one, an A770
  on the other, #57). The layer split takes GPUs from every driver, GPU 0's first. A GPU on another driver gets that
  driver's own context (`Dev::zctx`) for its memory, kernels and lists. The stages hand rows over through host memory,
  so nothing crosses contexts. The tensor split stays on GPU 0's driver.
- **What it is not:** faster than one card for a single request. A token visits the GPUs in turn, so generation runs
  at about one card's speed, a little less for the hand-offs.
- **Choosing the cut:** `--tensor-split a,b,...` gives each GPU's share of the layers, in GPU order (e.g. `1,3`: a
  quarter on GPU 0, the last layers). When omitted, `--split layer` queries each GPU's cross-process free local VRAM
  via Level Zero Sysman (`zesMemoryGetState`), splits layers proportionally, and logs `(auto VRAM x/y GiB)`. Where
  Sysman is unavailable (or under `ARC_TP_SIM=1`), it falls back to equal shares. The launchers' option "Multi-GPU by
  layers" sets `--split layer`. `ZES_ENABLE_SYSMAN=1` is set for that alone, before the process's first `zeInit` (a
  user's own setting is never touched), and a stage's memory plans then count its GPU's free VRAM, not the card's
  whole memory, so another server's share is respected; `--ctx auto` computes each stage without its `ctx-auto.txt`
  row, which the free VRAM would move.
- **At load:** a dry probe of every stage, each on its own GPU with the plan the load gives it, refuses one that
  cannot hold its layers -- under the auto VRAM shares always, with `--tensor-split` given only where no context
  fits at all -- saying the GPU and its layers, what they need and what the GPU has less the driver's part, and the
  ways out (`--ctx <fit>`, `--tensor-split`, fewer GPUs). After a load, a stage that would page says so, as the
  tensor split's shards do (`runz --must-fit`: exit code 6).
- **Accuracy:** the same kernels on the same rows in the same order as one GPU, so the logits are the same bit for bit.
  Checked under `ARC_TP_SIM=1` (every stage on GPU 0) against one GPU, byte for byte over the prompt and every
  generated token: the 4B and the 27B, 2 and 3 stages, prompts of 40 and 2,290 tokens, chunk by chunk and layer-major
  (512-token chunks).
- **MTP drafting (`--split layer --mtp`, since 2026-12-15, opt-in):** the last stage (GPU 0) alone loads the MTP block
  or the external `mtp-*.gguf`, and drafts alone. Every stage checks the drafts in one pass (`verify()`, mirrored) and
  keeps what it needs to take rejected ones back: its own DeltaNet, QSA and PLE state.
  - **Where it does not fit:** a dry load per stage says so before the real one, and the run goes on without drafting,
    with a warning.
  - **In the log:** `MTP drafting on the split: on / off` and `MTP rollback state by stage:`; with `ARC_MTP_TRACE=1` also
    `MTP_PLACEMENT` and `MTP_DRAFT_IDS`.
  - **Not on a layer split:** drafts of several requests checked in one batch.
  - **Speed:** it wins on dense models and can lose on MoE models (docs/before-after.md, 2026-12-15).
- **DFlash2 drafting (`--split layer --dflash`, since 2026-12-21):** the drafter reads features of 5-8 of the
  model's layers, which a layer split puts on different GPUs. Each stage loads only the drafter's `fc` columns for its
  own target layers and adds its share into the context accumulator, which passes to the next stage with the rows
  after every call (`Engine::dfl_hand_out` / `dfl_hand_in`, through host memory: n_embd floats a token). The last
  stage holds the drafter itself and its rings. Each stage's products are one GPU's, so the accumulator, the drafts
  and the logits are one GPU's bit for bit: `--dump-logits` the same over 2 and 3 stages as one GPU (Muse Glimmer,
  the Qwen3.6 35B-A3B), the drafts accepted the same. The log says `layers a-b capture n of N target layers` per
  stage.
- **MoE models (2026-11-22):** Qwen's standard MoE models, such as Qwen3.6 35B-A3B, run on a layer split.
  - **Expert cache:** each stage keeps one for its own layers' experts; the last stage also keeps the MTP block's.
    The expert file on disk is the whole model's, one for all the stages. Each stage keeps its own list of cached
    experts for the next start (`.layers<a>-<b>.lru`).
  - **RAM tier:** one budget shared by the stages, measured before any of them pins memory. It is half the free RAM
    beyond 16 GiB, at most 32 GiB a stage and 128 GiB in all, divided by each stage's share of the layers.
    `ARC_XRAM_GB` still sets each stage's.
  - **`--ctx auto`:** keeps only the cache's floor (one layer's experts) when sizing the context, so it gives the
    largest context with everything on the GPUs. The load's cache then takes what is left, and the rest of the
    experts come from the RAM tier and the SSD. See "`--ctx auto` and MoE expert residency" under "The server"
    below for choosing an explicit `--ctx` when full GPU residency is preferred over maximum context.
  - **At load:** each stage says what its GPU holds: weights and buffers, the context, the expert cache and its share
    of the stage's experts, the RAM tier, any weights in host memory.
  - **Checked:** the 35B over 2 simulated stages, byte for byte one GPU's logits, with every expert cached and with
    2 GiB caches (26-28 % of each stage's experts).
- **Qwen4 and Flash Next (2026-12-09, #151 by lact-lab):** each stage keeps the per-layer token embedding (PLE)
  table and state only if it holds the PLE layer, and its own QSA layers' tail keys: in its first DeltaNet layer's state,
  or in a buffer of their own when the stage has no recurrent layer (a cut such as `--tensor-split 36,3,1`). That buffer
  goes with the slots, snapshots and saved states. Checked under `ARC_TP_SIM=1` against one GPU, byte for byte: Qwen4
  35B-A3B UD-IQ4_XS, precise and fast, cuts 20 / 20, 39 / 1 and 37 / 3; the contributor's runs added three stages,
  `serverz --slots 2` and saved states. Two A770s, one on a PCIe 3.0 x4 slot: generation 16.9 tok/s with the tensor
  split, 42.0 with the layer split (the contributor's numbers).
- **Pipelined prompts (`ARC_PP_PIPE=1`, opt-in, 2026-12-26, #319, #320 by lact-lab):** each stage runs the prompt's
  pieces at its own pace, one worker thread a stage but the last. Between two stages are two host buffers: a stage
  waits only for its next piece's rows, or for a free buffer. The logits are the serial path's bit for bit. A 16K
  prompt of Qwen4 +50 % on two A770s, +34 % on a B580 with an A770; partial expert caches (e.g. Flash Next 51 GB) hand
  off `lm_seg_` segments (+22-26 % at 16-24K on two A770s, +15-22 % with the experts read from the SSD;
  docs/before-after.md).
  - **Memory:** two buffers between each two stages, a hand-off piece's rows each (one chunk, at least 2,048 rows for
    dense just-in-time weights with `--chunk` below 2,048, or `lm_seg_` rows for a partial expert cache): 256 MiB a
    pair for Qwen4 at 4,096 rows (512 MiB at 8,192), 160 MiB for Qwen3.8 27B at 4,096 rows (80 MiB at `--chunk` 2,048 /
    1,024 / 512), 640 MiB for Flash Next at 8,192 rows; the serial path's one buffer holds the whole prompt's. An
    allocation that fails is logged, and the prompt runs serially.
  - **Serial as before:** dense models with just-in-time weights when the prompt is shorter than 1.25 pieces (e.g.
    under 5,120 tokens at 4,096 or 2,560 at 2,048 / 1,024 / 512) or the layer-major segment is below 2,048 tokens,
    partial expert caches up to one `lm_seg_` segment (e.g. <= 8,192 on Flash Next / Qwen4), DFlash2 drafters,
    `ARC_TP_SIM=1`. The start's log says which.
  - **Several `--slots`:** a call takes up to 8 chunks while no other conversation runs (2 pieces for a partial expert
    cache, e.g. 16,384 tokens on Flash Next, to bound the wait), and a request that arrives waits for its end. Beside
    another conversation a call is one chunk (or one `lm_seg_` segment on just-in-time models), which runs serially;
    with `ARC_PROMPT_CALL=N` it is N tokens, at most 8 chunks, and pipelined. Where the server reads prompts in calls
    of 8,192 tokens (just-in-time weights) it is at most 8 chunks without the switch too.
  - **A cancel** stops the first stage's next piece; the pieces begun go through every stage, so all stop at one place
    (with a partial expert cache, up to two `lm_seg_` pieces can drain: on two A770s, Flash Next took 35-62 s to serve
    the next request after a cancel vs 11-39 s serial).
  - **The server** takes its prompt checkpoints at the same points, so an edited message resumes from the same places.
- **Not yet:**
  - saved prompts and sessions in the server (as with the tensor split);
  - DeepSeek;
  - a `--ctx` above the largest that fits, with host RAM as the second tier (the experts first, then dense weights);
    CPU experts per stage by its cache share or link (QUEUE, the layer split's memory plan);
  - the hand-off GPU to GPU (it goes through host memory now, ~20 KB a token for the 27B);
  - two requests in flight (QUEUE, L3-L5).

## How it is split

Code, apart from the one-GPU engine: `zero/mgpu/engine_tp_shard.h` (what one shard holds), `zero/mgpu/tp_rules.h`
(the split rules: each block kind's tensors by suffix, the axis they are cut on and the unit their ranges follow, read
by `T`; a tensor no rule names is whole on every shard), `zero/mgpu/engine_tp.h`
(`TpEngine`: the shards on their threads and the sums), `zero/mgpu/engine_tp_draft.h` (its MTP draft step), `zero/mgpu/tp_mirror.h` (the server's
calls mirrored on every shard), kernels in `zero/kernels/tp.cl`. The one-GPU code only calls
hooks (`T`, `tp_head`, `tp_out`, `tp_out_hc`, `tp_out_to` / `tp_sum_into` (a block's sum into any buffer), `gdn_ab`, `tp_conv_lws`, `tp_loaded`) that do what it did before when the model is
not split.

Every GPU keeps the whole residual stream and computes the norms itself. The heads and FFN columns are divided:

| Part | What each of N GPUs holds |
|---|---|
| DeltaNet layers | k-heads `[k0, k1)` and the v-heads that read them (`h = k + r * nk`, the kernels pair v-head h with k-head h % nk), stored r-major so the kernels are unchanged. Rows of `attn_qkv`, `attn_gate`, `ssm_alpha` / `ssm_beta`, `ssm_conv1d`, `ssm_a`, `ssm_dt.bias`; columns of `ssm_out` |
| Attention layers | kv-head groups with their q-heads: rows of `attn_q` / `attn_k` / `attn_v`, columns of `attn_output`, that part of the KV cache |
| FFN | columns `[f0, f1)` of `ffn_gate` / `ffn_up`, the same columns of `ffn_down` |
| Output head | vocabulary rows `[v0, v1)`; the logits are joined on the host |

The three output projections (`ssm_out`, `attn_output`, `ffn_down`) give partial sums. These are added over the GPUs
before they reach the residual stream:
1. Each GPU copies its part to pinned host memory and waits for its own GPU.
2. The GPUs meet at a barrier.
3. Each GPU adds every part to its residual stream, in rank order.

That is for generation (1-63 rows: the cost of a sum is its latency). With `ARC_TP_EVSUM=1` (opt-in since
2026-11-18) steps 1-2 run on the GPUs instead: each GPU's copy signals an event and each GPU waits on every GPU's
events before it adds the parts, so the host queues ahead (the same parts in the same order: bit-identical). Prompt chunks (64 rows or more, since
2026-11-02) sum through a **reduce-scatter in f16** instead, as the bytes are what costs there (4 B60s, 35B: 65-80 %
of a split prompt went to the sums):
1. Each GPU converts its part to f16 and copies every row but its own block (rows `[T·r/N, T·(r+1)/N)`) to host memory.
2. After a barrier, each GPU sums its own block over all parts (its own part in f32, in rank order), rounds the sum
   to f16 once, adds that value to its residual stream and copies it to host memory.
3. After a second barrier, each GPU adds the other blocks' sums.

Per GPU and sum about 3 (N - 1) / N part sizes of f16 cross PCIe, against 1 + N part sizes of f32 before: 4.4x fewer
bytes on 4 GPUs, 4x on 2. `ARC_TP_SUM=f32` keeps the one-step f32 sum for prompts too. `ARC_TP_RS_MIN=N` moves the
64-row threshold, to measure on B60s. A GPU's own block is only range-checked by the f16 conversion (`tp_half`), not
written: `tp_rs_sum` reads it in f32 (bit-identical, 1/N fewer writes). Accuracy (ARC_TP_SIM on the
laptop, 1,687-token prompt + 8 tokens, KL against one GPU): 27B mean 0.0016-0.0018, max 0.0035 (f32 sums 0.0009-0.0012),
greedy text the same; 35B within the split's own noise (f16 vs f32 sums at the same split 0.0025-0.019 at the prompt's
last position, 2 vs 4 GPUs with f32 sums 0.0168).

The margin to f16's range (2026-12-10, Qwen4 35B-A3B UD-IQ4_XS over 2 under ARC_TP_SIM, 480 tokens of USAGE.md and 16
generated, every split sum's partial in both modes): the largest value was 19.3 in the DeltaNet sums, 18.4 in the
experts', 5.8 in the attention's. The failsafe's limit per part over 2 GPUs is ~32,700, so the partials stay ~1,700x
below it. Values under f16's normal range (6.1e-5) were at most 0.6 % of the nonzero ones, against an rms of
0.2-1.4. Over 2 GPUs the model's KL against its f32 reference matches one GPU's in both modes: precise 0.0064 prompt
path / 0.0040 token by token, against 0.0056 on one GPU.

All GPUs compute the same float sum, so their residual streams stay identical. Host memory is used because Arc B60s on
Windows have no peer access to each other: `mgpu_probe` on 4× B60 showed every direct copy failing, and copies through
host memory taking ~16 µs for 20 KB.

### GPUs of different kinds: a dma-buf (`mgpu_probe`, 2026-12-23)

On Linux each GPU kind has a Level Zero driver of its own (a B580, an A770 and an iGPU are three), and peer access
exists only within one driver. Two cards of different kinds can still share memory as a dma-buf: one exports a
buffer, the other's driver imports it and copies to and from it. The kernel then either maps the first card's VRAM
for the second (P2PDMA) or moves the buffer to system memory, where both reach it over their links (bounced).
`mgpu_probe` measures this for every ordered pair of GPUs on different drivers: whether the import works, the
256 MiB read and write through it, the same copy through host memory, and which of the two paths the kernel took.
It tells the paths apart by the exporting card's own read of the buffer after the other used it: VRAM speed means
the buffer stayed (P2PDMA); the link's speed means it moved. P2PDMA needs `CONFIG_PCI_P2PDMA=y` (next section) and
usually `iommu=pt` on the kernel's command line. The engine does not use this path: the tensor split takes GPUs of
one kind (one driver), and the layer split passes its activations through host memory.

```
./mgpu_probe        # the last table: "GPUs of different drivers, through a dma-buf"
```

Measured on a B580, an A770 and a Core Ultra 5 245K's iGPU (kernel 7.3.8, all three on the `xe` driver,
`iommu=pt`, compute runtime 26.44, 2026-12-23):

| A imports B's buffer | import | A reads | A writes | via host | B's own read after |
|---|---|---|---|---|---|
| B580 from the A770, A770 from the B580 | refused by A's driver | | | | |
| B580 from the iGPU | works | 12.9 GB/s | 11.3 | 10.1 | 47.9 (system memory) |
| A770 from the iGPU | works | 5.5 | 5.7 | 4.9 | 48.0 (system memory) |
| the iGPU from the B580 or the A770 | refused by the iGPU's driver | | | | |

So on that stack two discrete cards of different kinds share no memory at all, P2PDMA or bounced: a buffer in a
card's VRAM is not imported by another driver. Only the iGPU's buffers, which are system memory, can be shared, at
the discrete card's link speed, no faster than copying through host memory. The layer split's host path stays the
way for mixed cards. The probe ran with no GPU timeouts or resets in the kernel log.

### Sums straight between GPUs (`ARC_TP_P2P`, 2026-11-14)

On Linux the driver can report peer access between B60s (scenic6942's two cards, issue #17: direct copies at ~13 GB/s,
against ~5 GB/s through host memory). At start the engine now times every link, one GPU at a time, with 16 MB copies
on the copy engine the prompt sums use: each GPU to host memory and back, and, when the driver reports peer access
between every pair, each GPU to every other. The log shows each link and the choice:

```
inferzero: links: GPU 0 -> host 12.1 GB/s, host -> GPU 0 11.8 GB/s, -> GPU 1 13.0 GB/s
inferzero: the GPUs' sums go straight from GPU to GPU (13.0 GB/s directly against 11.8 through host memory)
```

The sums go direct when the slowest direct copy is at least 0.8 times the slowest direction of the host links. Then
every GPU gets an inbox in its own memory, 2 × (N + 1) × chunk × n_embd × 2 bytes (2 GPUs, the 27B at chunk 512:
31 MB). Its layout is a half of the host buffer:
- the prompt sums (the f16 reduce-scatter in pieces): a GPU's copy engine writes block k's pieces straight into GPU
  k's inbox, and its own block's sums into every other GPU's inbox;
- the one-step f32 sum (generated tokens): each GPU copies its part into every GPU's inbox.

The kernels then read their own inbox, not host memory across PCIe. Each value crosses PCIe once instead of twice.
The same values are summed in the same order, so the logits are the same bit for bit (checked under `ARC_TP_SIM` with
the direct path forced: 2 and 3 shards, the pieces on and off, `ARC_TP_SUM=f32`, against release 2026.11.14.04).

What stays in host memory:
- the f16 failsafe's f32 sum and the flags;
- everything under `ARC_TP_OVERLAP`, and under `ARC_TP_PIPE=0` the prompt sums.

Switches:
- `ARC_TP_P2P=0`: host memory always;
- `ARC_TP_P2P=1`: direct whenever there is peer access, whatever the times (and under `ARC_TP_SIM`, where every inbox
  is on GPU 0: a test of the data flow on one GPU);
- `ARC_TP_LINKS_SIM=1`: the links timed under `ARC_TP_SIM` too (GPU 0 to itself: a test of the timing and the choice).

Failsafes:
- a GPU without memory for its inbox: the sums go through host memory;
- a direct copy the driver refuses at the timing, though it reported peer access (an IOMMU in the way): host memory, and
  the log says so;
- a timed copy that does not finish within 20 s: the load stops with an error that says to set `ARC_TP_P2P=0`;
- before a GPU's kernels read its inbox, a memory-ranges barrier on its list, so it never reads an earlier sum's values
  from its caches (the host knows the other GPUs' copies are done; the GPU itself is not told). One GPU cannot show such
  a problem: comparing `--dump-logits` with `ARC_TP_P2P=1` and `=0` on the B60s is the check.

The timing and the inboxes are set up one GPU at a time, as the shards are: allocations on several GPUs at once ended in
the driver's abort on 3 and 4 B60s (issue #4). A link slower than 4 GB/s gets a line in the log: long prompts will wait
on their sums there.

On Windows the B60s report no peer access, so nothing changes there.

### No peer access on Linux: a kernel without P2PDMA

The xe driver gives one GPU access to another's memory only when the kernel has `CONFIG_PCI_P2PDMA=y`. Unraid
7.4.0's stock kernel (6.18.60) does not, so two Arc Pro B50s reported "the driver reports no peer access" though
the board copies GPU to GPU (catduckgnaf, issue #59). Other distributions' kernels may lack it too. To see:

```
grep P2PDMA /boot/config-$(uname -r)               # or: zcat /proc/config.gz | grep P2PDMA
grep -c ' pci_p2pdma_add_resource$' /proc/kallsyms   # 0: not in this kernel
```

The same kernel rebuilt with it, `mgpu_probe` on the two B50s (PCIe 3.0 x8 each, one Xeon socket): a 20 KB copy
11-14 µs direct against 16-18 through host memory, 40 MB at 4.8 GB/s against 2.8-2.9. On those links it changed
little: the 35B-A3B's 4K prompt +2 % (table in "Mixture of experts" below), its generation the same, the 27B's
4 batched conversations 59.1 -> 62.2 tok/s, the logits the same on both kernels. Faster links gain more (the two
B60s below).

On the same two cards, `ARC_XSPLIT_TP=1` (a split model running a token's cached experts before its missed ones
arrive, the F30 test) gave the same logits run to run on both kernels (md5 equal), and `ARC_TP_EVSUM=1` crashed or
hung (a segfault before loading, a GPU reset after 120 s, logits that differed before the hang): leave it off.

Measured on two Pro B60s on Linux (scenic6942, issue #17, both cards on PCIe 4.0 x8; the 27B GSQ-RCO IQ3_S,
`--bench-pp 4096 --n 128`, three prompt runs each): the links measure 14.1 GB/s direct and 14.2 through host memory.

| Sums | 4K prompt (tok/s) | 4,210-token prompt | Generation (tok/s) |
|---|---|---|---|
| through host memory (`ARC_TP_P2P=0`) | 1,383.9 / 1,431.0 / 1,442.2 | 1,293.3 | 36.07 |
| direct (`ARC_TP_P2P=1`) | 1,578.5 / 1,630.1 / 1,625.2 | 1,515.3 | 37.82 |

The logits are identical (`cmp` of `--dump-logits`, 16 tokens). Direct wins by 13-17 % on prompts at equal link
speeds: through host memory, each GPU's kernels read the other GPU's parts across PCIe while they compute; direct,
they read their own memory. The first rule asked for 1.1x and so kept these cards on host memory; since release
2026.11.14.06 it asks for 0.8x. On MaineTim's board (issue #19: one card on a chipset x4 slot at 2.4 GB/s, direct
2.4-2.7 GB/s) the sums now go direct too; that link stays the limit there.

Since 2026-12-10 (#156) the rule is stricter:
- **Direct only when it times at least as fast as host memory.** B-series pairs keep a 0.98x margin,
  because of #17: scenic6942's two B60s above timed 14.1 GB/s direct against 14.2 through host memory (0.993), and
  direct measured 13-17 % faster on prompts with the same logits.
- **Never on Alchemist unless asked (`ARC_TP_P2P=1`).** Two A770s on Linux (xe, compute runtime 26.05) reset the
  whole host in the kernel warm-up, the first time the split took the direct path. The 0.8x rule had chosen it at
  9.3 GB/s direct against 10.9 through host memory. There was no kernel log, and llama.cpp's Vulkan row split reset
  that host too, so the driver's peer path on that card is the likely cause. With `ARC_TP_P2P=0` it was stable. On
  Alchemist the start-up doesn't time direct copies either; its log line says why the sums stay in host memory.
- **The prompt-only split (direct 0.5-0.8x of host memory) only on Max stacks**, where it was measured.

The sums' path doesn't change the numbers: every path adds the same parts in rank order.

A count that does not divide by N is split as evenly as its unit allows, the first GPUs taking one unit more:
- k-heads in pairs (a pair's v-values are one 256-value block of `ssm_out`'s columns);
- kv-heads one by one;
- FFN columns 256 at a time;
- vocabulary rows 16 at a time.

Over 3 GPUs the 27B holds 6 / 6 / 4 k-heads and 2 / 1 / 1 kv-heads. The GPU with the largest part sets the pace: ~37 %
of the weights instead of 33 %.

A shard's DeltaNet alpha / beta projection can have a number of rows the GEMM does not take (24 for the 27B over 4
GPUs). It gets rows of zeros up to 16, into a scratch buffer packed back by `tp_pack`.

The limits:
- N at most half the k-heads, at most the kv-heads, at most the FFN width / 256;
- 2 to 4 GPUs for the 27B and 4B.

**MTP drafting on the tensor split (`--gpus N --mtp`, 2026-12-10, #160 by catduckgnaf).** GPU 0 loads the model's
MTP layer and runs it; the other GPUs load none of it. Each draft's last row goes to every shard, each applies its
slice of the output head, and all agree on one token, so every shard verifies the same drafts. If the layer doesn't
fit in what is left of GPU 0's share, the run goes on without drafting and says so. Without `--mtp` nothing changes
(the logits bit for bit). Three Pro B50s, a fresh server per run, A B B A, 3 drafts: the 27B +43.7 % on a code edit
(29.1 -> 41.9 tok/s) and +39.5 % on a summary; the text the same with and without drafting. On a MoE model the
verify pass routes to more experts per row: Ornith 35B-A3B lost 12-15 % at 3 drafts and gained up to 18 % at 1
(`--mtp-drafts 1`). `ARC_MTP_TRACE=1` prints the placement and the draft ids per shard. **Qwen4-35B-A3B too since
2026-12-14 (#183):** GPU 0 also runs the head's mixer over the streams and sends that one row. **Flash Next too
(`--gpus N --mtp`, opt-in, #135):** GPU 0 runs the standalone (`--mtp-model`) or bundled MTP layer (including QSA
attention) and the head's mixer, with the same fit check and single-warning fallback. Four Pro B50s, precise mode,
128 tokens, warmed A B B A: code +36.1 % (37.2 -> 50.6 tok/s), prose +6.6 % (37.2 -> 39.7 tok/s).

The NPU is off in a split model. DFlash2 drafting works on both splits since 2026-12-21 (see "DFlash2 on the
tensor split" below and the layer split above). Copy drafting (`serverz --mtp --copy-draft`) works on
the tensor split since 2026-12-10 (#140 by catduckgnaf): the drafts come from the context, so no drafter runs, and
the split only verifies them. Three Pro B50s, a fresh server per run, A B B A: the 27B's code edit 29.5 -> 33.8
tok/s (+14.5 %), Ornith 35B-A3B and the summaries unchanged, the text the same with and without it. Slots (batched decoding) work since 2026-11-02 (see
below).

### The sums in pieces (`ARC_TP_PIPE`, 2026-11-12, on by default since the same evening; `=0` off)

The three steps above run one after another, and each uses one direction of a GPU's link at a time: step 1 sends
(GPU -> host), steps 2 and 3 mostly receive (the kernels read host memory). The pieces (`ARC_TP_PIPE`) cut every GPU's block
of rows into P pieces (2-8, ~2 MB of f16 each; `ARC_TP_PIPE_PIECES=N`), the same on every GPU, and overlaps them,
after manoreken2's HostCopy (PR #10, two B60s: a 40 MB block 1.85x faster with a piece in each direction at once):
1. Each GPU converts its part to f16 (`tp_half`), then a copy list of its own (`zrt::tp_copy_list`, a copy engine)
   puts the pieces of the other GPUs' blocks to host memory, piece by piece, each signalling an event.
2. When every GPU has put its first piece, every f16 flag is final: all GPUs decide alike whether to fall back to
   the one-step f32 sum (then every put finishes first, and the f32 sum runs as before).
3. Piece by piece, once every GPU has put it (host counters `TpComm::put_n`): the GPU's own rows of that piece are
   summed (`tp_rs_sum`) while its copy list still puts the later pieces; the piece's sums are put next.
4. Piece by piece, once every GPU has put its sums of it (`TpComm::res_n`): the other blocks' sums are added
   (`tp_rs_add_r`).

The arithmetic is the same as without it, so the logits are the same bit for bit (checked with `ARC_TP_SIM` on the
27B over 2, 3 and 4 GPUs, with 1, 3 and the default pieces, and with the f16 failsafe forced). A buffer half is
written again two sums later only after every GPU has put its first piece of the sum in between, which its copy
list does only after its kernels that read that half. Every wait (an event, the counters) keeps the barrier's time
limit and leaves when another GPU failed; the hang watchdog counts the pieces as progress.

Per GPU and sum about one part size goes out and 2 (N - 1) / N parts come in. One after another that is about 2
part-times on 2 GPUs and 2.5 on 4; overlapped, 1 and 1.5: the sums up to ~2x faster on 2 GPUs and ~1.7x on 4, if
the links and the host memory carry both directions at once (manoreken2's 1.85x says they can on B60s). Measured on
2026-11-12 and on by default since (27B 4K prompt over 2 / 4 B60s +5 / +6 %): see "The sums in pieces by default"
under the server below.

### Sums beside the next chunk's work (`ARC_TP_OVERLAP=1`, 2026-11-12, opt-in, stage 1)

A tester's two Arcs (the second on PCIe x4, the 27B IQ4_XS, 32K prompt over 2 GPUs): 904 tok/s, 1,034 with
`ARC_TP_PIPE=1`, and ~31 s of a 31.7-s pass inside the sums (1,024 of them). That figure includes the GPU's own work
before each sum, but most of it is the GPU idle while its shard's thread waits for a sum. Stage 1 lets the GPU work on
the next chunk during the FFN sums.

**Where it applies:** prompts that run layer by layer (`forward_layer_major`: just-in-time weights and a prompt longer
than a chunk, the tester's case), dense split models (not the 35B MoE). Generation, chunk-by-chunk prompts (resident
weights) and MoE sum as before.

**Why the FFN sum can wait:** at layer L, chunk c's FFN sum is read first when layer L+1 reaches chunk c. Before that,
layer L computes chunk c+1, whose attention reads chunk c's KV cache and DeltaNet state; both were written before that
sum. The attention / DeltaNet sums stay on the critical path: the FFN of the same chunk reads them next.

**How:**
- Each shard has a **sum thread** with a Level Zero device handle of its own (`zrt::Dev`, "guarded" by the shard's:
  the same time limit, abort and fault flags), an immediate command list on the compute group (its second queue when
  the GPU has one, else the same queue), its own copy list (`ARC_TP_PIPE`) and its own kernel objects of `tp.cl`.
- The main thread matmuls the output projection into one of **two partial buffers** (instead of the one `tp_part_`);
  its list signals the job's `ready` event; the job (rows, the chunk's view of `x_all_`, the buffer, `ready`, `done`)
  goes to the sum thread's queue.
- The sum thread runs the sums one after another, in the same order on every shard, through the same code as before
  (`tp_reduce_at` / `tp_reduce_rs` / `tp_reduce_rs_pipe`, which now take their buffers as arguments): the same
  barriers, counters, time limits and f16 failsafe. Its list waits for `ready` and signals `done`.
- The main thread waits for `done` right away after an attention / DeltaNet sum; after an FFN sum only before the
  chunk's next layer, before a partial buffer is written again, and at the end of the pass.
- **Every wait between the two lists is a host wait first** (`zrt::event_wait`, with the time limit), then a GPU wait
  on the already signalled event (device scope, so the waiting list sees the other's writes). A GPU wait for an event
  not yet signalled never ends on a GPU with one compute queue: both lists run in that queue. Seen on the laptop: both
  shards stopped until the 120-s limit.
- Events: two per job, never reused within a pass, reset at the next pass's start (after a host wait for the main
  list, so both lists are idle).
- The same kernels on the same values in the same order: **the logits are the same bit for bit** as without the
  switch.

**Failsafes:**
- A sum that throws (a barrier's time limit, another GPU's failure, a GPU wait that gave up) is kept. The rest of the
  queue is skipped, each skipped job's `done` signalled from the host so the main list never waits for good. The
  error is thrown on the main thread at its next submit or wait, as if the main thread had thrown it.
- A pass that ends early with sums still queued (any exception on the main thread) marks the split model failed, so
  the other shards leave their barriers, and waits for its sum thread.
- A served model's cancel check meets the other shards at a barrier: every queued sum finishes first (the cost: the
  layer's last FFN sum is not overlapped when the server has a cancel callback).
- A sum thread stuck for good (`ARC_TP_HANG=r:k` makes it sleep) leaves its shard's thread waiting for it; the
  watchdog (`TpEngine::wait_done`) gives up on that shard as on any stuck shard. Its progress already counts the sum
  threads' work: the barriers and the pipelined pieces are theirs now.
- Profiles (`--prof`) do not show the sum thread's kernels.

**Memory:** one more partial buffer per GPU, `chunk x n_embd x 4` bytes (80 MB for the 27B at chunk 4096).

**Checked** on the laptop with `ARC_TP_SIM=1` (one GPU, one compute queue: the sums do not run beside the GEMMs
there, so no speed is measured), the 27B IQ3_S, `--budget 0` (layer by layer), every prompt position's logits and 3
generated tokens' (`runz --dump-logits`), compared byte for byte:
- the switch off against the build before (6640be9) and the switch on against off: 2, 3 and 4 shards, chunk 512
  (8,678 and 10,171 tokens: 17-20 chunks, 2,176-2,560 sums); `ARC_TP_PIPE=1` over 2 and 4; the f16 failsafe forced
  (`ARC_TP_F16_LIMIT=0`) over 2, and over 3 with `ARC_TP_PIPE=1`; chunk 4096 (3 chunks); a 4,136-token prompt
  whose last chunk of 40 rows takes the one-step f32 sum, over 2, and over 3 with `ARC_TP_PIPE=1`: all identical;
- `serverz --gpus 2` (the cancel check per layer): the same greedy reply to a 2,021-token prompt off and on;
- `ARC_TP_TIMEOUT=5` with `ARC_TP_HANG=1:20` (an FFN sum), `1:21` (an attention sum), `1:20:wait`, `0:20:wait`, and
  `1:20` / `1:20:wait` with `ARC_TP_PIPE=1`: every run ended with the expected error in 46-64 s (20 s of it the load),
  no process left.

**Speed:** unmeasured; it needs two or more real GPUs. At best stage 1 hides the FFN sums (half the sums) behind the
next chunk's attention work.

**Self audit (threads, lifetimes, events, deadlocks, exceptions), fixed before the commit:**
- GPU-side waits between the two lists deadlocked on a one-queue GPU (the 120-s stop above): host waits first.
- A host join left the sum list's last kernels possibly still running while the main list went on (a cancel's state
  restore, the next generation step's sums reuse `tp_part_`): every join also waits for the last two sums on the GPU.
- A sum on rows that are not a chunk view (the sum thread cannot name them as a kernel argument) threw; it now runs
  on the main thread after the queue is empty and its kernels are done.
- Checked and left as they are: the sum thread allocates nothing and its Dev's buffer list is fixed before it
  starts (no concurrent writes); each list and each kernel object is used by one thread only; events are reset only
  with both lists idle; skipped jobs' events are signalled from the host, so neither list waits for good after a
  failure; `release_all` drains the main list, then the sum thread's lists, before any buffer is freed; a faulted
  model is never freed (its sum thread may still run). Known limit: `ARC_ZE_WATCH`'s launch ring (a debug switch) is
  not made for two threads of one GPU.

**Next stages (not built):**
- **Stage 2: hide the attention sums too.** Reorder a layer's chunks so that chunk c+1's attention / DeltaNet half
  runs while chunk c's attention sum is on its way, and chunk c's FFN after it: attn(c+1) ‖ sum_attn(c), then
  FFN(c) ‖ sum_attn(c+1) ... The DeltaNet state and KV cache of chunk c+1 depend only on chunk c's attention input,
  so the order is free; the sums must keep one order on every shard (they do: the same schedule everywhere). It
  needs a partial buffer per sum in flight (3-4) and the FFN input of chunk c kept until its FFN runs.
- **Stage 3: chunk-major prompts (resident weights).** With resident weights a prompt runs chunk by chunk (each
  chunk through all layers): there is no next chunk at the same layer to overlap with. Split each chunk into two
  sub-chunks of rows and run them as stage 1 / 2 do (sub-chunk b's attention while sub-chunk a's sum is on its way);
  the GEMMs get half as many rows, so only where the sums cost more than the smaller GEMMs lose.

## Mixture of experts (Qwen3.6 35B-A3B, 2026-11-01)

**A MoE model that nearly fills one card: the split can win generation even through host memory.** Two Arc Pro
B50s 16 GB (catduckgnaf, issue #59, release 2026.11.19.04, a 35B-A3B fine-tune Q4_K_M, `--bench-pp 4096 --n 128`):

| Setup | 4K prompt | Generation |
|---|---|---|
| one card (61 % of the experts on it, the rest streamed) | 1,715 tok/s | 46.8 tok/s |
| 2 cards, sums through host memory, `ARC_XSPLIT_TP=1` | 1,460 | 66.8 |
| 2 cards, sums direct (a kernel with P2PDMA, below) | 1,490-1,494 | 63.2-64.2 |

Split, every expert has a place on a card, which outweighs the 80 sums a token pays; the prompt is ~13 % slower.
(An earlier 8.16 tok/s split on 2026.11.16.16 had the first token's kernel compile inside its timing.) One model per
card is still the setup for running two models at once. With peer access and every expert resident, two B60s beat
one too (35B generation 70.1 -> 91.2 tok/s).

The MoE layers are divided by expert instead of by FFN column: GPU r of N holds the routed experts [e0, e1) (256
experts over 2: 0-127 and 128-255). Every GPU routes every token itself (the router and its input are the same on
all of them), then only its own (token, expert) pairs get slots and tiles (`tp_moe_mask` / `tp_moe_scatter` after
the prompt routing, `tp_moe_tiles1` after a single token's). The expert kernels are the one-GPU ones. Each GPU's
combine (`tp_moe_combine`) writes the sum of its experts, GPU 0 adding the gated shared expert (which every GPU
computes), and the parts are summed as for the dense projections. Expert ids stay global everywhere (router, expert
file, cache tables). With `ARC_TP_SH_SPLIT=1` each GPU computes and adds its own columns of the shared expert instead,
in the same sum; a GPU without columns skips it. Three Pro B50s: generation +4.7 % on a 35B and +5.0 % on Qwen4.

- **Each GPU streams and caches only its experts.** The expert cache (`zero/xcache.h`) has a range: warm-up,
  prefetch, the sizes and the saved cache state (`<model>.gpu<r>of<N>.lru`) cover the GPU's own experts. Over 2 GPUs
  each needs half the cache for the same hit rate; 4 B60s (96 GB) hold all of the 35B's 14.7 GiB of experts many
  times over.
- **Attention whole when the kv-heads are few.** The 35B has 2 kv-heads. Over 3 or 4 GPUs its 10 attention layers
  stay whole on every GPU (the same output everywhere, no sum: 70 sums per token instead of 80), while DeltaNet and
  the experts are divided. Over 2 GPUs everything is divided.
- **Or by q-head (`ARC_TP_ATT_QSPLIT=1`, 2026-11-02, opt-in).** The rule: N a multiple of the kv-heads, and each
  kv-head's q-heads divisible by N / kv-heads. Over 4 GPUs the 35B then gives each GPU 4 q-heads of one kv-head:
  - that kv-head's K / V on 2 GPUs;
  - `wo`'s columns of its q-heads;
  - the output summed like the other layers'.

  The kernels run at 4 q-heads per kv-head, as for the 9B. Each GPU reads half the K / V and does a quarter of the
  attention, for 10 more sums per token: a gain at long contexts and prompts, a small loss at short ones (estimated
  for B60s: ~0.57 ms more sums against ~0.3 ms less reading per token). Laptop, ARC_TP_SIM, 1,687-token prompt, KL to
  one GPU over the positions before the greedy texts part: 0.0109, against 0.0076 with the attention whole. Both are
  within the 4-GPU split's own range (0.0074-0.0115), and 2 GPUs are bit-identical to before. 4 B60s, 2026-11-06,
  `--bench-pp 16384 --n 64`: prompt 3,435-3,442 -> **4,287-4,292 tok/s** (+25 %), median step 8.8 -> 8.1 ms, each GPU
  5.54 instead of 6.11 GiB. It stays off for now: no KL on B60s, and its one generation run spent about 4.4 s on the
  first token (cause not known, perhaps kernels compiling): its `tg64` says 13.0 tok/s against 101.6 without it. The
  4,264 tok/s over 4 of an earlier comment (2026-11-02) was a 4K prompt without the switch, so the default did not go
  down: at 16K it gives 3,442-3,535.

  **Over GPU counts that aren't a multiple of the kv-heads (2026-12-10, #157 by catduckgnaf).** The GPUs are shared
  out over the kv-heads as evenly as they go, then each kv-head's q-heads over its GPUs. Each GPU still holds one
  kv-head and a whole number of its q-heads, so the kernels are unchanged. Qwen4 (2 kv-heads, 16 q-heads) over 3:
  4 / 4 / 8 q-heads, so the last GPU does twice the attention work. Over 4 the layout is as before (the 35B's logits
  over 4 simulated GPUs the same byte for byte). Flash Next and Qwen4 may use it: QSA's block choice comes from the
  indexer, which every GPU holds whole.

  The attention plan is now built again for each GPU when its q-heads per kv-head differ from the model's. It was
  built once, before the split divided the heads, so a GPU with 4 q-heads ran Qwen4's precise attention at the
  plan's 8 q-heads a sub-group, launched no sub-groups and never wrote its output (KL 0.26 against one GPU).

  Three Pro B50s (Linux), Qwen4 UD-IQ4_XS over 3, A B B A, fresh processes:
  - 4K prompt 1,043 -> 1,081 tok/s (+3.6 %), generation 44.8 -> 46.6 (+4.1 %); 16K prompt +11.3 %;
  - KL against one GPU 0.00792 / 0.00419 (prompt / decode path), the default split's 0.00735 / 0.00343; same top
    token 98.6 % on the decode path, 97.9 % on the prompt path (default 98.4 %), so it stays opt-in;
  - the server's logprobs equal `runz`'s logits (within 1e-13) with and without it;
  - a 35B-A3B (Ornith) over 3 is 2.6 % slower with it than with `ARC_TP_ATT_KVSPLIT=1`, so it isn't for that model.
- **Or by kv-head over the first GPUs (`ARC_TP_ATT_KVSPLIT=1`, 2026-12-02, opt-in, PR #112).** For more GPUs than
  kv-heads where the q-head split does not fit, as the 35B over 3: the first GPUs take one kv-head each with its
  q-heads (2 GPUs read half the K / V each where 3 read all of it); the rest keep one kv-head's shape but hold
  neither the attention weights nor a KV cache (since 2026-12-15, #202: their room goes to the expert cache and
  `--ctx auto`), skip the attention and add zeros to the sum (10 more sums per token). Where both fit, the q-head split
  is used. 3 Pro B50s, 35B-A3B: 64K prompt +11 % (1,660 -> 1,852 tok/s), generation 47-54 -> 61 tok/s, 0.57 GiB less
  per GPU; 4K prompt 3.5 % slower. Off it gives the same logits byte for byte. On: KL 0.0045, the same top token
  97.8 % of the time (near-ties left out), under the 98 % rule: so it stays off. Worth it for long prompts over 3
  GPUs.
- **Off in a split model:** decode + GEMM for prompt experts (it decodes every expert of a layer; moe_rg runs the
  prompt chunks instead, the same results bit for bit on one GPU), and the cached / missing split of a token's
  experts (ARC_XSPLIT): with experts missing it gave run-to-run differences in a split model, see QUEUE F30.
- **Gate / up through moe_rg too (2026-11-02).** Until then only the down projection of a split prompt chunk took
  moe_rg; gate / up ran the per-tile kernel. Laptop, ARC_TP_SIM, 35B over 2, 1,024-token prompt: 498.7 -> 511.9
  tok/s. KL against one GPU over the 5 positions before the greedy texts part: mean 0.0113 -> 0.0066 (one GPU's
  long chunks are decode + GEMM, which moe_rg equals). `ARC_TP_RG_GU=0`: per tile as before.

Checked with `ARC_TP_SIM=1` on the laptop (Qwen3.6 35B-A3B UD-IQ4_XS, 1,687 tokens of `docs/architecture.md`, then
32 greedy tokens):

| GPUs | KL vs 1 GPU, first 4 positions | Greedy text vs 1 GPU |
|---|---|---|
| 2 | 0.0093, 0.0000, 0.0158, 0.0038 | the same 3 tokens, then a near tie (318 vs 513) |
| 3 | 0.0085, 0.0000, 0.0234, 0.0063 | the same 27 tokens |
| 4 | 0.0074, 0.0000, 0.0115, 0.0065 | the same 4 tokens |
| 1, other chunk size (512 vs 8192) | 0.0026, 0.0000, 0.0174, 0.0030 | the same 32 tokens |

The last row is the yardstick: the same model on one GPU moves as much when only its prompt chunks change, so the
split adds no error beyond this MoE's own rounding sensitivity (near ties of the router). One GPU is unchanged: its
logits are bit-identical to the build before (full cache, and a 1.2 GiB cache at 50 % hits three times), and its
speed the same (best of two: 608 vs 612 tok/s prompt, 21.6 vs 21.8 tok/s generation). Two GPUs give the same logits
run after run, with full and with small (2 GiB) caches.

## Flash Next (Qwen3.8 Flash Next, qwen4exp, 2026-11-13)

Asked for on issue #4 (manoreken2): over 4 Pro B60s (96 GB) its experts fit in the GPUs' memory instead of
streaming from the SSD. The plan, written before the code:

| Part | How it is split | Why |
|---|---|---|
| Routed experts (512, 10 per token) | by expert, as the 35B: GPU r holds experts [e0, e1) (128 each over 4), global ids everywhere | the same hooks as the 35B (`tp_moe_mask` / `tp_moe_scatter` / `tp_moe_tiles1` / `tp_moe_combine`); by column would need the 640-wide FFN cut in 256 units, which it is not |
| Shared expert (FFN 640) | whole on every GPU, added by GPU 0 | 640 is not a multiple of 256; it is ~5 MB a layer |
| DeltaNet (36 layers, 16 k-heads, 48 v-heads) | by k-head pairs, as the dense models (3 GPUs: 6 / 6 / 4 k-heads) | the largest dense part (~2/3 of the non-expert weights); its sigmoid output gate is per v-head |
| Attention (12 layers, 2 kv-heads, 24 q-heads) | over 2 GPUs by kv-head (12 q-heads each, half the KV cache); over 3 or 4 whole on every GPU (no sum), as the 35B, or by q-head with `ARC_TP_ATT_QSPLIT=1` (2026-12-09: over 3, 6 / 6 / 12 q-heads; not run on Flash Next itself) | the 35B's rule; the q-head split measured on Qwen4 (same blocks, 16 q-heads) over 3 B50s, see "Mixture of experts" |
| QSA indexer (keys, pooled-key cache, queries) | whole on every GPU | its block choice is one per row for all heads, from the block input every GPU has |
| Hyper-connection mixers (`hc_attn_*`, `hc_ffn_*`, `output_hc_*`) | whole on every GPU, on the 4 streams of the residual every GPU holds | they read the whole residual; cutting them would need an all-gather of the 10,240 gates per mixer (97 more sums per token) |
| PLE (layer 1: the host n-gram rows, key / value, the dilated conv) | whole on every GPU (each shard's thread reads its rows) | small; its state is next to the DeltaNet state of layer 1 |
| Output head | vocabulary rows, as before; the final mixer whole | |

**Where the sums go.** On one GPU each block writes its output to `hco_` and `hc_combine` adds it to the 4 streams,
each with its own weight. Split, each GPU's block output (`ssm_out`, `attn_output`, the MoE combine) is a partial sum;
it is summed over the GPUs into `hco_` (cleared first: the same sums as the dense models', `tp_reduce_at` with `hco_` as
the destination) and `hc_combine` then runs as on one GPU. Every GPU gets the same float sum, so the streams stay
identical. Sums per token: 2 per layer over 2 GPUs (96), 84 over 3 or 4 (the attention whole; 96 with `ARC_TP_ATT_QSPLIT=1`).

**Expert streaming per shard.** Kept, not refused: each GPU streams and caches only its own experts (the XCache range
the 35B already has). Over 4 B60s each holds a quarter of the experts, which fits; over 2 the cache holds what fits of
each half and streams the rest, as one GPU does with all of them.

**Off in a split model:** the sums beside the next chunk
(`ARC_TP_OVERLAP`, dense models only). Flash Next's MTP head runs opt-in with `--mtp` on GPU 0 (see "MTP drafting
on the tensor split" above).

**Cost left on every GPU:** the mixers are ~0.9 GB of Q8_0 per token read by each GPU (97 mixers of ~9 MB), as much as
the routed experts of a token on one GPU; the next step for speed, if the B60s show it, is to divide each mixer's up
projection by column and all-gather its 2,560-value output (one more small sum per mixer).

**Memory per GPU** (laptop logs, ARC_TP_SIM, a 450-token context): the weights and buffers without the experts 5.45 GiB
on one GPU, 3.93 GiB per GPU over 2 and 3, 3.66 over 4 (the mixers, PLE and, over 3-4, the attention are on every GPU);
the experts 26.1 / 17.4 / 13.0 GiB per GPU over 2 / 3 / 4. Over 4 B60s (24 GB each) every GPU holds all of its experts
(~16.7 GiB with the rest) and room for the context; over 3 it is close (~21.3 GiB before the context); over 2 they
stream as on one GPU.

**Checked** on the laptop with `ARC_TP_SIM=1` (2026-11-13), Flash Next IQ3_S, KL against the f32 reference
(`tools/ref_forward`, `REF_ALL=1`) on 450 tokens of README.md, every position; the split's `runz --kl-ref` now
measures the prompt path too (the prompt in one pass, every row's logits read from the rows it left), then the same
tokens one by one:

| GPUs | Default: prompt / decode | top-1 | `ARC_FN_PRECISE=1`: prompt / decode | top-1 |
|---|---|---|---|---|
| 1 | 0.0168 / 0.0151 | 421 / 424 of 450 | 0.0093 / 0.0096 | 430 / 428 |
| 2 | 0.0157 / 0.0140 | 430 / 429 | 0.0097 / 0.0110 | 425 / 430 |
| 3 | 0.0159 / 0.0176 | 424 / 419 | 0.0095 / 0.0084 | 431 / 427 |
| 4 | 0.0165 / 0.0162 | 426 / 431 | 0.0083 / 0.0088 | 431 / 431 |

Again on 2026-11-19 with today's more exact defaults (release 2026.11.19.03), on a Japanese answer (548 tokens of my
own text in the chat template, a question about the Hongwu Emperor; manoreken2's video found typos in Flash Next's
Japanese over 4 B60s), token by token against the f32 reference:

| GPUs | Default: mean KL (max) | top-1 | `ARC_FN_PRECISE=1`: mean KL (max) | top-1 |
|---|---|---|---|---|
| 1 | 0.0022 (0.064) | 543 / 548 | 0.00075 (0.019) | 544 / 548 |
| 2 | 0.0030 (0.109) | 540 | 0.0014 (0.058) | 541 |
| 3 | 0.0030 (0.151) | 541 | 0.0013 (0.044) | 540 |
| 4 | 0.0023 (0.068) | 539 | 0.0012 (0.030) | 542 |

A split adds about 0.0006-0.0008, the same in both modes and the same with `ARC_TP_SUM=f32` (a generated token's sums
are f32 anyway): the sums added in another order, as the 27B's 0.0007-0.001 against one GPU below. It shows now
because one GPU's precise mode is down at 0.00075. Every top-token change, one GPU or split, is a near tie in the
reference (top-2 margin 0.0004-0.12). Well inside the limits, and not the typos of a release from 11-14 or before
(then one GPU's own KL was 0.015-0.017, as in the table above).

The split lands inside one GPU's own spread (the same model on one GPU with chunks of 512 instead of 2,048 moves the
last prompt position's KL by 0.014, a decode step's by up to 0.033), in both modes: the default within the ~0.02
allowed for Flash Next's fast mode, precise under 0.015. Greedy text over 2 GPUs after a 1,830-token prompt: the same
4 tokens as one GPU, then a near tie. (`ARC_H8=1` on one GPU, asked on the way: 0.0219 instead of 0.0168; H8 rotates
Flash Next's activations after their int8 rounding, so it does not help here.)

- **Failsafes** (2 GPUs, `ARC_TP_TIMEOUT=5`): `ARC_TP_HANG=1:20` (a prompt sum), `1:20:wait` and `0:97` (the first
  generation sum) each ended with the expected error in 43-90 s (the load included), no process left.
- **Unchanged:** Flash Next on one GPU, the 27B over 2 and the 35B over 2 and 4 give the same logits bit for bit
  as the build before (1,830-token prompt + 4 tokens, `--dump-logits`).
- **Not checked:** speed (it needs several GPUs), `serverz --gpus` with Flash Next (the same mirrored calls as the 35B),
  prompts past QSA's 2,048 keys over 2 GPUs (the attention divided there).

## Inkling 2 (inkling2, 2026-12-18, the tensor split)

Inkling 2 Mini splits by tensors when its experts are streamed (the default; `ARC_INK_RESIDENT=1` stays on one GPU).
Nothing in the split's code names it but its rules and two sums:
- **Attention by kv-head** (8 kv-heads of 3 q-heads each: up to 8 GPUs). Beside the usual q / k / v / output, its own
  weights divide by the same heads, as rules of the block kind `InkAttention` in `zero/mgpu/tp_rules.h`: the output
  gate, the relative-position buckets, the sink projection and the q / relative clips by q-head; the K / V convolution
  projections (4 taps a kv-head) and the K / V convolutions' weights (a row a channel) by kv-head. The relative bias
  is shared by the heads and stays whole. `attn_output`'s columns are cut in whole 32-value blocks (its BF16 weights
  become Q8_0 on load), so a GPU's 384 columns pass the check that Qwen's 256-value quant blocks need.
- **Experts by range**, as the 35B's: each GPU streams and caches its range of the 128 experts; Inkling has no shared
  expert.
- **Two sums.** The attention's output and the experts' output each go through a short convolution over the whole row
  before they join the stream, so the GPUs' partial outputs are summed into `ink_ao_` / `ink_mo_` (`tp_sum_into`)
  first, and the convolution then runs on every GPU (no longer in the output GEMV's epilogue there).
- **Whole on every GPU:** the stream, the loop's blocks and bank, the mixes, the controllers, the router, the norms.
  The head divides by vocabulary rows as for every model; the rows past the tokenizer's vocabulary are masked by
  their global index.

Checked under `ARC_TP_SIM=1`, Inkling-2-Mini-UD-IQ4_XS, 320 prose tokens against the f32 reference (`--kl-ref`):

| GPUs | KL, prompt path | KL, token by token | max | same top token without near-ties |
|---|---|---|---|---|
| 1 | 0.00282 | - | 0.038 | 99.7 % |
| 2 | 0.00345 | 0.00282 | 0.046 | 99.0 / 99.3 % |
| 3 | 0.00321 | 0.00278 | 0.054 | 99.0 / 99.3 % |
| 4 | 0.00280 | 0.00334 | 0.040 | 99.0 / 98.3 % |

The 48 greedy tokens of a short answer are the same on 1 / 2 / 3 / 4 GPUs in runz, and `serverz --gpus 2 / 3` gives
one GPU's answer word for word. Inkling on one GPU and the 27B, the 35B and Qwen4's splits give the same logits bit
for bit as before.

**Not yet:** pictures on a split (`vision_split`) and the speed, which needs several cards. DSpark drafting runs on
both splits since 2026-12-18 ([below](#dspark-on-a-split-2026-12-18)).

## Inkling 2 by layers (2026-12-18)

`--split layer` gives each GPU whole layers of Inkling 2, its experts streamed as by tensors. A token does not visit
the layers once in order: Inkling 2 Mini runs layers 0-5, then its loop core, layers 6-17, three times, then
18-23 (48 visits of 24 layers). So the split runs a token's visits in segments, each a call on the GPU that holds
their layers, and a GPU may get several segments of one call (`PpEngine`'s schedule, `zero/mgpu/engine_pp.h`; the
server's mirror runs the same schedule for every call that passes rows on).
- **The hand-off.** Between two segments goes what the next visits read, a row a token: the stream, the residual
  blocks pushed so far, the prelude while a later pass still starts from it, and inside a later pass the bank (the
  previous pass's blocks) and its output (`ink_pp_width`, `ink_cut_at` in `zero/engine_inkling.h`). On a split the
  loop takes its copies form, which gives the same words as its buffer swaps.
- **The cuts.** A cut at the core's ends costs one hand-off, as any model's cut. The automatic shares (no
  `--tensor-split`) move a cut inside the core to its nearer end, the later one on a tie, so the last GPU (GPU 0,
  with the head) holds the fewer layers: 2 GPUs 0-17 | 18-23, 3 GPUs 0-5 | 6-17 | 18-23. A cut left inside the core
  (4 GPUs, or given shares) works and prints its cost, for 4 GPUs: "a cut inside the loop core (layers 6-17, visited
  3 times a token) passes the stream between GPUs 7 times a token instead of 3; cuts at layers 6 / 18 (3 GPUs) avoid
  that". Whether a 4th card ever wins is for the owners' runs.
- **What a GPU holds:** its layers' weights, their cache slots (the loop's later passes' slots too, with their
  layer), its layers' experts in its cache; the first GPU the token norm, the last the output mix and the head.

Checked under `ARC_TP_SIM=1`, Inkling-2-Mini-UD-IQ4_XS: on 2 / 3 / 4 GPUs and on 2 with `--tensor-split 1,1` (a cut
inside the core, 5 hand-offs) the logits of a 1,052-token prompt in chunks of 512 and 16 generated tokens are one
GPU's bit for bit, and `serverz --split layer` gives one GPU's answer word for word. `ARC_INK_RESIDENT=1` runs on one
GPU.

## DSpark on a split (2026-12-18)

Inkling 2's DSpark drafter (`--dspark`) runs on both splits; on each GPU, `Engine::dsp_block_here` and its
neighbours in `zero/engine_dspark.h` say which parts it holds.
- **By layers:** the last GPU holds the head, so it holds the drafter whole and drafts as one GPU does. The drafter's
  taps (the stream as listed visits start) are taken on the GPU that runs those visits and go along with the
  hand-off (`ink_cut_at`'s `ntap`: a row of n_embd a token for each tap taken before the cut). Verification is the split's normal
  8-row call; each GPU keeps its own layers' conv inputs and moves its states on by the accepted rows.
- **By tensors:** the stream is whole on every GPU but the head is shared out by vocabulary rows. GPU 0 holds the
  block, its context caches and the taps; it runs the block and sends the 7 mask rows and the feature row to the
  others. Every GPU runs the head over its rows and the Markov chain's gates (the same inputs everywhere). The GPUs
  then agree, through host memory, on each row's candidates (the K largest of their top-K lists) and on its draft
  (each candidate scored by the GPU that holds its row, the best score taken). Each GPU keeps the correction table
  for its own rows (F, fb) and none keeps `markov_w1` on the GPU (rows read from the mapped file).
  `ARC_DSP_TOPK` must be 1-64 there.

Checked under `ARC_TP_SIM=1` (Inkling-2-Mini-UD-IQ4_XS, dspark-Inkling-2-Mini-Q8_0, the golden prompt in chunks of
512, 64 generated tokens): by layers on 2 / 3 / 4 GPUs and with a cut inside the loop core, one GPU's text, drafts
and acceptance (102 drafts, 29 accepted), the logits bit for bit; by tensors on 2 / 3 / 4 GPUs, the split's own
plain text word for word. The tensor split's logits are not one GPU's bit for bit, so its text can leave one GPU's
at a near tie and the acceptance with it (27 / 27 / 28 of 108 / 108 / 105 here); where the text is one GPU's, the
drafts are one GPU's. `serverz` gives the same answers.

## DFlash2 on the tensor split (2026-12-21)

The drafter (`--dflash`) runs on GPU 0 alone: its layers, its context accumulator and rings, and the features it
reads from the model's target layers, which every GPU of a tensor split holds whole (the stream after each layer's
sums). Each draft step:
- GPU 0 runs the drafter's block and sends its draft rows (up to 15 of n_embd floats) to every GPU through host
  memory.
- Every GPU runs the model's head over its vocabulary rows and keeps each row's top-K (the drafter's `selector_top_k`,
  16), its largest logit and its sum of exponentials.
- GPU 0 joins them: each row's K largest of all (the lower token first on equal values), the sums rebased to the
  largest logit of all. It runs the drafter's selector and path probability as one GPU does (`Engine::dfl_select`)
  and sends the drafts to every GPU, which verify them together as MTP's drafts.
- GPU 0 alone decides between MTP and DFlash2 for each step (`dfl_pick`) and tells the others.

The drafts are one GPU's but where the logits differ in their last bits (the split's sums), and verification keeps the
greedy text either way. Checked under `ARC_TP_SIM=1`:
- The Qwen3.6 35B-A3B over 2: the drafted text is the split's plain text, 18.4 against 13.8 tok/s (times under the
  simulation mean little). Its first draft steps' candidates are one GPU's (the same tokens, logits within ~0.5);
  acceptance follows the text: prose 3.20 tokens a pass against one GPU's 3.31, a code prompt where the split's text
  turns into an English comment 3.28 against 4.80.
- Muse Glimmer over 3 (chunk 512): the drafted text is the split's plain text, 3.96 tokens a pass. Over 2 the
  laptop's memory holds it only without the drafter.

## Muse Glimmer (muse-glimmer, 2026-12-20, the tensor split)

Muse Glimmer 1.5 splits by tensors over 2, 3 or 4 GPUs. As for Qwen's dense models, the split's code names it only
in its rules:
- **Attention by kv-head.** Its 2 kv-heads have 16 q-heads each, so each GPU holds one kv-head: its rows of q / k / v,
  its rows of the output gate, a matrix of its own here (the block kind `AttnGate` in `zero/mgpu/tp_rules.h`, rows
  by q-head), and its columns of `attn_output`. The q / k norms' weights are shared by the heads and stay whole.
- **FFN by columns:** 9,984 of the 19,968 columns of gate / up on each GPU, and the same columns of down.
- **The output norms after the sum.** Glimmer norms each block's output before adding it to the stream
  (`post_attention_norm`, `post_ffw_norm`), and a norm needs the whole output: the GPUs' partial outputs of
  `attn_output` and down are summed into `big_` first, and every GPU norms the sum into its stream
  (`block_out`). Two sums a layer, 104 a token, as for a dense Qwen model.
- **Rings on every GPU.** Each GPU keeps its kv-head's sliding-window rings (the window and one chunk: 6,144 rows at
  the 4,096-token chunk) and its full layers' cache. Snapshots and rewinds are mirrored calls, so each GPU copies and
  puts back its own window.
- **Whole on every GPU:** the stream, the norms, the embeddings' norm. The head divides by vocabulary rows; its
  softcap is in the GEMV's epilogue, row by row.

- **3 or 4 GPUs: by q-head (since 2026-12-21).** With more GPUs than its 2 kv-heads, the GPUs share the kv-heads and
  each holds some of its kv-head's q-heads (`tp_att_qsplit_`, which the MoE models have opt-in as
  `ARC_TP_ATT_QSPLIT`): over 3 GPUs 0 and 1 hold 8 q-heads of kv-head 0 each and GPU 2 the 16 of kv-head 1; over 4,
  8 each. The GPUs sharing a kv-head each compute its K / V and keep its rings (a copy: 1 / 2 of the K / V and rings
  instead of 1 / N). Their rows of q and of the output gate and their columns of `attn_output` follow the q-heads.
  The memory plan counts the most q-heads any GPU holds (GPU 2's 16 of 32 over 3), so every GPU plans alike. The log
  names each GPU's kv-head and q-heads.

Checked under `ARC_TP_SIM=1`, Muse-Glimmer-1.5-30B-UD-IQ4_XS, the first 256 tokens of tests/gemm_golden_prompt.txt
against the f32 reference (`--kl-ref`, chunk 512):

| GPUs | KL, prompt path | KL, token by token | max | same top token without near-ties |
|---|---|---|---|---|
| 1 | 0.00194 | 0.00090 | 0.025 / 0.008 | 99.2 / 99.6 % |
| 2 | 0.00190 | 0.00092 | 0.031 / 0.007 | 99.2 / 99.6 % |
| 3 | 0.00184 | 0.00085 | 0.015 / 0.013 | 99.6 / 99.6 % |
| 4 | 0.00168 | 0.00108 | 0.019 / 0.017 | 98.4 / 99.6 % |

- `runz --snap-test --gpus 2` (which runs on a split since 2026-12-20, as `serverz --gpus` drives it): a snapshot
  restored after 2,562 other tokens, and a rewind, give the next 826 tokens' logits bit for bit. A split keeps no
  saved conversations (the server turns them off for `--gpus`).
- The greedy text leaves one GPU's at its 9th token, a near tie: one GPU's top two 0.443 / 0.423 (0.045 nats), the
  split's the other way round, 0.439 / 0.409. The sums' order differs, so the logits are not one GPU's bit for bit.
- Each GPU's products keep one GPU's routes and rows (`ARC_GEMM_PLAN=1`; q / the gate 2,048 rows, k / v 128,
  gate / up 9,984, down's K 9,984): only down's W8 tile splits its K 3 ways instead of 5. On B-series cards the
  shapes fit the XMX prompt GEMM (K a multiple of 256) and the wide tile's columns (32 on a B60, 64 on a B70); k / v's
  128 rows fill a tenth of a B60's 1,280 threads.
- A B60's plan of GPU 0's part (`serverz -m ... --plan-for 24 --kind b60 --gpus 2`): chunks of 4,096, rings of 6,144
  rows, 12.83 of 24 GiB at --ctx auto's 1,048,576 tokens.

- Over 3 GPUs (`runz --snap-test --gpus 3`, a 3,562-token prompt): device and host snapshots and a rewind, the next
  3,561 tokens' logits bit for bit.
- By layers too (`--split layer`): 2, 3 and 4 stages give one GPU's logits bit for bit, with and without DFlash2.

**Not yet:** the speed, which needs the cards; what Glimmer lacks on one GPU too.

## Nanbeige4.3 (nanbeige, 2026-12-24)

Split by the rules of Qwen's dense models: attention by kv-head, the FFN by columns, two sums a layer. Its layers run
twice, so a token has 88 sums, 2 for each of the 44 runs. Every GPU keeps its kv-heads' cache for both runs and one
copy of its share of the weights. `--split layer` cuts the 44 runs, not the 22 layers of the file: a stage holds the
weights of the runs it makes.

Its DFlash2 drafter runs on both splits as the other models' do ("DFlash2 on the tensor split" above); its target
layers count the runs, 0-43. Not run on a GPU yet.

## Spark-X2.6 (spark2_5, 2026-12-24)

Split by the rules of Qwen's dense models, two sums a layer (72 a token), over up to 4 GPUs: it has 4 kv-heads of 4
q-heads each. What differs:
- **q, k and v are one matrix** of the file (`attn_qkv`): a GPU takes its q-heads' rows out of the first part and its
  kv-head's rows out of the other two (the unit `HeadQkv` in `zero/mgpu/tp_rules.h`).
- **The gate has one row a head**, 16 in all: whole on every GPU, each reading its own heads' values.
- **The window layers' rings** are kept on every GPU for its kv-heads, as Muse Glimmer's are.
- **Its DSpark drafter** runs as DFlash2 does ("DFlash2 on the tensor split" above): the drafter on GPU 0, the output
  head over every GPU's rows, the Markov step on GPU 0. By layers it is on the last stage, and the stages before pass
  its target layers' rows on with the hand-off.

`bash tests/test_split_features.sh --sim` compares the drafted text with the plain text on every split of the small
random models; `--model M.gguf --dflash D.gguf --gpus 2,3` does so with a real one. Not run on a GPU yet.

## Experts in RAM (GPUs with memory of their own)

Experts are read from the SSD unbuffered (no Windows file cache), so a machine with a large RAM never used it for
them. On a GPU with memory of its own (`zrt::integrated()` false: Arc B580 / B60 / A770, not the iGPUs) each record
read from the SSD now goes into pinned host memory and stays there, up to the free RAM less 16 GiB
(`serverz --expert-ram-gb N`, `ARC_XRAM_GB`, 0: off). A split model's GPUs share one pool: since 2026-11-16 at most
32 GiB per GPU and half the RAM free beyond 16 GiB, and since 2026-11-17 at most 128 GiB for all the GPUs together
(`zero/engine_stream.h`; manoreken2's 4 B60s, DeepSeek-V4.1 Q8: 0 / 8 / 16 / 32 GiB per GPU gave generation 3.55 /
6.69 / 8.51 / 9.25 tok/s, while 48 and 64 GiB per GPU stopped after loading; issue #4). A later miss of that expert is no SSD
read: the GPU copies it from RAM (PCIe DMA), no CPU copy in between (a memcpy into the staging memory ran at only
3-4 GB/s on the laptop). The tiers are then GPU cache -> RAM -> SSD.

The tier's size has been computed from the machine since release 2026.11.26.01 (PR #100's first part,
`zero/engine_stream.h`). On Windows, the budget the GPUs may map is divided by the GPUs, because each counts the shared
pinned memory in full. Then it's less what is mapped already and 8 GiB, and divided by the GPUs again. The fixed caps
above (32 GiB a GPU, 128 GiB in all) are gone there. Linux keeps them until a run there measures the limit. One start
line names the parts.

**`ARC_XBUF=1`** (opt-in, manoreken2's PR #100, release 2026.11.27.01) reads the expert file through the OS file cache
instead of unbuffered. Unlike the tier, the cache is pageable, so it takes nothing from what Windows lets the GPUs pin,
and it outlives the process. It helps where the GPU caches and the RAM tier don't hold every expert but free RAM holds
a large part of the file:
- **manoreken2** (4 x B60, DeepSeek-V4.1-Flash Q8_K_XL): an 8K prompt 64 -> 96 tok/s, generation about 3 % slower
  (16.4 -> 15.9 tok/s);
- **hansong80** (2 x A770, 96 GB, the 35B, whose experts fit in the caches and tier): no gain once warm. Their first
  run was slower only because it was cold.

The output is the same with and without it: the laptop's 35B logits are equal. Where the file is far larger than free
RAM, the cache only churns: the misses still reach the SSD, and every read costs an extra copy. A rule that turns it on
only where the caches and tier can't hold every expert, and free RAM can hold a useful part of the file, is planned
(the user, 2026-11-27).

On the laptop (forced on, iGPU, 4 GiB cache: not a case it is meant for) the logits are bit-identical with and
without it; generation the same (13.1 vs 13.3 tok/s), the prompt slower (275 vs 372 tok/s: the RAM is the iGPU's
memory too). The numbers that count are a B60 machine's: `serverz --expert-ram-gb 0` against the default.

## Accuracy (checked on one GPU, 2026-10-31)

`ARC_TP_SIM=1` runs the N shards on GPU 0, each with its own command list. It checks the split; its speed means
nothing.

- **Greedy text:** identical to one GPU on both models.
  - 4B: 32 tokens after a 2,280-token prompt, 2, 3 and 4 shards.
  - 27B: 16 tokens after a 552-token prompt, 2, 3 and 4 shards.
- **Logits:** not bit-identical, because the sums are added in another order. KL against one GPU is 0.0007-0.001
  (top-1 the same at every position; 27B over 2 / 3 / 4: 0.00087 / 0.00078 / 0.00068).
- **Against an f32 reference** (`tools/ref_forward`, 4B, 200 positions through the decode path), the split is as
  accurate as one GPU:

| | KL mean | KL max | top-1 |
|---|---|---|---|
| 1 GPU | 0.00113 | 0.0143 | 196/200 |
| 2 shards | 0.00096 | 0.0091 | 196/200 |
| 3 shards | 0.00110 | 0.0208 | 198/200 |
| 4 shards | 0.00109 | 0.0251 | 197/200 |

- **One GPU is unchanged:** the 4B and 27B logits are bit-identical to the build before multi-GPU.

## Measured on 4 Arc Pro B60 (issue #4, 2026-10-31)

Qwen3.8 27B GSQ-RCO IQ3_S, `runz --bench-pp 512 --n 64 --gpus N`, two runs each (the owner's machine: no peer access
between the GPUs, every sum through host memory). Generation by the median step (the tg64 total includes a slow
first step):

| GPUs | Generation step | tok/s | vs 1 GPU | pp512 | vs 1 GPU | Waiting for the sums |
|---|---|---|---|---|---|---|
| 1 | 45.7 ms | ~21.9 | 1.00x | 383-395 tok/s | 1.00x | - |
| 2 | 28.0 ms | ~35.7 | 1.63x | 489-503 | 1.28x | 21.5-21.9 ms of a token |
| 3 | 23.2 ms | ~43 | 1.97x | 531-532 | 1.36x | 33.6 ms (a slow step in the run) |
| 4 | 18.7 ms | ~53 | 2.44x | 531-541 | 1.38x | 12.7 ms |

- "Waiting" counts a shard's time in its sums, the host round trip and the wait for the slowest shard's kernels
  alike, so it is not the transfer alone. Against the ideal (4 GPUs: 45.7 / 4 = 11.4 ms), the 4-GPU step has ~7 ms
  more: ~57 µs for each of its 128 sums, not the 16-20 µs the probe measured for a single copy.
- Prompts gain little: each sum of a 512-row chunk moves 10 MB through host memory, 128 times a chunk, about 0.4 s
  of the ~1 s per chunk.
- One run of 3 GPUs and one of 4 ended while loading in the driver's "Abort was called at 252 line in file:",
  right after the shards' XMX checks. The shards after the first were made at the same time; since then they are
  made one after another (`ARC_TP_PARALLEL_LOAD=1`: together, for tests). The owner's check with the fix (commit
  79edbcd): 20 runs each of 1, 2, 3 and 4 GPUs, 80 loads, no abort; loading 8.7 / 14.9 / 11.7 / 9.3 s (1-4 GPUs,
  averages); every run's median step within 0.4 ms (2: 27.7-28.1 ms, 3: 22.8-23.1, 4: 18.5-18.7) and pp512 within
  2 tok/s (512.8 / 542.1 / 546.5).

**27B with `ARC_H8=1`, 2026-11-06** (commit 9c18778, `--bench-pp 4096 --n 16`; one GPU with H8 570 tok/s, 44.9 ms):

| GPUs | Prompt | Against one GPU | Median step | About | Waiting per token |
|---|---|---|---|---|---|
| 2 | 863 tok/s | 1.51x | 27.3 ms | 36.6 tok/s | 22.63 ms |
| 4 | 1,232 tok/s | 2.16x | 18.2 ms | 55 tok/s | 13.17 ms |

- `tg16` says 11.63 and 42.36 tok/s because it counts the slow first step. Use the median.
- That was the per-256 H8.

**27B, 2026-11-07** (commit 515f416, 2D block loads with a prefetch; one GPU 764 tok/s, 44.8 ms; H8 918 tok/s, 44.9 ms):

| GPUs | Prompt | Against one GPU | Median step | H8 now: prompt |
|---|---|---|---|---|
| 2 | 1,097 tok/s | 1.44x | 27.3 ms | not run |
| 4 | 1,501 tok/s | 1.96x | 18.4 ms | 1,570 tok/s (1.71x its one GPU) |

Over 4 GPUs a chunk takes 2.6-2.7 s where the GPU time per card would allow 1.1-1.3 s: the sums are the limit now.

Next for speed: f16 parts for prompts (half the bytes), the next GPU waiting on an event instead of a host wait and
a barrier, and batch decoding (a step's sums carry several rows for the cost of one).

## Long contexts over 4 Arc Pro B60 (issue #4, release 2026.11.14.05)

`runz --gpus 4 --bench-pp N --n 32 --prof`, sums through host memory (Windows). Prompt in tok/s, three runs each;
generation (32 tokens) after the prompt:

| Model | 64K prompt | 131K prompt | 262K prompt | Generation after 131K / 262K |
|---|---|---|---|---|
| Qwen3.8 27B GSQ-RCO IQ3_S | 1,258 (1,169 in a repeat) | 970 | 662 | 32.2 / 29.0 |
| Qwen3.6 35B-A3B UD-IQ4_XS | 2,187 | 1,267 (runs 1,230-1,360) | 699 | 44.5 / 37.0 |
| Qwen3.8 Flash Next GSQ-RCO IQ3_S | 969 | 778 | 525 (runs 525-549) | 26.9 / 22.4 |

- The first generation right after loading is slow (after the 64K prompt: 27B 7.9, 35B 2.7, Flash Next 1.6 tok/s);
  the 27B's repeat run generated 31.8. An open issue.
- `ARC_TP_OVERLAP=1`: no prompt gain (the 27B's 64K 1,169 -> 1,173 tok/s); it stays opt-in.
- `--budget` on a split 27B (the decoded weights kept): over 2 the 512-token prompt 1,028 -> 1,481 tok/s, but the 4K
  prompt 1,436 over 2 and 1,738 over 4, below 1,597 / 1,888 without it (release 2026.11.13.05); it stays opt-in.

## Expected speed (the estimate before the measurement)

One B60 runs the 27B IQ3_S at 21.5 tok/s, reading 11.3 GB per token in 45.3 ms. With N GPUs each reads 1/N, plus
128 sums of ~16-20 µs each (2-2.6 ms per token). Estimates:

| GPUs | Generation | Prompt |
|---|---|---|
| 2 | ~38-40 tok/s | ~2x |
| 3 | ~50 tok/s (the largest part ~37 %) | ~2.5x |
| 4 | ~65-70 tok/s | ~3x (a 4096-token chunk moves 80 MB per sum through host memory at ~6.6 GB/s) |

## Batched decoding over a split model

Since 2026-11-02 a split model holds conversation slots like one GPU does (each GPU its part of every slot's KV
cache and DeltaNet state), and `TpEngine::forward_batch` runs one generation step of several slots in one pass: the
weights are read once for all of them, and each of the step's sums carries B rows for the latency of one, so the
cost of the sums per token falls with B. In `runz`:

```powershell
.\bin\runz.exe <model.gguf> --bench-pp 512 --gpus 4 --bench-batch 8
```

It first checks that 8 greedy steps of every slot batched give the same logits as each slot alone, bit for bit, then
times a batched step for 1..N slots against one slot alone. Laptop (ARC_TP_SIM, one iGPU: only the ratios mean
something): both checks bit-identical; 4 slots together 3.26x one slot's tokens per second (27B over 2) and 2.41x
(35B over 4; one GPU 2.82x).

## The server: `serverz --gpus N`

```powershell
.\bin\serverz.exe -m <model.gguf> --gpus 4 --slots 4 --ctx 32768
```

The server drives shard 0 as its one engine. Every engine call that changes a conversation's state (forward,
batched steps, binding a slot, reset, the DeltaNet snapshots that let a conversation's next turn reuse its prefix)
begins with a `TpMirror` (`zero/mgpu/tp_mirror.h`): on a served shard 0 the same call runs on the other shards' threads
at once, and their logits are joined into shard 0's, so the server sees the whole vocabulary. On one GPU the guard
is one pointer test (logits bit-identical to the build before). A request's cancel (the web UI's stop) is asked on
shard 0 and its answer shared, so every shard stops at the same point.

Not with `--gpus` yet: the prompt and session caches on disk, the warm-up.

**Images (since 2026-12-13, Qwen3.5 / 3.6 / 3.8, Flash Next and Qwen4):** the `mmproj` loads on GPU 0 alone, shard 0's
or, with `--split layer`, the last stage's, and `--ctx auto` keeps its room there. One picture is encoded there, once;
its rows go into the prompt through host memory as on one GPU: on the tensor split every shard gets them, on the layer
split the first stage. `--mmproj -` leaves the encoder out. Nothing in this is a model's own: an encoder that
runs on one GPU runs on a split as soon as its text model does. Inkling 2's text splits by tensors since 2026-12-18;
its pictures on a split are not checked yet.
`bin\vision_testz MODEL MMPROJ IMAGE --gpus N [--split layer] [--inline]` compares a split
with one GPU (`ARC_VIS_LM`, `ARC_VIS_LM_FORCE`, `ARC_VIS_LM_REF`; `ARC_TP_SIM=1` on one).

Owners with several cards check pictures on their split with the kit (Linux: `bash bench/vision_split.sh` with the
same options in `--model` form):

```powershell
powershell -ExecutionPolicy Bypass -File bench\vision_split.ps1 -Model MODEL.gguf -Mmproj MMPROJ.gguf `
  -Image bench\small-text.png -Gpus 2,3,4
```

It runs one GPU, each split as tensor and layer, and one GPU again, and writes one line a run (the rows' hash, the
encoder's, prompt's and generation's times) and a PASS / FAIL verdict a split: the rows the same bits, KL mean <=
0.015 and the same top token >= 98 % without near-ties against one GPU. The laptop, `ARC_TP_SIM=1`, 300 picture
tokens, 32 forced steps (2026-12-18): Qwen4 35B-A3B and Qwen3.6 35B-A3B at 2 and 3, the 27B at 2, 3 and 4, all
PASS. The rows were the same bits on every split, the layer splits' answers too, and the tensor splits' KL max was
0.007-0.042 with every top token outside near-ties the same.

**The sums in pieces by default (2026-11-12):** measured faster on every machine that ran it (27B 4K prompt: 2 Pro
B60s 1,298.9 -> 1,368.8 tok/s, 4 Pro B60s 1,629.6 -> 1,734.0; a 27B IQ4_XS 32K prompt over two Arcs, the second
on PCIe x4, 903.9 -> 1,033.7), so `ARC_TP_PIPE` is on unless `=0`. The gain is far below the ~2x the link's two
directions suggested: most of a sum's time is not the copy itself (the waiting counts each GPU's work before it
too). The next step is to overlap the sums with the next chunk's work (the `ARC_TP_OVERLAP` branch, stage 1).

2026-11-13, with the wide-tile H8 GEMM on by default on each shard (release 2026.11.13.05, issue #4): the 27B's 4K
prompt over 2 Pro B60s 1,596.6 tok/s, over 4 1,887.6 (from 1,368.8 / 1,734.0).

Over 3 Pro B60s (release 2026.11.13.11): 1,723.9 tok/s. Flash Next on the same cards: a 4K prompt 665 / 1,202 /
1,491 tok/s and generation 5.72 / 34.4 / 32.7 tok/s over 1 / 2 / 4 (over 4, 13 GB of experts per GPU: all of them
cached; over 1, 33 %).

**`--ctx auto` on a split model (2026-11-12):** the dry probe is shard 0 of N (`tp_size` N, `tp_rank` 0: the
largest shard, which takes the extra unit of a count that does not divide), so the context is what one GPU's share
of the weights and the KV leaves on GPU 0. Before, it sized the whole model on one GPU, and a model bigger than one
card got the 4,096-token floor. Laptop, the 27B: weights 10.94 -> 5.47 GiB and 32.9 -> 16.4 MiB of context per 1K
tokens on 2 GPUs (auto context 208,896 -> 262,144, the trained maximum); the 4B split over 2 with `ARC_TP_SIM` loaded
at 262,144 tokens, 5.41 GiB on each GPU (the dry run's estimate: 5.5). A model that cannot be split is sized as on one
GPU (the load then falls back to one GPU, as before). Only GPU 0's memory is probed: a smaller second card is caught by
the split's own load, which then loads on one GPU. `serverz --list-models --gpus N` lists the contexts the same way;
`/props` says `gpus`, and zero-server's Pi sync passes it on, so Pi's model list matches a split server.
`zero-server -Gpus N`, `zero-pi --gpus N` and the launcher's "Run on" with several cards ticked start one (kept on
a restart and
a model switch like `-Slots`; `-Gpus 1` goes back to one GPU).

Checked over HTTP on the laptop (35B, ARC_TP_SIM 2): the same greedy answers as the one-GPU server (short questions
and a 1,710-token prompt), two chats at once the same as each alone, a request cancelled mid-prompt then another one
the same as before.

### `--ctx auto` and MoE expert residency (#260)

`--ctx auto` prefers a long context to keeping every expert in GPU memory, on both splits:

- **Tensor split (`--gpus N`):** as on one GPU, it leaves room for at most 90 % of the experts. A model whose experts
  would all fit can so get a longer context and read its last ~10 % from RAM or the SSD, which slows generation.
- **Layer split (`--split layer`):** it leaves room for one layer's experts only, so it takes the longest context that
  fits, up to the model's trained one.
- **For speed:** give a smaller `--ctx N`; it is always kept as given.

Planned on two Arc A770s 16 GB by lact-lab (#358; `serverz --plan-for 15.1 --kind a770 --ram 64 --gpus 2`: 15.1 GiB a
card under Windows, 64 GB of RAM, one slot, no image encoder; nothing was loaded). At `--ctx 262144` all six keep every
expert on the GPUs:

| Model / mode | `--ctx auto` (experts) | Max 100 % `--ctx` | Memory at 262,144 |
|---|---:|---:|---:|
| Tiel-Coder 35B UD-Q4_K_S, plain | 262,144 (100 %) | 262,144 (trained) | 12.29 / 15.10 GiB |
| Tiel-Coder 35B UD-Q4_K_S, `--mtp` | 262,144 (100 %) | 262,144 (trained) | 13.17 / 15.10 GiB |
| Qwen4-35B-A3B UD-IQ4_XS, `--mode fast` | 663,552 (89 %) | 528,384 | 13.31 / 15.10 GiB |
| Qwen4-35B-A3B UD-IQ4_XS, `--mode balanced` | 630,784 (89 %) | 495,616 | 13.52 / 15.10 GiB |
| Qwen4-35B-A3B UD-IQ4_XS, `--mode fast --mtp` | 430,080 (89 %) | 315,392 | 14.64 / 15.10 GiB |
| Qwen4-35B-A3B UD-IQ4_XS, `--mode precise` | 364,544 (89 %) | 286,720 | 14.74 / 15.10 GiB |

The third column is a multiple of 4,096 tokens: one step more and the cache holds 99 %. An image encoder needs room too:
in the two tightest rows (`--mode precise`, `--mode fast --mtp`) take a smaller `--ctx`, or `--no-mmproj`.

The layer split on the same cards (`--plan-gpus "1,0:layer"`) also keeps every expert on the GPUs at `--ctx 262144` in
all six (12.02-14.00 GiB on the fuller card), where `--ctx auto` gives Qwen4 1,048,576 tokens and reads experts from RAM
(balanced) or the SSD (fast with `--mtp`).

### When a GPU hangs

A GPU that stops answering would otherwise leave the others at a barrier for good, and the server with them:
- **Barrier timeout:** a shard waiting longer than `ARC_TP_TIMEOUT` seconds (default 120, far beyond one layer of a
  prompt chunk; 5 s to an hour) stops every shard; the error names the GPUs that did not come. Since 2026-11-15
  the limit counts again from each expert read from the SSD that finished: a shard reading its experts is slow, not
  hung (DeepSeek-V4.1's cold first prompt over 4 B60s passed 120 s, issue #4).
- **GPU waits** (`zrt::sync` on a split model's GPUs) wait in pieces of 100 ms: they give up after the same timeout,
  or, on GPUs 1 and up, as soon as another shard failed. GPU 0's waits leave only by the timeout: Whisper and
  Qwen3-ASR share that GPU, and their waits must not be cut short. One GPU waits as before, with no limit.
- **A thread stuck in the driver** 10 s after a failure is given up on (left running, its shard's memory left).
- **Since the audit of 2026-11-14:**
  - unloading frees the shards within one limit (`ARC_TP_TIMEOUT` + 30 s, failure or not), and a thread given up on
    there touches nothing of the freed model when its free ends (before: a free after a failure was given up on
    after 10 s and its thread wrote into freed memory; a GPU that stopped while freeing hung the unload);
  - `ARC_TP_OVERLAP`'s sum thread is waited for within the same limit (in serverz nothing else watches shard 0);
  - the expert prefetch thread's copy waits take its GPU's limit;
  - a timed copy of the link test that does not finish leaves its buffers and the model, as a GPU fault does;
  - out of device memory on a GPU shrinks that GPU's own expert cache (`XCache::shrink_this_gpu`).
- **No progress at all:** a pass, slot change or mirrored server call during which no barrier completes for
  `ARC_TP_TIMEOUT` + 30 s is given up on the same way, with no shard having failed: a shard stuck *inside* a driver
  call (not in a wait) throws nothing, and the request waited forever (self audit 2026-11-03, MG1). Loads and frees
  are not watched so (they meet at no barrier).
- **After a fault that left a split model unfreed**, no other split model loads in that server process (its threads
  may still run and would set the new model's flags): the server loads on one GPU and says to restart.
- The request gets the error (HTTP 500), the server stays up, `/health` answers 503 with `"status": "error"` ("restart the
  server"; also while another model loads, whose own 503 says `"loading"` or `"compiling"`) and later chat requests
  get 503 at once, before any stream starts (OpenAI's error shape, code `gpu_failed`; the other API formats in their
  own; until 2026-12-20 a streamed one got 200 and then the error as an event, #242). The way back is a restart: a GPU that hung keeps its memory and usually its fault until the
  driver resets it, so the server does not load the model again by itself.

After such a fault (a barrier or GPU wait that gave up) the split model is never taken as "in step" again: a call
counts as cleanly failed only when every GPU stopped on its own at the same point (a cancel, a context overflow), none
left a barrier or gave up a wait, all made the same number of sums and none is inside a barrier. Unloading it frees
nothing (a GPU may still run queued work; a thread given up on may still touch it): the memory waits for a restart.

Other failsafes:
- **Out of device memory on a GPU** (2026-11-14): a launch or allocation that runs out of memory on a split model's GPU
  shrinks that GPU's expert cache and retries, as one GPU does (`XCache::shrink_this_gpu`). Before, a split had no such
  hook: DeepSeek-V4.1 over 4 B60s at 262K ended the server at its first prompt (layer 27, `ds_expand`, issue #4).
  `ARC_FAKE_OOM=n` (tests: every n-th launch reported as out of memory): Flash Next over 2 (`ARC_TP_SIM`), both caches
  5.99 -> 5.00 GiB, the logits identical to the run without it. On a GPU that records a MoE model's kernels in lists
  (`ARC_BATCH`; by default Alchemist on Windows, the Arc 140T / 130T, every GPU under i915), a list that runs out of
  memory holds several layers' kernels when every expert is cached; the experts of all of them keep a place in the
  cache, or the error is reported and nothing of the list runs (2027-01-01; before, the earlier layers could read other
  experts). `ARC_FAKE_OOM_LIST=n` (test) refuses the n-th recorded list once.
- **f16 range:** a prompt chunk's partial sum beyond 65504 / N (the sum of N parts must fit f16 too), or not a
  number, is flagged by the conversion kernel on any GPU; then every GPU sums that projection in f32 (logged up to
  three times as "summed in f32 (failsafe)"). `ARC_TP_F16_LIMIT=0` (tests) sends every non-zero part there: the
  logits then equal `ARC_TP_SUM=f32` bit for bit.
- **The same layout on every GPU:** shards whose GPUs chose another weight layout, chunk or context than GPU 0 would
  run different passes and miss each other's barriers; the load fails with the values to give instead.
- **Decoded weights per shard** (2026-11-13): a shard keeps its W8 weights when its own share of raw + W8 fits
  `--budget` (before, the whole model was counted). The 27B: ~18.5 GB per GPU over 2 (`--budget 20`), ~9.3 over 4
  (`--budget 10`); then no decode per prompt chunk. The default budget stays 9 GB, as the context then shrinks.
- **Host memory of the sums:** `2 x N x chunk x n_embd x 4` bytes of pinned host memory, outside `--budget` (the 27B
  over 4 GPUs: 671 MB at chunk 4096, 1.3 GB at 8192): a larger `--chunk` doubles it.
- **`serverz`:** a model that cannot be split by tensors or a split that fails to
  load is loaded on one GPU instead, with a line in the log. A shard that runs out of GPU or host memory while it
  is made counts as such a failure (`zrt::oom_throws`: its allocation throws instead of ending the process).
  `ARC_TP_OOM=r` (tests) fails shard r's first allocation of 256 MB or more.

Only the split model's own work takes the wait limit (`zrt::tp_guarded`: the shard threads, and the server's thread
inside a mirrored call). GPU 0's other users (Whisper, Qwen3-ASR, images) wait as always, so a long wait of theirs
never marks the split model faulty.

Two consequences:
- The server's own GPU 0 work outside a mirrored call (reading logits, sampling) waits without a limit, as on one GPU.
- Whisper runs on GPU 0's command list too, so a guarded wait there also waits for any Whisper work queued ahead of it.

A faulted split model that is left unfreed (`TpEngine::disarm(true)`) does two things:
- it gives the GPUs their limits back, so the next model loaded does not inherit them;
- it sets every GPU's abort, so a thread given up on that is still polling its wait leaves it instead of polling
  forever.

The limit, abort and fault fields of a GPU are atomic, because they are written while such a thread may read them.

During loading, the staging buffer for the weight upload also comes from the allocation that throws, so a shard
short of host memory there falls back to one GPU as well. Freeing a half-built shard swallows a second error
(a GPU wait that gives up while freeing) and keeps the first.

`ARC_TP_HANG=r:k` (tests) makes shard r stop for good at its k-th sum; `ARC_TP_HANG=r:k:wait` makes it throw there as
a GPU wait that gave up. Laptop, `ARC_TP_TIMEOUT=5`: runz ended with
"GPU 1 did not reach the sum within 5 s" after ~15 s; the server answered that request with HTTP 500 after 17 s,
`/health` 503, the next requests at once with the error (since 2026-12-20 a 503, streamed or not).

## Sums without the CPU in the middle? `bin\event_probe.exe` (2026-11-02)

Today each sum of a generated token goes through the CPU:
1. each GPU copies its part to host memory;
2. its thread waits for it;
3. the threads meet at a spin barrier;
4. each GPU reads every part.

On 4 B60s that is ~57 us per sum, ~7 of the 27B's 18.7 ms per token.

Level Zero lets a GPU wait on an event that another GPU signals. The event comes from a pool made for several
devices, which the driver keeps in host memory (compute-runtime `event.cpp`), so no peer access is needed. Whether
that holds on Windows B60s is what the probe measures:
- whether the pool can be made;
- whether a 20 KB part arrives intact GPU a -> host -> GPU b, waited on by the GPU, for every pair;
- microseconds per sum, today's path against events, for 2..N GPUs;
- whether a GPU waiting on an event that no GPU will signal is released by the host (the failsafe);
- whether the driver has the experimental GPU memory waits (`zexCommandListAppendWaitOnMemory64`).

On the laptop, `--sim 2` runs two command lists on the one iGPU. That is a test of the tool, not of a link:
- pairs intact;
- 22.4 us per sum today vs 16.7 with events;
- the failsafe released the waiting list in 0.05 ms;
- the zex functions are present.

The decode sums on events were built on 2026-11-18 as `ARC_TP_EVSUM=1` (opt-in; "Not yet" below), after two Arc
A770s under Windows spent 73.5 ms of an 81 ms token in 128 sums (issue #35).

```powershell
.\bin\event_probe.exe
```

## DeepSeek-V4.1-Flash (deepseek41, 2026-11-14)

Split as Flash Next's MoE is: each GPU holds and caches its range of the routed experts (384 / N), computes their
part of every token's MoE output, and the parts plus the shared expert (on GPU 0 only) are summed into the block
output (`hco_`) that the hyper-connection mixing then adds to the streams (`tp_moe_combine`, then `tp_reduce_hc`).
Everything else is whole on every GPU: the attention (its one kv-head cannot be divided), the compressor and indexer,
the mixing, the vocabulary head's rows split as for every model. The Engram table's rows are read on the host by each
shard (they are a lookup, not a matrix product). One sum per layer, as for the 35B-A3B.

Memory per GPU: the dense part whole (its BF16 matrices as Q8_0) plus the GPU's expert cache; the experts kept in RAM
are one pinned pool every GPU copies from, so 4 GPUs do not need 4 copies in RAM.

Checked (laptop, `ARC_TP_SIM`), the tiny model with Unsloth's UD-Q8_K_XL types (`make_tiny_deepseek41 --unsloth`, then a .py, now `tools/make_tiny_deepseek41.cpp`,
16 experts all used, 100 random tokens), KL against tools/ref_forward, prompt / generation:

| GPUs | KL |
|---|---|
| 1 | 0.0052 / 0.0052 |
| 2 | 0.0053 / 0.0052 |
| 3 | 0.0053 / 0.0052 |
| 4 | 0.0051 / 0.0052 |

at the real widths (--real --unsloth: 384 experts, top 6, MXFP4) 0.066 on 1 GPU, 0.067 on 2 and on 4 (the random router's near-tied experts; the split adds nothing).

**Measured** (manoreken2's four Arc Pro B60s, Xeon Gold 6330, 1 TB of RAM; release 2026.11.14.09, runz, issue #4):

| Model | GPUs | 512-token prompt | generation |
|---|---|---|---|
| ISTA IQ2_XS | 1 | | 10.3 tok/s (13 tokens) |
| ISTA IQ2_XS | 2 | | 18.0 |
| ISTA IQ2_XS | 3 | 171 tok/s | 16.6 |
| ISTA IQ2_XS | 4 | 227 | 17.6 |
| Unsloth UD-Q8_K_XL | 1 (serverz) | 23 | 4.7 |
| Unsloth UD-Q8_K_XL | 3 | 109 | 7.6 |
| Unsloth UD-Q8_K_XL | 4 | stopped: a GPU missed the 120 s limit of a sum | |

Two GPUs nearly double generation; past two it stays flat (the sums: 40 a token, 4-8 ms of each token waiting)
while the prompt keeps gaining. The first prompt of a run reads the experts from the SSD (IQ2_XS over 4: 15.2 s, of
it 6.5 s waiting at the sums; the next ones 2.3 s). The Q8_K_XL over 4 ran on release .09, whose expert cache was
planned to 0.01 GiB of the memory limit (fixed in .10, and since .11 a GPU out of memory shrinks its own cache): to
run again. "The capital of France is" continues differently over 3 and 4 GPUs ("Paris." and the end) than over 1
and 2: the parts of a sum are added in another order, and the second token is a near-tie.

## NemoChonk (nemochonk, 2026-12-23)

- **Tensor split** (`--gpus N`): the routed experts are divided, `tpe_`'s ranges as for the 35B. Everything else is
  whole on every GPU (`tp_dense_whole_`): the DeltaNet and attention layers, the dense FFNs, the shared expert, the
  latent matrices. One sum per MoE layer, in the experts' latent space (768 values a token instead of 3,072), ahead of
  the norm that follows the experts (`tp_moe_combine_latent`).
- **Layer split** (`--split layer`): the three residual streams of a token go to the next GPU. A stage can hold no MoE
  layer; its expert cache is then empty.
- **Checked** on a small random model with simulated GPUs (`ARC_TP_SIM=1`) over 2, 3 and 4: the layer split's logits
  are the same bits as one GPU's; the tensor split's KL against the f32 reference is 0.00000 in precise mode, as on
  one GPU. No speeds measured yet.

## Drivers measured

- **Linux compute-runtime 26.44 against 26.40** (catduckgnaf, #131, 2026-12-06): 3 x Arc Pro B50, tensor split with
  the sums through host memory (`ARC_TP_P2P=0`), PCIe 3.0 x8 / x8 / x4, Ornith 35B-A3B Q4_K_M, `--gpus 3 --bench-pp
  4096 --n 128`, A B B A, the same package and switches:
  - generation 72.5 -> 75.3 tok/s (+3.9 %);
  - the 4K prompt 1,510 -> 1,509 tok/s (flat);
  - the logits identical, on one GPU and on three.

  26.44 changed copy offload and host USM, which the host-memory sums use. The run doesn't show which change gave the
  gain. On Linux, 26.44 or later is worth taking for a split model.

## Not yet

(Built since this list was begun: the layer split, "Two ways to split" above; the launchers' choice of GPUs, "Choosing
the cards".)

- With `serverz --gpus`: the prompt and session caches on disk.
- By layers: DeepSeek-V4.1.
- Inkling 2's pictures on a split model.
- By layers: prompts pipelined, so that both GPUs work at once, and the split chosen at load from the links' speed.
- Fewer host round trips per sum: **built 2026-11-18 for generation's sums, opt-in `ARC_TP_EVSUM=1`** (each GPU
  waits on every GPU's copy event, no host wait or barrier per sum; bit-identical under `ARC_TP_SIM`; two real GPUs to
  measure: two Arc A770s under Windows spent 73.5 ms of an 81 ms token in 128 sums, issue #35). Measured 2026-11-18 on two A770s under Windows (hansong80, issue #35): the host wait per token 72.7 -> 0.00 ms, the logits bit-identical, but generation 12.33 -> 11.98 tok/s (2.7 % slower, two rounds): the host round trips overlapped the GPUs' work, and each GPU waiting on both GPUs' events over an x4 link costs more. So it stays off; a layer split (#44) is the next try for slow links. Its failsafe: a
  shard that throws signals every event from the host at once, as does a model held after a fault, so no GPU's list,
  GPU 0's included (its waits have no abort), stays on a failed shard's event; a pass after such a release is never
  taken as in step, the model is loaded again. Slots: a PC's slots
  differ (x8 / x8, x16 / x4, x8 / x4, PCIe 4.0 or 5.0; the second card often on the chipset); the engine times every
  GPU's link at load ("links:"), and GPU 0, which the logits gather to, belongs on the fastest. The f16
  reduce-scatter for prompts (2026-11-02) took the 35B's 4K prompt over 4 B60s from 2,040 to 4,264 tok/s (issue #4).
