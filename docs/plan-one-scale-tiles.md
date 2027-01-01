# One-scale tiles for every weight type, every model and Alchemist (2026-12-31)

Part of QUEUE.md's row of the same name. It starts from the kernels of a fork tuned on one Arc 140V for Qwen4
UD-IQ4_XS in Fast mode. On a B580 they read a 4K prompt 2.4 times as fast as ours (the first 16 of 40 layers, every
expert on the card: 10,290 -> 24,450 tok/s; generation 199 -> 267) at nearly the same KL (Fast, 4,096 positions
against f32: prose 0.0204 -> 0.0231, code 0.0232 -> 0.0270). 

**The whole model gains less where the experts are streamed.** The same B580 (12 GB, PCIe 4.0 x8) with all 40 layers:

| | Ours | The fork | |
|---|---|---|---|
| prompt, 4,096 tokens | 4,043 tok/s | 4,292 | +6 % |
| prompt, 1,024 tokens | 1,024 | 1,388 | +35 % |
| generation | 69.8 | 75.9 | +9 % |

A 4K prompt copies ~10 GB from RAM, ~0.83 s of its ~1 s: about 5,200 tok/s is this card's ceiling with this file,
whatever the kernels do. So the kernels' full gain shows on cards that hold every expert, with files small enough to
fit, and on prompts of several chunks, which use a copied expert more than once. Measured so on 2027-01-01, the same
card and file after a first prompt: 8K 4,144 -> 6,810 tok/s (+64 %), 16K 3,842 -> 6,758 (+76 %), generation after 16K
61.7 -> 73.1 (+18 %).

The user's rules for it (2026-12-31):

- "for merging, tidying the codes to our format and write our own docs/comments", "so we can apply this to other
  models as well";
- "we still need to cover all quant";
- "keep the fastest one as fast mode within our KL threshold, then controlled KL to balanced, and so on";
- "don't forget to make for Alchemist too";
- "at least we cover quants offered by unsloth", "and ISTA Daslab, quants that usually come up in the issues";
- "make sure all one shared design, when KL and top token match, replace old codes entirely" (2027-01-01).

## What each part is

| Part | What changes | Who can use it |
|---|---|---|
| E, experts | one scale a row, a tile of up to 64 tokens in one launch, records turned for the read | every MoE model |
| M, mixers | 16-bit floats, the norm folded into the product, the streams kept as halves | Qwen4, Flash Next; the idea for NemoChonk's streams |
| D, dense products | long runs on rotated weights, inputs shared through the L1 cache | every model |
| S, state | the recurrence in blocks, updates kept in a list between tokens | DeltaNet hybrids; Mamba-2 (Nemotron-H) not tried |
| A, sparse attention | one list of key tiles for rows that see almost the same keys | Qwen4, Flash Next |
| H, output head | a 2-bit copy finds the best 512 tokens, those are scored exactly | every model with a large vocabulary |
| L, launches | small steps merged into their neighbours | every model |

## Experts: the weight types

The tile takes each of gate, up and down from one of two sources, chosen for each matrix when the model is loaded:
**decoded in the tile** (fastest, one decoder a type) or **int8 rows from today's decoders** (every type at once). So
all types run from the first merge on, and the decoders in the tile follow by use. A type or GPU kind that is slower
with the new tile is work left to do on the tile, not a reason for two designs ("The old code goes", below).

A file's name says little about its experts: most mix three to six types, layer by layer, and gate, up and down differ.
Read from the headers of every file that unsloth and ISTA-DASLab offer (2026-12-31; the main types):

| Model | Files | Gate / up | Down |
|---|---|---|---|
| Qwen4 35B-A3B, unsloth | IQ4_XS | IQ4_XS | Q4_K |
| | IQ4_NL, Q4_K_S / M / XL | Q4_K, IQ4_XS, Q5_K | Q5_K, Q6_K, Q4_K |
| | Q5_K, Q6_K, Q8_0, Q8_K_XL | Q5_K, Q6_K, Q8_0 | Q6_K, Q8_0 |
| | IQ2_M, IQ3, Q2_K_XL, Q3_K_XL | IQ3_XXS, IQ3_S, IQ4_XS | IQ3_S, IQ4_XS, Q4_K |
| | IQ1, IQ2_XXS / XS / S | IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M | IQ2_XS, IQ2_S, IQ3_XXS |
| Qwen4 35B-A3B, ISTA GSQ-RCO | IQ3_S, IQ3_XXS, IQ2_S, Q2_K_XL | IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS | IQ3_S, IQ2_S |
| | Q3_K, Q3_K_XL, Q3_K_XXS, Q4_K_S | Q3_K, Q2_K, IQ4_XS, some Q2_0 | Q3_K, Q2_K, IQ4_XS, Q4_K |
| Inkling 2 Mini, unsloth | Q3_K_XL and up | NVFP4 | NVFP4 |
| | IQ1 - IQ3_XXS, Q2_K_XL | IQ2_XXS, IQ2_S, IQ1_S, IQ3_XXS | Q2_0, NVFP4, IQ4_NL |
| Inkling 2 Mini, ISTA | all | IQ2_XXS, IQ2_S, IQ2_XS, IQ3_XXS | IQ4_NL, Q2_0 |
| Flash Next, unsloth | up to Q3_K_XL | IQ2_S, IQ3_XXS, IQ2_XXS, IQ4_XS | IQ4_NL, Q2_0, Q5_0 |
| | Q4_K_XL and up | Q4_K, Q5_K, Q6_K, Q8_0 | Q8_0, Q5_1 |
| Flash Next, ISTA | IQ3, IQ2_XS, Q2_0 | IQ2_S, IQ3_S, IQ3_XXS, Q2_0 | IQ4_NL, Q2_0 |
| Qwen3.6 35B-A3B, unsloth | up to IQ4_NL | IQ3_S, IQ2_S, IQ3_XXS, IQ2_XXS | IQ4_XS, IQ3_XXS, IQ3_S, IQ4_NL |
| | Q4_K and up, MXFP4 | Q4_K, Q5_K, Q6_K, MXFP4 | Q5_K, Q6_K, Q8_0 |
| NemoChonk 95B-A7B (no gate) | unsloth Q3_K_XL and up | MXFP4 | MXFP4 |
| | unsloth and ISTA, smaller | IQ3_XXS, IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS | IQ2_S, IQ3_XXS, IQ2_XS, IQ1_S |
| Nemotron 30B-A3B (no gate) | the box's two files | IQ4_NL | IQ4_NL |
| Gemma 4 26B QAT | Q4_0 | Q4_0, one matrix for both | Q4_0 |

Files named most in the issues since 2026-12-10: Qwen4 UD-IQ4_XS (226 times), Qwen4 GSQ-RCO IQ3_S (107), Qwen4
UD-Q4_K_XL (46) and Q4_K_M (41), Inkling 2 GSQ-RCO IQ3_S (36), Flash Next GSQ-RCO IQ3_S (34), Inkling 2 UD-IQ4_XS (32),
Qwen4 GSQ-RCO Q2_K_XL (24) and IQ3_XXS (18).

So the decoders in the tile come in this order (the int8 rows serve every type until its decoder is there):

1. IQ4_XS, Q4_K (there), Q5_K, Q6_K: Qwen4's IQ4_XS and Q4 - Q6 files;
2. IQ3_S, IQ3_XXS, IQ2_S: most of ISTA's files, the IQ3 files, Flash Next. Codebooks: a table, no curve;
3. NVFP4, IQ4_NL, MXFP4, Q4_0, Q5_0: 4 and 5 bits with a scale for 32 values or fewer. Inkling 2, NemoChonk, Nemotron,
   Gemma 4;
4. IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M: the smallest files, which fit a 12 GB card best;
5. Q2_0, Q3_K, Q2_K, Q8_0, Q5_1. BF16 experts (one layer of the Q8_K_XL files) keep today's route.

The tile's **shapes** are parameters too: with a gate or without (squared ReLU), gate and up apart or in one matrix, the
rows' widths, the experts' number, the tokens a tile holds.

## The GPU kinds

| Kind | Lanes | What decides the tile |
|---|---|---|
| B580, B60, B50, B70, 140V / 130V, B390 | 16 | threads and local memory of a core, asked from the driver |
| A770 and the other Alchemist cards | 8 | a tile of its own: the split form (DPASW) where two threads share inputs, its own registers and local memory |
| Arc 140T / 130T | 8 | from the A770's tile |
| iGPUs without XMX (245K, 125H) | - | only what needs no XMX, on DP4a (below) |

No fixed sizes in the code: the kind's entry and the driver's answer give them, and a plan that does not fit falls
back to today's kernels before anything is laid out anew.

### The iGPUs

**With XMX they share the cards' kernels,** by the lanes of their XMX: one source file, other parameters.

| iGPU | Shares with | Its own |
|---|---|---|
| Arc 140V / 130V, B390 | the B580 (16 lanes) | sizes from the driver: cores, threads, local memory |
| Arc 140T / 130T | the A770 (8 lanes) | the same, and the plain form: the split one (DPASW) is Alchemist's only |

- A form that wins on the B580 or the A770 becomes these iGPUs' default by architecture, once it compiles for them
  without spills and passes the bit or KL check. An owner's timing that shows it slower turns it off there.
- What was timed slower by owners stays off (docs/tuning.md), whatever the card gained.
- Nobody waits for an iGPU's owner before the cards' merge.

**All iGPUs, with XMX or not, share the computer's RAM.** So the turned records take the place of the file's, never a
second copy; there is no PCIe copy to save; and what saves memory traffic (halves between steps, fewer reads) counts
for more than on a card.

**Without XMX (Xe-LPG: the 245K, the 125H)** each part is a DP4a or float form, timed on the 245K:

1. A profile of Qwen4 UD-IQ4_XS, Fast, a 4K prompt (485 tok/s today): the share of each part.
2. What Xe-LPG has already is ticked off: one scale a row is on there in Fast and Precise.
3. The rest in the order of the profile. Candidates: records turned at load, IQ4_XS's values from a formula instead of a
   table, longer integer sums before the float step, the mixers' streams as halves with the norm folded in, the DeltaNet
   in blocks of 16 tokens, small launches merged.
4. H, the output head in two steps, needs no XMX: its 245K run is in the queue.
5. A form that wins on the 245K is the default on the 125H too, the same kind of GPU.

## The modes

Fast takes the fastest form whose KL stays within ~0.05. Balanced (KL <= 0.015, ~97 % the same top token) and Precise
(<= 0.015, >= 98 %) take the same tile with accuracy options: a second pass over the rounding error in the same launch,
a scale for 256 columns, the largest channel kept apart. A test with one part or group made exact at a time chooses
them. The user sees the table of forms before a mode changes. Each model has its own KL run: Qwen4's result does not
stand for another model.

## The old code goes

One shared design: a part is written once, for every model, weight type and GPU kind, and the planner chooses its
parameters. No model and no GPU gets a path of its own. The new form replaces the old one entirely, its kernels,
switches, tests and docs, when for every model, type and kind that used the old one:

1. the KL and the same top token are within the mode's limits, or the bits are equal;
2. it is not slower (timed on the box's three GPUs; iGPUs with XMX by architecture, unless an owner has timed it);
3. it needs no more GPU memory or RAM than the old one, or the user has agreed to the cost.

Until then the old form stays for what is left, and the merge names what that is, in QUEUE.md. Its removal is a commit
of its own right after the last case is covered, so that a fault is easy to trace.

## Order

Each step: bits or KL, A B B A, the launch budget, off by default first, then a default for each kind and model.

1. **Qwen4 on the B580:** E's bits against the fork's (s327), the table of accuracy parts, M (s328) with the block's
   output added in the same launch.
2. **E as shared code:** our style, both sources, shapes and sizes as parameters, chosen by the planner. Every weight
   type checked on synthetic matrices against the exact product. Then the merge, off by default.
3. **E on the other MoE models, B580:** Qwen3.6 35B first (gated like Qwen4), then Nemotron and NemoChonk (no gate,
   IQ4_NL / MXFP4), Inkling 2 and Gemma 4 26B (one matrix for gate and up, NVFP4 / Q4_0), Flash Next.
4. **E for Alchemist:** the 8-lane tile on Qwen4, then the same models; then the 140T / 130T.
5. **M merged for Qwen4 and Flash Next,** then for Alchemist; NemoChonk's streams.
6. **H, the output head in two steps:** no DPAS needed, so for every kind and every model; one-token generation gains.
7. **L and S:** the launches of a token, model by model; the state's updates in a list for the DeltaNet hybrids.
8. **The iGPUs:** those with XMX with each merge above, by architecture; Xe-LPG from its profile on, beside the steps
   above and behind the cards' generation work.
9. **D and A:** the dense products and the sparse attention, against our H8 and shared key lists; whichever is faster
   stays, for each kind.
   **Moved up (2027-01-01): the dense products come right after the sparse attention, before the one-token experts of
   the other weight types.** B580, Qwen4 IQ4_XS in Fast, the first 16 layers, 4K: with E and M on, 218.9 ms of GPU time
   against the fork's 149.6. The DeltaNet is 34 ms of that, the mixers 12, the attention and its scores 7, and of the
   last 16 ms the dense products are 11.6: q / k / v 4.4, their weights decoded 3.1, their inputs 2.0, the other
   products 2.1. The rest: the DeltaNet's gated norm 1.3, the n-gram block 1.4, the experts' sum 0.7, the head 0.7.
   These products run in every model. One profile of each.

Steps 4 and 6 do not wait for one another, and a step that waits for the box does not hold up the writing of the next.
Speeds are measured with every expert on the card (`--first-layers N`) for the kernels, and with the whole model for
what a user gets.
