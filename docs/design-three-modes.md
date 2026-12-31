# Design: the three modes for every model

Status: the user's choice, 2026-12-25 ("make available for all models, so all our KL check for additional methods
won't get thrown like now"). Nothing is built yet.

## 1. Why

Qwen4 and Flash Next have three modes (`ARC_FN_PRECISE`): 0 fast, 1 precise with an f16 KV cache, 2 precise with an int8
one. Every other model has one form, set when it was added. Some are far more exact than anyone needs and pay for it in
prompt speed; one was close to the limit. The user, 2026-12-25: 97 % of the same top token is enough where that makes a
model faster, then "maybe we make precise=0,1,2 for all models then".

What it can change is the prompt. One token's time is mostly reading the weights from GPU memory, and a mode does not
make them smaller.

## 2. What each mode means

The same promise on every model, measured against the f32 reference of the same file at 2,048 positions, prose and
code; the top token without the reference's near-ties (top-2 margin under 0.08):

| Mode | Option | The rule that picks its form | KL | Same top token |
|---|---|---|---|---|
| 0, Fast | `--mode fast` | the fastest form, with the highest KL of the three | about 0.05 | no floor; stated |
| 1, Precise | `--mode precise` | the fastest form inside its two limits | 0.015 | 98 % |
| 2, Balanced, the default | `--mode balanced`, or none | the fastest form inside its two limits; between forms about as fast, the better top token | 0.015 | looser: about 97 % |

The limits are Qwen4's and Flash Next's, for every model (the user, 2026-12-25). What Qwen4 UD-IQ4_XS reads in them, a
B580 and an A770, prose and code: mode 0 KL 0.021-0.028 and 94.8-95.5 %; mode 1 0.007-0.012 and 97.0-98.4 %; mode 2
0.012-0.015 and 96.1-97.0 %.

- **Mode 2's "about 97 %"**: Qwen4's own lowest, 96 %, is the least a model may read on one of the texts.
- **Qwen4's mode 1 of today misses 98 % on code** (97.1 and 97.0 %, and that was before its experts and dense products
  took the faster forms of 2026-12-24). The user, 2026-12-25: that form counts for mode 2, and mode 1 gets a stricter
  one. Until it exists, mode 1 stays as it is and says nothing it does not hold.
- **Both limits hold.** The top token says whether the first choice stayed; the KL also sees the others move, which
  sampling draws from.
- **A form that is not faster is not taken**, however much accuracy is left.
- **The KV cache is a format of its own in the table**, not "int8 or f16": four scales a row and the f16 window (Qwen4's
  default), one scale a row (the other Qwen models), rotated or not, f16 (Qwen4's mode 1, Nemotron-H, Qwen3 dense).
- **No mode costs a feature.** A cache in f16 cannot be saved or batched outside Qwen4 and Flash Next yet: no saved
  conversations, no kept system prompt, no parallel ones. So mode 1 keeps the model's int8 cache wherever that passes
  98 %, also with `--mode precise`, and says so at load. f16 there comes after its states can be saved and batched, over
  the path of `--attn-f32`, not a second one.
- Speech models keep their own limit (0.01) and have no modes; nor do the image and audio encoders.

## 3. What each model would run

"Measure" is a form that exists and has no number yet; "new" has to be written.

| Model | 2, the default | 0, fast | 1, precise (98 %) |
|---|---|---|---|
| Qwen4 | as today: int8 cache, the fastest inside the limits; today's mode 1 (f16 cache) is a slower candidate | as today | new: a stricter form, 98 % on both texts; first which part costs it |
| Flash Next | int8 cache, since 2026-12-27 (prose and code inside the limits, section 4); on Alchemist with Qwen4's forms since 2026-12-31 | as today | as today: f16 cache; on Alchemist likewise |
| Nanbeige | H8 wide with q and K rotated, on every GPU kind whose dense models have H8 | the same: without the rotation it is no faster | two passes, q and K rotated, no H8; a one-pass form in its place once a card reads 98 % with it on both texts |
| Qwen3.6 35B | since 2026-12-26 its larger dense products in H8 (KL 0.0108 / 0.0099, 97.6 / 97.4 %, code / prose, an A770); its experts on one scale a column gained no speed there | the same: no faster form yet | today's form until two passes are measured: it reads 97.2 / 97.3 %, short of 98 % |
| Qwen3.8 27B, Qwen3.5 9B / 4B | today's form (H8) until a faster one passes | new: 4-bit weights on one scale | today's form (KL 0.0005-0.0014 at 480 positions) |
| Nemotron-H | measure: both passes in one launch, one scale with the residual | one int8 pass, its speed to be measured | today's form |
| NemoChonk | one int8 pass, its fast mode of before (KL 0.0027 / 0.0029, 99.0 / 98.9 %) | the same | the same; the two passes by `ARC_FN_Q2=1` only |
| Inkling 2 | today's form (97.8-98.5 %) | new: the one-scale tile for its experts | today's form where it reads 98 %, else no H8 |
| Qwen3 dense (text) | measure: one int8 pass (72 tokens: KL 0.0064 prompt, 0.0093 decode; a 2K prompt 901 -> 1,376 tok/s) | the same | today's form (two passes) |
| Spark-X | measure: H8 on all, with q and K rotated (`ARC_KV_V8R=2`) and without | the fastest of the forms measured | measure: H8 on gate and up only (`ARC_H8_PARTS=2`), the head on one pass and on two (`ARC_HEAD_Q2=1`), no H8 |
| Glimmer, DeepSeek | today's form | after the ones above | today's form |

What is known of the rows:
- **One scale a column and a token** (`ARC_MOE_ONE`) runs in Qwen4 only. There, with its large dense products in two
  planes, a B580's 4K prompt went 1,650 -> 2,860 tok/s in the default mode. The kernels take any model's experts of 512
  rows; Inkling 2 and Flash Next's 768 rows are refused today.
- **Nemotron-H on a single int8 pass** reads KL 0.0405 and 92.2 % on 480 tokens of code: dropped then, mode 0's
  candidate now. For mode 2 its two passes have to get cheaper, not fewer. int8 attention
  alone gave 0.0056-0.0099 and 96.9-98.9 %, for 1-3 % more prompt speed.
- **4-bit weights on one scale** ran the expert tile 2.2-3.7x as fast on a B50, at KL 0.05 on Qwen4: for the fast mode
  at most, and only with rotated weights.

## 4. No measured form is thrown away

Until now a form that missed a model's one limit, or was not faster than its one default, was dropped with its KL check.
With three modes it has a place:

- KL under 0.015 and 98 %: mode 1's candidate, and mode 2's where nothing faster passes there.
- KL under 0.015 and about 97 %: mode 2's candidate.
- KL up to about 0.05: mode 0's candidate.
- Of a mode's candidates the fastest runs, per GPU kind. The others stay rows in the ledger, so that nobody measures
  them again.

The ledger is a table in this file, one row a form and model: the switches, the card, KL and the same top token on both
texts, the prompt's speed against the default, and the mode it went to. The first rows, Nanbeige Q6_K at 2,048
positions (the top token without near-ties; "sim": the CPU reference with that rounding, no card):

| Form | Prose | Code | Where | Mode |
|---|---|---|---|---|
| H8 wide, q and K not rotated (`ARC_KV_V8R=0`) | 0.0154, 96.0 % (sim) | 0.0209, 97.0 %; B580 0.0158, 97.0 % | A770 | none: no faster than the next row (below) |
| H8 wide, q and K rotated | 0.0114, 96.7 % | 0.0114, 97.8 % | A770 | **2**, and 0 |
| the same | 0.0107, 97.2 % | 0.0130, 97.3 % | B580 | **2**, and 0 |
| ... without the FFN's down product (`ARC_H8_PARTS=1`) | 0.0096, 96.8 % | 0.0083, 98.0 % | both, the same | none: prose misses 98 %, no better there than all in H8, and slower |
| ... on gate and up only (`ARC_H8_PARTS=2`) | 0.0067, 97.4 % | 0.0069, 98.1 % | both, the same | none alone: prose misses 98 % |
| ... on gate and up only, the head on two passes (`ARC_HEAD_Q2=1` too) | 0.0060, 98.3 % (sim) | 0.0068, 98.9 % (sim) | - | 1's candidate, once a card reads 98 % |
| ... with a scale per 256 values, weights and activations (the narrow tile, `ARC_H8_SB=1`) | 0.0112, 96.5 % (sim 0.0066, 97.5 %) | 0.0096, 98.4 % | A770 | none: the card does not give what was simulated |
| ... with exact weights | 0.0070, 97.5 % (sim) | - | - | none |
| ... with weights and activations in two planes | 0.0027, 99.1 % (sim) | - | - | 1's next candidate (`ARC_H8_W2=2`, Qwen4's only today) |
| ... with exact activations | 0.0085, 96.9 % (sim) | - | - | none: less gained than by the weights |
| No H8, q and K rotated (`ARC_H8=0 ARC_140T=0`) | 0.0059, 97.8 % (sim) | 0.0066, 98.3 % | both, the same | none: prose misses 98 % |
| No H8, q and K rotated, the head on two passes | 0.0048, 98.4 % (sim) | - | - | 1's candidate, slower than the ones with H8 |
| No H8, two passes, q and K not rotated (`ARC_NB_Q2=1`) | 480: 0.0091, 99.4 % | 0.0078, 98.7 % | both | **1** with q and K rotated, a form not read on its own yet |
| No H8, float attention (`ARC_NB_FLOAT=1`) | 480: 0.0067, 97.2 % | 0.0086, 97.9 % | A770 | none: f16 cache, misses 98 % |
| No H8, two passes and float attention | 480: 0.0002, 100 % | 0.0001, 100 % | both | none: f16 cache; the most exact |

Their prompts of 4,096 tokens, tok/s, the forms in turns there and back (2026-12-25), the second and third pass of each
run; q and K rotated but in the first row. Generation is the same in all of them, 50.4-51.3 tok/s on the A770 and
44.3-44.7 on the B580 (43.1 in one of the two runs without H8):

| Form | A770 | B580 | Mode |
|---|---|---|---|
| H8 wide, q and K not rotated | 4,340-4,382 | 3,948 | none: as fast as the next row, less exact |
| H8 wide | 4,351-4,378 | 3,941 | **2**, and 0 |
| ... without the FFN's down product | 2,953-2,964 | 3,058-3,062 | none |
| ... on gate and up only | 2,112-2,118 | 2,424-2,426 | none |
| No H8, one pass | 1,432-1,440 (a run of its own) | 1,822-1,834 | none |

Two passes have no speed of their own yet; they are slower than the last row. Measured cards: a B580 and an A770 only.
The other B-series cards, the Arc 140V, 140T and B390 take the same table unmeasured. A GPU whose dense models run
without H8 (the 125H's and the 245K's iGPUs) runs mode 2 as "No H8, q and K rotated" above.

Qwen4 UD-IQ4_XS at 2,048 positions; the speeds are 4K code prompts of 2026-12-24, tok/s:

| Form | Prose | Code | Where | Prompt | Mode |
|---|---|---|---|---|---|
| int8 cache, four scales a row (the default until 2026-12-27) | 0.0113, 97.0 % | 0.0154, 96.7 % | A770 | 1,296-1,301 | 2 without XMX |
| int8 cache, one scale, q and K rotated (`ARC_KV_V8R=2`) | 0.0116, 96.7 % | 0.0151, 97.5 % | A770 | - | none: V rotated too is as fast and closer |
| int8 cache, one scale, q, K and V rotated (`ARC_KV_V8R=3`) | 0.0108, 97.0 % | 0.0145, 97.2 % | A770 | 1,323-1,324 (the four scales 1,307) | 2, the default with XMX |
| four scales, the same day | 0.0113, 97.0 % | 0.0154, 96.7 % | A770 | 1,307 | 2 without XMX |
| int8 cache, one scale, q, K and V rotated | 0.0120, 96.9 % | 0.0150, 97.2 % | B580 | 3,062-3,072 | 2, the default with XMX |
| four scales, the same day | 0.0116, 97.2 % | 0.0148, 97.3 % | B580 | 2,906-2,917 | 2 without XMX |
| f16 cache (`ARC_FN_PRECISE=1`), accuracy of 2026-12-23 | 0.0066, 98.4 % | 0.0111, 97.0 % | A770 | 1,123-1,126 | 2's candidate; 1 until a stricter one |
| f16 cache, the same | 0.0069, 98.1 % | 0.0119, 97.1 % | B580 | 2,714-2,723 (the default 2,862-2,864) | the same |
| fast | 0.0215, 94.8 % | 0.0278, 95.2 % | A770 | - | 0 |
| fast, q and K rotated | 0.0228, 93.6 % | - | A770 | - | none: less exact, no faster there |

Three dense and MoE models in today's form at 480 and 2,048 positions, prose and code, on a B580 and an A770 (the
lowest and highest reading; the top token without near-ties):

| Model | KL | Same top token | Mode |
|---|---|---|---|
| Qwen3.8 27B GSQ IQ3_S | 0.0009-0.0013 | 99.4-100 % | 1 and 2 |
| Qwen3.5 9B UD-Q4_K_XL | 0.0017-0.0027 | 98.9-99.8 % | 1 and 2 |
| Qwen3.6 35B UD-IQ4_XS, prose | 0.0049-0.0077 | 97.1-98.2 % | 2 |
| ... code | 0.0074-0.0135 | 96.2-97.2 % | 2; code at 480 positions is its lowest |

The Arc 140T / 130T and the 80 Q4_K up projections of Qwen4 UD-IQ2_XXS's mixers (2026-12-26), which load there as Q8_0
since f32 rows lost that GPU (#127). Precise mode with the 140T's defaults, run on an A770. "Forced": against the f32
reference made to take that run's own expert choices, which leaves the values' error alone:

| The 80 matrices | Code, 2,048 | Code, 480 | Expert choices that differ, 480 | Forced, 480 |
|---|---|---|---|---|
| the file's exact steps (Q4S rows; what other cards load) | 0.00503, 98.2 % | 0.00438, 98.9 % | 36 of 19,200 | 0.00000, 100 % |
| Q8_0, the scale from a block's largest value (the 140T's form) | 0.00933, 97.7 % | 0.01356, 96.2 % | 1,150 | 0.00015, 100 % |
| Q8_0, the scale fitted to the block's steps | 0.00933, 97.2 % | 0.01301, 94.4 % | 766 | 0.00008, 100 % |

The fitted scales were dropped: the matrices' rounding error falls from 0.67 to 0.30 % (rms) and the plain KL stays. What
the rounding costs comes through the experts it changes, most of them close calls (the router's gap 0.003 at the median,
0.15 at most). They count under the 98 % rule like any other difference: the reader gets another text.

The defaults of the Arc 140V / 130V, on a B580 taken as a 140V, not a 140V (2026-12-26): Qwen4 UD-IQ4_XS, 512 positions
of the model's own answers to two long code prompts, token by token:

| Mode | Python answer | C++ answer |
|---|---|---|
| precise | 0.00032, 100 % | 0.00249, 99.4 % |
| balanced | 0.00071, 100 % | 0.00537, 97.8 % |
| fast | 0.00080, 99.8 % | 0.00982, 97.2 % |

Qwen3.6 35B UD-IQ4_XS at 2,048 positions on a 245K's iGPU (DP4a, 2026-12-26), the speeds a 4,096-token prompt's, tok/s:

| Form | Prose | Code | Prompt | Mode |
|---|---|---|---|---|
| its own (the default) | 0.00703, 97.3 % | 0.01349, 97.2 % | 571 / 587 | 2 |
| the experts with one scale a column (`ARC_MOE_ONE=1`) | 0.01038, 97.5 % | 0.01576, 96.5 % | 643 / 637 | 0's candidate: over the limit of 1 and 2 on code |

Switches tried on the 245K's iGPU with Qwen4 UD-IQ2_XXS in fast mode (2026-12-26), all off there. No gain seen:
`ARC_GEMV_ROWS=2` and `ARC_GV_SGNPOP` (on Qwen3.5 9B, disturbed runs), `ARC_ROPE_TAB`, `ARC_W8_FAST=3`,
`ARC_GDN_SPEC_FUSE`, `ARC_HC_DEC=2` / `3`, `ARC_HC_CNORM_ILP` (the prompt 366 -> 367 tok/s, generation 18.0-18.4 ->
19.0-19.1). Slower: `ARC_MT_STACK` (generation 27.2-27.5 -> 25.8-26.6 tok/s), `ARC_MOE_RL_GU_S=2` with
`ARC_MOE_RL_DN_S=2` (26.1-27.0 -> 10.6-15.1 tok/s). In balanced and precise, `ARC_MOE_Q2_DOWN=2` at 1,024 tokens (the
shorter chunks, which keep two-pass experts): no gain, the best passes 119.6 / 119.0 -> 118.8 / 118.9 and 116.2 / 109.4
-> 116.9 / 116.4 tok/s; its KL was not measured.

Flash Next GSQ-RCO IQ3_S, the real model on an A770 (lact-lab, #308, 2026.12.25.01): prose only, the 256 positions
3,328-3,583 against the f32 reference, KL and the same top token without near-ties, over the prompt and token by token.
The prompt speeds are 3,584 tokens on two A770s split by layers, tok/s, one pass a form (its second and third reading):

| Form | Prompt | Token by token | Prompt speed | Mode |
|---|---|---|---|---|
| f16 cache (`ARC_FN_PRECISE=1`) | 0.0030, 100 % | 0.0029, 100 % | 93.0-93.2 | 1 |
| ... with `ARC_FN_QWEN4=1` | 0.0028, 99.1 % | 0.0030, 99.6 % | 97.1-98.1 | 1 on Alchemist since 2026-12-31 |
| int8 cache (`ARC_FN_PRECISE=2`) | 0.0049, 98.7 % | 0.0047, 99.1 % | 98.0-98.2 | 2, the default |
| ... with `ARC_FN_QWEN4=1` | 0.0055, 98.7 % | 0.0059, 97.8 % | 101.5-101.8 | 2 on Alchemist since 2026-12-31 |
| fast (`ARC_FN_PRECISE=0`) | 0.0089, 97.0 % | 0.0074, 97.8 % | 109.9-110.1 | 0 |
| ... with `ARC_FN_QWEN4=1` | 0.0133, 96.5 % | 0.0104, 97.0 % | 112.4-113.3 | off: about 2 % faster for half again the KL |
| ... with `ARC_FN_QWEN4=1 ARC_H8_DENSE=0` | 0.0089, 97.0 % | 0.0074, 97.8 % | 110.1-110.9 | 0's candidate |

Its own code (lact-lab, #308, main 09e0a822): 512 tokens of Python it wrote after a 3,490-token prompt with three source
files, the answer's positions against the f32 reference. KL (the worst position) and the same top token without
near-ties, 501 of the 512:

| Form | Prompt | Token by token |
|---|---|---|
| f16 cache (`ARC_FN_PRECISE=1`) | 0.00036 (0.0209), 100 % | 0.00036 (0.0199), 100 % |
| int8 cache (`ARC_FN_PRECISE=2`) | 0.00049 (0.0109), 100 % | 0.00049 (0.0105), 100 % |
| f16 cache with `ARC_FN_QWEN4=1` (main c1502c02) | 0.00035 (0.0314), 99.8 % | 0.00036 (0.0315), 99.8 % |
| int8 cache with `ARC_FN_QWEN4=1` (main c1502c02) | 0.00064 (0.0263), 99.6 % | 0.00062 (0.0134), 99.6 % |

With `ARC_FN_QWEN4=1`, main c1502c02, two A770s split by layers, 3,584 tokens, off / on / on / off, the mean of the
second and third reading (the first table's speeds are of another build): precise 97.50 -> 98.65 tok/s, faster in both
pairs; balanced 97.73 -> 97.98, mixed, as the Windows memory budget moved during the series. The user, 2026-12-31: the
default in both modes, on Alchemist, the only kind timed.

So `ARC_H8_DENSE` stays off in Flash Next's fast mode: with it the worst position of the prompt reads 0.287 instead of
0.062, and without it every number is the plain fast mode's again.

Nemotron-H 30B IQ4_XS, 480 tokens of code: one int8 pass, attention in float: 0.0405, 92.2 %; mode 0's candidate.

NemoChonk. The prompt speeds are 4,096 tokens of real text on a Pro B60 (catduckgnaf, #283), tok/s, UD-IQ2_XXS:

| Form | File, positions | Prose | Code | Where | Prompt | Mode |
|---|---|---|---|---|---|---|
| one int8 pass, int8 cache | UD-IQ2_XXS, 2,304 | 0.0027, 99.0 % | 0.0029, 98.9 % | B580, A770 | 1,015 | 0, 1 and 2 |
| ... only the 256 after 2,048 (sparse attention) | the same | 0.0016-0.0018, 98.3-99.2 % | (both texts) | B580, A770 | - | the same |
| ... | UD-IQ2_XXS, 480 | 0.0031, **98.0 %** / 0.0030, 99.1 % | 0.0042, 98.9 % / 0.0046, 98.7 % | B580 / A770 | - | the same |
| ... | UD-Q4_K_XL, 2,048 | 0.0025, 98.9 % | 0.0022, 99.1 % | Pro B60 | - | the same |
| ... | UD-Q4_K_XL, 480 | 0.0030, 99.3 % | 0.0025, 99.4 % | Pro B60 | - | the same |
| ... token by token | UD-Q4_K_XL | 0.0029 | 0.0024 | Pro B60 | - | the same |
| two passes, f16 cache, exact router (`ARC_FN_Q2=1`) | UD-IQ2_XXS, 2,304 | 0.0002, 99.9 % | 0.0004, 99.9 % | B580, A770 | 337 | none: a third of the speed |

The 98.0 % is 446 of 455 positions, right at mode 1's floor: it passes, and the same text at 2,304 positions reads
99.0 %. A change that costs this model more is checked there first. Its opt-in switches, measured on the Pro B60 in the
two-pass form: `ARC_GDN_AHEAD=1` (337 -> 336 tok/s) and `ARC_XCPU=1` (32.5 -> 31.3 tok/s generation) are not faster and
stay off; `ARC_MTP_VOCAB=65536` is not settled (27.6 against 27.3 / 28.8 tok/s drafting).

## 5. How it is built

- **One table** beside the accuracy classes (`zero/gemm/accuracy.h`): model kind and mode -> the KV format, the passes,
  H8's parts, the experts' form. `fn_mode()` answers for every model, and the plans (`plan_dense`, `plan_experts`,
  `plan_attention`) read the table. No model checks in the route functions.
- **The names** (the user, 2026-12-25): `--mode fast` / `precise` / `balanced`, `ARC_FN_PRECISE=0 / 1 / 2`, in the
  launchers and the web UI too. The switches of before (`--fast`, `--precise-f16`, `--faster-precise`) are gone.
  Their texts lose "Qwen4 / Flash Next". No fourth mode.
- **Unset is mode 2 on every model** (Flash Next since 2026-12-27). A model
  whose form of today is the only one has it under both 1 and 2.
- **A mode that a model does not have yet** runs its nearest form and says so in one line at load.
- **The accuracy class stays the floor of modes 1 and 2** (`accuracy_of()`): the table chooses above it. Mode 0 may go
  below it only by a row of the table with its measured KL in the ledger, never by a switch left unset. `test_accuracy`
  tries every model and mode.
- **`--mode fast` holds for the whole process**: a model that gains a mode 0 takes it there. A CHANGELOG line each time.
- **A mode is part of the context key and of a saved conversation's layout**, as Qwen4's is: a conversation saved in
  another mode is read again, not misread. A tag is added only where a model runs another mode than its default, so no
  context measured before is worked out again.
- **Memory**: mode 1's f16 cache takes about twice the int8 one. The automatic context counts it, and the log names it.
- Each step is off by its switch, with logits bit for bit as before.

## 6. The order

1. References and today's numbers for Qwen3.6 35B, the 27B and the 9B at 2,048 positions, prose and code. The README's
   KL column is from 480.
2. The table with every model's form of today in it: no logits change, checked bit for bit.
3. Qwen3.6 35B's experts on one scale, on a B580 and an A770.
4. Nemotron-H's two passes in one launch (NemoChonk runs one pass since 2026-12-26).
5. Mode 1 for the one-pass models that miss 98 % today (H8's parts off, then the f16 cache).
6. The 27B's faster form for mode 0, if the kit shows one; the forms dropped before today (`docs/before-after.md`, "not
   merged" and "off") looked through once for ones a mode can use.
7. The options' texts, the launchers, the web UI, docs and the README's KL column with a mode for each number; the
   accuracy rules in `AGENTS.md` and `CONTRIBUTING.md`.

A step is merged when its KL and speed are measured on both cards, A B B A, and the launch budget holds.
