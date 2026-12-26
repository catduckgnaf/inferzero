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
  98 %, also with `--precise-f16`, and says so at load. f16 there comes after its states can be saved and batched, over
  the path of `--attn-f32`, not a second one.
- Speech models keep their own limit (0.01) and have no modes; nor do the image and audio encoders.

## 3. What each model would run

"Measure" is a form that exists and has no number yet; "new" has to be written.

| Model | 2, the default | 0, fast | 1, precise (98 %) |
|---|---|---|---|
| Qwen4 | as today: int8 cache, the fastest inside the limits; today's mode 1 (f16 cache) is a slower candidate | as today | new: a stricter form, 98 % on both texts; first which part costs it |
| Flash Next | mode 1 until the int8 cache's KL is measured on code too (prose passes, section 4) | as today | as today |
| Nanbeige | H8 wide with q and K rotated; the parts on H8 chosen by speed per card (being measured) | the same, all of it on H8 | H8 on gate and up only or no H8, q and K rotated; f16 cache if prose still misses 98 % |
| Qwen3.6 35B | measure: experts with one scale a column and a token, with or without the 4-bit residual | the same without the residual | today's form if it reads 98 %, else two passes |
| Qwen3.8 27B, Qwen3.5 9B / 4B | today's form (H8) until a faster one passes | new: 4-bit weights on one scale | today's form (KL 0.0005-0.0014 at 480 positions) |
| Nemotron-H | measure: both passes in one launch, one scale with the residual | one int8 pass, its speed to be measured | today's form |
| NemoChonk | one int8 pass, its fast mode of before (KL 0.0027 / 0.0029, 99.0 / 98.9 %) | the same | the same; the two passes by `ARC_FN_Q2=1` only |
| Inkling 2 | today's form (97.8-98.5 %) | new: the one-scale tile for its experts | today's form where it reads 98 %, else no H8 |
| Qwen3 dense (text) | measure: one int8 pass (72 tokens: KL 0.0064 prompt, 0.0093 decode; a 2K prompt 901 -> 1,376 tok/s) | the same | today's form (two passes) |
| Spark-X | with its merge, from its own measurements | the same | the same |
| Glimmer, Gemma 4, DeepSeek | today's form | after the ones above | today's form |

What is known of the rows:
- **One scale a column and a token** (`ARC_MOE_ONE`) runs in Qwen4 only. There, with its large dense products in two
  planes, a B580's 4K prompt went 1,650 -> 2,860 tok/s in the default mode. The kernels take any model's experts of 512
  rows; Inkling 2, Gemma 4 and Flash Next's 768 rows are refused today.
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
| H8 wide, q and K not rotated (the form of before) | 0.0154, 96.0 % (sim) | 0.0209, 97.0 % | A770 | 0 if faster than the next row |
| H8 wide, q and K rotated | 0.0114, 96.7 % | 0.0114, 97.8 % | A770 | speed being measured |
| ... without the FFN's down product | 0.0096, 96.8 % | 0.0083, 98.0 % | A770 | speed being measured |
| ... on gate and up only | 0.0067, 97.4 % | 0.0069, 98.1 % | A770 | speed being measured |
| ... with a scale per 256 values, weights and activations | 0.0066, 97.5 % (sim) | - | - | 2's candidate; on the wide tile not built |
| ... with exact weights | 0.0070, 97.5 % (sim) | - | - | none: a scale per 256 gives as much, cheaper |
| ... with weights and activations in two planes | 0.0027, 99.1 % (sim) | - | - | 1's candidate (`ARC_H8_W2=2`, Qwen4's only today) |
| ... with exact activations | 0.0085, 96.9 % (sim) | - | - | none: less gained than by the weights |
| No H8, q and K rotated | - | 0.0066, 98.3 % | A770 | 1's candidate (its prompts about a third as fast there) |

Qwen4 UD-IQ4_XS at 2,048 positions; the speeds are 4K code prompts of 2026-12-24, tok/s:

| Form | Prose | Code | Where | Prompt | Mode |
|---|---|---|---|---|---|
| int8 cache, four scales a row (the default) | 0.0113, 97.0 % | 0.0154, 96.7 % | A770 | 1,296-1,301 | 2 |
| int8 cache, one scale, q and K rotated (`ARC_KV_QK8R`, a branch) | 0.0116, 96.7 % | 0.0151, 97.5 % | A770 | being measured | 2's candidate |
| f16 cache (`ARC_FN_PRECISE=1`), accuracy of 2026-12-23 | 0.0066, 98.4 % | 0.0111, 97.0 % | A770 | 1,123-1,126 | 2's candidate; 1 until a stricter one |
| f16 cache, the same | 0.0069, 98.1 % | 0.0119, 97.1 % | B580 | 2,714-2,723 (the default 2,862-2,864) | the same |
| fast | 0.0215, 94.8 % | 0.0278, 95.2 % | A770 | - | 0 |
| fast, q and K rotated | 0.0228, 93.6 % | - | A770 | - | none: less exact, no faster there |

Flash Next GSQ-RCO IQ3_S, the real model on an A770 (lact-lab, #308, 2026.12.25.01): prose only, the 256 positions
3,328-3,583 against the f32 reference, KL and the same top token without near-ties, over the prompt and token by token.
The prompt speeds are 3,584 tokens on two A770s split by layers, tok/s, one pass a form (its second and third reading):

| Form | Prompt | Token by token | Prompt speed | Mode |
|---|---|---|---|---|
| f16 cache (`ARC_FN_PRECISE=1`, the default) | 0.0030, 100 % | 0.0029, 100 % | 93.0-93.2 | 1 |
| ... with `ARC_FN_QWEN4=1` | 0.0028, 99.1 % | 0.0030, 99.6 % | 97.1-98.1 | 1's candidate |
| int8 cache (`ARC_FN_PRECISE=2`) | 0.0049, 98.7 % | 0.0047, 99.1 % | 98.0-98.2 | 2, the default once code passes too |
| ... with `ARC_FN_QWEN4=1` | 0.0055, 98.7 % | 0.0059, 97.8 % | 101.5-101.8 | 2's candidate |
| fast (`ARC_FN_PRECISE=0`) | 0.0089, 97.0 % | 0.0074, 97.8 % | 109.9-110.1 | 0 |
| ... with `ARC_FN_QWEN4=1` | 0.0133, 96.5 % | 0.0104, 97.0 % | 112.4-113.3 | off: about 2 % faster for half again the KL |
| ... with `ARC_FN_QWEN4=1 ARC_H8_DENSE=0` | 0.0089, 97.0 % | 0.0074, 97.8 % | 110.1-110.9 | 0's candidate |

So `ARC_H8_DENSE` stays off for Flash Next: with it the worst position of the prompt reads 0.287 instead of 0.062, and
without it every number is the plain fast mode's again.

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
- **The names stay**: `--fast`, `--precise-f16`, `ARC_FN_PRECISE=0 / 1 / 2`, the launchers' and the web UI's choice.
  Their texts lose "Qwen4 / Flash Next". No fourth mode.
- **Unset is mode 2 on every model**, Flash Next excepted until its int8 cache is measured on code too. A model
  whose form of today is the only one has it under both 1 and 2.
- **A mode that a model does not have yet** runs its nearest form and says so in one line at load.
- **The accuracy class stays the floor of modes 1 and 2** (`accuracy_of()`): the table chooses above it. Mode 0 may go
  below it only by a row of the table with its measured KL in the ledger, never by a switch left unset. `test_accuracy`
  tries every model and mode.
- **`--fast` holds for the whole process**: a model that gains a mode 0 takes it there. A CHANGELOG line each time.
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
