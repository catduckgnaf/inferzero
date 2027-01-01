# NemoChonk Nano 95B-A7B (Mistral 5 Nano Preview)

New in December 2026. Its text has run on a B580, a Pro B60 and four Pro B50s, its drafter and images on the Pro cards;
"Checked and not" below says what has not run yet. Its licence is Mistral's own: [models.md](models.md).

## The model

GGUF architecture `nemochonk`; the graph is llama.cpp's `src/models/nemochonk.cpp`. Width 3,072, 40 blocks, vocabulary
262,144. inferzero runs it on the shared layers; its own file, `zero/engine_nemochonk.h`, only describes it.

| Part | What it is | Where |
|---|---|---|
| Residual | three streams, read and written through small matrices | `zero/engine_streams.h`, `ops.cl` |
| 32 recurrent layers | a DeltaNet with three updates a token, 24 heads | `zero/engine_qwen.h` `layer_gdn` |
| 8 attention layers | 16 q heads on one kv head of 256, no positions; past 2,048 tokens its trained top 2,048 keys | `layer_attn` |
| 28 expert layers | 512 experts, 10 a token, in a 768-wide latent space, no gate matrix, a shared expert beside them | `zero/engine_moe.h` |
| Drafter | a file of its own (`mtp-*.gguf`), one layer, up to 3 drafts, a further one only from 0.9 on (`--mtp-min-p`) | `zero/engine_drafters.h` |
| Images | Pixtral's encoder (`mmproj-*.gguf`), one token per 28 x 28 pixels, a break after each row | `zero/vision_pixtral.h` |

## What runs

- **Weight types:** every type the engine reads, on every matrix. BF16 / F16 / F32 experts are kept as Q8_0.
- **Modes:** one form, one int8 pass with an int8 K/V cache: it passes the limits of all three modes
  ([design-three-modes.md](design-three-modes.md), section 4). `ARC_FN_Q2=1`: the two passes with an f16 cache of before
  2026-12-26, closer to f32 and a third of the prompt speed.
- **Memory:** the expert file, the RAM tier, the GPU's expert cache, CPU experts (`ARC_XCPU=1`, opt-in), `--ctx auto`. The
  image encoder loads at the first picture, and the room for it and its largest picture (about 4.1 GiB) is kept from the
  start on the card that runs it; `--mmproj -` frees that.
- **Several GPUs:** `--gpus N` divides the experts, `--split layer` the layers; the drafter and images on both.
- **Server:** slots, prompt checkpoints, saved chats, packages, tool calls held to their schemas,
  thinking levels low / high / max. It always reasons: thinking "off" is answered with `low`.

## Opt-in until measured

The Pro B60's speeds here are the two-pass form's.

| Switch | What it does |
|---|---|
| `ARC_XCPU=1` | the experts the card misses computed by the CPU. A Pro B60 with a Xeon E5-2697A v4: 32.5 -> 31.3 tok/s, stays off |
| `ARC_GDN_AHEAD=1` | the DeltaNet's small products made ahead on XMX, for prompt passes of 256 tokens and more. A Pro B60: no gain (337 -> 336 tok/s), stays off |
| `ARC_VIT_ATTN_XMX=1` | the image encoder's attention on XMX on 8-lane GPUs (Alchemist, the Arc 140T / 130T): slower there with Qwen's encoder, not timed with this one. On by default on 16 lanes: the B-series, the 140V / 130V, the B390 (a Pro B60, a 924 x 924 picture: 4,622 -> 821 ms with the products; `=0` off) |
| `ARC_MTP_VOCAB=65536` | drafts from the most common tokens only. A Pro B60: drafting 850 -> 456 ms, the whole not settled (27.6 -> 27.3 / 28.8 tok/s) |

## Checked and not

- **Measured, B580, UD-IQ2_XXS, 480 tokens of prose / code against f32:** KL 0.0031 / 0.0042 in one pass, 0.0003 / 0.0004
  in two.
- **Measured by catduckgnaf (#283), a Pro B60, UD-Q4_K_XL, one pass, prose / code:** 480 tokens 0.0030 / 0.0025, 2,048
  tokens 0.0025 / 0.0022, 98.9-99.4 % the same top token; token by token 0.0029 / 0.0024.
- **Checked on the CPU:** the new kernels' text, the encoder's and drafter's f32 references, the CPU experts' row sums in
  every type, the chat format.
- **The image encoder's products** are f16, the form the pictures were read with. They run on XMX by default
  on every GPU that has it (`ARC_VIT_XMX=0`: off). `ARC_VIT_Q2=1`: int8 in two passes, half the memory, its accuracy
  not measured.
- **Not run on the B580 and the A770 yet:** the drafter and images (a Pro B60 and four B50s: catduckgnaf, #283), saved
  chats, both on splits, the opt-in switches; one pass's speed, its KL token by token on UD-IQ2_XXS, a picture and a
  drafted answer in it.
- **Tests:** `tests/test_tiny_nemochonk.sh` (every type and form), `tests/test_split_features.sh` (drafts and pictures on
  splits), both on small random models from `tools/make_tiny_nemochonk`.
