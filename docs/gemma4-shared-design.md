# Gemma 4 on the shared design

**2026-12-26: the code this page describes is taken out of the engine, to be written anew on the shared layers
(QUEUE.md, "Gemma 4 from scratch").** The page stays for what it measured and learned.

What is left to move, and the open bugs. The project does this itself since 2026-12-24; most of what is done so far is
catduckgnaf's work (#274-#277, #285, #286). Tested on a B580 (16-lane XMX) and an A770 (8-lane).

**Done:** its layers on the shared attention and FFN calls (`layer_float_attn`, `layer_ffn`), small synthetic models of
every kind (`tools/make_tiny_gemma4`), the layer split with its drafter, rewinds below the sliding window.

**The KL bug, what catduckgnaf found (2026-12-23, #262, #279; f32 reference, Arc Pro B50):**
- **12B:** the model amplifies small errors that enter in layers 0-17. The f16 rounding of K there alone gives a KL of
  up to 0.041; from layer 18 on it costs at most 0.0001. His proposal costs no memory: f32 K in layers 0-17, f16 in
  18-29, 8-bit K and V from 30 on. Emulated: `USAGE.md` 0.0175 -> 0.0007, code 0.0114 -> 0.0021, prose 0.0001 ->
  0.0024. The real 8-bit rows are still to be written.
- **8-bit or 4-bit K / V on every layer do not hold:** 0.073-0.089 for the 8-bit forms, rotated ones included, 0.377
  for f32 K with 4-bit V.
- **31B:** no change needed so far: 0.00001 on `USAGE.md`, 0.00000 on code. Left: 2,048 tokens of prose, one token at
  a time.
- **26B-A4B:** still open. f32 K and V (#279) bring code at 480 tokens from 0.0134 to 0.0016, but leave prose at 0.0253
  and code at 2,048 tokens at 0.0272, and double the KV memory: not merged. The router has near-ties in every layer, so
  small errors send tokens to other experts; the int8 activations are the next suspect.

**A rule for every fix:** it must not cost KV memory (the user, 2026-12-23).

**What the move is.** Gemma 4 (E2B, E4B, 12B, 26B-A4B MoE, 31B; Google's QAT Q4_0 files and the others users run)
still has code of its own (`zero/engine_gemma.h`, `engine_load_gemma.h`, its own fusions), from before the shared layer.
It goes onto the shared design, as Muse Glimmer was built: **no Gemma-only path where shared code
exists, and what it needs that the shared layer lacks is added to the shared layer** (the sliding-window rings, the
RoPE skip and the logit softcap are already there from Glimmer: `engine_rings.h`, the attention plan
`zero/gemm/attn_plan.h`). When a part moves, its old Gemma code is deleted.

**Every feature, on every size** ([docs/design-model-parity.md](design-model-parity.md) has Gemma 4's row; the
"no"s become "yes"):
- **the products** on the shared GEMM layer (`zero/gemm/`): the planner's routes per GPU kind, DP4a and XMX; H8 in
  its float form where it passes KL (today `h8_float()` / `h8_auto_wanted()` leave Gemma out);
- **the attention** on the shared plan: global and sliding layers, its head sizes, scaling and softcap, the XMX
  prompt attention (`attnx_wanted()` excludes Gemma today), the decode split;
- **the 26B's experts** on the shared expert strategy (`strategies/expert.h`), its fused gate / up included; the
  expert cache, the RAM tier and `ARC_XCPU` (CPU experts), as for Qwen;
- **PLE** (E2B / E4B) on the shared f32 strategy (`strategies/f32.h`);
- **the tensor split** on 2, 3 and 4 GPUs, with its drafter (the layer split is done, #285);
- **slots** (batched decoding), snapshots, rewinds, saved conversations and prompt checkpoints over the rings, the
  server's prefix cache, bit for bit (`--slots-check`, `--snap-test`, `--ckpt-check`);
- **images and audio** on the shared encoder (`zero/encoder.h`) and on XMX where the card has it;
- **the server:** its chat format, thinking, tool calls; the 140T preset (`p140_wanted()` refuses Gemma today);
  `--ctx auto` and `--plan-for` on the shared memory plan;
- **every weight type** it ships in, checked on a small synthetic Gemma 4 (as `tools/make_tiny_glimmer` does for
  Glimmer) where no real file is at hand.

**Its open bugs, fixed in the move. The first one comes first, before any other part moves:**

0. **On XMX cards Gemma 4's KL goes past 0.015.** This is the main bug. What is known:
   - Gemma 4 is a "two int8 passes" model (`q2_init()`, `zero/engine.h`): one int8 rounding of its activations is too
     coarse. Measured on the 12B against f32, 480 tokens: two passes 0.00001, one pass 0.064, H8 0.155
     (docs/before-after.md, 2026-11-16). E2B / E4B run one pass on purpose (0.0010 measured).
   - The cause found since is above: small errors in the first layers, not one route.

   **Still wanted from the shared design:** the class check in the planner, so no default, preset or switch can give a
   two-pass model a one-pass route, with a test that tries.

   **Done when** every Gemma 4 size is <= 0.015 against f32 (two-pass models near today's DP4a 0.00001) on the B580,
   the A770 and catduckgnaf's B50, and the DP4a path is bit for bit unchanged.
1. With `--slots 2` or more a batched pass does not raise the slot's `written_hi`, so after long batched generations
   `rewind()` can take a position whose window the rings already overwrote (QUEUE.md, the Gemma 4 slots row). The
   shared rings set it (`att_wrote`); on the shared design it comes right by itself, and a test shows it.
2. The fused `add_norm_quant` differs from `add_rmsnorm` + `rmsnorm_quant` in the last bits (two A770s: err 0.00164 at
   5120 x 5120). On the shared layer the fused form must equal the unfused chain bit for bit, or be dropped.
3. Looping output from the 26B at 19.5K tokens on a 140T (#84): compared with llama.cpp on the same token ids; fixed
   if ours differs from it.
4. "Gemma forgets after tool calls" (users): the logits after a tool result with the restored ring snapshot against a
   fresh pass over the same text, bit for bit. A difference is a ring restore bug; none means it is the sliding
   window itself, and the docs say so.

**Checks:** KL against the f32 reference (`tools/ref_forward.cpp`) <= 0.015, token by token over hundreds of
positions, for each size; where a part moves without meaning to change anything, the logits before and after bit for
bit; the launch budget (`tests/test_launch_budget`) not over. Speed in turns, A B B A, on the B580 and the
A770; Gemma 4 should be no slower than today on any card where it runs today.

**Done when** Gemma 4's row in the parity table has no "no", the five bugs above are closed with their tests, and its
own code is gone.

