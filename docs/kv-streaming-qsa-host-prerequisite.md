# QSA host-memory gather: prerequisite slices

This note scopes the first safe implementation stages of Step 3 in
[design-kv-streaming.md](design-kv-streaming.md). It does not implement a
host-backed cache, change attention, or claim a memory or speed improvement.

The target is Qwen4 35B-A3B fast mode, where QSA selects the blocks for
attention. The design's iGPU Step 2 is not a prerequisite for this discrete
path. In particular, the 7.2 GiB per GPU estimate is not a result of these
prerequisite stages and must not be claimed before the cache is actually
relocated and measured.

## Slices

1. **Host mirror allocation and lifetime.** Add a default-off switch in the
   existing `ARC_*` style. Allocate pinned host-USM storage matching the K,
   V, and scale buffer sizes for Qwen4 full-attention layers. Size from the
   actual allocated buffers and KV layout, and release through the engine's
   existing host-pointer ownership path. Add model-free sizing and lifetime
   tests. This stage does not change kernel arguments or read from the mirror;
   it reserves host RAM only and frees no KV VRAM.
2. **Mirror coherence and kernel argument validation.** Verify the actual
   QSA attention argument path accepts host-USM storage through the existing
   Level Zero/OpenCL interop. Keep the mirror coherent for prompt writes,
   decode and speculative writes, slot reuse, rewind, and restored sessions;
   otherwise use the GPU cache. Add tests for the host-USM range and fallback
   conditions. The copy operation's existing host-USM support alone does not
   prove that an attention kernel can consume the same allocation.
3. **QSA decode reads.** Once coherence and argument support are proven, pass
   the mirror only to the QSA decode attention route. Keep prompt attention
   and all non-Qwen4-QSA paths on the existing GPU buffers. Verify output
   equality with the switch off and on.
4. **Gather selected old blocks and reclaim GPU cache.** Replace the full
   GPU-resident old range with host-backed storage and gather QSA's selected
   blocks into bounded GPU staging while retaining the recent GPU range.
   This is the first stage that can free KV VRAM. Keep QSA's pooled indexer
   keys on the GPU, as required by the design.
5. **Enablement and card validation.** Enable the complete path only for
   Qwen4 fast mode, keep it opt-in, and report unsupported modes explicitly.
   On 4x Arc Pro B50, compare outputs, per-GPU KV VRAM and host RAM, and
   decode throughput at one and four slots with alternating A/B/B/A runs.
   Report any design estimate only after measuring it.

The dependency order is 1 → 2 → 3 → 4 → 5. Each stage should remain a
separate reviewable change and stay within the repository's contribution
line limit. The GPU checks are not performed by these documentation-only
prerequisites.

## Existing interfaces to validate

- `zrt::host_alloc` and `zrt::host_usm` are in `zero/clrt.h`.
- `Engine::copy_from_host_k` in `zero/engine_load.h` passes a validated host
  USM pointer to a copy kernel. This is not evidence that QSA attention's
  `cl_mem` arguments support direct host-USM reads.
- QSA attention arguments are set in `zero/engine_qwen.h`; the current path
  passes the GPU KV buffers.
- Engine-owned host allocations are tracked in `host_ptrs_` and released in
  `Engine::release_all` (`zero/engine_sessions.h`, `zero/engine.h`).
