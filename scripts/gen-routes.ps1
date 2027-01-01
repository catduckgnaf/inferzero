# docs/routes.md from the code: every __kernel in zero/kernels/*.cl and the engine's inline kernels, each given its turn,
# destination and check by the family rules below (design-shared-gemm.md 6.0a). Run from the repository root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gen-routes.ps1
# A kernel no rule matches gets a row marked **none**: add a rule. Windows PowerShell 5.1 and PowerShell 7.
param([string]$Out = "docs\routes.md")
$ErrorActionPreference = "Stop"
$utf8 = New-Object Text.UTF8Encoding $false
# every kernel: zero/kernels/*.cl, plus the inline ones in the engine's headers (zero/**/*.h, as
# tests/test_route_table.ps1 reads them); a kernel defined more than once in a file (under #if) is one row
$rows = New-Object System.Collections.ArrayList
$seen = @{}
function Add-Row([string]$file, [string]$k) { if (-not $seen.ContainsKey("$file|$k")) { $seen["$file|$k"] = $true; [void]$rows.Add(@($file, $k)) } }
# (attributes may stand between __kernel and void, and void on the next line)
$kdef = '__kernel\s+(?:__attribute__\(\(.*?\)\)\s+)*void\s+(\w+)'
foreach ($f in Get-ChildItem zero\kernels\*.cl) {
  foreach ($m in [regex]::Matches([IO.File]::ReadAllText($f.FullName), ('(?m)^[ \t]*' + $kdef))) {
    Add-Row $f.Name $m.Groups[1].Value
  }
}
foreach ($f in Get-ChildItem zero -Recurse -Filter *.h) {
  foreach ($m in [regex]::Matches([IO.File]::ReadAllText($f.FullName), $kdef)) {
    Add-Row ($f.Name + " (inline)") $m.Groups[1].Value
  }
}
# destination rules: (file regex, kernel regex) -> turn | destination | checked by
$rules = @(
  @('^gemm\.cl$', '.', 'Phase 1 wraps; Phase 2 (27B pilot)', 'dense GEMM strategies (`tile_dp4a`, `tile_xmx16`), the W8 / H8 GEMM forms', 'golden (laptop: DP4a, H8 on the 4B / 9B), gemm_check; XMX: contributors'),
  @('^gemm_x8\.cl$', '.', 'Phase 2 (8-lane XMX: the 140T, Alchemist)', '`tile_xmx8` strategy', 'contributors (140T, A770), gemm_check'),
  @('^gemm_w8x\.cl$', '.', 'Phase 2 (8-lane XMX: Alchemist, the 140T)',
    '`tile_xmx8` strategy, the wide tile (`zero/gemm/strategies/w8_wide.h`, `ARC_GEMM_W8X`)',
    'its start check against `gemm` (DP4a)'),
  @('^gemm_x16\.cl$', '.', 'Phase 2', '`tile_f16` (or deleted if it never beats int8); `act_half` its prologue', 'contributors (140T)'),
  @('^gemm_xw8?\.cl$', '.', 'Phase 2 (discrete / 140T)', '`wide_h8r` strategy', 'contributors (B-series, 140T, A770), xw_peak'),
  @('^h8\.cl$|^rot\.cl$', '.', 'Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not)', 'the H8 rotation as the GEMM prologue (activations) and the weight loader (weights)', 'golden 4B / 9B, gemm_check'),
  @('^decode\.cl$', '^amax_probe$', 'Phase 2', 'stays: the start check of the head''s argmax (engine_compact.h amax_selfcheck); the argmax itself becomes the head GEMV''s epilogue', 'golden, runz --sample-check'),
  @('^decode\.cl$', '^gemv', 'Phase 2', 'GEMV strategies (`gemv`, `gemv_v`, `gemv_mt`); file renamed (names table)', 'golden, gemm_check'),
  @('^decode\.cl$', '^(decode_w8|h8r_decode)', 'Phase 2 (dense), item 7 (experts)', 'the weight loaders (W8 / H8 forms)', 'golden, gemm_check'),
  @('^decode_moe\.cl$', '.', 'item 7 (Inkling 2 Mini and the 35B)', '`expert_small` and ExpertTiles strategies', 'golden 35B / Inkling, gemm_check experts'),
  @('^hc_x\.cl$', '.', 'Phase 2 (the Qwen4 pilot, its blocks)',
    'the HC mixers'' up projection and gated mean in one launch, `zero/gemm/strategies/mixer.h`',
    'test_hc, golden Qwen4'),
  @('^moe_xw8\.cl$', '.', 'item 7 (8-lane XMX: the 140T, Alchemist)',
    'ExpertTiles strategy, the experts'' wide tile', 'contributors (A770, 140T)'),
  @('^moe_one\.cl$', '.', 'item 7',
    'ExpertTiles strategy, the experts with one scale a column and a token', 'KL against f32 (prompt), the B580'),
  @('^moe\.cl$', '^moe_(gateup|down)$', 'item 7', 'deleted once no supported model uses GSQ legacy (owner: the 35B 2-bit GSQ file)', 'golden with a GSQ file'),
  @('^moe\.cl$', '.', 'item 7', 'ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them)', 'golden 35B / Inkling, test_route'),
  @('^ops\.cl$', '^lg_', 'Phase 2', 'stays: a sampled token''s logits compacted on the GPU (`engine_compact.h`)',
    '`runz --sample-check`'),
  @('^ops\.cl$', '^wh_', 'Phase 3: encoders', 'stays Whisper''s; moves to the encoder''s file (names table)', 'contributor with Whisper'),
  @('^ops\.cl$', '^(gdn_|conv_state)', 'Phase 2', 'the DeltaNet chain (its own kernels, prologue / epilogue around them)', 'golden'),
  @('^ops\.cl$', '.', 'Phase 2', 'GEMM prologue / epilogue (norm, quantization, rotation)', 'golden, gemm_check fused forms'),
  @('^ops_gdn\.cl$|^gdn_x\.cl$', '.', 'Phase 2', 'the DeltaNet chain, stays its own kernel', 'golden; XMX forms: contributors'),
  @('^ops_attn\.cl$', '^mtp_concat', 'Phase 2 (drafters)', 'MTP drafter step, stays its own kernel', 'golden mtp'),
  @('^ops_attn\.cl$', '^rope_table_q$', 'Phase 2 (shared by every model)',
    'a prologue (the Qwen attention''s RoPE table)', 'golden'),
  @('^ops_attn\.cl$', '.', 'Phase 2', 'attention, stays its own kernel (prompt and decode forms)', 'golden at depth'),
  @('^attn_x\.cl$|^attn_fx(16|q)?\.cl$', '.', 'Phase 2 (discrete)',
    'attention on XMX, stays its own kernel', 'contributors, golden at depth'),
  @('^ops_attn_g\.cl$', '^(rope_table|softcap_rows)$', 'Phase 2 (shared by every model)', 'a prologue / epilogue (RoPE table, the head''s softcap)', 'golden'),
  @('^ops_attn_g\.cl$', '.', 'done (zero/gemm/strategies/attn_float.h)',
    'the shared float attention''s kernels (Glimmer, Qwen3 dense, Nemotron-H); norms as prologue / epilogue',
    'golden of those models'),
  @('^ops_vit\.cl$', '^vit_gemm_f16$', 'Phase 3: encoders', '`f16_encoder` strategy', 'contributor with vision models'),
  @('^ops_vit\.cl$', '.', 'Phase 3: encoders', 'stays the vision / audio tower''s own kernel (`vit_*`)',
    'contributor with vision / audio models'),
  @('^whisper\.cl$', '.', 'Phase 3: encoders', 'stays Whisper''s own kernel (its GEMM: `f16_encoder`)', 'contributor with Whisper'),
  @('^asr\.cl$', '.', 'Phase 3: encoders', 'stays Qwen3-ASR''s own kernel', 'contributor with Qwen3-ASR'),
  # (Qwen4-35B-A3B, Phase 2's pilot since 2026-12-04, has Flash Next's blocks: their turn is the pilot's,
  #  docs/design-qwen4.md section 2; Flash Next follows on the same parts)
  @('^ops_flashnext\.cl$', '^gemv_(bf16|f32)$', 'Phase 2 (the Qwen4 pilot; the MoE routers of every model use them)', '`f32_small` strategy; file renamed (names table)', 'golden Qwen4 / 35B / Inkling'),
  @('^ops_flashnext\.cl$', '^hc_gemm_f32$', 'Phase 2 (the Qwen4 pilot, its dense strategies)', 'the dense tile strategy on f32 / bf16 rows (the HC mixers'' prompt form, PLE''s key and value)', 'golden Qwen4; contributor with Flash Next'),
  @('^ops_flashnext\.cl$', '.', 'Phase 2 (the Qwen4 pilot, its blocks: design-qwen4.md section 2 items 5-6)', 'its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small`', 'golden Qwen4; contributor with Flash Next, tiny Flash Next model'),
  @('^ops_dflash\.cl$', '.', 'Phase 2 (drafters)', 'the DFlash2 drafter''s own kernels; its products through the layer', 'golden dflash kind (to add)'),
  @('^ops_inkling\.cl$', '^dsp_', 'item 7 (Inkling)', 'the DSpark drafter''s own kernels; its products through the layer', 'golden dspark kind (to add)'),
  @('^ops_inkling\.cl$', '^ink_ctrl_fused_t$', 'item 7 (Inkling)', 'opt-in (`ARC_INK_CTRL_TILE=1`): the controller''s gates for prompt chunks as a tiled product, the same values bit for bit; the default once a hash check shows it', 'golden Inkling with it on and off (bit for bit)'),
  @('^ops_inkling\.cl$', '^ink_attn_dec$', 'item 7 (Inkling)', 'opt-in (`ARC_INK_ATTN_DEC=1`): the decode attention, the keys in chunks over many work-groups; kept as the decode form or deleted with item 7', 'KL against f32 (generation, the old kernel and this one each against f32); golden Inkling with it off'),
  @('^ops_inkling\.cl$', '^ink_attn_pp$', 'item 7 (Inkling)', 'on by default on integrated GPUs (`ARC_INK_ATTN_PP=0` off, `=1` discrete cards too): the prompt attention one sub-group a row and query head; kept as the prompt form or deleted with item 7', 'KL against f32 (prompt chunks); golden Inkling with ARC_INK_ATTN_PP=0'),
  @('^ops_inkling\.cl$', '^ink_attn_dec$', 'item 7 (Inkling)', 'on by default on integrated GPUs (`ARC_INK_ATTN_DEC=0` off, `=1` discrete cards too): the decode attention, the keys in chunks over many work-groups; kept as the decode form or deleted with item 7', 'KL against f32 (generation, the old kernel and this one each against f32); golden Inkling with ARC_INK_ATTN_DEC=0'),
  @('^ops_inkling\.cl$', '.', 'item 7 (Inkling)', 'Inkling''s chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs', 'golden Inkling'),
  @('^ops_ds41\.cl$', '.', 'Phase 3: DeepSeek-V4.1', 'its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue', 'tiny DeepSeek model (make_tiny_deepseek41), contributor'),
  @('^tp\.cl$', '.', 'with each model''s split (3.15)', 'the device sum post-op (generation and prompt forms)', 'golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs'),
  @('^engine\.h \(inline\)$', '^probe$', '-', 'stays: the int8 peak probe (`Engine::int8_tops`, DP4a and XMX forms)', '-'),
  @('^engine\.h \(inline\)$', '.', '-', 'stays: the bandwidth probe', '-'),
  @('^engine_npu\.h \(inline\)$', '.', 'Phase 2 (the 27B''s `mtl-npu` setup)', 'the `npu` strategy''s helpers; follow the W8 layout if the loaders change it', 'laptop (Meteor Lake NPU), golden with the NPU on')
)
# the products computed off the GPU, which have no __kernel: the CPU and the NPU (the user, 2026-12-02: "add the CPU and
# NPU rows"). Each is a function in an engine header, "HEADER.h (CPU)" / "(NPU)", that tests/test_route_table.ps1 finds by
# name; a row whose function is gone is STALE. file label | function | turn | destination | checked by
$hostPaths = @(
  @('engine_hostcpu.h (CPU)', 'host_cpu_gemv', 'Phase 2', 'the `host_cpu` strategy: one token''s GEMV of a matrix kept in host memory, computed by the CPU (`ARC_HOST_CPU`, the discrete default)', 'golden with host weights (`ARC_HOST_WEIGHTS_GB`), gemm_check'),
  @('engine_xcpu.h (CPU)', 'xcpu_run', 'item 7', 'ExpertTiles'' `cpu_experts` strategy: the experts the GPU cache misses, computed by the CPU (`ARC_XCPU`)', 'golden 35B with `ARC_XCPU=1`, gemm_check experts'),
  @('engine_npu.h (NPU)', 'npu_rows', 'Phase 2 (the 27B''s `mtl-npu` setup)', 'the `npu` strategy: a dense product''s rows on the Meteor Lake NPU', 'laptop (Meteor Lake NPU), golden with the NPU on'),
  @('engine_npu.h (NPU)', 'npu_qkv_start', 'Phase 2 (the 27B''s `mtl-npu` setup)', 'the `npu` strategy for q / k / v, overlapped with the GPU', 'laptop (Meteor Lake NPU), golden with the NPU on'),
  @('whisper_npu.h (NPU)', 'WhisperNpuEncoder', 'Phase 3: encoders', 'stays Whisper''s encoder graphs on the NPU (`transcribez --device npu`)', 'laptop (Meteor Lake NPU), Whisper''s transcript against the GPU''s')
)
$sb = New-Object Text.StringBuilder
[void]$sb.Append("# Routes: every kernel and where it goes`n`nGenerated from the code by the Researcher on 2026-11-30, after the three checks of the migration plan (design`nsection 6.0a). One row per ``__kernel`` in ``zero/kernels/*.cl`` and per inline kernel in the engine, and one per product`ncomputed off the GPU (a CPU or NPU function, the file marked ``(CPU)`` / ``(NPU)``). A family rule gives each kernel its`nturn, destination and check, and a new kernel without a row fails ``tests/test_route_table.ps1``. When a route moves,`nits row's status column changes (old default, both, new default, old deleted), with the commit.`n`n")
$miss = 0; $n = 0
[void]$sb.Append("| File | Kernel | Turn | Destination | Checked by | Status |`n|---|---|---|---|---|---|`n")
# (sorted by ordinal comparison: Windows PowerShell 5.1 and PowerShell 7 order "_" and "." differently under the
#  culture's rules, so the table came out in another order from each)
$byKey = @{}
foreach ($r in $rows) { $byKey["$($r[0])`t$($r[1])"] = $r }
$keys = [string[]]@($byKey.Keys)
[Array]::Sort($keys, [StringComparer]::Ordinal)
foreach ($key in $keys) {
  $r = $byKey[$key]  # (indexed, not piped: a pipeline would unroll each row's two fields)
  $hit = $null
  foreach ($u in $rules) { if ($r[0] -match $u[0] -and $r[1] -match $u[1]) { $hit = $u; break } }
  if ($hit) { [void]$sb.Append("| ``$($r[0])`` | ``$($r[1])`` | $($hit[2]) | $($hit[3]) | $($hit[4]) | old default |`n"); $n++ }
  else { [void]$sb.Append("| ``$($r[0])`` | ``$($r[1])`` | **none** | **none** | - | old default |`n"); $miss++ }
}
$hKeys = [string[]]@($hostPaths | ForEach-Object { "$($_[0])`t$($_[1])" })
[Array]::Sort($hKeys, [StringComparer]::Ordinal)
$hBy = @{}
foreach ($h in $hostPaths) { $hBy["$($h[0])`t$($h[1])"] = $h }
foreach ($hk in $hKeys) {
  $h = $hBy[$hk]
  [void]$sb.Append("| ``$($h[0])`` | ``$($h[1])`` | $($h[2]) | $($h[3]) | $($h[4]) | old default |`n"); $n++
}
# (.NET takes a relative path from the process's folder, not from PowerShell's: run in a worktree it wrote elsewhere)
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
[IO.File]::WriteAllText($Out, $sb.ToString(), $utf8)
"rows: $n, without a rule: $miss, total kernels: $($rows.Count), CPU / NPU paths: $($hostPaths.Count)"
