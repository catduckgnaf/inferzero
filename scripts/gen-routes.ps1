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
foreach ($f in Get-ChildItem zero\kernels\*.cl) {
  foreach ($m in Select-String -Path $f.FullName -Pattern '^\s*__kernel\s+void\s+(\w+)' -Encoding UTF8) { Add-Row $f.Name $m.Matches[0].Groups[1].Value }
}
foreach ($f in Get-ChildItem zero -Recurse -Filter *.h) {
  foreach ($m in Select-String -Path $f.FullName -Pattern '__kernel\s+void\s+(\w+)' -Encoding UTF8) { Add-Row ($f.Name + " (inline)") $m.Matches[0].Groups[1].Value }
}
# destination rules: (file regex, kernel regex) -> turn | destination | checked by
$rules = @(
  @('^gemm\.cl$', '.', 'Phase 1 wraps; Phase 2 (27B pilot)', 'dense GEMM strategies (`tile_dp4a`, `tile_xmx16`), the W8 / H8 GEMM forms', 'golden (laptop: DP4a, H8 on the 4B / 9B), gemm_check; XMX: contributors'),
  @('^gemm_x8\.cl$', '.', 'Phase 2 (8-lane XMX: the 140T, Alchemist)', '`tile_xmx8` strategy', 'contributors (140T, A770), gemm_check'),
  @('^gemm_x16\.cl$', '.', 'Phase 2', '`tile_f16` (or deleted if it never beats int8); `act_half` its prologue', 'contributors (140T)'),
  @('^gemm_xw8?\.cl$', '.', 'Phase 2 (discrete / 140T)', '`wide_h8r` strategy', 'contributors (B-series, 140T, A770), xw_peak'),
  @('^h8\.cl$|^rot\.cl$', '.', 'Phase 2 (the 4B / 9B take H8 on the iGPU; the 27B does not)', 'the H8 rotation as the GEMM prologue (activations) and the weight loader (weights)', 'golden 4B / 9B, gemm_check'),
  @('^decode\.cl$', '^gemv', 'Phase 2', 'GEMV strategies (`gemv`, `gemv_v`, `gemv_mt`); file renamed (names table)', 'golden, gemm_check'),
  @('^decode\.cl$', '^(decode_w8|h8r_decode)', 'Phase 2 (dense), item 7 (experts)', 'the weight loaders (W8 / H8 forms)', 'golden, gemm_check'),
  @('^decode_moe\.cl$', '.', 'item 7 (Inkling 2 Mini and the 35B)', '`expert_small` and ExpertTiles strategies', 'golden 35B / Inkling, gemm_check experts'),
  @('^moe\.cl$', '^moe_(gateup|down)$', 'item 7', 'deleted once no supported model uses GSQ legacy (owner: the 35B 2-bit GSQ file)', 'golden with a GSQ file'),
  @('^moe\.cl$', '.', 'item 7', 'ExpertTiles prologue / epilogue: routing, scan, scatter, combine (every MoE model and the TP shards use them)', 'golden 35B / Inkling, test_route'),
  @('^ops\.cl$', '^wh_', 'Phase 3: encoders', 'stays Whisper''s; moves to the encoder''s file (names table)', 'contributor with Whisper'),
  @('^ops\.cl$', '^(gdn_|conv_state)', 'Phase 2', 'the DeltaNet chain (its own kernels, prologue / epilogue around them)', 'golden'),
  @('^ops\.cl$', '.', 'Phase 2', 'GEMM prologue / epilogue (norm, quantization, rotation)', 'golden, gemm_check fused forms'),
  @('^ops_gdn\.cl$|^gdn_x\.cl$', '.', 'Phase 2', 'the DeltaNet chain, stays its own kernel', 'golden; XMX forms: contributors'),
  @('^ops_attn\.cl$', '^mtp_concat', 'Phase 2 (drafters)', 'MTP drafter step, stays its own kernel', 'golden mtp'),
  @('^ops_attn\.cl$', '.', 'Phase 2', 'attention, stays its own kernel (prompt and decode forms)', 'golden at depth'),
  @('^attn_x\.cl$|^attn_fx\.cl$', '.', 'Phase 2 (discrete)', 'attention on XMX, stays its own kernel', 'contributors, golden at depth'),
  @('^ops_attn_g\.cl$', '^(rope_table|softcap_rows)$', 'Phase 2 (shared by every model)', 'a prologue / epilogue (RoPE table, the head''s softcap)', 'golden'),
  @('^ops_attn_g\.cl$', '.', 'Phase 3: Gemma 4 (and Spark-X re-checked then)', 'Gemma''s attention, stays its own kernel; norms and PLE as prologue / epilogue', 'contributor with Gemma 4, tiny Gemma 4 model'),
  @('^ops_vit\.cl$', '^vit_gemm_f16$', 'Phase 3: encoders', '`f16_encoder` strategy', 'contributor with vision models'),
  @('^ops_vit\.cl$', '.', 'Phase 3: encoders', 'stays the vision / audio tower''s own kernel (`vit_*`, Gemma 4 vision `g4v_*`, Gemma 4 audio `a4_*`)', 'contributor with vision / audio models'),
  @('^whisper\.cl$', '.', 'Phase 3: encoders', 'stays Whisper''s own kernel (its GEMM: `f16_encoder`)', 'contributor with Whisper'),
  @('^asr\.cl$', '.', 'Phase 3: encoders', 'stays Qwen3-ASR''s own kernel', 'contributor with Qwen3-ASR'),
  @('^ops_flashnext\.cl$', '^gemv_(bf16|f32)$', 'Phase 2 (the MoE routers of every model use them)', '`f32_small` strategy; file renamed (names table)', 'golden 35B / Inkling'),
  @('^ops_flashnext\.cl$', '.', 'Phase 3: Flash Next', 'its own kernels (`hc_*` mixers, QSA, PLE) or prologue / epilogue; `hc_down1` / `hc_up1` as `f32_small`', 'contributor with Flash Next, tiny Flash Next model'),
  @('^ops_dflash\.cl$', '.', 'Phase 2 (drafters)', 'the DFlash2 drafter''s own kernels; its products through the layer', 'golden dflash kind (to add)'),
  @('^ops_inkling\.cl$', '^dsp_', 'item 7 (Inkling)', 'the DSpark drafter''s own kernels; its products through the layer', 'golden dspark kind (to add)'),
  @('^ops_inkling\.cl$', '.', 'item 7 (Inkling)', 'Inkling''s chain: mixes, norms, convs as prologue / epilogue, attention and controller as their own kernels or GEMMs', 'golden Inkling'),
  @('^ops_ds41\.cl$', '.', 'Phase 3: DeepSeek-V4.1', 'its attention, compressor, indexer and Engram stay its own kernels; the mix as prologue', 'tiny DeepSeek model (make_tiny_deepseek41), contributor'),
  @('^tp\.cl$', '.', 'with each model''s split (3.15)', 'the device sum post-op (generation and prompt forms)', 'golden tp2 / tp3 / layer under ARC_TP_SIM; contributors with several GPUs'),
  @('^engine\.h \(inline\)$', '^probe$', '-', 'stays: the int8 peak probe (`Engine::int8_tops`, DP4a and XMX forms)', '-'),
  @('^engine\.h \(inline\)$', '.', '-', 'stays: the bandwidth probe', '-'),
  @('^engine_npu\.h \(inline\)$', '.', 'Phase 2 (the 27B''s `mtl-npu` setup)', 'the `npu` strategy''s helpers; follow the W8 layout if the loaders change it', 'laptop (Meteor Lake NPU), golden with the NPU on')
)
$sb = New-Object Text.StringBuilder
[void]$sb.Append("# Routes: every kernel and where it goes`n`nGenerated from the code by the Researcher on 2026-11-30, after the three checks of the migration plan (design`nsection 6.0a). One row per ``__kernel`` in ``zero/kernels/*.cl`` and per inline kernel in the engine. A family rule gives`neach kernel its turn, destination and check, and a new kernel without a row fails ``tests/test_route_table.ps1``. When a`nroute moves, its row's status column changes (old default, both, new default, old deleted), with the commit.`n`n")
$miss = 0; $n = 0
[void]$sb.Append("| File | Kernel | Turn | Destination | Checked by | Status |`n|---|---|---|---|---|---|`n")
foreach ($r in ($rows | Sort-Object { $_[0] }, { $_[1] })) {
  $hit = $null
  foreach ($u in $rules) { if ($r[0] -match $u[0] -and $r[1] -match $u[1]) { $hit = $u; break } }
  if ($hit) { [void]$sb.Append("| ``$($r[0])`` | ``$($r[1])`` | $($hit[2]) | $($hit[3]) | $($hit[4]) | old default |`n"); $n++ }
  else { [void]$sb.Append("| ``$($r[0])`` | ``$($r[1])`` | **none** | **none** | - | old default |`n"); $miss++ }
}
[IO.File]::WriteAllText($Out, $sb.ToString(), $utf8)
"rows: $n, without a rule: $miss, total kernels: $($rows.Count)"
