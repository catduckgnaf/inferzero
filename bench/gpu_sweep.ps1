# gpu_sweep: every kernel and tile setting a user can change, measured on one GPU with a real model, for any Intel GPU
# (Arc iGPUs, A-series, B-series, Data Center GPU Max). bench/gpu_sweep.sh is the same for Linux; the two must stay the
# same (change both together). Paste the whole output into the GitHub issue.
#   .\bench\gpu_sweep.ps1 -Model <Qwen3.8 27B or another dense gguf> [-MoeModel <35B-A3B or Flash Next gguf>]
#        [-DFlash <DFlash2 drafter folder>] [-Device N] [-Quick] [-Phases GPXDTKM] [-Contexts 512,4096,32768,max] [-Fresh]
#        [-AttnContexts 4096,16384,32768] [-AttnPlans "plan;plan;..."] [-AttnAbba] [-AttnAll] [-AttnKit] [-AttnDec] [-MoeDec]
#        [-Grf [-GrfModels a.gguf,b.gguf]] [-WaitS 600]
# -Grf (alone: the phases below not run): the register-file sweep (ARC_GRF, zero/clrt.h). Per model (-Model, -MoeModel,
#   -GrfModels; Qwen4 / Flash Next in both modes, the precise default and ARC_FN_PRECISE=0) the logits at ARC_GRF=all=128
#   and all=256 against the defaults (a short prompt, --n 8), then at pp4096, pp16384 (-Quick: not run) and generation
#   (--bench-pp 512 --n 64) the defaults, all=128, all=256, all=256, all=128, the defaults, each with --prof / --prof-gen.
#   A table per phase: each kernel's ms at the three, and which of 128 / 256 wins it (both its runs faster than both of
#   the other's, by 2 % or more). The winners make a per-kernel ARC_GRF list (by the kernels' build names, runz's
#   grf-names lines; a kernel two phases want differently left out), then the defaults against that list, A B B A, at
#   each phase. 256 is the aim and 128 the bar to beat (docs/kernel-limits.md). Every run's output also goes to
#   grf-sweep-<GPU kind>-<date>.txt in the current folder: attach that file to your GPU's issue.
# It covers the prompt GEMM on DP4a and XMX (W8, H8, f16), the XMX tiles, the GEMVs, attention, DeltaNet, MoE and
# drafting; bench\f33_sweep.ps1 does the chunked DeltaNet's and XMX attention's KL / emulation checks.
# Phases (GPXDTKM by default, in this order; -Phases picks some; A only when asked: -Phases A, or GPAXDTKM):
#   G  generation (--bench-pp 128 --n 128, tg128): each setting alone from the defaults, every value from the smallest
#      to the largest;
#   P  the prompt (--bench-pp 4096): the same for the prompt's settings;
#   then for G / P / M:
#      H  each setting's best value: its logits against the defaults (a short prompt, --dump-logits, SHA-256):
#         "same", or "differs: needs a KL check" (every logits run with ARC_XCPU=0 but ARC_XCPU's own: with the CPU
#         taking the cache's misses, the logits follow the cache's state);
#      C  the best combination: only each setting's best value, added one at a time from the largest gain down, each
#         kept only when the run gets faster still; then the defaults against it at tg128 and each context's prompt;
#   A  the attention at depth (the Qwen models; -Model, then -MoeModel; Qwen4 / Flash Next in both modes, the precise
#      default and ARC_FN_PRECISE=0): each candidate ARC_ATTN_PLAN (zero/gemm/attn_plan.h) against the defaults at each
#      -AttnContexts prompt (default 4096,16384,32768; -Quick 4096,16384): one runz --bench-pp N --n 256 --prof run
#      (ARC_BENCH_RUNS=2: the first prompt pass timed, the second profiled for the attention kernels' ms, then 256
#      tokens generated at that depth, tg256), and the logits' hash: the same ids as --bench-pp through --tokens-file,
#      --n 8 --dump-logits (the prompt's last position and 8 tokens at that depth, where the decode split's keys act).
#      The candidates come from the model's own plan (ARC_GEMM_PLAN=1's attention lines: its route, q heads a kv head,
#      values): attn_q8's hs / tpw and attn_ps on DP4a GPUs, attn_fx's nt / nh / pf / pfd / grf / qre and the q8 / q8x
#      routes on 16-lane XMX, attn_fa's gq in the precise mode, the decode split's keys everywhere; -AttnAll the whole
#      grid, -AttnPlans "a;b;c" a list of your own (the plans separated by ";", each passed whole through the
#      environment). "same" logits: the candidate may win on speed alone; "differs": it needs a KL check before it can
#      become a default (attn_fx against attn_q8 changes the numbers by design). -AttnAbba: each candidate as defaults,
#      it, it, defaults (for noisy GPUs such as iGPUs). It prints the expected time once the defaults are measured;
#      ~30-60 minutes a model at the default contexts on a B-series card, hours on an iGPU at 32K;
#      -AttnKit (with -Phases A; the other phases not run): a short list per GPU kind instead (the kind from runz's
#      start line, its PCI id): B-series, Lunar Lake and Panther Lake attn_fx's pfd 2 / 3, qre=1, grf=128, pf=0,
#      nt=32,nh=1, nt=8,nh=4 (8 q heads a kv head) and q8x; Alchemist attn_q8's hs, tpw=8 and two attn_ps forms; Max
#      attn_fx's grf=256, pfd 2 / 3, qre=1, nt=32,nh=1; Qwen4's precise mode attn_fa's gq, its fast mode hs / tpw;
#      Meteor Lake and the 140T none. Each candidate's logits once at 4K, then 16K A B B A (the prompt, --n 16 --prof);
#      32K A B B A only for those whose both 16K pairs beat the drift. Per model the attention kernels' share of the
#      prompt at 16K / 32K, and ARC_GDN_CONV_EPI=1 / ARC_GDN_NORM_EPI=1 A B B A (tg128 after a 4K prompt) per DeltaNet model. A context
#      that does not fit (runz --must-fit) is skipped with a line. -Model alone: only the dense part; -MoeModel alone:
#      only the MoE part. It prints the expected time once the models are probed;
#      the kit's decode part, on Qwen4 / Flash Next's precise mode (attn_fa, one token a step): its work-group's z size
#      (fz 1-16) and, where the build has them, fcomb / fgate (the decode split's combine and the gate inside the
#      attention, as plan keys), each against the defaults: tg128 after a 512 and a 4K prompt, A B B A, with --prof-gen
#      (attention + attn_combine + attn_gate_quant's ms); 32K for those whose both 4K pairs beat the drift (-Quick:
#      none); each candidate's plan line (T 1 -> attn_fa) and its 4K logits. -AttnDec (with -Phases A): that part
#      alone, -MoeModel's precise mode only;
#      -MoeDec (with -Phases A; alone or with -AttnDec): the MoE layer's one-token part (docs/plan-b60-generation.md
#      step 2): the plan keys of ARC_MOE_PLAN (qin: the down kernel quantizing h itself, no moe_quant launch), each
#      flipped from the kind's default, on -MoeModel in both modes where it has two: tg128 after a 512 and a 4K prompt
#      (-Quick: 512 only), A B B A, with --prof-gen and ARC_LAUNCH_STATS=1 (the MoE kernels' ms, the launches a token);
#      each candidate's plan line (MoE plan: ...) and its 4K logits;
#   X  8-lane XMX GPUs (A-series, the Arc 140T): bin\xw_peak --all, every form of the prompt GEMM (~600 tiles, work-
#      groups, local memory stages, prefetches; each timed after an untimed launch, its spill beside the time, the best
#      checked bit for bit), then its best 3 per chunk size as the engine's switches in the model at each context,
#      each one's logits against the defaults;
#   D  drafting on a coding question (256 tokens): plain, the MTP block with 2-7 drafts, a DFlash2 drafter (-DFlash),
#      each one's text checked against plain;
#   T  the XMX tile per GEMM kind (the prompt's --prof per gemm_* kernel for each tile setting, two rounds in
#      alternating order): which tile each of the model's GEMMs wants;
#   K  where the time goes: --prof (the prompt) and --prof-gen (generation) by kernel, the defaults against the best
#      combination, the largest kernels first, with each kernel's change;
#   M  the MoE model's settings (with -MoeModel), generation and prompt, with its H / C / K.
# A value wins when it is 2 % faster than the defaults; the defaults are measured again after each sweep (drift).
# Prompt chunks stay at most 4096 tokens. -Device N: which GPU (ZE_AFFINITY_MASK). The progress (phase, step of steps,
# time so far and left) shows on the console while it runs. Expect ~1.5-2.5 hours for the 27B (-Quick: ~45 minutes),
# X 1-2 hours more with the long contexts.
# -Contexts: the prompt lengths of C and X, short to max (default 512,4096,32768,max; -Quick: 512,4096); "max" is the
# longest of 262144 / 131072 / 65536 that runs. Prompts over 4K run once (ARC_BENCH_RUNS=1). -XwArgs "...": more
# xw_peak --all options for X (bin\xw_peak --help: --family slm, --tm 32, --limit 40 for a quick look, --top 20).
# An interrupted sweep goes on where it stopped when run again with the same model, device and build: each finished
# run is saved in %USERPROFILE%\.inferzero\gpu-sweep (removed when the sweep ends). -Fresh: start again.
# -WaitS S: a GPU wait (ARC_GPU_WAIT_S) longer than S seconds, plus the run's prompt at 20 tok/s, ends that runz run
# as a hang, with the marker naming its last kernel (default 600; 0: no limit; an ARC_GPU_WAIT_S set before is kept).
# Without it a hung kernel waited 34 minutes until the GPU was lost (#125, an A770 at ARC_GRF=all=128, 2026-12-10).
param(
  [string]$Model = "",
  [string]$MoeModel = "",
  [string]$DFlash = "",
  [string]$Device = "",
  [string]$Phases = "GPXDTKM",
  [string[]]$Contexts = @(),  # (a list: -Contexts 512,4096 unquoted arrives as an array, quoted or through -File as one string; #5)
  [string[]]$AttnContexts = @(),
  [string]$AttnPlans = "",
  [switch]$AttnAbba,
  [switch]$AttnAll,
  [switch]$AttnKit,
  [switch]$AttnDec,
  [switch]$MoeDec,
  [switch]$Grf,
  [string[]]$GrfModels = @(),
  [string]$XwArgs = "",
  [switch]$Quick,
  [switch]$Fresh,
  [double]$WaitS = 600
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
if (-not (Test-Path $runz)) { throw "bin\runz.exe not found (run from the inferzero folder)" }
# (every runz run with a wait limit, -WaitS above, unless ARC_GPU_WAIT_S was set before: Wait-Limit, in Invoke-Runz)
$userWait = [bool]$env:ARC_GPU_WAIT_S
# the wait limit of a runz run with arguments $a: -WaitS plus its prompt at 20 tok/s (at least 4,096 tokens). A prompt
# is one wait to its end (the laptop's 27B: a 16K prompt one wait of 125 s), so a fixed limit would stop a long one.
function Wait-Limit([string[]]$a) {
  $tk = 4096
  for ($i = 0; $i + 1 -lt $a.Count; $i++) {
    if ($a[$i] -eq "--bench-pp") { $tk = [Math]::Max($tk, [int]$a[$i + 1]) }
    elseif ($a[$i] -eq "--tokens-file" -and $a[$i + 1] -match 'ids(\d+)\.txt$') { $tk = [Math]::Max($tk, [int]$Matches[1]) }
  }
  [string][int][Math]::Ceiling($WaitS + $tk / 20.0)
}
if ($AttnDec) { $AttnKit = [switch]$true }  # (-AttnDec: the kit's decode part alone)
if ($MoeDec) { $AttnKit = [switch]$true }  # (-MoeDec: the MoE layer's one-token part, alone or with -AttnDec)
$GrfModels = @(@($GrfModels) | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if (-not $Model -and -not (($AttnKit -or $Grf) -and $MoeModel) -and -not ($Grf -and $GrfModels.Count)) { throw "-Model is needed (-AttnKit takes -Model, -MoeModel or both; -Grf those and -GrfModels)" }
foreach ($g in $GrfModels) { if (-not (Test-Path $g)) { throw "-GrfModels: not found: $g" } }
if ($Model -and -not (Test-Path $Model)) { throw "model not found: $Model" }
if ($MoeModel -and -not (Test-Path $MoeModel)) { throw "not found: $MoeModel" }
if ($DFlash -and -not (Test-Path $DFlash -PathType Container)) { throw "not a folder: $DFlash" }
# (the paths made absolute: runz runs from the repository root, where it reads zerokernels, whatever the folder this
#  script was started from; the result files stay in that folder)
if ($Model) { $Model = (Resolve-Path -LiteralPath $Model).ProviderPath }
if ($MoeModel) { $MoeModel = (Resolve-Path -LiteralPath $MoeModel).ProviderPath }
if ($DFlash) { $DFlash = (Resolve-Path -LiteralPath $DFlash).ProviderPath }
$GrfModels = @($GrfModels | ForEach-Object { (Resolve-Path -LiteralPath $_).ProviderPath })
$inv = [Globalization.CultureInfo]::InvariantCulture
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("inferzero-gpu-sweep-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory $tmp -Force | Out-Null
$prompt = Join-Path $tmp "prompt.txt"
$readme = Get-Content -Encoding UTF8 (Join-Path $root "README.md") -Raw -ErrorAction SilentlyContinue
if (-not $readme) { $readme = "The quick brown fox. " * 200 }
[IO.File]::WriteAllText($prompt, $readme.Substring(0, [Math]::Min(9000, $readme.Length)), (New-Object Text.UTF8Encoding $false))
$question = Join-Path $tmp "question.txt"
[IO.File]::WriteAllText($question, "<|im_start|>user`nWrite a Python module with a class LRUCache (get, put, a capacity, O(1) operations using " +
  "a dict and a doubly linked list), docstrings, and unit tests with unittest.<|im_end|>`n<|im_start|>assistant`n<think>`n`n</think>`n`n",
  (New-Object Text.UTF8Encoding $false))
function Has([string]$p) { $Phases.ToUpper().Contains($p) }

# --- the settings: name|values|quick values, each list from the smallest value to the largest
$GEN = @(
  "ARC_GVROWS|1 2 4|1 2 4", "ARC_GEMV_GRF|128 256|128 256", "ARC_GEMV_MT_GRF|128 256|128 256", "ARC_GEMV_WAVE|0 1|0 1",
  "ARC_GEMV_DB|0 1|0 1", "ARC_GEMV_DEEP|2 4 8|2 4", "ARC_GEMV_PF|0 1|0 1", "ARC_GEMV_SMALL_WG|0 1|0 1", "ARC_GEMV_GU|0 1|0 1", "ARC_GV_IQ3S|0 1|0 1",
  "ARC_IQ3S_TILE|0 1|0 1", "ARC_WIDE_ROWS|0 1|0 1", "ARC_BATCH|0 8 16 32 64 128|0 32 128", "ARC_ATTN_DEC_GRF|128 256|128 256",
  "ARC_ATTN_DEC_SG|128 256 512 1024 2048|256 512 2048", "ARC_ATTN_DEC_SMAX|64 128 256 512 1024|128 256 1024",
  "ARC_ROPE_TAB|0 1|0 1")
$PP = @(
  "ARC_NO_XMX|0 1|0 1", "ARC_XMX_FORCE|0 1|0 1", "ARC_H8|0 1|0 1", "ARC_H8_MIN|256 1024 100000|256 100000", "ARC_140T|0 1|0 1",
  "ARC_140T_RES|0 1|0 1", "ARC_X16|0 1|0 1", "ARC_GEMM_TM|16 32|16 32", "ARC_GEMM_RG|1 2 4 8|2 4 8", "ARC_GEMM_WGY|2 4 8 16|4 8 16",
  "ARC_GEMM_CG|1 2 4|1 2 4", "ARC_GEMM_WPF|0 2 4 8|0 4", "ARC_GEMM_2D|0 1|0 1", "ARC_GEMM_2D_PF|0 1|0 1",
  "ARC_GEMM_XW_WGX|1 2 4 8|1 4 8", "ARC_GEMM_XW_LOCK|0 1|0 1", "ARC_GEMM_XW_2D|0 1 2|0 1", "ARC_GEMM_XW_PF|0 1 2 3|0 1 3",
  "ARC_GEMM_XW_PFD|1 2 4 8|1 2 4", "ARC_GEMM_XW_PFL|0 1 2|0 1 2", "ARC_GEMM_XW_GU|0 1|0 1", "ARC_GEMM_XW_NC_E|1 2|1 2", "ARC_GEMM_SPLIT|0 9 17 34 68|0 17 34",
  "ARC_GEMM_GRF|128 256|128 256", "ARC_H8_GRF|128 256|128 256", "ARC_H8_NORM|0 1|0 1", "ARC_H8_SWI|0 1|0 1", "ARC_H8_REUSE|0 1|0 1",
  "ARC_H8_FUSE|0 1|0 1", "ARC_ATTN_XMX|0 1|0 1", "ARC_ATTN_FX|0 1|0 1", "ARC_GDN_L1PF|0 1 2 4 8 16|0 2 8",
  "ARC_GDN_PF|0 2|0 2", "ARC_GDN_CHUNK|0 1 2 3|0 3", "ARC_W8_PARTIAL_GB|0 auto|0 auto", "--chunk|1024 2048 4096|2048 4096")
$MOE = @(
  "ARC_MOE_GRF|128 256|128 256", "ARC_MOE_CG|1 2 4 8|1 2 4", "ARC_MOE_WY|1 2 4 8|1 2 4", "ARC_MOE_GR_GU|1 2 4|1 2 4",
  "ARC_MOE_GR_DN|1 2 4 8|1 4 8", "ARC_MOE_TM|16 32|16 32", "ARC_MOE_RG_XMX|0 1|0 1",
  "ARC_MOE_X8|0 1|0 1", "ARC_MOE_XW8|0 1|0 1", "ARC_GEMM_W8X|0 1 16|0 1 16",
  "ARC_MOE_DPASW|0 1|0 1", "ARC_MOE_GEMM_PAD|0 1|0 1", "ARC_XALL|0 1|0 1",
  "ARC_XCPU|0 1|0 1")
$TILES8 = @("32x16 (default)|", "32x32|ARC_GEMM_XW_NC=2", "16x32|ARC_GEMM_XW_TM=16 ARC_GEMM_XW_NC=2", "32x16 WGX 4|ARC_GEMM_XW_WGX=4",
  "16x64|ARC_GEMM_XW_TM=16 ARC_GEMM_XW_NC=4", "64x16|ARC_GEMM_XW_TM=64", "32x16 WGX 1|ARC_GEMM_XW_WGX=1", "32x32 WGX 4|ARC_GEMM_XW_NC=2 ARC_GEMM_XW_WGX=4")
$TILES16 = @("32x64 (default)|", "32x32|ARC_GEMM_XW_NC=2", "32x96|ARC_GEMM_XW_NC=6", "32x128|ARC_GEMM_XW_NC=8",
  "16x128|ARC_GEMM_XW_TM=16 ARC_GEMM_XW_NC=8", "64x64|ARC_GEMM_XW_TM=64", "32x64 WGX 1|ARC_GEMM_XW_WGX=1", "32x64 WGX 2|ARC_GEMM_XW_WGX=2")
$vars = @("ARC_GEMM_XW_TM", "ARC_GEMM_XW_NC", "ARC_BENCH_RUNS", "ARC_GEMM_XW_BIG", "ARC_GEMM_XW_EPI2", "ARC_GEMM_XW_DB",
  "ARC_GEMM_XW_SLM_TILE", "ARC_GEMM_XW_SLM_WG", "ARC_GEMM_XW_SLM_CPS", "ARC_GEMM_XW_PTR", "ARC_GEMM_XW_WGX", "ARC_GEMM_XW_LOCK", "ARC_GEMM_XW_2D", "ARC_GEMM_XW_C_RND", "ARC_GEMM_XW_PF", "ARC_GEMM_XW_PFD", "ARC_GEMM_XW_PFL",
  "ARC_ATTN_PLAN", "ARC_GEMM_PLAN", "ARC_FN_PRECISE", "ARC_GDN_CONV_EPI", "ARC_GDN_NORM_EPI", "ARC_GRF", "ARC_MOE_PLAN", "ARC_LAUNCH_STATS") + @(($GEN + $PP + $MOE) | ForEach-Object { ($_ -split '\|')[0] } | Where-Object { $_ -like "ARC_*" })
if ($Device) { $env:ZE_AFFINITY_MASK = $Device }
function Vals([string]$item) { $p = $item -split '\|'; if ($Quick) { $p[2] -split ' ' } else { $p[1] -split ' ' } }
$Contexts = (@($Contexts) | Where-Object { $_ }) -join ','  # (either form, to one comma list)
if (-not $Contexts) { $Contexts = if ($Quick) { "512,4096" } else { "512,4096,32768,max" } }
$ctxList = @($Contexts -split ',' | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
foreach ($c in $ctxList) { if ($c -ne "max" -and -not ($c -match '^\d+$' -and [int]$c -ge 64)) { throw "-Contexts: numbers of at least 64 or max ($c)" } }
$AttnContexts = (@($AttnContexts) | Where-Object { $_ }) -join ','
if (-not $AttnContexts) { $AttnContexts = if ($Quick) { "4096,16384" } else { "4096,16384,32768" } }
$attnCtx = @($AttnContexts -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
foreach ($c in $attnCtx) { if (-not ($c -match '^\d+$' -and [int]$c -ge 512)) { throw "-AttnContexts: numbers of at least 512 ($c)" } }

# --- the saved runs (going on after an interruption): each finished run's output under a key of the model, its
# settings, its arguments and how many times that run came before, in a folder per model, device and build
$stamp = (Get-Item $runz).LastWriteTimeUtc.Ticks
$m0 = if ($Model) { $Model } elseif ($MoeModel) { $MoeModel } else { $GrfModels[0] }
$state = Join-Path $env:USERPROFILE (".inferzero\gpu-sweep\" + (("{0}{1}-d{2}-{3}" -f (Split-Path $m0 -Leaf), $(if ($Grf) { "-grf" } elseif ($AttnKit) { "-kit" } else { "" }), $Device, $stamp) -replace '[^A-Za-z0-9._-]', '_'))
if ($Fresh) { Remove-Item $state -Recurse -Force -ErrorAction SilentlyContinue }
New-Item -ItemType Directory $state -Force | Out-Null
$nSaved = @(Get-ChildItem $state -File -ErrorAction SilentlyContinue).Count
if ($nSaved) { Write-Host "going on: $nSaved finished runs saved in $state (-Fresh starts again)" -ForegroundColor Yellow }
$script:seen = @{}
$sha1 = [Security.Cryptography.SHA1]::Create()
function Saved-Path([string]$k, [string]$ext) {
  $script:seen[$k] = 1 + [int]$script:seen[$k]
  $h = $sha1.ComputeHash([Text.Encoding]::UTF8.GetBytes("$k#$($script:seen[$k])"))
  Join-Path $state ((([BitConverter]::ToString($h) -replace '-', '').Substring(0, 24)) + $ext)
}

# --- progress on the console (not in the results): the phase, its step of the steps planned, the time so far and left
$script:ph = @{ name = ""; step = 0; steps = 0; t0 = [DateTime]::Now }; $allT0 = [DateTime]::Now
function Start-Phase([string]$n, [int]$steps) { $script:ph = @{ name = $n; step = 0; steps = $steps; t0 = [DateTime]::Now } }
function Fmt-T([double]$s) { "{0}h{1:00}m" -f [int][Math]::Floor($s / 3600), [int][Math]::Floor(($s % 3600) / 60) }
function Show-Progress([string]$what) {
  $script:ph.step++
  $steps = [Math]::Max($script:ph.steps, $script:ph.step)
  $el = ([DateTime]::Now - $script:ph.t0).TotalSeconds
  $left = if ($script:ph.step -gt 1) { ", ~" + (Fmt-T ($el * ($steps - $script:ph.step + 1) / ($script:ph.step - 1))) + " left in it" } else { "" }
  $msg = "[{0} {1}/{2}] {3} | {4} in this phase{5}, {6} in all" -f $script:ph.name, $script:ph.step, $steps,
    $what.Substring(0, [Math]::Min(40, $what.Length)), (Fmt-T $el), $left, (Fmt-T ([DateTime]::Now - $allT0).TotalSeconds)
  Write-Progress -Activity "gpu_sweep" -Status $msg
  Write-Host $msg -ForegroundColor DarkGray
}

# --- one runz call: settings "NAME=value ..." (and --chunk=N), then runz's arguments; returns the output lines.
# The first time a model meets a set of settings (and drafting flags), an untimed warm-up run comes first (a 512-token
# prompt and 16 tokens with the same switches): a new setting builds new kernels, and a build inside a timed run would
# count against it. The kernels then come from the cache, so every timed run measures the kernels, not their build.
$warmed = @{}
function Invoke-Runz([string]$m, [string]$sset, [string[]]$a) {
  # (a saved run comes back as it was; a --dump-logits run is not saved, Hash-Of saves its hash)
  $sf = if ($a -notcontains "--dump-logits") { Saved-Path "$($script:ph.name)|$m|$sset|$($a -join ' ')" ".txt" } else { "" }
  if ($sf -and (Test-Path $sf)) {
    Show-Progress ("(saved) " + $(if ($sset) { $sset } else { "defaults" }) + " " + ($a[0..([Math]::Min(3, $a.Count - 1))] -join " "))
    return @(Get-Content $sf -Encoding UTF8)
  }
  foreach ($v in $vars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
  $extra = @(); $draft = @()
  for ($i = 0; $i -lt $a.Count; $i++) {  # (the drafting flags: their kernels are built only with them)
    if ($a[$i] -eq "--mtp") { $draft += "--mtp" }
    elseif ($a[$i] -in "--mtp-drafts", "--dflash", "--draft" -and $i + 1 -lt $a.Count) { $draft += @($a[$i], $a[$i + 1]); $i++ }
  }
  $eap = $ErrorActionPreference
  try {
    $ErrorActionPreference = "Continue"
    Push-Location -LiteralPath $root
    foreach ($kv in ($sset -split ' ' | Where-Object { $_ })) {
      if ($kv -like "--chunk=*") { $extra += @("--chunk", $kv.Substring(8)) } else { $p = $kv -split '=', 2; Set-Item "Env:$($p[0])" $p[1] }
    }
    # (a logits check with the missed experts on the GPU, unless the setting compared is ARC_XCPU itself: with ARC_XCPU
    #  on, the CPU computes the experts the GPU's cache misses, in other sums (KL-checked, not bit-identical), so the
    #  hash follows the cache's state. A Pro B50's Qwen4 (#124): 7 reruns of one setting, the first after other work
    #  hashed differently; with ARC_XCPU=0 all 7 the same. 2026-12-10)
    if ($a -contains "--dump-logits" -and $sset -notmatch '(^| )ARC_XCPU=') { Set-Item Env:ARC_XCPU "0" }
    if (-not $userWait -and $WaitS -gt 0) { $env:ARC_GPU_WAIT_S = Wait-Limit $a }  # (the warm-up's 512 tokens fit too)
    # (ARC_PLE_WARM=0 unless the caller or the setting swept sets it: the PLE table's warm-up after a load would share
    #  an iGPU's memory bandwidth with the timed run)
    $ple = -not $env:ARC_PLE_WARM
    if ($ple) { $env:ARC_PLE_WARM = "0" }
    $key = "$m|$sset|$($draft -join ' ')"
    if (-not $script:warmed.ContainsKey($key)) {
      $script:warmed[$key] = $true
      Write-Host ("[{0}] warm-up: {1} {2}" -f $script:ph.name, $(if ($sset) { $sset } else { "defaults" }), ($draft -join ' ')) -ForegroundColor DarkGray
      # (with drafting flags, the question itself: --bench-pp decodes plain, so MTP's verification kernels would
      #  first build inside a timed run; 2026-11-21)
      if ($draft.Count) { $null = & $runz $m --text-file $question --n 16 @draft @extra 2>&1 }
      else { $null = & $runz $m --bench-pp 512 --n 16 @draft @extra 2>&1 }
    }
    Show-Progress ($(if ($sset) { $sset } else { "defaults" }) + " " + ($a[0..([Math]::Min(3, $a.Count - 1))] -join " "))
    $out = @(& $runz $m @a @extra 2>&1 | ForEach-Object { "$_" })
    if ($sf -and $LASTEXITCODE -eq 0) { [IO.File]::WriteAllLines($sf, [string[]]$out, (New-Object Text.UTF8Encoding $false)) }
    return $out
  } finally {
    $ErrorActionPreference = $eap
    Pop-Location
    foreach ($v in $vars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
    if ($ple) { Remove-Item Env:ARC_PLE_WARM -ErrorAction SilentlyContinue }
  }
}
function Best-PP($o) {
  $r = @($o | ForEach-Object { if ($_ -match 'pp\d+ run \d+: [\d.]+ ms\s+->\s+([\d.]+) tokens/s') { [double]::Parse($Matches[1], $inv) } })
  if ($r.Count) { ($r | Measure-Object -Maximum).Maximum } else { 0 }
}
function TG($o) { $l = @($o | Where-Object { $_ -match 'tg\d+: [\d.]+ ms\s+->\s+([\d.]+) tokens/s' }); if ($l.Count -and $l[-1] -match '->\s+([\d.]+)') { [double]::Parse($Matches[1], $inv) } else { 0 } }
function Gen-TPS($o) { $l = @($o | Where-Object { $_ -match 'generation: \d+ tokens in [\d.]+ ms \(([\d.]+) t/s\)' }); if ($l.Count -and $l[-1] -match '\(([\d.]+) t/s\)') { [double]::Parse($Matches[1], $inv) } else { 0 } }
function Err-Of($o) { ($o | Where-Object { $_ -match 'error|cannot|failed|exception' } | Select-Object -First 1) }
function Pct([double]$a, [double]$b) { if ($b -gt 0) { [string]::Format($inv, "{0:+0.0;-0.0;+0.0} %", 100 * ($a / $b - 1)) } else { "" } }
function F([double]$x, [int]$d = 1) { $x.ToString("F$d", $inv) }
function Measure-It([string]$m, [string]$kind, [string]$sset) {
  if ($kind -eq "gen") { TG (Invoke-Runz $m $sset @("--bench-pp", "128", "--n", "128")) } else { Best-PP (Invoke-Runz $m $sset @("--bench-pp", "4096", "--n", "0")) }
}
function Hash-Of([string]$m, [string]$sset) {
  $hf = Saved-Path "hash|$($script:ph.name)|$m|$sset" ".hash"
  if (Test-Path $hf) { Show-Progress "(saved) the logits of $sset"; return (Get-Content -Encoding UTF8 $hf -Raw).Trim() }
  $f = Join-Path $tmp "l.bin"; Remove-Item $f -ErrorAction SilentlyContinue
  $null = Invoke-Runz $m $sset @("--text-file", $prompt, "--n", "8", "--dump-logits", $f)
  $h = if (Test-Path $f) { (Get-FileHash -Algorithm SHA256 $f).Hash.Substring(0, 16) } else { "failed" }
  if ($h -ne "failed") { [IO.File]::WriteAllText($hf, $h) }
  $h
}
# --- the prompt at each context (-Contexts): "max" the longest of 262144 / 131072 / 65536 that runs (found once);
# over 4K one run (ARC_BENCH_RUNS=1: a 262K prompt takes minutes)
$script:maxCtx = -1
function Ctx-Values([string]$m) {
  $r = @()
  foreach ($c in $ctxList) {
    if ($c -ne "max") { $r += [int]$c; continue }
    if ($script:maxCtx -lt 0) {
      $script:maxCtx = 0
      foreach ($t in 262144, 131072, 65536) {
        if ((Best-PP (Invoke-Runz $m "ARC_BENCH_RUNS=1" @("--bench-pp", "$t", "--n", "0"))) -gt 0) { $script:maxCtx = $t; break }
      }
      $script:maxNote = "(max context: {0})" -f $(if ($script:maxCtx) { $script:maxCtx } else { "none of 262144 / 131072 / 65536 runs here" })
    }
    if ($script:maxCtx) { $r += $script:maxCtx }
  }
  , @($r | Select-Object -Unique)
}
function PP-At([string]$m, [string]$sset, [int]$c) {
  $s = if ($c -gt 4096) { (($sset, "ARC_BENCH_RUNS=1") | Where-Object { $_ }) -join " " } else { $sset }
  Best-PP (Invoke-Runz $m $s @("--bench-pp", "$c", "--n", "0"))
}
function Prof-Rows($o) {
  $on = $false; $rows = [ordered]@{}
  foreach ($l in $o) {
    if ($l -match '^GPU time by kernel') { $on = $true; continue }
    if ($on -and $l -match '^\s+([A-Za-z0-9_]+)\s+([\d.]+) ms') { $rows[$Matches[1]] = [double]::Parse($Matches[2], $inv) }
  }
  $rows
}

# --- G / P / M: each setting alone; returns each setting's best winning value as @{ kv; gain }
function Sweep([string]$title, [string]$m, [string]$kind, [string[]]$list) {
  $unit = if ($kind -eq "gen") { "tok/s (tg128)" } else { "tok/s (pp4096)" }
  Write-Output ""; Write-Output "=== $title`: one setting at a time, $unit; the base is the defaults"
  $n = 0; foreach ($it in $list) { if ($kind -eq "gen" -and $it -like "--chunk*") { continue }; $n += @(Vals $it).Count }
  Start-Phase $title.Substring(0, 1) ($n + 2)
  $base = Measure-It $m $kind ""
  Write-Output ("{0,-28} {1,10}" -f "defaults", (F $base 2))
  $win = @()
  foreach ($it in $list) {
    $name = ($it -split '\|')[0]
    if ($kind -eq "gen" -and $name -eq "--chunk") { continue }
    $bestR = 0; $bestKv = ""
    foreach ($v in (Vals $it)) {
      $kv = if ($name -eq "--chunk") { "--chunk=$v" } else { "$name=$v" }
      $r = Measure-It $m $kind $kv
      $note = if ($r -le 0) { "failed" } elseif ($r -ge $base * 1.02) { "wins" } else { "" }
      if ($r -ge $base * 1.02 -and $r -gt $bestR) { $bestR = $r; $bestKv = $kv }
      Write-Output ("{0,-28} {1,10}  {2,-9} {3}" -f $kv, (F $r 2), (Pct $r $base), $note)
    }
    if ($bestKv) { $win += @{ kv = $bestKv; gain = $bestR / $base } }
  }
  $again = Measure-It $m $kind ""
  Write-Output ("{0,-28} {1,10}  {2,-9}" -f "defaults again (drift)", (F $again 2), (Pct $again $base))
  $script:sweepWin = $win  # (not returned: a caller that assigns the function would take its printed table too, below)
}
function Check-And-Combine([string]$m, [string]$kind, $win) {
  if (-not $win -or $win.Count -eq 0) { Write-Output "(no setting 2 % faster than the defaults)"; $script:comboBest = ""; return }
  Write-Output "--- H. each setting's best value: its logits against the defaults (a short prompt and 8 tokens)"
  Start-Phase "H" ($win.Count + 1)
  $ref = Hash-Of $m ""
  foreach ($w in $win) { $h = Hash-Of $m $w.kv; Write-Output ("{0,-28} {1}" -f $w.kv, $(if ($h -eq $ref) { "same" } else { "differs ($h): needs a KL check" })) }
  Write-Output "--- C. the best combination: each setting's best value, added from the largest gain down, kept when faster"
  Start-Phase "C" ($win.Count + 1 + 2 * (1 + $ctxList.Count))
  $cur = ""; $curR = Measure-It $m $kind ""
  Write-Output ("{0,-40} {1,10}" -f "defaults", (F $curR 2))
  foreach ($w in ($win | Sort-Object { $_.gain } -Descending)) {
    $try = (($cur, $w.kv) | Where-Object { $_ }) -join " "
    $r = Measure-It $m $kind $try
    if ($r -ge $curR * 1.01) { Write-Output ("{0,-40} {1,10}  {2,-9} kept" -f ("+ " + $w.kv), (F $r 2), (Pct $r $curR)); $cur = $try; $curR = $r }
    else { Write-Output ("{0,-40} {1,10}  {2,-9} left out" -f ("+ " + $w.kv), (F $r 2), (Pct $r $curR)) }
  }
  Write-Output ("the best combination: " + $(if ($cur) { $cur } else { "the defaults" }))
  $both = @(@{ l = "defaults"; s = "" }); if ($cur) { $both += @{ l = "best"; s = $cur } }
  $cv = Ctx-Values $m; if ($script:maxNote) { Write-Output $script:maxNote; $script:maxNote = "" }
  foreach ($b in $both) {
    $line = "{0,-9} tg128 {1,8}" -f $b.l, (F (TG (Invoke-Runz $m $b.s @("--bench-pp", "128", "--n", "128"))) 2)
    foreach ($c in $cv) { $line += "   pp{0} {1,9}" -f $c, (F (PP-At $m $b.s $c)) }
    Write-Output $line
  }
  $script:comboBest = $cur
}

# --- A: the attention at depth, ARC_ATTN_PLAN's candidates against the defaults (the Qwen models)
# The model's plan from a short run's ARC_GEMM_PLAN=1 attention lines: its q heads a kv head, the prompt chunk's route
# and values, the decode's values ("T 1 -> attn_dec"; Qwen4 / Flash Next's precise mode decodes through attn_fa)
# (-qsa: the sparse masks' form (Qwen4 fast's attn_q8 -DQSA) runs only once a row sees more keys than the indexer's
#  top-k (2,048), so its probe is a 4,096-token prompt and reads the "sparse masks" line; a 512-token probe saw only
#  the dense route, and the kit offered that route's values for the sparse layers (the owners' runs, 2026-12-06))
function Attn-Probe([string]$m, [string]$base, [bool]$qsa = $false) {
  $o = Invoke-Runz $m ((($base, "ARC_GEMM_PLAN=1") | Where-Object { $_ }) -join " ") @("--bench-pp", $(if ($qsa) { "4096" } else { "512" }), "--n", "4")
  $p = @{ hpg = 0; hd = 0; route = ""; vals = @{}; dec = @{}; gdn = [bool]($o | Where-Object { $_ -match '^gemm-plan: gdn_' })
          rate = (Best-PP $o); tg = (TG $o); load = 0.0 }  # (the kit's expected time: pp512 tok/s, tg4 tok/s, the load's ms)
  $ll = $o | Where-Object { $_ -match '^loaded: .*\| load (\d+) ms' } | Select-Object -First 1
  if ($ll -and $ll -match '\| load (\d+) ms') { $p.load = [double]$Matches[1] }
  foreach ($l in $o) {
    if ($l -notmatch 'gemm-layer plan: attention \| hpg (\d+) hd (\d+) \| T (\S+) -> (\S+)([^|]*)\| ([^|]*)') { continue }
    $p.hpg = [int]$Matches[1]; $p.hd = [int]$Matches[2]; $t = $Matches[3]; $route = $Matches[4]; $v = $Matches[6]
    $sparse = $Matches[5] -match 'sparse masks'
    if ($t -eq '>=256' -and $route -ne 'attn_dec' -and $sparse -eq $qsa) {
      $p.route = $route
      # (key value pairs, not "work-group 512"; a key may hold digits after its first letter: "k4 1" was never read,
      #  so the kit never offered k4, 2026-12-06)
      foreach ($mm in [regex]::Matches($v, '(?<![-a-z0-9])([a-z][a-z0-9]*) (-?\d+)')) { $p.vals[$mm.Groups[1].Value] = [int]$mm.Groups[2].Value }
    }
    if ($t -eq '1' -and $route -eq 'attn_dec' -and $l -match 'split sg (\d+) smax (\d+) grf (\d+) kw8 (\d+)') {
      $p.dec = @{ sg = [int]$Matches[1]; smax = [int]$Matches[2]; grf = [int]$Matches[3]; kw8 = [int]$Matches[4]; len = 256 }
      if ($l -match 'len (\d+)') { $p.dec.len = [int]$Matches[1] }
    }
  }
  $p
}
function Divs([int]$n) { @(1..$n | Where-Object { $n % $_ -eq 0 }) }
function Pow2([double]$n) { $i = [int]$n; $i -eq $n -and $i -gt 0 -and ($i -band ($i - 1)) -eq 0 }
# The candidates: the values the kernels take (as zero/gemm/attn_plan.h checks them), today's left out
function Attn-Cands($p, [bool]$qsa) {
  $c = [System.Collections.Generic.List[string]]::new()
  # (returned as its items: the caller collects them with @(); a list returned whole came back as one item)
  if ($AttnPlans) { foreach ($s in ($AttnPlans -split ';')) { if ($s.Trim()) { $c.Add(($s -replace ' ', '')) } }; return $c.ToArray() }
  $h = $p.hpg; $v = $p.vals
  if ($p.route -in 'attn_q8', 'attn_q8x') {
    foreach ($hs in (Divs $h)) { if ($hs -ne $v.hs -and (Pow2 ($h / $hs)) -and $h / $hs -le 32) { $c.Add("hs=$hs") } }
    $nsp = $h / $v.hs
    # (a work-group of at most 512: the 256-register file's limit, zero/gemm/attn_plan.h kAttnWg256)
    foreach ($t in 8, 16, 32, 64) { if ($t -ne $v.tpw -and (Pow2 (16 * $nsp * $t)) -and 16 * $nsp * $t -le 512) { $c.Add("tpw=$t") } }
  }
  # (attn_ps: 256-dim heads, not the sparse masks' path; a sub-group's rows PTT x PHG at most 8, a work-group of
  #  16 x head groups x TPW / PTT x PNS a power of two from 256 to 512; without -AttnAll only 512 and 4-8 rows)
  if (-not $qsa -and $p.hd -eq 256 -and $p.route -in 'attn_q8', 'attn_q8x', 'attn_fx') {
    foreach ($pns in 2, 4) { foreach ($phg in (Divs $h)) { foreach ($ptt in 1, 2, 4) { foreach ($ptpw in 8, 16, 32) {
      if ($ptpw % $ptt) { continue }
      $prh = $ptt * $phg; $lsz = 16 * ($h / $phg) * ($ptpw / $ptt) * $pns
      if ($prh -gt 8 -or -not (Pow2 $lsz) -or $lsz -lt 256 -or $lsz -gt 512) { continue }
      if (-not $AttnAll -and ($lsz -ne 512 -or $prh -lt 4)) { continue }
      $c.Add("ps,pns=$pns,phg=$phg,ptt=$ptt,ptpw=$ptpw")
    } } } }
  }
  if ($p.route -eq 'attn_fx') {
    foreach ($nh in (Divs $h)) {
      if ($nh -gt 8) { continue }
      foreach ($nt in 4, 8, 16, 32) {
        $n = $nt * $nh
        if ($n -gt 32 -or ($nt -eq $v.nt -and $nh -eq $v.nh) -or (-not $AttnAll -and $n -lt 16)) { continue }
        $c.Add("nt=$nt,nh=$nh")
      }
    }
    foreach ($d in 1..4) { if ($d -ne $v.pfd) { $c.Add("pfd=$d") } }
    $c.Add("pf=" + (1 - $v.pf)); $c.Add("grf=" + $(if ($v.grf -eq 128) { 256 } else { 128 })); $c.Add("qre=" + (1 - $v.qre))
    $c.Add("q8x"); $c.Add("q8")  # (the numbers change against attn_fx: a KL check before either could be a default)
  }
  if ($p.route -eq 'attn_fa') { foreach ($g in 1, 2, 4, 8) { if ($h % $g -eq 0 -and $g -ne $v.gq) { $c.Add("gq=$g") } } }
  if ($p.dec.Count) {
    $d = $p.dec
    foreach ($x in 128, 256, 512) { if ($x -ne $d.sg) { $c.Add("dsg=$x") } }
    foreach ($x in 64, 128, 512) { if ($x -ne $d.smax) { $c.Add("dsmax=$x") } }
    $c.Add("dgrf=" + $(if ($d.grf -eq 128) { 256 } else { 128 })); $c.Add("kw8=" + (1 - $d.kw8))
    $c.Add("ds=0"); $c.Add("ds=1")
    foreach ($x in 512, 1024) { if ($x -ne $d.len) { $c.Add("dslen=$x") } }
  }
  $c.ToArray()
}
# --bench-pp's prompt as ids (runz: 1000 + i * 7919 mod 50000), for the logits' run
$script:attnIds = @{}
function Attn-Ids([int]$n) {
  if (-not $script:attnIds.ContainsKey($n)) {
    $f = Join-Path $tmp "ids$n.txt"; $sb = New-Object Text.StringBuilder
    for ($i = 0; $i -lt $n; $i++) { if ($i) { [void]$sb.Append(',') }; [void]$sb.Append(1000 + ([long]$i * 7919) % 50000) }
    [IO.File]::WriteAllText($f, $sb.ToString(), (New-Object Text.UTF8Encoding $false)); $script:attnIds[$n] = $f
  }
  $script:attnIds[$n]
}
function Attn-Set([string]$base, [string]$x) { (($base, $(if ($x) { "ARC_ATTN_PLAN=$x" } else { "" }), "ARC_BENCH_RUNS=2") | Where-Object { $_ }) -join " " }
# one candidate at one context: the first prompt pass's tok/s, the profiled second pass's attention kernels (ms), tg256
function Attn-Run([string]$m, [string]$sset, [int]$c) {
  $o = Invoke-Runz $m $sset @("--bench-pp", "$c", "--n", "256", "--prof")
  $pp = 0.0; foreach ($l in $o) { if ($l -match "^pp$c run 0: [\d.]+ ms\s+->\s+([\d.]+) tokens/s") { $pp = [double]::Parse($Matches[1], $inv) } }
  # (the attention kernel's profile row is "attention" (every route launches it so), with attn_combine where a split
  #  merges; attn_prep / attn_gate_quant are the rows before it, not the attention: they were summed until 2026-12-05)
  $rows = Prof-Rows $o; $at = 0.0; foreach ($k in $rows.Keys) { if ($k -in "attention", "attn_combine") { $at += $rows[$k] } }
  $n = $o | Where-Object { $_ -match 'ARC_ATTN_PLAN=[^:]*: ' } | Select-Object -First 1
  @{ pp = $pp; attn = $at; tg = (TG $o); note = $(if ($n) { ($n -replace '^.*?ARC_ATTN_PLAN=[^:]*: ', '').Trim() } else { "" }) }
}
# the same prompt's last position and 8 tokens at that depth (--dump-logits), SHA-256
function Attn-Hash([string]$m, [string]$sset, [int]$c) {
  $hf = Saved-Path "ahash|$m|$sset|$c" ".hash"
  if (Test-Path $hf) { Show-Progress "(saved) the logits at $c"; return (Get-Content -Encoding UTF8 $hf -Raw).Trim() }
  $f = Join-Path $tmp "al.bin"; Remove-Item $f -ErrorAction SilentlyContinue
  $null = Invoke-Runz $m $sset @("--tokens-file", (Attn-Ids $c), "--n", "8", "--dump-logits", $f)
  $h = if (Test-Path $f) { (Get-FileHash -Algorithm SHA256 $f).Hash.Substring(0, 16) } else { "failed" }
  if ($h -ne "failed") { [IO.File]::WriteAllText($hf, $h) }
  $h
}
# --- the attention kit (-AttnKit, Phase 2 step D): a short list per GPU kind, measured where the attention's share is
# large. The GPU kind from runz's start line (its PCI id, the rules of zero/gemm/kind.h kind_of)
function Kind-Of($o) {
  $l = @($o | Where-Object { $_ -match 'OpenCL platform "' }) | Select-Object -First 1
  if (-not $l -or $l -notmatch 'PCI id 0x([0-9a-fA-F]+)') { return "unknown" }
  $id = [Convert]::ToInt32($Matches[1], 16)
  if ($id -ge 0x0BD0 -and $id -le 0x0BDB) { return "XeHPC" }
  if ($id -ge 0x4905 -and $id -le 0x4908) { return "XeLP" }
  if (($id -band 0xFF00) -eq 0x5600) { return "XeHPG" }
  if (($id -band 0xFF00) -eq 0xE200) { return "Xe2HPG" }
  if ($id -ge 0xB080 -and $id -le 0xB0BF) { return "Xe3LPG" }
  if (($id -band 0xFF00) -eq 0x6400) { return "Xe2LPG" }
  if ($id -eq 0x7D51 -or $id -eq 0x7DD1) { return "XeLPGPlus" }
  if (($id -band 0xFF00) -eq 0x7D00) { return "XeLPG" }
  if ($l -match 'integrated') { return "XeLP" }
  "unknown"
}
# The kind's candidates for the model's route (decode keys left out): XeLPG (Meteor Lake) none, its shares and the GDN
# epi only; XeLPGPlus (the 140T) k4 only. k4 (attn_q8 on DP4a with K's tile read as uint4, bit-identical) on every
# attn_q8 route with 4 q heads a sub-group or more, the QSA form included (Qwen4 fast's on the B-series)
function Kit-Cands([string]$kind, $p, [bool]$qsa) {
  $c = [System.Collections.Generic.List[string]]::new(); $h = $p.hpg; $v = $p.vals
  if ($kind -notin 'Xe2HPG', 'Xe2LPG', 'Xe3LPG', 'XeHPG', 'XeHPC', 'XeLPGPlus') { return $c.ToArray() }
  if ($p.route -eq 'attn_q8' -and $v.ContainsKey('k4') -and $v.hs -ge 4) { $c.Add("k4=" + (1 - $v.k4)) }
  if ($kind -eq 'XeLPGPlus') { return $c.ToArray() }
  if ($p.route -eq 'attn_fa') {
    # (gq dividing 8, the default left out: with DPAS default 4 -> 1, 2, 8; without, default 2 -> 1, 4)
    $gs = if ($v.gq -eq 4) { @(1, 2, 8) } elseif ($v.gq -eq 2) { @(1, 4) } else { @(@(1, 2, 4, 8) | Where-Object { $_ -ne $v.gq }) }
    foreach ($g in $gs) { if ($h % $g -eq 0) { $c.Add("gq=$g") } }
  } elseif ($p.route -eq 'attn_fx') {
    foreach ($d in 2, 3) { if ($d -ne $v.pfd) { $c.Add("pfd=$d") } }
    if ($v.qre -ne 1) { $c.Add("qre=1") }
    if ($kind -eq 'XeHPC') { if ($v.grf -ne 256) { $c.Add("grf=256") } }
    else { if ($v.grf -ne 128) { $c.Add("grf=128") }; if ($v.pf -ne 0) { $c.Add("pf=0") } }
    if (-not ($v.nt -eq 32 -and $v.nh -eq 1)) { $c.Add("nt=32,nh=1") }
    if ($kind -ne 'XeHPC' -and $h -eq 8 -and -not ($v.nt -eq 8 -and $v.nh -eq 4)) { $c.Add("nt=8,nh=4") }
    if ($kind -ne 'XeHPC') { $c.Add("q8x") }  # (other numbers by design: a KL check before it could be a default)
  } elseif ($p.route -in 'attn_q8', 'attn_q8x') {
    foreach ($hs in (Divs $h)) { if ($hs -ne $v.hs -and (Pow2 ($h / $hs)) -and $h / $hs -le 32) { $c.Add("hs=$hs") } }
    $nsp = $h / $v.hs
    $ts = if ($kind -eq 'XeHPG' -and -not $qsa) { @(8) } else { @(8, 16, 32) }
    foreach ($t in $ts) { if ($t -ne $v.tpw -and (Pow2 (16 * $nsp * $t)) -and 16 * $nsp * $t -le 512) { $c.Add("tpw=$t") } }
    if ($kind -eq 'XeHPG' -and -not $qsa -and $p.hd -eq 256) {
      # (the two attn_ps forms of 512 work-items with the most rows a sub-group)
      $ps = @(); foreach ($pns in 2, 4) { foreach ($phg in (Divs $h)) { foreach ($ptt in 1, 2, 4) { foreach ($ptpw in 8, 16, 32) {
        if ($ptpw % $ptt) { continue }
        $prh = $ptt * $phg; $lsz = 16 * ($h / $phg) * ($ptpw / $ptt) * $pns
        if ($prh -le 8 -and $lsz -eq 512) { $ps += [pscustomobject]@{ r = $prh; s = "ps,pns=$pns,phg=$phg,ptt=$ptt,ptpw=$ptpw" } }
      } } } }
      $n = 0; foreach ($r in 8..1) { foreach ($x in $ps) { if ($x.r -eq $r -and $n -lt 2) { $c.Add($x.s); $n++ } } }
    }
  }
  $c.ToArray()
}
# one run at one context, with --must-fit: the first prompt pass's tok/s, the profiled pass's attention and total (ms)
function Kit-Run([string]$m, [string]$sset, [int]$c) {
  $o = Invoke-Runz $m $sset @("--bench-pp", "$c", "--n", "16", "--prof", "--must-fit")
  $pp = 0.0; foreach ($l in $o) { if ($l -match "^pp$c run 0: [\d.]+ ms\s+->\s+([\d.]+) tokens/s") { $pp = [double]::Parse($Matches[1], $inv) } }
  $rows = Prof-Rows $o; $at = 0.0; $tot = 0.0
  foreach ($k in $rows.Keys) { $tot += $rows[$k]; if ($k -in "attention", "attn_combine") { $at += $rows[$k] } }
  $n = $o | Where-Object { $_ -match 'ARC_ATTN_PLAN=[^:]*: ' } | Select-Object -First 1
  @{ pp = $pp; attn = $at; total = $tot; nofit = [bool]($o | Where-Object { $_ -match 'inferzero: does not fit' }); fail = (Err-Of $o)
     note = $(if ($n) { ($n -replace '^.*?ARC_ATTN_PLAN=[^:]*: ', '').Trim() } else { "" }) }
}
# the 4K logits (the prompt's last position and 8 tokens, --dump-logits), SHA-256; with the plan's note
function Kit-Hash([string]$m, [string]$sset) {
  $hf = Saved-Path "khash|$m|$sset" ".hash"
  if (Test-Path $hf) { Show-Progress "(saved) the logits of $sset"; $s = (Get-Content -Encoding UTF8 $hf -Raw).Trim() -split '\|', 2; return @{ h = $s[0]; note = $s[1] } }
  $f = Join-Path $tmp "kl.bin"; Remove-Item $f -ErrorAction SilentlyContinue
  $o = Invoke-Runz $m $sset @("--tokens-file", (Attn-Ids 4096), "--n", "8", "--dump-logits", $f, "--must-fit")
  $n = $o | Where-Object { $_ -match 'ARC_ATTN_PLAN=[^:]*: |ARC_GDN_(CONV|NORM)_EPI: |ARC_MOE_PLAN=[^:]*: ' } | Select-Object -First 1
  $note = if ($n) { ($n -replace '^.*?(ARC_ATTN_PLAN=[^:]*|ARC_GDN_(CONV|NORM)_EPI|ARC_MOE_PLAN=[^:]*): ', '').Trim() } else { "" }
  # (a MoE key asked for that no layer took: zero/gemm/strategies/expert.h moe_plan_skip's line)
  $sk = @($o | Where-Object { $_ -match 'MoE plan: .*\(not on ' } | ForEach-Object { ($_ -replace '^.*MoE plan: ', '').Trim() })
  if ($sk.Count) { $note = (@($note) + $sk | Where-Object { $_ }) -join '; ' }
  $h = if ($o | Where-Object { $_ -match 'inferzero: does not fit' }) { "nofit" } elseif (Test-Path $f) { (Get-FileHash -Algorithm SHA256 $f).Hash.Substring(0, 16) } else { "failed" }
  if ($h -ne "failed") { [IO.File]::WriteAllText($hf, "$h|$note") }
  @{ h = $h; note = $note }
}
function Kit-Mean($runs, [string]$k) { $a = @($runs | Where-Object { $_ -and $_.pp -gt 0 } | ForEach-Object { $_[$k] }); if ($a.Count) { ($a | Measure-Object -Average).Average } else { 0 } }
function Kit-Share($runs) { $t = Kit-Mean $runs 'total'; if ($t -gt 0) { [string]::Format($inv, "{0:F1} % ({1:F0} of {2:F0} ms)", 100 * (Kit-Mean $runs 'attn') / $t, (Kit-Mean $runs 'attn'), $t) } else { "-" } }
# A B B A at one context: the defaults, the candidate twice, the defaults; "wins" when both pairs' gains beat the drift
function Kit-Abba([string]$m, [string]$sdef, [string]$s, [int]$c) {
  $a1 = Kit-Run $m $sdef $c; if ($a1.nofit) { return @{ nofit = $true } }
  $b1 = Kit-Run $m $s $c; $b2 = Kit-Run $m $s $c; $a2 = Kit-Run $m $sdef $c
  $ok = $a1.pp -gt 0 -and $a2.pp -gt 0 -and $b1.pp -gt 0 -and $b2.pp -gt 0
  $drift = if ($ok) { [Math]::Abs($a2.pp / $a1.pp - 1) } else { 0 }
  $bar = 1 + [Math]::Max($drift, 0.005)  # (at least 0.5 %: a quiet card's drift of 0.1 % let noise through)
  $win = $ok -and $b1.pp -gt $a1.pp * $bar -and $b2.pp -gt $a2.pp * $bar
  @{ a1 = $a1; b1 = $b1; b2 = $b2; a2 = $a2; ok = $ok; drift = $drift; win = $win; nofit = $false; note = $b1.note; fail = $(if ($ok) { "" } else { @($b1.fail, $b2.fail, $a1.fail, $a2.fail) | Where-Object { $_ } | Select-Object -First 1 }) }
}
function Kit-Line([string]$x, $r, [string]$lg) {
  if (-not $r.ok) { return ("{0,-34} failed: {1}" -f $x, $(if ($r.note) { $r.note } elseif ($r.fail) { $r.fail } else { "no timing" })) }
  $a = ($r.a1.pp + $r.a2.pp) / 2; $b = ($r.b1.pp + $r.b2.pp) / 2; $aa = ($r.a1.attn + $r.a2.attn) / 2; $ba = ($r.b1.attn + $r.b2.attn) / 2
  "{0,-34} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,9} {8,4}  {9}" -f $x, (F $r.a1.pp), (F $r.b1.pp), (F $r.b2.pp), (F $r.a2.pp), (Pct $b $a),
    ((F (100 * $r.drift)) + " %"), (Pct $ba $aa), $(if ($r.win) { "yes" } else { "no" }), $lg
}
function Kit-Head([int]$c) {
  Write-Output ("{0,-34} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,9} {8,4}  {9}" -f "plan (pp$c tok/s, first pass)", "A", "B", "B", "A", "B vs A", "drift", "attn ms", "wins", "logits at 4K")
}
# The kit's prep: each model (and mode) probed, its candidates, its defaults' 4K logits. For the expected time, from
# the probe's own lines: a run's start (the load + 3 s), a 4K prompt (4,096 / pp512's tok/s), tg128 (128 / tg4's)
function Kit-Prep([string]$m, [string]$base, [string]$label, [bool]$qsa, [string]$kind) {
  $p = Attn-Probe $m $base $qsa
  $e = @{ m = $m; base = $base; label = $label; qsa = $qsa; p = $p; cands = @(); h0 = $null; gdn = $false
          L = $p.load / 1000 + 3; t4 = $(if ($p.rate -gt 0) { 4096 / $p.rate } else { 60 }); g = $(if ($p.tg -gt 0) { 128 / $p.tg } else { 30 }) }
  if (-not $p.hpg -or -not $p.route) { return $e }
  $e.cands = @(Kit-Cands $kind $p $qsa)
  $e.h0 = Kit-Hash $m (Attn-Set $base "")
  $e
}
function Kit-Model($e, [string]$kind) {
  Write-Output ""; Write-Output ("=== A, the attention kit: {0}" -f $e.label)
  $p = $e.p
  if (-not $p.hpg -or -not $p.route) { Write-Output "skipped: no attention plan lines (the model does not read ARC_ATTN_PLAN, or the build is older)"; return }
  $vtxt = ($p.vals.Keys | Sort-Object | ForEach-Object { "$_ $($p.vals[$_])" }) -join ", "
  Write-Output ("the plan: {0} q heads a kv head, {1} dims; prompt chunks {2} ({3})" -f $p.hpg, $p.hd, $p.route, $vtxt)
  if ($e.h0.h -eq "nofit") { Write-Output "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return }
  $m = $e.m; $sdef = Attn-Set $e.base ""
  $cands = @($e.cands)
  Write-Output ("{0} candidates for {1}{2}" -f $cands.Count, $kind, $(if ($cands.Count) { ": " + ($cands -join '  ') } else { " (its shares only)" }))
  $hs = @{}; $live = @()
  foreach ($x in $cands) {
    $hs[$x] = Kit-Hash $m (Attn-Set $e.base $x)
    if ($hs[$x].note -match 'left out|not known') { Write-Output ("{0}: left out: {1}" -f $x, $hs[$x].note) } else { $live += $x }
  }
  $lgOf = { param($x) $h = $hs[$x].h; if ($h -eq $e.h0.h) { "same" } elseif ($h -in "failed", "nofit") { $h } else { "differs: needs a KL check" } }
  $go = @(); $defs = @{ 16384 = @(); 32768 = @() }; $fit16 = $true
  foreach ($c in 16384, 32768) {
    $list = if ($c -eq 16384) { $live } else { $go }
    Write-Output ""
    if (-not $fit16) { Write-Output ("{0} tokens skipped: 16384 does not fit this GPU" -f $c); continue }
    if ($list.Count) {
      Write-Output ("--- {0} tokens: A B B A, the prompt (--bench-pp {0} --n 16 --prof, ARC_BENCH_RUNS=2){1}" -f $c,
        $(if ($c -eq 16384) { "; a candidate goes on to 32K when both pairs beat the drift" } else { "" }))
      $nofit = $false
      foreach ($x in $list) {
        $r = Kit-Abba $m $sdef (Attn-Set $e.base $x) $c
        if ($r.nofit) { $nofit = $true; break }
        if (-not $defs[$c].Count) { Kit-Head $c }
        $defs[$c] += @($r.a1, $r.a2)
        Write-Output (Kit-Line $x $r (& $lgOf $x))
        if ($c -eq 16384 -and $r.win) { $go += $x }
      }
      if ($nofit) { Write-Output ("{0} tokens skipped: the context does not fit this GPU (runz --must-fit)" -f $c); if ($c -eq 16384) { $go = @(); $fit16 = $false }; continue }
      if ($c -eq 16384) { Write-Output ("to 32K: " + $(if ($go.Count) { $go -join '  ' } else { "none" })) }
    } else {
      # (no candidate here: an A A pair of the defaults for the share)
      Write-Output ("--- {0} tokens: the defaults twice (the attention's share)" -f $c)
      $a1 = Kit-Run $m $sdef $c
      if ($a1.nofit) { Write-Output ("{0} tokens skipped: the context does not fit this GPU (runz --must-fit)" -f $c); if ($c -eq 16384) { $fit16 = $false }; continue }
      $a2 = Kit-Run $m $sdef $c; $defs[$c] += @($a1, $a2)
      Write-Output ("defaults: pp{0} {1} / {2} tok/s" -f $c, (F $a1.pp), (F $a2.pp))
    }
  }
  Write-Output ""
  Write-Output ("share: {0}: the attention kernels at 16K {1}, at 32K {2} of the profiled prompt pass (the defaults' runs)" -f
    $e.label, (Kit-Share $defs[16384]), (Kit-Share $defs[32768]))
}
# ARC_GDN_CONV_EPI=1 / ARC_GDN_NORM_EPI=1 against the defaults: tg128 after a 4K prompt, A B B A, and the 4K logits
function Kit-Gdn($e, [string]$sw = "ARC_GDN_CONV_EPI") {
  $m = $e.m; $base = $e.base
  Write-Output ""; Write-Output ("=== A, the attention kit: {0}=1, {1}" -f $sw, $e.label)
  $sd = (($base, "ARC_BENCH_RUNS=1") | Where-Object { $_ }) -join " "; $se = "$sd $sw=1"
  $h = Kit-Hash $m $se; $h0 = $e.h0
  $lg = if ($h.h -eq $h0.h) { "same" } elseif ($h.h -in "failed", "nofit") { $h.h } else { "differs (it should be bit-identical: a bug to report)" }
  $a = { param($s) $o = Invoke-Runz $m $s @("--bench-pp", "4096", "--n", "128", "--must-fit"); if ($o | Where-Object { $_ -match 'inferzero: does not fit' }) { -1 } else { TG $o } }
  $a1 = & $a $sd
  if ($a1 -lt 0) { Write-Output "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return }
  $b1 = & $a $se; $b2 = & $a $se; $a2 = & $a $sd
  $drift = if ($a1 -gt 0) { [Math]::Abs($a2 / $a1 - 1) } else { 0 }
  $bar = 1 + [Math]::Max($drift, 0.005)
  $win = $a1 -gt 0 -and $a2 -gt 0 -and $b1 -gt $a1 * $bar -and $b2 -gt $a2 * $bar
  Write-Output ("{0,-34} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,4}  {8}" -f "tg128 after 4K (tok/s)", "A", "B", "B", "A", "B vs A", "drift", "wins", "logits at 4K")
  Write-Output ("{0,-34} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,4}  {8}" -f "$sw=1", (F $a1 2), (F $b1 2), (F $b2 2), (F $a2 2), (Pct (($b1 + $b2) / 2) (($a1 + $a2) / 2)),
    ((F (100 * $drift)) + " %"), $(if ($win) { "yes" } else { "no" }), $lg)
  if ($h.note) { Write-Output ("note: " + $h.note) }
}
# --- the kit's decode part (-AttnDec alone): the precise mode's attn_fa at one token a step. Candidates: fz (the
# work-group's z size: sub-groups over the (head group, split) pairs), and fcomb / fgate where the plan line has them
# (each flipped, then both); tg128 after 512 / 4K (A B B A, --prof-gen), 32K for 4K's winners
function Dec-Cands($p) {
  $c = [System.Collections.Generic.List[string]]::new(); $v = $p.vals
  if ($p.route -ne 'attn_fa' -or -not $v.ContainsKey('fz')) { return $c.ToArray() }
  foreach ($z in 1, 2, 4, 8, 16) { if ($z -ne $v.fz) { $c.Add("fz=$z") } }
  $fl = @('fcomb', 'fgate' | Where-Object { $v.ContainsKey($_) })
  foreach ($k in $fl) { $c.Add("$k=" + (1 - $v[$k])) }
  if ($fl.Count -eq 2) { $c.Add((@($fl | ForEach-Object { "$_=" + (1 - $v[$_]) }) -join ',')) }
  $c.ToArray()
}
# (ARC_GEMM_PLAN=1: the plan's lines, the decode's "T 1 -> attn_fa" one printed per candidate)
function Dec-Set([string]$base, [string]$x) { (($base, $(if ($x) { "ARC_ATTN_PLAN=$x" } else { "" }), "ARC_GEMM_PLAN=1") | Where-Object { $_ }) -join " " }
# tg128 after a c-token prompt, with --prof-gen: the attention kernels' ms over the profiled steps, the plan's text
function Dec-Run([string]$m, [string]$sset, [int]$c) {
  $o = Invoke-Runz $m $sset @("--bench-pp", "$c", "--n", "128", "--prof-gen", "--must-fit")
  $rows = Prof-Rows $o; $at = 0.0; $tot = 0.0
  foreach ($k in $rows.Keys) { $tot += $rows[$k]; if ($k -in "attention", "attn_combine", "attn_gate_quant") { $at += $rows[$k] } }
  $pt = ""; foreach ($l in $o) { if (-not $pt -and $l -match '\| T 1 -> attn_fa[^|]*\| ([^|]*)\|') { $pt = $Matches[1].Trim() } }
  $n = $o | Where-Object { $_ -match 'ARC_ATTN_PLAN=[^:]*: ' } | Select-Object -First 1
  @{ tg = (TG $o); attn = $at; total = $tot; plan = $pt; nofit = [bool]($o | Where-Object { $_ -match 'inferzero: does not fit' }); fail = (Err-Of $o)
     note = $(if ($n) { ($n -replace '^.*?ARC_ATTN_PLAN=[^:]*: ', '').Trim() } else { "" }) }
}
function Dec-Abba([string]$m, [string]$sdef, [string]$s, [int]$c) {
  $a1 = Dec-Run $m $sdef $c; if ($a1.nofit) { return @{ nofit = $true } }
  $b1 = Dec-Run $m $s $c; $b2 = Dec-Run $m $s $c; $a2 = Dec-Run $m $sdef $c
  $ok = $a1.tg -gt 0 -and $a2.tg -gt 0 -and $b1.tg -gt 0 -and $b2.tg -gt 0
  $drift = if ($ok) { [Math]::Abs($a2.tg / $a1.tg - 1) } else { 0 }
  $bar = 1 + [Math]::Max($drift, 0.005)
  $win = $ok -and $b1.tg -gt $a1.tg * $bar -and $b2.tg -gt $a2.tg * $bar
  @{ a1 = $a1; b1 = $b1; b2 = $b2; a2 = $a2; ok = $ok; drift = $drift; win = $win; nofit = $false; note = $b1.note; plan = $b1.plan
     fail = $(if ($ok) { "" } else { @($b1.fail, $b2.fail, $a1.fail, $a2.fail) | Where-Object { $_ } | Select-Object -First 1 }) }
}
function Dec-Model($e) {
  Write-Output ""; Write-Output ("=== A, the attention kit's decode part: {0}" -f $e.label)
  $p = $e.p
  if ($p.route -ne 'attn_fa') { Write-Output "skipped: not the precise mode's float attention (attn_fa)"; return }
  if (-not $p.vals.ContainsKey('fz')) { Write-Output "skipped: the plan line has no fz key (an older build)"; return }
  if ($e.h0.h -eq "nofit") { Write-Output "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return }
  $m = $e.m; $sdef = Dec-Set $e.base ""
  $cands = @(Dec-Cands $p)
  Write-Output ("{0} candidates: {1}" -f $cands.Count, ($cands -join '  '))
  $hs = @{}; $live = @()
  foreach ($x in $cands) {
    $hs[$x] = Kit-Hash $m (Attn-Set $e.base $x)
    if ($hs[$x].note -match 'left out|not known') { Write-Output ("{0}: left out: {1}" -f $x, $hs[$x].note) } else { $live += $x }
  }
  $lgOf = { param($x) $h = $hs[$x].h; if ($h -eq $e.h0.h) { "same" } elseif ($h -in "failed", "nofit") { $h } else { "differs: needs a KL check" } }
  $ctx = if ($Quick) { @(512, 4096) } else { @(512, 4096, 32768) }
  $go = @(); $shown = $false
  foreach ($c in $ctx) {
    $list = if ($c -eq 32768) { $go } else { $live }
    Write-Output ""
    if (-not $list.Count) { Write-Output ("--- tg128 after {0} tokens: {1}" -f $c, $(if ($c -eq 32768) { "no candidate beat the drift at 4K" } else { "no candidate" })); continue }
    Write-Output ("--- tg128 after {0} tokens: A B B A (--bench-pp {0} --n 128 --prof-gen){1}" -f $c,
      $(if ($c -eq 4096 -and $ctx -contains 32768) { "; a candidate goes on to 32K when both pairs beat the drift" } else { "" }))
    $hd = $false; $nofit = $false
    foreach ($x in $list) {
      $r = Dec-Abba $m $sdef (Dec-Set $e.base $x) $c
      if ($r.nofit) { $nofit = $true; break }
      if (-not $shown -and $r.a1.plan) { Write-Output ("the defaults' decode plan: " + $r.a1.plan); $shown = $true }
      if (-not $hd) {
        Write-Output ("{0,-34} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,9} {8,4}  {9}" -f "plan (tg128 tok/s)", "A", "B", "B", "A", "B vs A", "drift", "attn ms", "wins", "logits at 4K")
        $hd = $true
      }
      if (-not $r.ok) { Write-Output ("{0,-34} failed: {1}" -f $x, $(if ($r.note) { $r.note } elseif ($r.fail) { $r.fail } else { "no timing" })); continue }
      $a = ($r.a1.tg + $r.a2.tg) / 2; $b = ($r.b1.tg + $r.b2.tg) / 2; $aa = ($r.a1.attn + $r.a2.attn) / 2; $ba = ($r.b1.attn + $r.b2.attn) / 2
      Write-Output ("{0,-34} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,9} {8,4}  {9}" -f $x, (F $r.a1.tg 2), (F $r.b1.tg 2), (F $r.b2.tg 2), (F $r.a2.tg 2), (Pct $b $a),
        ((F (100 * $r.drift)) + " %"), (Pct $ba $aa), $(if ($r.win) { "yes" } else { "no" }), (& $lgOf $x))
      Write-Output ("{0,-34} its plan: {1}" -f "", $(if ($r.plan) { $r.plan } else { "(no plan line)" }))
      if ($c -eq 4096 -and $r.win) { $go += $x }
    }
    if ($nofit) { Write-Output ("{0} tokens skipped: the context does not fit this GPU (runz --must-fit)" -f $c); if ($c -eq 4096) { $go = @() }; continue }
    if ($c -eq 4096 -and $ctx -contains 32768) { Write-Output ("to 32K: " + $(if ($go.Count) { $go -join '  ' } else { "none" })) }
  }
}
# --- the MoE layer's one-token part (-MoeDec; docs/plan-b60-generation.md step 2): the keys of ARC_MOE_PLAN
# (zero/gemm/moe_plan.h), each flipped from the kind's default, then all flipped where there are several; tg128 after
# 512 / 4K (A B B A, --prof-gen, ARC_LAUNCH_STATS=1): tok/s, the MoE kernels' ms, the launches a token
function Mdec-Keys($o) {
  # ("MoE plan: qin 0 ...", ARC_GEMM_PLAN=1's line: the keys and their values, in their order)
  $v = [ordered]@{}
  foreach ($l in $o) {
    if ($l -match 'MoE plan: (.*)$' -and $l -notmatch '\(not on ') {
      $t = $Matches[1].Trim() -split '\s+'
      # (the one-token keys only, 0 / 1: the prompt's slab keys are not this sweep's)
      for ($i = 0; $i + 1 -lt $t.Count; $i += 2) {
        if ($t[$i + 1] -match '^[01]$' -and $t[$i] -notlike 'slab*') { $v[$t[$i]] = [int]$t[$i + 1] }
      }
      break
    }
  }
  $v
}
function Mdec-Cands($v) {
  $c = [System.Collections.Generic.List[string]]::new()
  foreach ($k in $v.Keys) { $c.Add("$k=" + (1 - $v[$k])) }
  if ($v.Count -gt 1) { $c.Add((@($v.Keys | ForEach-Object { "$_=" + (1 - $v[$_]) }) -join ',')) }
  $c.ToArray()
}
function Mdec-Set([string]$base, [string]$x) { (($base, $(if ($x) { "ARC_MOE_PLAN=$x" } else { "" }), "ARC_GEMM_PLAN=1", "ARC_LAUNCH_STATS=1") | Where-Object { $_ }) -join " " }
# (the MoE layer's kernels a token runs; the profile's rows by name)
$MdecKernels = @("moe_route", "moe_gateup", "moe_quant", "swiglu_quant", "gemm_down_sh", "moe_down", "moe_combine")
function Mdec-Run([string]$m, [string]$sset, [int]$c) {
  $o = Invoke-Runz $m $sset @("--bench-pp", "$c", "--n", "128", "--prof-gen", "--must-fit")
  $rows = Prof-Rows $o; $ms = 0.0
  foreach ($k in $rows.Keys) { if ($k -in $MdecKernels) { $ms += $rows[$k] } }
  $ln = 0.0; foreach ($l in $o) { if ($l -match 'launches: ([\d.]+) per token') { $ln = [double]::Parse($Matches[1], $inv) } }
  $pt = ($o | Where-Object { $_ -match 'MoE plan: ' } | ForEach-Object { ($_ -replace '^.*MoE plan: ', '').Trim() }) -join '; '
  $n = $o | Where-Object { $_ -match 'ARC_MOE_PLAN=[^:]*: ' } | Select-Object -First 1
  @{ tg = (TG $o); moe = $ms; launches = $ln; plan = $pt; nofit = [bool]($o | Where-Object { $_ -match 'inferzero: does not fit' }); fail = (Err-Of $o)
     note = $(if ($n) { ($n -replace '^.*?ARC_MOE_PLAN=[^:]*: ', '').Trim() } else { "" }); keys = (Mdec-Keys $o) }
}
function Mdec-Abba([string]$m, [string]$sdef, [string]$s, [int]$c) {
  $a1 = Mdec-Run $m $sdef $c; if ($a1.nofit) { return @{ nofit = $true } }
  $b1 = Mdec-Run $m $s $c; $b2 = Mdec-Run $m $s $c; $a2 = Mdec-Run $m $sdef $c
  $ok = $a1.tg -gt 0 -and $a2.tg -gt 0 -and $b1.tg -gt 0 -and $b2.tg -gt 0
  $drift = if ($ok) { [Math]::Abs($a2.tg / $a1.tg - 1) } else { 0 }
  $bar = 1 + [Math]::Max($drift, 0.005)
  $win = $ok -and $b1.tg -gt $a1.tg * $bar -and $b2.tg -gt $a2.tg * $bar
  @{ a1 = $a1; b1 = $b1; b2 = $b2; a2 = $a2; ok = $ok; drift = $drift; win = $win; nofit = $false; note = $b1.note; plan = $b1.plan
     fail = $(if ($ok) { "" } else { @($b1.fail, $b2.fail, $a1.fail, $a2.fail) | Where-Object { $_ } | Select-Object -First 1 }) }
}
function Mdec-Model($e) {
  Write-Output ""; Write-Output ("=== A, the MoE layer's one-token part: {0}" -f $e.label)
  if ($e.h0 -and $e.h0.h -eq "nofit") { Write-Output "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return }
  $m = $e.m; $sdef = Mdec-Set $e.base ""
  # (the kind's defaults from a short run's plan line)
  $pr = Invoke-Runz $m (Mdec-Set $e.base "") @("--bench-pp", "64", "--n", "4", "--must-fit")
  $v = Mdec-Keys $pr
  if (-not $v.Count) { Write-Output "skipped: no 'MoE plan' line (not a MoE model, or an older build)"; return }
  Write-Output ("the defaults' MoE plan: " + (($v.Keys | ForEach-Object { "$_ $($v[$_])" }) -join ' '))
  $cands = @(Mdec-Cands $v)
  Write-Output ("{0} candidates: {1}" -f $cands.Count, ($cands -join '  '))
  $h0 = Kit-Hash $m (Mdec-Set $e.base "")
  $hs = @{}; $live = @()
  foreach ($x in $cands) {
    $hs[$x] = Kit-Hash $m (Mdec-Set $e.base $x)
    if ($hs[$x].note -match 'left out|not known') { Write-Output ("{0}: left out: {1}" -f $x, $hs[$x].note) }
    else { if ($hs[$x].note) { Write-Output ("{0}: {1}" -f $x, $hs[$x].note) }; $live += $x }
  }
  $lgOf = { param($x) $h = $hs[$x].h; if ($h -eq $h0.h) { "same" } elseif ($h -in "failed", "nofit") { $h } else { "differs: needs a KL check" } }
  $ctx = if ($Quick) { @(512) } else { @(512, 4096) }
  foreach ($c in $ctx) {
    Write-Output ""
    if (-not $live.Count) { Write-Output ("--- tg128 after {0} tokens: no candidate" -f $c); continue }
    Write-Output ("--- tg128 after {0} tokens: A B B A (--bench-pp {0} --n 128 --prof-gen, ARC_LAUNCH_STATS=1)" -f $c)
    Write-Output ("{0,-26} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,9} {8,9} {9,4}  {10}" -f "plan (tg128 tok/s)", "A", "B", "B", "A", "B vs A", "drift", "MoE ms", "launches", "wins", "logits at 4K")
    $nofit = $false
    foreach ($x in $live) {
      $r = Mdec-Abba $m $sdef (Mdec-Set $e.base $x) $c
      if ($r.nofit) { $nofit = $true; break }
      if (-not $r.ok) { Write-Output ("{0,-26} failed: {1}" -f $x, $(if ($r.note) { $r.note } elseif ($r.fail) { $r.fail } else { "no timing" })); continue }
      $a = ($r.a1.tg + $r.a2.tg) / 2; $b = ($r.b1.tg + $r.b2.tg) / 2
      $am = ($r.a1.moe + $r.a2.moe) / 2; $bm = ($r.b1.moe + $r.b2.moe) / 2
      $al = ($r.a1.launches + $r.a2.launches) / 2; $bl = ($r.b1.launches + $r.b2.launches) / 2
      Write-Output ("{0,-26} {1,8} {2,8} {3,8} {4,8} {5,9} {6,7} {7,9} {8,9} {9,4}  {10}" -f $x, (F $r.a1.tg 2), (F $r.b1.tg 2), (F $r.b2.tg 2), (F $r.a2.tg 2), (Pct $b $a),
        ((F (100 * $r.drift)) + " %"), (Pct $bm $am), ("{0:+0;-0;0}" -f ($bl - $al)), $(if ($r.win) { "yes" } else { "no" }), (& $lgOf $x))
      Write-Output ("{0,-26} its plan: {1}" -f "", $(if ($r.plan) { $r.plan } else { "(no plan line)" }))
    }
    if ($nofit) { Write-Output ("{0} tokens skipped: the context does not fit this GPU (runz --must-fit)" -f $c) }
  }
}
function Attn-Kit([string]$kind) {
  $alone = @($(if ($AttnDec) { "-AttnDec" }), $(if ($MoeDec) { "-MoeDec" }) | Where-Object { $_ }) -join " "
  Write-Output ""; Write-Output ("=== A, the attention kit ({0}): GPU kind {1}" -f $(if ($alone) { "$alone, alone" } else { "-AttnKit" }), $kind)
  Start-Phase "A kit" 1
  $es = @()
  if ($Model -and -not $alone) { $es += Kit-Prep $Model "" ((Split-Path $Model -Leaf) + ", the defaults") $false $kind }
  if ($MoeModel) {
    $e = Kit-Prep $MoeModel "" ((Split-Path $MoeModel -Leaf) + ", the defaults") $false $kind; $es += $e
    # (the fast mode: the kit's own share, and -MoeDec's second mode)
    if ($e.p.route -eq 'attn_fa' -and (-not $alone -or $MoeDec)) { $es += Kit-Prep $MoeModel "ARC_FN_PRECISE=0" ((Split-Path $MoeModel -Leaf) + ", the fast mode (ARC_FN_PRECISE=0)") $true $kind }
  }
  $de = @($es | Where-Object { $_.p.route -eq 'attn_fa' -and -not $_.qsa })
  # (-MoeDec: -MoeModel in each of its modes)
  $me = @($es | Where-Object { $_.m -eq $MoeModel })
  if ($alone) {
    if ($AttnDec -and -not $de.Count) { Write-Output "-AttnDec skipped: it needs -MoeModel with a precise mode (Qwen4 / Flash Next; attn_fa in its plan)" }
    if ($MoeDec -and -not $me.Count) { Write-Output "-MoeDec skipped: it needs -MoeModel" }
    $tot = 0.0; $per32 = 0.0
    if ($AttnDec) { foreach ($e in $de) { $n = @(Dec-Cands $e.p).Count; $tot += $n * (2 * $e.L + 1.25 * $e.t4 + 4 * (2 * $e.L + 1.125 * $e.t4 + 4 * $e.g)); $per32 = [Math]::Max($per32, 4 * ($e.L + 10 * $e.t4 + 2 * $e.g)) } }
    # (-MoeDec: one key today (qin) a mode: its 4K logits and the defaults', then tg128 A B B A after 512 (and 4K))
    if ($MoeDec) { foreach ($e in $me) { $tot += 3 * $e.L + 2.5 * $e.t4 + 4 * (2 * $e.L + 0.25 * $e.t4 + 2 * $e.g); if (-not $Quick) { $tot += 4 * ($e.L + 1.125 * $e.t4 + 2 * $e.g) } } }
    Write-Output ("expected time: ~{0}{1}" -f (Fmt-T $tot), $(if ($AttnDec -and $de.Count -and -not $Quick) { ", plus ~" + (Fmt-T $per32) + " for each attention candidate that goes on to 32K" } else { "" }))
    if ($AttnDec) { foreach ($e in $de) { try { Dec-Model $e } catch { Write-Output ("{0}: stopped by an error, going on: {1}" -f $e.label, $_) } } }
    if ($MoeDec) { foreach ($e in $me) { try { Mdec-Model $e } catch { Write-Output ("{0}: stopped by an error, going on: {1}" -f $e.label, $_) } } }
    return
  }
  # (the GDN epi per DeltaNet model, never in the precise mode: its two-pass activations keep the separate gdn_conv)
  $gd = @(); foreach ($e in $es) { if ($e.p.gdn -and $e.p.route -ne 'attn_fa' -and -not ($gd | Where-Object { $_.m -eq $e.m })) { $gd += $e } }
  # the expected time: a 16K prompt pass ~4.5x the 4K's, a 32K one ~10x (the laptop's 27B and 35B-A3B: 3.8-4.7x,
  # 8.4-11.3x); a run's start and its warm-up (a 512 prompt) where a setting is new
  $tot = 0.0; $per32 = 0.0; $nc = 0
  foreach ($e in $es) {
    if (-not $e.p.route) { continue }
    $w = $e.L + $e.t4 / 8; $r16 = $e.L + 2 * 4.5 * $e.t4; $r32 = $e.L + 2 * 10 * $e.t4; $n = @($e.cands).Count; $nc += $n
    $tot += $n * ($w + $e.L + $e.t4 + 4 * $r16)
    if (-not $n) { $tot += 2 * $r16 }
    $tot += 2 * $r32; $per32 = [Math]::Max($per32, 4 * $r32)
  }
  foreach ($e in $gd) { $tot += 2 * (2 * ($e.L + $e.t4 / 8) + $e.L + $e.t4 + 4 * ($e.L + $e.t4 + $e.g)) }
  # (the decode part: each candidate's 4K logits, then tg128 twice a run (--prof-gen) after 512 and 4K, A B B A)
  foreach ($e in $de) { $n = @(Dec-Cands $e.p).Count; $nc += $n; $tot += $n * (2 * $e.L + 1.25 * $e.t4 + 4 * (2 * $e.L + 1.125 * $e.t4 + 4 * $e.g)); $per32 = [Math]::Max($per32, 4 * ($e.L + 10 * $e.t4 + 2 * $e.g)) }
  Write-Output ("expected time: ~{0} ({1} candidates in {2} model / mode parts{3})" -f (Fmt-T $tot), $nc, $es.Count,
    $(if ($nc) { ", plus ~" + (Fmt-T $per32) + " for each candidate that goes on to 32K" } else { "" }))
  foreach ($e in $es) { try { Kit-Model $e $kind } catch { Write-Output ("{0}: stopped by an error, going on: {1}" -f $e.label, $_) } }
  foreach ($e in $gd) { foreach ($sw in "ARC_GDN_CONV_EPI", "ARC_GDN_NORM_EPI") { try { Kit-Gdn $e $sw } catch { Write-Output ("{0}, {1}: stopped by an error, going on: {2}" -f $sw, $e.label, $_) } } }
  foreach ($e in $de) { try { Dec-Model $e } catch { Write-Output ("{0}: stopped by an error, going on: {1}" -f $e.label, $_) } }
}
function Attn-Avg($a, $b) { if (-not $b) { return $a }; @{ pp = ($a.pp + $b.pp) / 2; attn = ($a.attn + $b.attn) / 2; tg = ($a.tg + $b.tg) / 2; note = $a.note } }
function Attn-Sweep([string]$m, [string]$base, [string]$label, [bool]$qsa) {
  Write-Output ""; Write-Output "=== A. the attention at depth: $label"
  Start-Phase "A" 1
  $p = Attn-Probe $m $base $qsa
  if (-not $p.hpg -or -not $p.route) { Write-Output "skipped: no attention plan lines (the model does not read ARC_ATTN_PLAN, or the build is older)"; return }
  $script:attnFa = $p.route -eq 'attn_fa'
  $cands = @(Attn-Cands $p $qsa)
  $vtxt = ($p.vals.Keys | Sort-Object | ForEach-Object { "$_ $($p.vals[$_])" }) -join ", "
  $dtxt = if ($p.dec.Count) { "decode split sg $($p.dec.sg) smax $($p.dec.smax) grf $($p.dec.grf) kw8 $($p.dec.kw8) len $($p.dec.len)" } else { "decode through $($p.route)" }
  Write-Output ("the plan: {0} q heads a kv head, {1} dims; prompt chunks {2} ({3}); {4}" -f $p.hpg, $p.hd, $p.route, $vtxt, $dtxt)
  Write-Output ("{0} candidates at {1} tokens{2}: {3}" -f $cands.Count, ($attnCtx -join ' / '), $(if ($AttnAbba) { ", each as defaults, it, it, defaults" } else { "" }), ($cands -join '  '))
  $runsPer = if ($AttnAbba) { 4 } else { 1 }
  Start-Phase "A" ($attnCtx.Count * (3 + $cands.Count * ($runsPer + 1)))
  # the defaults at every context first, timed for the expected time
  $d0 = @{}; $dh = @{}; $secs = 0.0; $saved = $false
  foreach ($c in $attnCtx) {
    $t0 = [DateTime]::Now
    $d0[$c] = Attn-Run $m (Attn-Set $base "") ([int]$c); $dh[$c] = Attn-Hash $m (Attn-Set $base "") ([int]$c)
    $dt = ([DateTime]::Now - $t0).TotalSeconds; $secs += $dt; if ($dt -lt 2) { $saved = $true }
  }
  if (-not $saved) {
    Write-Output ("expected time: ~{0} ({1} runs of the defaults took {2}; each candidate costs about as much{3})" -f
      (Fmt-T ($secs * ($cands.Count * (1 + $runsPer / 2.0) + 1))), (2 * $attnCtx.Count), ("{0} s" -f [int]$secs), $(if ($AttnAbba) { ", with its defaults twice" } else { "" }))
  }
  $r = @{}; $hh = @{}; $dd = @{}
  foreach ($c in $attnCtx) {
    foreach ($x in $cands) {
      $s = Attn-Set $base $x
      if ($AttnAbba) {
        $a1 = Attn-Run $m (Attn-Set $base "") ([int]$c); $b1 = Attn-Run $m $s ([int]$c); $b2 = Attn-Run $m $s ([int]$c); $a2 = Attn-Run $m (Attn-Set $base "") ([int]$c)
        $r["$x|$c"] = Attn-Avg $b1 $b2; $dd["$x|$c"] = Attn-Avg $a1 $a2
      } else { $r["$x|$c"] = Attn-Run $m $s ([int]$c); $dd["$x|$c"] = $d0[$c] }
      $hh["$x|$c"] = if ($r["$x|$c"].note -match 'left out|not known') { "-" } else { Attn-Hash $m $s ([int]$c) }
    }
  }
  $d1 = @{}; foreach ($c in $attnCtx) { $d1[$c] = Attn-Run $m (Attn-Set $base "") ([int]$c) }
  foreach ($c in $attnCtx) {
    Write-Output ""
    Write-Output ("--- A at {0} tokens: the prompt (tok/s, the first pass), its attention kernels (ms, the profiled pass), tg256 at that depth, the logits{1}" -f $c,
      $(if ($AttnAbba) { "; each change against its own defaults' pair" } else { "" }))
    Write-Output ("{0,-36} {1,18} {2,18} {3,16}   {4}" -f "plan", "pp$c", "attention ms", "tg256", "logits")
    Write-Output ("{0,-36} {1,18} {2,18} {3,16}   {4}" -f "defaults", (F $d0[$c].pp), (F $d0[$c].attn), (F $d0[$c].tg 2), $dh[$c])
    $bp = ""; $bpv = 0; $bt = ""; $btv = 0; $kl = @()
    foreach ($x in $cands) {
      $q = $r["$x|$c"]; $b = $dd["$x|$c"]; $h = $hh["$x|$c"]
      $same = $h -eq $dh[$c]
      $lg = if ($h -eq "-") { "left out: " + $q.note } elseif ($same) { "same" } elseif ($h -eq "failed") { "failed" } else { "differs: needs a KL check" }
      Write-Output ("{0,-36} {1,18} {2,18} {3,16}   {4}" -f $x, ((F $q.pp) + " " + (Pct $q.pp $b.pp)), ((F $q.attn) + " " + (Pct $q.attn $b.attn)),
        ((F $q.tg 2) + " " + (Pct $q.tg $b.tg)), $lg)
      if ($h -eq "-" -or $h -eq "failed") { continue }
      $ppBar = $b.pp * 1.02; $tgBar = $b.tg * 1.02
      if (-not $AttnAbba) { $ppBar = [Math]::Max($d0[$c].pp, $d1[$c].pp) * 1.02; $tgBar = [Math]::Max($d0[$c].tg, $d1[$c].tg) * 1.02 }
      if ($q.pp -gt $ppBar -or $q.tg -gt $tgBar) { if (-not $same) { $kl += $x; continue } }
      if ($same -and $q.pp -gt $ppBar -and $q.pp -gt $bpv) { $bpv = $q.pp; $bp = $x }
      if ($same -and $q.tg -gt $tgBar -and $q.tg -gt $btv) { $btv = $q.tg; $bt = $x }
    }
    Write-Output ("{0,-36} {1,18} {2,18} {3,16}" -f "defaults again (drift)", ((F $d1[$c].pp) + " " + (Pct $d1[$c].pp $d0[$c].pp)),
      ((F $d1[$c].attn) + " " + (Pct $d1[$c].attn $d0[$c].attn)), ((F $d1[$c].tg 2) + " " + (Pct $d1[$c].tg $d0[$c].tg)))
    Write-Output ("pp{0}: {1}" -f $c, $(if ($bp) { "ARC_ATTN_PLAN=$bp " + (Pct $bpv $d0[$c].pp) } else { "the defaults (no plan 2 % faster with the same logits)" }))
    Write-Output ("tg256 at {0}: {1}" -f $c, $(if ($bt) { "ARC_ATTN_PLAN=$bt " + (Pct $btv $d0[$c].tg) } else { "the defaults (no plan 2 % faster with the same logits)" }))
    if ($kl.Count) { Write-Output ("faster with other logits (a KL check first): " + ($kl -join '  ')) }
  }
}

# --- X: every gemm_xw8 form (bin\xw_peak --all), then its winners in the model at each context
function Xw-All([string]$m) {
  Write-Output ""; Write-Output "=== X. every form of the XMX prompt GEMM (gemm_xw8 on 8 lanes, gemm_xw on 16) (bin\xw_peak --all), then the best in the model at each context"
  $xp = Join-Path $root "bin\xw_peak.exe"
  if (-not (Test-Path $xp)) { Write-Output "skipped: bin\xw_peak.exe not found (.\build.ps1 bench\xw_peak.cpp)"; return }
  $cv = Ctx-Values $m; if ($script:maxNote) { Write-Output $script:maxNote; $script:maxNote = "" }
  $ms = @($cv | ForEach-Object { [Math]::Floor([Math]::Min($_, 4096) / 32) * 32 } | Sort-Object -Unique)  # (the chunk sizes the GEMMs see, multiples of 32 as xw_peak takes them)
  $envf = Join-Path $state "xw_env.txt"; $rep = Join-Path $state "xw_report.txt"
  $xwExtra = @($XwArgs -split ' ' | Where-Object { $_ })
  if (-not (Test-Path $rep)) {
    Remove-Item $envf -ErrorAction SilentlyContinue  # (an interrupted xw_peak may have left part of it)
    Start-Phase "X" 1; Show-Progress "xw_peak --all (its own progress bar)"
    # (its progress bar on the console through stderr; the report through stdout into the results)
    $o = @(& $xp --all --ms ($ms -join ',') --kernels (Join-Path $root "zero\kernels") --env-out $envf @xwExtra | ForEach-Object { "$_" })
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $envf)) { $o; Write-Output "xw_peak --all failed (exit $LASTEXITCODE): X stops here"; return }
    [IO.File]::WriteAllLines($rep, [string[]]$o, (New-Object Text.UTF8Encoding $false))
  }
  Get-Content $rep -Encoding UTF8
  # (each winner's switches, the 3 best per chunk size, once each)
  $sets = [ordered]@{}
  foreach ($l in Get-Content -Encoding UTF8 $envf) {
    $p = $l -split ' ', 4
    if ($p.Count -eq 4 -and -not $sets.Contains($p[3])) { $sets[$p[3]] = "x{0} (#{1} at {2} tokens)" -f ($sets.Count + 1), $p[1], $p[0] }
  }
  if (-not $sets.Count) { Write-Output "(no winner in $envf)"; return }
  Start-Phase "X" (1 + $sets.Count + $cv.Count * ($sets.Count + 2))
  Write-Output "--- X. the winners in the model: prompt tok/s at each context (the defaults first and last); logits against the defaults"
  $ref = Hash-Of $m ""
  $hash = @{}; foreach ($s in $sets.Keys) { $h = Hash-Of $m $s; $hash[$s] = if ($h -eq $ref) { "same" } else { "differs ($h)" } }
  $r = @{}; $d0 = @{}; $d1 = @{}
  foreach ($c in $cv) {
    $d0[$c] = PP-At $m "" $c
    foreach ($s in $sets.Keys) { $r["$s|$c"] = PP-At $m $s $c }
    $d1[$c] = PP-At $m "" $c
  }
  $hdr = "{0,-26}" -f "form"; foreach ($c in $cv) { $hdr += " {0,18}" -f "pp$c" }; Write-Output ($hdr + "   logits")
  $line = "{0,-26}" -f "defaults"; foreach ($c in $cv) { $line += " {0,18}" -f (F $d0[$c]) }; Write-Output $line
  foreach ($s in $sets.Keys) {
    $line = "{0,-26}" -f $sets[$s]
    foreach ($c in $cv) { $line += " {0,18}" -f ((F $r["$s|$c"]) + " " + (Pct $r["$s|$c"] $d0[$c])) }
    Write-Output ($line + "   " + $hash[$s])
  }
  $line = "{0,-26}" -f "defaults again (drift)"; foreach ($c in $cv) { $line += " {0,18}" -f ((F $d1[$c]) + " " + (Pct $d1[$c] $d0[$c])) }; Write-Output $line
  foreach ($c in $cv) {
    # (the bar is 2 % over the defaults, then the fastest form past it: a form had to beat the best one so far by 2 %,
    #  so a later, faster one was not named; skipzx-lab's B60, issue #57)
    $b = ""; $thr = [Math]::Max($d0[$c], $d1[$c]) * 1.02; $bv = 0
    foreach ($s in $sets.Keys) { if ($hash[$s] -eq "same" -and $r["$s|$c"] -gt $thr -and $r["$s|$c"] -gt $bv) { $bv = $r["$s|$c"]; $b = $s } }
    Write-Output ("pp{0}: {1}" -f $c, $(if ($b) { "$($sets[$b]) " + (Pct $bv $d0[$c]) + ": $b" } else { "the defaults (no form 2 % faster with the same logits)" }))
  }
  foreach ($s in $sets.Keys) { Write-Output ("  {0}: {1}" -f ($sets[$s] -split ' ')[0], $s) }
}

# --- D: drafting
function Drafting([string]$m) {
  Write-Output ""; Write-Output "=== D. drafting: one coding question, 256 tokens, the best of 2 runs (tok/s); every text against plain"
  $runs = [ordered]@{ "plain" = @(); "mtp (default drafts)" = @("--mtp") }
  foreach ($d in 2..7) { $runs["mtp, $d drafts"] = @("--mtp", "--mtp-drafts", "$d") }
  if ($DFlash) { $runs["dflash (auto)"] = @("--dflash", $DFlash, "--draft", "auto"); $runs["dflash only"] = @("--dflash", $DFlash, "--draft", "dflash") }
  Start-Phase "D" (2 * $runs.Count)
  $ref = $null; $plain = 0
  foreach ($k in $runs.Keys) {
    $best = 0; $o = $null
    foreach ($rep in 1..2) { $o = Invoke-Runz $m "" (@("--text-file", $question, "--n", "256", "--show") + $runs[$k]); $t = Gen-TPS $o; if ($t -gt $best) { $best = $t } }
    $txt = ($o -join "`n"); $h = if ($txt -match '(?s)----- text -----\n(.*?)\n----------------') { $Matches[1].GetHashCode() } else { 0 }
    if ($null -eq $ref) { $ref = $h }
    $acc = ($o | Select-String -Pattern 'MTP: \d+ drafts, \d+ accepted \([\d.]+ %\)' | Select-Object -Last 1)
    Write-Output ("{0,-24} {1,8} tok/s  {2,-9} {3}{4}" -f $k, (F $best 2), $(if ($k -eq "plain") { "" } else { Pct $best $plain }),
      $(if ($h -eq $ref) { "same text" } else { "TEXT DIFFERS from plain" }), $(if ($acc) { "; " + $acc.Matches[0].Value } else { "" }))
    if ($k -eq "plain") { $plain = $best }
  }
}

# --- T: the XMX tile per GEMM kind
function Tiles([string]$m, [bool]$lanes8) {
  $sets = if ($lanes8) { $TILES8 } else { $TILES16 }
  if ($Quick) { $sets = $sets[0..3] }
  Write-Output ""; Write-Output "=== T. the XMX tile per GEMM kind (the prompt's --prof, ms; the lower of 2 rounds, alternating order)"
  Start-Phase "T" (1 + 2 * $sets.Count)
  $null = Invoke-Runz $m "" @("--bench-pp", "4096", "--n", "0")  # (untimed: the first measured setting ran ~8 % slow without it)
  $names = @($sets | ForEach-Object { ($_ -split '\|')[0] }); $ms = @{}; $pp = @{}; $note = @{}; $kinds = [System.Collections.Generic.List[string]]::new()
  $rev = $sets.Clone(); [array]::Reverse($rev)
  foreach ($round in 1, 2) {
    foreach ($s in $(if ($round -eq 1) { $sets } else { $rev })) {
      $n = ($s -split '\|')[0]; $e = ($s -split '\|', 2)[1]
      $o = Invoke-Runz $m $e @("--bench-pp", "4096", "--n", "0", "--prof")
      if (-not $ms.ContainsKey($n)) { $ms[$n] = @{} }
      $rows = Prof-Rows $o
      foreach ($k in $rows.Keys) { if ($k -like "gemm_*") { if (-not $kinds.Contains($k)) { $kinds.Add($k) }; if (-not $ms[$n].ContainsKey($k) -or $rows[$k] -lt $ms[$n][$k]) { $ms[$n][$k] = $rows[$k] } } }
      $p = Best-PP $o; if (-not $pp.ContainsKey($n) -or $p -gt $pp[$n]) { $pp[$n] = $p }
      $t = $o | Where-Object { $_ -match 'H8 GEMMs on XMX with|gemm_xw.* differs|not supported' } | Select-Object -First 1; if ($t) { $note[$n] = $t.Trim() }
    }
  }
  $hdr = "{0,-16}" -f "GEMM"; foreach ($n in $names) { $hdr += " {0,15}" -f $n }; Write-Output ($hdr + "   fastest")
  $sd = 0.0; $sb = 0.0
  foreach ($k in $kinds) {
    $line = "{0,-16}" -f $k; $best = ""; $bv = [double]::MaxValue
    foreach ($n in $names) { if ($ms[$n].ContainsKey($k)) { $v = $ms[$n][$k]; $line += " {0,15}" -f (F $v); if ($v -lt $bv) { $bv = $v; $best = $n } } else { $line += " {0,15}" -f "-" } }
    $d = $ms[$names[0]][$k]; if ($d) { $sd += $d; $sb += $bv; $line += "   $best (" + (Pct $bv $d) + ")" } else { $line += "   $best" }
    Write-Output $line
  }
  $line = "{0,-16}" -f "prompt tok/s"; foreach ($n in $names) { $line += " {0,15}" -f $(if ($pp[$n]) { F $pp[$n] } else { "failed" }) }; Write-Output $line
  Write-Output ("all GEMMs at the default: {0} ms; each GEMM at its fastest tile: {1} ms ({2})" -f (F $sd), (F $sb), (Pct $sb $sd))
  foreach ($n in $names) { Write-Output ("  {0,-16} {1}" -f $n, $(if ($note.ContainsKey($n)) { $note[$n] } else { "(no tile line)" })) }
}

# --- K: where the time goes, the defaults against a settings set
function Kernels([string]$m, [string]$what, [string]$sset, [string]$label) {
  $a = if ($what -eq "prompt") { @("--bench-pp", "4096", "--n", "0", "--prof") } else { @("--bench-pp", "128", "--n", "64", "--prof-gen") }
  $o0 = Invoke-Runz $m "" $a; $k0 = Prof-Rows $o0
  $o1 = if ($sset) { Invoke-Runz $m $sset $a } else { $o0 }; $k1 = Prof-Rows $o1
  $r0 = if ($what -eq "prompt") { Best-PP $o0 } else { TG $o0 }; $r1 = if ($what -eq "prompt") { Best-PP $o1 } else { TG $o1 }
  Write-Output ("--- K. $label, $what by kernel (ms); defaults {0} tok/s, best {1} tok/s while profiled (slower than unprofiled runs)" -f (F $r0 2), (F $r1 2))
  $t0 = ($k0.Values | Measure-Object -Sum).Sum; $t1 = ($k1.Values | Measure-Object -Sum).Sum
  Write-Output ("{0,-22} {1,10} {2,7} {3,10} {4,7} {5,9}" -f "kernel", "defaults", "share", "best", "share", "change")
  $keys = @($k0.Keys) + @($k1.Keys | Where-Object { -not $k0.Contains($_) }); $i = 0
  foreach ($k in $keys) {
    if (++$i -gt 25) { Write-Output ("({0} more kernels)" -f ($keys.Count - 25)); break }
    $x = [double]$k0[$k]; $y = [double]$k1[$k]
    Write-Output ("{0,-22} {1,10} {2,6}% {3,10} {4,6}% {5,9}" -f $k, (F $x), (F $(if ($t0) { 100 * $x / $t0 } else { 0 })), (F $y),
      (F $(if ($t1) { 100 * $y / $t1 } else { 0 })), $(if ($x) { Pct $y $x } else { "" }))
  }
  Write-Output ("{0,-22} {1,10} {2,7} {3,10} {4,7} {5,9}" -f "total", (F $t0), "", (F $t1), "", (Pct $t1 $t0))
}

# --- -Grf: the register-file sweep (ARC_GRF). Every run's whole output goes to $script:grfFile too (with the model's
# path first, so a reader of the file knows which model each table is)
$script:grfFile = ""
function Grf-Log([string]$what, $o) {
  if (-not $script:grfFile) { return }
  $t = @("", "===== $what") + @($o | ForEach-Object { "$_" })
  [IO.File]::AppendAllText($script:grfFile, (($t -join "`n") + "`n"), (New-Object Text.UTF8Encoding $false))
}
function Grf-Args([string]$ph) {
  switch ($ph) {
    "pp4096" { @("--bench-pp", "4096", "--n", "0", "--prof", "--must-fit") }
    "pp16384" { @("--bench-pp", "16384", "--n", "0", "--prof", "--must-fit") }
    default { @("--bench-pp", "512", "--n", "64", "--prof-gen", "--must-fit") }
  }
}
# one run: its rate (the prompt's best pass, or generation's tok/s), the profile's rows and each row's kernels
function Grf-Run([string]$m, [string]$sset, [string]$ph) {
  $s = if ($ph -eq "pp16384") { (($sset, "ARC_BENCH_RUNS=1") | Where-Object { $_ }) -join " " } else { $sset }
  $o = Invoke-Runz $m $s (Grf-Args $ph)
  Grf-Log ("{0} | {1} | {2} | {3}" -f $m, $ph, $(if ($sset) { $sset } else { "defaults" }), ((Grf-Args $ph) -join " ")) $o
  $names = @{}
  foreach ($l in $o) { if ($l -match '^grf-names ([A-Za-z0-9_@]+):(.*)$') { $names[$Matches[1]] = @($Matches[2].Trim() -split ' ' | Where-Object { $_ }) } }
  # (the kernels that printed a spill line, by build name, with their most bytes a thread: zero/clrt.h's warning)
  $spills = @{}
  foreach ($l in $o) {
    if ("$l" -match 'kernel ([A-Za-z0-9_]+) spills (\d+) bytes per thread') {
      if (-not $spills.ContainsKey($Matches[1]) -or [int]$Matches[2] -gt $spills[$Matches[1]]) { $spills[$Matches[1]] = [int]$Matches[2] }
    }
  }
  $rate = if ($ph -eq "gen") { TG $o } else { Best-PP $o }
  @{ rate = $rate; rows = (Prof-Rows $o); names = $names; spills = $spills; nofit = [bool]($o | Where-Object { $_ -match 'inferzero: does not fit' }); fail = (Err-Of $o) }
}
function Grf-Set([string]$base, [string]$g) { (($base, $(if ($g) { "ARC_GRF=$g" } else { "" })) | Where-Object { $_ }) -join " " }
function Grf-Mean($runs, [string]$k) { $a = @($runs | ForEach-Object { [double]$_.rows[$k] }); if ($a.Count) { ($a | Measure-Object -Average).Average } else { 0 } }
# which of 128 / 256 wins a kernel: both its runs faster than both of the other's, and its mean by 2 % or more
function Grf-Pick($l, $h, [string]$k) {
  $l1 = [double]$l[0].rows[$k]; $l2 = [double]$l[1].rows[$k]; $h1 = [double]$h[0].rows[$k]; $h2 = [double]$h[1].rows[$k]
  if ($l1 -le 0 -or $l2 -le 0 -or $h1 -le 0 -or $h2 -le 0) { return "" }
  $lm = ($l1 + $l2) / 2; $hm = ($h1 + $h2) / 2
  if ([Math]::Max($l1, $l2) -lt [Math]::Min($h1, $h2) -and $lm -lt $hm * 0.98) { return "128" }
  if ([Math]::Max($h1, $h2) -lt [Math]::Min($l1, $l2) -and $hm -lt $lm * 0.98) { return "256" }
  ""
}
# one model (and mode): the logits, then each phase's D L H H L D and its table; returns the phases' picks by kernel name
function Grf-Part([string]$m, [string]$base, [string]$label) {
  Write-Output ""; Write-Output ("=== GRF, the register-file sweep: {0}" -f $label)
  Grf-Log "model $m ($label)" @()
  $h0 = Hash-Of $m (Grf-Set $base ""); $hl = Hash-Of $m (Grf-Set $base "all=128"); $hh = Hash-Of $m (Grf-Set $base "all=256")
  $lg = { param($h) if ($h -eq "failed" -or $h0 -eq "failed") { "failed" } elseif ($h -eq $h0) { "same" } else { "differs (a kernel's numbers depend on its register file: a bug to report)" } }
  Write-Output ("logits (a short prompt, 8 tokens): defaults {0}; all=128 {1}: {2}; all=256 {3}: {4}" -f $h0, $hl, (& $lg $hl), $hh, (& $lg $hh))
  $phs = if ($Quick) { @("pp4096", "gen") } else { @("pp4096", "pp16384", "gen") }
  $picks = @{}; $script:grfFn = $false
  foreach ($ph in $phs) {
    $script:grfSpill = @{}
    $d1 = Grf-Run $m (Grf-Set $base "") $ph
    if ($d1.nofit) { Write-Output ""; Write-Output ("--- {0}: skipped, the context does not fit this GPU (runz --must-fit)" -f $ph); continue }
    # (runz failed with the defaults: its error, and nothing more on this model and mode; the whole output in the file)
    if ($d1.rate -le 0) { Write-Output ""; Write-Output ("--- {0}: runz failed with the defaults ({1}); the rest of {2} skipped, its output in {3}" -f $ph, $(if ($d1.fail) { "$($d1.fail)".Trim() } else { "no rate in its output" }), $label, $script:grfFile); break }
    $l1 = Grf-Run $m (Grf-Set $base "all=128") $ph; $h1 = Grf-Run $m (Grf-Set $base "all=256") $ph
    $h2 = Grf-Run $m (Grf-Set $base "all=256") $ph; $l2 = Grf-Run $m (Grf-Set $base "all=128") $ph
    $d2 = Grf-Run $m (Grf-Set $base "") $ph
    foreach ($k in $d1.rows.Keys) { if ($k -match '^hc_') { $script:grfFn = $true } }
    $unit = if ($ph -eq "gen") { "tg64 tok/s" } else { "$ph tok/s" }
    Write-Output ""; Write-Output ("--- {0}: defaults, all=128, all=256, all=256, all=128, defaults (profiled: slower than plain runs)" -f $ph)
    Write-Output ("{0,-12} {1,9} {2,9} {3,9} {4,9}" -f $unit, "run 1", "run 2", "mean", "vs dflt")
    $dm = ($d1.rate + $d2.rate) / 2
    foreach ($r in @(@("defaults", $d1, $d2), @("all=128", $l1, $l2), @("all=256", $h1, $h2))) {
      $mm = ($r[1].rate + $r[2].rate) / 2
      Write-Output ("{0,-12} {1,9} {2,9} {3,9} {4,9}" -f $r[0], (F $r[1].rate), (F $r[2].rate), (F $mm), (Pct $mm $dm))
    }
    $fail = @($d1, $l1, $h1, $h2, $l2, $d2) | Where-Object { $_.fail } | Select-Object -First 1
    if ($fail) { Write-Output ("note: " + $fail.fail) }
    $names = @{}; foreach ($x in $l1, $h1) { foreach ($k in $x.names.Keys) { $names[$k] = $x.names[$k] } }
    $keys = @($d1.rows.Keys | Sort-Object { - [double]$d1.rows[$_] })
    Write-Output ("{0,-22} {1,10} {2,10} {3,10} {4,5} {5,9}  {6}" -f "kernel (ms)", "defaults", "128", "256", "wins", "vs dflt", "kernels")
    $i = 0
    foreach ($k in $keys) {
      $dk = Grf-Mean @($d1, $d2) $k; $lk = Grf-Mean @($l1, $l2) $k; $hk = Grf-Mean @($h1, $h2) $k
      $w = Grf-Pick @($l1, $l2) @($h1, $h2) $k
      $best = if ($w -eq "128") { $lk } elseif ($w -eq "256") { $hk } else { $dk }
      if (++$i -le 30) {
        Write-Output ("{0,-22} {1,10} {2,10} {3,10} {4,5} {5,9}  {6}" -f $k, (F $dk), (F $lk), (F $hk), $(if ($w) { $w } else { "-" }),
          $(if ($w -and $dk -gt 0) { Pct $best $dk } else { "" }), (@($names[$k]) -join " "))
      }
      if ($w) {
        foreach ($kn in @($names[$k])) {
          if (-not $kn) { continue }
          # (a 128 winner that spilled in the all=128 runs stays the winner, named with its bytes below: the time
          #  decides (docs/spills.md, "The rule", since 2026-12-13; before, it kept its default). One name covers
          #  several forms, so the confirming A B B A is what proves the list)
          if ($w -eq "128") {
            $sb = [Math]::Max([int]$l1.spills[$kn], [int]$l2.spills[$kn])
            if ($sb -gt 0) { $script:grfSpill["$kn"] = [Math]::Max([int]$script:grfSpill["$kn"], $sb) }
          }
          if (-not $picks.ContainsKey($kn)) { $picks[$kn] = @{} }; $picks[$kn][$ph] = $w
        }
      }
    }
    if ($i -gt 30) { Write-Output ("({0} more kernels)" -f ($i - 30)) }
    if ($script:grfSpill.Count) {
      $ex = (@($script:grfSpill.Keys | Sort-Object |
        ForEach-Object { "$_ ($($script:grfSpill[$_]) bytes)" }) -join ", ")
      Write-Output ("128 winners that spill at 128 (for information, bytes a thread): " + $ex)
      Grf-Log ("{0} | {1}: 128 winners that spill at 128: {2}" -f $m, $ph, $ex) @()
    }
  }
  $script:grfPicks = $picks  # (not returned: a function's printed lines would go into the caller's variable too)
}
# the picks of one model / mode as an ARC_GRF list: a kernel two phases want differently is left out
function Grf-List($picks) {
  $l = @()
  foreach ($kn in ($picks.Keys | Sort-Object)) {
    $v = @($picks[$kn].Values | Select-Object -Unique)
    if ($v.Count -eq 1) { $l += "$kn=$($v[0])" }
  }
  $l -join ","
}
function Grf-Confirm([string]$m, [string]$base, [string]$label, [string]$list) {
  Write-Output ""; Write-Output ("--- {0}: the defaults against ARC_GRF={1}, A B B A" -f $label, $(if ($list) { $list } else { "(nothing won)" }))
  if (-not $list) { return }
  $phs = if ($Quick) { @("pp4096", "gen") } else { @("pp4096", "pp16384", "gen") }
  $hx = Hash-Of $m (Grf-Set $base $list); $h0 = Hash-Of $m (Grf-Set $base "")
  Write-Output ("logits: {0}" -f $(if ($hx -eq $h0) { "same" } else { "differs ($hx against $h0): a bug to report" }))
  Write-Output ("{0,-10} {1,9} {2,9} {3,9} {4,9} {5,9} {6,7} {7,4}" -f "phase", "A", "B", "B", "A", "B vs A", "drift", "wins")
  foreach ($ph in $phs) {
    $a1 = Grf-Run $m (Grf-Set $base "") $ph
    if ($a1.nofit) { Write-Output ("{0,-10} skipped: does not fit" -f $ph); continue }
    $b1 = Grf-Run $m (Grf-Set $base $list) $ph; $b2 = Grf-Run $m (Grf-Set $base $list) $ph; $a2 = Grf-Run $m (Grf-Set $base "") $ph
    $ok = $a1.rate -gt 0 -and $a2.rate -gt 0 -and $b1.rate -gt 0 -and $b2.rate -gt 0
    $drift = if ($ok) { [Math]::Abs($a2.rate / $a1.rate - 1) } else { 0 }
    $bar = 1 + [Math]::Max($drift, 0.005)
    $win = $ok -and $b1.rate -gt $a1.rate * $bar -and $b2.rate -gt $a2.rate * $bar
    Write-Output ("{0,-10} {1,9} {2,9} {3,9} {4,9} {5,9} {6,7} {7,4}" -f $ph, (F $a1.rate), (F $b1.rate), (F $b2.rate), (F $a2.rate),
      (Pct (($b1.rate + $b2.rate) / 2) (($a1.rate + $a2.rate) / 2)), ((F (100 * $drift)) + " %"), $(if ($win) { "yes" } else { "no" }))
  }
}
function Grf-Sweep([string]$kind) {
  $script:grfFile = Join-Path (Get-Location) ("grf-sweep-{0}-{1}.txt" -f $kind, [DateTime]::Now.ToString("yyyyMMdd-HHmm"))
  Write-Output ""; Write-Output ("=== GRF, the register-file sweep (-Grf): GPU kind {0}; every run's output in {1}" -f $kind, $script:grfFile)
  Start-Phase "GRF" 1
  $ms = @(@($Model, $MoeModel) + $GrfModels | Where-Object { $_ } | Select-Object -Unique)
  foreach ($m in $ms) {
    try {
      $lab = (Split-Path $m -Leaf) + ", the defaults"
      Grf-Part $m "" $lab; $fn = $script:grfFn
      $parts = @(@{ base = ""; label = $lab; list = (Grf-List $script:grfPicks) })
      if ($fn) {
        $lab2 = (Split-Path $m -Leaf) + ", the fast mode (ARC_FN_PRECISE=0)"
        Grf-Part $m "ARC_FN_PRECISE=0" $lab2
        $parts += @{ base = "ARC_FN_PRECISE=0"; label = $lab2; list = (Grf-List $script:grfPicks) }
      }
      foreach ($x in $parts) { Grf-Confirm $m $x.base $x.label $x.list }
    } catch { Write-Output ("{0}: stopped by an error, going on: {1}" -f $m, $_) }
  }
}

Write-Output ("inferzero gpu_sweep: {0}; device {1}; phases {2}{3}; {4}" -f ((@($Model, $MoeModel) + $GrfModels | Where-Object { $_ } | ForEach-Object { Split-Path $_ -Leaf }) -join ", "),
  $(if ($Device) { $Device } else { "default" }), $(if ($Grf) { "GRF (the register-file sweep)" } elseif ($AttnKit) { "A (the attention kit)" } else { $Phases }), $(if ($Quick) { ", quick" } else { "" }), [DateTime]::UtcNow.ToString("yyyy-MM-dd HH:mm 'UTC'"))
try { git -C $root log -1 --format='commit %h %ad' --date=short 2>$null } catch {}
# (2026-11-21: another inferzero run on the GPU at the same time made a whole phase's numbers wrong, the 4B's MTP 2-2.5x
#  "slower" among them: wait for it, up to 30 minutes, then go on with a warning)
for ($w = 0; $w -lt 180; $w++) {
  $busy = @(Get-Process runz, serverz, xw_peak -ErrorAction SilentlyContinue)
  if (-not $busy.Count) { break }
  if ($w -eq 0) { Write-Host ("Another inferzero program is running ({0}): waiting for it to finish, so the numbers are this sweep's alone" -f (($busy | ForEach-Object { "$($_.ProcessName) $($_.Id)" }) -join ", ")) -ForegroundColor Yellow }
  Start-Sleep -Seconds 10
}
if (@(Get-Process runz, serverz, xw_peak -ErrorAction SilentlyContinue).Count) { Write-Host "Still running after 30 minutes: going on, but the numbers may be low" -ForegroundColor Yellow }
Start-Phase "warm-up" 1
$o = Invoke-Runz $m0 "" @("--bench-pp", "1024", "--n", "1")
$o | Where-Object { $_ -match '^inferzero: (GPU|XMX|H8|the H8|prompt attention|kernels compiled)|^loaded:' } | Select-Object -First 8
if ($Grf) {
  # (the register-file sweep alone; the other phases not run)
  Grf-Sweep (Kind-Of $o)
  Write-Progress -Activity "gpu_sweep" -Completed
  Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item $state -Recurse -Force -ErrorAction SilentlyContinue
  Write-Output ""; Write-Output ("done: paste everything above into your GPU's issue, and attach {0}" -f $script:grfFile)
  exit 0
}
if ($AttnKit) {
  # (the kit alone: -Model's part, -MoeModel's part or both; the other phases not run)
  Attn-Kit (Kind-Of $o)
  Write-Progress -Activity "gpu_sweep" -Completed
  Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item $state -Recurse -Force -ErrorAction SilentlyContinue
  Write-Output ""; Write-Output "done: paste everything above into your GPU's issue"
  exit 0
}
$lanes8 = -not ($o | Where-Object { $_ -match 'no 8-lane sub-groups' })
$xmx = [bool]($o | Where-Object { $_ -match 'XMX on for the prompt GEMMs|H8 GEMMs on XMX' })
$genBest = ""; $ppBest = ""
# (Sweep and Check-And-Combine print their tables and leave their results in $script:sweepWin / $script:comboBest: assigned
#  as `$w = Sweep ...`, PowerShell put every printed line into $w too, so the G, P, C and M tables never showed and
#  phase K crashed on the array, manoreken2's B60, issue #4, release .21.02; the bash sweep was right)
if (Has "G") { Sweep "G. generation" $Model "gen" $GEN; Check-And-Combine $Model "gen" $script:sweepWin; $genBest = $script:comboBest }
if (Has "P") { Sweep "P. the prompt" $Model "pp" $PP; Check-And-Combine $Model "pp" $script:sweepWin; $ppBest = $script:comboBest }
if (Has "A") {
  # (each model; Qwen4 / Flash Next, whose precise mode runs attn_fa, then in the fast mode too: attn_q8 on the sparse masks)
  foreach ($am in @(@($Model) + @($MoeModel | Where-Object { $_ }))) {
    $script:attnFa = $false
    Attn-Sweep $am "" ((Split-Path $am -Leaf) + ", the defaults") $false
    if ($script:attnFa) { Attn-Sweep $am "ARC_FN_PRECISE=0" ((Split-Path $am -Leaf) + ", the fast mode (ARC_FN_PRECISE=0)") $true }
  }
}
if (Has "X") {
  if ($xmx) { Xw-All $Model }  # (8 or 16 lanes: xw_peak takes the GPU's own, gemm_xw8 or gemm_xw)
  else { Write-Output ""; Write-Output "=== X. skipped: this GPU's log shows no XMX prompt GEMMs" }
}
if (Has "D") { Drafting $Model }
if (Has "T") { if ($xmx) { Tiles $Model $lanes8 } else { Write-Output ""; Write-Output "=== T. skipped: this GPU's log shows no XMX prompt GEMMs (no tiles to choose)" } }
if (Has "K") {
  Write-Output ""; Write-Output "=== K. where the time goes"; Start-Phase "K" 4
  Kernels $Model "prompt" $ppBest "the prompt's best combination"
  Kernels $Model "generation" $genBest "generation's best combination"
}
if ((Has "M") -and $MoeModel) {
  Start-Phase "warm-up" 1; $null = Invoke-Runz $MoeModel "" @("--bench-pp", "1024", "--n", "1")
  Sweep "M. MoE generation" $MoeModel "gen" $MOE; Check-And-Combine $MoeModel "gen" $script:sweepWin; $mg = $script:comboBest
  Sweep "M. MoE prompt" $MoeModel "pp" $MOE; Check-And-Combine $MoeModel "pp" $script:sweepWin; $mp = $script:comboBest
  if (Has "K") { Start-Phase "K" 4; Kernels $MoeModel "prompt" $mp "the MoE prompt's best combination"; Kernels $MoeModel "generation" $mg "MoE generation's best combination" }
}
Write-Progress -Activity "gpu_sweep" -Completed
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item $state -Recurse -Force -ErrorAction SilentlyContinue  # (finished: a new run measures again)
Write-Output ""; Write-Output "done: paste everything above into the issue"
