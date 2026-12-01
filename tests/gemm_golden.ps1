# The golden test set of the shared GEMM layer (docs/gemm-inventory.md table C; the user, 2026-11-27): per model, the
# logits of runz --dump-logits for each kind of path, hashed. A change meant to keep the numbers must keep every hash;
# a run compares itself with a baseline file and, inside the run, the paths that must equal the model's base run.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\gemm_golden.ps1 [-Models a.gguf,b.gguf] [-Kinds base,host,...]
#       [-Baseline <results.tsv of an earlier run>] [-Out <folder>] [-TimeoutS 1500] [-List]
# Kinds (each skipped where it does not apply to the model):
#   base     the fixed prompt (tests/gemm_golden_prompt.txt, ~1,100 tokens) in chunks of 512, then 16 generated tokens
#   short    a 4-token prompt, 16 generated (the 2-8 row GEMVs)
#   mtp      base with --mtp (the verification passes), models with an MTP block: found by "MTP" / "mtp" in the file's
#            path (the test set's files say so); an MTP file named otherwise skips this kind
#   slots    runz --slots-check (two conversations alone, then batched): must say OK
#   host     base with 1 GiB of the weights in host memory (ARC_HOST_WEIGHTS_GB=1): must equal base. Dense models
#   tp2, tp3 base split over 2 / 3 "GPUs" on the one GPU (ARC_TP_SIM=1 --gpus N): their own hashes
#   layer    base over 2 stages (--gpus 2 --split layer): must equal base
#   fusion   each fused form switched off or on: ARC_H8_NORM=0, ARC_H8_REUSE=0, ARC_H8_SWI=0, ARC_GEMV_GU=1, ARC_GDN_FUSE2=1
#            (dense), ARC_GDN_FUSE=0 (Qwen), ARC_INK_FUSE=0 (Inkling), the experts without moe_rg (MoE): must equal base.
#            The "form" column says whether the fused form ran (ARC_GEMM_PLAN=1 on the base and fusion rows): a row
#            whose form was not taken proves nothing. A row that turns a form off runs only where the base run took
#            that form (H8's norm and SwiGLU forms: the 4B on the laptop, discrete H8 cards); elsewhere it is a SKIP
#            with that reason. Also "switch ARC_BATCH=64" (command-list batching, not a fusion)
#   option   the options page's ARC_H8=0: its own hash (another path, other numbers)
#   depth    generation at depth (the user, 2026-11-28): the fixed prompt's own tokens (runz --dump-ids) repeated and cut
#            from the front to 4, 512 and 4,096 tokens (so each ends where the text ends, mid-sentence), then 64 generated tokens, every step hashed: their own hashes. With -Long also
#            16,384, 32,768, 65,536, 131,072 and the limit: the context --ctx auto gives the model on this GPU (serverz
#            --list-models' ctx) less the 64 generated and 16; a length above the limit is skipped and said. The default
#            prompt chunk (what a user gets), not 512. Splits at 512 and 4,096, and with -Long at 16,384 (where the
#            split's attention takes the key-split path): tp2 / tp3 their own hashes, layer must equal the same length
#            on one GPU. Under ARC_TP_SIM every shard sits on the one GPU, so a split at 16,384 runs only where it fits:
#            the one-GPU run's GPU buffers at that length, plus a quarter for each further shard's duplicated parts
#            (tp2 and layer x 1.25, tp3 x 1.5), within the device less 1 GiB; else skipped and said. A split's own
#            limit is not run (one GPU's is not a real split's). The limit row's note says the length it resolved to
#            (it moves with the driver and the free memory: a CHANGED there names both lengths).
#            -DepthLengths 32768,limit: only those lengths (a second look at a -Long run, with -Baseline: the other
#            depth rows are then not GONE)
#   dflash   base with a DFlash2 drafter (--dflash: z-lab's for the 27B, incoai's for the 35B-A3B, from the HF cache):
#            must equal the mtp kind's row of the same run (verification's logits do not depend on the drafter);
#            "taken" when the drafter loaded and drafts were made
#   dspark   base with Inkling 2's DSpark drafter (--dspark dspark-Inkling-2-Mini-*.gguf from the HF cache): its own hash;
#            "taken" when drafts were made
#   npu      2,304 of the fixed prompt's ids in one chunk (the NPU takes chunks of 2,048 rows and more), 16 generated,
#            with the NPU computing part of the chunk (--npu on: the 27B, Meteor Lake's NPU): its own hash; "taken" when
#            the engine says the NPU ran (a machine without the NPU: NOT TAKEN, the row proves nothing)
# -Tiny: also the tiny models of tools/make_tiny_deepseek41.cpp and make_tiny_inkling2.cpp (design 6.0a point 3: golden
#   rows on the laptop for models it lacks), made into %TEMP%\inferzero-golden-tiny (again when the generator's exe is
#   newer): DeepSeek-V4.1 as made and with Unsloth's types (--unsloth), Inkling 2 as made and with ggml-org's
#   (--ggml-org). Their kinds: base (a fixed 100-token id prompt in chunks of 32, their vocabulary has no text), short
#   and fusion. Needs bin\make_tiny_deepseek41.exe and bin\make_tiny_inkling2.exe (.\build.ps1 tools\make_tiny_*.cpp).
# Writes <Out>\results.tsv (model, kind, expect, hash, status, form, seconds, note) and prints each row; exit 1 when any
# row is DIFFERS (a path that must equal base does not), CHANGED (a hash unlike the baseline's), SHORT (it generated
# fewer than its 16 tokens: the end-of-text token came first, so less was checked), FAIL, ERROR, or, with -Baseline,
# MISSING (a row the baseline lacks), GONE (a baseline row of the models and kinds run that this run did not produce),
# a SKIP of a row the baseline has, or a default model not found in the HF cache. A depth run skipped (above the limit,
# a limit not known, a split that may not fit) is a SKIP row with its reason in the note: it is not silently absent.
# Every GPU run goes through bench\gpu_guard.ps1. The driver version and the commit are recorded: a baseline holds
# only for the build and driver it was made with. The runs see the defaults plus their own switch: the shell's ARC_*,
# INFERZERO_* and ZE_* variables are cleared for them (but ARC_DATA_DIR and ZE_AFFINITY_MASK) and put back after,
# their names in results.tsv's header. Windows PowerShell 5.1 and 7.
param(
  [string[]]$Models = @(),
  [string[]]$Kinds = @(),
  [string]$Baseline = "",
  [string]$Out = "",
  [int]$TimeoutS = 1500,
  [switch]$Long,
  [string[]]$DepthLengths = @(),
  [switch]$Tiny,
  [switch]$List
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
$guard = Join-Path $root "bench\gpu_guard.ps1"
$prompt = Join-Path $PSScriptRoot "gemm_golden_prompt.txt"
$allKinds = @("base", "short", "mtp", "slots", "host", "tp2", "tp3", "layer", "fusion", "option", "depth", "dflash", "dspark", "npu")
$depthShort = @(4, 512, 4096)
$depthLong = @(16384, 32768, 65536, 131072)
$depthSplit = @(512, 4096, 16384)  # (the lengths the splits run at; 16,384 with -Long only)
$DepthLengths = @($DepthLengths | ForEach-Object { $_ -split "," } | Where-Object { $_ })
foreach ($d in $DepthLengths) { if ($d -ne "limit" -and $d -notmatch '^\d+$') { throw "-DepthLengths: numbers or 'limit' ('$d')" } }
# (a comma list in one argument too: -Kinds base,host from cmd or a script)
$Kinds = @($Kinds | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$Models = @($Models | ForEach-Object { $_ -split "," } | Where-Object { $_ })
foreach ($k in $Kinds) { if ($allKinds -notcontains $k) { throw "unknown kind '$k' (kinds: $($allKinds -join ', '))" } }
if ($Kinds.Count -eq 0) { $Kinds = $allKinds }

# the default models: those of the laptop's test set found in the Hugging Face cache; one not found is said, and is a
# failure under -Baseline (a run with fewer models must not pass as the whole set)
$notFound = @()
if ($Models.Count -eq 0) {
  $hub = Join-Path $env:USERPROFILE ".cache\huggingface\hub"
  foreach ($n in @("Qwen3.5-4B-UD-Q4_K_XL.gguf", "Qwen3.5-9B-UD-Q4_K_XL.gguf", "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf",
                   "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "Inkling-2-Mini-UD-IQ4_XS.gguf")) {
    $f = Get-ChildItem -Path $hub -Recurse -Filter $n -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { $Models += $f.FullName } else { $notFound += $n; Write-Host "gemm_golden: model not found in the HF cache: $n" }
  }
}
# -Tiny: the tiny models, made once (again when the generator is newer than the file); no GPU
if ($Tiny) {
  $tdir = Join-Path $env:TEMP "inferzero-golden-tiny"
  New-Item -ItemType Directory -Force $tdir | Out-Null
  foreach ($t in @(@("make_tiny_deepseek41", "tiny-deepseek41.gguf", @()), @("make_tiny_deepseek41", "tiny-deepseek41-unsloth.gguf", @("--unsloth")),
                   @("make_tiny_inkling2", "tiny-inkling2.gguf", @()), @("make_tiny_inkling2", "tiny-inkling2-ggml-org.gguf", @("--ggml-org")))) {
    $exe = Join-Path $root "bin\$($t[0]).exe"
    if (-not (Test-Path $exe)) { throw "-Tiny: bin\$($t[0]).exe not built (.\build.ps1 tools\$($t[0]).cpp)" }
    $f = Join-Path $tdir $t[1]
    if (-not (Test-Path $f) -or (Get-Item $f).LastWriteTime -lt (Get-Item $exe).LastWriteTime) {
      $eap = $ErrorActionPreference
      $ErrorActionPreference = "Continue"
      $o = & $exe $f @($t[2]) 2>&1 | Out-String
      $ErrorActionPreference = $eap
      if ($LASTEXITCODE -ne 0 -or -not (Test-Path $f)) { throw "-Tiny: $($t[0]) $($t[2] -join ' ') failed: $o" }
    }
    $Models += $f
  }
}
if ($Models.Count -eq 0) { throw "no models: give -Models a.gguf,b.gguf" }

# the drafters in the Hugging Face cache (the first file of that name under a repository's folder), or ""
function Find-Hub([string]$repo, [string]$filter) {
  $d = Join-Path $env:USERPROFILE ".cache\huggingface\hub\$repo"
  if (-not (Test-Path $d)) { return "" }
  $f = Get-ChildItem -Path $d -Recurse -Filter $filter -ErrorAction SilentlyContinue | Select-Object -First 1
  return $(if ($f) { $f.FullName } else { "" })
}
# what a model is, from its file name (the test set's files): MoE, Inkling 2, an MTP block, a tiny model; its drafters
function Get-ModelKind([string]$m) {
  $n = [IO.Path]::GetFileName($m)
  $ink = $n -match "Inkling"
  $tiny = $n -match "^tiny-"
  $dfl = ""
  if (-not $tiny) {
    # (DFlash2 takes the drafter's folder: the one holding its model.safetensors)
    $s = $(if ($n -match "27B") { Find-Hub "models--z-lab--Qwen3.8-27B-DFlash2" "model.safetensors" }
           elseif ($n -match "35B-A3B") { Find-Hub "models--incoai--Qwen3.6-35B-A3B-DFlash2" "model.safetensors" } else { "" })
    if ($s) { $dfl = Split-Path $s -Parent }
  }
  return @{
    name = $n
    tiny = $tiny
    inkling = $ink
    moe = $ink -or ($n -match "A3B|A4B|Flash-Next|DeepSeek")
    mtp = (-not $ink) -and (-not $tiny) -and ($m -match "MTP|mtp")  # (the path: unsloth's MTP files say it in their folder's name)
    dflash = $dfl
    dspark = $(if ($ink -and -not $tiny) { Find-Hub "models--unsloth--Inkling-2-Mini-GGUF" "dspark-Inkling-2-Mini-*.gguf" } else { "" })
    npu = (-not $tiny) -and ($n -match "27B")  # (the NPU's setup: the 27B, runz --npu's "on")
  }
}
# the depth lengths this invocation runs (numbers, and "limit")
function Get-DepthLens {
  # ($script:Long: the switch. Get-Runs' own $long, the base prompt's arguments, has the same name in PowerShell,
  #  which ignores case: read there as $Long it was always "on", and every run listed the long lengths (2026-11-30).
  #  A script-level name a function reads must not match a local one in any casing)
  $lens = @($depthShort) + $(if ($script:Long) { @($depthLong) + @("limit") } else { @() })
  if ($DepthLengths.Count) { $lens = @($DepthLengths | ForEach-Object { if ($_ -eq "limit") { $_ } else { [int]$_ } }) }
  return , $lens
}
# the runs of one kind on one model: name, runz arguments (after the model), environment, expectation
function Get-Runs([hashtable]$mk, [string]$kind) {
  $long = @("--text-file", $prompt, "--chunk", "512", "--n", "16")
  # (a tiny model: no text vocabulary, so a fixed prompt of 100 ids below its 500-token vocabulary, in chunks of 32 so
  #  that it takes the prompt path several times; its kinds are base, short and fusion)
  if ($mk.tiny) {
    if (@("base", "short", "fusion") -notcontains $kind) { return , @() }
    $long = @("--tokens", ((0..99 | ForEach-Object { 3 + ($_ * 37) % 491 }) -join ","), "--chunk", "32", "--n", "16")
  }
  switch ($kind) {
    # (DFlash2's output must equal the MTP block's, the mtp row's of this run: verification's logits do not depend on
    #  the drafter (2026-12-01: the 27B and the 35B-A3B equal, with 11 and 12 drafts); taken when DFlash2 loaded and
    #  drafts were made, not on its load line alone; the Researcher's review)
    "dflash" { if ($mk.dflash) { return , @(@{ id = "dflash"; args = $long + @("--dflash", $mk.dflash); env = @{}; expect = "mtp"; taken = '(?s)DFlash2 drafter: .*MTP: [1-9][0-9]* drafts' }) } }
    "dspark" { if ($mk.dspark) { return , @(@{ id = "dspark"; args = $long + @("--dspark", $mk.dspark); env = @{}; expect = "-"; taken = 'MTP: [1-9][0-9]* drafts' }) } }
    # (the NPU takes chunks of 2,048 rows and more only: the fixed prompt's ~1,100 tokens in chunks of 512 set it up
    #  and never ran it, a row equal to base that proved nothing (2026-12-01). So 2,304 of the prompt's ids, made as a
    #  depth row's (Resolve-Depth), in one chunk; "taken" only when the engine says the NPU ran)
    "npu" { if ($mk.npu) { return , @(@{ id = "npu"; args = @("--chunk", "2304", "--n", "16", "--npu", "on"); env = @{}; expect = "-"; depth = 2304; n = 16; taken = 'ARC_NPU: [1-9][0-9]* NPU runs' }) } }
    "base" { return , @(@{ id = "base"; args = $long; env = @{}; expect = "-" }) }
    "short" {
      # (a tiny model: the base prompt's first 4 ids; with 1,2,3,4 tiny-deepseek41 wrote its end-of-text token after
      #  11 tokens, a SHORT row, 2026-12-01)
      $ids = $(if ($mk.tiny) { "3,40,77,114" } else { "1,2,3,4" })
      return , @(@{ id = "short"; args = @("--tokens", $ids, "--n", "16"); env = @{}; expect = "-" })
    }
    "mtp" { if ($mk.mtp) { return , @(@{ id = "mtp"; args = $long + @("--mtp"); env = @{}; expect = "-" }) } }
    "slots" { if (-not $mk.inkling) { return , @(@{ id = "slots"; args = @("--text-file", $prompt, "--slots-check", "--n", "16"); env = @{}; expect = "ok" }) } }
    "host" { if (-not $mk.moe) { return , @(@{ id = "host"; args = $long; env = @{ ARC_HOST_WEIGHTS_GB = "1" }; expect = "base" }) } }
    "tp2" { if (-not $mk.inkling) { return , @(@{ id = "tp2"; args = $long + @("--gpus", "2"); env = @{ ARC_TP_SIM = "1" }; expect = "-" }) } }
    "tp3" { if (-not $mk.inkling) { return , @(@{ id = "tp3"; args = $long + @("--gpus", "3"); env = @{ ARC_TP_SIM = "1" }; expect = "-" }) } }
    "layer" { if (-not $mk.inkling) { return , @(@{ id = "layer"; args = $long + @("--gpus", "2", "--split", "layer"); env = @{ ARC_TP_SIM = "1" }; expect = "base" }) } }
    "fusion" {
      $r = @()
      # (one row each: env, the switches that turn the fused form off (or the opt-in one on); form, what ARC_GEMM_PLAN=1
      #  shows when the form runs (a kernel or a -D option); on, where it must show: "base" for a form the row turns
      #  off (the base run takes it, the row must not), "row" for an opt-in form (the row must take it). A form that
      #  did not run proves nothing: the row's "form" column says "not taken" (the audit of 2026-11-28). "" form: not
      #  visible in the plan log)
      $sw = @()
      if (-not $mk.moe) {
        $sw += @(@(@{ ARC_H8_NORM = "0" }, '-> rmsnorm_h8r ', "base"), @(@{ ARC_H8_REUSE = "0" }, "", "base"),
                 @(@{ ARC_H8_SWI = "0" }, 'fused: [^|]*swiglu\+rot', "base"), @(@{ ARC_GEMV_GU = "1" }, '-DGU2', "row"),
                 @(@{ ARC_GDN_FUSE2 = "1" }, '-DGDN_FUSE2', "row"))
      }
      # (the DeltaNet conv + state update and the gates in the recurrence: every Qwen model, the 35B's too)
      if (-not $mk.inkling -and $mk.name -notmatch "deepseek") { $sw += , @(@{ ARC_GDN_FUSE = "0" }, '-DFUSE_GATES|-DCONV_UPD', "base") }
      # (Inkling's controller gain + forget + apply in one launch)
      if ($mk.inkling) { $sw += , @(@{ ARC_INK_FUSE = "0" }, '-> ink_ctrl_fused ', "base") }
      # (the experts without moe_rg: on the 35B every chunk then takes decode + GEMM (moe_gemm), which moe_rg says it
      #  equals bit for bit (engine_moe.h); Inkling's NVFP4 / IQ4_NL down layers take the per-tile kernels instead, so
      #  its row compares moe_rg with per tile, not with decode + GEMM; checked with ARC_GEMM_PLAN=1, 2026-11-28)
      if ($mk.moe) { $sw += , @(@{ ARC_MOE_RG_MIN = "1000000"; ARC_MOE_GEMM_MIN = "1" }, '-> moe_rg ', "base") }
      foreach ($s in $sw) {
        $e = $s[0]
        $id = "fusion " + (($e.Keys | Sort-Object | ForEach-Object { "$_=$($e[$_])" }) -join " ")
        $x = "base"
        # (Inkling without moe_rg: per tile, another kernel and other numbers than moe_rg (2026-11-28: DE5E8415DE35CD96
        #  against base 8C9B0CF29F635EFC), so its own hash, recorded, not a must-equal row; its KL is still to measure)
        if ($mk.inkling -and $e.ContainsKey("ARC_MOE_RG_MIN")) { $id += " (per tile)"; $x = "-" }
        $r += @{ id = $id; args = $long; env = $e; expect = $x; form = $s[1]; formOn = $s[2] }
      }
      # (not a fusion: command-list batching, a switch that must leave the numbers alone)
      if (-not $mk.moe) { $r += @{ id = "switch ARC_BATCH=64"; args = $long; env = @{ ARC_BATCH = "64" }; expect = "base" } }
      return , $r
    }
    "option" { if (-not $mk.moe) { return , @(@{ id = "option ARC_H8=0"; args = $long; env = @{ ARC_H8 = "0" }; expect = "-" }) } }
    "depth" {
      # (depth: the length, or "limit"; the tokens file is made just before the run, Resolve-Depth)
      $r = @()
      foreach ($L in (Get-DepthLens)) {
        $r += @{ id = "depth $L"; args = @("--n", "64"); env = @{}; expect = "-"; depth = $L; n = 64 }
        if (-not $mk.inkling -and ($depthSplit -contains $L) -and ($L -ne 16384 -or $script:Long -or $DepthLengths.Count)) {
          $r += @{ id = "depth $L tp2"; args = @("--n", "64", "--gpus", "2"); env = @{ ARC_TP_SIM = "1" }; expect = "-"; depth = $L; n = 64 }
          $r += @{ id = "depth $L tp3"; args = @("--n", "64", "--gpus", "3"); env = @{ ARC_TP_SIM = "1" }; expect = "-"; depth = $L; n = 64 }
          $r += @{ id = "depth $L layer"; args = @("--n", "64", "--gpus", "2", "--split", "layer"); env = @{ ARC_TP_SIM = "1" }; expect = "depth $L"; depth = $L; n = 64 }
        }
      }
      return , $r
    }
  }
  return , @()
}

if ($List) {
  foreach ($m in $Models) {
    $mk = Get-ModelKind $m
    foreach ($k in $Kinds) { foreach ($r in (Get-Runs $mk $k)) { "{0}`t{1}`t{2}" -f $mk.name, $r.id, $r.expect } }
  }
  return
}
if (-not (Test-Path $runz)) { throw "bin\runz.exe not found: build it first (.\build.ps1 zero\runz.cpp zero\serverz.cpp)" }
if (-not $Out) { $Out = Join-Path $env:TEMP ("inferzero-golden\" + (Get-Date -Format "yyyyMMdd-HHmmss")) }
New-Item -ItemType Directory -Force $Out | Out-Null
# (a full path once: [IO.File] resolves a relative one against the process's folder, not PowerShell's)
$Out = (Resolve-Path -LiteralPath $Out).Path

# the build and the driver the hashes belong to
$commit = ""
try { $commit = (& git -C $root rev-parse --short HEAD 2>$null) } catch {}
$driver = ""
try {
  $driver = (Get-CimInstance Win32_VideoController -ErrorAction Stop | Where-Object { $_.Name -match "Intel" } |
             ForEach-Object { "$($_.Name) $($_.DriverVersion)" }) -join "; "
} catch {}
$base = @{}
$baseNote = @{}  # (a row's note in the baseline: the limit row's length)
if ($Baseline) {
  foreach ($l in (Get-Content -Encoding UTF8 $Baseline)) {
    if ($l.StartsWith("#") -or $l.StartsWith("model`t")) { continue }
    $v = $l -split "`t"
    # (a baseline's SKIP row has no hash: as absent, so this run's row of it is MISSING, not compared with "-")
    if ($v.Count -ge 5 -and $v[4] -eq "SKIP") { continue }
    if ($v.Count -ge 4) { $base[$v[0] + "|" + $v[1]] = $v[3] }
    if ($v.Count -ge 8) { $baseNote[$v[0] + "|" + $v[1]] = $v[7] }
  }
}
$rows = New-Object System.Collections.ArrayList
$produced = New-Object System.Collections.Generic.HashSet[string]
$skipped = New-Object System.Collections.Generic.HashSet[string]  # (depth runs skipped on purpose: not GONE)
$bad = 0
$notTaken = 0
$baseLog = ""
function Get-Sha([string]$f) { if (Test-Path $f) { return (Get-FileHash -Algorithm SHA256 $f).Hash.Substring(0, 16) } return "" }

# ---- the depth kind's prompts and limit, per model (cached)
$depthIds = @{}
$depthLimit = @{}
$depthDev = @{}  # (the device's bytes, --list-models' memory.device: a split's fit at 16,384)
# the fixed prompt's token ids (runz --dump-ids: the vocabulary only, no GPU), split into the BOS the model puts first (or
# none) and the text's own ids, which are repeated
function Get-DepthIds([string]$m) {
  if ($depthIds.ContainsKey($m)) { return $depthIds[$m] }
  $f1 = Join-Path $Out "ids-text.txt"
  $f2 = Join-Path $Out "ids-a.txt"
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  & $runz $m --text-file $prompt --dump-ids $f1 2>&1 | Out-Null
  & $runz $m "a" --dump-ids $f2 2>&1 | Out-Null
  $ErrorActionPreference = $eap
  if (-not (Test-Path $f1) -or -not (Test-Path $f2)) { throw "runz --dump-ids gave no ids for $m" }
  $ids = @(([IO.File]::ReadAllText($f1)).Trim() -split "," | ForEach-Object { [int]$_ })
  $one = @(([IO.File]::ReadAllText($f2)).Trim() -split "," | ForEach-Object { [int]$_ })
  # (a model that puts a BOS first: the one-word text gives it too, before the word; it is kept once, not repeated)
  $bos = @()
  if ($one.Count -ge 2 -and $one[0] -eq $ids[0]) { $bos = @($ids[0]); $ids = @($ids[1..($ids.Count - 1)]) }
  Remove-Item $f1, $f2 -ErrorAction SilentlyContinue
  $v = @{ bos = $bos; body = $ids }
  $depthIds[$m] = $v
  return $v
}
# the limit: the context --ctx auto gives the model on this GPU (serverz --list-models' ctx for the file), less the 64
# generated tokens and 16; 0 when it is not known
function Get-DepthLimit([string]$m) {
  if ($depthLimit.ContainsKey($m)) { return $depthLimit[$m] }
  $serverz = Join-Path $root "bin\serverz.exe"
  $lim = 0
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS 600 -- $serverz --list-models 2>$null | Out-String
    # (the JSON only: gpu_guard prints its own lines before and after it, "gpu_guard: exit code 0")
    $i = $o.IndexOf("[{")
    $k = $o.LastIndexOf("}]")
    if ($i -ge 0 -and $k -gt $i) {
      # (two steps: Windows PowerShell 5.1's ConvertFrom-Json sends the whole array down a pipeline as one object)
      $list = $o.Substring($i, $k + 2 - $i) | ConvertFrom-Json
      $e = @($list | ForEach-Object { $_ } | Where-Object { $_.file -eq [IO.Path]::GetFileName($m) }) | Select-Object -First 1
      if ($e -and $e.ctx) { $lim = [int]$e.ctx - 64 - 16 }
      if ($e -and $e.memory -and $e.memory.device) { $depthDev[$m] = [double]$e.memory.device }
    }
  } catch { $lim = 0 }
  $ErrorActionPreference = $eap
  $depthLimit[$m] = $lim
  return $lim
}
# a depth run's length (the limit resolved) and its tokens file; 0 when the run is skipped, the reason in
# $script:skipWhy (a SKIP row)
function Resolve-Depth([string]$m, [hashtable]$r) {
  $L = $r.depth
  $script:skipWhy = ""
  $script:skipBad = $false  # (a skip that is a failure: the limit not known)
  if ($L -eq "limit") {
    $L = Get-DepthLimit $m
    if ($L -le 0) { $script:skipWhy = "the limit is not known (serverz --list-models gave none)"; $script:skipBad = $true; return 0 }
    # (run already only when this invocation runs that length too: -DepthLengths limit alone runs it)
    if ((Get-DepthLens) -contains $L) { $script:skipWhy = "the limit is $L, run already as depth $L"; return 0 }
  } elseif ($L -gt 4096) {
    $lim = Get-DepthLimit $m
    if ($lim -le 0) { $script:skipWhy = "the limit is not known (serverz --list-models gave none)"; $script:skipBad = $true; return 0 }
    if ($L -gt $lim) { $script:skipWhy = "above the limit ($lim)"; return 0 }
  }
  $v = Get-DepthIds $m
  $n = [int]$L - $v.bos.Count
  $sb = New-Object System.Text.StringBuilder
  foreach ($b in $v.bos) { [void]$sb.Append("$b,") }
  # (the prompt ends where the fixed text ends, mid-sentence, so the model writes on: cut from the front, the 27B's
  #  4-token prompt was a whole phrase and it stopped after 45 of its 64 tokens, SHORT, 2026-11-30)
  $c = $v.body.Count
  $start = ($c - ($n % $c)) % $c
  for ($i = 0; $i -lt $n; ++$i) { [void]$sb.Append($v.body[($start + $i) % $c]); if ($i -lt $n - 1) { [void]$sb.Append(",") } }
  $f = Join-Path $Out "ids-$L.txt"
  [IO.File]::WriteAllText($f, $sb.ToString(), (New-Object Text.UTF8Encoding $false))
  return [int]$L
}

# (every run sees the defaults plus its own switch only: the ARC_* / INFERZERO_* / ZE_* variables of the caller's
#  shell are saved, cleared for the runs and put back at the end, so a golden "base" can't be a non-default path.
#  Kept: ARC_DATA_DIR, where gpu_guard and the engine find the GPU hang marker, and ZE_AFFINITY_MASK, the GPU chosen)
$keep = @("ARC_DATA_DIR", "ZE_AFFINITY_MASK")
$saved = @{}
foreach ($v in @(Get-ChildItem Env: | Where-Object { $_.Name -match "^(ARC_|INFERZERO_|ZE_)" })) {
  if ($keep -contains $v.Name) { continue }
  $saved[$v.Name] = $v.Value
  Remove-Item "Env:$($v.Name)"
}
$cleared = @($saved.Keys | Sort-Object) -join " "
$kept = @($keep | Where-Object { Test-Path "Env:$_" }) -join " "
# a depth run skipped: a SKIP row with its reason (audit 2026-11-30 #4: a skip used to leave no row at all, so a failed
# serverz --list-models dropped the limit and the 16,384 splits without a word in results.tsv). Not ok when the skip
# is a failure ($isBad: the limit not known) or, under -Baseline, when the baseline has the row
function Add-Skip([hashtable]$mk, [hashtable]$r, [string]$why, [bool]$isBad) {
  $key = $mk.name + "|" + $r.id
  [void]$skipped.Add($key)
  $line = "{0}`t{1}`t{2}`t-`tSKIP`t-`t0`t{3}" -f $mk.name, $r.id, $r.expect, $why
  [void]$rows.Add($line)
  Write-Host $line
  if ($isBad -or $base.ContainsKey($key)) { $script:bad++ }
}
try {
foreach ($m in $Models) {
  $mk = Get-ModelKind $m
  $baseHash = ""
  $mtpHash = ""
  $baseLog = ""
  $depthHash = @{}
  $depthGib = @{}  # (each one-GPU depth run's GPU buffers, GiB)
  # (base first: the kinds that must equal it compare with this run's)
  # (in the kinds' own order whatever -Kinds says: mtp before dflash, which must equal it)
  $order = @("base") + @($allKinds | Where-Object { $_ -ne "base" -and $Kinds -contains $_ })
  foreach ($k in $order) {
    if ($k -eq "base" -and $Kinds -notcontains "base" -and -not ($Kinds | Where-Object { @("host", "layer", "fusion") -contains $_ })) { continue }
    foreach ($r in (Get-Runs $mk $k)) {
      $tag = ($mk.name + "_" + $r.id) -replace '[^A-Za-z0-9_.=-]', '_'
      $dump = Join-Path $Out "$tag.bin"
      $log = Join-Path $Out "$tag.log"
      $a = @($m) + $r.args
      $tmo = $TimeoutS
      $note = "-"  # (the limit row: the length it resolved to)
      if ($r.ContainsKey("depth")) {
        # (a split at 16,384 under ARC_TP_SIM: every shard on the one GPU, so only where it fits; judged from the one-GPU
        #  run of the same length: its GPU buffers and a quarter more for each further shard's parts held whole, so
        #  x 1.25 for 2 GPUs (tp2, layer), x 1.5 for 3 (audit 2026-11-30 #7))
        if ($r.env.ContainsKey("ARC_TP_SIM") -and $r.depth -eq 16384) {
          $null = Get-DepthLimit $m
          $one = $depthGib["depth 16384"]
          $dev = $(if ($depthDev.ContainsKey($m)) { $depthDev[$m] / 1GB } else { 0 })
          $ng = [int]$r.args[[array]::IndexOf($r.args, "--gpus") + 1]
          $fit = 1 + 0.25 * ($ng - 1)
          if (-not $one -or $dev -le 0 -or $one * $fit -gt $dev - 1) {
            $why = "may not fit one GPU's memory under ARC_TP_SIM (one GPU {0} GiB x {1} against {2:N2} GiB less 1)" -f $(if ($one) { $one } else { "?" }), $fit, $dev
            Add-Skip $mk $r $why ($dev -le 0)  # (no device size: serverz --list-models failed, a failure)
            continue
          }
        }
        $L = Resolve-Depth $m $r
        if ($L -le 0) { Add-Skip $mk $r $script:skipWhy $script:skipBad; continue }
        if ($r.depth -eq "limit") { $note = "length $L" }
        $a += @("--tokens-file", (Join-Path $Out "ids-$L.txt"))
        # (a long prompt: about 20 tokens a second at least, the 27B's 163,840 near the end of its context)
        $tmo = [math]::Max($TimeoutS, 600 + [int]($L / 20))
      }
      # (a row that turns a fused form off runs only where that form is on, the base run having taken it: elsewhere it
      #  equals base and proves nothing (the night of 2026-12-01: ARC_H8_NORM=0 on the 9B and the 27B, ARC_H8_SWI=0 on
      #  the 27B, not the laptop's default there). A SKIP with that reason, not a failure; the Researcher's review)
      if ($r.ContainsKey("form") -and $r.form -and $r.formOn -eq "base" -and $baseLog) {
        $planBase = (($baseLog -split "`r?`n") | Where-Object { $_ -match 'gemm-plan:' }) -join "`n"
        if ($planBase -notmatch $r.form) {
          Add-Skip $mk $r "the form is not on for this model on this GPU (the base run did not take it): nothing to switch off" $false
          continue
        }
      }
      if ($r.id -ne "slots") { $a += @("--dump-logits", $dump) }
      if (Test-Path $dump) { Remove-Item $dump }  # (a dump left by an earlier run must not pass for this run's)
      # (the base and fusion rows log their kernels (ARC_GEMM_PLAN=1, logging only: the logits are the same), so a
      #  fusion row can show whether its form ran)
      $plan = $r.id -eq "base" -or $r.ContainsKey("form")
      if ($plan) { $env:ARC_GEMM_PLAN = "1" }
      foreach ($e in $r.env.Keys) { Set-Item "Env:$e" $r.env[$e] }
      $t0 = Get-Date
      # (Windows PowerShell 5.1 with "Stop" ends the script at a child's first stderr line: "Continue" for the run, so
      #  a failed run is an ERROR row, not the end of the test. -ExecutionPolicy Bypass: a pwsh 7 caller's 5.1 child
      #  would otherwise refuse gpu_guard.ps1 where 5.1's policy is Restricted)
      $eap = $ErrorActionPreference
      $ErrorActionPreference = "Continue"
      $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $tmo -- $runz @a 2>&1 | Out-String
      $code = $LASTEXITCODE
      $ErrorActionPreference = $eap
      foreach ($e in $r.env.Keys) { Remove-Item "Env:$e" -ErrorAction SilentlyContinue }
      if ($plan) { Remove-Item Env:ARC_GEMM_PLAN -ErrorAction SilentlyContinue }
      if ($r.id -eq "base") { $baseLog = $o }
      # (did the form run: "taken", "NOT TAKEN" (equal to base proves nothing then), "-" (no form, or none visible))
      $form = "-"
      if ($r.ContainsKey("form") -and $r.form) {
        # (the plan's lines only: a start-up line (a spill warning) names the build options of kernels compiled but not
        #  run, -DCONV_UPD with ARC_GDN_FUSE=0 for one)
        $planOnly = { param($s) (($s -split "`r?`n") | Where-Object { $_ -match 'gemm-plan:' }) -join "`n" }
        $inBase = (& $planOnly $baseLog) -match $r.form
        $inRow = (& $planOnly $o) -match $r.form
        $form = $(if ($r.formOn -eq "row") { if ($inRow) { "taken" } else { "NOT TAKEN" } }
                  else { if ($inBase -and -not $inRow) { "taken" } else { "NOT TAKEN" } })
      }
      # (a drafter's or the NPU's row: did its path run, from its own start line)
      if ($r.ContainsKey("taken")) { $form = $(if ($o -match $r.taken) { "taken" } else { "NOT TAKEN" }) }
      $sec = [math]::Round(((Get-Date) - $t0).TotalSeconds)
      [IO.File]::WriteAllText($log, $o, (New-Object Text.UTF8Encoding $false))
      $hash = ""
      $status = "rec"
      if ($r.id -eq "slots") {
        $ok = ($code -eq 0) -and -not ($o -match "MISMATCH")
        $hash = $(if ($ok) { "ok" } else { "mismatch" })
        $status = $(if ($ok) { "ok" } else { "FAIL" })
      } else {
        $hash = Get-Sha $dump
        # (a run that stopped at the end-of-text token before its 16 tokens checked less than it says: SHORT, not ok.
        #  The fixed prompt ends mid-sentence so that the models write on; the 27B and 35B stopped at once otherwise)
        $gen = -1
        if ($o -match "generation: (\d+) tokens") { $gen = [int]$Matches[1] }
        # (no such line: what was generated is unknown, so the run proves nothing: ERROR)
        $want = $(if ($r.ContainsKey("n")) { $r.n } else { 16 })
        if (-not $hash -or $code -ne 0 -or $gen -lt 0) { $status = "ERROR" }
        elseif ($gen -lt $want) { $status = "SHORT" }
        elseif ($r.expect -eq "base") { $status = $(if ($hash -eq $baseHash) { "ok" } else { "DIFFERS" }) }
        elseif ($r.expect -eq "mtp") {
          # (the mtp row of this run, when it ran: else recorded, compared with the baseline only)
          if ($mtpHash) { $status = $(if ($hash -eq $mtpHash) { "ok" } else { "DIFFERS" }) } else { $note = "no mtp row in this run to equal" }
        }
        elseif ($r.expect -like "depth *") {
          # (a split at depth that must equal the same length on one GPU)
          $status = $(if ($depthHash.ContainsKey($r.expect) -and $hash -eq $depthHash[$r.expect]) { "ok" } else { "DIFFERS" })
        }
      }
      if ($r.id -eq "base" -and $status -ne "ERROR") { $baseHash = $hash }
      if ($r.id -eq "mtp" -and $status -ne "ERROR") { $mtpHash = $hash }
      if ($r.id -like "depth *" -and $r.expect -eq "-" -and $status -ne "ERROR") { $depthHash[$r.id] = $hash }
      if ($r.id -match '^depth \d+$' -and $o -match 'GPU buffers ([\d.]+) GiB') { $depthGib[$r.id] = [double]$Matches[1] }
      $key = $mk.name + "|" + $r.id
      [void]$produced.Add($key)
      if ($Baseline -and -not $base.ContainsKey($key) -and $status -ne "ERROR") {
        $status = "MISSING"  # (a row the baseline does not have: nothing to compare it with)
      } elseif ($base.ContainsKey($key) -and $status -ne "ERROR" -and $status -ne "FAIL") {
        if ($base[$key] -ne $hash) { $status = "CHANGED" } elseif ($status -eq "rec") { $status = "ok" }
      }
      # (a CHANGED limit row whose length moved (another driver, other free memory) says both: explainable, not a bug)
      if ($status -eq "CHANGED" -and $baseNote.ContainsKey($key) -and $baseNote[$key] -ne $note) { $note += " (baseline: $($baseNote[$key]))" }
      if (@("DIFFERS", "CHANGED", "FAIL", "ERROR", "SHORT", "MISSING") -contains $status) { $bad++ }
      if ($form -eq "NOT TAKEN") { $notTaken++ }
      $line = "{0}`t{1}`t{2}`t{3}`t{4}`t{5}`t{6}`t{7}" -f $mk.name, $r.id, $r.expect, $hash, $status, $form, $sec, $note
      [void]$rows.Add($line)
      Write-Host $line
      if (Test-Path $dump) { Remove-Item $dump }  # (the logits are large; the hash is what is kept)
    }
  }
}
} finally {
  foreach ($n in $saved.Keys) { Set-Item "Env:$n" $saved[$n] }  # (the caller's shell as it was)
}
# (the baseline's rows this run did not produce: GONE, for the models and kinds this run covers; a row's kind is the
#  first word of its id, "switch" being the fusion kind's)
if ($Baseline) {
  $names = @($Models | ForEach-Object { [IO.Path]::GetFileName($_) })
  foreach ($key in @($base.Keys | Sort-Object)) {
    if ($produced.Contains($key) -or $skipped.Contains($key)) { continue }
    $mn = ($key -split '\|', 2)[0]; $id = ($key -split '\|', 2)[1]
    $kind = ($id -split ' ')[0]
    if ($kind -eq "switch") { $kind = "fusion" }
    # (a baseline made with -Long: its long depth rows are not GONE from a run without it)
    if ($kind -eq "depth" -and -not $Long -and -not $DepthLengths.Count -and $depthShort -notcontains ($id -split ' ')[1]) { continue }
    # (-DepthLengths: only those lengths were asked for)
    if ($kind -eq "depth" -and $DepthLengths.Count -and $DepthLengths -notcontains ($id -split ' ')[1]) { continue }
    if ($names -notcontains $mn -or $Kinds -notcontains $kind) { continue }
    $line = "{0}`t{1}`t-`t{2}`tGONE`t-`t0`t-" -f $mn, $id, $base[$key]
    [void]$rows.Add($line); Write-Host $line; $bad++
  }
  foreach ($n in $notFound) { Write-Host "gemm_golden: $n not run (not in the HF cache): not ok under -Baseline"; $bad++ }
}
$head = @("# tests/gemm_golden.ps1, $(Get-Date -Format 'yyyy-MM-dd HH:mm'), commit $commit", "# driver: $driver",
          "# cleared for the runs: $(if ($cleared) { $cleared } else { '-' }); kept: $(if ($kept) { $kept } else { '-' })",
          "# baseline: $(if ($Baseline) { $Baseline } else { '-' })$(if ($notFound.Count) { '; models not found: ' + ($notFound -join ' ') })",
          "model`tkind`texpect`thash`tstatus`tform`tseconds`tnote")
$res = Join-Path $Out "results.tsv"
[IO.File]::WriteAllText($res, (($head + $rows) -join "`n") + "`n", (New-Object Text.UTF8Encoding $false))
Write-Host "gemm_golden: $($rows.Count) runs, $bad not ok, $notTaken rows whose form or path did not run (no proof); $res"
if ($bad -gt 0) { exit 1 }
