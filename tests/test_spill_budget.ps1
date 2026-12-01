# The spill budget (docs/spills.md, "The rule"): per model and card in tests/spill_budget.txt, the kernel forms that
# spill on this GPU's driver today, each with its bytes a thread. A new spilling form, or one that spills more, fails.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_spill_budget.ps1 [-Models a.gguf,b.gguf]
#       [-Budget <file>] [-TimeoutS 1800] [-AllowNone] [-Write]
# Per model, one run through bench\gpu_guard.ps1: runz MODEL --spill-scan (the load, passes of 1-8, 9, 16, 512 rows and
# the chunk, a token, drafting where the model has it, two slots batched, the chunk and a token from position 20,000),
# which prints every kernel form it created with the driver's spill bytes (zeKernelGetProperties' spillMemSize).
# A row is a model file, a card (the GPU's OpenCL name and PCI id as runz prints them, "NAME 0xID", as
# tests/launch_budget.txt), a kernel, its build options and its spill bytes. Each spilling form is compared:
#   NEW     a form that spills and has no row: the test fails (exit 1). Fit it, or add its row with the reason
#   OVER    more bytes than its row: the test fails
#   UNDER   fewer bytes than its row: a gain. Lower the row in the same commit (the test passes and says so)
#   GONE    a row whose form spilled nothing or was not created this run: remove the row in the same commit (passes)
#   ok      equal
# A row whose kernel is "-" says the model was scanned on that card (its other rows are every form that spills): a
# model that spills nothing has that row alone, so it is checked, not skipped.
# -Write prints the rows of this run's spilling forms, in the file's format, for a new card or after a fix (no compare).
# A model not in the Hugging Face cache, or with no row for this card, is said and skipped (its spilling forms printed).
# A run that checked no model is NOTHING CHECKED and fails, but with -AllowNone. The expert path is pinned
# (ARC_XSPLIT=0) and the shell's ARC_*, INFERZERO_* and ZE_* variables are cleared for the runs (but ARC_DATA_DIR and
# ZE_AFFINITY_MASK) and put back after, as tests\test_launch_budget.ps1 does. Windows PowerShell 5.1 and 7.
param(
  [string[]]$Models = @(),
  [string]$Budget = "",
  [int]$TimeoutS = 1800,
  [switch]$AllowNone,
  [switch]$Write
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
$guard = Join-Path $root "bench\gpu_guard.ps1"
if (-not $Budget) { $Budget = Join-Path $PSScriptRoot "spill_budget.txt" }
if (-not (Test-Path $runz)) { throw "no bin\runz.exe: build it first (.\build.ps1 zero\runz.cpp zero\serverz.cpp)" }
$Models = @($Models | ForEach-Object { $_ -split "," } | Where-Object { $_ })

# the budget's rows: model file, card, kernel, build options, spill bytes, why (free text)
$rows = @()
foreach ($l in (Get-Content $Budget -Encoding UTF8)) {
  if ($l -match '^\s*(#|$)') { continue }
  $c = $l -split "`t"
  if ($c.Count -lt 5) { throw "spill_budget.txt: a row with fewer than 5 columns: $l" }
  $rows += [pscustomobject]@{ model = $c[0]; card = $c[1]; kernel = $c[2]; opts = $c[3]; spill = [int]$c[4]; seen = $false }
}

# the models: those given, else every model file named in the budget, found in the Hugging Face cache
if ($Models.Count -eq 0) {
  $hub = Join-Path $env:USERPROFILE ".cache\huggingface\hub"
  foreach ($n in @($rows | ForEach-Object { $_.model } | Select-Object -Unique)) {
    $f = Get-ChildItem -Path $hub -Recurse -Filter $n -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { $Models += $f.FullName } else { Write-Host "spill_budget: model not found in the HF cache, skipped: $n" }
  }
}
if ($Models.Count -eq 0) { throw "no models: give -Models a.gguf,b.gguf" }

function Invoke-Runz([string[]]$a) {
  # (5.1 with "Stop" ends the script at a child's first stderr line: "Continue" for the run)
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $TimeoutS -- $runz @a 2>&1 | Out-String
  $script:code = $LASTEXITCODE
  $ErrorActionPreference = $eap
  return $o
}

$keep = @("ARC_DATA_DIR", "ZE_AFFINITY_MASK")
$saved = @{}
foreach ($v in @(Get-ChildItem Env: | Where-Object { $_.Name -match "^(ARC_|INFERZERO_|ZE_)" })) {
  if ($keep -contains $v.Name) { continue }
  $saved[$v.Name] = $v.Value
  Remove-Item "Env:$($v.Name)"
}
$bad = 0
$under = 0
$gone = 0
$errors = 0
$checked = 0
try {
  $env:ARC_XSPLIT = "0"
  foreach ($m in $Models) {
    $name = [IO.Path]::GetFileName($m)
    $o = Invoke-Runz @($m, "--spill-scan")
    $c = $script:code
    $card = if ($o -match 'kernels compiled by OpenCL platform "[^"]*" \((.+?), driver [^,)]+, PCI id (0x[0-9a-fA-F]+)\)') {
      "$($matches[1].Trim()) $($matches[2].ToLower())"
    } else { "" }
    # (spill-scan: NAME | spill N | private P | load or forward | OPTIONS)
    $forms = @()
    foreach ($mm in [regex]::Matches($o, '(?m)^spill-scan: (\S+) \| spill (\d+) \| private (\d+) \| (\w+) \| (.*?)\r?$')) {
      $forms += [pscustomobject]@{ kernel = $mm.Groups[1].Value; spill = [int]$mm.Groups[2].Value; opts = $mm.Groups[5].Value.Trim() }
    }
    $summary = $o -match '(?m)^spill-scan: \d+ kernel forms'
    if ($c -ne 0 -or -not $summary -or $forms.Count -eq 0 -or -not $card) {
      Write-Host "ERROR    $name : the scan failed (exit $c), printed no forms or no GPU name"
      $errors++
      continue
    }
    foreach ($nr in [regex]::Matches($o, '(?m)^spill-scan: not reached: (.*?)\r?$')) { Write-Host "         $name : not reached: $($nr.Groups[1].Value)" }
    # (the depth pass's values, the caches zeroed first: a non-finite logit there is said, the scan still counts)
    foreach ($nf in [regex]::Matches($o, '(?m)^spill-scan: (depth pass: .*?)\r?$')) { Write-Host "         $name : $($nf.Groups[1].Value)" }
    $spilling = @($forms | Where-Object { $_.spill -gt 0 })
    if ($Write) {
      foreach ($f in $spilling) { Write-Host ("{0}`t{1}`t{2}`t{3}`t{4}`t-" -f $name, $card, $f.kernel, $f.opts, $f.spill) }
      Write-Host ("{0}`t{1}`t-`t-`t0`tthe model on this card: every form above, none other spills" -f $name, $card)
      continue
    }
    $mine = @($rows | Where-Object { $_.model -eq $name -and $_.card -eq $card })
    if ($mine.Count -eq 0) {
      Write-Host "skipped  $name : no row for this card ($card); $($forms.Count) forms, $($spilling.Count) spill (-Write prints their rows)"
      continue
    }
    $checked++
    foreach ($f in $spilling) {
      $r = $mine | Where-Object { $_.kernel -eq $f.kernel -and $_.opts -eq $f.opts } | Select-Object -First 1
      if (-not $r) { $st = "NEW"; $bad++ }
      else {
        $r.seen = $true
        $st = if ($f.spill -gt $r.spill) { "OVER" } elseif ($f.spill -lt $r.spill) { "UNDER" } else { "ok" }
        if ($st -eq "OVER") { $bad++ }
        if ($st -eq "UNDER") { $under++ }
      }
      $rowb = if ($r) { ", row $($r.spill)" } else { "" }
      Write-Host ("{0,-8} {1} : {2} spills {3} bytes{4} [{5}]" -f $st, $name, $f.kernel, $f.spill, $rowb, $f.opts)
    }
    foreach ($r in @($mine | Where-Object { -not $_.seen -and $_.kernel -ne "-" })) {
      $gone++
      Write-Host ("GONE     {0} : {1} no longer spills (or was not built) [{2}]" -f $name, $r.kernel, $r.opts)
    }
  }
} finally {
  Remove-Item Env:ARC_XSPLIT -ErrorAction SilentlyContinue
  foreach ($n in $saved.Keys) { Set-Item "Env:$n" $saved[$n] }  # (the caller's shell as it was)
}
if ($Write) { exit 0 }
if ($under -or $gone) { Write-Host "spill_budget: $under form(s) below their rows, $gone row(s) gone: lower or remove them in tests\spill_budget.txt in this commit" }
Write-Host "spill_budget: $checked model(s) checked, $bad new or over, $under under, $gone gone, $errors errors"
if ($checked -eq 0 -and $errors -eq 0) {
  if ($AllowNone) { Write-Host "spill_budget: no model checked (-AllowNone)" }
  else { Write-Host "NOTHING CHECKED: no model had a row for this card; -AllowNone for a card without rows"; exit 1 }
}
if ($bad -or $errors) { exit 1 }
exit 0
