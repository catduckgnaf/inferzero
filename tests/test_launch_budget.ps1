# The launch budget (docs/design-shared-gemm.md 3.7 and 3.16; docs/gemm-inventory.md table G): per model in
# tests/launch_budget.txt, the kernel launches of one generated token and of one 512-row prompt chunk must not grow.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_launch_budget.ps1 [-Models a.gguf,b.gguf]
#       [-Budget <file>] [-TimeoutS 1200] [-AllowNone]
# Per model, two runs through bench\gpu_guard.ps1, as table G measured them:
#   a token  ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 32: "launches: N per token"
#   a chunk  runz --bench-pp 512 --n 1 --prof: the launches of the profile's table (the last profiled prompt pass)
# A row is a model file and a card: the GPU's OpenCL name and PCI device id, as runz prints them ("kernels compiled by
# ... (NAME, driver D, PCI id 0xID)"), written "NAME 0xID": one OpenCL name covers several iGPUs (the 125H's, Arrow
# Lake H's, the 140T's), so the id keeps a card from being compared with another's rows (audit 2026-11-30 #3).
# The expert path is pinned for every run: ARC_XSPLIT=0, so a streamed MoE model's token count does not move with the
# expert cache's hits (the split token's extra launches); a model whose experts are all resident is unchanged by it.
# Each count is compared with its row:
#   OVER    above the row: a launch was added. The test fails (exit 1)
#   UNDER   below the row: a gain. The row is to be lowered in the same commit (the test passes and says so)
#   ok      equal
# A model whose file is not in the Hugging Face cache, or that has no row for this card, is said and skipped (its
# counts are printed, to add a row). The gap to the floor (a token) is printed too. A run that checked no model at all
# (every model skipped: none found, or the GPU's name changed with a driver and no row matches) is NOTHING CHECKED and
# fails, but with -AllowNone (a contributor's card that has no rows yet: its counts are printed to add them).
# The runs see the defaults: the shell's ARC_*, INFERZERO_* and ZE_* variables are cleared for them (but ARC_DATA_DIR
# and ZE_AFFINITY_MASK) and put back after, as tests\gemm_golden.ps1 does. Windows PowerShell 5.1 and 7.
param(
  [string[]]$Models = @(),
  [string]$Budget = "",
  [int]$TimeoutS = 1200,
  [switch]$AllowNone
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
$guard = Join-Path $root "bench\gpu_guard.ps1"
if (-not $Budget) { $Budget = Join-Path $PSScriptRoot "launch_budget.txt" }
if (-not (Test-Path $runz)) { throw "no bin\runz.exe: build it first (.\build.ps1 zero\runz.cpp zero\serverz.cpp)" }
$Models = @($Models | ForEach-Object { $_ -split "," } | Where-Object { $_ })

# the budget's rows: model file, card, launches a token, floor a token, launches a chunk, floor a chunk, ways
$rows = @()
foreach ($l in (Get-Content $Budget -Encoding UTF8)) {
  if ($l -match '^\s*(#|$)') { continue }
  $c = $l -split "`t"
  if ($c.Count -lt 7) { throw "launch_budget.txt: a row with fewer than 7 columns: $l" }
  $rows += [pscustomobject]@{ model = $c[0]; card = $c[1]; tok = [int]$c[2]; floor = $c[3]; chunk = [int]$c[4]; ways = $c[6] }
}

# the models: those given, else every model file named in the budget, found in the Hugging Face cache
if ($Models.Count -eq 0) {
  $hub = Join-Path $env:USERPROFILE ".cache\huggingface\hub"
  foreach ($n in @($rows | ForEach-Object { $_.model } | Select-Object -Unique)) {
    $f = Get-ChildItem -Path $hub -Recurse -Filter $n -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { $Models += $f.FullName } else { Write-Host "launch_budget: model not found in the HF cache, skipped: $n" }
  }
}
if ($Models.Count -eq 0) { throw "no models: give -Models a.gguf,b.gguf" }

# one guarded runz run; its output as text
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
$over = 0
$under = 0
$errors = 0
$checked = 0
try {
  $env:ARC_XSPLIT = "0"  # (the pinned expert path, above; put back with the rest after)
  foreach ($m in $Models) {
    $name = [IO.Path]::GetFileName($m)
    $env:ARC_LAUNCH_STATS = "1"
    $o1 = Invoke-Runz @($m, "--bench-pp", "512", "--n", "32")
    $c1 = $script:code
    Remove-Item Env:ARC_LAUNCH_STATS -ErrorAction SilentlyContinue
    $o2 = Invoke-Runz @($m, "--bench-pp", "512", "--n", "1", "--prof")
    $c2 = $script:code
    # (the platform's name has parentheses of its own, "Intel(R) OpenCL Graphics": the device's follow its closing quote)
    # (no PCI id printed, an older runz: no card, an error below, rather than a row of another iGPU)
    $card = if ($o1 -match 'kernels compiled by OpenCL platform "[^"]*" \((.+?), driver [^,)]+, PCI id (0x[0-9a-fA-F]+)\)') {
      "$($matches[1].Trim()) $($matches[2].ToLower())"
    } else { "" }
    $tok = if ($o1 -match 'launches: (\d+) per token') { [int]$matches[1] } else { -1 }
    $chunk = 0
    foreach ($mm in [regex]::Matches($o2, '\((\d+) launches\)')) { $chunk += [int]$mm.Groups[1].Value }
    # (no card read is an error, not a skip: a test that skips every model would pass without checking anything)
    if ($c1 -ne 0 -or $c2 -ne 0 -or $tok -lt 0 -or $chunk -le 0 -or -not $card) {
      Write-Host "ERROR    $name : a run failed (exit $c1 / $c2) or printed no counts or no GPU name"
      $errors++
      continue
    }
    $r = $rows | Where-Object { $_.model -eq $name -and $_.card -eq $card } | Select-Object -First 1
    if (-not $r) {
      Write-Host "skipped  $name : no row for this card ($card); measured $tok a token, $chunk a 512 chunk"
      continue
    }
    $checked++
    foreach ($p in @(@{ what = "a token"; now = $tok; row = $r.tok }, @{ what = "a 512 chunk"; now = $chunk; row = $r.chunk })) {
      $st = if ($p.now -gt $p.row) { "OVER" } elseif ($p.now -lt $p.row) { "UNDER" } else { "ok" }
      if ($st -eq "OVER") { $over++ }
      if ($st -eq "UNDER") { $under++ }
      $gap = if ($p.what -eq "a token" -and $r.floor -match '^\d+$') { ", floor $($r.floor) ($([math]::Round($p.now / [double]$r.floor, 1))x; ways $($r.ways))" } else { "" }
      Write-Host ("{0,-8} {1} : {2} launches {3}, row {4}{5}" -f $st, $name, $p.now, $p.what, $p.row, $gap)
    }
  }
} finally {
  Remove-Item Env:ARC_XSPLIT -ErrorAction SilentlyContinue
  foreach ($n in $saved.Keys) { Set-Item "Env:$n" $saved[$n] }  # (the caller's shell as it was)
}
if ($under) { Write-Host "launch_budget: $under count(s) below their rows: lower those rows in tests\launch_budget.txt in this commit" }
Write-Host "launch_budget: $checked model(s) checked, $over over, $under under, $errors errors"
# (every model skipped proves nothing: a failure, unless asked for)
if ($checked -eq 0 -and $errors -eq 0) {
  if ($AllowNone) { Write-Host "launch_budget: no model checked (-AllowNone)" }
  else { Write-Host "NOTHING CHECKED: no model had a row for this card; -AllowNone for a card without rows"; exit 1 }
}
if ($over -or $errors) { exit 1 }
exit 0
