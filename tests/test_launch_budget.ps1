# The launch budget (docs/design-shared-gemm.md 3.7 and 3.16; docs/gemm-inventory.md table G): per model in
# tests/launch_budget.txt, the kernel launches of one generated token and of one 512-row prompt chunk must not grow.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_launch_budget.ps1 [-Models a.gguf,b.gguf]
#       [-Budget <file>] [-TimeoutS 1200] [-HostRuns 3] [-AllowNone]
# (Linux: tests/test_launch_budget.sh, the same checks against the same rows, with --write to record a card's rows)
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
# -Models takes paths or bare file names; a bare name is looked up in the Hugging Face cache, and a name found in
# neither stops the test with "model not found".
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
  [int]$HostRuns = 3,
  [switch]$AllowNone
)
if ($HostRuns -lt 1) { $HostRuns = 1 }
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
$guard = Join-Path $root "bench\gpu_guard.ps1"
if (-not $Budget) { $Budget = Join-Path $PSScriptRoot "launch_budget.txt" }
if (-not (Test-Path $runz)) { throw "no bin\runz.exe: build it first (.\build.ps1 zero\runz.cpp zero\serverz.cpp)" }
$Models = @($Models | ForEach-Object { $_ -split "," } | Where-Object { $_ })

# the budget's rows: model file, card, launches a token, floor a token, launches a chunk, floor a chunk, ways; then,
# optional (design 3.8's other budgets; "-" or absent: not checked):
#   8  activation bytes a token        ARC_LAUNCH_STATS' "activation bytes: N per token" (the planned dense products'
#                                      int8 activations, scales and f32 outputs, zero/gemm/gemm_op.h act_bytes)
#   9  activation bytes a 512 chunk    "activation bytes: N a 512-row prompt"
#   10 host us a token                 "host X ms appending + Y ms setting arguments per token", (X + Y) * 1000
# The bytes come from the plan's values, so they are compared exactly (OVER / UNDER as the launches). The host time is
# measured, so it is OVER only above 1.5 times its row, and never UNDER (a faster run lowers no row by itself).
# (Since 2026-12-05, the Researcher's decision: the host time is the lowest of -HostRuns token runs, 3 by default, the
#  least disturbed one. One run was noise on the laptop: main's own 27B came out at 1.5-1.75x its row, so the check
#  failed merges at random. The rows in launch_budget.txt are measured the same way, the lowest of three. The other
#  runs' launches a token must equal the first's, else an ERROR)
$rows = @()
function Get-Col($c, [int]$i) { if ($c.Count -gt $i -and $c[$i].Trim() -match '^\d+(\.\d+)?$') { [double]$c[$i].Trim() } else { -1 } }
foreach ($l in (Get-Content $Budget -Encoding UTF8)) {
  if ($l -match '^\s*(#|$)') { continue }
  $c = $l -split "`t"
  if ($c.Count -lt 7) { throw "launch_budget.txt: a row with fewer than 7 columns: $l" }
  $rows += [pscustomobject]@{ model = $c[0]; card = $c[1]; tok = [int]$c[2]; floor = $c[3]; chunk = [int]$c[4]; ways = $c[6]
                              abtok = (Get-Col $c 7); abchunk = (Get-Col $c 8); hostus = (Get-Col $c 9) }
}
$hostTol = 1.5

# the models: those given, else every model file named in the budget, found in the Hugging Face cache
$hub = Join-Path $env:USERPROFILE ".cache\huggingface\hub"
if ($Models.Count -eq 0) {
  foreach ($n in @($rows | ForEach-Object { $_.model } | Select-Object -Unique)) {
    $f = Get-ChildItem -Path $hub -Recurse -Filter $n -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { $Models += $f.FullName } else { Write-Host "launch_budget: model not found in the HF cache, skipped: $n" }
  }
} else {
  # (a given name that is not a file: found in the HF cache as the no-argument form finds them, else a clear stop; the
  #  Researcher, 2026-12-05: a bare name had failed as "a run failed (exit 1 / 1)")
  $Models = @($Models | ForEach-Object {
    if (Test-Path -LiteralPath $_ -PathType Leaf) { (Resolve-Path -LiteralPath $_).Path }
    else {
      $f = Get-ChildItem -Path $hub -Recurse -Filter (Split-Path $_ -Leaf) -ErrorAction SilentlyContinue | Select-Object -First 1
      if ($f) { $f.FullName } else { throw "launch_budget: model not found (not a file, not in the HF cache $hub): $_" }
    }
  })
}
if ($Models.Count -eq 0) { throw "no models: give -Models a.gguf,b.gguf" }

# the host time a token in us from a token run's output ("host X ms appending + Y ms setting arguments per token"), -1
# if not printed
function Get-HostUs([string]$o) {
  if ($o -match 'host ([\d.]+) ms appending \+ ([\d.]+) ms setting arguments per token') {
    return [math]::Round(([double]::Parse($matches[1], [Globalization.CultureInfo]::InvariantCulture) +
                          [double]::Parse($matches[2], [Globalization.CultureInfo]::InvariantCulture)) * 1000)
  }
  return -1
}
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

# (ARC_GEMM_SHARED, the shared GEMM layer's gate during its migration, is kept as the caller set it: the same counts are
#  checked with the layer off and on, docs/plan-2026-11-30.md item 4)
$keep = @("ARC_DATA_DIR", "ZE_AFFINITY_MASK", "ARC_GEMM_SHARED")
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
  # (runz reads its kernels from zero\kernels under the current folder: the runs start in this checkout's root, so its
  #  bin\runz.exe runs its own kernels, not those of the folder the test was started from, 2026-12-03)
  Push-Location $root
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
    # (the kernel table's rows only: a row with a '|' after its name lists launches of that table again, by weight type)
    foreach ($mm in [regex]::Matches($o2, '(?m)^[^|\r\n]*\((\d+) launches\)')) { $chunk += [int]$mm.Groups[1].Value }
    $abtok = if ($o1 -match 'activation bytes: (\d+) per token') { [double]$matches[1] } else { -1 }
    $abchunk = if ($o1 -match 'activation bytes: (\d+) a 512-row prompt') { [double]$matches[1] } else { -1 }
    $hostus = Get-HostUs $o1
    # (the host time: the lowest of -HostRuns token runs; the first above is one of them. Each other run's launches a
    #  token must be the first's)
    $hostAll = @($hostus)
    $env:ARC_LAUNCH_STATS = "1"
    for ($k = 2; $k -le $HostRuns -and $c1 -eq 0; $k++) {
      $ok = Invoke-Runz @($m, "--bench-pp", "512", "--n", "32")
      if ($script:code -ne 0) { $c1 = $script:code; break }
      $tk = if ($ok -match 'launches: (\d+) per token') { [int]$matches[1] } else { -1 }
      if ($tk -ne $tok) { Write-Host "ERROR    $name : host run $k gave $tk launches a token, the first $tok"; $errors++ }
      $h = Get-HostUs $ok
      $hostAll += $h
      if ($h -ge 0 -and ($hostus -lt 0 -or $h -lt $hostus)) { $hostus = $h }
    }
    Remove-Item Env:ARC_LAUNCH_STATS -ErrorAction SilentlyContinue
    # (no card read is an error, not a skip: a test that skips every model would pass without checking anything)
    if ($c1 -ne 0 -or $c2 -ne 0 -or $tok -lt 0 -or $chunk -le 0 -or -not $card) {
      Write-Host "ERROR    $name : a run failed (exit $c1 / $c2) or printed no counts or no GPU name"
      $errors++
      continue
    }
    $r = $rows | Where-Object { $_.model -eq $name -and $_.card -eq $card } | Select-Object -First 1
    if (-not $r) {
      Write-Host "skipped  $name : no row for this card ($card); measured $tok a token, $chunk a 512 chunk; activation bytes $abtok a token, $abchunk a 512 chunk; host $hostus us a token"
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
    # the activation bytes: exact, where the row has them (a row without them: the measured values printed, to add)
    foreach ($p in @(@{ what = "a token"; now = $abtok; row = $r.abtok }, @{ what = "a 512 chunk"; now = $abchunk; row = $r.abchunk })) {
      if ($p.row -lt 0) { Write-Host ("-        {0} : {1} activation bytes {2} (no row)" -f $name, $p.now, $p.what); continue }
      if ($p.now -lt 0) { Write-Host "ERROR    $name : no activation bytes printed ($($p.what))"; $errors++; continue }
      $st = if ($p.now -gt $p.row) { "OVER" } elseif ($p.now -lt $p.row) { "UNDER" } else { "ok" }
      if ($st -eq "OVER") { $over++ }
      if ($st -eq "UNDER") { $under++ }
      Write-Host ("{0,-8} {1} : {2} activation bytes {3}, row {4}" -f $st, $name, $p.now, $p.what, $p.row)
    }
    # the host's time a token: measured, OVER only past the tolerance
    if ($r.hostus -lt 0) { Write-Host ("-        {0} : host {1} us a token (no row)" -f $name, $hostus) }
    elseif ($hostus -lt 0) { Write-Host "ERROR    $name : no host time printed"; $errors++ }
    else {
      $st = if ($hostus -gt $r.hostus * $hostTol) { "OVER" } else { "ok" }
      if ($st -eq "OVER") { $over++ }
      # (the tolerance as invariant text: PowerShell 7's -f writes "1,5" under a comma locale)
      Write-Host ("{0,-8} {1} : host {2} us a token (lowest of {3}: {4}), row {5} (OVER above {6}x)" -f $st, $name, $hostus,
                  $hostAll.Count, ($hostAll -join " / "), $r.hostus, $hostTol.ToString([Globalization.CultureInfo]::InvariantCulture))
    }
  }
} finally {
  Pop-Location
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
