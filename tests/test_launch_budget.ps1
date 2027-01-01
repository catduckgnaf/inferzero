# The launch budget (docs/design-shared-gemm.md 3.7 and 3.16; docs/gemm-inventory.md table G): per model in
# tests/launch_budget.txt, the kernel launches of one generated token and of one 512-row prompt chunk must not grow.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_launch_budget.ps1 [-Models a.gguf,b.gguf]
#       [-Budget <file>] [-TimeoutS 1200] [-HostRuns 3] [-AllowNone] [-Feature KEY,KEY] [-Ctx N]
# (Linux: tests/test_launch_budget.sh, the same checks against the same rows, with --write to record a card's rows)
# Per model, two runs through bench\gpu_guard.ps1, as table G measured them:
#   a token  ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 32: "launches: N per token"
#   a chunk  runz --bench-pp 512 --n 1 --prof: the launches of the profile's table (the last profiled prompt pass)
# -Ctx N: a model's runs above with that context, not the automatic one, which on an iGPU takes most of the RAM (the
# features keep their own).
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
# Then the features: a picture, a drafter's step, a split's card and the rest of the budget file's @run lines (it says
# what each column is). Each one's run prints "launches, KEY: N (WHAT)" under ARC_LAUNCH_STATS=1; N is compared with its
# @row for this card, by the same rules. With -Models: the features of those models. A feature whose model, side file
# or program (build.ps1 zero\vision_testz.cpp zero\asr_testz.cpp zero\transcribez.cpp) is not there is said and
# skipped; so is one with no row for this card, without a run once the card is known. -Feature KEY: only that feature
# (several with commas; base: the two runs of a model above; all: every feature, without them), run and its count
# printed also where it has no row.
# The runs see the defaults: the shell's ARC_*, INFERZERO_* and ZE_* variables are cleared for them (but ARC_DATA_DIR
# and ZE_AFFINITY_MASK) and put back after, as tests\gemm_golden.ps1 does. Windows PowerShell 5.1 and 7.
param(
  [string[]]$Models = @(),
  [string]$Budget = "",
  [int]$TimeoutS = 1200,
  [int]$HostRuns = 3,
  [switch]$AllowNone,
  [string[]]$Feature = @(),
  [ValidateRange(0, 1048576)][int]$Ctx = 0
)
$ctxArg = @(if ($Ctx -gt 0) { "--ctx", "$Ctx" })
if ($HostRuns -lt 1) { $HostRuns = 1 }
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
$guard = Join-Path $root "bench\gpu_guard.ps1"
if (-not $Budget) { $Budget = Join-Path $PSScriptRoot "launch_budget.txt" }
if (-not (Test-Path $runz)) { throw "no bin\runz.exe: build it first (.\build.ps1 zero\runz.cpp zero\serverz.cpp)" }
$Models = @($Models | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$Feature = @($Feature | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$given = $Models.Count -gt 0  # (models named on the command line: the features of those only)
$base = $Feature.Count -eq 0 -or $Feature -ccontains "base"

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
$fruns = @()  # (the features: the @run lines, and the @row lines' counts by feature, model, card and mode)
$frows = @{}
function Get-Col($c, [int]$i) { if ($c.Count -gt $i -and $c[$i].Trim() -match '^\d+(\.\d+)?$') { [double]$c[$i].Trim() } else { -1 } }
foreach ($l in (Get-Content $Budget -Encoding UTF8)) {
  if ($l -match '^\s*(#|$)') { continue }
  $c = $l -split "`t"
  if ($c[0] -ceq "@run") {
    if ($c.Count -ne 8) { throw "launch_budget.txt: an @run line without 8 columns: $l" }
    $fruns += [pscustomobject]@{ key = $c[1]; model = $c[2]; mode = $c[3]; line = $c[4]; floor = $c[5]; envs = $c[6]
                                 cmd = $c[7] }
    continue
  }
  if ($c[0] -ceq "@row") {
    if ($c.Count -ne 6) { throw "launch_budget.txt: an @row line without 6 columns: $l" }
    if (-not $frows.ContainsKey($c[1..4] -join "`t")) { $frows[$c[1..4] -join "`t"] = $c[5] }
    continue
  }
  if ($c.Count -lt 7) { throw "launch_budget.txt: a row with fewer than 7 columns: $l" }
  $rows += [pscustomobject]@{ model = $c[0]; card = $c[1]; tok = [int]$c[2]; floor = $c[3]; chunk = [int]$c[4]; ways = $c[6]
                              abtok = (Get-Col $c 7); abchunk = (Get-Col $c 8); hostus = (Get-Col $c 9) }
}
foreach ($k in $Feature) {
  if ($k -ceq "base" -or $k -ceq "all") { continue }
  if (-not @($fruns | Where-Object { $_.key -ceq $k }).Count) { throw "no feature $k in $Budget" }
}
$hostTol = 1.5

# the models: those given, else every model file named in the budget, found in the Hugging Face cache
$hub = Join-Path $env:USERPROFILE ".cache\huggingface\hub"
if ($Models.Count -eq 0 -and -not $base) {
} elseif ($Models.Count -eq 0) {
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
if ($Models.Count -eq 0 -and $base) { throw "no models: give -Models a.gguf,b.gguf" }

# the host time a token in us from a token run's output ("host X ms appending + Y ms setting arguments per token"), -1
# if not printed
function Get-HostUs([string]$o) {
  if ($o -match 'host ([\d.]+) ms appending \+ ([\d.]+) ms setting arguments per token') {
    return [math]::Round(([double]::Parse($matches[1], [Globalization.CultureInfo]::InvariantCulture) +
                          [double]::Parse($matches[2], [Globalization.CultureInfo]::InvariantCulture)) * 1000)
  }
  return -1
}
# the card a run's output names, "NAME 0xID"; "" if none
# (the platform's name has parentheses of its own, "Intel(R) OpenCL Graphics": the device's follow its closing quote)
# (no PCI id printed, an older runz: no card, an error below, rather than a row of another iGPU)
function Get-Card([string]$o) {
  if ($o -match 'kernels compiled by OpenCL platform "[^"]*" \((.+?), driver [^,)]+, PCI id (0x[0-9a-fA-F]+)\)') {
    return "$($matches[1].Trim()) $($matches[2].ToLower())"
  }
  return ""
}
# one guarded run of a program; its output as text
function Invoke-Prog([string]$prog, [string[]]$a) {
  # (5.1 with "Stop" ends the script at a child's first stderr line: "Continue" for the run)
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $TimeoutS -- $prog @a 2>&1 | Out-String
  $script:code = $LASTEXITCODE
  $ErrorActionPreference = $eap
  return $o
}
function Invoke-Runz([string[]]$a) { return Invoke-Prog $runz $a }
# 30 s of silence, 16 kHz, 16 bits, one channel: an encoder's launches depend on the length alone
function Get-SilentWav {
  $p = Join-Path $script:tmp "silence.wav"
  if (-not (Test-Path $p)) {
    $b = New-Object byte[] 960044
    # (the header as the .sh writes it: the sizes, PCM, 1 channel, 16,000 Hz, 32,000 bytes/s, 2 bytes, 16 bits)
    $h = [Text.Encoding]::ASCII.GetBytes("RIFF") + [byte[]](0x24, 0xa6, 0x0e, 0) +
         [Text.Encoding]::ASCII.GetBytes("WAVEfmt ") + [byte[]](16, 0, 0, 0, 1, 0, 1, 0, 0x80, 0x3e, 0, 0) +
         [byte[]](0, 0x7d, 0, 0, 2, 0, 16, 0) + [Text.Encoding]::ASCII.GetBytes("data") + [byte[]](0, 0xa6, 0x0e, 0)
    [Array]::Copy([byte[]]$h, $b, 44)
    [IO.File]::WriteAllBytes($p, $b)
  }
  return $p
}
# a feature's other file: beside the model, in the folder above, else the only file of that name in the HF cache
function Find-SideFile([string]$model, [string]$name) {
  $d = Split-Path $model -Parent
  foreach ($f in @((Join-Path $d $name), (Join-Path (Split-Path $d -Parent) $name))) {
    if (Test-Path -LiteralPath $f -PathType Leaf) { return $f }
  }
  $all = @(Get-ChildItem -Path $hub -Recurse -Filter $name -ErrorAction SilentlyContinue)
  if ($all.Count -eq 1) { return $all[0].FullName }
  return ""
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
$fchecked = 0
$card = ""
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("launch_budget_" + [Guid]::NewGuid().ToString("N"))
[void](New-Item -ItemType Directory -Path $tmp)
try {
  # (runz reads its kernels from zero\kernels under the current folder: the runs start in this checkout's root, so its
  #  bin\runz.exe runs its own kernels, not those of the folder the test was started from, 2026-12-03)
  Push-Location $root
  $env:ARC_XSPLIT = "0"  # (the pinned expert path, above; put back with the rest after)
  foreach ($m in @($Models | Where-Object { $base })) {
    $name = [IO.Path]::GetFileName($m)
    $env:ARC_LAUNCH_STATS = "1"
    $o1 = Invoke-Runz (@($m, "--bench-pp", "512", "--n", "32") + $ctxArg)
    $c1 = $script:code
    Remove-Item Env:ARC_LAUNCH_STATS -ErrorAction SilentlyContinue
    $o2 = Invoke-Runz (@($m, "--bench-pp", "512", "--n", "1", "--prof") + $ctxArg)
    $c2 = $script:code
    $card = Get-Card $o1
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
      $ok = Invoke-Runz (@($m, "--bench-pp", "512", "--n", "32") + $ctxArg)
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

  # the features (@run and @row lines): one launch count each
  $done = @{}  # (one run's lines answer several features)
  foreach ($r in $fruns) {
    if ($Feature.Count -and -not ($Feature -ccontains $r.key) -and -not ($Feature -ccontains "all")) { continue }
    $m = ""
    if ($given) {
      foreach ($g in $Models) { if ([IO.Path]::GetFileName($g) -ceq $r.model) { $m = $g } }
      if (-not $m) { continue }
    }
    $label = "$($r.model) [$($r.key)$(if ($r.mode -ne '-') { ", $($r.mode)" })]"
    if ($card -and -not $Feature.Count -and -not $frows.ContainsKey(($r.key, $r.model, $card, $r.mode) -join "`t")) {
      Write-Host "skipped  $label : no row for this card ($card), not run; -Feature $($r.key) measures it"
      continue
    }
    if (-not $m) {
      $f = Get-ChildItem -Path $hub -Recurse -Filter $r.model -ErrorAction SilentlyContinue | Select-Object -First 1
      if (-not $f) { Write-Host "skipped  $label : model not found"; continue }
      $m = $f.FullName
    }
    $words = @($r.cmd -split " +")
    $prog = Join-Path $root "bin\$($words[0]).exe"
    if (-not (Test-Path $prog)) { Write-Host "skipped  $label : no bin/$($words[0]): build it"; continue }
    $missing = ""
    $a = @()
    foreach ($w in @($words | Select-Object -Skip 1)) {
      if ($w -ceq "{m}") { $w = $m }
      elseif ($w -ceq "{dir}") { $w = Split-Path $m -Parent }
      elseif ($w -ceq "{wav}") { $w = Get-SilentWav }
      elseif ($w.StartsWith("{tmp}")) { $w = $tmp + $w.Substring(5) }
      elseif ($w -match '^\{f:(.+)\}$') {
        $n = $Matches[1]
        $w = Find-SideFile $m $n
        if (-not $w) { $missing = $n }
      }
      $a += $w
    }
    if ($missing) { Write-Host "skipped  $label : file not found: $missing"; continue }
    $set = @("ARC_LAUNCH_STATS=1")
    if ($r.mode -ceq "fast") { $set += "ARC_FN_PRECISE=0" }
    elseif ($r.mode -ceq "precise") { $set += "ARC_FN_PRECISE=1" }
    elseif ($r.mode -ceq "balanced") { $set += "ARC_FN_PRECISE=2" }
    elseif ($r.mode -cne "-") { Write-Host "ERROR    $label : not a mode: $($r.mode)"; $errors++; continue }
    if ($r.envs -cne "-") { $set += @($r.envs -split " +") }
    $id = "$($set -join ' ') $prog $($a -join ' ')"
    if (-not $done.ContainsKey($id)) {
      foreach ($v in $set) { $kv = $v -split "=", 2; Set-Item "Env:$($kv[0])" $kv[1] }
      try { $o = Invoke-Prog $prog $a }
      finally {
        foreach ($v in $set) { Remove-Item "Env:$(($v -split '=', 2)[0])" -ErrorAction SilentlyContinue }
        $env:ARC_XSPLIT = "0"
      }
      $done[$id] = @{ out = $o; code = $script:code }
    }
    $o = $done[$id].out
    $now = if ($o -match "(?m)^launches, $([regex]::Escape($r.line)): (\d+) ") { [long]$Matches[1] } else { -1 }
    $c = Get-Card $o
    if ($done[$id].code -ne 0 -or $now -lt 0 -or -not $c) {
      Write-Host ("ERROR    {0} : the run failed (exit {1}) or printed no `"launches, {2}`" or no GPU name" -f
                  $label, $done[$id].code, $r.line)
      $errors++
      continue
    }
    $card = $c
    $row = $frows[($r.key, $r.model, $card, $r.mode) -join "`t"]
    if (-not $row) {
      Write-Host "skipped  $label : no row for this card ($card); measured $now launches"
      continue
    }
    if ($row -notmatch '^\d+$') { Write-Host "ERROR    $label : not a count in its row: $row"; $errors++; continue }
    $fchecked++
    $st = if ($now -gt [long]$row) { "OVER" } elseif ($now -lt [long]$row) { "UNDER" } else { "ok" }
    if ($st -eq "OVER") { $over++ }
    if ($st -eq "UNDER") { $under++ }
    $gap = ""
    if ($r.floor -match '^\d+$') {
      $x = ($now / [double]$r.floor).ToString("0.0", [Globalization.CultureInfo]::InvariantCulture)
      $gap = ", floor $($r.floor) (${x}x)"
    }
    Write-Host ("{0,-8} {1} : {2} launches, row {3}{4}" -f $st, $label, $now, $row, $gap)
  }
} finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
  Pop-Location
  Remove-Item Env:ARC_XSPLIT -ErrorAction SilentlyContinue
  foreach ($n in $saved.Keys) { Set-Item "Env:$n" $saved[$n] }  # (the caller's shell as it was)
}
if ($under) { Write-Host "launch_budget: $under count(s) below their rows: lower those rows in tests\launch_budget.txt in this commit" }
Write-Host "launch_budget: $checked model(s) and $fchecked feature(s) checked, $over over, $under under, $errors errors"
# (every model skipped proves nothing: a failure, unless asked for)
if ($checked -eq 0 -and $fchecked -eq 0 -and $errors -eq 0) {
  if ($AllowNone) { Write-Host "launch_budget: no model checked (-AllowNone)" }
  else {
    Write-Host "NOTHING CHECKED: no model or feature had a row for this card; -AllowNone for a card without rows"
    exit 1
  }
}
if ($over -or $errors) { exit 1 }
exit 0
