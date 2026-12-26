# The launch budget's feature lines read alike by tests/test_launch_budget.ps1 and .sh: no GPU, no model, a minute.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_launch_budget_features.ps1
# Both scripts run in a temporary checkout: a small budget file, empty model files and stand-ins for the programs that
# print written-down lines (for the .ps1 a stand-in for bench\gpu_guard.ps1, which starts its programs). Each case's
# lines (OVER, UNDER, ok, ERROR, skipped, NOTHING CHECKED) and exit code must be the expected ones, from both. The .sh
# runs in Git for Windows' bash; without it the test fails, as half of it did not run. PowerShell 5.1 and 7.
$ErrorActionPreference = "Stop"
$tests = $PSScriptRoot
$git = Get-Command git -ErrorAction SilentlyContinue
$bash = ""
if ($git) {
  $d = Split-Path $git.Source -Parent
  while ($d -and -not $bash) {
    if (Test-Path (Join-Path $d "bin\bash.exe")) { $bash = Join-Path $d "bin\bash.exe" }
    $d = Split-Path $d -Parent
  }
}
if (-not $bash) { Write-Host "test_launch_budget_features: no Git for Windows bash: the .sh was not tested"; exit 1 }
$ps = (Get-Process -Id $PID).Path

$work = Join-Path ([IO.Path]::GetTempPath()) ("lbf_" + [Guid]::NewGuid().ToString("N"))
$models = Join-Path $work ".cache\huggingface\hub\m"
foreach ($d in "tests", "bin", "bench", ".cache\huggingface\hub\m") {
  [void](New-Item -ItemType Directory -Force -Path (Join-Path $work $d))
}
function Write-Text([string]$path, [string]$text) {
  [IO.File]::WriteAllText($path, $text.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
}
$t = "`t"
$card = "Intel(R) Arc(TM) T 0xabcd"
$run = @(
  "over$t<M>$t-${t}a${t}8$t-${t}runz {m} plain", "under$t<M>$t-${t}b$t-$t-${t}runz {m} plain",
  "same$t<M>$t-${t}c${t}10$t-${t}runz {m} plain", "norow$t<M>$t-${t}a$t-$t-${t}runz {m} plain",
  "noline$t<M>$t-${t}zz$t-$t-${t}runz {m} plain", "fails$t<M>$t-${t}a$t-$t-${t}runz {m} fail",
  "nocard$t<M>$t-${t}a$t-$t-${t}runz {m} nocard", "mode$t<M>${t}fast${t}mode$t-$t-${t}runz {m} vars",
  "vars$t<M>$t-${t}vars$t-${t}LBF_VAR=7${t}runz {m} vars", "side$t<M>$t-${t}a$t-$t-${t}runz {m} {f:side.gguf} side",
  "noside$t<M>$t-${t}a$t-$t-${t}runz {m} {f:absent.gguf}", "noprog$t<M>$t-${t}a$t-$t-${t}absentz {m}",
  "nomodel${t}absent-model.gguf$t-${t}a$t-$t-${t}runz {m} plain", "wav$t<M>$t-${t}wav$t-$t-${t}runz {wav} {dir} {tmp}/x"
) | ForEach-Object { "@run$t" + $_.Replace("<M>", "tiny.gguf") }
$row = @("over$t<M>$t<C>$t-${t}11", "under$t<M>$t<C>$t-${t}21", "same$t<M>$t<C>$t-${t}30", "noline$t<M>$t<C>$t-${t}1",
         "fails$t<M>$t<C>$t-${t}1", "nocard$t<M>$t<C>$t-${t}1", "mode$t<M>$t<C>${t}fast${t}100",
         "mode$t<M>$t<C>$t-${t}5",
         "vars$t<M>$t<C>$t-${t}207", "side$t<M>$t<C>$t-${t}12", "wav$t<M>$t<C>$t-${t}960044",
         "norow$t<M>${t}Another card 0x1$t-${t}12") | ForEach-Object {
  "@row$t" + $_.Replace("<M>", "tiny.gguf").Replace("<C>", $card)
}
# (a row of the model's own two runs: read as before, beside the features)
$base = "tiny.gguf$t$card${t}40${t}20${t}9$t-${t}1 2"
$budget = Join-Path $work "tests\launch_budget.txt"
Write-Text $budget ("# a comment`n" + ((@($base) + $run + $row) -join "`n") + "`n")
foreach ($x in "ps1", "sh") { Copy-Item (Join-Path $tests "test_launch_budget.$x") (Join-Path $work "tests") }
Write-Text (Join-Path $models "tiny.gguf") "x"
Write-Text (Join-Path $models "side.gguf") "x"
Write-Text (Join-Path $work "bin\runz.exe") "x"
# the programs' lines, by the last argument
Write-Text (Join-Path $work "bench\gpu_guard.ps1") @'
$a = @($args)
$last = [string]$a[$a.Count - 1]
$card = 'kernels compiled by OpenCL platform "Intel(R) OpenCL Graphics" (Intel(R) Arc(TM) T, driver 1, PCI id 0xABCD)'
if ($last -ne "nocard") { "inferzero: $card" }
if ($last -like "*side.gguf*" -and -not (Test-Path $last)) { exit 9 }
if ($last -eq "--prof") { "  k  1.0 ms  5.0%  (9 launches)" }
if ($last -eq "32") {
  "launches: 40 per token, host waits 1.0; host 0.10 ms appending + 0.10 ms setting arguments per token (1 us)"
}
if ($last -eq "vars") {
  "launches, mode: $(100 + [int]$env:ARC_FN_PRECISE) (x)"
  "launches, vars: $(200 + [int]$env:LBF_VAR) (x)"
}
if ($last -like "*/x") { "launches, wav: $((Get-Item $a[$a.Count - 3]).Length) (x)" }
"launches, a: 12 (x)"
"launches, b: 20 (x)"
"launches, c: 30 (x)"
if ($last -eq "fail") { exit 7 }
exit 0
'@
Write-Text (Join-Path $work "bin\runz") @'
#!/usr/bin/env bash
last="${!#}"
card='kernels compiled by OpenCL platform "Intel(R) OpenCL Graphics" (Intel(R) Arc(TM) T, driver 1, PCI id 0xABCD)'
[ "$last" = nocard ] || echo "inferzero: $card" >&2
case "$last" in
  --prof) echo "  k  1.0 ms  5.0%  (9 launches)" ;;
  32) echo "launches: 40 per token, host waits 1.0; host 0.10 ms appending + 0.10 ms setting arguments per token" ;;
  vars) echo "launches, mode: $((100 + ${ARC_FN_PRECISE:-0})) (x)"
        echo "launches, vars: $((200 + ${LBF_VAR:-0})) (x)" ;;
  */x) echo "launches, wav: $(wc -c < "$1" | tr -d ' ') (x)" ;;
esac
printf 'launches, a: 12 (x)\nlaunches, b: 20 (x)\nlaunches, c: 30 (x)\n'
[ "$last" != fail ] || exit 7
'@

# one script's lines on the features and its exit code
function Invoke-Budget([string]$which, [string]$feature, [string]$more) {
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  if ($which -eq "ps1") {
    $a = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $work "tests\test_launch_budget.ps1"),
           "-HostRuns", "1")
    if ($feature) { $a += @("-Feature", $feature) }
    if ($more) { $a += "-$more" }
    $o = & $ps @a 2>&1 | Out-String
  } else {
    $a = @((Join-Path $work "tests\test_launch_budget.sh").Replace("\", "/"), "--host-runs", "1")
    if ($feature) { $a += @("--feature", $feature) }
    if ($more) { $a += "--$more" }
    $o = & $bash @a 2>&1 | Out-String
  }
  $code = $LASTEXITCODE
  $ErrorActionPreference = $eap
  $lines = @($o -split "`r?`n" | Where-Object { $_ -match '\[|^launch_budget: \d|^NOTHING' })
  # (what the two word differently: their options' names and the path's slash)
  $lines = @($lines | ForEach-Object {
    $_.Replace("--feature", "-Feature").Replace("--allow-none", "-AllowNone").Replace("tests\launch", "tests/launch")
  })
  return ($lines + "exit $code") -join "`n"
}
$n = "tiny.gguf"
$ctl = "Intel(R) Arc(TM) T 0xabcd"
$lines = @{
  over = "OVER     $n [over] : 12 launches, row 11, floor 8 (1.5x)"
  under = "UNDER    $n [under] : 20 launches, row 21"
  same = "ok       $n [same] : 30 launches, row 30, floor 10 (3.0x)"
  norow = "skipped  $n [norow] : no row for this card ($ctl); measured 12 launches"
  noline = "ERROR    $n [noline] : the run failed (exit 0) or printed no `"launches, zz`" or no GPU name"
  fails = "ERROR    $n [fails] : the run failed (exit 7) or printed no `"launches, a`" or no GPU name"
  nocard = "ERROR    $n [nocard] : the run failed (exit 0) or printed no `"launches, a`" or no GPU name"
  mode = "ok       $n [mode, fast] : 100 launches, row 100"
  vars = "ok       $n [vars] : 207 launches, row 207"
  side = "ok       $n [side] : 12 launches, row 12"
  noside = "skipped  $n [noside] : file not found: absent.gguf"
  noprog = "skipped  $n [noprog] : no bin/absentz: build it"
  nomodel = "skipped  absent-model.gguf [nomodel] : model not found"
  wav = "ok       $n [wav] : 960044 launches, row 960044"
}
$sum = { param($m, $f, $o, $u, $e)
  "launch_budget: $m model(s) and $f feature(s) checked, $o over, $u under, $e errors" }
$lower = "launch_budget: 1 count(s) below their rows: lower those rows in tests/launch_budget.txt in this commit"
$nothing = "NOTHING CHECKED: no model or feature had a row for this card; -AllowNone for a card without rows"
$cases = @(
  @{ f = "over"; want = @($lines.over, (& $sum 0 1 1 0 0), "exit 1") },
  @{ f = "under"; want = @($lines.under, $lower, (& $sum 0 1 0 1 0), "exit 0") },
  @{ f = "same,mode,vars,side,wav"
     want = @($lines.same, $lines.mode, $lines.vars, $lines.side, $lines.wav, (& $sum 0 5 0 0 0), "exit 0") },
  @{ f = "norow"; want = @($lines.norow, (& $sum 0 0 0 0 0), $nothing, "exit 1") },
  @{ f = "norow"; more = "x"; want = @($lines.norow, (& $sum 0 0 0 0 0), "exit 0") },
  @{ f = "noline"; want = @($lines.noline, (& $sum 0 0 0 0 1), "exit 1") },
  @{ f = "fails,nocard"; want = @($lines.fails, $lines.nocard, (& $sum 0 0 0 0 2), "exit 1") },
  @{ f = "noside,noprog,nomodel,same"
     want = @($lines.same, $lines.noside, $lines.noprog, $lines.nomodel, (& $sum 0 1 0 0 0), "exit 0") },
  @{ f = "base"; want = @((& $sum 1 0 0 0 0), "exit 0") },
  # (no option: the model's own two runs, then every feature with a row; the card known by then, so norow does not run)
  @{ f = ""; want = @($lines.over, $lines.under, $lines.same,
                      "skipped  $n [norow] : no row for this card ($ctl), not run; -Feature norow measures it",
                      $lines.noline, $lines.fails, $lines.nocard, $lines.mode, $lines.vars, $lines.side,
                      "skipped  $n [noside] : no row for this card ($ctl), not run; -Feature noside measures it",
                      "skipped  $n [noprog] : no row for this card ($ctl), not run; -Feature noprog measures it",
                      ("skipped  absent-model.gguf [nomodel] : no row for this card ($ctl), not run; " +
                       "-Feature nomodel measures it"),
                      $lines.wav, $lower, (& $sum 1 7 1 1 3), "exit 1") }
)
$bad = 0
$saved = @{ USERPROFILE = $env:USERPROFILE; HOME = $env:HOME; INFERZERO_MODELS = $env:INFERZERO_MODELS }
try {
  $env:USERPROFILE = $work
  $env:HOME = $work.Replace("\", "/")
  $env:INFERZERO_MODELS = $models.Replace("\", "/")
  foreach ($c in $cases) {
    foreach ($w in "ps1", "sh") {
      $more = if (-not $c.more) { "" } elseif ($w -eq "ps1") { "AllowNone" } else { "allow-none" }
      $got = Invoke-Budget $w $c.f $more
      $want = $c.want -join "`n"
      if ($got -cne $want) {
        $bad++
        Write-Host "FAIL test_launch_budget.$w, feature '$($c.f)' $more`:`n$got`n--- expected:`n$want`n"
      }
    }
  }
  # --write: a feature's row replaced, a new one added, the other lines as they were
  $before = @([IO.File]::ReadAllLines($budget))
  [void](Invoke-Budget "sh" "over,norow" "write")
  $want = @($before | ForEach-Object {
    if ($_ -like "@row${t}over$t*") { "@row${t}over$t$n$t$card$t-${t}12" } else { $_ }
  })
  $want += "@row${t}norow$t$n$t$card$t-${t}12"
  $got = @([IO.File]::ReadAllLines($budget))
  if (($got -join "`n") -cne ($want -join "`n")) { $bad++; Write-Host "FAIL --write:`n$($got -join "`n")" }
} finally {
  foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
  Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
if ($bad) { Write-Host "test_launch_budget_features: $bad FAILED"; exit 1 }
Write-Host "test_launch_budget_features: $($cases.Count) cases, both scripts, and --write: OK"
exit 0
