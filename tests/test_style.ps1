# The style of the lines a branch adds (docs/coding-standards.md): run it before opening a pull request.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_style.ps1 [-Base upstream/main]
# Compares the files as they are now, new files included, with the point where the branch left -Base (default
# origin/main). In a fork whose main is behind, fetch this repository and pass its main.
# Fails on an added line over 120 characters, with a tab, or with fprintf(stderr) (C++: the log, src/log.h).
# Prints, without failing, a getenv of an ARC_* switch not on a "static" line: to look at, it may be read once anyway.
# Not checked: a line the branch also removes elsewhere (moved, or only indented again), generated files,
# third_party/, and what tests/style_exceptions.txt lists. Windows PowerShell 5.1 and PowerShell 7.
param([string]$Base = "origin/main", [string]$Root = (Split-Path -Parent $PSScriptRoot))
$ErrorActionPreference = "Stop"
$ext = "h", "hpp", "c", "cpp", "cl", "ps1", "sh", "html", "js"
$cppExt = "h", "hpp", "c", "cpp"
$generated = "src/arc_switches.h"

# git's output as UTF-8 text lines (5.1 reads a native program's output in the console's code page)
function Read-Git([string]$arguments) {
  $si = New-Object Diagnostics.ProcessStartInfo "git", "-c core.quotePath=false $arguments"
  $si.WorkingDirectory = $Root
  $si.UseShellExecute = $false
  $si.RedirectStandardOutput = $true
  $si.StandardOutputEncoding = New-Object Text.UTF8Encoding $false
  $p = [Diagnostics.Process]::Start($si)
  $text = $p.StandardOutput.ReadToEnd()
  $p.WaitForExit()
  if ($p.ExitCode -ne 0) { Write-Host "test_style: git $arguments failed (code $($p.ExitCode))"; exit 1 }
  return , @($text -split "`n")
}
function Test-Source([string]$path) {
  if ($path -eq $generated -or $path -like "third_party/*") { return $false }
  return $ext -contains ([IO.Path]::GetExtension($path).TrimStart("."))
}

$except = @{}
foreach ($l in [IO.File]::ReadAllLines((Join-Path $PSScriptRoot "style_exceptions.txt"))) {
  if ($l -match '^(long|tab|stderr)\s+(\S+)\s+\S') { $except["$($Matches[1]) $($Matches[2])"] = $true }
  elseif ($l.Trim() -and $l -notmatch '^#') {
    Write-Host "test_style: style_exceptions.txt: not 'check path why': $l"
    exit 1
  }
}

$from = (Read-Git "merge-base $Base HEAD")[0].Trim()
# the lines git says were added, to compare with the lines read below: a diff read wrongly must not pass
$expect = 0
$files = 0
foreach ($l in (Read-Git "diff --no-ext-diff --no-renames --numstat $from")) {
  $f = $l -split "`t", 3
  if ($f.Count -eq 3 -and $f[0] -ne "-" -and (Test-Source $f[2])) { $expect += [int]$f[0]; ++$files }
}
$added = New-Object Collections.Generic.List[object]
$removed = New-Object 'Collections.Generic.HashSet[string]'
$path = ""
$n = 0
$left = 0  # (lines of the hunk still to come: a removed line may itself start with "-- ", as a header does)
$right = 0
foreach ($l in (Read-Git "diff --no-ext-diff --no-color --no-renames -U0 $from")) {
  if ($left -gt 0 -and $l.StartsWith("-")) {
    --$left
    [void]$removed.Add($l.Substring(1).Trim())
  } elseif ($right -gt 0 -and $l.StartsWith("+")) {
    --$right
    if (Test-Source $path) { $added.Add(@($path, $n, $l.Substring(1).TrimEnd("`r"))) }
    ++$n
  } elseif ($l -match '^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@') {
    $left = $(if ($null -ne $Matches[1]) { [int]$Matches[1] } else { 1 })
    $right = $(if ($null -ne $Matches[3]) { [int]$Matches[3] } else { 1 })
    $n = [int]$Matches[2]
  } elseif ($l -match '^\+\+\+ (?:b/)?(.*?)\t?\r?$') { $path = $Matches[1] }
}
if ($added.Count -ne $expect) {
  Write-Host "test_style: read $($added.Count) added lines where git counts $expect"
  exit 1
}
foreach ($f in (Read-Git "ls-files --others --exclude-standard")) {  # (new files not added to git yet)
  if (-not (Test-Source $f)) { continue }
  ++$files
  $k = 0
  foreach ($l in [IO.File]::ReadAllLines((Join-Path $Root $f))) { $added.Add(@($f, (++$k), $l)) }
}
if (-not $files) { Write-Host "test_style: all passed (no source file changed since $Base)"; exit 0 }

$bad = 0
$moved = 0
foreach ($a in $added) {
  $path, $n, $l = $a
  $trim = $l.Trim()
  if ($trim -and $removed.Contains($trim)) { ++$moved; continue }
  $cpp = $cppExt -contains ([IO.Path]::GetExtension($path).TrimStart("."))
  $why = @()
  if ($l.Length -gt 120 -and -not $except["long $path"]) { $why += "$($l.Length) characters, over 120" }
  if ($l.Contains("`t") -and -not $except["tab $path"]) { $why += "a tab" }
  if ($cpp -and $l -match '\bfprintf\s*\(\s*stderr\b' -and -not $except["stderr $path"]) {
    $why += "fprintf(stderr): LOG_ERR / LOG_WRN / LOG_INF / LOG_DBG, or zlog::raw"
  }
  if ($why) { ++$bad; Write-Host "  ${path}:${n}: $($why -join '; ')" }
  if ($cpp -and $l -match 'getenv\("ARC_' -and $l -notmatch '\bstatic\b') {
    Write-Host "  (note) ${path}:${n}: getenv of a switch not on a static line: is it read once?"
  }
}
$what = "$($added.Count - $moved) added lines in $files files checked, $moved moved ones not, since $Base"
if ($bad) { Write-Host "test_style: $bad line(s) to fix ($what)"; exit 1 }
Write-Host "test_style: all passed ($what)"
