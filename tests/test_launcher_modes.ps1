# The models' modes in the Windows scripts (scripts\modes.ps1; docs/design-three-modes.md): the switches of before
# 2026-12-25 in today's words, the mode in a running server's saved options and in a preset, each model's kept choice,
# and zero-server / zero-pi refusing the old switches. No GPU, no window, no server. Windows PowerShell 5.1 and 7.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $root "scripts\modes.ps1")
$script:bad = 0; $script:n = 0
function Check([string]$what, $got, $want) {
  $script:n++
  if ("$got" -cne "$want") { $script:bad++; Write-Host "FAILED ${what}: got '$got', expected '$want'" }
}
foreach ($c in @(@("-Fast", "-Mode fast"), @("--fast", "-Mode fast"), @("-NoPrecise", "-Mode fast"),
    @("--faster-precise", "-Mode balanced"), @("-FasterPrecise", "-Mode balanced"), @("-PreciseF16", "-Mode precise"),
    @("--precise-f16", "-Mode precise"), @("--mode", ""), @("-Slots", ""))) {
  Check "old switch $($c[0])" (Get-OldModeHint $c[0]) $c[1]
}
foreach ($c in @(@("--npu off --mode balanced --slots 2", "balanced"), @("--mode fast", "fast"), @("", ""),
    @("--npu off", ""), @("--fast", "fast"), @("--faster-precise", "balanced"), @("--precise-f16|x", "precise"),
    @("--precise", ""), @("--model faster --modest fast", ""))) {
  Check "saved options '$($c[0])'" (Get-FlagsMode $c[0]) $c[1]
}
foreach ($c in @(@('{"Mode":"Precise"}', "precise"), @('{"Fast":true}', "fast"), @('{"Fast":false}', ""),
    @('{"NoPrecise":true}', "fast"), @('{"FasterPrecise":true}', "balanced"), @('{"PreciseF16":true}', "precise"),
    @('{"Precise":true,"Ctx":"auto"}', ""), @('{"Mode":"quick"}', ""))) {
  Check "preset $($c[0])" (Get-PresetMode ($c[0] | ConvertFrom-Json)) $c[1]
}
$dir = Join-Path ([IO.Path]::GetTempPath()) ("iz-modes-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory $dir | Out-Null
try {
  $f = Join-Path $dir "kept\mode-choice.tsv"
  Check "nothing kept" (Read-ModeChoices $f).Count 0
  Save-ModeChoice $f "C:\models\Qw${([char]0xe9)}n4.gguf" "fast"
  Save-ModeChoice $f "C:\models\flash.gguf" "precise"
  Save-ModeChoice $f "c:\MODELS\flash.gguf" "balanced"
  $h = Read-ModeChoices $f
  Check "two models kept" $h.Count 2
  Check "the last choice counts, any case" $h["c:\models\flash.gguf"].mode "balanced"
  [IO.File]::AppendAllText($f, "no tab`nC:\x.gguf`tquick`n")
  Check "a broken line left out" (Read-ModeChoices $f).Count 2

  # the scripts, as a user runs them (each a process of its own, its files in the temporary folder)
  $ps = (Get-Process -Id $PID).Path
  function Run([string]$script, [string[]]$more) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { return ((@(& $ps -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "scripts\$script") @more 2>&1) |
          ForEach-Object { "$_" }) -join " ") -replace '\s+', ' ' }
    finally { $ErrorActionPreference = $old }
  }
  foreach ($c in @(@("zero-server.ps1", @("start", "-Fast", "-DryRun"), "-Fast is now -Mode fast"),
      @("zero-server.ps1", @("start", "--faster-precise", "-DryRun"), "is now -Mode balanced"),
      @("zero-pi.ps1", @("--precise-f16"), "--precise-f16 is now --mode precise"),
      @("zero-pi.ps1", @("--mode", "quick"), "takes fast, balanced or precise"))) {
    $o = Run $c[0] $c[1]
    Check "$($c[0]) $($c[1] -join ' ') ($o)" $o.Contains($c[2]) $true
  }
} finally { [IO.Directory]::Delete($dir, $true) }
if ($script:bad) { exit 1 }
Write-Output "test_launcher_modes: all passed ($($script:n) checks)"
