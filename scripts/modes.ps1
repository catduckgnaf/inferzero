# The modes of the models that have more than one (docs/design-three-modes.md): fast, balanced, precise, the same names
# in serverz --mode, zero-server -Mode, zero-pi --mode, both launchers and the web UI. Dot-sourced by zero-server.ps1,
# zero-pi.ps1 and zero-launcher.ps1; tests\test_launcher_modes.ps1 checks it. Windows PowerShell 5.1 or 7.
$ModeNames = @("fast", "balanced", "precise")
function Get-ModeLabel([string]$mode) {
  if ($mode) { return $mode.Substring(0, 1).ToUpper() + $mode.Substring(1) }
  return ""
}
function Get-ModeText([string]$mode) {
  switch ($mode) {
    "fast" { return "The fastest; less exact, most of all on code and tables." }
    "balanced" { return "Faster than Precise and nearly as exact, with less memory." }
    "precise" { return "The closest to full precision, and the slowest." }
  }
  return ""
}
# a switch of before 2026-12-25 (-Fast, --faster-precise, ... ) in today's words; "" for any other
# (-Precise meant the model's own default: no one name for it)
function Get-OldModeHint([string]$name) {
  switch ($name.TrimStart("-").ToLower() -replace '-', '') {
    "fast" { return "-Mode fast" }
    "noprecise" { return "-Mode fast" }
    "fasterprecise" { return "-Mode balanced" }
    "precisef16" { return "-Mode precise" }
    "precise" { return "-Mode balanced (Qwen4's default) or -Mode precise (Flash Next's)" }
  }
  return ""
}
# the mode in a server's saved options (its state file), also one started before 2026-12-25; "" when none was given
function Get-FlagsMode([string]$flags) {
  if ($flags -match '(^|\s)--mode (fast|balanced|precise)(\s|\||$)') { return $Matches[2] }
  if ($flags -match '(^|\s)--precise-f16(\s|\||$)') { return "precise" }
  if ($flags -match '(^|\s)--faster-precise(\s|\||$)') { return "balanced" }
  if ($flags -match '(^|\s)--fast(\s|\||$)') { return "fast" }
  return ""
}
# the options of before 2026-12-25 that chose a mode (-Opt faster_precise, options.json's "fn_precise": "off"), from
# their ids and values: a mode, "default" (precise mode on meant the model's own) or "" when they chose none
$OldModeOpts = @("fn_precise", "faster_precise")
function Get-OptMode($choices) {
  $f = "$($choices['faster_precise'])".ToLower(); $p = "$($choices['fn_precise'])".ToLower()
  if ($f -and $f -notin "off", "0") { return "balanced" }
  switch ($p) {
    "" { return "" }
    "off" { return "fast" }
    "0" { return "fast" }
    "1" { return "precise" }
    "2" { return "balanced" }
  }
  return "default"
}
# one of a preset's lists (Opt, NoOpt, DefaultOpt: a list or "a,b") without those options
function Remove-OldModeOpts($list) {
  return @($list | ForEach-Object { "$_" -split ',' } |
      Where-Object { $_ -and ($_.Trim() -split '=')[0] -notin $OldModeOpts })
}
# the mode of a preset's keys, Mode or a switch or option of before; "default" for -Precise, which meant the model's
# own (a running server's mode is not kept then); "" when it has none
function Get-PresetMode($preset) {
  $on = @{}
  foreach ($p in $preset.PSObject.Properties) { $on[$p.Name] = $p.Value }
  if ("$($on['Mode'])" -in $ModeNames) { return "$($on['Mode'])".ToLower() }
  if ($on["Fast"] -eq $true -or $on["NoPrecise"] -eq $true) { return "fast" }
  if ($on["PreciseF16"] -eq $true) { return "precise" }
  if ($on["FasterPrecise"] -eq $true) { return "balanced" }
  $o = @{}
  foreach ($e in @($on["Opt"] | ForEach-Object { "$_" -split ',' })) {
    $id, $v = $e.Trim() -split '=', 2
    if ($id -in $OldModeOpts) { $o[$id] = $(if ($v) { $v } else { "on" }) }
  }
  foreach ($e in @($on["NoOpt"] | ForEach-Object { "$_" -split ',' })) {
    if ($e.Trim() -in $OldModeOpts) { $o[$e.Trim()] = "off" }
  }
  $m = Get-OptMode $o
  if ($m) { return $m }
  if ($on["Precise"] -eq $true) { return "default" }
  return ""
}
# the launcher's choice for each model file, one line each: path<TAB>mode (zero-launcher.sh keeps its own)
function Read-ModeChoices([string]$file) {
  $h = @{}
  if (Test-Path -LiteralPath $file) {
    foreach ($l in @(Get-Content -Encoding UTF8 -LiteralPath $file -ErrorAction SilentlyContinue)) {
      $f = "$l" -split "`t"
      if ($f.Count -ge 2 -and $f[0] -and $f[1] -in $ModeNames) { $h[$f[0].ToLower()] = @{ path = $f[0]; mode = $f[1] } }
    }
  }
  return $h
}
function Save-ModeChoice([string]$file, [string]$model, [string]$mode) {
  $h = Read-ModeChoices $file
  $h[$model.ToLower()] = @{ path = $model; mode = $mode }
  $t = (@($h.Values | Sort-Object { $_.path } | ForEach-Object { "$($_.path)`t$($_.mode)" }) -join "`n") + "`n"
  New-Item -ItemType Directory -Force (Split-Path $file -Parent) | Out-Null
  [IO.File]::WriteAllText($file, $t, (New-Object Text.UTF8Encoding $false))
}
