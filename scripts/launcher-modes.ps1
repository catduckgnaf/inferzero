# The launcher window's Mode row (docs/launcher-design.md, "Choosing the mode"), for the models with more than one mode
# (serverz --list-models "modes"). Nothing is chosen for the user: Start waits for the first choice of each model, which
# is kept. Dot-sourced by zero-launcher.ps1, after launcher-gpus.ps1; the rules are scripts\modes.ps1's.
$modeFile = Join-Path $env:USERPROFILE ".inferzero\mode-choice.tsv"
$script:modeSel = ""; $script:modeModel = ""
function Get-ModelModes { return @(@((Sel-Entry).modes) | Where-Object { $_ }) }
# a model selected: the mode kept for it, or none
function Load-ModeChoice {
  $g = Sel-Group
  if (-not $g -or $script:modeModel -eq "$($g.path)") { return }
  $script:modeModel = "$($g.path)"
  $s = (Read-ModeChoices $modeFile)["$($g.path)".ToLower()]
  $script:modeSel = $(if ($s -and (Get-ModelModes) -contains $s.mode) { $s.mode } else { "" })
}
function Update-ModeRow {
  $modes = Get-ModelModes
  foreach ($c in $script:modeParts) { $c.Visible = $modes.Count -gt 0 }
  if (-not $modes.Count) { return }
  $items = @($modes | ForEach-Object { [pscustomobject]@{ value = $_; label = (Get-ModeLabel $_) } })
  Update-Choices $modePanel $items $script:modeSel { param($v) $true } $modeTip
  $modeWhy.Text = $(if ($script:modeSel) { Get-ModeText $script:modeSel } else { "Choose one to start." })
  $modeWhy.ForeColor = $(if ($script:modeSel) { $Pal.sub } else { $Pal.warn })
}
# (-Session: a preset's, not kept as the model's)
function Set-ModeChoice([string]$mode, [switch]$Session) {
  $g = Sel-Group
  if (-not $g -or (Get-ModelModes) -notcontains $mode) { return }
  $script:modeSel = $mode; $script:modeModel = "$($g.path)"
  if (-not $Session) {
    try { Save-ModeChoice $modeFile "$($g.path)" $mode } catch {
      $msg.Text = "The mode could not be saved: $($_.Exception.Message)" }
  }
  Update-ModeRow; Update-Fit; Update-StartButton
}
# why Start cannot run ("": it can)
function Get-ModeStartReason {
  if ((Get-ModelModes).Count -and -not $script:modeSel) { return "Choose a mode" }
  return ""
}
