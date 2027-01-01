# Which options a plain `zero-server restart` takes over (scripts\restart-options.ps1): no GPU, no server. The script
# with a stand-in server: test_launcher_modes.ps1. Windows PowerShell 5.1 and 7.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $root "scripts\restart-options.ps1")
$script:bad = 0; $script:n = 0
function Check([string]$what, $got, $want) {
  $script:n++
  if ("$got" -cne "$want") { $script:bad++; Write-Host "FAILED ${what}: got '$got', expected '$want'" }
}
# (through JSON, as server.json holds them)
function Kept($was, [string[]]$now = @(), [bool]$same = $true, [bool]$one = $false) {
  $j = $(if ($null -ne $was) { ConvertTo-Json (Get-GivenOptions $was) | ConvertFrom-Json })
  return Get-OptionsText (Select-KeptOptions $j $now $same $one)
}
# every name is an option of zero-server, with that default; and every other option is there or named here
$ps = @{}
$ast = [Management.Automation.Language.Parser]::ParseFile((Join-Path $root "scripts\zero-server.ps1"),
  [ref]$null, [ref]$null)
foreach ($p in $ast.ParamBlock.Parameters) {
  $ps[$p.Name.VariablePath.UserPath] = $(if ($p.DefaultValue) { $p.DefaultValue.Extent.Text } else { "" })
}
foreach ($k in $RestartDefaults.Keys) {
  Check "$k is an option" $ps.ContainsKey($k) $true
  $d = $RestartDefaults[$k]
  Check "$k's default" "$($ps[$k])".Trim('"') $(if ($d -is [bool]) { "" } else { "$d" })
}
$others = "Action Model Port Slots Gpus MainGpu Npu Mode ModeDefault Whisper WhisperDevice Asr WhisperMaxMinutes",
  "AsrSlots App NoMic Title Quiet Preset LogDir Add Remove DryRun Json Follow Lines Check Opt NoOpt DefaultOpt",
  "PlanGpus PlanModels PlanCards Defaults Exact" -join " " -split " "
Check "options neither kept nor named here (add a new one to RestartDefaults, or to this list)" `
  (@($ps.Keys | Where-Object { -not $RestartDefaults.Contains($_) -and $_ -notin $others }) -join " ") ""
foreach ($k in $RestartModelOnly) { Check "$k (one model's) is kept at all" $RestartDefaults.Contains($k) $true }

Check "nothing remembered (a server.json of before)" (Kept $null) ""
Check "defaults are not remembered" (Kept @{ Ctx = "auto"; Chunk = 0; ThinkBudget = 8192; SessionCacheGb = 8
    BudgetGb = -1; NoSwap = [switch]$false }) ""
$was = @{ Ctx = "8192"; Alias = "mine"; ListenHost = "0.0.0.0"; BudgetGb = 0; ExpertRamGb = 2.5; NoSwap = [switch]$true
  SessionDir = "D:\my chats" }
Check "all of them" (Kept $was) `
  '-Ctx 8192 -Alias mine -Host 0.0.0.0 -SessionDir "D:\my chats" -NoSwap -BudgetGb 0 -ExpertRamGb 2.5'
Check "those given now win" (Kept $was @("Ctx", "ListenHost", "SessionDir")) `
  "-Alias mine -NoSwap -BudgetGb 0 -ExpertRamGb 2.5"
Check "another model" (Kept $was @("Model") $false) `
  '-Host 0.0.0.0 -SessionDir "D:\my chats" -NoSwap -BudgetGb 0 -ExpertRamGb 2.5'
foreach ($c in @(
    @(@{ NoMtp = $true }, "Drafter", ""), @(@{ DFlash = "D:\d"; MtpDrafts = 2 }, "NoMtp", "-MtpDrafts 2"),
    @(@{ MtpModel = "D:\m.gguf" }, "NoMtp", ""), @(@{ NoMtp = $true }, "MtpModel", ""),
    @(@{ Drafter = "mtp" }, "DSpark", ""), @(@{ Vision = "off" }, "Mmproj", ""),
    @(@{ ExpertCacheGb = 4 }, "ExpertCachePct", ""), @(@{ NoPrefixCache = $true }, "PrefixCacheGb", ""),
    @(@{ GpuOrder = "1,0"; TensorSplit = "3,1"; SplitLayer = $true }, "Gpus", "-SplitLayer"),
    @(@{ GpuOrder = "1,0"; SplitLayer = $true }, "MainGpu", "-SplitLayer"))) {
  Check "$($c[0].Keys -join ', ') beside -$($c[1]) given now" (Kept $c[0] @($c[1])) $c[2]
}
Check "a split, back to one GPU" (Kept @{ GpuOrder = "1,0"; TensorSplit = "3,1"; SplitLayer = $true } @("Gpus") `
    $true $true) ""
Check "a split, as it was" (Kept @{ GpuOrder = "1,0"; TensorSplit = "3,1"; SplitLayer = $true }) `
  "-SplitLayer -TensorSplit 3,1 -GpuOrder 1,0"
Check "a number PowerShell 7 wrote" (Get-OptionsText (Select-KeptOptions (
      '{"SessionCacheGb":4.0,"ExpertRamGb":2.5}' | ConvertFrom-Json) @() $true)) "-SessionCacheGb 4 -ExpertRamGb 2.5"
if ($script:bad) { exit 1 }
Write-Output "test_restart_options: all passed ($($script:n) checks)"
