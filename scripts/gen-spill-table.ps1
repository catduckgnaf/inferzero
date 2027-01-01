# scripts/gen-spill-table.ps1: the register-spill table of docs/spills.md, from every GitHub issue and comment that
# quotes inferzero's "kernel X spills N bytes per thread to memory (build options: ...)" warning, plus the laptop's own.
# The warning is the driver's own count (zeKernelGetProperties' spillMemSize, zero/clrt.h), from the compiler in the
# user's driver, so it is what that GPU really runs; ocloc's offline count is not (docs/spills.md says why).
# Needs gh (signed in). Run from the repository's root, in Windows PowerShell 5.1 or PowerShell 7:
#   scripts\gen-spill-table.ps1 [-Out docs\spills-table.md] [-Raw <tsv of every row>]
# A new issue with spill lines: add its card to $card below, so its rows say which GPU kind they are.
param([string]$Out = "docs\spills-table.md", [string]$Raw = "")
$ErrorActionPreference = "Stop"
$card = @{
  "#1" = "unknown iGPU (gee456; 16-lane, driver 9175)"; "#5" = "140T (Xe-LPG+)"; "#11" = "140T, 285H (Xe-LPG+)";
  "#76" = "Iris Xe, i7-1355U (Xe-LP)"; "#83" = "B580 (Xe2-HPG)"; "#97" = "Core Ultra 5 250K Plus (Xe-LPG, Arrow Lake-S)";
  "#98" = "Pro B70 (Xe2-HPG)"; "#99" = "A380 (Xe-HPG)"; "#101" = "Pro B70 (Xe2-HPG)"; "#102" = "A770 (Xe-HPG)";
  "#106" = "A770 (Xe-HPG)"; "#114" = "Pro B60 (Xe2-HPG)"; "#115" = "Pro B50 (Xe2-HPG)"
}
# (the laptop's own: Phase 0's E runs, 2026-12-01, the 125H's Xe-LPG on driver 9175; the plan's item 8)
# (a third element: the launcher option the form takes, found by the kit's step S, 2026-12-01: not a default form)
$laptop = @(@("moe_gateup_q", 1600), @("moe_gateup_q", 96), @("moe_down_q", 1248), @("moe_down_q", 128), @("moe_rg", 768),
  @("gdn_conv", 1600), @("gdn_conv", 1024), @("attn_prep", 224), @("h8r_act", 1600, "ARC_H8_Q2=1"))
$rows = New-Object System.Collections.ArrayList
$seen = @{}
foreach ($n in @(gh issue list --state all --limit 500 --json number --jq '.[].number')) {
  $j = gh issue view $n --json body,comments | ConvertFrom-Json
  $texts = @($j.body) + @(@($j.comments) | ForEach-Object { $_.body })
  foreach ($t in $texts) {
    if (-not $t) { continue }
    foreach ($m in [regex]::Matches($t, 'kernel (\w+) spills (\d+) bytes per thread to memory \(build options: ([^)]*)\)')) {
      $opts = (($m.Groups[3].Value -replace '-cl-std=CL3\.0', '' -replace '-cl-mad-enable', '') -replace '\s+', ' ').Trim()
      $key = "#$n|$($m.Groups[1].Value)|$($m.Groups[2].Value)|$opts"
      if ($seen.ContainsKey($key)) { continue }
      $seen[$key] = 1
      $c = if ($card.ContainsKey("#$n")) { $card["#$n"] } else { "#${n}: add its card to the script" }
      [void]$rows.Add([pscustomobject]@{ issue = "#$n"; card = $c; kernel = $m.Groups[1].Value; bytes = [int]$m.Groups[2].Value; opts = $opts })
    }
  }
}
foreach ($x in $laptop) {
  $src = $(if ($x.Count -gt 2) { "laptop, with $($x[2])" } else { "laptop" })
  [void]$rows.Add([pscustomobject]@{ issue = $src; card = "125H, the laptop (Xe-LPG)"; kernel = $x[0]; bytes = $x[1]; opts = "" })
}
if ($Raw) {
  $r = ($rows | ForEach-Object { "$($_.issue)`t$($_.card)`t$($_.kernel)`t$($_.bytes)`t$($_.opts)" }) -join "`n"
  $Raw = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Raw)
  [IO.File]::WriteAllText($Raw, $r + "`n", (New-Object Text.UTF8Encoding $false))
}
$ic = [Globalization.CultureInfo]::InvariantCulture
$sb = New-Object Text.StringBuilder
[void]$sb.Append("| Kernel | GPU | Bytes a thread | Forms | Reported in |`n|---|---|---|---|---|`n")
# (largest spill first; ties by kernel and GPU, so 5.1 and 7 write the same file)
$groups = @($rows | Group-Object kernel, card | Sort-Object @{ Expression = { ($_.Group | Measure-Object bytes -Maximum).Maximum }; Descending = $true },
  @{ Expression = { $_.Group[0].kernel } }, @{ Expression = { $_.Group[0].card } })
foreach ($g in $groups) {
  $mn = ($g.Group | Measure-Object bytes -Minimum).Minimum
  $mx = ($g.Group | Measure-Object bytes -Maximum).Maximum
  $b = if ($mn -eq $mx) { [string]::Format($ic, "{0:N0}", $mx) } else { [string]::Format($ic, "{0:N0}-{1:N0}", $mn, $mx) }
  $forms = @($g.Group | Where-Object { $_.opts } | ForEach-Object { $_.opts } | Select-Object -Unique).Count
  $iss = (@($g.Group | ForEach-Object { $_.issue } | Select-Object -Unique) | Sort-Object) -join ", "
  [void]$sb.Append("| ``$($g.Group[0].kernel)`` | $($g.Group[0].card) | $b | $(if ($forms) { $forms } else { '-' }) | $iss |`n")
}
# (.NET takes a relative path from the process's folder, not from PowerShell's)
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
[IO.File]::WriteAllText($Out, $sb.ToString(), (New-Object Text.UTF8Encoding $false))
"spill rows: $($rows.Count), kernel and GPU pairs: $($groups.Count) -> $Out"
