# The route table's check (docs/routes.md; docs/design-shared-gemm.md 6.0a): every kernel the engine can launch has a
# row there, so none is left behind by the migration. Host only, no GPU:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_route_table.ps1 [-Routes docs\routes.md]
# The kernels: each `__kernel void NAME` in zero/kernels/*.cl (a row "FILE.cl | NAME") and in the engine's own headers,
# zero/**/*.h (a row "HEADER.h (inline) | NAME"). The tools' and probes' kernels (bench/, tests/, zero/*.cpp) are not
# the engine's and have no rows. A kernel defined twice in one file (under #if) needs one row.
# Fails (exit 1) when:
#   MISSING  a kernel with no row: add it (scripts\gen-routes.ps1 regenerates the table from its family rules)
#   NONE     a row whose destination no family rule gave (**none** in the table): add a rule
#   STALE    a row whose kernel is gone from the code, unless its status says the old kernel was deleted
# Windows PowerShell 5.1 and PowerShell 7.
param([string]$Routes = "")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if (-not $Routes) { $Routes = Join-Path $root "docs\routes.md" }
if (-not (Test-Path $Routes)) { Write-Host "route_table: no $Routes"; exit 1 }

# the kernels in the code: "file|kernel"
$code = @{}
foreach ($f in Get-ChildItem (Join-Path $root "zero\kernels") -Filter *.cl) {
  foreach ($m in Select-String -Path $f.FullName -Pattern '^\s*__kernel\s+void\s+(\w+)' -Encoding UTF8) {
    $code["$($f.Name)|$($m.Matches[0].Groups[1].Value)"] = $true
  }
}
foreach ($f in Get-ChildItem (Join-Path $root "zero") -Recurse -Filter *.h) {
  foreach ($m in Select-String -Path $f.FullName -Pattern '__kernel\s+void\s+(\w+)' -Encoding UTF8) {
    $code["$($f.Name) (inline)|$($m.Matches[0].Groups[1].Value)"] = $true
  }
}

# the table's rows: | `file` | `kernel` | turn | destination | checked by | status |
$rows = @{}
$bad = 0
foreach ($l in (Get-Content $Routes -Encoding UTF8)) {
  if ($l -notmatch '^\|\s*`([^`]+)`\s*\|\s*`(\w+)`\s*\|') { continue }
  $key = "$($Matches[1])|$($Matches[2])"
  $c = $l.Trim().Trim('|') -split '\|'
  $status = $c[$c.Count - 1].Trim()
  $rows[$key] = $status
  if ($l -match '\*\*none\*\*') { Write-Host "NONE     $($key -replace '\|', ' | '): no family rule gave its destination"; $bad++ }
}

foreach ($k in ($code.Keys | Sort-Object)) {
  if (-not $rows.ContainsKey($k)) { Write-Host "MISSING  $($k -replace '\|', ' | '): a kernel with no row in docs/routes.md"; $bad++ }
}
foreach ($k in ($rows.Keys | Sort-Object)) {
  if (-not $code.ContainsKey($k) -and $rows[$k] -notmatch 'deleted') {
    Write-Host "STALE    $($k -replace '\|', ' | '): a row whose kernel is not in the code (status: $($rows[$k]))"; $bad++
  }
}
Write-Host "route_table: $($code.Count) kernels, $($rows.Count) rows, $bad problem(s)"
if ($bad) { exit 1 }
exit 0
