# scripts/switches.tsv is current: every ARC_* switch of src/arc_switches.h has a row with a kind and a fate
# (scripts/gen-switch-registry.ps1 -Check; design 6.0a point 2). After adding a switch, run scripts\gen-switch-list.ps1
# and then scripts\gen-switch-registry.ps1 (a switch no family rule matches needs a rule there). Host only, no GPU.
# Windows PowerShell 5.1 and PowerShell 7.
$ErrorActionPreference = "Stop"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path (Split-Path -Parent $PSScriptRoot) "scripts\gen-switch-registry.ps1") -Check
exit $LASTEXITCODE
