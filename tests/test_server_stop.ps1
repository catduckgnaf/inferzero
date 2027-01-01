# zero-server.ps1's Stop-Arc with stand-ins: no GPU, no server, nothing really stopped or waited for. The start that
# waits for a server removes the state file when that server ends, so it may be gone before the stop removes it (#123):
# the stop must still wait for the old server's end and its memory. Windows PowerShell 5.1 and 7.
$ErrorActionPreference = "Stop"
$file = Join-Path (Split-Path $PSScriptRoot -Parent) "scripts\zero-server.ps1"
$script:bad = 0; $script:n = 0
function Check([string]$what, $got, $want) {
  $script:n++
  if ("$got" -cne "$want") { $script:bad++; Write-Host "FAILED ${what}: got '$got', expected '$want'" }
}
$ast = [Management.Automation.Language.Parser]::ParseFile($file, [ref]$null, [ref]$null)
$def = [Management.Automation.Language.FunctionDefinitionAst]
$fn = $ast.Find({ param($a) $a -is $def -and $a.Name -eq "Stop-Arc" }, $true)
if (-not $fn) { throw "zero-server.ps1 has no Stop-Arc" }
. ([scriptblock]::Create($fn.Extent.Text))

# (functions win over cmdlets of the same name)
$root = "C:\nowhere"; $Port = 18999
function Read-ServerState($f) { return $script:state }
function Get-Process { [CmdletBinding()] param($Id, $Name)
  if ($Id) { return [pscustomobject]@{ Id = $Id; ProcessName = "serverz" } } }
function Get-CimInstance { [CmdletBinding()] param($ClassName, $Filter) }
function Wait-Process { [CmdletBinding()] param([Parameter(ValueFromPipeline)]$InputObject, $Timeout) }
function Start-Sleep { [CmdletBinding()] param($Seconds) $script:slept += $Seconds }
function Say($t) { $script:said += $t }
function Stop-One($p) { $script:ended += "$($p.Id)"; if ($script:race) { [IO.File]::Delete($stateFile) } }

$stateFile = [IO.Path]::GetTempFileName()
try {
  foreach ($c in @(@("the file still there", $false, 18999, "True", "42", 5, $false),
      @("the file gone meanwhile", $true, 18999, "True", "42", 5, $false),
      @("another port's server", $false, 18998, "False", "", 0, $true))) {
    [IO.File]::WriteAllText($stateFile, "{}")
    $script:state = [pscustomobject]@{ pid = 42; port = $c[2] }
    $script:race = $c[1]; $script:slept = 0; $script:said = ""; $script:ended = ""
    $err = ""; $r = ""
    try { $r = Stop-Arc } catch { $err = "$_" }
    Check "$($c[0]): no error" $err ""
    Check "$($c[0]): stopped" $r $c[3]
    Check "$($c[0]): the process ended" $script:ended $c[4]
    Check "$($c[0]): the pause for the old memory" $script:slept $c[5]
    Check "$($c[0]): the state file kept" (Test-Path -LiteralPath $stateFile) $c[6]
  }
} finally { [IO.File]::Delete($stateFile) }
if ($script:bad) { Write-Output "test_server_stop: $($script:bad) of $($script:n) FAILED"; exit 1 }
Write-Output "test_server_stop: all passed ($($script:n) checks)"
