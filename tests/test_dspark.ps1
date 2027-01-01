# Inkling 2's DSpark drafter in the Windows launchers (issue #119), in a temporary folder, no GPU, no server:
#   1. scripts\dspark.ps1's Find-DSpark on a Hugging Face cache laid out as unsloth's repository is (the model and the
#      drafter in two snapshot folders), bartowski's (no drafter: unsloth's, by the model's name), a model in a
#      snapshot's subfolder, a folder of one's own, and a model with no drafter for it;
#   2. zero-server start -DryRun -Json with a stand-in bin\serverz.exe (built with the .NET Framework's csc.exe; it
#      only prints a model list): --dspark "<file>" for Inkling 2 by default, with -Drafter dspark / auto / <file> and
#      -DSpark <file>; none with -Drafter off, -DSpark off, -NoMtp or a preset's DSpark off; never --mtp for Inkling 2;
#      never --dspark for another model, and the wrong combinations refused; Spark-X2.6's drafter, which goes as
#      --dflash.
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_dspark.ps1   (and the same with pwsh)
# Prints "test_dspark: all passed" or each problem, and exits 1 then. Windows PowerShell 5.1 and 7.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $root "scripts\dspark.ps1")
$bad = New-Object System.Collections.Generic.List[string]
function Check([string]$what, [bool]$ok, [string]$got = "") { if (-not $ok) { $bad.Add("$what$(if ($got) { ": $got" })") } }
$T = Join-Path ([IO.Path]::GetTempPath()) ("inferzero-dspark-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
function New-File([string]$p) { New-Item -ItemType Directory -Force (Split-Path $p -Parent) | Out-Null; [IO.File]::WriteAllText($p, "x") ; return $p }
$oldData = $env:ARC_DATA_DIR
try {
  # ---- 1. the finder
  $hub = Join-Path $T "hub"
  $un = Join-Path $hub "models--unsloth--Inkling-2-Mini-GGUF\snapshots"
  $unModel = New-File "$un\8078d149\Inkling-2-Mini-UD-IQ4_XS.gguf"
  $unDraft = New-File "$un\45fd0876\dspark-Inkling-2-Mini-Q8_0.gguf"
  $unSub = New-File "$un\45fd0876\Mainline_Support\Inkling-2-Mini-UD-Q8_K_XL.gguf"
  $bart = New-File "$hub\models--bartowski--Inkling-2-Mini-GGUF\snapshots\ad66863f\Inkling-2-Mini-Q4_K_M.gguf"
  $other = New-File "$hub\models--someone--Inkling-3-Big-GGUF\snapshots\0001\Inkling-3-Big-Q4_K_M.gguf"
  $qwen = New-File "$hub\models--unsloth--Qwen3.5-4B-MTP-GGUF\snapshots\0002\Qwen3.5-4B-UD-Q4_K_XL.gguf"
  $spark = New-File "$T\spark\Spark-X2.6-4B-Q4_K_M.gguf"
  $ownModel = New-File "$T\own\Inkling-2-Mini-Q6_K.gguf"
  $ownDraft = New-File "$T\own\dspark-my-own.gguf"
  Check "family of dspark-Inkling-2-Mini-Q8_0.gguf" ((Get-DSparkFamily "dspark-Inkling-2-Mini-Q8_0.gguf") -eq "Inkling-2-Mini") (Get-DSparkFamily "dspark-Inkling-2-Mini-Q8_0.gguf")
  Check "family of dspark-Inkling-2-Mini-UD-Q4_K_XL.gguf" ((Get-DSparkFamily "dspark-Inkling-2-Mini-UD-Q4_K_XL.gguf") -eq "Inkling-2-Mini")
  Check "family of DSpark-Inkling-2-Mini-BF16.gguf" ((Get-DSparkFamily "DSpark-Inkling-2-Mini-BF16.gguf") -eq "Inkling-2-Mini")
  Check "unsloth: the drafter in another snapshot" ((Find-DSpark $unModel) -eq $unDraft) (Find-DSpark $unModel)
  Check "a model in a snapshot's subfolder" ((Find-DSpark $unSub) -eq $unDraft) (Find-DSpark $unSub)
  Check "bartowski: unsloth's drafter by the name" ((Find-DSpark $bart) -eq $unDraft) (Find-DSpark $bart)
  Check "another Inkling model: none" ((Find-DSpark $other) -eq "") (Find-DSpark $other)
  Check "a folder of one's own: the drafter next to it" ((Find-DSpark $ownModel $hub) -eq $ownDraft) (Find-DSpark $ownModel $hub)
  Check "no model file: none" ((Find-DSpark (Join-Path $T "missing.gguf")) -eq "")
  Check "arch words" ((Test-InklingArch "inkling2") -and (Test-InklingArch "inkling2_loop") -and -not (Test-InklingArch "qwen35") -and -not (Test-InklingArch ""))

  # ---- 2. zero-server -DryRun with a stand-in serverz.exe
  $csc = @("$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe", "$env:WINDIR\Microsoft.NET\Framework\v4.0.30319\csc.exe") | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
  if (-not $csc) {
    Write-Host "  (skipped the zero-server dry runs: no .NET Framework csc.exe to build the stand-in serverz.exe)"
  } else {
    $pkg = Join-Path $T "pkg"
    New-Item -ItemType Directory -Force (Join-Path $pkg "scripts"), (Join-Path $pkg "bin"), (Join-Path $T "data\presets") | Out-Null
    foreach ($f in "zero-server.ps1", "app-dir.ps1", "pc-kinds.ps1", "dspark.ps1", "modes.ps1",
        "restart-options.ps1") {
      Copy-Item -LiteralPath (Join-Path $root "scripts\$f") -Destination (Join-Path $pkg "scripts\$f")
    }
    $cs = Join-Path $T "stub.cs"
    [IO.File]::WriteAllText($cs, "using System; using System.IO;`nclass P { static int Main(string[] a) {`n  if (a.Length > 0 && a[0] == `"--list-models`") { Console.Out.Write(File.ReadAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, `"models.json`"))); return 0; }`n  Console.Error.WriteLine(`"stand-in serverz: --list-models only`"); return 1; } }`n")
    $null = & $csc /nologo /out:"$pkg\bin\serverz.exe" $cs
    if ($LASTEXITCODE -ne 0) { throw "csc could not build the stand-in serverz.exe" }
    function Row($alias, $path, $arch, [bool]$mtp) { [ordered]@{ name = $alias; file = (Split-Path $path -Leaf); path = $path; arch = $arch; supported = $true; mtp = $mtp; vision = $false; moe = $false; alias = $alias; short = ""; draft = "auto"; dflash = $false } }
    $list = @((Row "inkling-a" $unModel "inkling2_loop" $false), (Row "inkling-b" $bart "inkling2_loop" $false),
      (Row "inkling-c" $other "inkling2" $false), (Row "qwen-4b" $qwen "qwen35" $true),
      (Row "spark-4b" $spark "spark2_5" $true), (Row "spark-alone" $spark "spark2_5" $false))
    # (as serverz lists a model without an MTP block)
    foreach ($s in $list | Where-Object { $_.arch -eq "spark2_5" }) { $s.draft = "dflash" }
    [IO.File]::WriteAllText((Join-Path $pkg "bin\models.json"), (ConvertTo-Json -InputObject $list -Depth 4), (New-Object Text.UTF8Encoding $false))
    [IO.File]::WriteAllText((Join-Path $T "data\presets\nodsp.json"), '{"Model": "inkling-a", "DSpark": "off"}', (New-Object Text.UTF8Encoding $false))
    $env:ARC_DATA_DIR = Join-Path $T "data"
    $ps = (Get-Process -Id $PID).Path
    # (each a process of its own: the command line, or the error, and whether it failed)
    function Dry([string[]]$more) {
      $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
      try { $o = @(& $ps -NoProfile -ExecutionPolicy Bypass -File (Join-Path $pkg "scripts\zero-server.ps1") start @more -DryRun -Json -Port 18999 -Quiet 2>&1 | ForEach-Object { "$_" }) -join "`n"; $rc = $LASTEXITCODE }
      finally { $ErrorActionPreference = $old }
      $cmd = ""; try { $cmd = "$(($o | ConvertFrom-Json).command)" } catch {}
      return @{ out = $o; cmd = $cmd; ok = ($rc -eq 0 -and $cmd) }
    }
    $q = '"'
    $r = Dry @("-Model", "inkling-a")
    Check "Inkling 2 by default: --dspark, no --mtp" ($r.ok -and $r.cmd.Contains("--dspark $q$unDraft$q") -and $r.cmd -notmatch '--mtp') $r.out
    $r = Dry @("-Model", "inkling-b")
    Check "bartowski's Inkling 2: unsloth's drafter" ($r.ok -and $r.cmd.Contains("--dspark $q$unDraft$q")) $r.out
    foreach ($d in "dspark", "auto") {
      $r = Dry @("-Model", "inkling-a", "-Drafter", $d)
      Check "-Drafter $d" ($r.ok -and $r.cmd.Contains("--dspark $q$unDraft$q")) $r.out
    }
    foreach ($more in @(@("-Drafter", "off"), @("-DSpark", "off"), @("-NoMtp"), @("-Preset", "nodsp"))) {
      $r = Dry (@("-Model", "inkling-a") + $more)
      Check "$($more -join ' '): no drafter" ($r.ok -and $r.cmd -notmatch '--dspark' -and $r.cmd -notmatch '--mtp') $r.out
    }
    $r = Dry @("-Model", "inkling-a", "-DSpark", $ownDraft)
    Check "-DSpark <file>" ($r.ok -and $r.cmd.Contains("--dspark $q$ownDraft$q")) $r.out
    $r = Dry @("-Model", "inkling-a", "-Drafter", $ownDraft)
    Check "-Drafter <file>" ($r.ok -and $r.cmd.Contains("--dspark $q$ownDraft$q")) $r.out
    $r = Dry @("-Model", "inkling-c")
    Check "Inkling 2 with no drafter found: none" ($r.ok -and $r.cmd -notmatch '--dspark') $r.out
    $r = Dry @("-Model", "qwen-4b")
    Check "another model: --mtp, no --dspark" ($r.ok -and $r.cmd -match '--mtp' -and $r.cmd -notmatch '--dspark') $r.out
    $r = Dry @("-Model", "spark-4b", "-Drafter", "dspark")
    Check "Spark-X: -Drafter dspark" ($r.ok -and $r.cmd -match '--mtp' -and $r.cmd -notmatch '--dspark') $r.out
    $r = Dry @("-Model", "spark-4b", "-DSpark", $ownDraft)
    Check "Spark-X: -DSpark <file>" ($r.ok -and
       $r.cmd.Contains("--dflash $q$ownDraft$q") -and $r.cmd -notmatch '--dspark') $r.out
    $r = Dry @("-Model", "spark-4b", "-DSpark", "off")
    Check "Spark-X: -DSpark off" ($r.ok -and $r.cmd -match '--no-dflash' -and $r.cmd -notmatch '--dspark') $r.out
    $r = Dry @("-Model", "qwen-4b", "-Mode", "Balanced")
    Check "-Mode Balanced: --mode balanced" ($r.ok -and $r.cmd -match '--mode "?balanced') $r.out
    $refused = @(
      @{ what = "-Drafter dspark for another model"; args = @("-Model", "qwen-4b", "-Drafter", "dspark")
         msg = "has no DSpark drafter" },
      @{ what = "-Drafter dspark for Spark-X without one"; args = @("-Model", "spark-alone", "-Drafter", "dspark")
         msg = "no DSpark drafter was found" },
      @{ what = "-DSpark <file> for another model"; args = @("-Model", "qwen-4b", "-DSpark", $ownDraft)
         msg = "takes no DSpark drafter" },
      @{ what = "-Drafter mtp for Inkling 2"; args = @("-Model", "inkling-a", "-Drafter", "mtp"); msg = "DSpark drafter only" },
      @{ what = "-Drafter dspark with none found"; args = @("-Model", "inkling-c", "-Drafter", "dspark"); msg = "no DSpark drafter" },
      @{ what = "-DSpark <file> with -NoMtp"; args = @("-Model", "inkling-a", "-DSpark", $ownDraft, "-NoMtp"); msg = "-DSpark with -NoMtp" },
      @{ what = "-DSpark of a missing file"; args = @("-Model", "inkling-a", "-DSpark", (Join-Path $T "none.gguf")); msg = "no .gguf file" })
    foreach ($c in $refused) {
      $r = Dry $c.args
      Check "$($c.what) refused" (-not $r.ok -and $r.out.Contains($c.msg)) $r.out
    }
  }
} finally {
  $env:ARC_DATA_DIR = $oldData
  Remove-Item -LiteralPath $T -Recurse -Force -ErrorAction SilentlyContinue
}
if ($bad.Count) { $bad | ForEach-Object { Write-Host "  $_" }; Write-Host "test_dspark: $($bad.Count) problem(s)"; exit 1 }
Write-Host "test_dspark: all passed"
