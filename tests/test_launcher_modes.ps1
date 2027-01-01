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
    @('{"Precise":true,"Ctx":"auto"}', "default"), @('{"Mode":"quick"}', ""),
    @('{"Opt":"copy_draft,faster_precise"}', "balanced"),
    @('{"NoOpt":["fn_precise"]}', "fast"), @('{"Opt":["fn_precise"]}', "default"),
    @('{"DefaultOpt":"fn_precise"}', ""))) {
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

  # the helpers the scripts share (scripts\app-dir.ps1)
  . (Join-Path $root "scripts\app-dir.ps1")
  foreach ($c in @(@("qwen4", "qwen4"), @("D:\my chats\", '"D:\my chats\\"'), @('"C:\a b.gguf"', '"C:\a b.gguf"'),
      @("my id", '"my id"'), @("auto", "auto"))) {
    Check "a value for a command line: $($c[0])" (Format-ArgValue $c[0]) $c[1]
    Check "and back: $($c[0])" (Read-ArgValue (Format-ArgValue $c[0])) $c[0].Trim('"')
  }
  foreach ($c in @(@("", "127.0.0.1"), @("0.0.0.0", "127.0.0.1"), @("localhost", "127.0.0.1"), @("::", "[::1]"),
      @("192.168.1.5", "192.168.1.5"), @("[fe80::1]", "[fe80::1]"))) {
    Check "the address to reach -ListenHost '$($c[0])'" (Get-UrlHost $c[0]) $c[1]
  }
  $h = [pscustomobject]@{ port = 8090; extra = "--host 192.168.1.5|think 8192" }
  Check "a running server's address" (Get-StateHost $h 8090) "192.168.1.5"
  Check "another port's server" (Get-StateHost $h 8091) ""
  [IO.File]::WriteAllText((Join-Path $dir "cut.json"), '{"pid": 1')
  Check "a server.json cut short" ($null -eq (Read-ServerState (Join-Path $dir "cut.json"))) $true
  Check "no server.json" ($null -eq (Read-ServerState (Join-Path $dir "none.json"))) $true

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

  # zero-server against a server that only answers GETs (no GPU, no model): the scripts copied beside an empty
  # bin\serverz.exe, the model list from a file (-PlanModels), the data folder in the temporary one; -DryRun's
  # command is read
  $fake = Join-Path $dir "app"
  New-Item -ItemType Directory (Join-Path $fake "bin"), (Join-Path $fake "scripts"),
    (Join-Path $dir "data\presets") | Out-Null
  Copy-Item (Join-Path $root "scripts\*") (Join-Path $fake "scripts") -Recurse
  [IO.File]::WriteAllText((Join-Path $fake "bin\serverz.exe"), "")
  $enc = New-Object Text.UTF8Encoding $false
  function Write-Text([string]$name, [string]$text) { [IO.File]::WriteAllText((Join-Path $dir $name), $text, $enc) }
  foreach ($g in "qwen4.gguf", "flash.gguf", "mine.gguf") { Write-Text $g "" }
  function New-Model([string]$id, [string]$file, [string]$mode) {
    return [ordered]@{ name = "org/$id-GGUF"; file = $file; path = (Join-Path $dir $file); bytes = 1; arch = "qwen4exp"
      supported = $true; vision = $true; mtp = $false; moe = $true; alias = $id; short = ""; base = $id; tags = ""
      ctx = 1000; ctx_train = 9000; mode = $mode; modes = @("fast", "balanced", "precise")
      variants = @(foreach ($v in @(@("fast", "0"), @("balanced", "2"), @("precise", "1"))) {
        [ordered]@{ suffix = "-$($v[0])"; option = "fn_precise"; value = $v[1];
          alias = "$id-$($v[0])"; ctx = 2000 } }) }
  }
  $list = @((New-Model "qwen4" "qwen4.gguf" "balanced"), (New-Model "flash-next" "flash.gguf" "precise"))
  Write-Text "models.json" (ConvertTo-Json $list -Depth 6)
  # (/v1/models of a server whose loaded model is $id in $mode; $of: the model's own entry, "" when it is that one)
  function Get-ServedJson([string]$id, [string]$mode, [string]$of) {
    $b = $(if ($of) { $of } else { $id })
    $e = [ordered]@{ id = $id; loaded = $true; mode = $mode
      modes = @("fast", "balanced", "precise" | ForEach-Object { @{ mode = $_; id = "$b-$_" } }) }
    if ($of) { $e.variant_of = $of }
    return ConvertTo-Json @{ data = @($e) } -Depth 6
  }
  $tcp = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, 0)
  $tcp.Start()
  $port = $tcp.LocalEndpoint.Port
  $served = [hashtable]::Synchronized(@{ body = "{}" })
  $srv = [PowerShell]::Create()
  $null = $srv.AddScript({ param($tcp, $served)
    while ($true) {
      try { $c = $tcp.AcceptTcpClient() } catch { return }
      try {
        $st = $c.GetStream()
        $null = $st.Read((New-Object byte[] 8192), 0, 8192)
        $b = [Text.Encoding]::UTF8.GetBytes($served.body)
        $h = "HTTP/1.1 200 OK`r`nContent-Type: application/json`r`nContent-Length: $($b.Length)`r`n" +
          "Connection: close`r`n`r`n"
        $h = [Text.Encoding]::ASCII.GetBytes($h)
        $st.Write($h, 0, $h.Length); $st.Write($b, 0, $b.Length)
      } catch {} finally { $c.Close() }
    }
  }).AddArgument($tcp).AddArgument($served)
  $null = $srv.BeginInvoke()
  $dataBefore = $env:ARC_DATA_DIR
  $env:ARC_DATA_DIR = Join-Path $dir "data"
  try {
    $rootBefore = $root; $root = $fake
    function Plan([string[]]$more, [int]$at = $port) {
      return Run "zero-server.ps1" ($more + @("-Port", "$at", "-DryRun", "-PlanModels", (Join-Path $dir "models.json")))
    }
    function Write-State([string]$file, [string]$id, [string]$flags) {
      Write-Text "data\server.json" (ConvertTo-Json @{ path = (Join-Path $dir $file); alias = $id; engine = "zero"
        extra = "$flags|think 8192"; ctx = "auto"; port = $port })
    }
    # restart: the model and mode loaded now, not the ones the server was started with
    Write-State "qwen4.gguf" "qwen4" ""
    $served.body = Get-ServedJson "flash-next-fast" "fast" "flash-next"
    $o = Plan @("restart")
    Check "restart after the web UI's switch: its model ($o)" $o.Contains("flash.gguf") $true
    Check "restart after the web UI's switch: its mode ($o)" $o.Contains("--mode fast") $true
    $o = Plan @("restart", "-Mode", "precise")
    Check "restart -Mode wins ($o)" ($o.Contains("flash.gguf") -and $o.Contains("--mode precise")) $true
    # a file outside the model folders: -Mode counts there too
    Write-State "mine.gguf" "mine" ""
    $served.body = Get-ServedJson "mine" "balanced" ""
    $mine = Join-Path $dir "mine.gguf"
    $o = Plan @("start", "-Model", $mine, "-Mode", "fast")
    Check "another mode for a file of one's own ($o)" $o.Contains("would switch the running server") $true
    $o = Plan @("start", "-Model", $mine, "-Mode", "balanced")
    Check "the same mode keeps it ($o)" $o.Contains("would keep the running server") $true
    # a preset of before 2026-12-25 that asked for the model's own mode, while the server runs in Fast
    Write-State "qwen4.gguf" "qwen4" "--mode fast"
    $served.body = Get-ServedJson "qwen4" "fast" ""
    Write-Text "data\presets\own.json" '{"Model":"qwen4","Precise":true}'
    $o = Plan @("start", "-Preset", "own")
    Check "an old -Precise preset leaves Fast ($o)" ($o.Contains("would switch") -and -not $o.Contains("--mode")) $true
    # restart takes the options of the start (the rule itself: test_restart_options.ps1): what a start remembers, from
    # its dry run, put into server.json; then the restart's command
    $j = (Plan @("start", "-Model", "qwen4", "-Ctx", "4096", "-Host", "0.0.0.0", "-Mmproj", $mine, "-NoTerminal",
        "-ExpertRamGb", "2.5", "-Json")) | ConvertFrom-Json
    Check "a start remembers" (($j.given.PSObject.Properties | ForEach-Object { $_.Name }) -join " ") `
      "Ctx Mmproj ListenHost ExpertRamGb NoTerminal"
    function Write-Given($given, [string]$id = "qwen4", [string]$flags = "") {
      Write-Text "data\server.json" (ConvertTo-Json @{ path = (Join-Path $dir "qwen4.gguf"); alias = $id
        engine = "zero"; extra = "$flags|think 8192"; ctx = "4096"; port = $port; given = $given })
    }
    Write-Given $j.given
    $served.body = Get-ServedJson "qwen4" "balanced" ""
    $o = Plan @("restart")
    Check "restart: all of them ($o)" ($o.Contains("--ctx 4096") -and $o.Contains("--host 0.0.0.0") -and
      $o.Contains("--mmproj") -and $o.Contains("--no-terminal") -and $o.Contains("--expert-ram-gb 2.5") -and
      $o.Contains("Kept from the running server: -Ctx 4096 -Mmproj")) $true
    $o = Plan @("restart", "-Ctx", "auto", "-Host", "127.0.0.1")
    Check "restart: those given now win ($o)" ($o.Contains("--ctx auto") -and $o.Contains("--host 127.0.0.1") -and
      -not $o.Contains("0.0.0.0") -and $o.Contains("--no-terminal")) $true
    $served.body = Get-ServedJson "qwen4-fast" "fast" "qwen4"
    $o = Plan @("restart")
    Check "restart: the same model in another mode ($o)" ($o.Contains("--ctx 4096") -and
      $o.Contains("--mode fast")) $true
    foreach ($c in @(@("flash-next", @("restart")), @("qwen4", @("restart", "-Model", "flash-next")))) {
      $served.body = Get-ServedJson $c[0] "balanced" ""
      $o = Plan $c[1]
      Check "restart: another model leaves its options out ($o)" ($o.Contains("flash.gguf") -and
        -not $o.Contains("--ctx 4096") -and -not $o.Contains("--mmproj") -and $o.Contains("--host 0.0.0.0")) $true
    }
    $served.body = Get-ServedJson "qwen4" "fast" ""
    Write-Given $j.given "qwen4" "--slots 2 --mode fast"
    $o = Plan @("restart")
    Check "restart: slots and mode named too ($o)" $o.Contains("server: -Slots 2 -Mode fast -Ctx 4096") $true
    $o = Plan @("restart", "-Defaults", "-NoSwap")
    Check "restart -Defaults ($o)" ($o.Contains("--no-swap") -and -not $o.Contains("Kept from") -and
      -not ($o -match "--(host|slots|mode|mmproj|no-terminal|expert-ram-gb)\b|--ctx 4096")) $true
    Write-Text "data\presets\swap.json" '{"Model":"qwen4","NoSwap":true}'
    $o = Plan @("restart", "-Preset", "swap")
    Check "restart -Preset: the preset's own set ($o)" ($o.Contains("--no-swap") -and
      -not $o.Contains("--host")) $true
    $o = Plan @("start", "-Model", "qwen4", "-NoSwap")
    Check "a start takes none over ($o)" ($o.Contains("--no-swap") -and -not $o.Contains("--host")) $true
    Write-State "qwen4.gguf" "qwen4" "--slots 2"
    $o = Plan @("restart")
    Check "a server.json of before: as before ($o)" ($o.Contains("--slots 2") -and -not $o.Contains("--ctx 4096")) $true
    # start -Exact (the launcher's Start): an option put back to its default restarts the server that has it
    function Write-Run([string]$flags, [string]$ctx, [string]$chunk) {
      Write-Text "data\server.json" (ConvertTo-Json @{ path = (Join-Path $dir "qwen4.gguf"); alias = "qwen4"
        engine = "zero"; extra = "$flags|think 8192"; ctx = $ctx; chunk = $chunk; sess = "8"; port = $port })
    }
    $served.body = Get-ServedJson "qwen4" "balanced" ""
    Write-Run "" "auto" "default"
    $o = Plan @("start", "-Model", "qwen4", "-Exact")
    Check "-Exact: the same options keep it ($o)" $o.Contains("would keep the running server") $true
    foreach ($c in @(@("--host 0.0.0.0", "auto", "default", "the network"), @("--slots 2", "auto", "default", "slots"),
        @("", "4096", "default", "the context"), @("", "auto", "512", "the chunk"))) {
      Write-Run $c[0] $c[1] $c[2]
      $o = Plan @("start", "-Model", "qwen4", "-Exact")
      Check "-Exact: $($c[3]) back to its default ($o)" ($o.Contains("would switch the running server") -and
        -not ($o -match "--host 0|--slots 2|--ctx 4096|--chunk 512")) $true
    }
    Write-Run "--slots 2" "auto" "default"
    $o = Plan @("restart", "-Exact")
    Check "-Exact is start's ($o)" $o.Contains("-Exact is for zero-server start") $true
    # a server.json cut short: as none
    Write-Text "data\server.json" '{"pid": 12'
    $o = Plan @("start", "-Model", "qwen4")
    Check "a damaged server.json ($o)" $o.Contains("Dry run") $true
    $o = Plan @("start", "-Defaults")
    Check "-Defaults is restart's ($o)" $o.Contains("-Defaults is for zero-server restart") $true
    [IO.File]::Delete((Join-Path $dir "data\server.json"))
    # the options of before 2026-12-25, in a preset and in options.json (nothing runs on this port)
    $tcp2 = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, 0)
    $tcp2.Start(); $free = $tcp2.LocalEndpoint.Port; $tcp2.Stop()
    foreach ($c in @(@('{"Model":"qwen4","Opt":"faster_precise"}', "balanced"),
        @('{"Model":"qwen4","NoOpt":["fn_precise"]}', "fast"),
        @('{"Model":"qwen4","NoOpt":["fn_precise"],"Mode":"precise"}', "precise"))) {
      Write-Text "data\presets\old.json" $c[0]
      $o = Plan @("start", "-Preset", "old") $free
      Check "preset $($c[0]) ($o)" $o.Contains("--mode $($c[1])") $true
    }
    foreach ($c in @(@('{"fn_precise":"off"}', "fast"), @('{"faster_precise":"on"}', "balanced"))) {
      Write-Text "data\options.json" $c[0]
      $o = Plan @("start", "-Model", "qwen4") $free
      Check "saved options $($c[0]) ($o)" ($o.Contains("--mode $($c[1])") -and $o.Contains("options.json")) $true
      $o = Plan @("start", "-Model", "qwen4", "-Mode", "precise") $free
      Check "-Mode over saved options $($c[0]) ($o)" $o.Contains("--mode precise") $true
    }
    # -Mmproj on a model the list has no projector for: --no-mmproj after it would undo it
    $list[0].vision = $false
    Write-Text "models.json" (ConvertTo-Json $list -Depth 6)
    $o = Plan @("start", "-Model", "qwen4", "-Mmproj", $mine) $free
    Check "a projector of one's own ($o)" ($o.Contains("--mmproj") -and -not $o.Contains("--no-mmproj")) $true
    # Pi's list on a server started with --mode precise: every other mode of each model, and the list asked for in it
    . (Join-Path $fake "scripts\pi-models.ps1")
    Write-Text "list.ps1" ('[IO.File]::WriteAllText("$PSScriptRoot\args.txt", "$args"); ' +
      '[IO.File]::ReadAllText("$PSScriptRoot\models.json")')
    $list[0].mode = "precise"
    Write-Text "models.json" (ConvertTo-Json $list -Depth 6)
    $homeBefore = $env:USERPROFILE
    $env:USERPROFILE = $dir
    try {
      New-Item -ItemType Directory (Join-Path $dir ".pi\agent") | Out-Null
      $ids = Update-PiModels (Join-Path $dir "list.ps1") "http://127.0.0.1:1" "qwen4" 500 0 1 "precise"
    } finally { $env:USERPROFILE = $homeBefore }
    Check "Pi: the list asked for in the server's mode" ([IO.File]::ReadAllText((Join-Path $dir "args.txt"))) `
      "--list-models --mode precise"
    Check "Pi: the modes besides the server's" ($ids -join " ") `
      "qwen4 qwen4-fast qwen4-balanced flash-next flash-next-fast flash-next-balanced"
  } finally {
    $env:ARC_DATA_DIR = $dataBefore; $root = $rootBefore
    $tcp.Stop(); $srv.Dispose()
  }
} finally { [IO.Directory]::Delete($dir, $true) }
if ($script:bad) { exit 1 }
Write-Output "test_launcher_modes: all passed ($($script:n) checks)"
