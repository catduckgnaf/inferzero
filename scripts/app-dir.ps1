# The data folder %USERPROFILE%\.inferzero (kernel cache, model packages, caches, logs, settings, transcripts,
# recordings), or $env:ARC_DATA_DIR, as the exes find it (src/app_dir.h). Until 2026-11-10 (the project's rename to
# inferzero) it was %USERPROFILE%\.arcinferzero, until 2026-10-29
# %USERPROFILE%\arcinferzero, until 2026-10-25 %LOCALAPPDATA%\arcinferzero (until 2026-10-24 %LOCALAPPDATA%\arcinfer):
# when only an old one exists it is moved once (the same drive: instant) and the paths in last-model.txt /
# launcher.json / server.json / zero\ctx-auto.txt (in lower case there) follow it. If the move fails (a file held
# open by a running older server) the old folder is used as it is. Dot-sourced by setup.ps1, the scripts and
# tests\run_tests.ps1.
function Get-AppDir {
  if ($env:ARC_DATA_DIR) { return $env:ARC_DATA_DIR }
  $now = Join-Path $env:USERPROFILE ".inferzero"
  if (Test-Path -LiteralPath $now) { return $now }
  $olds = @(@{ path = (Join-Path $env:USERPROFILE ".arcinferzero"); mixed = "" }, @{ path = (Join-Path $env:USERPROFILE "arcinferzero"); mixed = "" })
  if ($env:LOCALAPPDATA) {
    foreach ($name in "arcinferzero", "arcinfer") { $olds += @{ path = (Join-Path $env:LOCALAPPDATA $name); mixed = "$env:LOCALAPPDATA/$name" } }
  }
  foreach ($o in $olds) {
    $old = $o.path
    if (-not (Test-Path -LiteralPath $old -PathType Container)) { continue }
    try { Move-Item -LiteralPath $old -Destination $now -ErrorAction Stop } catch { return $old }
    foreach ($f in "last-model.txt", "launcher.json", "server.json", "ctx-auto.txt", "zero\ctx-auto.txt") {
      $p = Join-Path $now $f
      if (-not (Test-Path -LiteralPath $p)) { continue }
      $s = [IO.File]::ReadAllText($p)
      # (in any case, as Windows paths are, and a whole name: "...\arcinfer" is not the start of "...\arcinferzero";
      #  the context cache's keys are lower case)
      $new = if ($f -like "*ctx-auto.txt") { $now.ToLowerInvariant() } else { $now }
      $pairs = @(, @($old.Replace('\', '\\'), $new.Replace('\', '\\'))) + @(, @($old, $new))
      if ($o.mixed) { $pairs += @(, @($o.mixed, $new)) }
      $t = $s
      foreach ($pair in $pairs) { $t = [regex]::Replace($t, '(?i)' + [regex]::Escape($pair[0]) + '(?![\w-])', $pair[1].Replace('$', '$$')) }
      if ($t -ne $s) { [IO.File]::WriteAllText($p, $t) }
    }
    return $now
  }
  return $now
}

# ---- helpers setup.ps1, zero-server.ps1 and the launcher window share

# runs a scriptblock with a program's output read as UTF-8, which the exes write: with the console's code page a model
# under a folder such as C:\Users\<a name with an accent> came back with another name, and could not be started
function Invoke-Utf8([scriptblock]$run) {
  $was = $null
  try { $was = [Console]::OutputEncoding; [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false } catch {}
  try { & $run } finally { if ($was) { try { [Console]::OutputEncoding = $was } catch {} } }
}
# a value for a command line: quoted where it holds a space or is a path, without quotes of its own (Explorer's "Copy
# as path"), and a \ at its end doubled, which would take the closing quote with it ("D:\my chats\")
function Format-ArgValue([string]$v) {
  $v = $v.Replace('"', '').Trim()
  if ($v -notmatch '[\s\\/]') { return $v }
  return '"' + ($v -replace '(\\+)$', '$1$1') + '"'
}
# such a value as it was
function Read-ArgValue([string]$v) {
  if ($v -notmatch '^".*"$') { return $v }
  return $v.Substring(1, $v.Length - 2) -replace '(\\+)\1$', '$1'
}
# the host part of a server's address for its -ListenHost: this computer for none or all addresses, else that address
# (the server answers to its address, not to a name)
function Get-UrlHost([string]$h) {
  $h = $h.Trim().Trim('[', ']')
  if ($h -in "", "0.0.0.0", "localhost" -or $h -like "127.*") { return "127.0.0.1" }
  if ($h -eq "::") { return "[::1]" }
  $ip = $null
  if (-not [Net.IPAddress]::TryParse($h, [ref]$ip)) {
    try { $ip = @([Net.Dns]::GetHostAddresses($h))[0] } catch {}
    if (-not $ip) { return $h }
  }
  if ($ip.AddressFamily -eq "InterNetworkV6") { return "[$ip]" }
  return "$ip"
}
# server.json, what zero-server wrote about the server it started; $null: none, or a file that cannot be read
function Read-ServerState([string]$path) {
  if (-not (Test-Path -LiteralPath $path)) { return $null }
  try { $s = Get-Content -Encoding UTF8 -LiteralPath $path -Raw | ConvertFrom-Json } catch { return $null }
  if (-not $s) { return $null }
  return $s
}
# the address that server listens on ("": this computer only), where it is the one of this port
function Get-StateHost($st, [int]$port) {
  if (-not $st -or ($st.port -and "$($st.port)" -ne "$port")) { return "" }
  if ("$($st.extra)" -match '--host ([^\s|]+)') { return $Matches[1].Trim('"') }
  return ""
}
