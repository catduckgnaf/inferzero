# Structural checks for the inert host KV mirror's sizing, refusal and lifetime paths.
# Windows PowerShell 5.1 and PowerShell 7.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$stream = [IO.File]::ReadAllText((Join-Path $root "zero\engine_stream.h"))
$slots = [IO.File]::ReadAllText((Join-Path $root "zero\engine_slots.h"))
$sessions = [IO.File]::ReadAllText((Join-Path $root "zero\engine_sessions.h"))
$engine = [IO.File]::ReadAllText((Join-Path $root "zero\engine.h"))
$tests = [IO.File]::ReadAllText((Join-Path $root "tests\run_tests.ps1"))
function Check($name, $ok) {
  if (-not $ok) { throw "test_kv_host_mirror: $name" }
}
Check "default off and supported-mode gate" ($stream -match 'if \(!value \|\| !\*value \|\| !strcmp\(value, "0"\)\) return;' -and
    $stream -match '!hp\.qwen4 \|\| !hp\.hc \|\| !hp\.n_qsa \|\| hp\.qsa_off \|\| !opt\.attn_int8')
Check "mirror sizes come directly from the four existing GPU buffers" ($stream -match
    'const size_t sizes\[\] = \{L\.kq->size, L\.ksc->size, L\.vq->size, L\.vsc->size\};' -and
    $stream -match 'dst\[i\] = zrt::host_alloc\(sizes\[i\]\);')
Check "host-USM failure refuses and clears all mirror allocations" ($stream -match
    'if \(!zrt::host_usm\(dst\[i\], sizes\[i\]\)\)' -and
    $stream -match 'catch \(const std::exception& ex\)' -and
    $stream -match 'kv_host_mirror_refuse\(ex\.what\(\)\)' -and
    $stream -match 'L\.host_kv\.clear\(\);')
Check "refusal removes mirror pointers from the engine release list" ($stream -match
    'zrt::mem_free\(zrt::C\(\), p\);' -and $stream -match 'host_ptrs_\.erase\(it\);')
Check "one mirror set per QSA layer and slot; dry loads do not allocate" ($stream -match
    'L\.qr > 0 && opt\.attn_int8 && !opt\.dry' -and
    $slots -match 's < n && kv_host_mirror_' -and $slots -match 'kv_host_mirror_slot\(L, \(size_t\)s\)')
Check "layer owns per-slot mirror pointers" ($sessions -match
    'std::vector<std::array<void\*, 4>> host_kv;')
Check "engine release frees the host allocation registry" ($engine -match
    'for \(void\* p : host_ptrs_\) zrt::mem_free\(zrt::C\(\), p\);')
Check "this check runs in the model-free CI suite" ($tests -match 'test_kv_host_mirror\.ps1')
Write-Output "test_kv_host_mirror: all passed"
