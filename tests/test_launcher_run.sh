#!/usr/bin/env bash
# The Linux launcher starting the server (issue #185, the second item): a busy port, a SIGTERM passed on to the
# server, the GPU failsafe's message, the --host note, and the download's refusals. A stand-in bin/serverz and curl
# (tests/launcher_stubs/) in a temporary copy of the package: no GPU, no model, no network. Run by hand on Linux; a
# missing tool fails the test with its name rather than skipping it.
#   bash tests/test_launcher_run.sh
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CXX=${CXX:-c++}
missing=()
for t in "$CXX" awk sed grep df stat readlink dirname head tr env mktemp sleep tail seq find cat cp chmod rm; do
  command -v "$t" > /dev/null || missing+=("$t")
done
if [ ${#missing[@]} -gt 0 ]; then echo "test_launcher_run: FAIL: missing tool(s): ${missing[*]}"; exit 1; fi

T=$(mktemp -d)
holder=""
cleanup() {  # (a stand-in serverz the launcher failed to stop is stopped here, never left running)
  local f
  [ -n "$holder" ] && kill "$holder" 2> /dev/null
  for f in "$T"/case*/serverz.up; do [ -s "$f" ] && kill -KILL "$(cat "$f")" 2> /dev/null; done
  rm -rf "$T"
}
trap cleanup EXIT
pass=0
fail=0
check() {
  if [ "$1" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); printf 'FAIL: %s\n' "$2"; fi
}
has() { [[ "$1" == *"$2"* ]]; }
process_alive() {  # kill -0 also succeeds for an unreaped zombie; /proc reports Z after exit (Linux-only test).
  [ -r "/proc/$1/stat" ] && [ "$(sed 's/.*) //' "/proc/$1/stat" | awk '{print $1}')" != Z ]
}

"$CXX" -std=c++20 -O1 -o "$T/port_holder" "$ROOT/tests/port_holder.cpp" ||
  { echo "test_launcher_run: FAIL: $CXX could not build tests/port_holder.cpp"; exit 1; }

# The package copy: the launcher, the stand-in serverz, an empty model file; the stand-in curl first in PATH. The
# user's own settings stay out (their data folder, log folder, caches and token).
P="$T/package"
mkdir -p "$P/bin" "$T/path"
cp "$ROOT/zero-launcher.sh" "$P/zero-launcher.sh"
cp "$ROOT/tests/launcher_stubs/serverz" "$P/bin/serverz"
cp "$ROOT/tests/launcher_stubs/curl" "$T/path/curl"
chmod +x "$P/zero-launcher.sh" "$P/bin/serverz" "$T/path/curl"
: > "$T/model.gguf"
export PATH="$T/path:$PATH"
unset ARC_LOG_DIR HF_TOKEN HF_HUB_CACHE HF_TOKEN_PATH XDG_CACHE_HOME
export ARC_DATA_DIR="$T/data" HF_HOME="$T/hf" XDG_CONFIG_HOME="$T/config"
L="$P/zero-launcher.sh"
n=0
fresh() {  # a case of its own: its stand-ins' records and an empty data folder
  n=$((n + 1)); export STUB_DIR="$T/case$n"
  mkdir -p "$STUB_DIR"; rm -rf "$ARC_DATA_DIR"; mkdir -p "$ARC_DATA_DIR"
}
free_port() { "$T/port_holder" free; }
# start ARGS...: the launcher with the model, its output in OUT and its exit code in RC
start() { OUT=$("$L" --model "$T/model.gguf" --no-browser "$@" 2>&1); RC=$?; }

# 1. A port in use: code 4 and its message; the server is not started.
fresh
"$T/port_holder" hold > "$T/held" &
holder=$!
for _ in $(seq 50); do [ -s "$T/held" ] && break; sleep 0.1; done
port=$(cat "$T/held")
start --port "$port"
[ "$RC" -eq 4 ] && has "$OUT" "port $port is in use"; check $? "busy port: code 4 and its message (code $RC)"
[ ! -e "$STUB_DIR/serverz.args" ]; check $? "busy port: serverz not started"
kill "$holder" 2> /dev/null; wait "$holder" 2> /dev/null; holder=""

# 2. A SIGTERM sent to the launcher alone reaches the server, and the launcher then ends.
fresh
export STUB_SERVERZ=wait
"$L" --model "$T/model.gguf" --no-browser --port "$(free_port)" > "$T/term.out" 2>&1 &
lp=$!
for _ in $(seq 100); do [ -s "$STUB_DIR/serverz.up" ] && break; sleep 0.1; done
[ -s "$STUB_DIR/serverz.up" ]; check $? "SIGTERM: serverz started"
kill -TERM "$lp" 2> /dev/null
for _ in $(seq 100); do process_alive "$lp" || break; sleep 0.1; done
if process_alive "$lp"; then
  check 1 "SIGTERM: the launcher still runs 10 s later"
  kill -KILL "$lp" 2> /dev/null
else
  check 0 "SIGTERM: the launcher ended"
fi
wait "$lp" 2> /dev/null
[ -s "$STUB_DIR/serverz.term" ]; check $? "SIGTERM: serverz received it"
sleep 0.3
! process_alive "$(cat "$STUB_DIR/serverz.up" 2> /dev/null || echo 0)"; check $? "SIGTERM: serverz ended"
unset STUB_SERVERZ

# 3. The GPU failsafe: serverz's code 3 or 4 with the marker: the restart message and the marker's text, the code kept.
for code in 3 4; do
  fresh
  printf 'stub marker: kernel hung\n' > "$ARC_DATA_DIR/gpu_hang.txt"
  STUB_SERVERZ=exit$code start --port "$(free_port)"
  [ "$RC" -eq "$code" ] && has "$OUT" "the GPU hung or was lost (serverz exit $code)" &&
    has "$OUT" "  stub marker: kernel hung"
  check $? "code $code with the marker: the restart message and the marker (code $RC)"
done
fresh
STUB_SERVERZ=exit3 start --port "$(free_port)"
[ "$RC" -eq 3 ] && ! has "$OUT" "the GPU hung"; check $? "code 3 without the marker: no restart message (code $RC)"

# 4. --host 0.0.0.0: the note that the server is reachable from the network, and the host passed on; the default
# host: no note.
fresh
STUB_SERVERZ=exit0 start --port "$(free_port)" --host 0.0.0.0
[ "$RC" -eq 0 ] && has "$OUT" "reachable from your network"; check $? "--host 0.0.0.0: the note (code $RC)"
grep -qx -- 0.0.0.0 "$STUB_DIR/serverz.args"; check $? "--host 0.0.0.0: passed to serverz"
fresh
STUB_SERVERZ=exit0 start --port "$(free_port)"
[ "$RC" -eq 0 ] && ! has "$OUT" "reachable from your network"; check $? "default host: no note (code $RC)"

# 4b. --mode reaches serverz; a wrong one and the switches of before are refused, with what to write
fresh
STUB_SERVERZ=exit0 start --port "$(free_port)" --mode Fast
[ "$RC" -eq 0 ] && grep -qx -- --mode "$STUB_DIR/serverz.args" && grep -qx -- fast "$STUB_DIR/serverz.args"
check $? "--mode passed to serverz (code $RC)"
fresh
STUB_SERVERZ=exit0 start --port "$(free_port)" --mode quick
[ "$RC" -eq 2 ] && has "$OUT" "fast, balanced or precise"; check $? "--mode quick refused (code $RC)"
fresh
STUB_SERVERZ=exit0 start --port "$(free_port)" --faster-precise
[ "$RC" -eq 2 ] && has "$OUT" "--faster-precise is now --mode balanced"
check $? "--faster-precise: the new name (code $RC)"
fresh
STUB_SERVERZ=exit0 start --port "$(free_port)" -- --fast
[ "$RC" -eq 2 ] && has "$OUT" "it is now --mode fast"; check $? "--fast after --: the new name (code $RC)"

# 5. Downloads (the catalog's 4b), each answered by the stand-in curl: refused with its message, nothing downloaded.
dl() {  # STUB_CURL MESSAGE LABEL
  fresh
  export HF_HOME="$T/hf$n"
  OUT=$(STUB_CURL=$1 "$L" --download 4b --yes 2>&1); RC=$?
  [ "$RC" -ne 0 ] && has "$OUT" "$2"; check $? "$3 (code $RC)"
  [ ! -e "$STUB_DIR/curl.get" ]; check $? "$3: no download started"
  [ -z "$(find "$HF_HOME" -name '*.part' 2> /dev/null)" ]; check $? "$3: no partial file"
}
dl 401 "needs you to sign in" "download: a gated repository asks for a sign-in"
dl down "cannot reach huggingface.co" "download: Hugging Face unreachable"
dl big "GB free: make room, or set HF_HOME" "download: not enough free space"

echo "test_launcher_run: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
