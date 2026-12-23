#!/usr/bin/env bash
# The launch budget on Linux: tests/test_launch_budget.ps1's checks against the same rows (tests/launch_budget.txt),
# with no PowerShell. Per model, the kernel launches of one generated token and of one 512-row prompt chunk, the
# activation bytes a token and a chunk, and the host's us a token must not grow.
#   bash tests/test_launch_budget.sh [--budget FILE] [--timeout S] [--host-runs N] [--allow-none] [--write] [model ...]
# The runs, as the .ps1's:
#   a token  ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 32: "launches: N per token", the activation bytes, the host
#            time ("host X ms appending + Y ms setting arguments per token"), the lowest of --host-runs runs (3)
#   a chunk  runz --bench-pp 512 --n 1 --prof: the launches of the profile's table
# Each run under `timeout` (--timeout, 1200 s; a hung kernel's run is killed and counted as an error). The GPU: the
# one ZE_AFFINITY_MASK picks, as for any run (on a box with several, ZE_AFFINITY_MASK=N bash tests/...). A row is a
# model file and a card, "NAME 0xID" as runz prints them ("kernels compiled by ... (NAME, driver D, PCI id 0xID)").
# Each count against its row: OVER above it (exit 1), UNDER below it (a gain: lower the row in the same commit), ok;
# the host time OVER only above 1.5x its row, never UNDER. A model with no row for this card is said and skipped (its
# counts printed); no model checked at all is NOTHING CHECKED and fails, but with --allow-none.
# --write: no check; each model's measured counts become its row for this card in the budget file (a row of the same
# model and card replaced, else one added; the floor and the ways taken from the model's row for another card, else
# "-"). Run it on main, on a quiet GPU, and commit the rows.
# Models: paths; with none, every model file named in the budget, looked up under $INFERZERO_MODELS
# (~/inferzero-test/models by default), then the Hugging Face cache (~/.cache/huggingface/hub); one found in neither
# is said and skipped. A bare name given is looked up the same way, and one not found stops the test.
# The runs see the defaults: the shell's ARC_*, INFERZERO_* and ZE_* variables are cleared for them (but
# ARC_DATA_DIR, ZE_AFFINITY_MASK and ARC_GEMM_SHARED), and ARC_XSPLIT=0 pins the expert path, as in the .ps1. Needs
# bin/runz (./build.sh) and GNU grep (-P).
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNZ="$ROOT/bin/runz"
BUDGET="$ROOT/tests/launch_budget.txt"
TIMEOUT_S=1200
HOST_RUNS=3
ALLOW_NONE=0
WRITE=0
MODELS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET="$2"; shift ;;
    --timeout) TIMEOUT_S="$2"; shift ;;
    --host-runs) HOST_RUNS="$2"; shift ;;
    --allow-none) ALLOW_NONE=1 ;;
    --write) WRITE=1 ;;
    -h|--help) sed -n '2,26p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "launch_budget: option not known: $1" >&2; exit 2 ;;
    *) MODELS+=("$1") ;;
  esac
  shift
done
[ "$HOST_RUNS" -ge 1 ] 2>/dev/null || HOST_RUNS=1
[ -x "$RUNZ" ] || { echo "launch_budget: no bin/runz: build it first (./build.sh)" >&2; exit 2; }
[ -f "$BUDGET" ] || { echo "launch_budget: no budget file: $BUDGET" >&2; exit 2; }
command -v timeout > /dev/null || { echo "launch_budget: no timeout command (coreutils)" >&2; exit 2; }
MDIR="${INFERZERO_MODELS:-$HOME/inferzero-test/models}"
HUB="$HOME/.cache/huggingface/hub"

# (a model file by name: under the models folder, then the HF cache; empty if in neither)
find_model() {
  local f=""
  [ -d "$MDIR" ] && f=$(find -L "$MDIR" -type f -name "$1" 2> /dev/null | head -n 1)
  [ -z "$f" ] && [ -d "$HUB" ] && f=$(find -L "$HUB" -name "$1" 2> /dev/null | head -n 1)
  printf '%s' "$f"
}
# (the budget's rows, comments and blank lines left out)
rows() { grep -av '^[[:space:]]*\(#\|$\)' "$BUDGET" | tr -d '\r'; }

if [ ${#MODELS[@]} -eq 0 ]; then
  while IFS= read -r n; do
    f=$(find_model "$n")
    if [ -n "$f" ]; then MODELS+=("$f")
    else echo "launch_budget: model not found ($MDIR, the HF cache), skipped: $n"; fi
  done < <(rows | cut -f1 | awk '!seen[$0]++')
else
  for i in "${!MODELS[@]}"; do
    m="${MODELS[$i]}"
    [ -f "$m" ] && continue
    f=$(find_model "$(basename "$m")")
    [ -n "$f" ] || { echo "launch_budget: model not found (not a file, not in $MDIR or $HUB): $m" >&2; exit 2; }
    MODELS[$i]="$f"
  done
fi
[ ${#MODELS[@]} -gt 0 ] || { echo "launch_budget: no models: give their paths"; exit 1; }

# the runs' shell: the defaults (above)
while IFS= read -r v; do
  case "$v" in ARC_DATA_DIR|ZE_AFFINITY_MASK|ARC_GEMM_SHARED) ;; *) unset "$v" ;; esac
done < <(compgen -e | grep -E '^(ARC_|INFERZERO_|ZE_)')
export ARC_XSPLIT=0
cd "$ROOT" || exit 2  # (runz reads its kernels from zero/kernels under the current folder: this checkout's)

OUT=""
CODE=0
run_runz() {  # stats|plain args -> OUT (stdout and stderr), CODE; stats: ARC_LAUNCH_STATS=1
  local st=()
  [ "$1" = stats ] && st=(ARC_LAUNCH_STATS=1)
  shift
  OUT=$(env "${st[@]}" timeout --kill-after=30 "$TIMEOUT_S" "$RUNZ" "$@" 2>&1 | tr -d '\r')
  CODE=${PIPESTATUS[0]}
  [ "$CODE" -eq 124 ] || [ "$CODE" -eq 137 ] && echo "launch_budget: a run passed ${TIMEOUT_S} s and was stopped: $*"
}
one() { grep -aoP "$1" <<< "$OUT" | head -n 1; }  # (the first match of a -P pattern with \K in OUT)
host_us() {  # (OUT's host time a token in us, -1 if not printed)
  local l
  l=$(grep -aoP 'host [\d.]+ ms appending \+ [\d.]+ ms setting arguments per token' <<< "$OUT" | head -n 1)
  if [ -z "$l" ]; then echo -1; return; fi
  awk '{ printf "%d\n", ($2 + $6) * 1000 + 0.5 }' <<< "$l"
}

over=0
under=0
errors=0
checked=0
written=0
for m in "${MODELS[@]}"; do
  name=$(basename "$m")
  run_runz stats "$m" --bench-pp 512 --n 32
  c1=$CODE
  o1=$OUT
  card_name=$(one 'kernels compiled by OpenCL platform "[^"]*" \(\K.+?(?=, driver [^,)]+, PCI id 0x[0-9a-fA-F]+\))')
  card_id=$(one 'kernels compiled by OpenCL platform "[^"]*" \(.+?, driver [^,)]+, PCI id \K0x[0-9a-fA-F]+' |
            tr 'A-F' 'a-f')
  card=""
  [ -n "$card_name" ] && [ -n "$card_id" ] && card="$card_name $card_id"
  tok=$(one 'launches: \K\d+(?= per token)')
  abtok=$(one 'activation bytes: \K\d+(?= per token)')
  abchunk=$(one 'activation bytes: \K\d+(?= a 512-row prompt)')
  hostus=$(host_us)
  host_all="$hostus"
  for ((k = 2; k <= HOST_RUNS && c1 == 0; k++)); do
    run_runz stats "$m" --bench-pp 512 --n 32
    if [ "$CODE" -ne 0 ]; then c1=$CODE; break; fi
    tk=$(one 'launches: \K\d+(?= per token)')
    if [ "${tk:--1}" != "${tok:--1}" ]; then
      echo "ERROR    $name : host run $k gave ${tk:--1} launches a token, the first ${tok:--1}"
      errors=$((errors + 1))
    fi
    h=$(host_us)
    host_all="$host_all / $h"
    if [ "$h" -ge 0 ] && { [ "$hostus" -lt 0 ] || [ "$h" -lt "$hostus" ]; }; then hostus=$h; fi
  done
  OUT=$o1
  run_runz plain "$m" --bench-pp 512 --n 1 --prof
  c2=$CODE
  # (the kernel table's rows only: a row with a '|' after its name lists launches of that table again, by weight type)
  chunk=$(grep -aoP '^[^|]*\(\K\d+(?= launches\))' <<< "$OUT" | awk '{ s += $1 } END { print s + 0 }')
  if [ "$c1" -ne 0 ] || [ "$c2" -ne 0 ] || [ -z "$tok" ] || [ "$chunk" -le 0 ] || [ -z "$card" ]; then
    echo "ERROR    $name : a run failed (exit $c1 / $c2) or printed no counts or no GPU name"
    errors=$((errors + 1))
    continue
  fi
  abtok=${abtok:--1}
  abchunk=${abchunk:--1}
  row=$(rows | awk -F'\t' -v m="$name" -v c="$card" '$1 == m && $2 == c { print; exit }')
  if [ "$WRITE" -eq 1 ]; then
    # (the floor and the ways: the model's, from its row for another card where there is one)
    other=$(rows | awk -F'\t' -v m="$name" '$1 == m { print; exit }')
    floor=$(cut -f4 <<< "$other")
    cfloor=$(cut -f6 <<< "$other")
    ways=$(cut -f7 <<< "$other")
    ab1=$abtok ab2=$abchunk hu=$hostus
    [ "$ab1" -lt 0 ] && ab1="-"
    [ "$ab2" -lt 0 ] && ab2="-"
    [ "$hu" -lt 0 ] && hu="-"
    line=$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' "$name" "$card" "$tok" "${floor:--}" "$chunk" \
           "${cfloor:--}" "${ways:--}" "$ab1" "$ab2" "$hu")
    tmp=$(mktemp)
    awk -F'\t' -v m="$name" -v c="$card" -v l="$line" \
      'BEGIN { done = 0 } $1 == m && $2 == c { if (!done) print l; done = 1; next } { print }
       END { if (!done) print l }' "$BUDGET" > "$tmp" && cat "$tmp" > "$BUDGET"
    rm -f "$tmp"
    echo "written  $name ($card): $tok a token, $chunk a 512 chunk; activation bytes $ab1 / $ab2; host $hu us" \
         "(lowest of $host_all)"
    written=$((written + 1))
    continue
  fi
  if [ -z "$row" ]; then
    echo "skipped  $name : no row for this card ($card); measured $tok a token, $chunk a 512 chunk; activation" \
         "bytes $abtok a token, $abchunk a 512 chunk; host $hostus us a token"
    continue
  fi
  checked=$((checked + 1))
  IFS=$'\t' read -r _ _ r_tok r_floor r_chunk _ r_ways r_abtok r_abchunk r_host <<< "$row"
  num() { [[ "${1:-}" =~ ^[0-9]+(\.[0-9]+)?$ ]] && printf '%s' "${1%%.*}" || printf -- '-1'; }
  r_abtok=$(num "${r_abtok:-}")
  r_abchunk=$(num "${r_abchunk:-}")
  r_host=$(num "${r_host:-}")
  cmp_row() {  # now row what [floor ways]
    local st=ok gap=""
    if [ "$1" -gt "$2" ]; then
      st=OVER over=$((over + 1))
    elif [ "$1" -lt "$2" ]; then
      st=UNDER under=$((under + 1))
    fi
    if [[ "${4:-}" =~ ^[0-9]+$ ]]; then
      gap=$(awk -v n="$1" -v f="$4" -v w="$5" 'BEGIN { printf ", floor %d (%.1fx; ways %s)", f, n / f, w }')
    fi
    printf '%-8s %s : %s %s, row %s%s\n' "$st" "$name" "$1" "$3" "$2" "$gap"
  }
  cmp_row "$tok" "$r_tok" "launches a token" "$r_floor" "$r_ways"
  cmp_row "$chunk" "$r_chunk" "launches a 512 chunk"
  for p in "a token:$abtok:$r_abtok" "a 512 chunk:$abchunk:$r_abchunk"; do
    IFS=: read -r what now rw <<< "$p"
    if [ "$rw" -lt 0 ]; then echo "-        $name : $now activation bytes $what (no row)"; continue; fi
    if [ "$now" -lt 0 ]; then
      echo "ERROR    $name : no activation bytes printed ($what)"
      errors=$((errors + 1))
      continue
    fi
    cmp_row "$now" "$rw" "activation bytes $what"
  done
  if [ "$r_host" -lt 0 ]; then
    echo "-        $name : host $hostus us a token (no row)"
  elif [ "$hostus" -lt 0 ]; then
    echo "ERROR    $name : no host time printed"
    errors=$((errors + 1))
  else
    st=ok
    if awk -v h="$hostus" -v r="$r_host" 'BEGIN { exit !(h > r * 1.5) }'; then st=OVER; over=$((over + 1)); fi
    printf '%-8s %s : host %s us a token (lowest of %s), row %s (OVER above 1.5x)\n' "$st" "$name" "$hostus" \
           "$host_all" "$r_host"
  fi
done
if [ "$WRITE" -eq 1 ]; then
  echo "launch_budget: $written row(s) written to $BUDGET, $errors errors"
  [ "$errors" -eq 0 ] && [ "$written" -gt 0 ]
  exit $?
fi
[ "$under" -gt 0 ] && echo "launch_budget: $under count(s) below their rows: lower those rows in" \
                           "tests/launch_budget.txt in this commit"
echo "launch_budget: $checked model(s) checked, $over over, $under under, $errors errors"
if [ "$checked" -eq 0 ] && [ "$errors" -eq 0 ]; then
  if [ "$ALLOW_NONE" -eq 1 ]; then echo "launch_budget: no model checked (--allow-none)"
  else echo "NOTHING CHECKED: no model had a row for this card; --allow-none for a card without rows"; exit 1; fi
fi
[ "$over" -eq 0 ] && [ "$errors" -eq 0 ]
