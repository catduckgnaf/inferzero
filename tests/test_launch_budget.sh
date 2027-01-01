#!/usr/bin/env bash
# The launch budget on Linux: tests/test_launch_budget.ps1's checks against the same rows (tests/launch_budget.txt),
# with no PowerShell. Per model, the kernel launches of one generated token and of one 512-row prompt chunk, the
# activation bytes a token and a chunk, and the host's us a token must not grow. Then the features: a picture, a
# drafter's step, a split's card and the rest of the budget file's @run lines, one launch count each.
#   bash tests/test_launch_budget.sh [--budget FILE] [--timeout S] [--host-runs N] [--allow-none] [--write]
#                                    [--feature KEY[,KEY]] [--ctx N] [model ...]
# The runs, as the .ps1's:
#   a token  ARC_LAUNCH_STATS=1 runz --bench-pp 512 --n 32: "launches: N per token", the activation bytes, the host
#            time ("host X ms appending + Y ms setting arguments per token"), the lowest of --host-runs runs (3)
#   a chunk  runz --bench-pp 512 --n 1 --prof: the launches of the profile's table
# --ctx N: a model's two runs above with that context, not the automatic one, which on an iGPU takes most of the RAM
# (the features keep their own).
# Each run under `timeout` (--timeout, 1200 s; a hung kernel's run is killed and counted as an error). The GPU: the
# one ZE_AFFINITY_MASK picks, as for any run (on a box with several, ZE_AFFINITY_MASK=N bash tests/...). A row is a
# model file and a card, "NAME 0xID" as runz prints them ("kernels compiled by ... (NAME, driver D, PCI id 0xID)").
# Each count against its row: OVER above it (exit 1), UNDER below it (a gain: lower the row in the same commit), ok;
# the host time OVER only above 1.5x its row, never UNDER. A model with no row for this card is said and skipped (its
# counts printed); no model checked at all is NOTHING CHECKED and fails, but with --allow-none.
# The features (tests/launch_budget.txt says what each column of an @run line is): each one's run prints "launches, KEY:
# N (WHAT)" under ARC_LAUNCH_STATS=1; N is compared with its @row for this card, by the same rules. With models given:
# the features of those models. A feature whose model, side file or program (./build.sh vision_testz asr_testz
# transcribez) is not there is said and skipped; so is one with no row for this card, without a run once the card is
# known. --feature KEY: only that feature (several with commas; base: the two runs of a model above; all: every feature,
# without them), run and its count printed also where it has no row.
# --write: no check; each model's measured counts become its row for this card in the budget file (a row of the same
# model and card replaced, else one added; the floor and the ways taken from the model's row for another card, else
# "-"), each feature's count its @row. Run it on main, on a quiet GPU, and commit the rows.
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
FEATURES=""
CTX=()
MODELS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET="$2"; shift ;;
    --timeout) TIMEOUT_S="$2"; shift ;;
    --host-runs) HOST_RUNS="$2"; shift ;;
    --feature) FEATURES="$FEATURES,$2"; shift ;;
    --ctx)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "launch_budget: --ctx takes a number of tokens" >&2; exit 2; }
      CTX=(--ctx "$2"); shift ;;
    --allow-none) ALLOW_NONE=1 ;;
    --write) WRITE=1 ;;
    -h|--help) sed -n '2,/^set /{/^#/p;}' "${BASH_SOURCE[0]}"; exit 0 ;;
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
# (the budget's rows, comments, blank lines and the features' lines left out)
rows() { grep -av '^[[:space:]]*\(#\|@\|$\)' "$BUDGET" | tr -d '\r'; }
# (the features' lines of a kind, @run or @row, the kind left out)
flines() { tr -d '\r' < "$BUDGET" | awk -F'\t' -v k="$1" '$1 == k' | cut -f2-; }
FEATURES=",${FEATURES#,},"
[ "$FEATURES" = ",," ] && FEATURES=""
for k in ${FEATURES//,/ }; do
  case "$k" in base|all) continue ;; esac
  flines @run | cut -f1 | grep -qxF -- "$k" || { echo "launch_budget: no feature $k in $BUDGET" >&2; exit 2; }
done
wanted() { [ -z "$FEATURES" ] || [[ "$FEATURES" == *",$1,"* ]]; }
GIVEN=${#MODELS[@]}  # (models named on the command line: the features of those only)

if [ "$GIVEN" -eq 0 ] && wanted base; then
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
[ ${#MODELS[@]} -gt 0 ] || ! wanted base || { echo "launch_budget: no models: give their paths"; exit 1; }

# the runs' shell: the defaults (above)
while IFS= read -r v; do
  case "$v" in ARC_DATA_DIR|ZE_AFFINITY_MASK|ARC_GEMM_SHARED) ;; *) unset "$v" ;; esac
done < <(compgen -e | grep -E '^(ARC_|INFERZERO_|ZE_)')
export ARC_XSPLIT=0
# (the PLE table not read ahead: the counts do not depend on it, and runz --bench-pp waits for its 11.5 GB, minutes on a
# busy SSD: runs stopped at --timeout, 2026-12-27)
export ARC_PLE_WARM=0
cd "$ROOT" || exit 2  # (runz reads its kernels from zero/kernels under the current folder: this checkout's)

OUT=""
CODE=0
run_prog() {  # program args, with RUN_ENV's variables -> OUT (stdout and stderr), CODE
  OUT=$(env "${RUN_ENV[@]}" timeout --kill-after=30 "$TIMEOUT_S" "$@" 2>&1 < /dev/null; echo "exit=$?")
  CODE=${OUT##*exit=}
  OUT=$(tr -d '\r' <<< "${OUT%exit=*}")
  [ "$CODE" -eq 124 ] || [ "$CODE" -eq 137 ] && echo "launch_budget: a run passed ${TIMEOUT_S} s and was stopped: $*"
}
run_runz() {  # stats|plain args; stats: ARC_LAUNCH_STATS=1
  RUN_ENV=()
  [ "$1" = stats ] && RUN_ENV=(ARC_LAUNCH_STATS=1)
  shift
  run_prog "$RUNZ" "$@"
}
one() { grep -aoP "$1" <<< "$OUT" | head -n 1; }  # (the first match of a -P pattern with \K in OUT)
card_of() {  # (OUT's card, "NAME 0xID"; empty if not printed)
  local n i
  n=$(one 'kernels compiled by OpenCL platform "[^"]*" \(\K.+?(?=, driver [^,)]+, PCI id 0x[0-9a-fA-F]+\))')
  i=$(one 'kernels compiled by OpenCL platform "[^"]*" \(.+?, driver [^,)]+, PCI id \K0x[0-9a-fA-F]+' | tr 'A-F' 'a-f')
  [ -n "$n" ] && [ -n "$i" ] && printf '%s %s' "$n" "$i"
}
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
fchecked=0
card=""
base=("${MODELS[@]}")
wanted base || base=()
for m in ${base[@]+"${base[@]}"}; do
  name=$(basename "$m")
  run_runz stats "$m" --bench-pp 512 --n 32 ${CTX[@]+"${CTX[@]}"}
  c1=$CODE
  o1=$OUT
  card=$(card_of)
  tok=$(one 'launches: \K\d+(?= per token)')
  abtok=$(one 'activation bytes: \K\d+(?= per token)')
  abchunk=$(one 'activation bytes: \K\d+(?= a 512-row prompt)')
  hostus=$(host_us)
  host_all="$hostus"
  for ((k = 2; k <= HOST_RUNS && c1 == 0; k++)); do
    run_runz stats "$m" --bench-pp 512 --n 32 ${CTX[@]+"${CTX[@]}"}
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
  run_runz plain "$m" --bench-pp 512 --n 1 --prof ${CTX[@]+"${CTX[@]}"}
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

# the features (@run and @row lines): one launch count each
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
make_wav() {  # 30 s of silence, 16 kHz, 16 bits, one channel: an encoder's launches depend on the length alone
  [ -f "$WORK/silence.wav" ] && return
  printf 'RIFF\x24\xa6\x0e\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00' > "$WORK/silence.wav"
  printf '\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\xa6\x0e\x00' >> "$WORK/silence.wav"
  head -c 960000 /dev/zero >> "$WORK/silence.wav"
}
side_file() {  # model name: beside the model, in the folder above, else the only file of that name anywhere
  local d f all
  d=$(dirname "$1")
  for f in "$d/$2" "$(dirname "$d")/$2"; do [ -f "$f" ] && { printf '%s' "$f"; return; }; done
  all=$({
    [ -d "$MDIR" ] && find -L "$MDIR" -type f -name "$2"
    [ -d "$HUB" ] && find -L "$HUB" -name "$2"
  } 2> /dev/null)
  [ -n "$all" ] && [ "$(wc -l <<< "$all")" -eq 1 ] && printf '%s' "$all"
}
declare -A done_out done_code  # (one run's lines answer several features)
while IFS=$'\t' read -r -u 4 key name mode line floor envs cmd; do
  if [ -n "$FEATURES" ] && ! wanted "$key" && ! wanted all; then continue; fi
  m=""
  if [ "$GIVEN" -gt 0 ]; then
    for g in "${MODELS[@]}"; do [ "$(basename "$g")" = "$name" ] && m="$g"; done
    [ -n "$m" ] || continue
  fi
  label="$name [$key$([ "$mode" = - ] || echo ", $mode")]"
  row=$(flines @row | awk -F'\t' -v k="$key" -v m="$name" -v c="$card" -v o="$mode" \
        '$1 == k && $2 == m && $3 == c && $4 == o { print $5; exit }')
  if [ -z "$row" ] && [ -n "$card" ] && [ -z "$FEATURES" ] && [ "$WRITE" -eq 0 ]; then
    echo "skipped  $label : no row for this card ($card), not run; --feature $key measures it"
    continue
  fi
  [ -n "$m" ] || m=$(find_model "$name")
  [ -n "$m" ] || { echo "skipped  $label : model not found"; continue; }
  read -ra words <<< "$cmd"
  prog="${words[0]}"
  [ -x "$ROOT/bin/$prog" ] || { echo "skipped  $label : no bin/$prog: build it"; continue; }
  args=()
  missing=""
  for w in "${words[@]:1}"; do
    case "$w" in
      '{m}') w="$m" ;;
      '{dir}') w=$(dirname "$m") ;;
      '{wav}') make_wav; w="$WORK/silence.wav" ;;
      '{tmp}'*) w="$WORK${w#'{tmp}'}" ;;
      '{f:'*) n="${w#'{f:'}"; n="${n%'}'}"; w=$(side_file "$m" "$n"); [ -n "$w" ] || missing="$n" ;;
    esac
    args+=("$w")
  done
  [ -z "$missing" ] || { echo "skipped  $label : file not found: $missing"; continue; }
  RUN_ENV=(ARC_LAUNCH_STATS=1)
  case "$mode" in
    -) ;;
    fast) RUN_ENV+=(ARC_FN_PRECISE=0) ;;
    precise) RUN_ENV+=(ARC_FN_PRECISE=1) ;;
    balanced) RUN_ENV+=(ARC_FN_PRECISE=2) ;;
    *) echo "ERROR    $label : not a mode: $mode"; errors=$((errors + 1)); continue ;;
  esac
  if [ "$envs" != - ]; then read -ra words <<< "$envs"; RUN_ENV+=("${words[@]}"); fi
  id="${RUN_ENV[*]} $prog ${args[*]}"
  if [ -z "${done_code[$id]:-}" ]; then
    run_prog "$ROOT/bin/$prog" "${args[@]}"
    done_out[$id]=$OUT
    done_code[$id]=$CODE
  fi
  OUT=${done_out[$id]}
  now=$(one "^launches, $line: \K\d+(?= )")
  c=$(card_of)
  if [ "${done_code[$id]}" -ne 0 ] || [ -z "$now" ] || [ -z "$c" ]; then
    echo "ERROR    $label : the run failed (exit ${done_code[$id]}) or printed no \"launches, $line\" or no" \
         "GPU name"
    errors=$((errors + 1))
    continue
  fi
  card=$c
  if [ "$WRITE" -eq 1 ]; then
    new=$(printf '@row\t%s\t%s\t%s\t%s\t%s' "$key" "$name" "$card" "$mode" "$now")
    awk -F'\t' -v k="$key" -v m="$name" -v c="$card" -v o="$mode" -v l="$new" \
      '$1 == "@row" && $2 == k && $3 == m && $4 == c && $5 == o { if (!done) print l; done = 1; next } { print }
       END { if (!done) print l }' "$BUDGET" > "$WORK/budget" && cat "$WORK/budget" > "$BUDGET"
    echo "written  $label ($card): $now launches"
    written=$((written + 1))
    continue
  fi
  row=$(flines @row | awk -F'\t' -v k="$key" -v m="$name" -v c="$card" -v o="$mode" \
        '$1 == k && $2 == m && $3 == c && $4 == o { print $5; exit }')
  if [ -z "$row" ]; then
    echo "skipped  $label : no row for this card ($card); measured $now launches"
    continue
  fi
  if ! [[ "$row" =~ ^[0-9]+$ ]]; then
    echo "ERROR    $label : not a count in its row: $row"
    errors=$((errors + 1))
    continue
  fi
  fchecked=$((fchecked + 1))
  st=ok
  if [ "$now" -gt "$row" ]; then
    st=OVER over=$((over + 1))
  elif [ "$now" -lt "$row" ]; then
    st=UNDER under=$((under + 1))
  fi
  gap=""
  [[ "$floor" =~ ^[0-9]+$ ]] && gap=$(awk -v n="$now" -v f="$floor" 'BEGIN { printf ", floor %d (%.1fx)", f, n / f }')
  printf '%-8s %s : %s launches, row %s%s\n' "$st" "$label" "$now" "$row" "$gap"
done 4< <(flines @run)
if [ "$WRITE" -eq 1 ]; then
  echo "launch_budget: $written row(s) written to $BUDGET, $errors errors"
  [ "$errors" -eq 0 ] && [ "$written" -gt 0 ]
  exit $?
fi
[ "$under" -gt 0 ] && echo "launch_budget: $under count(s) below their rows: lower those rows in" \
                           "tests/launch_budget.txt in this commit"
echo "launch_budget: $checked model(s) and $fchecked feature(s) checked, $over over, $under under, $errors errors"
if [ "$checked" -eq 0 ] && [ "$fchecked" -eq 0 ] && [ "$errors" -eq 0 ]; then
  if [ "$ALLOW_NONE" -eq 1 ]; then echo "launch_budget: no model checked (--allow-none)"
  else
    echo "NOTHING CHECKED: no model or feature had a row for this card; --allow-none for a card without rows"
    exit 1
  fi
fi
[ "$over" -eq 0 ] && [ "$errors" -eq 0 ]
