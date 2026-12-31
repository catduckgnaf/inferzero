#!/usr/bin/env bash
# NemoChonk on small models of random weights (tools/make_tiny_nemochonk.cpp): every weight type, every form of the
# text path. Linux; uses the GPU. Drafts and pictures, on splits too: tests/test_split_features.sh.
#   bash tests/test_tiny_nemochonk.sh                    everything
#   bash tests/test_tiny_nemochonk.sh --types "q4_k bf16"    the weight types named ("" : none)
# What must hold:
#   - each weight type on every matrix, then on the real file's mix: the KL against the f32 reference of the prompt and
#     of the same tokens one by one, in one pass (every mode's form) and in two (ARC_FN_Q2=1);
#   - the experts on the CPU (ARC_XCPU=1): the same limits, and the CPU did compute some;
#   - the DeltaNet with its products made ahead (ARC_GDN_AHEAD=1); two and four shards on one GPU, both splits;
#   - two slots, snapshots and a rewind, prompt checkpoints, batched decoding: runz's own checks.
# Options:
#   --runner "R"    run in place of bin/runz, with its arguments: a watchdog that starts it, e.g. "./rz 300"
#   --keep          keep the small models and logs
# Exit code: 0 when all passed, 1 when a check failed, 2 when nothing could run.
set -u
cd "$(dirname "$0")/.." || exit 2
TYPES="q2_k q3_k q4_k q5_k q6_k iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs iq4_nl q4_0 q4_1 q5_0 q5_1 q8_0
  q8_1 q2_0 mxfp4 nvfp4 bf16 f16 f32"
RUNNER="bin/runz" KEEP=0 TWO=0.015 ONE=0.05  # (random weights round worse than a real model's: one pass has 0.05 here)
while [ $# -gt 0 ]; do
  case "$1" in
    --types) TYPES="${2:-}"; shift 2 ;;
    --runner) RUNNER="${2:-}"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "test_tiny_nemochonk: unknown option $1 (see the top of this file)" >&2; exit 2 ;;
  esac
done
for b in runz ref_forward make_tiny_nemochonk; do
  [ -x "bin/$b" ] || { echo "test_tiny_nemochonk: no bin/$b (./build.sh)" >&2; exit 2; }
done
# (inside the data folder, so a model's expert file is written next to it and goes with it)
data="${ARC_DATA_DIR:-$HOME/.inferzero}"
mkdir -p "$data" && work=$(mktemp -d "$data/tiny-nemochonk.XXXXXX") || exit 2
[ $KEEP = 1 ] && echo "files: $work" || trap 'rm -rf "$work"' EXIT
IDS=""
for i in $(seq 1 96); do IDS="$IDS${IDS:+,}$((3 + i * 37 % 480))"; done
LONG=""
for i in $(seq 1 600); do LONG="$LONG${LONG:+,}$((3 + i * 101 % 480))"; done
pass=0 fail=0 rc=0
check() {  # check NAME OK DETAIL
  if [ "$2" = 1 ]; then pass=$((pass + 1)); echo "[PASS] $1 $3"; else fail=$((fail + 1)); echo "[FAIL] $1 $3"; fi
}
# run VAR=x... -- args...: runz with these switches, its output in $work/log, its exit code in $rc
run() {
  local e=()
  while [ "$1" != -- ]; do e+=("$1"); shift; done
  shift
  # shellcheck disable=SC2086  (the runner is words)
  env "${e[@]+"${e[@]}"}" $RUNNER "$@" > "$work/log" 2>&1
  rc=$?
  [ $rc -eq 0 ] || tail -5 "$work/log" | sed 's/^/    /'
  case $rc in 3 | 4 | 124 | 137 | 143) echo "a hang or a lost GPU (exit $rc): stopped"; exit 1 ;; esac
}
# kl NAME LIMIT: every KL line of the last run is under LIMIT
kl() {
  local v
  v=$(sed -n 's/.*KL(ref || inferzero) = \([0-9.]*\).*/\1/p' "$work/log" | tr '\n' ' ')
  local ok
  ok=$(echo "$v" | awk -v l="$2" '{ ok = NF > 0; for (i = 1; i <= NF; ++i) if ($i + 0 >= l) ok = 0; print ok }')
  [ $rc = 0 ] || ok=0
  check "$1" "$ok" "KL $v(limit $2)"
}
# said NAME PATTERN: the last run ended well and printed PATTERN
said() { check "$1" "$([ $rc = 0 ] && grep -Eq "$2" "$work/log" && echo 1)" "$(grep -E "$2" "$work/log" | head -1)"; }
make_ref() {
  REF_ALL=1 bin/ref_forward "$1" "$2" "$3" > "$work/ref.log" 2>&1 || { tail -3 "$work/ref.log"; return 1; }
}
# (every expert first missing, read by the CPU from the tier or the GGUF: a cold cache, no layer passed as all cached)
XCPU=(ARC_XCPU=1 ARC_XCPU_GGUF=1 ARC_XWARM=0 ARC_XALL=0)
# type NAME make-args...
type_checks() {
  local t="$1" m="$work/$1.gguf" r="$work/$1.ref"; shift
  bin/make_tiny_nemochonk "$m" --seed 4 --byte-vocab "$@" > "$work/make.log" 2>&1 && make_ref "$m" "$IDS" "$r" ||
    { check "$t: the small model and its reference" 0 ""; return; }
  run ARC_FN_Q2=1 -- "$m" --tokens "$IDS" --n 4 --kl-ref "$r"; kl "$t, two passes: the prompt" $TWO
  run ARC_FN_Q2=1 -- "$m" --tokens "$IDS" --n 4 --kl-ref "$r" --kl-decode; kl "$t, two passes: token by token" $TWO
  run -- "$m" --tokens "$IDS" --n 4 --kl-ref "$r"; kl "$t, one pass: the prompt" $ONE
  run -- "$m" --tokens "$IDS" --n 4 --kl-ref "$r" --kl-decode; kl "$t, one pass: token by token" $ONE
  run ARC_FN_Q2=1 "${XCPU[@]}" -- "$m" --tokens "$IDS" --n 4 --kl-ref "$r" --kl-decode
  kl "$t, two passes, CPU experts: token by token" $TWO
  # (float experts are kept as Q8_0 in the expert file, which the CPU reads from the RAM tier alone: a small model may
  #  have no tier, so their count is printed, not checked)
  run "${XCPU[@]}" ARC_XRAM_GB=1 -- "$m" --tokens "$IDS" --n 16
  case $t in
    bf16 | f16 | f32) echo "[NOTE] $t: $(grep 'CPU experts (ARC_XCPU)' "$work/log" | cut -c1-80 || true)" ;;
    *) said "$t: the CPU computed experts" 'CPU experts \(ARC_XCPU\): [1-9][0-9]* computed' ;;
  esac
  [ "$t" = mix ] && return
  rm -f "$m" "$r" "$work/$t".*
}
type_checks mix
for t in $TYPES; do type_checks "$t" --mats-type "$t"; done
m="$work/mix.gguf" r="$work/mix.ref"
if [ -s "$r" ]; then
  for q in 0 1; do
    n="one pass"; l=$ONE
    [ $q = 1 ] && n="two passes" && l=$TWO
    for g in 2 4; do
      for s in tensor layer; do
        run ARC_FN_Q2=$q ARC_TP_SIM=1 -- "$m" --tokens "$IDS" --n 4 --kl-ref "$r" --gpus $g --split $s
        kl "$n, $g shards, $s split: the prompt" "$l"
      done
    done
    run ARC_FN_Q2=$q -- "$m" --tokens "$IDS" --n 9 --slots-check; said "$n: two slots" 'slots check: passed'
    run ARC_FN_Q2=$q -- "$m" --tokens "$LONG" --snap-test; said "$n: snapshots and a rewind" 'bit-identical'
    check "$n: no snapshot differs" "$(grep -Eq 'DIFFER|FAILED|skipped' "$work/log" || echo 1)" ""
    run ARC_FN_Q2=$q -- "$m" --tokens "$LONG" --chunk 256 --ckpt-check
    check "$n: prompt checkpoints" "$([ $rc = 0 ] && ! grep -q skipped "$work/log" && echo 1)" "$(tail -1 "$work/log")"
    run ARC_FN_Q2=$q -- "$m" --tokens "$LONG" --bench-batch 4
    check "$n: batched decoding" "$([ $rc = 0 ] && ! grep -Eq 'DIFFER|FAILED' "$work/log" && echo 1)" ""
  done
  if make_ref "$m" "$LONG" "$work/long.ref"; then
    run ARC_FN_Q2=1 -- "$m" --tokens "$LONG" --n 4 --kl-ref "$work/long.ref"; kl "600 tokens, sparse attention" $TWO
    run ARC_FN_Q2=1 ARC_GDN_AHEAD=1 -- "$m" --tokens "$LONG" --n 4 --kl-ref "$work/long.ref"
    kl "600 tokens, the DeltaNet's products made ahead" $TWO
    if grep -q 'ARC_GDN_AHEAD needs XMX' "$work/log"; then
      echo "[SKIP] the products made ahead: this GPU has no XMX"
    else
      check "the products made ahead passed their check" \
        "$(grep -q 'made ahead (ARC_GDN_AHEAD).*checked against' "$work/log" && echo 1)" ""
    fi
  fi
fi
echo "test_tiny_nemochonk: $pass passed, $fail failed"
[ $fail -eq 0 ]
