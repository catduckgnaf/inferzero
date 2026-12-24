#!/usr/bin/env bash
# Drafters and pictures on a split model: every layout (one GPU, --gpus N, --gpus N --split layer) with and without the
# drafter, and the picture's answer on a split against one GPU's. Linux; uses the GPU.
#   bash tests/test_split_features.sh --sim                       the small random models (tools/make_tiny_*), one GPU
#   bash tests/test_split_features.sh --model M.gguf --dflash D.gguf [--gpus 2,3]      a real model (DFlash2, DSpark)
#   bash tests/test_split_features.sh --model M.gguf --mtp [--mmproj P.gguf --image I.png]    (MTP, pictures)
# What must hold:
#   - drafts are made, and the drafted text is the plain text of the same layout;
#   - the layer split's plain text is one GPU's (its logits are the same bits). A tensor split's may leave it at a near
#     tie (its sums add in another order), so that is only printed;
#   - pictures: bench/vision_split.sh's verdict.
# Options:
#   --gpus 2,4      the splits (default 2,4: the small models' heads divide by both)
#   --sim           every shard on one GPU (ARC_TP_SIM=1): correctness only
#   --tokens IDS    the prompt's token ids (default: 96 made-up ones below 483, for the small models)
#   --n N           tokens to generate (default 24)
#   --runner "R"    put in front of every runz, e.g. a watchdog with its seconds
# Exit code: 0 when all passed, 1 when a check failed, 2 when nothing could run.
set -u
cd "$(dirname "$0")/.." || exit 2
MODEL="" DFLASH="" MTP=0 MMPROJ="" IMAGE="bench/small-text.png" GPUS="2,4" SIM=0 IDS="" N=24 RUNNER=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:-}"; shift 2 ;;
    --dflash) DFLASH="${2:-}"; shift 2 ;;
    --mtp) MTP=1; shift ;;
    --mmproj) MMPROJ="${2:-}"; shift 2 ;;
    --image) IMAGE="${2:-}"; shift 2 ;;
    --gpus) GPUS="${2:-}"; shift 2 ;;
    --sim) SIM=1; shift ;;
    --tokens) IDS="${2:-}"; shift 2 ;;
    --n) N="${2:-}"; shift 2 ;;
    --runner) RUNNER="${2:-}"; shift 2 ;;
    *) echo "test_split_features: unknown option $1 (see the top of this file)" >&2; exit 2 ;;
  esac
done
if [ -z "$IDS" ]; then
  for i in $(seq 1 96); do IDS="$IDS${IDS:+,}$((3 + i * 37 % 480))"; done
fi
pass=0 fail=0
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
check() {  # check NAME OK DETAIL
  if [ "$2" = 1 ]; then pass=$((pass + 1)); echo "[PASS] $1 $3"; else fail=$((fail + 1)); echo "[FAIL] $1 $3"; fi
}
# run_ids MODEL args...: runz's text as token ids into $out, its drafting line into $drafts, its exit code into $rc
run_ids() {
  local m="$1"; shift
  # shellcheck disable=SC2086  (the runner is words)
  if [ $SIM = 1 ]; then ARC_TP_SIM=1 $RUNNER bin/runz "$m" --tokens "$IDS" --n "$N" "$@" > "$work/log" 2>&1
  else $RUNNER bin/runz "$m" --tokens "$IDS" --n "$N" "$@" > "$work/log" 2>&1; fi
  rc=$?
  out=$(grep '^greedy:' "$work/log" | head -1)
  drafts=$(grep '^MTP: ' "$work/log" | head -1)
  if [ $rc -ne 0 ]; then tail -5 "$work/log" | sed 's/^/    /'; fi
}
# texts NAME MODEL draft-args...: every layout, plain and drafted
texts() {
  local name="$1" m="$2" one="" plain at n sp layouts=(""); shift 2
  for n in ${GPUS//,/ }; do layouts+=("$n:tensor" "$n:layer"); done
  for sp in "${layouts[@]}"; do
    local a=()
    at="one GPU"
    if [ -n "$sp" ]; then
      n="${sp%%:*}"
      a=(--gpus "$n" --split "${sp##*:}")
      at="$n GPUs, ${sp##*:} split"
    fi
    run_ids "$m" "${a[@]+"${a[@]}"}"
    plain="$out"
    check "$name, $at: plain" "$([ $rc = 0 ] && [ -n "$plain" ] && echo 1)" "(exit $rc)"
    # (a lost or hung GPU: nothing more is started on it)
    if [ $rc = 3 ] || [ $rc = 4 ] || [ $rc = 124 ]; then echo "a hang or a lost GPU: stopped"; exit 1; fi
    [ -z "$sp" ] && one="$plain"
    if [ -n "$sp" ] && [ "$plain" != "$one" ]; then
      echo "    one GPU: $one"; echo "    here:    $plain"
      [ "${sp##*:}" = layer ] && check "$name, $at: one GPU's text" 0 ""
    elif [ -n "$sp" ]; then
      check "$name, $at: one GPU's text" 1 ""
    fi
    [ $# -eq 0 ] && continue
    run_ids "$m" "${a[@]+"${a[@]}"}" "$@"
    check "$name, $at: drafts made" "$(echo "$drafts" | grep -q '^MTP: [1-9]' && echo 1)" "$drafts"
    check "$name, $at: the drafted text is the plain text" "$([ $rc = 0 ] && [ "$out" = "$plain" ] && echo 1)" ""
    if [ "$out" != "$plain" ]; then echo "    plain:   $plain"; echo "    drafted: $out"; fi
    if [ $rc = 3 ] || [ $rc = 4 ] || [ $rc = 124 ]; then echo "a hang or a lost GPU: stopped"; exit 1; fi
  done
}
# pictures NAME MODEL MMPROJ extra...: bench/vision_split.sh, a verdict a split
pictures() {
  local name="$1" m="$2" p="$3" s=(); shift 3
  [ $SIM = 1 ] && s=(--sim)
  bash bench/vision_split.sh --model "$m" --mmproj "$p" --image "$IMAGE" --gpus "$GPUS" --out "$work/vis.txt" \
    "${s[@]+"${s[@]}"}" "$@" > "$work/vis.log" 2>&1
  local want got
  want=$(($(echo "$GPUS" | tr ',' '\n' | grep -c .) * 2 + 1))  # (each split's two ways, and one GPU again)
  got=$(grep -c 'PASS$' "$work/vis.txt" 2>/dev/null)
  check "$name: a picture on every split" "$([ "${got:-0}" = "$want" ] && echo 1)" "(${got:-0} of $want)"
  if [ "${got:-0}" != "$want" ]; then tail -20 "$work/vis.log" | sed 's/^/    /'; fi
}
[ -x bin/runz ] || { echo "test_split_features: no bin/runz (./build.sh)" >&2; exit 2; }
if [ -n "$MODEL" ]; then
  d=()
  [ -n "$DFLASH" ] && d=(--dflash "$DFLASH")
  [ $MTP = 1 ] && d+=(--mtp)
  texts "$(basename "$MODEL")" "$MODEL" "${d[@]+"${d[@]}"}"
  [ -n "$MMPROJ" ] && pictures "$(basename "$MODEL")" "$MODEL" "$MMPROJ"
else
  if [ -x bin/make_tiny_nanbeige ] && bin/make_tiny_nanbeige "$work/nb.gguf" > /dev/null; then
    texts "small Nanbeige4.3" "$work/nb.gguf"
  fi
  if [ -x bin/make_tiny_spark ] && bin/make_tiny_spark "$work/sp.gguf" --dspark "$work/sp-dspark.gguf" > /dev/null; then
    texts "small Spark-X2.6, DSpark" "$work/sp.gguf" --dflash "$work/sp-dspark.gguf"
  fi
  # (in a folder of its own: an mtp-*.gguf beside a model is taken without being named)
  mkdir -p "$work/nc"
  if [ -x bin/make_tiny_nemochonk ] && bin/make_tiny_nemochonk "$work/nc/m.gguf" --seed 4 --byte-vocab \
       --drafter "$work/nc/mtp-m.gguf" --mmproj "$work/nc/mmproj-m.gguf" > /dev/null; then
    texts "small NemoChonk, MTP" "$work/nc/m.gguf" --mtp
    if [ -x bin/vision_testz ]; then
      pictures "small NemoChonk" "$work/nc/m.gguf" "$work/nc/mmproj-m.gguf" --tokens 64 --steps 8
    else echo "[SKIP] small NemoChonk's pictures (no bin/vision_testz)"; fi
  fi
fi
[ $((pass + fail)) -gt 0 ] || { echo "test_split_features: nothing ran (no small model's tool in bin)" >&2; exit 2; }
echo "test_split_features: $pass passed, $fail failed"
[ $fail -eq 0 ]
