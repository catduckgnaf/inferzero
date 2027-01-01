#!/usr/bin/env bash
# Does a change that moves the logits still pick the right tool? The KL is a mean over ordinary text; which tool a
# model calls hangs on one or two tokens where it can be nearly undecided, so a small shift there changes the whole
# answer and hardly shows in the mean (issue #344, 2026-12-29). The questions: tests/tool_choice.txt.
#   bash tests/test_tool_choice.sh --model FILE --base "FORM" --new "FORM" [--seeds N] [--port P] [--out DIR]
#                                  [--base-dir DIR] [--new-dir DIR] [--questions FILE] [--rest S]
#   bash tests/test_tool_choice.sh --compare BASE.txt NEW.txt
# FORM: words for serverz, VAR=x ones for its environment: --new "--mode fast ARC_HC_W8_ONE=0". --base-dir / --new-dir:
# the folder whose bin/serverz answers (this one by default), for two builds. Each question gets one greedy answer and
# --seeds drawn ones (5; temperature 0.7, seeds 1..N, the same for both forms). Right: exactly the tool asked for.
# --rest S: seconds between the two servers (0), for a card that has to cool.
# Prints both forms' right answers, the questions that changed, and a verdict from the answers that differ:
#   WORSE  lost - gained > 2 * sqrt(lost + gained): more than chance explains, exit 1
#   ok     anything else, exit 0. A failed run: exit 2
# Several seeds of one question are not independent, so read the questions named before trusting either verdict.
# One GPU: the one ZE_AFFINITY_MASK picks, as for any run. Needs bin/serverz (./build.sh serverz), curl and jq.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
QUESTIONS="$ROOT/tests/tool_choice.txt"
MODEL="" BASE="" NEW="" SEEDS=5 PORT=18347 OUT="" BASE_DIR="$ROOT" NEW_DIR="$ROOT" CMP_A="" CMP_B="" REST=0
die() { echo "tool_choice: $1" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) sed -n '2,/^set /{/^#/p;}' "${BASH_SOURCE[0]}"; exit 0 ;;
    --compare) [ $# -ge 3 ] || die "--compare needs two files"; CMP_A="$2"; CMP_B="$3"; shift 2 ;;
    --model|--base|--new|--seeds|--port|--out|--base-dir|--new-dir|--questions|--rest)
      [ $# -ge 2 ] || die "$1 needs a value"
      case "$1" in
        --model) MODEL="$2" ;; --base) BASE="$2" ;; --new) NEW="$2" ;; --seeds) SEEDS="$2" ;; --port) PORT="$2" ;;
        --out) OUT="$2" ;; --base-dir) BASE_DIR="$2" ;; --new-dir) NEW_DIR="$2" ;; --questions) QUESTIONS="$2" ;;
        --rest) REST="$2" ;;
      esac
      shift ;;
    *) die "option not known: $1" ;;
  esac
  shift
done

# A result file: a line per answer, "QUESTION SEED WANTED CALLED" (seed 0: greedy; CALLED: names joined by +, or none)
compare() {
  local f
  for f in "$1" "$2"; do [ -s "$f" ] || die "no answers in $f"; done
  awk '
    FNR == 1 { file++ }
    { k = $1 " " $2; ok = $3 == $4 }
    file == 1 { a[k] = ok; na++; ra += ok; next }
    !(k in a) || (k in seen) { bad = 1; next }
    { seen[k] = 1; nb++; rb += ok; name[$1] = $3
      if (a[k] && !ok) { lost++; l[$1]++; to[$1] = to[$1] " " $4 }
      if (!a[k] && ok) { gained++; g[$1]++ }
    }
    END {
      if (bad || na != nb) { print "tool_choice: the two files do not hold the same answers"; exit 2 }
      printf "right: base %d of %d, new %d of %d; lost %d, gained %d\n", ra, na, rb, nb, lost, gained
      for (i = 1; i <= na; i++) if (l[i] || g[i])
        printf "  question %s (%s): lost %d%s, gained %d\n", i, name[i], l[i],
               l[i] ? " (" substr(to[i], 2) ")" : "", g[i]
      d = lost - gained
      if (d > 0 && d * d > 4 * (lost + gained)) { print "WORSE: more answers lost than chance explains"; exit 1 }
      print "ok"
    }' "$1" "$2"
}
if [ -n "$CMP_A" ]; then compare "$CMP_A" "$CMP_B"; exit $?; fi

[ -s "$MODEL" ] || die "no model file: ${MODEL:-give --model}"
[ -n "$BASE" ] && [ -n "$NEW" ] || die "give both forms, --base and --new"
[ "$SEEDS" -ge 0 ] 2>/dev/null || die "--seeds: a number"
[ "$REST" -ge 0 ] 2>/dev/null || die "--rest: a number"
[ -s "$QUESTIONS" ] || die "no questions: $QUESTIONS"
for t in curl jq; do command -v $t > /dev/null || die "needs $t"; done
for d in "$BASE_DIR" "$NEW_DIR"; do [ -x "$d/bin/serverz" ] || die "no bin/serverz in $d (./build.sh serverz)"; done
[ -n "$OUT" ] || OUT=$(mktemp -d)
mkdir -p "$OUT" || die "cannot write $OUT"
URL="http://127.0.0.1:$PORT"
curl -s -m 5 "$URL/health" > /dev/null && die "something answers on port $PORT already: give --port"
SRV=""
stop_server() { [ -z "$SRV" ] || { kill -TERM "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; SRV=""; }; }
trap stop_server EXIT
trap 'exit 2' INT TERM

# request LINE TEMPERATURE SEED: the chat request of a question, every argument a string
request() {
  jq -Rc --argjson t "$2" --argjson s "$3" 'split("|") as $p | {
    model: "x", max_tokens: 200, temperature: $t, top_p: 0.8, top_k: 20, seed: $s,
    presence_penalty: (if $t > 0 then 1.5 else 0 end), chat_template_kwargs: {enable_thinking: false},
    messages: [{role: "user", content: $p[1]}],
    tools: [$p[2:][] | split(":") as $f | ($f[2] | split(",")) as $a | {type: "function", function: {
      name: $f[0], description: $f[1], parameters: {
        type: "object", properties: ($a | map({(.): {type: "string"}}) | add), required: $a}}}]}' <<< "$1"
}

# answers NAME DIR FORM: a server of that form, every question asked, the calls in $OUT/NAME.txt
answers() {
  local name="$1" dir="$2" form="$3" w line k=0 s t r c envs=() args=()
  for w in $form; do if [[ "$w" =~ ^[A-Z][A-Z0-9_]*= ]]; then envs+=("$w"); else args+=("$w"); fi; done
  (cd "$dir" && exec env ${envs[@]+"${envs[@]}"} bin/serverz --model "$MODEL" --ctx 8192 --port "$PORT" \
    --no-prefix-cache --session-cache-gb 0 --mmproj - ${args[@]+"${args[@]}"}) > "$OUT/$name.log" 2>&1 &
  SRV=$!
  for ((s = 0; s < 1800; s++)); do
    curl -sf -m 5 "$URL/health" 2>/dev/null | grep -q '"ok"' && break
    kill -0 "$SRV" 2>/dev/null || break
    sleep 1
  done
  curl -sf -m 5 "$URL/health" 2>/dev/null | grep -q '"ok"' || { tail -5 "$OUT/$name.log" >&2; die "$name: no server"; }
  : > "$OUT/$name.txt"
  while IFS= read -r line; do
    case "$line" in ''|'#'*) continue ;; esac
    k=$((k + 1))
    for ((s = 0; s <= SEEDS; s++)); do
      t=0.7; [ "$s" -gt 0 ] || t=0
      r=$(request "$line" "$t" "$s" | curl -s -m 180 "$URL/v1/chat/completions" \
        -H 'Content-Type: application/json' -d @-)
      c=$(jq -er 'if .choices[0].message then [.choices[0].message.tool_calls[]?.function.name] | join("+")
        else error("no answer") end' <<< "$r" 2>/dev/null) || die "$name: question $k, seed $s: ${r:0:200}"
      echo "$k $s ${line%%|*} ${c:-none}" >> "$OUT/$name.txt"
    done
  done < <(tr -d '\r' < "$QUESTIONS")
  stop_server
  echo "$name ($form): $(awk '$3 == $4' "$OUT/$name.txt" | wc -l) of $(wc -l < "$OUT/$name.txt") right"
}

answers base "$BASE_DIR" "$BASE"
sleep "$REST"
answers new "$NEW_DIR" "$NEW"
echo "answers and server logs: $OUT"
compare "$OUT/base.txt" "$OUT/new.txt"
