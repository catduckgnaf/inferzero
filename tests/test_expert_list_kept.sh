#!/usr/bin/env bash
# A MoE model's saved expert list (its .lru file: what the next start loads into the GPU's cache) stays as it was after
# runz's measuring modes, and is written by a plain prompt (zero/xcache.h save_state, EngineOptions::expert_list_fixed).
#   bash tests/test_expert_list_kept.sh MODEL.gguf [runz options, e.g. --gpus 2 --split layer]
# The model: a MoE model whose experts go through the cache (one that does not fit the GPU, or --xcache-gb N given
# here). The list files found after the first plain prompt are put back at the end. Exit 1 on a failure.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
MODEL=${1:?a MoE model file}; shift
LOG=$(mktemp -d); ok=1
run() {
  timeout 900 bin/runz "$MODEL" "$@" > "$LOG/out" 2>&1 && return
  echo "FAIL runz $*: exit $?"; tail -5 "$LOG/out"; ok=0
}
sums() { for f in "${LISTS[@]}"; do cksum "$f"; stat -c %Y "$f"; done; }
IDS=$(seq -s, 1000 1063)
run --tokens "$IDS" --n 4 "$@"  # (plain: the lists exist after it)
DIR=$(grep -aoE 'file .*\.experts' "$LOG/out" | head -1 | sed 's/^file //')
[ -n "$DIR" ] || { echo "FAIL: no expert cache in this run (the model fits, or is not a MoE model)"; exit 1; }
mapfile -t LISTS < <(ls "${DIR%.experts}"*.lru 2> /dev/null)
[ "${#LISTS[@]}" -gt 0 ] || { echo "FAIL: no list next to $DIR after a plain prompt"; exit 1; }
for i in "${!LISTS[@]}"; do cp -p "${LISTS[$i]}" "$LOG/$i.keep"; done
before=$(sums); sleep 1.1
check() {
  if [ "$(sums)" = "$before" ]; then echo "ok: $1 leaves the list"; else echo "FAIL: $1 wrote the list"; ok=0; fi
}
run --bench-pp 512 --n 8 "$@"; check --bench-pp
run --tokens "$IDS" --n 4 --dump-logits "$LOG/l.bin" "$@"; check --dump-logits
run --tokens "$(seq -s, 5000 5255)" --n 4 "$@"
if [ "$(sums)" != "$before" ]; then echo "ok: a plain prompt writes it"; else echo "FAIL: a plain one did not"; ok=0; fi
for i in "${!LISTS[@]}"; do cp -p "$LOG/$i.keep" "${LISTS[$i]}"; done
rm -rf "$LOG"
[ $ok = 1 ] && echo "test_expert_list_kept: passed" || { echo "test_expert_list_kept: FAILED"; exit 1; }
