#!/usr/bin/env bash
# The contributor kit (docs/gemm-inventory.md table J; the user, 2026-11-27): one command on a contributor's card that
# writes one file to attach to the GitHub issue, with what the shared GEMM layer's inventory needs from that card:
#   A  which kernel and options each matrix product takes (ARC_GEMM_PLAN=1), and the start-up lines (XMX, H8, spills);
#   P  the proof: the hashes of the golden prompts' logits (tests/gemm_golden.ps1's base and short) and gemm_check
#      --quick (the matrix products against a CPU reference on this card);
#   S  the spill scan: every kernel form the model takes on this GPU with the driver's spill bytes (runz --spill-scan),
#      one run a switch set: the defaults, the launcher's options for this PC's kind, best-setups' rows for it;
#   E  the speed: prompt 512 and 4,096 tokens, generation 128 tokens, two runs each;
#   G  the launches a generated token (ARC_LAUNCH_STATS=1) and the kernels' launch counts (--prof / --prof-gen);
#   F  what --ctx auto picks and the GPU memory the server reports for it;
#   E at depth (--depth): generation after long prompts, the prompt's speed at their length.
#   bash bench/contrib_kit.sh --model <a.gguf>[,<b.gguf>] [--device N] [--out <file>] [--quick] [--depth] [--full]
#       [--self-test]
# --device N: which GPU (ZE_AFFINITY_MASK). --quick: one speed run each instead of two. Measured on a Core Ultra 5
# 125H (Windows): the 4B with --quick 282 s in all, step S about 1.5 minutes of it (18 sets); more for larger models
# (one load a set).
# --full: step S also over the tuner's forms (bench/gpu_sweep.sh's lists, one value a run): for fitting kernels, many
# more runs (an hour or more a model).
# --depth: after F, a prompt of 4,096, 32,768 and 131,072 tokens and the model's limit (the context --ctx auto chose in
# F, less the 128 generated and 16), each up to the limit, then 128 generated tokens, once each (one prompt pass: the
# per-step times show the slope over depth); ~10-30 more minutes a model. Off with --quick.
# --self-test: the name hiding over fixed sample lines, no GPU run; exit 1 on any line not as expected.
# bench/contrib_kit.ps1 is the same for Windows; the two must stay the same (change both together). Every GPU run goes
# through bench/gpu_guard.sh. It starts only when no other GPU job runs (a server of yours included: close it first),
# and stops only the server it started. The runs use the defaults: the shell's ARC_* / INFERZERO_* switches are cleared
# for them (but ARC_DATA_DIR), their names in the file.
# Nothing personal is written (the file is posted publicly): the models' folders become <model dir>, this folder
# <inferzero>, the temporary folder <temp> and the home folder ~ (in any casing), the user and host names <user> /
# <host> wherever they stand as a word (a name with letters outside ASCII also as a console may mangle it), any other
# absolute path <path>/<model file> for a given model's file or <file>, and gpu_guard's own lines are left out.
# Needs GNU sed (its I flag), as every Linux the engine runs on has.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNZ="$ROOT/bin/runz" SERVERZ="$ROOT/bin/serverz" GUARD="$ROOT/bench/gpu_guard.sh"
MODELS="" DEVICE="" OUT="" QUICK=0 DEPTH=0 FULL=0 SELFTEST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODELS="${MODELS:+$MODELS,}$2"; shift 2;;
    --device) DEVICE=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --quick) QUICK=1; shift;;
    --depth) DEPTH=1; shift;;
    --full) FULL=1; shift;;
    --self-test) SELFTEST=1; shift;;
    *) echo "unknown option: $1 (--model a.gguf[,b.gguf] [--device N] [--out F] [--quick] [--depth] [--full] [--self-test])" >&2; exit 1;;
  esac
done
TMP=$(mktemp -d)
GPID=""
# (on any exit: the server this kit started, if it still runs, and the temporary folder)
cleanup() { [ -n "$GPID" ] && stop_server "$GPID"; rm -rf "$TMP"; }
trap cleanup EXIT

# ---- the hiding: one sed script, built from the folders and names (byte-wise, LC_ALL=C, so a letter outside ASCII is
# matched as 1-4 bytes of anything but a separator: a narrow-string program's "é" may come out as "?" or U+FFFD)
sed_esc() { printf '%s' "$1" | LC_ALL=C sed 's/[][\/.^$*+?(){}|#]/\\&/g'; }
name_pat() {  # TEXT: a regex for it, ASCII escaped, each byte outside ASCII one run of 1-4 non-separator bytes
  local s="$1" out="" c i
  local LC_ALL=C
  for ((i = 0; i < ${#s}; i++)); do
    c="${s:i:1}"
    if [ "$(printf '%d' "'$c")" -ge 128 ] 2>/dev/null || [ "$(printf '%d' "'$c")" -lt 0 ] 2>/dev/null; then
      case "$out" in *'[^/[:space:]]{1,4}') ;; *) out="$out"'[^/[:space:]]{1,4}';; esac  # (one run per letter's bytes)
    else
      out="$out$(sed_esc "$c")"
    fi
  done
  printf '%s' "$out"
}
PATH_START='(^|[[:space:]"'"'"'(=:])'  # (a folder only where a path starts: /root must not match inside /data/root/x)
build_hide() {  # SED_FILE MODEL_DIRS(;) ROOT TEMPS(;) HOME USER HOSTS(;) MODEL_FILES(;)
  local f="$1" mdirs="$2" root="$3" temps="$4" home="$5" user="$6" hosts="$7" mfiles="$8" d n r
  local IFS=';'  # (the lists' separator, this function's own: the caller's "$*" and word splitting stay as they were)
  : > "$f"
  # (the folders, the longest first, so one inside another (the temporary folder inside home) wins)
  { for d in $mdirs; do [ -n "$d" ] && printf '%s\t<model dir>\n' "$d"; done
    [ -n "$root" ] && printf '%s\t<inferzero>\n' "$root"
    for d in $temps; do [ -n "$d" ] && printf '%s\t<temp>\n' "${d%/}"; done
    [ -n "$home" ] && printf '%s\t~\n' "${home%/}"; } |
    awk -F'\t' '{ print length($1) "\t" $0 }' | sort -rn | cut -f2- |
    while IFS=$'\t' read -r d r; do
      printf 's#%s%s#\\1%s#gI\n' "$PATH_START" "$(name_pat "$d")" "$r" >> "$f"
    done
  # (then any absolute path left. Its end cannot be found once folder names may hold spaces ("My Models"), so from its
  #  start to the end of the line, or to a <...> the folder pass wrote, it becomes <path>, its spaces before such a
  #  <...> kept; a given model's file name in that span gives <path>/<model file> and keeps what follows it (the
  #  Researcher's review, 2026-11-28). Before the names: a name inside such a path would otherwise split it)
  #  A path starts with a name's character after its "/": " / " between words (the memory line's "encoders / speech")
  #  is not one.
  local P0='/[A-Za-z0-9._~$-]'
  for n in $mfiles; do [ -n "$n" ] &&
      printf 's#%s%s[^<]*/(%s)([^A-Za-z0-9_.-]|$)#\\1<path>/\\2\\3#gI\n' "$PATH_START" "$P0" "$(sed_esc "$n")" >> "$f"; done
  printf 's#%s%s[^<]*[^<[:space:]]([[:space:]]+)<#\\1<path>\\2<#g\n' "$PATH_START" "$P0" >> "$f"
  printf 's#%s%s[^<]*#\\1<path>#g\n' "$PATH_START" "$P0" >> "$f"
  # (the user and host names as words, the longest first; under 3 characters left; twice, since a match takes the
  #  character before the next one, as in "name.name")
  { printf '%s\t<user>\n' "$user"; for n in $hosts; do printf '%s\t<host>\n' "$n"; done; } |
    awk -F'\t' 'length($1) >= 3 && !seen[tolower($1)]++ { print length($1) "\t" $0 }' | sort -rn | cut -f2- |
    while IFS=$'\t' read -r n r; do
      printf 's#(^|[^A-Za-z0-9])%s([^A-Za-z0-9]|$)#\\1%s\\2#gI\n' "$(name_pat "$n")" "$r" >> "$f"
      printf 's#(^|[^A-Za-z0-9])%s([^A-Za-z0-9]|$)#\\1%s\\2#gI\n' "$(name_pat "$n")" "$r" >> "$f"
    done
}
hide() { LC_ALL=C sed -E -f "$HIDE_SED"; }
# (gpu_guard's own lines: its command line holds the full paths; anywhere in a line, since its copies can glue a
#  fragment of output in front of one)
dropped() { case "$1" in *"gpu_guard: "*) return 0;; esac; return 1; }

if [ $SELFTEST = 1 ]; then
  HIDE_SED="$TMP/self.sed"
  E=$'\xc3\xa9' EU=$'\xc3\x89'  # (é, É)
  build_hide "$HIDE_SED" "/data/llm/qwen" "/home/jos$E/Work - Contoso/inferzero" "/home/jos$E/.cache/tmp" "/home/jos$E" \
             "jos$E" "DESKTOP-AB1;desktop-ab1.corp.example" "Qwen3.5-4B-UD-Q4_K_XL.gguf"
  bad=0
  check() {  # IN EXPECTED
    local o; o=$(printf '%s\n' "$1" | hide)
    if [ "$o" = "$2" ]; then echo "ok    in:  $1"; echo "      out: $o"; else bad=$((bad + 1)); echo "WRONG in:  $1"; echo "      out: $o   (expected: $2)"; fi
  }
  check "cache at /home/jos$E/.inferzero/kernels" "cache at ~/.inferzero/kernels"
  check "cache at /HOME/JOS$EU/.inferzero/kernels" "cache at ~/.inferzero/kernels"
  check "cache at /home/jos?/.inferzero/kernels" "cache at ~/.inferzero/kernels"
  check "built in /home/jos$E/.cache/tmp/b1.tmp" "built in <temp>/b1.tmp"
  check "runz at /home/jos$E/Work - Contoso/inferzero/bin/runz" "runz at <inferzero>/bin/runz"
  check "expert file /data/other/Flash-Next-IQ3_S.gguf.experts, model /data/llm/qwen/Qwen3.5-4B-UD-Q4_K_XL.gguf" \
        "expert file <path> <model dir>/Qwen3.5-4B-UD-Q4_K_XL.gguf"
  check "a copy /mnt/backup/Qwen3.5-4B-UD-Q4_K_XL.gguf" "a copy <path>/Qwen3.5-4B-UD-Q4_K_XL.gguf"
  check "jos$E on desktop-ab1 (desktop-ab1.corp.example)" "<user> on <host> (<host>)"
  check "Driver D on DESKTOP-AB1" "Driver D on <host>"
  check "also /data/jos$E/x and /mnt/DESKTOP-AB1/y" "also <path>"
  check "removed /srv/x/My Models/private run.gguf.tmp (3.1 GB)" "removed <path>"
  M="memory (--ctx auto): device 20.42 GiB = kept free 0.50 + encoders / speech 1.05 + weights 6.61, 16.5 MiB per 1K tokens"
  check "$M" "$M"
  check "pp512: 1024.0 tokens/s, 2 / 3 runs, MTP / drafter 0.00" "pp512: 1024.0 tokens/s, 2 / 3 runs, MTP / drafter 0.00"
  check "a copy /mnt/back up/Qwen3.5-4B-UD-Q4_K_XL.gguf, done" "a copy <path>/Qwen3.5-4B-UD-Q4_K_XL.gguf, done"
  # (the caller's word splitting is untouched by the hiding's lists)
  w="a b"; set -- $w; if [ $# = 2 ]; then echo "ok    IFS kept"; else bad=$((bad + 1)); echo "WRONG IFS changed"; fi
  if dropped "tg128: 5 msgpu_guard: /x/runz ... (timeout 1800 s, log /tmp/g.log)"; then echo "ok    a gpu_guard line, glued to output, is left out"
  else bad=$((bad + 1)); echo "WRONG a gpu_guard line is kept"; fi
  # (a user name under 3 characters is left, and only it: the host is still hidden, no letter replaced)
  build_hide "$HIDE_SED" "" "" "" "" "jo" "DESKTOP-AB1" ""
  check "Driver D jo on DESKTOP-AB1" "Driver D jo on <host>"
  if [ $bad = 0 ]; then echo "self-test: all ok"; else echo "self-test: $bad WRONG"; exit 1; fi
  exit 0
fi

[ -n "$MODELS" ] || { echo "give --model <a.gguf>[,<b.gguf>]: the models you run (the 27B, the 35B-A3B, Inkling 2 ...)" >&2; exit 1; }
IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
for m in "${MODEL_LIST[@]}"; do [ -f "$m" ] || { echo "model not found: $m" >&2; exit 1; }; done
[ -x "$RUNZ" ] || { echo "bin/runz not found: build it (./build.sh runz serverz)" >&2; exit 1; }
# (no other GPU job, a server of the user's included: gpu_guard would refuse every step, and the memory step must not
#  stop anything it did not start)
BUSY=$(pgrep -l -x 'runz|serverz|attn_bench|xw_peak|gpu_bench|ref_forward|gemm_check' 2>/dev/null | tr '\n' ' ')
if [ -n "$BUSY" ]; then echo "Another GPU job runs: $BUSY. Close it (a server of yours too) and start the kit again." >&2; exit 2; fi
[ -n "$OUT" ] || OUT="$PWD/inferzero-kit-$(date '+%Y%m%d-%H%M').txt"
: > "$OUT"
HIDE_SED="$TMP/hide.sed"
MDIRS="" MFILES=""
for m in "${MODEL_LIST[@]}"; do MDIRS="$MDIRS;$(cd "$(dirname "$m")" && pwd)"; MFILES="$MFILES;$(basename "$m")"; done
TEMPS="${TMPDIR:-}"; [ -d /tmp ] && TEMPS="$TEMPS;/tmp"; [ -d /var/tmp ] && TEMPS="$TEMPS;/var/tmp"
HOSTS="$(hostname 2>/dev/null || uname -n);$(hostname -f 2>/dev/null)"
build_hide "$HIDE_SED" "$MDIRS" "$ROOT" "$TEMPS" "${HOME:-}" "${USER:-$(id -un 2>/dev/null)}" "$HOSTS" "$MFILES"
add() {  # LINE: into the file and to the console, the names hidden; gpu_guard's lines left out
  dropped "$1" && return 0
  printf '%s\n' "$1" | hide | tee -a "$OUT"
}

# the defaults: the shell's switches cleared for the runs (this script's own environment only)
CLEARED=""
for v in $(env | sed -n 's/^\(ARC_[A-Za-z0-9_]*\|INFERZERO_[A-Za-z0-9_]*\)=.*/\1/p'); do
  [ "$v" = ARC_DATA_DIR ] && continue
  CLEARED="${CLEARED:+$CLEARED }$v"
  unset "$v"
done
# (driver and runtime switches stay as the user set them: their names, not values, go into the file as a warning)
RTVARS=$(env | sed -n 's/^\(ZE_[A-Za-z0-9_]*\|IGC_[A-Za-z0-9_]*\|NEO[A-Za-z0-9_]*\)=.*/\1/p' | grep -v '^ZE_AFFINITY_MASK$' | sort | tr '\n' ' ')
[ -n "$DEVICE" ] && export ZE_AFFINITY_MASK="$DEVICE"

# the processes started by one process, its children's children too
descendants() {
  local c
  for c in $(ps -o pid= --ppid "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done
}
stop_server() {  # GPID: only the serverz this kit's gpu_guard started (by process, not by name), then the guard
  local p
  for p in "$1" $(descendants "$1"); do [ "$(ps -o comm= -p "$p" 2>/dev/null)" = serverz ] && kill "$p" 2>/dev/null; done
  wait "$1" 2>/dev/null
}

step() {  # TITLE KEEP_REGEX ENV(k=v, or -) ARGS...: one runz run through gpu_guard, its lines matching KEEP
  # (STEP_TIMEOUT: the run's time limit in seconds, default 1800; the depth runs set it by their length)
  local title="$1" keep="$2" envs="$3"; shift 3
  local m="$1"; shift
  local t="${STEP_TIMEOUT:-1800}"
  add ""
  add "## $title"
  local o code
  if [ "$envs" = - ]; then
    o=$(bash "$GUARD" --timeout "$t" -- "$RUNZ" "$m" "$@" 2>&1); code=$?
    add "runz <model> $*"
  else
    o=$(env "$envs" bash "$GUARD" --timeout "$t" -- "$RUNZ" "$m" "$@" 2>&1); code=$?
    add "runz <model> $*  ($envs)"
  fi
  while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -E "$keep")
  if [ $code -ne 0 ]; then
    add "(exit code $code)"
    while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail -12)
  fi
}

# P: the proof that this card computes what the engine should. The logits of tests/gemm_golden.ps1's base and short
# prompts, hashed as it hashes them (SHA-256, the first 16 hex digits of the --dump-logits file): equal hashes across a
# change, or across owners of the same card and driver, show the same numbers. Then gemm_check --quick: the matrix
# products against a CPU reference on this card, its summary and every case not ok.
proof() {  # MODEL
  local m="$1" id o code gen dump tsv gc="$ROOT/bin/gemm_check"
  add ""
  add "## P. proof: the golden prompts' logits (tests/gemm_golden.ps1's base and short) and gemm_check --quick"
  # (the ARC_* / INFERZERO_* switches are cleared for every run, as golden clears them; the driver's own variables
  #  stay as set, so their names head the proof: a hash unlike the reference may come from one of them)
  [ -n "$RTVARS" ] && add "(driver variables set, not cleared: ${RTVARS% }; a hash unlike golden's may come from them)"
  for id in base short; do
    dump="$TMP/logits-$id.bin"
    rm -f "$dump"
    if [ $id = base ]; then
      o=$(bash "$GUARD" --timeout 1800 -- "$RUNZ" "$m" --text-file "$ROOT/tests/gemm_golden_prompt.txt" --chunk 512 --n 16 --dump-logits "$dump" 2>&1); code=$?
    else
      o=$(bash "$GUARD" --timeout 1800 -- "$RUNZ" "$m" --tokens 1,2,3,4 --n 16 --dump-logits "$dump" 2>&1); code=$?
    fi
    gen=$(printf '%s\n' "$o" | sed -n -E 's/.*generation: ([0-9]+) tokens.*/\1/p' | head -1)
    if [ $code -eq 0 ] && [ -f "$dump" ]; then
      add "logits $id: $(sha256sum "$dump" | cut -c1-16 | tr 'a-f' 'A-F'), ${gen:-?} tokens generated"
    else
      add "logits $id: not made (exit code $code)"
      while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail -8)
    fi
  done
  if [ ! -x "$gc" ]; then add "gemm_check: not in bin/ (a package before 2026-12-01: build it, ./build.sh gemm_check)"; return 0; fi
  tsv="$TMP/gemm_check.tsv"
  o=$(bash "$GUARD" --timeout 1800 -- "$gc" --model "$m" --quick --out "$tsv" 2>&1); code=$?
  while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -E '^(gemm_check:|error:)')
  if [ -f "$tsv" ]; then
    # (the cases FAIL or ERROR, and a pair of forms that "differs" (recorded, not failed), with the header that names
    #  their columns; at most 40. "ran", "not taken" and "skipped" are notes, not faults)
    local bad; bad=$(grep -v '^#' "$tsv" | awk -F'\t' 'NR > 1 && $8 ~ /^(FAIL|ERROR|differs)$/' | head -40)
    if [ -n "$bad" ]; then
      add "$(grep -v '^#' "$tsv" | head -1)"
      while IFS= read -r l; do add "$l"; done <<< "$bad"
    fi
  fi
  if [ $code -ne 0 ]; then
    add "(gemm_check exit code $code)"
    while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail -8)
  fi
}

# S: the spill scan (docs/spills.md: the gate is each family's driver count). runz --spill-scan builds every kernel
# form the model takes on this GPU and prints each with the driver's spill bytes; the switches read once a process are
# a run each, so one run a switch set: the defaults; each env option of scripts/options.tsv that applies to this PC's
# kind (zero-launcher.sh's sw_pc_kinds, as the launcher reads it) at its other value (both when the engine picks it);
# best-setups.tsv's rows for this PC's kind; with --full the tuner's forms too (bench/gpu_sweep.sh's lists, one value a
# run: for fitting kernels, not a merge gate). The forms that spill, merged over the sets, with the sets that made them
spill_sets() {  # PC_WORDS: one line a set, NAME<TAB>ENV (k=v ..., or - for the defaults)
  printf 'defaults\t-\n'
  awk -F'\t' -v pc=" $1 " '
    FNR == 1 { for (i = 1; i <= NF; i++) c[FILENAME, $i] = i; next }
    FILENAME ~ /options\.tsv$/ {
      kind = $c[FILENAME, "kind"]; name = $c[FILENAME, "name"]; on = $c[FILENAME, "on"]; off = $c[FILENAME, "off"]
      if (kind != "env" || name !~ /^ARC_/ || substr(on, 1, 1) == "<") next
      oname[$c[FILENAME, "id"]] = name; oon[$c[FILENAME, "id"]] = on
      n = split($c[FILENAME, "applies"], a, ";"); pw = 0; hit = 0
      for (i = 1; i <= n; i++) {
        w = a[i]; gsub(/^ +| +$/, "", w)
        if (w ~ /^(b-series|alchemist|igpu-140t|igpu-xe2|igpu-xe-lpg|igpu-xe-lp|multi-gpu)$/) { pw++; if (index(pc, " " w " ")) hit = 1 }
      }
      if (pc != "  " && pw && !hit) next
      d = $c[FILENAME, "default"]; sub(/^ +/, "", d)
      if (d ~ /^off([^A-Za-z0-9_]|$)/) v = on
      else if (d ~ /^on([^A-Za-z0-9_]|$)/ && d !~ /^on *:/) v = off
      else v = on " " off
      m = split(v, vv, " ")
      for (j = 1; j <= m; j++) if (vv[j] != "") printf "%s=%s\t%s=%s\n", name, vv[j], name, vv[j]
      next
    }
    FILENAME ~ /best-setups\.tsv$/ {
      if ($0 ~ /^#/) next
      n = split($c[FILENAME, "pc"], a, ";"); ok = 1
      for (i = 1; i <= n; i++) { w = a[i]; gsub(/^ +| +$/, "", w); if (w != "" && w != "-" && !index(pc, " " w " ")) ok = 0 }
      if (!ok) next
      n = split($c[FILENAME, "settings"], s, /[;, ]+/); e = ""
      for (i = 1; i <= n; i++) {
        split(s[i], kv, "=")
        if (kv[1] == "Opt" && (kv[2] in oname)) e = e (e ? " " : "") oname[kv[2]] "=" oon[kv[2]]
        else if (kv[1] == "Npu" && kv[2] == "on") e = e (e ? " " : "") "ARC_NPU=1"   # (the launcher -Npu: serverz --npu on)
      }
      if (e != "") printf "best %s\t%s\n", $c[FILENAME, "id"], e
    }' "$ROOT/scripts/options.tsv" "$ROOT/scripts/best-setups.tsv" 2>/dev/null
  if [ "$FULL" = 1 ] && [ -f "$ROOT/bench/gpu_sweep.sh" ]; then
    grep -oE '"ARC_[A-Z0-9_]+\|[0-9 ]+\|' "$ROOT/bench/gpu_sweep.sh" | tr -d '"' | while IFS='|' read -r n vals _; do
      for v in $vals; do printf '%s=%s\t%s=%s\n' "$n" "$v" "$n" "$v"; done
    done
    grep -oE '"[^"|]*\|(ARC_[A-Z0-9_]+=[^" ]+ ?)+"' "$ROOT/bench/gpu_sweep.sh" | sed -E 's/^"[^|]*\|//; s/ ?"$//' | while IFS= read -r e; do
      printf '%s\t%s\n' "$e" "$e"
    done
  fi
}
spill_scan() {  # MODEL
  local m="$1" pc sets n name envs o code sa sum forms="$TMP/spill-forms.tsv"
  # (this PC's kind as the launcher reads it: zero-launcher.sh's own function, so the two agree)
  pc=$(bash -c "source <(sed -n '/^sw_pc_kinds() {/,/^}/p' \"$ROOT/zero-launcher.sh\"); sw_pc_kinds" 2>/dev/null || true)
  sets=$(spill_sets "$pc" | awk -F'\t' '!seen[$1]++')
  n=$(printf '%s\n' "$sets" | grep -c .)
  add ""
  add "## S. spill scan (runz --spill-scan once a switch set; this PC: ${pc:-kind not known}; $n sets$([ "$FULL" = 1 ] && printf ', --full'))"
  : > "$forms"
  while IFS=$'\t' read -r name envs; do
    [ -n "$name" ] || continue
    # (the depth pass, the forms past 16K, with the defaults only: a switch set's run is the load and the short passes)
    if [ "$name" = defaults ]; then sa=(--spill-scan); else sa=(--spill-scan --spill-depth 0); fi
    if [ "$envs" = - ]; then
      o=$(bash "$GUARD" --timeout 1800 -- "$RUNZ" "$m" "${sa[@]}" 2>&1); code=$?
    else
      # shellcheck disable=SC2086
      o=$(env $envs bash "$GUARD" --timeout 1800 -- "$RUNZ" "$m" "${sa[@]}" 2>&1); code=$?
    fi
    sum=$(printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ([0-9]+ kernel forms .*)$/\1/p' | head -1)
    if [ $code -ne 0 ] || [ -z "$sum" ]; then
      # (a scan that did not finish, a load out of memory most likely: once more without the depth pass and the second
      #  slot, so the card's forms are still had; the Researcher's review)
      add "set $name : the scan failed (exit code $code); again without the depth pass and the second slot"
      while IFS= read -r l; do add "  $l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | grep -v '^[[:space:]]*$' | tail -4)
      if [ "$envs" = - ]; then
        o=$(bash "$GUARD" --timeout 1800 -- "$RUNZ" "$m" --spill-scan --spill-depth 0 --spill-no-batch 2>&1); code=$?
      else
        # shellcheck disable=SC2086
        o=$(env $envs bash "$GUARD" --timeout 1800 -- "$RUNZ" "$m" --spill-scan --spill-depth 0 --spill-no-batch 2>&1); code=$?
      fi
      sum=$(printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ([0-9]+ kernel forms .*)$/\1/p' | head -1)
      [ $code -eq 0 ] && [ -n "$sum" ] && add "set $name : depth pass / batched slots not reached: memory (the first run failed)"
    fi
    if [ $code -ne 0 ] || [ -z "$sum" ]; then
      add "set $name : the scan failed (exit code $code)"
      while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail -6)
      continue
    fi
    add "set $name : $sum"
    while IFS= read -r l; do
      { [ "$name" = defaults ] || [[ "$l" == "depth pass"* ]]; } && add "  $l"
    done < <(printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ((not reached|depth pass): .*)$/\1/p')
    # (kernel, spill, private, options, set)
    printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ([^ ]+) \| spill ([0-9]+) \| private ([0-9]+) \| [a-z]+ \| (.*)$/\1\t\2\t\3\t\4/p' |
      awk -F'\t' -v s="$name" '{ sub(/[ \r]+$/, "", $4); print $1 "\t" $2 "\t" $3 "\t" $4 "\t" s }' >> "$forms"
  done <<< "$sets"
  # (merged: each kernel and options once, the sets that made it; the spilling ones, worst first)
  local nf ns
  nf=$(awk -F'\t' '!seen[$1 FS $4]++' "$forms" | grep -c .)
  ns=$(awk -F'\t' '$2 > 0 && !seen[$1 FS $4]++' "$forms" | grep -c .)
  add "forms over every set: $nf, of them spilling: $ns (spill and private bytes a thread; the sets that made each)"
  while IFS= read -r l; do add "$l"; done < <(awk -F'\t' -v n="$n" '
    $2 > 0 { k = $1 FS $4; if (!(k in sp)) { sp[k] = $2; pv[k] = $3; kn[k] = $1; op[k] = $4; order[++c] = k }
             cnt[k]++; if (cnt[k] <= 4) ss[k] = ss[k] (ss[k] ? ", " : "") $5 }
    END {
      for (i = 1; i <= c; i++) { k = order[i]
        s = (cnt[k] == n) ? "every set" : (cnt[k] > 4 ? ss[k] " and " (cnt[k] - 4) " more" : ss[k])
        printf "%012d\tspill %d | private %d | %s | %s | %s\n", 999999999999 - sp[k], sp[k], pv[k], kn[k], s, op[k] }
    }' "$forms" | sort | cut -f2-)
}

echo "The kit starts a server of its own for its memory step and stops only that one."
REL="(not a package)"
[ -f "$ROOT/bin/PREBUILT.txt" ] && REL=$(head -1 "$ROOT/bin/PREBUILT.txt")
COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)
add "# inferzero contributor kit, $(date '+%Y-%m-%d %H:%M')"
add "release: $REL${COMMIT:+, commit $COMMIT}"
add "OS: $(uname -sr)"
add "CPU: $(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo 2>/dev/null | head -1); RAM: $(awk '/MemTotal/ {printf "%.0f", $2 / 1048576}' /proc/meminfo 2>/dev/null) GB"
while IFS= read -r g; do add "GPU: $g"; done < <(lspci -nn 2>/dev/null | grep -Ei 'vga|display|3d' | grep -i intel | sed 's/^[0-9a-f:.]* //')
# (the driver on Linux is the compute runtime: its packages' versions, whichever package manager the system has; the
#  engine's own "kernels compiled by ... driver" line is in section A too)
RT=$( { dpkg-query -W -f='${Package} ${Version}\n' intel-opencl-icd libze-intel-gpu1 intel-level-zero-gpu libze1 libigc2 libigc1 2>/dev/null \
        || rpm -q intel-opencl intel-level-zero-gpu level-zero intel-igc-core 2>/dev/null \
        || pacman -Q intel-compute-runtime level-zero-loader intel-graphics-compiler 2>/dev/null; } | grep -v "not installed\|no packages found\|was not found")
if [ -n "$RT" ]; then while IFS= read -r l; do add "runtime: $l"; done <<< "$RT"; else add "runtime: (no package versions found)"; fi
if [ -n "$DEVICE" ]; then add "device: ZE_AFFINITY_MASK=$DEVICE"; else add "device: the default"; fi
add "switches cleared for the runs: ${CLEARED:--}"
[ -n "$RTVARS" ] && add "warning: driver / runtime variables set (kept for the runs): $RTVARS"
RUNS=2; [ $QUICK = 1 ] && RUNS=1
for m in "${MODEL_LIST[@]}"; do
  add ""
  add "# model: $(basename "$m") ($(awk -v b="$(stat -c %s "$m")" 'BEGIN {printf "%.2f", b / 1073741824}') GB)"
  # (gemm-plan anywhere in a line: a glued fragment must not hide one)
  step "A. kernels (ARC_GEMM_PLAN=1)" '(gemm-plan|^inferzero:|^loaded:)' ARC_GEMM_PLAN=1 "$m" --bench-pp 512 --n 16
  # P: the proof (the logits' hashes, gemm_check --quick)
  proof "$m"
  # S: the spill scan (every kernel form on this GPU, the driver's spill count; one run a switch set)
  spill_scan "$m"
  for i in $(seq 1 $RUNS); do
    step "E. speed, prompt 512 + generation 128 (run $i)" '^(pp[0-9]|tg[0-9]|prompt:|generation:)' - "$m" --bench-pp 512 --n 128
    step "E. speed, prompt 4096 (run $i)" '^(pp[0-9]|prompt:)' - "$m" --bench-pp 4096 --n 1
  done
  step "G. launches a generated token (ARC_LAUNCH_STATS=1)" '^(launches:|tg[0-9])' ARC_LAUNCH_STATS=1 "$m" --bench-pp 512 --n 32
  # (each kernel's row: its time, launches, bytes a call, GB/s and share of the GPU's measured peak, a GEMM's TOPS; the
  #  table's first lines say the peak and the GPU time in all)
  step "G. generation profile (--prof-gen)" '(launches\)|tg steps|GPU time by kernel|measured [0-9]+ GB/s|int8 TOPS \()' - "$m" --bench-pp 512 --n 32 --prof-gen
  step "G. prompt profile (--prof)" '(launches\)|GPU time by kernel|measured [0-9]+ GB/s|int8 TOPS \()' - "$m" --bench-pp 512 --n 1 --prof
  # F: --ctx auto in the server: its memory line, then the server it started is stopped (by process, not by name)
  add ""
  add "## F. memory (serverz --ctx auto)"
  LOG="$TMP/serverz.log"
  : > "$LOG"
  bash "$GUARD" --timeout 900 -- "$SERVERZ" -m "$m" --port 18999 --ctx auto > "$LOG" 2>&1 &
  GPID=$!
  for _ in $(seq 1 1680); do
    grep -q "listening on" "$LOG" 2>/dev/null && break
    kill -0 "$GPID" 2>/dev/null || break
    sleep 0.5
  done
  stop_server "$GPID"
  GPID=""
  while IFS= read -r l; do add "$(printf '%s' "$l" | sed -E 's/^[^ ]+ [^ ]+ [IWE] //')"; done \
    < <(grep -v 'gpu_guard: ' "$LOG" | grep -E 'memory \(--ctx auto\)|--ctx auto|loaded|context|error|failed' |
        sed -E 's/^[^ ]+ [^ ]+ [IWE] //' | awk '!seen[$0]++')  # (each line once, as the .ps1)
  # E at depth: one prompt pass (ARC_BENCH_RUNS=1) of each length up to the limit F found, then 128 generated tokens
  if [ $DEPTH = 1 ] && [ $QUICK = 0 ]; then
    # (the context the server chose: its "loaded in ... | ctx N |" line. Not "--ctx auto: N tokens", the model list's
    #  line, which a loading server does not print: the first version read that one and a mock printing it passed,
    #  2026-11-30. A mock must print the real program's lines, checked against a real log)
    AUTO=$(grep -v 'gpu_guard: ' "$LOG" | sed -n -E 's/.*loaded in [0-9.]+ s \|.*\| ctx ([0-9]+)( in each of [0-9]+ slots)? \|.*/\1/p' | head -1)
    LIM=0
    [ -n "$AUTO" ] && LIM=$((AUTO - 128 - 16))
    if [ "$LIM" -le 0 ]; then add ""; add "## E at depth: skipped (F gave no --ctx auto context)"; fi
    for L in 4096 32768 131072; do
      [ "$L" -lt "$LIM" ] || continue
      STEP_TIMEOUT=$((600 + L / 20)) step "E at depth, prompt $L + generation 128" '^(pp[0-9]|tg[0-9]|tg steps)' ARC_BENCH_RUNS=1 "$m" --bench-pp "$L" --n 128
    done
    if [ "$LIM" -gt 0 ]; then
      STEP_TIMEOUT=$((600 + LIM / 20)) step "E at depth, prompt $LIM + generation 128 (the limit)" '^(pp[0-9]|tg[0-9]|tg steps)' ARC_BENCH_RUNS=1 "$m" --bench-pp "$LIM" --n 128
    fi
  fi
done
echo
echo "Done. Please attach this file to the GitHub issue: $OUT"
