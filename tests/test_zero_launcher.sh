#!/usr/bin/env bash
# The Linux launcher's service writes and its refusal before a download: in a temporary folder, no GPU, no network,
# no systemctl. Run by CI.
#   bash tests/test_zero_launcher.sh
set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=../zero-launcher.sh
source "$root/zero-launcher.sh"
pass=0 fail=0
ok() { if [ "$1" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL: $2"; fi; }

setup() {  # a fresh config folder and the launcher's defaults for --install-service
  T=$(mktemp -d)
  export XDG_CONFIG_HOME="$T"
  unset HF_HOME HF_HUB_CACHE XDG_CACHE_HOME HF_TOKEN_PATH
  SERVICE_NAME=inferzero REPLACE_SERVICE=0 HOST=127.0.0.1 INSTALL_SERVICE=1
  UNIT="$T/systemd/user/inferzero.service"
  CMD=(/usr/bin/serverz --model /models/a.gguf)
}
teardown() { rm -rf "$T"; }
install() { OUT=$(install_service 2>&1); return $?; }
no_temp() { [ -z "$(find "$(dirname "$UNIT")" -name '.inferzero-*' 2>/dev/null)" ]; }

# 1. a fresh unit is written, no temporary file left
setup; install; rc=$?
grep -q 'ExecStart="/usr/bin/serverz"' "$UNIT" && [ $rc -eq 0 ] && no_temp; ok $? "fresh unit"
# (systemd itself accepts it, where its tool is installed and the program is there)
if command -v systemd-analyze >/dev/null 2>&1; then
  sed 's|"/usr/bin/serverz"|"/bin/true"|' "$UNIT" > "$T/inferzero-check.service"
  v=$(systemd-analyze verify --user "$T/inferzero-check.service" 2>&1 | grep -F inferzero-check)
  [ -z "$v" ]; ok $? "systemd reads the unit ($v)"
fi
teardown
# 2. an existing unit is left unchanged, and the message names --replace-service
setup; mkdir -p "$(dirname "$UNIT")"; printf 'private Pi unit\n' > "$UNIT"; install; rc=$?
[ $rc -eq 1 ] && [ "$(cat "$UNIT")" = "private Pi unit" ] && [[ "$OUT" == *--replace-service* ]]; ok $? "existing unit unchanged"; teardown
# 3. --replace-service replaces it
setup; install; REPLACE_SERVICE=1; CMD=(/usr/bin/other); install; rc=$?
[ $rc -eq 0 ] && grep -q 'ExecStart="/usr/bin/other"' "$UNIT"; ok $? "explicit replacement"; teardown
# 4. replacing a symlinked unit replaces the link itself, never writes through it
setup; printf 'keep me' > "$T/private.txt"; mkdir -p "$(dirname "$UNIT")"; ln -s "$T/private.txt" "$UNIT"
install; rc1=$?; REPLACE_SERVICE=1; install; rc2=$?
[ $rc1 -eq 1 ] && [ $rc2 -eq 0 ] && [ ! -L "$UNIT" ] && [ "$(cat "$T/private.txt")" = "keep me" ]; ok $? "symlink not followed"; teardown
# 5. a separate name: its own unit and printed commands
setup; SERVICE_NAME=inferzero-package-test.service; install; rc=$?
[ $rc -eq 0 ] && [ ! -e "$UNIT" ] && [ -f "$T/systemd/user/inferzero-package-test.service" ] && [[ "$OUT" == *"restart inferzero-package-test"* ]]
ok $? "separate name"; teardown
# 6. names that are not plain unit names are refused, nothing created
setup; r=0
for n in '' '../pi' '/tmp/pi' $'pi\n' 'pi unit' '-pi'; do SERVICE_NAME=$n; install && r=1; done
[ $r -eq 0 ] && [ ! -e "$T/systemd" ]; ok $? "bad names refused"; teardown
# 7. a line break in the command is refused
setup; CMD=($'/bin/server\nExecStartPre=/bin/false'); install; rc=$?
[ $rc -eq 1 ] && [ ! -e "$UNIT" ]; ok $? "line break in command"; teardown
# 8. a line break in a cache variable is refused
setup; export HF_HOME=$'/cache\nExecStartPre=/bin/false'; install; rc=$?
[ $rc -eq 1 ] && [ ! -e "$UNIT" ]; ok $? "line break in cache variable"; unset HF_HOME; teardown
# 9. systemd's specifiers and variables escaped in ExecStart=
setup; CMD=(/bin/serverz 'a$b%"c\d'); install; rc=$?
[ $rc -eq 0 ] && grep -qF '"a$$b%%\"c\\d"' "$UNIT"; ok $? "ExecStart escaping"; teardown
# 10. a unit that appears while the unit is written is kept (the create never replaces a file)
setup; mkdir -p "$(dirname "$UNIT")"
ln() { printf 'other writer' > "$UNIT"; return 1; }  # (another writer wins the race)
install; rc=$?; unset -f ln
[ $rc -eq 1 ] && [ "$(cat "$UNIT")" = "other writer" ] && no_temp; ok $? "racing writer kept"; teardown
# 11. Environment= keeps $ (systemd expands it in ExecStart= only), % doubled
setup; export HF_HOME='/cache/$x%y'; install; rc=$?
[ $rc -eq 0 ] && grep -qF 'Environment="HF_HOME=/cache/$x%%y"' "$UNIT"; ok $? "Environment keeps \$"; unset HF_HOME; teardown
# 12. a file system without hard links: the exclusive create writes the unit, no temporary file left
setup; ln() { return 1; }
install; rc=$?; unset -f ln
[ $rc -eq 0 ] && grep -q 'ExecStart="/usr/bin/serverz"' "$UNIT" && no_temp; ok $? "no hard links"; teardown
# 13. --install-service with an existing unit refuses before any download
setup; mkdir -p "$(dirname "$UNIT")"; printf 'private Pi unit\n' > "$UNIT"
model_path() { return 1; }
download() { echo "DOWNLOADED"; return 0; }
OUT=$(start_key 4b 2>&1); rc=$?
unset -f model_path download; source "$root/zero-launcher.sh"
[ $rc -eq 1 ] && [[ "$OUT" != *DOWNLOADED* ]] && [ "$(cat "$UNIT")" = "private Pi unit" ]; ok $? "refused before download"; teardown

# 14. the switches' rules against tests/launcher_switch_cases.tsv, the cases scripts/launcher-switches.ps1 is
#     checked against (QUEUE row 15 step 3): the reason line each option shows, "-" when it applies
cat_load
nc=0 bad=0
while IFS=$'\t' read -r words pc gpus drafting choices id expect; do
  [ "$words" = words ] && continue
  OPTC=()
  SW_MODE=""  # (mode=fast among the choices: the start's mode)
  if [ "$choices" != - ]; then
    IFS=',' read -r -a cs <<< "$choices"
    for c in "${cs[@]}"; do [ "${c%%=*}" = mode ] && SW_MODE=${c#*=} || OPTC[${c%%=*}]=${c#*=}; done
  fi
  SW_WORDS=${words//;/ }; SW_PC=${pc//;/ }; [ "$pc" = - ] && SW_PC=""; SW_GPUS=$gpus; SW_DRAFTING=$drafting
  got=$(sw_reason "$id"); [ -z "$got" ] && got=-
  nc=$((nc + 1))
  if [ "$got" != "$expect" ]; then bad=1; echo "  $id for [$words] on [$pc], gpus $gpus, drafting $drafting, $choices: '$got', expected '$expect'"; fi
done < <(tr -d '\r' < "$root/tests/launcher_switch_cases.tsv")
[ $bad = 0 ] && [ $nc -gt 20 ]; ok $? "switch reasons ($nc cases)"
# 15. every switch the menu draws has a title, a tip and a line under it that names the output; qsa is a choice
bad=0
for id in "${CT_IDS[@]}"; do
  sw_value "$id" && continue
  [ -n "${CT_tip[$id]}" ] && [ -n "${CT_title[$id]}" ] || { bad=1; echo "  $id: no tip or title"; }
  [[ "$(sw_tipline "$id")" =~ (Same\ output|Output\ checked\ against\ full\ precision)\. ]] || { bad=1; echo "  $id: line under the tip: $(sw_tipline "$id")"; }
done
[ "$(sw_choices qsa)" = "on:Sparse off:Full" ] || { bad=1; echo "  qsa's choices: $(sw_choices qsa)"; }
[ "$(sw_default h8_exact)" = off ] && [ "$(sw_default xcpu)" = auto ] && [ "$(sw_default copy_draft)" = off ] || { bad=1; echo "  defaults"; }
[ $bad = 0 ]; ok $? "tips and choices"
# 16. the full-screen menu fits 80 columns, for every model, with the options pane focused and the folded ones shown
model_path() { return 1; }
OPTC=(); GPUS=1; SW_PC="igpu-xe-lpg"; bad=0
TUI_KEYS=(); for e in "${CATALOG[@]}"; do TUI_KEYS+=("${e%%|*}"); done
for ((s = 0; s < ${#TUI_KEYS[@]}; s++)); do
  for TUI_ADV in 0 1; do  # (the summary with Advanced closed, every option with it open)
  for na in 0 1; do
    for h in 20 24; do  # (and within the terminal's height, the focus on the last option: the list scrolls)
      TUI_SEL=$s TUI_FOC=99 TUI_PANE=opts TUI_SHOWNA=$na TUI_H=$h TUI_OFF=0; n=0 sel=0
      while IFS= read -r l; do
        l=${l//$'\033[K'/}; l=${l//$'\033[H'/}; l=${l//$'\033[J'/}
        n=$((n + 1)); [[ "$l" =~ ^\ \>\ *$((s + 1))\  ]] && sel=$((sel + 1))
        [ ${#l} -le 80 ] || { bad=1; echo "  ${TUI_KEYS[$s]}: a line of ${#l} columns: $l"; }
      done < <(tui_draw)
      [ "$sel" = 1 ] || { bad=1; echo "  ${TUI_KEYS[$s]}: $sel selected rows on a $h-row terminal"; }
      [ $n -le $h ] || { bad=1; echo "  ${TUI_KEYS[$s]}: $n lines for a $h-row terminal (all shown: $na, advanced $TUI_ADV)"; }
    done
  done
  done
done
TUI_ADV=0
unset -f model_path; source "$root/zero-launcher.sh"
[ $bad = 0 ]; ok $? "menu within 80 columns and the terminal's height"
# 16b. Copy drafting chosen, the 27B started with Drafting off: --copy-draft alone, without --mtp (copy drafting
#      needs no drafter since 1b32b39c, #127); with Drafting on both
cat_load; OPTC=(); OPTC[copy_draft]=on; GPUS=1; SW_PC=""; PORT=8090; HOST=""; EXTRA=()
SW_WORDS=$(m_words 27b); SW_DRAFTING=0; SW_SKIP=1; SEL_DRAFT=off; server_cmd /m.gguf 1; a="${CMD[*]}"
SW_DRAFTING=1; SEL_DRAFT=both; server_cmd /m.gguf 1; b="${CMD[*]}"; SW_SKIP=0; SEL_DRAFT=""; OPTC=()
[[ "$a" == *--copy-draft* ]] && [[ "$a" != *--mtp* ]] && [[ "$b" == *--copy-draft* ]] && [[ "$b" == *--mtp* ]]
ok $? "copy drafting with Drafting off and on ($a | $b)"
# 16b2. #81: after a toggle the focus stays on the same option when the folded list changes (Drafting off: the
#       options that need it leave the list, and the focus by index landed on another option)
cat_load; OPTC=(); GPUS=1; SW_PC=""; TUI_SHOWNA=0; TUI_NA_SET=1
TUI_KEYS=(); for e in "${CATALOG[@]}"; do TUI_KEYS+=("${e%%|*}"); done
for ((s = 0; s < ${#TUI_KEYS[@]}; s++)); do [ "${TUI_KEYS[$s]}" = 27b ] && TUI_SEL=$s; done
TUI_ADV=1  # (the options are under Advanced since the two levels, 2026-12-03)
k=27b; unset 'TUI_DRAFT[27b]'; tui_state $k; tui_items $k; before=("${TUI_ITEMS[@]}"); last=${TUI_ITEMS[$((${#TUI_ITEMS[@]} - 6))]}
TUI_FOC=$((${#TUI_ITEMS[@]} - 6)); TUI_DRAFT[$k]=off; tui_keep_focus "$last"; after=("${TUI_ITEMS[@]}")
[ "${TUI_ITEMS[$TUI_FOC]}" = "$last" ] && [ ${#after[@]} -le ${#before[@]} ]
ok $? "the focus follows the option after a toggle (${#before[@]} -> ${#after[@]} items, on $last)"
unset 'TUI_DRAFT[27b]'; TUI_NA_SET=0; TUI_ADV=0
# 16b3. the two levels (the user, 2026-12-03 / 12-25): Advanced closed, the context, the prompt chunk, the summary and
#       Advanced; Space on Advanced opens every option (the start's values last); Space again closes it
k=27b; tui_state $k; tui_items $k; a="${TUI_ITEMS[*]}"
TUI_PANE=opts; TUI_FOC=5; tui_draw > /dev/null; f1=${TUI_ITEMS[$TUI_FOC]}
tui_toggle; tui_keep_focus adv; b="${TUI_ITEMS[*]}"; f2=${TUI_ITEMS[$TUI_FOC]}
tui_toggle; tui_keep_focus adv; c="${TUI_ITEMS[*]}"
[ "$a" = "ctx chunk s_gpu s_mem s_pick adv" ] && [ "$f1" = adv ] && [[ "$b" == "ctx chunk adv draft img"* ]] &&
  [[ "$b" == *"budget api gpus"* ]] &&
  [ "$f2" = adv ] && [ "$c" = "$a" ] && [ "$TUI_ADV" = 0 ]
ok $? "two levels: summary, then Advanced ($a | $b)"
# 16b4. the start's values from the menu: Decoded weights kept off -> --budget 0 in place of options.json's budget;
#       Context steps; API only; --gpu-order -> ARC_GPU_ORDER
cat_load; OPTC=(); OPTC[budget]=12; GPUS=1; SW_PC=""; PORT=8090; HOST=""; EXTRA=(); SEL_DRAFT=off; TUI_ADV=1
TUI_FOC=0; tui_items 27b; for i in "${!TUI_ITEMS[@]}"; do [ "${TUI_ITEMS[$i]}" = budget ] && TUI_FOC=$i; done; BUDGET=""; tui_toggle
for i in "${!TUI_ITEMS[@]}"; do [ "${TUI_ITEMS[$i]}" = ctx ] && TUI_FOC=$i; done; CTX=""; tui_toggle
for i in "${!TUI_ITEMS[@]}"; do [ "${TUI_ITEMS[$i]}" = api ] && TUI_FOC=$i; done; API_ONLY=0; tui_toggle
GPU_ORDER=1,0; server_cmd /m.gguf 0; a="${CMD[*]}"; e="${OPT_ENV[*]}"
BUDGET=""; server_cmd /m.gguf 0; b="${CMD[*]}"
[[ "$a" == *"--budget 0"* ]] && [[ "$a" != *"--budget 12"* ]] && [[ "$a" == *"--ctx 32768"* ]] && [[ "$a" == *"--no-webui"* ]] &&
  [[ "$e" == *"ARC_GPU_ORDER=1,0"* ]] && [[ "$b" == *"--budget 12"* ]] && [[ "$b" != *"--budget 0"* ]]
ok $? "the menu's values reach the server ($a | $e)"
OPTC=(); BUDGET=""; CTX=""; API_ONLY=0; GPU_ORDER=""; SEL_DRAFT=""; TUI_ADV=0; TUI_PANE=models
# 16c. #39: arguments after -- that give --ctx / --think-budget / --session-cache-gb replace the launcher's own;
#      without them the launcher's defaults stay
cat_load; OPTC=(); GPUS=1; SW_PC=""; PORT=8090; HOST=""; SEL_DRAFT=off
EXTRA=(--ctx 50000 --think-budget 2048); server_cmd /m.gguf 0; a="${CMD[*]}"
EXTRA=(-c 4096 --session-cache-gb 0); server_cmd /m.gguf 0; b="${CMD[*]}"
EXTRA=(); server_cmd /m.gguf 0; c="${CMD[*]}"; SEL_DRAFT=""
[[ "$a" != *"--ctx auto"* ]] && [[ "$a" == *"--ctx 50000"* ]] && [[ "$a" != *"--think-budget 8192"* ]] &&
  [[ "$a" == *"--session-cache-gb 8"* ]] && [[ "$b" != *"--ctx auto"* ]] && [[ "$b" != *"--session-cache-gb 8"* ]] &&
  [[ "$b" == *"--think-budget 8192"* ]] && [[ "$c" == *"--ctx auto"* ]] && [[ "$c" == *"--think-budget 8192"* ]]
ok $? "the user's --ctx / --think-budget / --session-cache-gb after -- replace the launcher's ($a | $b | $c)"
# 16d. #39: the launcher's own --ctx N takes the place of --ctx auto (an --ctx after -- still wins); a bad value is
#      refused; --help points to serverz's own options
SEL_DRAFT=off; CTX=32768; EXTRA=(); server_cmd /m.gguf 0; a="${CMD[*]}"
EXTRA=(--ctx 4096); server_cmd /m.gguf 0; b="${CMD[*]}"; CTX=""; EXTRA=(); SEL_DRAFT=""
OUT=$(bash "$root/zero-launcher.sh" --ctx lots --check 2>&1); rc=$?
H=$(bash "$root/zero-launcher.sh" --help 2>&1)
[[ "$a" == *"--ctx 32768"* ]] && [[ "$a" != *"--ctx auto"* ]] && [[ "$b" == *"--ctx 4096"* ]] && [[ "$b" != *"32768"* ]] &&
  [ $rc -eq 2 ] && [[ "$OUT" == *"--ctx: a number of tokens"* ]] && [[ "$H" == *"--ctx N"* ]] && [[ "$H" == *"serverz --help all"* ]]
ok $? "--ctx N of the launcher ($a | $b), a bad --ctx refused, --help names serverz --help all"
# 16e. --mode on the serverz command line, once (one after -- wins), and in --help
cat_load; OPTC=(); GPUS=1; SW_PC=""; PORT=8090; HOST=""; SEL_DRAFT=off; EXTRA=()
MODE=fast; server_cmd /m.gguf 0; a="${CMD[*]}"
EXTRA=(--mode precise); server_cmd /m.gguf 0; b="${CMD[*]}"; EXTRA=(); MODE=""
H=$(bash "$root/zero-launcher.sh" --help 2>&1)
[[ "$a" == *"--mode fast"* ]] && [[ "$b" == *"--mode precise"* ]] && [[ "$b" != *"--mode fast"* ]] &&
  [[ "$H" == *"--mode fast|balanced|precise"* ]]
ok $? "--mode on the server command, once ($a | $b), and in --help"
# 16f. the menu's Mode: only for the models with more than one, none chosen at first, Enter waits for it, Space steps
#      it, kept per model beside Drafting and Images (a file of before without it still read)
T=$(mktemp -d); old=$STATE_DIR; STATE_DIR=$T; TUI_DRAFT=(); TUI_IMG=(); TUI_MODE=(); MODE=""; TUI_WORDS=(); GL_N=0
printf '27b off 0\n' > "$T/launcher-models"; tui_mem_load
[ "${TUI_DRAFT[27b]} ${TUI_IMG[27b]} ${TUI_MODE[27b]:-none}" = "off 0 none" ]; ok $? "a launcher-models file of before"
TUI_ADV=0; tui_items 27b; a="${TUI_ITEMS[*]}"; tui_items qwen4; b="${TUI_ITEMS[*]}"
[[ "$a" != *mode* ]] && [[ "$b" == "mode ctx"* ]]; ok $? "Mode for qwen4 only ($a | $b)"
tui_item_line_v qwen4 mode; a=$TUI_LINE; GL_WHY=""; mode_ready 27b; r1=$?; mode_ready qwen4; r2=$?
[[ "$a" == *"choose one"* ]] && [[ "$a" != *"("* ]] && [ $r1 = 0 ] && [ $r2 != 0 ] && [ -n "$GL_WHY" ]
ok $? "nothing chosen for the user: Enter waits ($a | $GL_WHY)"
TUI_KEYS=(qwen4); TUI_SEL=0; TUI_FOC=0; GL_WHY=""; tui_toggle; a=${TUI_MODE[qwen4]}; tui_toggle; tui_mem_save
tui_item_line_v qwen4 mode; TUI_MODE=(); tui_mem_load; mode_ready qwen4
[ $? = 0 ] && [ "$a ${TUI_MODE[qwen4]}" = "fast balanced" ] && [[ "$TUI_LINE" == *"(Balanced)"* ]]
ok $? "Space steps the mode, and it is kept ($TUI_LINE)"
TUI_KEYS=(nb3b); a=""; for i in 1 2 3; do tui_toggle; a+=" ${TUI_MODE[nb3b]}"; done; tui_item_line_v nb3b mode
[ "$a" = " balanced precise balanced" ] && [[ "$TUI_LINE" != *Fast* ]]
ok $? "a model with two modes: Space goes between them ($a | $TUI_LINE)"
YES=1; mode_pick qwen4 > "$T/o"; a=$MODE; TUI_MODE=(); MODE=""; mode_pick flash >> "$T/o" < /dev/null; b=$MODE; YES=0
[ "$a" = balanced ] && [ -z "$b" ] && grep -q "the model's default" "$T/o"
ok $? "a start without a terminal never waits"
STATE_DIR=$old; TUI_DRAFT=(); TUI_IMG=(); TUI_MODE=(); MODE=""; GL_WHY=""
# 17. --opt with --model: an option the model cannot take is refused with the reason, before options.json is written
#     (xcpu, MoE models only, on the dense 27B; copy_draft, used here before, applies to every model since #127)
T=$(mktemp -d); OUT=$(ARC_DATA_DIR="$T" bash "$root/zero-launcher.sh" --opt xcpu --model 27b 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"--opt xcpu: for MoE models only"* ]] && [ ! -f "$T/options.json" ]; ok $? "--opt refused for the model"
rm -rf "$T"
# 18. best-setups.tsv (the automatic preset): two B-series cards and the 27B get --gpus 2; two unlike cards none; a
#     35B on a Panther Lake B390 the larger chunks; --no-auto none; a --gpus given wins; two of one family with
#     other device IDs (no multi-same: a B60 + B70) none
sw_discrete() { printf '2'; }
cat_load; OPTC=(); NO_AUTO=0; SEL_DRAFT=""
SW_PC="b-series multi-gpu multi-same"; GPUS=0; best_auto 27b >/dev/null; a=$GPUS
SW_PC="b-series multi-gpu"; GPUS=0; best_auto 27b >/dev/null; b=$GPUS
SW_PC="b-series multi-gpu multi-same"; GPUS=0; NO_AUTO=1; best_auto 27b >/dev/null; c=$GPUS; NO_AUTO=0
SW_PC="b-series multi-gpu multi-same"; GPUS=1; best_auto 27b >/dev/null; d=$GPUS
SW_PC="igpu-xe2 igpu-ptl"; GPUS=0; best_auto 35b >/dev/null; e=${OPTC[moe_big_chunk]:-}
[ "$a" = 2 ] && [ "$b" = 0 ] && [ "$c" = 0 ] && [ "$d" = 1 ] && [ "$e" = on ]
ok $? "best-setups rows (two B-series: $a, unlike: $b, --no-auto: $c, --gpus 1 given: $d, B390 35B chunks: $e)"
OPTC=(); GPUS=0; SW_PC=""; unset -f sw_discrete; source "$root/zero-launcher.sh"
# 19. #119: Inkling 2's DSpark drafter for --model FILE: unsloth's layout (the drafter in another snapshot of the
#     model's repository), bartowski's (unsloth's drafter by the model's name), a model in a snapshot's subfolder,
#     none for another Inkling model; Inkling 2 by its GGUF header; --dspark auto / off / FILE in the command, no
#     --mtp for Inkling 2, none for another model (and --dspark FILE refused there), a bad --dspark refused
T=$(mktemp -d); export HF_HUB_CACHE="$T/hub"
un="$HF_HUB_CACHE/models--unsloth--Inkling-2-Mini-GGUF/snapshots"; bt="$HF_HUB_CACHE/models--bartowski--Inkling-2-Mini-GGUF/snapshots/c3"
mkdir -p "$un/a1" "$un/b2/Mainline_Support" "$bt" "$T/big" "$T/q" "$T/own"
ink="$un/a1/Inkling-2-Mini-UD-IQ4_XS.gguf"; drf="$un/b2/dspark-Inkling-2-Mini-Q8_0.gguf"; own="$T/own/dspark-mine.gguf"
: > "$ink"; : > "$drf"; : > "$un/b2/Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf"; : > "$bt/Inkling-2-Mini-Q4_K_M.gguf"
: > "$T/big/Inkling-3-Big-Q4_K_M.gguf"; : > "$T/q/Qwen3.5-4B.gguf"; : > "$own"
printf 'GGUF\003\000\000\000general.architecture\010\000\000\000\015\000\000\000\000\000\000\000inkling2_loop' > "$T/q/model.gguf"
f1=$(find_dspark "$ink"); f2=$(find_dspark "$bt/Inkling-2-Mini-Q4_K_M.gguf"); f3=$(find_dspark "$un/b2/Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf")
f4=$(find_dspark "$T/big/Inkling-3-Big-Q4_K_M.gguf"); fam=$(dspark_family dspark-Inkling-2-Mini-UD-Q4_K_XL.gguf)
is_inkling "$T/q/model.gguf"; h1=$?; is_inkling "$T/q/Qwen3.5-4B.gguf"; h2=$?
[ "$f1" = "$drf" ] && [ "$f2" = "$drf" ] && [ "$f3" = "$drf" ] && [ -z "$f4" ] && [ "$fam" = Inkling-2-Mini ] && [ $h1 = 0 ] && [ $h2 = 1 ]
ok $? "DSpark drafter found (unsloth: $f1, bartowski: $f2, subfolder: $f3, other: '$f4', family $fam, header $h1 / $h2)"
cat_load; OPTC=(); GPUS=1; SW_PC=""; PORT=8090; HOST=""; EXTRA=(); SEL_DRAFT=""
MTP=1; DSPARK=auto; dspark_pick "$ink" >/dev/null; server_cmd /m.gguf "$MTP"; a="${CMD[*]}"
DSPARK=off; dspark_pick "$ink" >/dev/null; server_cmd /m.gguf "$MTP"; b="${CMD[*]}"
DSPARK=$own; dspark_pick "$ink" >/dev/null; server_cmd /m.gguf "$MTP"; c="${CMD[*]}"
EXTRA=(--dspark /x/dspark-y.gguf); DSPARK=auto; dspark_pick "$ink" >/dev/null; server_cmd /m.gguf "$MTP"; e="${CMD[*]}"; EXTRA=()
MTP=1; DSPARK=auto; dspark_pick "$T/q/Qwen3.5-4B.gguf" >/dev/null; server_cmd /m.gguf "$MTP"; d="${CMD[*]}"
DSPARK=$own; dspark_pick "$T/q/Qwen3.5-4B.gguf" 2>/dev/null; r=$?
OUT=$(bash "$root/zero-launcher.sh" --dspark nope --check 2>&1); rc=$?
[[ "$a" == *"--dspark $drf"* ]] && [[ "$a" != *--mtp* ]] && [[ "$b" != *--dspark* ]] && [[ "$b" != *--mtp* ]] &&
  [[ "$c" == *"--dspark $own"* ]] && [[ "$e" != *"--dspark $drf"* ]] && [[ "$e" == *"--dspark /x/dspark-y.gguf"* ]] &&
  [[ "$d" == *--mtp* ]] && [[ "$d" != *--dspark* ]] && [ $r = 1 ] && [ $rc = 2 ] && [[ "$OUT" == *"--dspark: auto, off"* ]]
ok $? "--dspark in the command (auto: $a | off: $b | file: $c | after --: $e | other model: $d, file refused $r, bad value $rc)"
# (Spark-X2.6: a drafter file goes in as --dflash, off leaves --mtp out, auto is --mtp alone: the server finds it)
MTP=1; DSPARK=$own; dspark_pick "$T/q/Spark-X2.6-4B-Q4_K_M.gguf"; server_cmd /m.gguf "$MTP"; a="${CMD[*]}"
DSPARK=auto; dspark_pick "$T/q/Spark-X2.6-4B-Q4_K_M.gguf"; server_cmd /m.gguf "$MTP"; b="${CMD[*]}"
DSPARK=off; dspark_pick "$T/q/Spark-X2.6-4B-Q4_K_M.gguf"; server_cmd /m.gguf "$MTP"; c="${CMD[*]}"
[[ "$a" == *"--dflash $own"* ]] && [[ "$a" != *--dspark* ]] && [[ "$b" == *--mtp* ]] && [[ "$b" != *--dflash* ]] &&
  [[ "$c" != *--mtp* ]] && [[ "$c" != *--dflash* ]]
ok $? "Spark-X's drafter (file: $a | auto: $b | off: $c)"
# (the catalog's inkling by its key: the menu offers Off / DSpark; its drafter passed, left out with Off, no --mtp;
#  Qwen4 by its key: --mtp and no --dspark)
mk() { CMD=(); OUT=$( model_path() { printf '%s' "$MP"; }; run_server() { printf '%s' "${CMD[*]}"; }; best_auto() { :; }
  INSTALL_SERVICE=0; EXTRA=(); DSPARK=auto; MTP=0; SEL_DRAFT=$2; start_key "$1" 2>&1 ); }
MP=$ink; c=$(tui_draft_choices inkling); dd=$(tui_draft_default inkling)
mk inkling dspark; a=$OUT; mk inkling off; b=$OUT; mk inkling ""; d=$OUT; MP=$T/q/Qwen4.gguf; mk qwen4 mtp; e=$OUT
[ "$c" = "off dspark" ] && [ "$dd" = dspark ] && [[ "$a" == *"--dspark $drf"* ]] && [[ "$a" != *--mtp* ]] && [[ "$b" != *"--dspark $drf"* ]] &&
  [[ "$d" == *"--dspark $drf"* ]] && [[ "$e" == *--mtp* ]] && [[ "$e" != *"--dspark "* ]]
ok $? "catalog inkling and its drafter (choices $c, default $dd | dspark: $a | off: $b | none: $d | qwen4: $e)"
MTP=0; DSPARK=auto; DSPARK_FILE=""; unset HF_HUB_CACHE; rm -rf "$T"

echo "test_zero_launcher: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
