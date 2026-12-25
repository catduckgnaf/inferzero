#!/usr/bin/env bash
# The Linux launcher's --main-gpu N and --gpus a,b,c (#131 item 3): the cards chosen by hand become serverz's --gpus
# count and ARC_GPU_ORDER (the main card first), refused when wrong, and every older form unchanged. A stand-in lspci
# lists the cards; in a temporary folder, no GPU is opened, no network. Run by CI.
#   bash tests/test_launcher_gpus.sh
set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=../zero-launcher.sh
source "$root/zero-launcher.sh"
pass=0 fail=0
ok() { if [ "$1" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL: $2"; fi; }
T=$(mktemp -d); export ARC_DATA_DIR="$T"; unset ZE_AFFINITY_MASK

mkdir "$T/bin"  # (the launcher run as a program finds this lspci first: an iGPU and three Arc Pro B50 cards)
{
  echo '#!/bin/sh'
  echo 'echo "00:02.0 VGA compatible controller: Intel Corporation Arrow Lake [8086:7d51]"'
  for b in 03 04 05; do
    echo "echo \"$b:00.0 VGA compatible controller: Intel Corporation Battlemage G21 [Arc Pro B50] [8086:e212]\""
  done
} > "$T/bin/lspci"
chmod +x "$T/bin/lspci"
lspci() { "$T/bin/lspci"; }  # (the same, for the functions sourced above)
run() { MAIN_GPU="" GPU_LIST="" GPUS=0 GPU_ORDER=""; "$@"; }  # (the variables main() sets, before the pick)

# 1. gpu_total counts the Intel GPUs lspci shows; a mask makes it unknown (0: nothing checked)
[ "$(gpu_total)" = 4 ]; ok $? "four Intel GPUs counted"
[ "$(ZE_AFFINITY_MASK=0,1 gpu_total)" = 0 ]; ok $? "ZE_AFFINITY_MASK: not checked"

# 2. nothing given: nothing changes
run gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 0 ] && [ -z "$GPU_ORDER" ]; ok $? "no choice: untouched"
# 3. a list, any order: the count and the order as given
MAIN_GPU="" GPU_LIST=2,0,1 GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 2,0,1 ]; ok $? "--gpus 2,0,1: order $GPU_ORDER, count $GPUS"
# 4. --main-gpu goes first and leaves the list; not in the list: added first
MAIN_GPU=1 GPU_LIST=0,1,2 GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 1,0,2 ]; ok $? "--main-gpu 1 --gpus 0,1,2: order $GPU_ORDER"
MAIN_GPU=3 GPU_LIST=0,1 GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 3,0,1 ]; ok $? "--main-gpu 3 --gpus 0,1: main first"
# 5. --main-gpu alone: the card first, the count as before (0: one GPU); with a count: the rest in the driver's order
MAIN_GPU=2 GPU_LIST="" GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 0 ] && [ "$GPU_ORDER" = 2 ]; ok $? "--main-gpu 2: one GPU, card 2"
MAIN_GPU=2 GPU_LIST="" GPUS=3 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 2 ]; ok $? "--main-gpu 2 --gpus 3: count kept, main first"
# 6. refusals, each with its message and code 2
for case in "x||" "|0,0|" "9||" "|1,7|" "1|0,1,0|"; do
  IFS='|' read -r m l _ <<< "$case"
  MAIN_GPU=$m GPU_LIST=$l GPUS=0 GPU_ORDER=""; OUT=$(gpu_pick 2>&1); rc=$?
  [ $rc -eq 2 ] && [[ "$OUT" == zero-launcher:* ]]; ok $? "refused ($case): $OUT"
done
MAIN_GPU=1 GPU_LIST="" GPUS=0 GPU_ORDER=1,0; OUT=$(gpu_pick 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"--gpu-order"* ]]; ok $? "with --gpu-order: refused ($OUT)"

# 7. the server's command: --gpus and ARC_GPU_ORDER
OPTC=(); SW_PC=""; PORT=8090; HOST=""; EXTRA=(); SEL_DRAFT=off; SERVERZ=/bin/serverz
GPUS=3 GPU_ORDER=2,0,1; server_cmd /m.gguf 0; c=" ${CMD[*]} "; e=" ${OPT_ENV[*]} "
[[ "$c" == *" --gpus 3 "* ]] && [[ "$e" == *" ARC_GPU_ORDER=2,0,1 "* ]]; ok $? "the command: --gpus 3, order 2,0,1"
GPUS=3 GPU_ORDER=""; server_cmd /m.gguf 0; c=" ${CMD[*]} "; e=" ${OPT_ENV[*]} "
[[ "$c" == *" --gpus 3 "* ]] && [[ "$e" != *ARC_GPU_ORDER* ]]; ok $? "--gpus 3 alone: as before, no ARC_GPU_ORDER"
GPUS=0 GPU_ORDER=1; server_cmd /m.gguf 0; c=" ${CMD[*]} "; e=" ${OPT_ENV[*]} "
[[ "$c" != *--gpus* ]] && [[ "$e" == *" ARC_GPU_ORDER=1 "* ]]; ok $? "--main-gpu 1 alone: one GPU, card 1"

# 8. the launcher as a program, with the stand-in lspci first on PATH: the forms, the exit codes and the messages
L="$root/zero-launcher.sh"; P="$T/bin:$PATH"
PATH=$P bash "$L" --main-gpu 1 --gpus 0,2 --options > /dev/null 2>&1; ok $? "--main-gpu 1 --gpus 0,2 accepted"
PATH=$P bash "$L" --gpus 3 --options > /dev/null 2>&1; ok $? "--gpus 3 accepted as before"
PATH=$P bash "$L" --gpus 0,0 --options > /dev/null 2>&1; [ $? -eq 2 ]; ok $? "--gpus 0,0 refused (code 2)"
OUT=$(PATH=$P bash "$L" --gpus 0,7 --options 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"card 7 is not there"* ]] && [[ "$OUT" == *"number 4"* ]]
ok $? "card out of range: $OUT"
OUT=$(PATH=$P bash "$L" --gpus 1 --options 2>&1); [ $? -eq 0 ]; ok $? "--gpus 1 is still the count"
OUT=$(PATH=$P bash "$L" --gpus 1,x --options 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"--gpus: a number, or two cards"* ]]; ok $? "--gpus 1,x refused: $OUT"
OUT=$(PATH=$P bash "$L" --main-gpu --options 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"--main-gpu: a card's number"* ]]; ok $? "--main-gpu without a number refused: $OUT"
H=$(bash "$L" --help 2>&1)
[[ "$H" == *"--main-gpu N"* ]] && [[ "$H" == *"--gpus a,b,c"* ]]; ok $? "--help says both"

# 9. the list by name (scripts/launcher-gpus.sh), from saved serverz --list-gpus --json: 1, 2 and 4 GPUs, two of one
#    name, one too small, one whose PCIe speed is not known
card() {  # NUMBER DRIVER NAME PCI ID INTEGRATED TOTAL_GB FREE_GB GEN WIDTH
  printf '{"number":%s,"driver":%s,"name":"%s","pci":"%s","id":"%s","integrated":%s,' "$1" "$2" "$3" "$4" "$5" "$6"
  local free=null; [ "$8" = - ] || free=$(($8 * 1073741824))
  printf '"total_bytes":%s,"free_bytes":%s,' $(($7 * 1048576)) "$free"
  printf '"pcie_gen":%s,"pcie_width":%s,"pcie_max_gen":%s,"pcie_max_width":%s,' "$9" "${10}" "$9" "${10}"
  printf '"to_gpu_gbps":0,"from_gpu_gbps":0}'
}
IG=$(card 0 0 "Intel(R) Graphics" 0000:00:02.0 0x7d67 true 43000 30 0 0)
B1=$(card 1 0 "Intel(R) Arc(TM) Pro B60 Graphics" 0000:07:00.0 0xe211 false 24480 22 5 8)
B2=$(card 2 0 "Intel(R) Arc(TM) Pro B60 Graphics" 0000:03:00.0 0xe211 false 24480 21 4 4)
A3=$(card 3 1 "Intel(R) Arc(TM) A380 Graphics" 0000:0b:00.0 0x56a5 false 6000 - 0 0)
list() { local IFS=,; printf '{"gpus":[%s],"start":%s,"order_set":false}' "${*:2}" "$1"; }
gl_parse "$(list 0 "$IG")"; [ $? -ne 0 ]; ok $? "one GPU: no list"
gl_parse '{"gpus":[],"start":-1,"order_set":false,"error":"the graphics driver crashed"}'; [ $? -ne 0 ]
ok $? "no GPU: no list"
gl_parse "$(list 1 "$IG" "$B1")" && [ "$GL_N" = 2 ] && [ "${GL_LABEL[1]}" = "Arc Pro B60" ] &&
  [ "${GL_LINK[0]}" = "built in" ]
ok $? "two GPUs: ${GL_LABEL[*]}"
gl_parse "$(list 1 "$IG" "$B1" "$B2" "$A3")" && [ "$GL_N" = 4 ] && [ "${GL_LABEL[1]}" = "Arc Pro B60 (slot 2)" ] &&
  [ "${GL_LABEL[2]}" = "Arc Pro B60 (slot 1)" ] && [ "${GL_LABEL[3]}" = "Arc A380" ] &&
    [ "${GL_MEM[1]}" = "22 of 24 GB free" ] &&
  [ "${GL_MEM[3]}" = "6 GB" ] && [ "${GL_LINK[2]}" = "PCIe 4.0 x4" ] && [ "${GL_LINK[3]}" = "link not known" ]
ok $? "four GPUs: ${GL_LABEL[*]} / ${GL_MEM[*]} / ${GL_LINK[*]}"
gl_slow 2 && ! gl_slow 1 && ! gl_slow 3 && ! gl_slow 0; ok $? "slow link: PCIe 4.0 x4 only"
# ticks, the main card, the order
GL_SEL=(); gl_tick 1; gl_tick 3; gl_tick 2; [ "$(gl_order)" = 1,3,2 ]; ok $? "tick order: $(gl_order)"
gl_main 2; [ "$(gl_order)" = 2,1,3 ]; ok $? "main: $(gl_order)"
gl_tick 2; gl_tick 2; [ "$(gl_order)" = 1,3,2 ]; ok $? "unticked and ticked again: last ($(gl_order))"
# the split: tensor for alike cards, layer for the others, none where neither runs
GL_SPLIT=tensor; gl_reasons ""; gl_split; [ "$GL_USE" = layer ] && [ -n "$GL_WHY_T" ]; ok $? "unlike cards: $GL_USE"
[ "$(for i in 0xe20b 0xE212 0xe222 0xe223 0x56a0; do gl_die $i; printf '%s ' "$GL_DIE"; done)" = \
  "bmg-g21 bmg-g21 bmg-g31 bmg-g31 0x56a0 " ]; ok $? "chips a tensor split takes together"
gl_reasons "models other than DeepSeek"; gl_split; [ -z "$GL_USE" ]; ok $? "neither split: none"
GL_SEL=(1 2); gl_reasons ""; gl_split; [ "$GL_USE" = tensor ]; ok $? "alike cards: tensor"
GL_SPLIT=layer; gl_split; gl_choices; [ "$GL_USE" = layer ] && [ "$GL_ALL" = 1,2:layer ]; ok $? "layer chosen: $GL_ALL"
# what each ticked card holds, from the plan's line, the main card first
gl_choices; GL_HELD["|$GL_ALL"]="12884901888 1000"; GL_NOW=""
gl_held 1; a=$GL_TEXT; gl_held 2; [ "$a" = ", holds 12 GB" ] && [ -z "$GL_TEXT" ]; ok $? "a card's share:$a"
GL_HELD=()

# the cards of an order or a count
gl_from_order 2 3; [ "$(gl_order)" = 2,1,3 ]; ok $? "count 3 from card 2: $(gl_order)"
gl_from_order "" 1; [ "$(gl_order)" = 1 ]; ok $? "one card: the one a start uses"
# what a start gets, and nothing ticked
GL_SEL=(2 1); GL_SPLIT=layer; GPUS=0 GPU_ORDER=""; OPTC=(); gl_reasons ""; gl_apply
[ "$GPUS" = 2 ] && [ "$GPU_ORDER" = 2,1 ] && [ "${OPTC[split_layer]}" = on ]; ok $? "a start: $GPUS, $GPU_ORDER, layer"
GL_SEL=(0); gl_apply; [ "$GPUS" = 1 ] && [ "$GPU_ORDER" = 0 ] && [ -z "${OPTC[split_layer]+x}" ]
ok $? "one card: $GPU_ORDER"
GL_SEL=(); gl_apply; [ $? -ne 0 ] && [ "$GL_WHY" = "Choose a GPU" ]; ok $? "nothing ticked: refused"
! gl_ready; ok $? "nothing ticked: Enter does not start"
# the choice kept per model, by PCI address; a card that is gone; other models' lines stay
STATE_DIR=$T; model_path() { printf '%s/%s.gguf' "$T" "$1"; }; best_auto() { :; }
printf '/other/Model.gguf\t0000:07:00.0\ttensor\n' > "$(gl_file)"
GL_SEL=(2 1); GL_SPLIT=layer; gl_save 27b; GL_SEL=(0); GL_KEY=""; gl_load 27b
[ "$(gl_order)" = 2,1 ] && [ "$GL_SPLIT" = layer ] && [ -z "$GL_NOTE" ] && [ "$(wc -l < "$(gl_file)")" = 2 ]
ok $? "saved and read: $(gl_order) $GL_SPLIT"
gl_load 4b; [ "$(gl_order)" = 1 ]; ok $? "another model: the first-time card ($(gl_order))"
gl_parse "$(list 1 "$IG" "$B1")"; GL_KEY=""; gl_load 27b
[ "$(gl_order)" = 1 ] && [[ "$GL_NOTE" == 1*"no longer there" ]]; ok $? "a card gone: $GL_NOTE"
printf '%s/27b.gguf\t0000:99:00.0\ttensor\n' "$T" > "$(gl_file)"; GL_KEY=""; gl_load 27b; [ "$(gl_order)" = 1 ]
ok $? "every card gone: the first-time card"
# the command line's cards win over the saved ones, and are not kept
GL_FIXED=1; GL_SEL=(0); GL_KEY=""; gl_load 27b; [ "$(gl_order)" = 0 ]; ok $? "--gpu-order wins"; GL_FIXED=0
# 10. the plans, by a stand-in serverz that answers --plan-gpus
gl_parse "$(list 1 "$IG" "$B1" "$B2" "$A3")"; SERVERZ="$T/bin/serverz"
cat > "$SERVERZ" <<'EOS'
#!/bin/sh
echo "$@" >> "${0%/*}/asked"
printf '{"0":{"where":"gpu","ram_bytes":0,"ctx":8192,"chunk":512},'
printf '"1":{"where":"ram","ram_bytes":5368709120,"ctx":65536,"chunk":4096},'
printf '"3":{"where":"no","ram_bytes":0,"ctx":0,"chunk":0,"reason":"4.2 GB more than the card has"},'
printf '"2":{"where":"no","ram_bytes":0,"ctx":0,"chunk":0,"reason":"1 GB more than the card has free","busy":true},'
printf '"1,2":{"where":"gpu","ram_bytes":0,"ctx":131072,"chunk":4096}}\n'
EOS
chmod +x "$SERVERZ"; ROOT=$T; dspark_pick() { :; }
OPTC=(); GL_KEY=27b; GL_SEL=(1 2); GL_SPLIT=tensor; gl_reasons ""; GL_DUE=1
gl_tick_plan 27b off 1; wait "$GL_PID"; gl_tick_plan 27b off 1; q=$(cat "$T/bin/asked")
[[ "$q" == *"--plan-gpus 0;1;2;3;1,2"* ]] && [[ "$q" != *"--gpus "* ]]; ok $? "asked: $q"
gl_card_text 1 12 0; a=$GL_TEXT; gl_card_text 3 12 0; b=$GL_TEXT; gl_card_text 2 12 0; c=$GL_TEXT; gl_sum
[ "$a" = "5 GB in RAM, slower" ] && [ "$b" = "cannot run: 4.2 GB more than the card has" ] &&
  [ "$c" = "not now: 1 GB more than the card has free" ] &&
  [[ "$GL_ROW" == *"tensor split: all on the GPU" ]] && [ "$GL_CTX" = 131072 ]
ok $? "the lines: $a | $b | $c | $GL_ROW"
gl_tick 2; GL_DUE=1; gl_tick_plan 27b off 1; [ -z "$GL_PID" ]; ok $? "planned before: not asked again"
gl_tick 0; GL_DUE=1; gl_reasons ""; gl_tick_plan 27b off 1; wait "$GL_PID"; q=$(tail -n 1 "$T/bin/asked"); gl_stop
[[ "$q" == *"--plan-gpus 1,0:layer"* ]]; ok $? "a new choice alone is asked: ${q##*--plan-gpus }"
# 11. the menu with the list, at 60, 80 and 170 columns: every card named, no line too wide
cat_load; bad=0; TUI_KEYS=(); for e in "${CATALOG[@]}"; do TUI_KEYS+=("${e%%|*}"); done
GL_SEL=(1 2); GL_KEY=""; TUI_SEL=0; TUI_PANE=opts; TUI_NA_SET=1; TUI_SHOWNA=0; TUI_H=40
for TUI_ADV in 0 1; do for TUI_W in 60 80 170; do
  TUI_FOC=3; TUI_OFF=0; d=$(tui_draw | sed 's/\x1b\[[KHJ]//g')
  while IFS= read -r l; do [ ${#l} -le $TUI_W ] || { bad=1; echo "  ${#l} columns at $TUI_W: $l"; }; done <<< "$d"
  for e in "Arc Pro B60 (slot 1)" "Arc Pro B60 (slot 2)" "Arc A380"
  do [[ "$d" == *"$e"* ]] || { bad=1; echo "  no $e at $TUI_W"; }; done
  [ $TUI_W -lt 170 ] || [[ "$d" == *"PCIe 4.0 x4"* ]] || { bad=1; echo "  no PCIe speed at $TUI_W"; }
done; done
[ $bad = 0 ]; ok $? "the menu's list fits"
TUI_ADV=0; tui_state "${TUI_KEYS[0]}"; tui_items "${TUI_KEYS[0]}"
[[ "${TUI_ITEMS[*]}" == "ctx chunk g_0 g_1 g_2 g_3 "* ]]; ok $? "context and chunk above the cards: ${TUI_ITEMS[*]}"

rm -rf "$T"
echo "test_launcher_gpus: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
