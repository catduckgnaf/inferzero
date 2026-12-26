# The launcher's GPU list on Linux: the cards by name with their memory, PCIe speed and where the model would be; which
# ones are ticked, the main one, tensor or layer split, kept per model. Sourced by zero-launcher.sh; the Windows side is
# scripts/launcher-gpus.ps1, with the same rules, words and saved choices (gpu-choice.tsv). docs/launcher-design.md,
# "Choosing the GPUs from a list".
#
# The list is serverz --list-gpus --json; the lines are serverz --plan-gpus, run in the background with the arguments a
# start would use. With one GPU there is no list and nothing here changes a start.
GL_N=0; GL_START=-1; GL_FIXED=0; GL_SPLIT=tensor; GL_SEL=(); GL_KEY=""; GL_NOTE=""; GL_WHY=""
GL_NUM=(); GL_DRV=(); GL_PCI=(); GL_ID=(); GL_INT=(); GL_TOTAL=(); GL_FREE=(); GL_LINK=(); GL_SPEED=(); GL_LABEL=()
GL_MEM=()
declare -A GL_LINE=()  # ("<what a start would use>|<cards>" -> "where ram_bytes ctx chunk reason")
declare -A GL_HELD=()  # (the same -> the bytes each card holds, main first, with spaces)
GL_DUE=0; GL_PID=""; GL_FP=""; GL_ASKED=(); GL_OUT=""

gl_json() {  # OBJECT FIELD: a flat JSON object's value (serverz's own output: no nested objects, no escapes)
  local v
  [[ "$1" =~ \"$2\":(\"([^\"]*)\"|[^,\}]*) ]] || return 0
  v=${BASH_REMATCH[1]}
  if [ "${v:0:1}" = '"' ]; then v=${BASH_REMATCH[2]}; fi
  [ "$v" = null ] || printf '%s' "$v"
}
gl_gb() { printf '%s' $(( ($1 + 536870912) / 1073741824 )); }  # BYTES: whole GB
gl_size() {  # INDEX: a card's memory as it is sold (the driver keeps a part back: a 16 GB A770 gives 15.6 GiB)
  local m=$((GL_TOTAL[$1] / 1048576)) s
  if [ "${GL_INT[$1]}" = 0 ]; then
    for s in 4 6 8 10 12 16 20 24 32 48 64 96 128; do
      [ $m -le $((s * 1024)) ] && [ $((m * 100)) -ge $((s * 1024 * 87)) ] && { printf '%s' "$s"; return; }
    done
  fi
  gl_gb "${GL_TOTAL[$1]}"
}
gl_parse() {  # TEXT: serverz --list-gpus --json into the arrays; 1 with fewer than two GPUs
  local text=$1 o i j n same gen w sp
  GL_N=0; GL_NUM=(); GL_DRV=(); GL_PCI=(); GL_ID=(); GL_INT=(); GL_TOTAL=(); GL_FREE=(); GL_LINK=(); GL_SPEED=()
  GL_LABEL=(); GL_MEM=()
  [[ "$text" == *'"gpus":['* ]] || return 1
  GL_START=$(gl_json "${text##*]}" start)
  text=${text#*'"gpus":['}; text=${text%]*}
  while IFS= read -r o; do
    [ -n "$(gl_json "$o" pci)" ] || continue
    i=$GL_N
    GL_NUM[i]=$(gl_json "$o" number); GL_DRV[i]=$(gl_json "$o" driver); GL_PCI[i]=$(gl_json "$o" pci)
    GL_ID[i]=$(gl_json "$o" id); GL_INT[i]=$([ "$(gl_json "$o" integrated)" = true ] && printf 1 || printf 0)
    GL_TOTAL[i]=$(gl_json "$o" total_bytes); GL_FREE[i]=$(gl_json "$o" free_bytes); GL_FREE[i]=${GL_FREE[i]:-0}
    gen=$(gl_json "$o" pcie_gen); sp=$(gl_json "$o" pcie_max_gen)  # (a card at rest may lower its link)
    [ "${sp:-0}" -le "${gen:-0}" ] || gen=$sp
    w=$(gl_json "$o" pcie_width); GL_LINK[i]=""; GL_SPEED[i]=0
    if [ "${GL_INT[i]}" = 1 ]; then GL_LINK[i]="built in"
    elif [ "${gen:-0}" -gt 0 ] && [ "${w:-0}" -gt 0 ]; then
      GL_LINK[i]="PCIe $gen.0 x$w"
      GL_SPEED[i]=$((985 * w * (1 << gen) / 8))  # (MB/s a direction)
    fi
    sp=$(gl_json "$o" to_gpu_gbps); sp=${sp%%.*}
    if [ "${sp:-0}" -gt 0 ] && [ "${GL_INT[i]}" = 0 ]; then  # (measured by an earlier start)
      GL_SPEED[i]=$((sp * 1000)); [ -n "${GL_LINK[i]}" ] || GL_LINK[i]="PCIe $sp GB/s"
    fi
    [ -n "${GL_LINK[i]}" ] || GL_LINK[i]="link not known"
    o=$(gl_json "$o" name); o=${o//(R)/}; o=${o//(TM)/}; o=${o#Intel }
    [[ "$o" != *[0-9]" Graphics" ]] || o=${o% Graphics}
    GL_LABEL[i]=$o; GL_N=$((i + 1))
  done < <(printf '%s\n' "$text" | sed 's/},{/}\n{/g')
  # (cards of one name: "slot 1", "slot 2" in the order of their PCI addresses)
  local base=("${GL_LABEL[@]}")
  for ((i = 0; i < GL_N; i++)); do
    n=1; same=0
    for ((j = 0; j < GL_N; j++)); do
      [ "$j" -ne "$i" ] && [ "${base[j]}" = "${base[i]}" ] || continue
      same=1; [[ "${GL_PCI[j]}" < "${GL_PCI[i]}" ]] && n=$((n + 1))
    done
    [ $same = 0 ] || GL_LABEL[i]="${base[i]} (slot $n)"
    GL_MEM[i]=$(gl_free "$i")
  done
  [ "$GL_N" -ge 2 ]
}
gl_list() {  # asks serverz; GL_N 0 where there is no list to show
  GL_N=0
  [ -x "$SERVERZ" ] || return 1
  local t; t=$(cd "$ROOT" && timeout 25 "$SERVERZ" --list-gpus --json 2>/dev/null | tr -d '\n')
  gl_parse "$t" || { GL_N=0; return 1; }
}
gl_free() {  # INDEX: "22 of 24 GB free", or the size where the driver does not say
  local t; t=$(gl_size "$1")
  if [ "${GL_FREE[$1]}" -gt 0 ]; then 
    printf '%s of %s GB free' $(((GL_FREE[$1] / 1048576 * t * 20 / (GL_TOTAL[$1] / 1048576) + 1) / 20)) "$t"  # (+ 0.05)
  else printf '%s GB' "$t"; fi
}
gl_pos() {  # INDEX: its place among the ticked cards from 1 (1: the main one), 0 when not ticked; in GL_AT
  local p; GL_AT=0
  for p in "${!GL_SEL[@]}"; do [ "${GL_SEL[$p]}" = "$1" ] && { GL_AT=$((p + 1)); return; }; done
  return 0
}
gl_word() { case "$1" in 1) GL_WORD=main;; 2) GL_WORD=2nd;; 3) GL_WORD=3rd;; *) GL_WORD="$1th";; esac; }  # (in GL_WORD)
gl_order() { local i o=""; for i in "${GL_SEL[@]}"; do o+="${o:+,}${GL_NUM[$i]}"; done; printf '%s' "$o"; }
gl_tick() {  # INDEX: ticked (last in the order) or unticked
  local i n=() had=0
  for i in "${GL_SEL[@]}"; do if [ "$i" = "$1" ]; then had=1; else n+=("$i"); fi; done
  [ $had = 1 ] || n+=("$1")
  GL_SEL=("${n[@]}")
}
gl_main() {  # INDEX: a ticked card made the main one, the others in their order
  local i n=("$1")
  gl_pos "$1"; [ "$GL_AT" -gt 0 ] || return 1
  for i in "${GL_SEL[@]}"; do [ "$i" = "$1" ] || n+=("$i"); done
  GL_SEL=("${n[@]}")
}
# ID: GL_DIE, the chip a tensor split needs alike (zero/gemm/kind.h same_tp_die): the B580, B570, B60 and B50 are one,
# the B65 and B70 another; every other card its own device ID
gl_die() {
  case "$1" in 0x[eE]2[01]?) GL_DIE=bmg-g21;; 0x[eE]22?) GL_DIE=bmg-g31;; *) GL_DIE=$1;; esac
}
# LAYER_WHY: GL_WHY_T / GL_WHY_L, why the ticked cards cannot run a tensor / a layer split ("": they can)
gl_reasons() {
  local i f=${GL_SEL[0]:-0} first
  gl_die "${GL_ID[$f]}"; first=$GL_DIE
  GL_WHY_T=""; GL_WHY_L=${1:-}
  for i in "${GL_SEL[@]}"; do
    gl_die "${GL_ID[$i]}"
    [ "${GL_DRV[$i]}/$GL_DIE" = "${GL_DRV[$f]}/$first" ] || GL_WHY_T="needs cards with the same chip"
  done
}
gl_split() {  # GL_USE: the split a start uses: the chosen one, else the other where that one cannot run, else none
  GL_USE=""
  [ ${#GL_SEL[@]} -ge 2 ] || return 0
  if [ "$GL_SPLIT" = layer ]; then
    if [ -z "$GL_WHY_L" ]; then GL_USE=layer; elif [ -z "$GL_WHY_T" ]; then GL_USE=tensor; fi
  elif [ -z "$GL_WHY_T" ]; then GL_USE=tensor
  elif [ -z "$GL_WHY_L" ]; then GL_USE=layer; fi
  return 0
}
gl_from_order() {  # ORDER COUNT: the cards of --gpu-order / --gpus N: the named ones, then the driver's order
  local n i r want=${2:-0} nums=()
  GL_SEL=()
  IFS=, read -r -a nums <<< "${1:-}"
  [ "$want" -ge ${#nums[@]} ] || want=${#nums[@]}
  [ "$want" -ge 1 ] || want=1
  # (no order: the card a one-GPU start uses first)
  [ ${#nums[@]} -gt 0 ] || nums=("$GL_START")
  for n in "${nums[@]}"; do
    for ((i = 0; i < GL_N; i++)); do
      if [ "${GL_NUM[i]}" = "$n" ]; then gl_pos "$i"; [ "$GL_AT" -gt 0 ] || GL_SEL+=("$i"); fi
    done
  done
  [ ${#GL_SEL[@]} -gt 0 ] || GL_SEL=(0)
  # (a count above the cards named: those of the main card's model first, as the engine takes them, an iGPU last)
  for r in 0 1 2; do
    for ((i = 0; i < GL_N && ${#GL_SEL[@]} < want; i++)); do
      if [ "${GL_ID[i]}" = "${GL_ID[${GL_SEL[0]}]}" ]; then n=0; elif [ "${GL_INT[i]}" = 0 ]; then n=1; else n=2; fi
      gl_pos "$i"; [ "$n" -ne $r ] || [ "$GL_AT" -gt 0 ] || GL_SEL+=("$i")
    done
  done
}
gl_file() { printf '%s' "$STATE_DIR/gpu-choice.tsv"; }  # (path<TAB>addresses, main first<TAB>tensor or layer)
gl_load() {  # KEY: the cards used last for this model, else the ones a start uses today
  local key=$1 p c s f i a gone=0
  [ "$GL_N" -ge 2 ] && [ "$GL_KEY" != "$key" ] || return 0
  GL_KEY=$key; GL_NOTE=""; GL_DUE=1
  [ "$GL_FIXED" = 1 ] && return 0  # (--gpus a,b / --gpu-order on the command line win over a saved choice)
  GL_SEL=(); GL_SPLIT=$([ "${OPTC[split_layer]:-}" = on ] && printf layer || printf tensor)
  f=$(gl_file); p=$(model_path "$key" 2>/dev/null || printf '%s' "$key")
  if [ -f "$f" ]; then
    c=$(P=${p,,} awk -F'\t' 'tolower($1) == ENVIRON["P"] { print $2 " " $3 }' "$f" | tail -n 1)
    s=${c#* }; IFS=, read -r -a a <<< "${c%% *}"
    for c in "${a[@]}"; do
      gone=$((gone + 1))
      for ((i = 0; i < GL_N; i++)); do [ "${GL_PCI[i]}" = "$c" ] && { GL_SEL+=("$i"); gone=$((gone - 1)); break; }; done
    done
    [ ${#GL_SEL[@]} -eq 0 ] || case "$s" in tensor|layer) GL_SPLIT=$s;; esac
    [ $gone -eq 0 ] || GL_NOTE="$gone of the cards used last for this model no longer there"
  fi
  if [ ${#GL_SEL[@]} -eq 0 ]; then
    # (the best measured setting's count for this PC, best_auto; else one card)
    gl_from_order "" "$(GPUS=0; best_auto "$key" >/dev/null 2>&1; printf '%s' "$GPUS")"
  fi
}
gl_save() {  # KEY: the ticked cards kept for its model file
  local f t p i a=""
  [ "$GL_N" -ge 2 ] && [ ${#GL_SEL[@]} -gt 0 ] && [ "$GL_FIXED" != 1 ] || return 0
  f=$(gl_file); p=$(model_path "$1" 2>/dev/null || printf '%s' "$1")
  for i in "${GL_SEL[@]}"; do a+="${a:+,}${GL_PCI[$i]}"; done
  mkdir -p "$STATE_DIR" 2>/dev/null && t=$(mktemp "$STATE_DIR/.gpu-choice-XXXXXX") || return 1
  { [ -f "$f" ] && P=${p,,} awk -F'\t' 'NF && tolower($1) != ENVIRON["P"]' "$f"
    printf '%s\t%s\t%s\n' "$p" "$a" "$GL_SPLIT"; } | LC_ALL=C sort > "$t" && mv -f "$t" "$f" ||
      { rm -f "$t"; return 1; }
}
gl_apply() {  # the ticked cards as the start's --gpus, ARC_GPU_ORDER and split; 1 where nothing can start
  [ "$GL_N" -ge 2 ] || return 0
  [ ${#GL_SEL[@]} -gt 0 ] || { GL_WHY="Choose a GPU"; return 1; }
  gl_split
  [ ${#GL_SEL[@]} -lt 2 ] || [ -n "$GL_USE" ] || { GL_WHY="These cards cannot share this model"; return 1; }
  GPUS=${#GL_SEL[@]}; GPU_ORDER=$(gl_order)
  if [ "$GL_USE" = layer ]; then OPTC[split_layer]=on; else unset 'OPTC[split_layer]'; fi
}

gl_ready() {  # 0 where Enter can start; else GL_WHY
  [ "$GL_N" -ge 2 ] || return 0
  [ ${#GL_SEL[@]} -gt 0 ] || { GL_WHY="Choose a GPU: Space ticks one"; return 1; }
  gl_split; [ ${#GL_SEL[@]} -lt 2 ] || [ -n "$GL_USE" ] || { GL_WHY="These cards cannot share this model"; return 1; }
}
gl_ask() {  # KEY: the plain prompt's one question, the cards by number; Enter takes the ones used last
  local i s w a
  GL_RAM=$(ram_gb); gl_load "$1"
  SW_WORDS=$(m_words "$1"); SW_GPUS=2; SW_DRAFTING=1
  w=$SW_PC; [[ " $SW_PC " == *" multi-gpu "* ]] || SW_PC+=" multi-gpu"
  if [ -n "${CT_title[split_layer]+x}" ]; then sw_reason_v split_layer; else SW_WHY=""; fi
  SW_PC=$w; w=$SW_WHY
  say ""; say "GPUs:"
  for ((i = 0; i < GL_N; i++)); do
    gl_estimate "$i" "$(m_field "$1" 3)" "$(sw_has "$SW_WORDS" moe && printf 1 || printf 0)"
    say "  ${GL_NUM[i]}  ${GL_LABEL[i]}, ${GL_MEM[i]}, ${GL_LINK[i]}${GL_TEXT:+, ${GL_TEXT%%:*}}"
  done
  [ -z "$GL_NOTE" ] || say "  ($GL_NOTE)"
  gl_reasons "$w"; gl_split; a=$(gl_order)
  say "Which ones? One number, or several for a split, the main card first (1,0 for a tensor split, 1,0 layer)."
  read -r -p "GPUs [$a${GL_USE:+ $GL_USE}]: " s || return 130
  if [ -n "$s" ]; then
    [[ "$s" =~ ^[[:space:]]*([0-9]+(,[0-9]+)*)([[:space:]]+(tensor|layer))?[[:space:]]*$ ]] ||
      { say "no such choice: \"$s\""; return 2; }
    a=${BASH_REMATCH[1]}; GL_SPLIT=${BASH_REMATCH[4]:-tensor}
    gl_from_order "$a" 0
    [ "$(gl_order)" = "$a" ] || { say "no such GPUs: $a (each number once, from the list)"; return 2; }
    gl_reasons "$w"
  fi
  gl_apply || { say "$GL_WHY."; return 2; }
  gl_save "$1"
}

# ---- where the model would be: serverz --plan-gpus in the background
gl_where() {  # LINE ("where ram ctx chunk reason"): in words, in GL_TEXT; GL_CTX / GL_CHUNK of the plan
  local w r reason gb
  read -r w r GL_CTX GL_CHUNK reason <<< "$1"
  case "$w" in
    gpu) GL_TEXT="all on the GPU";;
    ram) gb=$(gl_gb "$r"); [ "$gb" -ge 1 ] || gb=1; GL_TEXT="$gb GB in RAM, slower";;
    ssd) GL_TEXT="part on SSD, much slower";;
    no) GL_TEXT="cannot run${reason:+: $reason}";;
    busy) GL_TEXT="not now${reason:+: $reason}";;  # ("no" for memory another program uses now only)
    *) GL_TEXT="";;
  esac
}
gl_estimate() {  # INDEX GB MOE: before the plan is there, the free memory against the model's size; in GL_TEXT
  local free=${GL_FREE[$1]} need over
  [ "$free" -gt 0 ] || free=${GL_TOTAL[$1]}
  free=$((free - 1610612736)); need=$(awk -v g="${2:-0}" 'BEGIN { printf "%d", g * 1e9 }')  # (its buffers and context)
  [ "$need" -gt 0 ] || { GL_TEXT=""; return; }
  if [ "$need" -le "$free" ]; then GL_TEXT="should fit on the GPU"; return; fi
  over=$(gl_gb $((need - free))); [ "$over" -ge 1 ] || over=1
  if [ "${GL_INT[$1]}" = 0 ] && [ "$over" -le $((${GL_RAM:-0} - 4)) ]; then GL_TEXT="about $over GB in RAM, slower"
  elif [ "$3" = 1 ]; then GL_TEXT="part on SSD, much slower"
  else GL_TEXT="cannot run: too little memory"; fi
}
gl_choices() {  # GL_ALL: the ticked cards as --plan-gpus writes them ("": nothing to plan together)
  GL_ALL=""
  [ ${#GL_SEL[@]} -gt 0 ] || return 0
  gl_split
  if [ ${#GL_SEL[@]} -ge 2 ]; then [ -n "$GL_USE" ] || return 0; fi
  GL_ALL=$(gl_order); [ "$GL_USE" != layer ] || GL_ALL+=":layer"
}
gl_cmd() {  # KEY DRAFT IMG: the environment and command of a start on one GPU, one word a line (a subshell's)
  local path
  path=$(model_path "$1") || return 1
  MTP=0; SEL_DRAFT=$2; SEL_IMG=$3; GPUS=0
  [ -n "${MODE:-}" ] || MODE=${TUI_MODE[$1]:-}
  best_auto "$1" > /dev/null
  [ "$SEL_DRAFT" != off ] || DSPARK=off
  dspark_pick "$path" > /dev/null || return 1
  SW_WORDS=$(m_words "$1"); SW_GPUS=1; [ "$SEL_DRAFT" = off ] && SW_DRAFTING=0 || SW_DRAFTING=1
  GPUS=0; GPU_ORDER=""; unset 'OPTC[split_layer]'; SW_SKIP=1
  server_cmd "$path" "$(m_field "$1" 6)" > /dev/null
  printf '%s\n' "${OPT_ENV[@]}" "${CMD[@]}" | grep .
}
gl_tick_plan() {  # KEY DRAFT IMG, from the menu's idle second: 0 where the screen changed
  local ch=1 o o2 f t fp i want=() cmd=()
  [ "$GL_N" -ge 2 ] || return 1
  if [ -n "$GL_PID" ]; then
    kill -0 "$GL_PID" 2>/dev/null && return 1
    wait "$GL_PID" 2>/dev/null
    GL_PID=""; o=$(cat "$GL_OUT" 2>/dev/null); rm -f "$GL_OUT"; ch=0
    for t in "${GL_ASKED[@]}"; do  # (no line for a choice: asked once; the estimate stays)
      i=${o#*"\"$t\":{"}
      if [ "$i" = "$o" ]; then GL_LINE["$GL_FP|$t"]=""; continue; fi
      i="{${i%%\}*}}"
      o2=""; for f in where ram_bytes ctx chunk reason; do o2+="${o2:+ }$(gl_json "$i" $f)"; done
      [[ "$i" != *'"busy":true'* ]] || o2="busy ${o2#* }"
      GL_LINE["$GL_FP|$t"]=$o2
      if [[ "$i" =~ \"cards\":\[([0-9,]*)\] ]]; then GL_HELD["$GL_FP|$t"]=${BASH_REMATCH[1]//,/ }; fi
    done
    GL_DUE=1
  fi
  [ "$GL_DUE" = 1 ] || return $ch
  GL_DUE=0
  mapfile -t cmd < <(gl_cmd "$1" "$2" "$3" 2>/dev/null)
  if [ ${#cmd[@]} -eq 0 ]; then GL_NOW=""; return 0; fi  # (not downloaded: the estimate)
  fp=$(printf '%s ' "${cmd[@]}"); GL_NOW=$fp
  gl_choices
  for ((i = 0; i < GL_N; i++)); do want+=("${GL_NUM[i]}"); done
  [ -z "$GL_ALL" ] || [ ${#GL_SEL[@]} -lt 2 ] || want+=("$GL_ALL")
  GL_ASKED=(); for t in "${want[@]}"; do [ -n "${GL_LINE["$fp|$t"]+x}" ] || GL_ASKED+=("$t"); done
  [ ${#GL_ASKED[@]} -gt 0 ] || return 0
  GL_FP=$fp; GL_OUT=$(mktemp "${TMPDIR:-/tmp}/inferzero-plan-XXXXXX") || return 0
  t=$(IFS=';'; printf '%s' "${GL_ASKED[*]}")
  (cd "$ROOT" && exec timeout 60 env "${cmd[@]}" --plan-gpus "$t" ${GL_CARDS:+--gpu-list "$GL_CARDS"}) \
    > "$GL_OUT" 2>/dev/null < /dev/null &
  GL_PID=$!
  return 0
}
gl_stop() { [ -z "$GL_PID" ] || { kill "$GL_PID" 2>/dev/null; wait "$GL_PID" 2>/dev/null; GL_PID=""; rm -f "$GL_OUT"; }
  return 0; }

# ---- the menu's lines
gl_card_text() {  # INDEX GB MOE: GL_TEXT, where the model would be on this card alone (the plan's, else the estimate)
  local l=${GL_LINE["${GL_NOW:-}|${GL_NUM[$1]}"]:-}
  GL_CTX=""; GL_CHUNK=""
  if [ -n "$l" ]; then gl_where "$l"; else gl_estimate "$1" "$2" "$3"; fi
}
gl_row() {  # INDEX WIDTH GB MOE: the card's line in GL_ROW; short of room the link goes first, then the memory
  local i=$1 w=$2 many=0 lab st="" fr ln n=0 j on=' '
  [ ${#GL_SEL[@]} -lt 2 ] || many=1
  gl_pos "$i"; local at=$GL_AT
  [ "$at" -eq 0 ] || on=x
  if [ $many = 1 ] && [ "$at" -gt 0 ]; then
    gl_word "$at"; st=$GL_WORD; gl_held "$at"; st+=$GL_TEXT
    [ "$GL_USE" = tensor ] && gl_slow "$i" && st+=", slow link"
  else gl_card_text "$i" "$3" "$4"; st=${GL_TEXT%%:*}; fi
  for ((j = 0; j < GL_N; j++)); do [ ${#GL_LABEL[j]} -gt $n ] && n=${#GL_LABEL[j]}; done
  printf -v lab '%-*s' "$n" "${GL_LABEL[$i]}"; fr=${GL_MEM[$i]}; printf -v ln '%-12s' "${GL_LINK[$i]}"
  GL_ROW="[$on] $lab  $fr  $ln  $st"
  [ ${#GL_ROW} -le "$w" ] || GL_ROW="[$on] $lab  $fr  $st"
  [ ${#GL_ROW} -le "$w" ] || GL_ROW="[$on] $lab  $st"
}
gl_held() {  # PLACE (1: the main card): what the ticked cards' plan puts on this one, in GL_TEXT
  local b; GL_TEXT=""; gl_choices
  read -r -a b <<< "${GL_HELD["${GL_NOW:-}|$GL_ALL"]:-}"
  [ "${b[$1 - 1]:-0}" -lt 536870912 ] || GL_TEXT=", holds $(gl_gb "${b[$1 - 1]}") GB"
}
gl_slow() {  # INDEX: a link a tensor split's sums wait for (below PCIe 4.0 x8's 15.8 GB/s)
  [ "${GL_INT[$1]}" = 0 ] && [ "${GL_SPEED[$1]}" -gt 0 ] && [ "${GL_SPEED[$1]}" -lt 12000 ]
}
gl_split_line() {  # GL_ROW: the Split item
  gl_split
  case "$GL_USE" in
    tensor) GL_ROW="Split  (Tensor) Layer";;
    layer) GL_ROW="Split  Tensor (Layer)";;
    *) GL_ROW="Split  none for these cards";;
  esac
  if [ -n "$GL_WHY_T" ]; then GL_ROW+="  Tensor: $GL_WHY_T"; elif [ -n "$GL_WHY_L" ]; then GL_ROW+="  Layer: $GL_WHY_L"
  fi
}
gl_sum() {  # GL_ROW: the ticked cards together
  local i t=""
  if [ ${#GL_SEL[@]} -eq 0 ]; then GL_ROW="Choose a GPU"; return; fi
  gl_choices
  for i in "${GL_SEL[@]}"; do t+="${t:+ + }${GL_LABEL[$i]}"; done
  GL_ROW="Runs on: $t"
  if [ ${#GL_SEL[@]} -ge 2 ]; then
    if [ -n "$GL_USE" ]; then GL_ROW+=", $GL_USE split"; else GL_ROW+=": these cannot share this model"; fi
  fi
  i=${GL_LINE["${GL_NOW:-}|$GL_ALL"]:-}
  GL_CTX=""; [ -z "$i" ] || { gl_where "$i"; GL_ROW+=": $GL_TEXT"; case "${i%% *}" in no|busy) GL_CTX="";; esac; }
}
