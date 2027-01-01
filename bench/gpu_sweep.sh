#!/usr/bin/env bash
# gpu_sweep: every kernel and tile setting a user can change, measured on one GPU with a real model, for any Intel GPU
# (Arc iGPUs, A-series, B-series, Data Center GPU Max). bench/gpu_sweep.ps1 is the same for Windows; the two must stay
# the same (change both together). Paste the whole output into the GitHub issue.
#   bash bench/gpu_sweep.sh --model <Qwen3.8 27B or another dense gguf> [--moe-model <35B-A3B or Flash Next gguf>]
#        [--dflash <DFlash2 drafter folder>] [--device N] [--quick] [--phases GPXDTKM] [--contexts 512,4096,32768,max]
#        [--xw-args "..."] [--fresh] [--attn-contexts 4096,16384,32768] [--attn-plans "plan;plan;..."] [--attn-abba]
#        [--attn-all] [--attn-kit] [--attn-dec] [--moe-dec] [--grf [--grf-models a.gguf,b.gguf]] [--wait-s 600]
# --grf (alone: the phases below not run): the register-file sweep (ARC_GRF, zero/clrt.h). Per model (--model,
#   --moe-model, --grf-models; Qwen4 / Flash Next in both modes, the precise default and ARC_FN_PRECISE=0) the logits at
#   ARC_GRF=all=128 and all=256 against the defaults (a short prompt, --n 8), then at pp4096, pp16384 (--quick: not run)
#   and generation (--bench-pp 512 --n 64) the defaults, all=128, all=256, all=256, all=128, the defaults, each with
#   --prof / --prof-gen. A table per phase: each kernel's ms at the three, and which of 128 / 256 wins it (both its runs
#   faster than both of the other's, by 2 % or more). The winners make a per-kernel ARC_GRF list (by the kernels' build
#   names, runz's grf-names lines; a kernel two phases want differently left out), then the defaults against that
#   list, A B B A, at each phase. 256 is the aim and 128 the bar to beat (docs/kernel-limits.md). Every run's output
#   also goes to grf-sweep-<GPU kind>-<date>.txt in the current folder: attach that file to your GPU's issue.
# It covers the prompt GEMM on DP4a and XMX (W8, H8, f16), the XMX tiles, the GEMVs, attention, DeltaNet, MoE and
# drafting; bench/f33_sweep.ps1 does the chunked DeltaNet's and XMX attention's KL / emulation checks.
# Phases (GPXDTKM by default, in this order; --phases picks some; A only when asked: --phases A, or GPAXDTKM):
#   G  generation (--bench-pp 128 --n 128, tg128): each setting alone from the defaults, every value from the smallest
#      to the largest;
#   P  the prompt (--bench-pp 4096): the same for the prompt's settings;
#   D  drafting on a coding question (256 tokens): plain, the model's MTP block with 2-7 drafts, a DFlash2 drafter
#      (--dflash), each one's text checked against plain (drafts are verified: it must be the same);
#   M  the MoE model's settings (with --moe-model), generation and prompt;
#   A  the attention at depth (the Qwen models; --model, then --moe-model; Qwen4 / Flash Next in both modes, the
#      precise default and ARC_FN_PRECISE=0): each candidate ARC_ATTN_PLAN (zero/gemm/attn_plan.h) against the
#      defaults at each --attn-contexts prompt (default 4096,16384,32768; --quick 4096,16384): one runz --bench-pp N
#      --n 256 --prof run (ARC_BENCH_RUNS=2: the first prompt pass timed, the second profiled for the attention
#      kernels' ms, then 256 tokens generated at that depth, tg256), and the logits' hash: the same ids as --bench-pp
#      through --tokens-file, --n 8 --dump-logits (the prompt's last position and 8 tokens at that depth, where the
#      decode split's keys act). The candidates come from the model's own plan (ARC_GEMM_PLAN=1's attention lines: its
#      route, q heads a kv head, values): attn_q8's hs / tpw and attn_ps on DP4a GPUs, attn_fx's nt / nh / pf / pfd /
#      grf / qre and the q8 / q8x routes on 16-lane XMX, attn_fa's gq in the precise mode, the decode split's keys
#      everywhere; --attn-all the whole grid, --attn-plans "a;b;c" a list of your own (the plans separated by ";",
#      each passed whole through the environment). "same" logits: the candidate may win on speed alone; "differs": it
#      needs a KL check before it can become a default (attn_fx against attn_q8 changes the numbers by design).
#      --attn-abba: each candidate as defaults, it, it, defaults (for noisy GPUs such as iGPUs). It prints the
#      expected time once the defaults are measured; ~30-60 minutes a model at the default contexts on a B-series
#      card, hours on an iGPU at 32K;
#      --attn-kit (with --phases A; the other phases not run): a short list per GPU kind instead (the kind from runz's
#      start line, its PCI id): B-series, Lunar Lake and Panther Lake attn_fx's pfd 2 / 3, qre=1, grf=128, pf=0,
#      nt=32,nh=1, nt=8,nh=4 (8 q heads a kv head) and q8x; Alchemist attn_q8's hs, tpw=8 and two attn_ps forms; Max
#      attn_fx's grf=256, pfd 2 / 3, qre=1, nt=32,nh=1; Qwen4's precise mode attn_fa's gq, its fast mode hs / tpw;
#      Meteor Lake and the 140T none. Each candidate's logits once at 4K, then 16K A B B A (the prompt, --n 16
#      --prof); 32K A B B A only for those whose both 16K pairs beat the drift. Per model the attention kernels' share
#      of the prompt at 16K / 32K, and ARC_GDN_CONV_EPI=1 / ARC_GDN_NORM_EPI=1 A B B A (tg128 after a 4K prompt) per DeltaNet model. A
#      context that does not fit (runz --must-fit) is skipped with a line. --model alone: only the dense part;
#      --moe-model alone: only the MoE part. It prints the expected time once the models are probed;
#      the kit's decode part, on Qwen4 / Flash Next's precise mode (attn_fa, one token a step): its work-group's z size
#      (fz 1-16) and, where the build has them, fcomb / fgate (the decode split's combine and the gate inside the
#      attention, as plan keys), each against the defaults: tg128 after a 512 and a 4K prompt, A B B A, with --prof-gen
#      (attention + attn_combine + attn_gate_quant's ms); 32K for those whose both 4K pairs beat the drift (--quick:
#      none); each candidate's plan line (T 1 -> attn_fa) and its 4K logits. --attn-dec (with --phases A): that part
#      alone, --moe-model's precise mode only;
#      --moe-dec (with --phases A; alone or with --attn-dec): the MoE layer's one-token part (docs/plan-b60-generation.md
#      step 2): the plan keys of ARC_MOE_PLAN (qin: the down kernel quantizing h itself, no moe_quant launch), each
#      flipped from the kind's default, on --moe-model in both modes where it has two: tg128 after a 512 and a 4K prompt
#      (--quick: 512 only), A B B A, with --prof-gen and ARC_LAUNCH_STATS=1 (the MoE kernels' ms, the launches a token);
#      each candidate's plan line (MoE plan: ...) and its 4K logits;
#   then for G / P / M:
#      H  the winners' logits against the defaults (a short prompt, --dump-logits, sha256): "same", or "differs: needs
#         a KL check" (such a value can't be a default without one). Every logits run with ARC_XCPU=0 but ARC_XCPU's
#         own: with the CPU taking the cache's misses, the logits follow the cache's state;
#      C  the best combination: only each setting's best value (a setting with two winning values keeps the faster),
#         added one at a time from the largest gain down, each kept only when the run gets faster still; then the
#         defaults against the combination at tg128 and each context's prompt;
#   X  8-lane XMX GPUs (A-series, the Arc 140T): bin/xw_peak --all, every form of the prompt GEMM (~600 tiles, work-
#      groups, local memory stages, prefetches; each timed after an untimed launch, its spill beside the time, the best
#      checked bit for bit), then its best 3 per chunk size as the engine's switches in the model at each context,
#      each one's logits against the defaults;
#   T  the XMX tile per GEMM kind (the prompt's --prof per gemm_* kernel for each tile setting, two rounds in alternating
#      order): which tile each of the model's GEMMs wants (down: few columns, a long K; up / gate: many columns);
#   K  where the time goes: --prof (the prompt) and --prof-gen (generation) by kernel, the defaults against the best
#      combination, the largest kernels first, with each kernel's change.
# A value wins when it is 2 % faster than the defaults, and the defaults are measured again after each sweep (a drift
# of a few % means a small win needs an alternated A/B before it counts). Prompt chunks stay at most 4096 tokens.
# [--device N]: which GPU (ZE_AFFINITY_MASK; with a flat hierarchy every stack of a Max 1550 is one GPU).
# --contexts: the prompt lengths of C and X, short to max (default 512,4096,32768,max; --quick: 512,4096); "max" is the
# longest of 262144 / 131072 / 65536 that runs. Prompts over 4K run once (ARC_BENCH_RUNS=1). --xw-args "...": more
# xw_peak --all options for X (bin/xw_peak --help: --family slm, --tm 32, --limit 40 for a quick look, --top 20).
# An interrupted sweep goes on where it stopped when run again with the same model, device and build: each finished
# run is saved in ~/.inferzero/gpu-sweep (removed when the sweep ends). --fresh: start again.
# Needs bash 4.4+, coreutils (sha256sum, sha1sum), awk, grep; runs bin/runz. Expect ~1.5-2.5 hours for the 27B (--quick:
# ~45 min), X 1-2 hours more with the long contexts.
# --wait-s S: a GPU wait (ARC_GPU_WAIT_S) longer than S seconds, plus the run's prompt at 20 tok/s, ends that runz run
# as a hang, with the marker naming its last kernel (default 600; 0: no limit; an ARC_GPU_WAIT_S set before is kept).
# Without it a hung kernel waited 34 minutes until the GPU was lost (#125, an A770 at ARC_GRF=all=128, 2026-12-10).

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNZ="$ROOT/bin/runz"
die() { echo "$*" >&2; exit 1; }
usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"; }

MODEL=""; MOE_MODEL=""; DEVICE=""; QUICK=0; PHASES="GPXDTKM"; DFLASH=""; CONTEXTS=""; XW_ARGS=""; FRESH=0
ATTN_CONTEXTS=""; ATTN_PLANS=""; ATTN_ABBA=0; ATTN_ALL=0; ATTN_KIT=0; ATTN_DEC=0; MOE_DEC=0; GRF=0; GRF_MODELS=(); WAIT_S=600
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --model) [ $# -ge 2 ] || die "--model needs a file"; MODEL="$2"; shift 2 ;;
    --moe-model) [ $# -ge 2 ] || die "--moe-model needs a file"; MOE_MODEL="$2"; shift 2 ;;
    --device) [ $# -ge 2 ] || die "--device needs a number"; DEVICE="$2"; shift 2 ;;
    --phases) [ $# -ge 2 ] || die "--phases needs letters (GPAXDTKM; A only when asked)"; PHASES="$2"; shift 2 ;;
    --attn-contexts) [ $# -ge 2 ] || die "--attn-contexts needs a list (4096,16384,32768)"; ATTN_CONTEXTS="$2"; shift 2 ;;
    --attn-plans) [ $# -ge 2 ] || die "--attn-plans needs plans (\"hs=2;tpw=16\")"; ATTN_PLANS="$2"; shift 2 ;;
    --attn-abba) ATTN_ABBA=1; shift ;;
    --attn-all) ATTN_ALL=1; shift ;;
    --attn-kit) ATTN_KIT=1; shift ;;
    --attn-dec) ATTN_DEC=1; ATTN_KIT=1; shift ;;  # (the kit's decode part alone)
    --moe-dec) MOE_DEC=1; ATTN_KIT=1; shift ;;  # (the MoE layer's one-token part, alone or with --attn-dec)
    --grf) GRF=1; shift ;;
    --grf-models) [ $# -ge 2 ] || die "--grf-models needs files (a.gguf,b.gguf)"; IFS=',' read -r -a GRF_MODELS <<< "$2"; shift 2 ;;
    --contexts) [ $# -ge 2 ] || die "--contexts needs a list (512,4096,32768,max)"; CONTEXTS="$2"; shift 2 ;;
    --xw-args) [ $# -ge 2 ] || die "--xw-args needs options"; XW_ARGS="$2"; shift 2 ;;
    --fresh) FRESH=1; shift ;;
    --dflash) [ $# -ge 2 ] || die "--dflash needs a folder"; DFLASH="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    --wait-s) [ $# -ge 2 ] || die "--wait-s needs seconds (0: no limit)"; WAIT_S="$2"; shift 2 ;;
    *) die "unknown option $1 (--help)" ;;
  esac
done
[ -n "$MODEL" ] || { { [ "$ATTN_KIT" = 1 ] || [ "$GRF" = 1 ]; } && [ -n "$MOE_MODEL" ]; } || { [ "$GRF" = 1 ] && [ ${#GRF_MODELS[@]} -gt 0 ]; } ||
  die "--model is needed (--help; --attn-kit takes --model, --moe-model or both; --grf those and --grf-models)"
for g in "${GRF_MODELS[@]}"; do [ -f "$g" ] || die "--grf-models: not found: $g"; done
M0="${MODEL:-${MOE_MODEL:-${GRF_MODELS[0]:-}}}"
[ -z "$MODEL" ] || [ -f "$MODEL" ] || die "not found: $MODEL"
[ -z "$MOE_MODEL" ] || [ -f "$MOE_MODEL" ] || die "not found: $MOE_MODEL"
[ -x "$RUNZ" ] || die "bin/runz not found: build it first (build.sh)"
# (every runz run with a wait limit, --wait-s above, unless ARC_GPU_WAIT_S was set before: wait_limit, in run)
[[ "$WAIT_S" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--wait-s: seconds"
USER_WAIT="${ARC_GPU_WAIT_S:-}"
# the wait limit of a runz run with the arguments given -> WL ("" for none): --wait-s plus its prompt at 20 tok/s (at
# least 4,096 tokens). A prompt is one wait to its end (the laptop's 27B: a 16K prompt one wait of 125 s), so a fixed
# limit would stop a long one.
wait_limit() {
  WL=""
  { [ -n "$USER_WAIT" ] || awk -v w="$WAIT_S" 'BEGIN { exit !(w == 0) }'; } && return 0
  local tk=4096 prev="" x n
  for x in "$@"; do
    n=""
    if [ "$prev" = --bench-pp ] && [[ "$x" =~ ^[0-9]+$ ]]; then n="$x"; fi
    if [ "$prev" = --tokens-file ] && [[ "$x" =~ ids([0-9]+)\.txt$ ]]; then n="${BASH_REMATCH[1]}"; fi
    if [ -n "$n" ] && [ "$n" -gt "$tk" ]; then tk="$n"; fi
    prev="$x"
  done
  WL=$(awk -v w="$WAIT_S" -v t="$tk" 'BEGIN { v = w + t / 20; printf "%d", (v == int(v)) ? v : int(v) + 1 }')
}
[ -z "$DFLASH" ] || [ -d "$DFLASH" ] || die "not a folder: $DFLASH"
[ -z "$DEVICE" ] || [[ "$DEVICE" =~ ^[0-9]+$ ]] || die "--device: a number"
# (the paths made absolute: runz runs from the repository root, where it reads zero/kernels, whatever the folder this
#  script was started from; the result files stay in that folder)
abs_path() { case "$1" in /*|[A-Za-z]:*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
[ -z "$MODEL" ] || MODEL="$(abs_path "$MODEL")"
[ -z "$MOE_MODEL" ] || MOE_MODEL="$(abs_path "$MOE_MODEL")"
[ -z "$DFLASH" ] || DFLASH="$(abs_path "$DFLASH")"
for i in "${!GRF_MODELS[@]}"; do GRF_MODELS[$i]="$(abs_path "${GRF_MODELS[$i]}")"; done
M0="${MODEL:-${MOE_MODEL:-${GRF_MODELS[0]:-}}}"
command -v sha256sum > /dev/null || die "sha256sum not found"
command -v sha1sum > /dev/null || die "sha1sum not found"
has() { [[ "$PHASES" == *"$1"* ]]; }
[ -n "$CONTEXTS" ] || { if [ "$QUICK" = 1 ]; then CONTEXTS="512,4096"; else CONTEXTS="512,4096,32768,max"; fi; }
IFS=',' read -r -a CTX_LIST <<< "${CONTEXTS,,}"
for c in "${CTX_LIST[@]}"; do
  [ "$c" = max ] || { [[ "$c" =~ ^[0-9]+$ ]] && [ "$c" -ge 64 ]; } || die "--contexts: numbers of at least 64 or max ($c)"
done
[ -n "$ATTN_CONTEXTS" ] || { if [ "$QUICK" = 1 ]; then ATTN_CONTEXTS="4096,16384"; else ATTN_CONTEXTS="4096,16384,32768"; fi; }
IFS=',' read -r -a ATTN_CTX <<< "${ATTN_CONTEXTS// /}"
for c in "${ATTN_CTX[@]}"; do
  { [[ "$c" =~ ^[0-9]+$ ]] && [ "$c" -ge 512 ]; } || die "--attn-contexts: numbers of at least 512 ($c)"
done

# --- the saved runs (going on after an interruption): each finished run's output under a key of the model, its
# settings, its arguments and how many times that run came before, in a folder per model, device and build
STATE="$HOME/.inferzero/gpu-sweep/$(printf '%s%s-d%s-%s' "$(basename -- "$M0")" "$(if [ "$GRF" = 1 ]; then echo -grf; elif [ "$ATTN_KIT" = 1 ]; then echo -kit; fi)" "$DEVICE" "$(stat -c %Y "$RUNZ")" | tr -c 'A-Za-z0-9._\n-' '_')"
[ "$FRESH" = 1 ] && rm -rf "$STATE"
mkdir -p "$STATE" || die "cannot make $STATE"
N_SAVED=$(find "$STATE" -maxdepth 1 -type f | wc -l)
[ "$N_SAVED" -gt 0 ] && echo "going on: $N_SAVED finished runs saved in $STATE (--fresh starts again)" >&2
declare -A SEEN
saved_path() {  # key ext -> SP (call it outside a subshell: it counts)
  SEEN[$1]=$((${SEEN[$1]:-0} + 1))
  SP="$STATE/$(printf '%s#%s' "$1" "${SEEN[$1]}" | sha1sum | cut -c1-24)$2"
}

TMP="$(mktemp -d)" || die "cannot make a temporary folder"
trap 'rm -rf "$TMP"' EXIT
trap 'exit 130' INT TERM
OUT="$TMP/out.txt"
PROMPT="$TMP/prompt.txt"
head -c 9000 "$ROOT/README.md" > "$PROMPT" 2> /dev/null || printf 'The quick brown fox. %.0s' {1..200} > "$PROMPT"

# --- the settings: name|values|quick values, each list from the smallest value to the largest
GEN=(
  "ARC_GVROWS|1 2 4|1 2 4"                 # rows per sub-group of the codebook GEMV
  "ARC_GEMV_GRF|128 256|128 256"           # the GEMV's register file
  "ARC_GEMV_MT_GRF|128 256|128 256"        # the 2-8 token GEMV's (verification, batches)
  "ARC_GEMV_WAVE|0 1|0 1"
  "ARC_GEMV_DB|0 1|0 1"                    # the window read one ahead
  "ARC_GEMV_DEEP|2 4 8|2 4"               # D windows in flight (bit-identical)
  "ARC_GEMV_PF|0 1|0 1"                    # all rows' reads issued first
  "ARC_GEMV_SMALL_WG|0 1|0 1"              # small matrices' work-groups
  "ARC_GEMV_GU|0 1|0 1"                    # gate + up in one launch
  "ARC_ROPE_TAB|0 1|0 1"                   # the rotary angles from one table a pass
  "ARC_GV_IQ3S|0 1|0 1"                    # IQ3_S through gemv_v
  "ARC_IQ3S_TILE|0 1|0 1"                  # IQ3_S repacked as planes at load
  "ARC_WIDE_ROWS|0 1|0 1"                  # row kernels over many work-groups
  "ARC_BATCH|0 8 16 32 64 128|0 32 128"    # kernels per submitted list
  "ARC_ATTN_DEC_GRF|128 256|128 256"       # generation attention's registers
  "ARC_ATTN_DEC_SG|128 256 512 1024 2048|256 512 2048"  # sub-groups the key split aims for
  "ARC_ATTN_DEC_SMAX|64 128 256 512 1024|128 256 1024"  # most keys per split
)
PP=(
  "ARC_NO_XMX|0 1|0 1"                     # 1: DP4a only (the prompt GEMMs without XMX)
  "ARC_XMX_FORCE|0 1|0 1"                  # 8-lane iGPUs: XMX without the speed check
  "ARC_H8|0 1|0 1"                         # the Hadamard-rotated int8 GEMM (changes the sums: KL)
  "ARC_H8_MIN|256 1024 100000|256 100000"  # 16-lane iGPUs: the smallest chunk that takes H8
  "ARC_140T|0 1|0 1"                       # the Arc 140T / Alchemist preset
  "ARC_140T_RES|0 1|0 1"                   # its decoded weights resident for short chunks (VRAM)
  "ARC_X16|0 1|0 1"                        # the f16 XMX GEMM for W8 weights
  "ARC_GEMM_TM|16 32|16 32"                # the W8 / DP4a GEMM: tokens per sub-group
  "ARC_GEMM_RG|1 2 4 8|2 4 8"              # token rows swept together per weight slice
  "ARC_GEMM_WGY|2 4 8 16|4 8 16"           # most sub-groups per work-group
  "ARC_GEMM_CG|1 2 4|1 2 4"                # column groups per work-group
  "ARC_GEMM_WPF|0 2 4 8|0 4"               # the weights prefetched n chunks ahead
  "ARC_GEMM_2D|0 1|0 1"                    # its activations by 2D block loads
  "ARC_GEMM_2D_PF|0 1|0 1"                 # and their prefetch
  "ARC_GEMM_XW_WGX|1 2 4 8|1 4 8"          # column sub-groups per work-group
  "ARC_GEMM_XW_LOCK|0 1|0 1"               # the work-group in step
  "ARC_GEMM_XW_2D|0 1 2|0 1"               # 2D block loads / stores
  "ARC_GEMM_XW_PF|0 1 2 3|0 1 3"           # prefetch: 0 off, 1 weights, 2 activations, 3 both
  "ARC_GEMM_XW_PFD|1 2 4 8|1 2 4"          # prefetch distance in chunks
  "ARC_GEMM_XW_PFL|0 1 2|0 1 2"           # the leaner prefetch (16 lanes; no tests or address arithmetic in the loop)
  "ARC_GEMM_XW_GU|0 1|0 1"                 # gate + up in one launch
  "ARC_GEMM_XW_NC_E|1 2|1 2"               # 8 lanes: the n_embd-wide GEMMs' tile width (2: 32 x 32)
  "ARC_GEMM_SPLIT|0 9 17 34 68|0 17 34"    # superblocks per split-K piece (changes the sums: KL)
  "ARC_GEMM_GRF|128 256|128 256"
  "ARC_H8_GRF|128 256|128 256"
  "ARC_H8_NORM|0 1|0 1"
  "ARC_H8_SWI|0 1|0 1"
  "ARC_H8_REUSE|0 1|0 1"
  "ARC_H8_FUSE|0 1|0 1"
  "ARC_ATTN_XMX|0 1|0 1"
  "ARC_ATTN_FX|0 1|0 1"                    # flash attention on 16-lane XMX
  "ARC_GDN_L1PF|0 1 2 4 8 16|0 2 8"        # DeltaNet prefetch distance
  "ARC_GDN_PF|0 2|0 2"                     # DeltaNet operands in registers
  "ARC_GDN_CHUNK|0 1 2 3|0 3"              # chunked DeltaNet (changes the sums: KL)
  "ARC_W8_PARTIAL_GB|0 auto|0 auto"        # decoded weights kept resident (VRAM)
  "--chunk|1024 2048 4096|2048 4096"       # prompt chunk (at most 4096)
)
MOE=(
  "ARC_MOE_GRF|128 256|128 256"
  "ARC_MOE_CG|1 2 4 8|1 2 4"
  "ARC_MOE_WY|1 2 4 8|1 2 4"
  "ARC_MOE_GR_GU|1 2 4|1 2 4"              # one token: rows per sub-group, gate / up
  "ARC_MOE_GR_DN|1 2 4 8|1 4 8"            # down
  "ARC_MOE_TM|16 32|16 32"                 # tokens per expert tile
  "ARC_MOE_RG_XMX|0 1|0 1"                 # the expert GEMMs on XMX from the raw rows
  "ARC_MOE_X8|0 1|0 1"                     # the expert GEMMs on 8-lane XMX (Alchemist, the 140T)
  "ARC_GEMM_W8X|0 1 16|0 1 16"            # the prompt GEMMs without H8 on 8-lane XMX in wide tiles (gemm_w8x)
  "ARC_MOE_XW8|0 1|0 1"                    # the same on wide tiles (moe_xw8: 16 tokens x 32 columns)
  "ARC_MOE_DPASW|0 1|0 1"                  # the split DPAS in those (Alchemist)
  "ARC_MOE_GEMM_PAD|0 1|0 1"               # padded experts (Flash Next)
  "ARC_XALL|0 1|0 1"
  "ARC_XCPU|0 1|0 1"                       # missed experts on the CPU (changes the sums: KL)
)
TILES8=("32x16 (default)|" "32x32|ARC_GEMM_XW_NC=2" "16x32|ARC_GEMM_XW_TM=16 ARC_GEMM_XW_NC=2" "32x16 WGX 4|ARC_GEMM_XW_WGX=4"
        "16x64|ARC_GEMM_XW_TM=16 ARC_GEMM_XW_NC=4" "64x16|ARC_GEMM_XW_TM=64" "32x16 WGX 1|ARC_GEMM_XW_WGX=1"
        "32x32 WGX 4|ARC_GEMM_XW_NC=2 ARC_GEMM_XW_WGX=4")
TILES16=("32x64 (default)|" "32x32|ARC_GEMM_XW_NC=2" "32x96|ARC_GEMM_XW_NC=6" "32x128|ARC_GEMM_XW_NC=8"
         "16x128|ARC_GEMM_XW_TM=16 ARC_GEMM_XW_NC=8" "64x64|ARC_GEMM_XW_TM=64" "32x64 WGX 1|ARC_GEMM_XW_WGX=1"
         "32x64 WGX 2|ARC_GEMM_XW_WGX=2")

# every variable the script may set is unset for each run, so each starts from the defaults
UNSET=()
for item in "${GEN[@]}" "${PP[@]}" "${MOE[@]}"; do n="${item%%|*}"; [[ "$n" == ARC_* ]] && UNSET+=(-u "$n"); done
UNSET+=(-u ARC_GEMM_XW_TM -u ARC_GEMM_XW_NC -u ARC_BENCH_RUNS -u ARC_GEMM_XW_BIG -u ARC_GEMM_XW_EPI2 -u ARC_GEMM_XW_DB
        -u ARC_GEMM_XW_SLM_TILE -u ARC_GEMM_XW_SLM_WG -u ARC_GEMM_XW_SLM_CPS -u ARC_GEMM_XW_PTR -u ARC_GEMM_XW_WGX -u ARC_GEMM_XW_LOCK -u ARC_GEMM_XW_2D -u ARC_GEMM_XW_C_RND
        -u ARC_GEMM_XW_PF -u ARC_GEMM_XW_PFD -u ARC_GEMM_XW_PFL -u ARC_ATTN_PLAN -u ARC_GEMM_PLAN -u ARC_FN_PRECISE -u ARC_GDN_CONV_EPI -u ARC_GDN_NORM_EPI -u ARC_MOE_PLAN -u ARC_LAUNCH_STATS
        -u ARC_GRF)
[ -n "$DEVICE" ] && export ZE_AFFINITY_MASK="$DEVICE"
# (no PLE table warm-up unless the caller sets ARC_PLE_WARM: it would share an iGPU's memory bandwidth with the
#  timed runs, which repeat their texts anyway; a setting swept still sets it per run)
export ARC_PLE_WARM="${ARC_PLE_WARM:-0}"

# progress on stderr (the results on stdout stay clean to paste): the phase, its step of the steps planned, the time so
# far and an estimate of the rest of the phase (its steps so far at their average time). In a terminal one line updated
# in place, else one line per step.
PH_NAME=""; PH_STEP=0; PH_STEPS=0; PH_T0=0; ALL_T0=$SECONDS
phase_start() { PH_NAME="$1"; PH_STEPS="$2"; PH_STEP=0; PH_T0=$SECONDS; }
fmt_t() { printf '%dh%02dm' $(($1 / 3600)) $((($1 % 3600) / 60)); }
progress() {  # what this run is
  PH_STEP=$((PH_STEP + 1))
  local el=$((SECONDS - PH_T0)) left="" steps=$PH_STEPS
  [ "$PH_STEP" -gt "$steps" ] && steps=$PH_STEP
  [ "$PH_STEP" -gt 1 ] && left=", ~$(fmt_t $((el * (steps - PH_STEP + 1) / (PH_STEP - 1)))) left in it"
  local msg; msg="$(printf '[%s %d/%d] %s | %s in this phase%s, %s in all' "$PH_NAME" "$PH_STEP" "$steps" "${1:0:40}" \
                    "$(fmt_t "$el")" "$left" "$(fmt_t $((SECONDS - ALL_T0)))")"
  if [ -t 2 ]; then printf '\r\033[K%s' "$msg" >&2; else printf '%s\n' "$msg" >&2; fi
}
progress_done() { [ -t 2 ] && printf '\r\033[K' >&2; return 0; }

# runs runz on model $1 with settings "NAME=value ..." ($2) and the arguments after; its output in $OUT.
# The first time a model meets a set of settings (and drafting flags), an untimed warm-up run comes first (a 512-token
# prompt and 16 tokens with the same switches): a new setting builds new kernels, and a build inside a timed run would
# count against it. The kernels then come from the cache, so every timed run measures the kernels, not their build.
declare -A WARMED
run() {
  local model="$1" sset="$2"; shift 2
  local -a e=() a=() d=() kv args=("$@")
  for kv in $sset; do
    if [[ "$kv" == --chunk=* ]]; then a+=(--chunk "${kv#*=}"); else e+=("$kv"); fi
  done
  local i
  for ((i = 0; i < ${#args[@]}; i++)); do  # (the drafting flags: their kernels are built only with them)
    case "${args[$i]}" in
      --mtp) d+=(--mtp) ;;
      --mtp-drafts|--dflash|--draft) d+=("${args[$i]}" "${args[$((i + 1))]:-}"); i=$((i + 1)) ;;
    esac
  done
  # (a saved run comes back as it was; a --dump-logits run is not saved, hash_of saves its hash)
  local sf=""
  if [[ " ${args[*]} " != *" --dump-logits "* ]]; then saved_path "$PH_NAME|$model|$sset|${args[*]}" ".txt"; sf="$SP"; fi
  if [ -n "$sf" ] && [ -f "$sf" ]; then
    progress "(saved) ${sset:-defaults} ${*:1:4}"; cp "$sf" "$OUT"; progress_done; return 0
  fi
  wait_limit "$@"
  if [ -n "$WL" ]; then e+=("ARC_GPU_WAIT_S=$WL"); fi  # (the warm-up's 512 tokens fit too)
  local key="$model|$sset|${d[*]}"
  if [ -z "${WARMED[$key]:-}" ]; then
    WARMED[$key]=1
    if [ -t 2 ]; then printf '\r\033[K[%s] warm-up: %s' "$PH_NAME" "${sset:-defaults} ${d[*]}" >&2; fi
    # (with drafting flags, the question itself: --bench-pp decodes plain, so MTP's verification kernels would first
    #  build inside a timed run; 2026-11-21)
    if [ ${#d[@]} -gt 0 ]; then
      (cd "$ROOT" && env "${UNSET[@]}" "${e[@]}" "$RUNZ" "$model" --text-file "$QUESTION" --n 16 "${d[@]}" "${a[@]}") > /dev/null 2>&1
    else
      (cd "$ROOT" && env "${UNSET[@]}" "${e[@]}" "$RUNZ" "$model" --bench-pp 512 --n 16 "${d[@]}" "${a[@]}") > /dev/null 2>&1
    fi
  fi
  progress "${sset:-defaults} ${*:1:4}"
  # (a logits check with the missed experts on the GPU, unless the setting compared is ARC_XCPU itself: with ARC_XCPU
  #  on, the CPU computes the experts the GPU's cache misses, in other sums (KL-checked, not bit-identical), so the
  #  hash follows the cache's state. A Pro B50's Qwen4 (#124): 7 reruns of one setting, the first after other work
  #  hashed differently; with ARC_XCPU=0 all 7 the same. 2026-12-10)
  local -a ex=()
  if [[ " $* " == *" --dump-logits "* ]] && [[ " $sset" != *" ARC_XCPU="* ]]; then ex=(ARC_XCPU=0); fi
  (cd "$ROOT" && env "${UNSET[@]}" "${e[@]}" ${ex[@]+"${ex[@]}"} "$RUNZ" "$model" "$@" "${a[@]}") > "$OUT" 2>&1
  local rc=$?
  [ -n "$sf" ] && [ "$rc" = 0 ] && cp "$OUT" "$sf"
  progress_done
}
# the values a phase's sweep will run (for its progress)
count_values() {  # list-name kind
  local -n l="$1"; local n=0 item vals
  for item in "${l[@]}"; do
    [ "$2" = gen ] && [ "${item%%|*}" = "--chunk" ] && continue
    vals="${item#*|}"; if [ "$QUICK" = 1 ]; then vals="${vals#*|}"; else vals="${vals%%|*}"; fi
    set -- $vals; n=$((n + $#))
  done
  echo "$n"
}
best_pp() { grep -aoE 'pp[0-9]+ run [0-9]+: [0-9.]+ ms[[:space:]]+->[[:space:]]+[0-9.]+ tokens/s' "$OUT" |
            LC_ALL=C awk '{ v = $(NF-1) + 0; if (v > m) m = v } END { printf "%.1f", m + 0 }'; }
tg_of() { grep -aoE 'tg[0-9]+: [0-9.]+ ms[[:space:]]+->[[:space:]]+[0-9.]+ tokens/s' "$OUT" | tail -n 1 |
          LC_ALL=C awk '{ printf "%.2f", $(NF-1) + 0 }'; }
gbs_of() { grep -aoE 'weights read[^|]*' "$OUT" | head -n 1; }
err_of() { grep -aiE 'error|cannot|failed|exception' "$OUT" | head -n 1 | cut -c1-120; }
gain() { LC_ALL=C awk -v a="$1" -v b="$2" 'BEGIN { if (a > 0 && b > 0) printf "%.4f", a / b; else print 0 }'; }
ge() { LC_ALL=C awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'; }
pct() { LC_ALL=C awk -v a="$1" -v b="$2" 'BEGIN { if (b > 0) printf "%+.1f %%", (a / b - 1) * 100 }'; }
measure() {  # model kind sset -> R (tok/s)
  if [ "$2" = gen ]; then run "$1" "$3" --bench-pp 128 --n 128; R="$(tg_of)"
  else run "$1" "$3" --bench-pp 4096 --n 0; R="$(best_pp)"; fi
  [ -n "$R" ] && [ "$R" != "0.0" ] && [ "$R" != "0.00" ] || R=0
}
hash_of() {  # model sset -> H
  saved_path "hash|$PH_NAME|$1|$2" ".hash"; local hf="$SP"
  if [ -f "$hf" ]; then progress "(saved) the logits of $2"; progress_done; H="$(cat "$hf")"; return; fi
  rm -f "$TMP/l.bin"
  run "$1" "$2" --text-file "$PROMPT" --n 8 --dump-logits "$TMP/l.bin"
  H="$(sha256sum "$TMP/l.bin" 2> /dev/null | cut -c1-16)"; [ -n "$H" ] || H="failed"
  [ "$H" != failed ] && printf '%s' "$H" > "$hf"
}
# --- the prompt at each context (--contexts): "max" the longest of 262144 / 131072 / 65536 that runs (found once);
# over 4K one run (ARC_BENCH_RUNS=1: a 262K prompt takes minutes)
MAX_CTX=-1; MAX_NOTE=""
ctx_values() {  # model -> CV (call it outside a subshell)
  local c t; CV=()
  for c in "${CTX_LIST[@]}"; do
    if [ "$c" != max ]; then [[ " ${CV[*]} " == *" $c "* ]] || CV+=("$c"); continue; fi
    if [ "$MAX_CTX" -lt 0 ]; then
      MAX_CTX=0
      for t in 262144 131072 65536; do
        run "$1" "ARC_BENCH_RUNS=1" --bench-pp "$t" --n 0
        [ "$(best_pp)" != "0.0" ] && { MAX_CTX=$t; break; }
      done
      if [ "$MAX_CTX" -gt 0 ]; then MAX_NOTE="(max context: $MAX_CTX)"; else MAX_NOTE="(max context: none of 262144 / 131072 / 65536 runs here)"; fi
    fi
    [ "$MAX_CTX" -gt 0 ] && { [[ " ${CV[*]} " == *" $MAX_CTX "* ]] || CV+=("$MAX_CTX"); }
  done
}
pp_at() {  # model sset context -> R (tok/s)
  local s="$2"; [ "$3" -gt 4096 ] && s="${s:+$s }ARC_BENCH_RUNS=1"
  run "$1" "$s" --bench-pp "$3" --n 0; R="$(best_pp)"
}
# the kernel table of the last run ("  name  ms  share%  (n launches)") -> name<TAB>ms lines
prof_rows() { LC_ALL=C awk '/^GPU time by kernel/ { on = 1; next } on && /^[ \t]+[A-Za-z0-9_]+[ \t]+[0-9.]+ ms/ { print $1 "\t" $2 }' "$OUT"; }

# --- G / P / M: each setting alone; WINNERS holds each setting's best value only, as "gain<TAB>NAME=value"
declare -a WINNERS
sweep() {  # title model kind list-name
  local title="$1" model="$2" kind="$3"; local -n list="$4"
  local item name vals v base_r unit best_v best_r kv
  unit=$([ "$kind" = gen ] && echo "tok/s (tg128)" || echo "tok/s (pp4096)")
  echo; echo "=== $title: one setting at a time, $unit; the base is the defaults"
  phase_start "${title%%.*}" $(($(count_values "$4" "$kind") + 2))
  measure "$model" "$kind" ""; base_r="$R"; BASE_R="$R"
  printf '%-28s %10s\n' "defaults" "$base_r"
  [ "$kind" = gen ] && echo "  $(gbs_of)"
  WINNERS=()
  for item in "${list[@]}"; do
    name="${item%%|*}"; vals="${item#*|}"
    if [ "$QUICK" = 1 ]; then vals="${vals#*|}"; else vals="${vals%%|*}"; fi
    [ "$kind" = gen ] && [ "$name" = "--chunk" ] && continue
    best_v=""; best_r=0
    for v in $vals; do
      kv="$name=$v"; [ "$name" = "--chunk" ] && kv="--chunk=$v"
      measure "$model" "$kind" "$kv"
      local note=""; [ "$R" = 0 ] && note="failed: $(err_of)"
      if ge "$R" "$(LC_ALL=C awk -v b="$base_r" 'BEGIN { print b * 1.02 }')"; then
        note="wins"
        if ge "$R" "$best_r" && [ "$R" != "$best_r" ]; then best_r="$R"; best_v="$kv"; fi
      fi
      printf '%-28s %10s  %-9s %s\n' "$kv" "$R" "$(pct "$R" "$base_r")" "$note"
    done
    [ -n "$best_v" ] && WINNERS+=("$(gain "$best_r" "$base_r")	$best_v")
  done
  measure "$model" "$kind" ""
  printf '%-28s %10s  %-9s %s\n' "defaults again (drift)" "$R" "$(pct "$R" "$base_r")" ""
}
BEST_SET=""
check_and_combine() {  # model kind
  local model="$1" kind="$2" ref w line cur cur_r kv
  BEST_SET=""
  [ ${#WINNERS[@]} -gt 0 ] || { echo "(no setting 2 % faster than the defaults)"; return; }
  echo "--- H. each setting's best value: its logits against the defaults (a short prompt and 8 tokens)"
  phase_start "H" $((${#WINNERS[@]} + 1))
  hash_of "$model" ""; ref="$H"
  for line in "${WINNERS[@]}"; do
    kv="${line#*	}"; hash_of "$model" "$kv"
    printf '%-28s %s\n' "$kv" "$([ "$H" = "$ref" ] && echo same || echo "differs ($H): needs a KL check")"
  done
  echo "--- C. the best combination: each setting's best value, added from the largest gain down, kept when faster"
  phase_start "C" $((${#WINNERS[@]} + 1 + 2 * (1 + ${#CTX_LIST[@]})))
  cur=""; measure "$model" "$kind" ""; cur_r="$R"
  printf '%-40s %10s\n' "defaults" "$cur_r"
  while IFS= read -r line; do
    kv="${line#*	}"
    measure "$model" "$kind" "${cur:+$cur }$kv"
    if ge "$R" "$(LC_ALL=C awk -v b="$cur_r" 'BEGIN { print b * 1.01 }')"; then
      printf '%-40s %10s  %-9s kept\n' "+ $kv" "$R" "$(pct "$R" "$cur_r")"; cur="${cur:+$cur }$kv"; cur_r="$R"
    else
      printf '%-40s %10s  %-9s left out\n' "+ $kv" "$R" "$(pct "$R" "$cur_r")"
    fi
  done < <(printf '%s\n' "${WINNERS[@]}" | sort -t '	' -k1,1 -g -r)
  BEST_SET="$cur"
  echo "the best combination: ${cur:-the defaults}"
  local label s c out
  local -a both=("defaults|")
  [ -n "$cur" ] && both+=("best|$cur")
  ctx_values "$model"; [ -n "$MAX_NOTE" ] && { echo "$MAX_NOTE"; MAX_NOTE=""; }
  for s in "${both[@]}"; do
    label="${s%%|*}"; s="${s#*|}"
    run "$model" "$s" --bench-pp 128 --n 128; out="$(printf '%-9s tg128 %8s' "$label" "$(tg_of)")"
    for c in "${CV[@]}"; do pp_at "$model" "$s" "$c"; out+="$(printf '   pp%s %9s' "$c" "$R")"; done
    echo "$out"
  done
}

# --- A: the attention at depth, ARC_ATTN_PLAN's candidates against the defaults (the Qwen models)
# The model's plan from a short run's ARC_GEMM_PLAN=1 attention lines: A_HPG / A_HD (q heads a kv head, dims), A_ROUTE
# and A_V[key] (the prompt chunk's route and values), A_DEC "sg smax grf kw8 len" (empty where the decode runs through
# attn_fa: Qwen4 / Flash Next's precise mode)
declare -A A_V
gt() { LC_ALL=C awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 > b + 0) }'; }
pow2() { [ "$1" -gt 0 ] && [ $(($1 & ($1 - 1))) = 0 ]; }
# (qsa 1: the sparse masks' form (Qwen4 fast's attn_q8 -DQSA) runs only once a row sees more keys than the indexer's
#  top-k (2,048), so its probe is a 4,096-token prompt and reads the "sparse masks" line; a 512-token probe saw only
#  the dense route, and the kit offered that route's values for the sparse layers (the owners' runs, 2026-12-06))
attn_probe() {  # model base qsa (0 / 1)
  local qsa="${3:-0}" n=512
  [ "$qsa" = 1 ] && n=4096
  run "$1" "${2:+$2 }ARC_GEMM_PLAN=1" --bench-pp "$n" --n 4
  A_HPG=0; A_HD=0; A_ROUTE=""; A_V=(); A_DEC=""; A_GDN=0
  grep -aq '^gemm-plan: gdn_' "$OUT" && A_GDN=1
  # (the kit's expected time: pp512 tok/s, tg4 tok/s, the load's ms)
  A_RATE="$(best_pp)"; A_TG="$(tg_of)"
  A_LOAD="$(grep -aE '^loaded: ' "$OUT" | head -n 1 | grep -oE '\| load [0-9]+ ms' | grep -oE '[0-9]+')"
  local l t route v sp
  local re='gemm-layer plan: attention \| hpg ([0-9]+) hd ([0-9]+) \| T ([^ ]+) -> ([^ ]+)([^|]*)\| ([^|]*)'
  # (key value pairs, not "work-group 512"; a key may hold digits after its first letter: "k4 1" was never read, so
  #  the kit never offered k4, 2026-12-06)
  local rv='(^|[^-a-z0-9])([a-z][a-z0-9]*) (-?[0-9]+)(.*)$' rd='split sg ([0-9]+) smax ([0-9]+) grf ([0-9]+) kw8 ([0-9]+)' rl='len ([0-9]+)'
  while IFS= read -r l; do
    [[ "$l" =~ $re ]] || continue
    A_HPG="${BASH_REMATCH[1]}"; A_HD="${BASH_REMATCH[2]}"; t="${BASH_REMATCH[3]}"; route="${BASH_REMATCH[4]}"; v="${BASH_REMATCH[6]}"
    sp=0; [[ "${BASH_REMATCH[5]}" == *"sparse masks"* ]] && sp=1
    if [ "$t" = ">=256" ] && [ "$route" != attn_dec ] && [ "$sp" = "$qsa" ]; then
      A_ROUTE="$route"
      while [[ "$v" =~ $rv ]]; do A_V[${BASH_REMATCH[2]}]="${BASH_REMATCH[3]}"; v="${BASH_REMATCH[4]}"; done
    fi
    if [ "$t" = 1 ] && [ "$route" = attn_dec ] && [[ "$l" =~ $rd ]]; then
      A_DEC="${BASH_REMATCH[1]} ${BASH_REMATCH[2]} ${BASH_REMATCH[3]} ${BASH_REMATCH[4]}"
      if [[ "$l" =~ $rl ]]; then A_DEC+=" ${BASH_REMATCH[1]}"; else A_DEC+=" 256"; fi
    fi
  done < <(grep -a 'gemm-layer plan: attention' "$OUT")
}
# the candidates: the values the kernels take (as zero/gemm/attn_plan.h checks them), today's left out -> A_CANDS
attn_cands() {  # qsa (0 / 1)
  A_CANDS=()
  if [ -n "$ATTN_PLANS" ]; then
    local s; local -a l; IFS=';' read -r -a l <<< "$ATTN_PLANS"
    for s in "${l[@]}"; do s="${s// /}"; [ -n "$s" ] && A_CANDS+=("$s"); done
    return
  fi
  local h=$A_HPG d x hs t nsp pns phg ptt ptpw prh lsz nh nt n g; local -a divs=()
  for ((d = 1; d <= h; d++)); do [ $((h % d)) = 0 ] && divs+=("$d"); done
  if [ "$A_ROUTE" = attn_q8 ] || [ "$A_ROUTE" = attn_q8x ]; then
    for hs in "${divs[@]}"; do
      [ "$hs" != "${A_V[hs]:-}" ] && pow2 $((h / hs)) && [ $((h / hs)) -le 32 ] && A_CANDS+=("hs=$hs")
    done
    nsp=$((h / ${A_V[hs]:-1}))
    # (a work-group of at most 512: the 256-register file's limit, zero/gemm/attn_plan.h kAttnWg256)
    for t in 8 16 32 64; do
      [ "$t" != "${A_V[tpw]:-}" ] && pow2 $((16 * nsp * t)) && [ $((16 * nsp * t)) -le 512 ] && A_CANDS+=("tpw=$t")
    done
  fi
  # (attn_ps: 256-dim heads, not the sparse masks' path; a sub-group's rows PTT x PHG at most 8, a work-group of
  #  16 x head groups x TPW / PTT x PNS a power of two from 256 to 512; without --attn-all only 512 and 4-8 rows)
  if [ "$1" = 0 ] && [ "$A_HD" = 256 ] && [[ " attn_q8 attn_q8x attn_fx " == *" $A_ROUTE "* ]]; then
    for pns in 2 4; do for phg in "${divs[@]}"; do for ptt in 1 2 4; do for ptpw in 8 16 32; do
      [ $((ptpw % ptt)) = 0 ] || continue
      prh=$((ptt * phg)); lsz=$((16 * (h / phg) * (ptpw / ptt) * pns))
      { [ "$prh" -le 8 ] && pow2 "$lsz" && [ "$lsz" -ge 256 ] && [ "$lsz" -le 512 ]; } || continue
      [ "$ATTN_ALL" = 1 ] || { [ "$lsz" = 512 ] && [ "$prh" -ge 4 ]; } || continue
      A_CANDS+=("ps,pns=$pns,phg=$phg,ptt=$ptt,ptpw=$ptpw")
    done; done; done; done
  fi
  if [ "$A_ROUTE" = attn_fx ]; then
    for nh in "${divs[@]}"; do
      [ "$nh" -le 8 ] || continue
      for nt in 4 8 16 32; do
        n=$((nt * nh))
        [ "$n" -le 32 ] || continue
        [ "$nt" = "${A_V[nt]:-}" ] && [ "$nh" = "${A_V[nh]:-}" ] && continue
        [ "$ATTN_ALL" = 1 ] || [ "$n" -ge 16 ] || continue
        A_CANDS+=("nt=$nt,nh=$nh")
      done
    done
    for d in 1 2 3 4; do [ "$d" != "${A_V[pfd]:-}" ] && A_CANDS+=("pfd=$d"); done
    A_CANDS+=("pf=$((1 - ${A_V[pf]:-0}))" "grf=$([ "${A_V[grf]:-}" = 128 ] && echo 256 || echo 128)" "qre=$((1 - ${A_V[qre]:-0}))")
    A_CANDS+=(q8x q8)  # (the numbers change against attn_fx: a KL check before either could be a default)
  fi
  if [ "$A_ROUTE" = attn_fa ]; then
    for g in 1 2 4 8; do [ $((h % g)) = 0 ] && [ "$g" != "${A_V[gq]:-}" ] && A_CANDS+=("gq=$g"); done
  fi
  if [ -n "$A_DEC" ]; then
    local sg smax grf kw8 len; read -r sg smax grf kw8 len <<< "$A_DEC"
    for x in 128 256 512; do [ "$x" != "$sg" ] && A_CANDS+=("dsg=$x"); done
    for x in 64 128 512; do [ "$x" != "$smax" ] && A_CANDS+=("dsmax=$x"); done
    A_CANDS+=("dgrf=$([ "$grf" = 128 ] && echo 256 || echo 128)" "kw8=$((1 - kw8))" "ds=0" "ds=1")
    for x in 512 1024; do [ "$x" != "$len" ] && A_CANDS+=("dslen=$x"); done
  fi
  return 0
}
# --bench-pp's prompt as ids (runz: 1000 + i * 7919 mod 50000), for the logits' run -> AI (the file)
attn_ids() {  # n
  AI="$TMP/ids$1.txt"
  [ -f "$AI" ] || LC_ALL=C awk -v n="$1" 'BEGIN { for (i = 0; i < n; i++) printf "%s%d", (i ? "," : ""), 1000 + (i * 7919) % 50000 }' > "$AI"
}
attn_set() { AS="${1:+$1 }${2:+ARC_ATTN_PLAN=$2 }ARC_BENCH_RUNS=2"; }  # base plan -> AS
# one candidate at one context: the first prompt pass's tok/s, the profiled second pass's attention kernels (ms), tg256
attn_run() {  # model sset context -> AR ("pp attn tg"), AR_NOTE
  run "$1" "$2" --bench-pp "$3" --n 256 --prof
  local pp at tg
  pp="$(grep -aoE "^pp$3 run 0: [0-9.]+ ms[[:space:]]+->[[:space:]]+[0-9.]+ tokens/s" "$OUT" | tail -n 1 | LC_ALL=C awk '{ printf "%.1f", $(NF-1) + 0 }')"
  # (the attention kernel's profile row is "attention", with attn_combine where a split merges; attn_prep /
  #  attn_gate_quant are not the attention: they were summed until 2026-12-05)
  at="$(prof_rows | LC_ALL=C awk -F '\t' '$1 == "attention" || $1 == "attn_combine" { s += $2 } END { printf "%.1f", s + 0 }')"
  tg="$(tg_of)"
  AR="${pp:-0} ${at:-0} ${tg:-0}"
  AR_NOTE="$(grep -aoE 'ARC_ATTN_PLAN=[^:]*: .*' "$OUT" | head -n 1 | sed -E 's/^ARC_ATTN_PLAN=[^:]*: //')"
}
# the same prompt's last position and 8 tokens at that depth (--dump-logits), sha256 -> H
attn_hash() {  # model sset context
  saved_path "ahash|$1|$2|$3" ".hash"; local hf="$SP"
  if [ -f "$hf" ]; then progress "(saved) the logits at $3"; progress_done; H="$(cat "$hf")"; return; fi
  rm -f "$TMP/al.bin"; attn_ids "$3"
  run "$1" "$2" --tokens-file "$AI" --n 8 --dump-logits "$TMP/al.bin"
  H="$(sha256sum "$TMP/al.bin" 2> /dev/null | cut -c1-16)"; [ -n "$H" ] || H="failed"
  [ "$H" != failed ] && printf '%s' "$H" > "$hf"
}
# --- the attention kit (--attn-kit, Phase 2 step D): a short list per GPU kind, measured where the attention's share
# is large. The GPU kind from runz's start line in $OUT (its PCI id, the rules of zero/gemm/kind.h kind_of) -> KIND
kind_of() {
  local l id; l="$(grep -a 'OpenCL platform "' "$OUT" | head -n 1)"; KIND=unknown
  [[ "$l" =~ PCI\ id\ 0x([0-9a-fA-F]+) ]] || return 0
  id=$((16#${BASH_REMATCH[1]}))
  if [ "$id" -ge $((0x0BD0)) ] && [ "$id" -le $((0x0BDB)) ]; then KIND=XeHPC
  elif [ "$id" -ge $((0x4905)) ] && [ "$id" -le $((0x4908)) ]; then KIND=XeLP
  elif [ $((id & 0xFF00)) = $((0x5600)) ]; then KIND=XeHPG
  elif [ $((id & 0xFF00)) = $((0xE200)) ]; then KIND=Xe2HPG
  elif [ "$id" -ge $((0xB080)) ] && [ "$id" -le $((0xB0BF)) ]; then KIND=Xe3LPG
  elif [ $((id & 0xFF00)) = $((0x6400)) ]; then KIND=Xe2LPG
  elif [ "$id" = $((0x7D51)) ] || [ "$id" = $((0x7DD1)) ]; then KIND=XeLPGPlus
  elif [ $((id & 0xFF00)) = $((0x7D00)) ]; then KIND=XeLPG
  elif [[ "$l" == *integrated* ]]; then KIND=XeLP; fi
  return 0
}
# the kind's candidates for the model's route (decode keys left out) -> A_CANDS: XeLPG (Meteor Lake) none, its shares
# and the GDN epi only; XeLPGPlus (the 140T) k4 only. k4 (attn_q8 on DP4a with K's tile read as uint4, bit-identical)
# on every attn_q8 route with 4 q heads a sub-group or more, the QSA form included (Qwen4 fast's on the B-series)
kit_cands() {  # kind qsa
  A_CANDS=()
  case "$1" in Xe2HPG|Xe2LPG|Xe3LPG|XeHPG|XeHPC|XeLPGPlus) ;; *) return 0 ;; esac
  if [ "$A_ROUTE" = attn_q8 ] && [ -n "${A_V[k4]:-}" ] && [ "${A_V[hs]:-0}" -ge 4 ]; then A_CANDS+=("k4=$((1 - A_V[k4]))"); fi
  [ "$1" = XeLPGPlus ] && return 0
  local h=$A_HPG d g gs hs t ts nsp pns phg ptt ptpw prh lsz r x n=0; local -a divs=() ps=()
  for ((d = 1; d <= h; d++)); do [ $((h % d)) = 0 ] && divs+=("$d"); done
  if [ "$A_ROUTE" = attn_fa ]; then
    # (gq dividing 8, the default left out: with DPAS default 4 -> 1, 2, 8; without, default 2 -> 1, 4)
    case "${A_V[gq]:-}" in 4) gs="1 2 8" ;; 2) gs="1 4" ;; *) gs=""; for g in 1 2 4 8; do [ "$g" != "${A_V[gq]:-}" ] && gs+=" $g"; done ;; esac
    for g in $gs; do [ $((h % g)) = 0 ] && A_CANDS+=("gq=$g"); done
  elif [ "$A_ROUTE" = attn_fx ]; then
    for d in 2 3; do [ "$d" != "${A_V[pfd]:-}" ] && A_CANDS+=("pfd=$d"); done
    [ "${A_V[qre]:-}" != 1 ] && A_CANDS+=(qre=1)
    if [ "$1" = XeHPC ]; then [ "${A_V[grf]:-}" != 256 ] && A_CANDS+=(grf=256)
    else [ "${A_V[grf]:-}" != 128 ] && A_CANDS+=(grf=128); [ "${A_V[pf]:-}" != 0 ] && A_CANDS+=(pf=0); fi
    { [ "${A_V[nt]:-}" = 32 ] && [ "${A_V[nh]:-}" = 1 ]; } || A_CANDS+=("nt=32,nh=1")
    if [ "$1" != XeHPC ] && [ "$h" = 8 ] && ! { [ "${A_V[nt]:-}" = 8 ] && [ "${A_V[nh]:-}" = 4 ]; }; then A_CANDS+=("nt=8,nh=4"); fi
    [ "$1" != XeHPC ] && A_CANDS+=(q8x)  # (other numbers by design: a KL check before it could be a default)
  elif [ "$A_ROUTE" = attn_q8 ] || [ "$A_ROUTE" = attn_q8x ]; then
    for hs in "${divs[@]}"; do
      [ "$hs" != "${A_V[hs]:-}" ] && pow2 $((h / hs)) && [ $((h / hs)) -le 32 ] && A_CANDS+=("hs=$hs")
    done
    nsp=$((h / ${A_V[hs]:-1})); ts="8 16 32"; [ "$1" = XeHPG ] && [ "$2" = 0 ] && ts=8
    for t in $ts; do [ "$t" != "${A_V[tpw]:-}" ] && pow2 $((16 * nsp * t)) && [ $((16 * nsp * t)) -le 512 ] && A_CANDS+=("tpw=$t"); done
    if [ "$1" = XeHPG ] && [ "$2" = 0 ] && [ "$A_HD" = 256 ]; then
      # (the two attn_ps forms of 512 work-items with the most rows a sub-group)
      for pns in 2 4; do for phg in "${divs[@]}"; do for ptt in 1 2 4; do for ptpw in 8 16 32; do
        [ $((ptpw % ptt)) = 0 ] || continue
        prh=$((ptt * phg)); lsz=$((16 * (h / phg) * (ptpw / ptt) * pns))
        [ "$prh" -le 8 ] && [ "$lsz" = 512 ] && ps+=("$prh ps,pns=$pns,phg=$phg,ptt=$ptt,ptpw=$ptpw")
      done; done; done; done
      for r in 8 7 6 5 4 3 2 1; do for x in "${ps[@]}"; do
        [ "${x%% *}" = "$r" ] && [ "$n" -lt 2 ] && { A_CANDS+=("${x#* }"); n=$((n + 1)); }
      done; done
    fi
  fi
  return 0
}
# one run at one context, with --must-fit -> KR "pp attn total" (the first prompt pass's tok/s, the profiled pass's
# attention and total ms), KR_NOFIT, KR_NOTE, KR_FAIL
kit_run() {  # model sset context
  run "$1" "$2" --bench-pp "$3" --n 16 --prof --must-fit
  KR_NOFIT=0; grep -aq 'inferzero: does not fit' "$OUT" && KR_NOFIT=1
  local pp at
  pp="$(grep -aoE "^pp$3 run 0: [0-9.]+ ms[[:space:]]+->[[:space:]]+[0-9.]+ tokens/s" "$OUT" | tail -n 1 | LC_ALL=C awk '{ printf "%.1f", $(NF-1) + 0 }')"
  at="$(prof_rows | LC_ALL=C awk -F '\t' '{ t += $2 } $1 == "attention" || $1 == "attn_combine" { s += $2 } END { printf "%.1f %.1f", s + 0, t + 0 }')"
  KR="${pp:-0} $at"
  KR_NOTE="$(grep -aoE 'ARC_ATTN_PLAN=[^:]*: .*' "$OUT" | head -n 1 | sed -E 's/^ARC_ATTN_PLAN=[^:]*: //')"
  KR_FAIL="$(err_of)"
}
# the 4K logits (the prompt's last position and 8 tokens, --dump-logits), sha256 -> KH; the plan's note -> KH_NOTE
kit_hash() {  # model sset
  saved_path "khash|$1|$2" ".hash"; local hf="$SP" s
  if [ -f "$hf" ]; then progress "(saved) the logits of $2"; progress_done; s="$(cat "$hf")"; KH="${s%%|*}"; KH_NOTE="${s#*|}"; return; fi
  rm -f "$TMP/kl.bin"; attn_ids 4096
  run "$1" "$2" --tokens-file "$AI" --n 8 --dump-logits "$TMP/kl.bin" --must-fit
  KH_NOTE="$(grep -aoE '(ARC_ATTN_PLAN=[^:]*|ARC_GDN_(CONV|NORM)_EPI|ARC_MOE_PLAN=[^:]*): .*' "$OUT" | head -n 1 | sed -E 's/^(ARC_ATTN_PLAN=[^:]*|ARC_GDN_(CONV|NORM)_EPI|ARC_MOE_PLAN=[^:]*): //')"
  # (a MoE key asked for that no layer took: zero/gemm/strategies/expert.h moe_plan_skip's line)
  local sk; sk="$(grep -aoE 'MoE plan: .*\(not on .*' "$OUT" | sed -E 's/^MoE plan: //' | paste -sd ';' - | sed 's/;/; /g')"
  [ -n "$sk" ] && KH_NOTE="${KH_NOTE:+$KH_NOTE; }$sk"
  if grep -aq 'inferzero: does not fit' "$OUT"; then KH=nofit
  else KH="$(sha256sum "$TMP/kl.bin" 2> /dev/null | cut -c1-16)"; [ -n "$KH" ] || KH=failed; fi
  [ "$KH" != failed ] && printf '%s|%s' "$KH" "$KH_NOTE" > "$hf"
  return 0
}
# the attention's share of the profiled pass from the defaults' runs ("pp attn total;..."), means of those with a pp
kit_share() { LC_ALL=C awk -v s="$1" 'BEGIN { n = split(s, r, ";"); for (i = 1; i <= n; i++) { if (split(r[i], f, " ") < 3 || f[1] <= 0) continue
  a += f[2]; t += f[3]; k++ } if (k && t > 0) printf "%.1f %% (%.0f of %.0f ms)", 100 * a / t, a / k, t / k; else printf "-" }'; }
# A B B A at one context -> KA_A1 KA_B1 KA_B2 KA_A2 ("pp attn total"), KA_OK, KA_DRIFT, KA_WIN (both pairs' gains past
# the drift, at least 0.5 %: a quiet card's drift of 0.1 % let noise through), KA_NOFIT, KA_NOTE, KA_FAIL
kit_abba() {  # model sdef s context
  KA_NOFIT=0; KA_OK=0; KA_WIN=0; KA_DRIFT=0; KA_NOTE=""; KA_FAIL=""
  kit_run "$1" "$2" "$4"; KA_A1="$KR"; local f1="$KR_FAIL"
  [ "$KR_NOFIT" = 1 ] && { KA_NOFIT=1; return 0; }
  kit_run "$1" "$3" "$4"; KA_B1="$KR"; KA_NOTE="$KR_NOTE"; local f2="$KR_FAIL"
  kit_run "$1" "$3" "$4"; KA_B2="$KR"; local f3="$KR_FAIL"
  kit_run "$1" "$2" "$4"; KA_A2="$KR"
  read -r KA_OK KA_DRIFT KA_WIN <<< "$(LC_ALL=C awk -v a="$KA_A1" -v b="$KA_B1" -v c="$KA_B2" -v d="$KA_A2" 'BEGIN {
    split(a, A1, " "); split(b, B1, " "); split(c, B2, " "); split(d, A2, " ")
    ok = A1[1] > 0 && B1[1] > 0 && B2[1] > 0 && A2[1] > 0; dr = ok ? A2[1] / A1[1] - 1 : 0; if (dr < 0) dr = -dr
    bar = 1 + (dr > 0.005 ? dr : 0.005); w = ok && B1[1] > A1[1] * bar && B2[1] > A2[1] * bar
    printf "%d %.6f %d", ok, dr, w }')"
  [ "$KA_OK" = 1 ] || KA_FAIL="$(printf '%s\n' "$f2" "$f3" "$f1" "$KR_FAIL" | grep -m1 .)"
  return 0
}
kit_head() { printf '%-34s %8s %8s %8s %8s %9s %7s %9s %4s  %s\n' "plan (pp$1 tok/s, first pass)" A B B A "B vs A" drift "attn ms" wins "logits at 4K"; }
kit_line() {  # plan logits
  if [ "$KA_OK" != 1 ]; then printf '%-34s failed: %s\n' "$1" "${KA_NOTE:-${KA_FAIL:-no timing}}"; return; fi
  LC_ALL=C awk -v x="$1" -v lg="$2" -v a="$KA_A1" -v b="$KA_B1" -v c="$KA_B2" -v d="$KA_A2" -v dr="$KA_DRIFT" -v w="$KA_WIN" 'BEGIN {
    split(a, A1, " "); split(b, B1, " "); split(c, B2, " "); split(d, A2, " ")
    pa = (A1[1] + A2[1]) / 2; pb = (B1[1] + B2[1]) / 2; aa = (A1[2] + A2[2]) / 2; ba = (B1[2] + B2[2]) / 2
    printf "%-34s %8.1f %8.1f %8.1f %8.1f %9s %7s %9s %4s  %s\n", x, A1[1], B1[1], B2[1], A2[1],
      (pa > 0 ? sprintf("%+.1f %%", (pb / pa - 1) * 100) : ""), sprintf("%.1f %%", 100 * dr), (aa > 0 ? sprintf("%+.1f %%", (ba / aa - 1) * 100) : ""),
      (w == 1 ? "yes" : "no"), lg }'
}
# the kit's prep: each model (and mode) probed, its candidates, its defaults' 4K logits. For the expected time, from
# the probe's own lines -> E_EST "L t4 g": a run's start (the load + 3 s), a 4K prompt (4,096 / pp512's tok/s), tg128
# (128 / tg4's)
E_N=0; declare -a E_M E_BASE E_LABEL E_QSA E_ROUTE E_PLAN E_CANDS E_H0 E_EST E_GDN E_DC E_FZ
kit_prep() {  # model base label qsa kind
  local i=$E_N k; E_N=$((E_N + 1))
  E_M[$i]="$1"; E_BASE[$i]="$2"; E_LABEL[$i]="$3"; E_QSA[$i]="$4"; E_CANDS[$i]=""; E_H0[$i]=""; E_GDN[$i]=0
  attn_probe "$1" "$2" "$4"
  E_ROUTE[$i]="$A_ROUTE"; E_GDN[$i]="$A_GDN"
  # (the decode part's candidates, from the same plan line)
  dec_cands; E_DC[$i]="${D_CANDS[*]}"; E_FZ[$i]=0; [ -n "${A_V[fz]:-}" ] && E_FZ[$i]=1
  E_EST[$i]="$(LC_ALL=C awk -v l="${A_LOAD:-0}" -v r="${A_RATE:-0}" -v g="${A_TG:-0}" 'BEGIN { printf "%.1f %.1f %.1f", l / 1000 + 3, (r > 0 ? 4096 / r : 60), (g > 0 ? 128 / g : 30) }')"
  E_PLAN[$i]="$A_HPG q heads a kv head, $A_HD dims; prompt chunks $A_ROUTE ($(for k in "${!A_V[@]}"; do echo "$k ${A_V[$k]}"; done | sort | paste -sd, - | sed 's/,/, /g'))"
  { [ "$A_HPG" = 0 ] || [ -z "$A_ROUTE" ]; } && { E_ROUTE[$i]=""; return 0; }
  kit_cands "$5" "$4"; E_CANDS[$i]="${A_CANDS[*]}"
  attn_set "$2" ""; kit_hash "$1" "$AS"; E_H0[$i]="$KH"
  return 0
}
kit_model() {  # index kind
  local i=$1 m="${E_M[$1]}" c x sdef lg defs16="" defs32="" go="" fit16=1 nofit hd r1; local -a cands=() live=() list=(); declare -A KHS
  echo; echo "=== A, the attention kit: ${E_LABEL[$i]}"
  [ -n "${E_ROUTE[$i]}" ] || { echo "skipped: no attention plan lines (the model does not read ARC_ATTN_PLAN, or the build is older)"; return; }
  echo "the plan: ${E_PLAN[$i]}"
  [ "${E_H0[$i]}" = nofit ] && { echo "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return; }
  attn_set "${E_BASE[$i]}" ""; sdef="$AS"
  read -r -a cands <<< "${E_CANDS[$i]}"
  if [ ${#cands[@]} -gt 0 ]; then echo "${#cands[@]} candidates for $2: $(printf '%s  ' "${cands[@]}" | sed 's/  $//')"
  else echo "0 candidates for $2 (its shares only)"; fi
  for x in "${cands[@]}"; do
    attn_set "${E_BASE[$i]}" "$x"; kit_hash "$m" "$AS"; KHS[$x]="$KH"
    if [[ "$KH_NOTE" =~ left\ out|not\ known ]]; then echo "$x: left out: $KH_NOTE"; else live+=("$x"); fi
  done
  for c in 16384 32768; do
    if [ "$c" = 16384 ]; then list=("${live[@]}"); else read -r -a list <<< "$go"; fi
    echo
    [ "$fit16" = 1 ] || { echo "$c tokens skipped: 16384 does not fit this GPU"; continue; }
    if [ ${#list[@]} -gt 0 ]; then
      echo "--- $c tokens: A B B A, the prompt (--bench-pp $c --n 16 --prof, ARC_BENCH_RUNS=2)$([ "$c" = 16384 ] && echo "; a candidate goes on to 32K when both pairs beat the drift")"
      nofit=0; hd=0
      for x in "${list[@]}"; do
        attn_set "${E_BASE[$i]}" "$x"
        kit_abba "$m" "$sdef" "$AS" "$c"
        [ "$KA_NOFIT" = 1 ] && { nofit=1; break; }
        [ "$hd" = 1 ] || { kit_head "$c"; hd=1; }
        if [ "$c" = 16384 ]; then defs16+="$KA_A1;$KA_A2;"; else defs32+="$KA_A1;$KA_A2;"; fi
        if [ "${KHS[$x]}" = "${E_H0[$i]}" ]; then lg=same; elif [ "${KHS[$x]}" = failed ] || [ "${KHS[$x]}" = nofit ]; then lg="${KHS[$x]}"; else lg="differs: needs a KL check"; fi
        kit_line "$x" "$lg"
        [ "$c" = 16384 ] && [ "$KA_WIN" = 1 ] && go+="$x "
      done
      if [ "$nofit" = 1 ]; then echo "$c tokens skipped: the context does not fit this GPU (runz --must-fit)"; [ "$c" = 16384 ] && { go=""; fit16=0; }; continue; fi
      [ "$c" = 16384 ] && { read -r -a list <<< "$go"; if [ ${#list[@]} -gt 0 ]; then echo "to 32K: $(printf '%s  ' "${list[@]}" | sed 's/  $//')"; else echo "to 32K: none"; fi; }
    else
      # (no candidate here: an A A pair of the defaults for the share)
      echo "--- $c tokens: the defaults twice (the attention's share)"
      kit_run "$m" "$sdef" "$c"
      if [ "$KR_NOFIT" = 1 ]; then echo "$c tokens skipped: the context does not fit this GPU (runz --must-fit)"; [ "$c" = 16384 ] && fit16=0; continue; fi
      r1="$KR"; kit_run "$m" "$sdef" "$c"
      if [ "$c" = 16384 ]; then defs16+="$r1;$KR;"; else defs32+="$r1;$KR;"; fi
      echo "defaults: pp$c $(fld "$r1" 0) / $(fld "$KR" 0) tok/s"
    fi
  done
  echo
  echo "share: ${E_LABEL[$i]}: the attention kernels at 16K $(kit_share "$defs16"), at 32K $(kit_share "$defs32") of the profiled prompt pass (the defaults' runs)"
}
# ARC_GDN_CONV_EPI=1 / ARC_GDN_NORM_EPI=1 against the defaults: tg128 after a 4K prompt, A B B A, and the 4K logits
kit_gdn() {  # index [switch]
  local i=$1 m="${E_M[$1]}" sw="${2:-ARC_GDN_CONV_EPI}" sd se lg a1 b1 b2 a2 note
  echo; echo "=== A, the attention kit: $sw=1, ${E_LABEL[$i]}"
  sd="${E_BASE[$i]:+${E_BASE[$i]} }ARC_BENCH_RUNS=1"; se="$sd $sw=1"
  kit_hash "$m" "$se"; note="$KH_NOTE"
  if [ "$KH" = "${E_H0[$i]}" ]; then lg=same; elif [ "$KH" = failed ] || [ "$KH" = nofit ]; then lg="$KH"; else lg="differs (it should be bit-identical: a bug to report)"; fi
  run "$m" "$sd" --bench-pp 4096 --n 128 --must-fit
  grep -aq 'inferzero: does not fit' "$OUT" && { echo "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return 0; }
  a1="$(tg_of)"; run "$m" "$se" --bench-pp 4096 --n 128 --must-fit; b1="$(tg_of)"
  run "$m" "$se" --bench-pp 4096 --n 128 --must-fit; b2="$(tg_of)"; run "$m" "$sd" --bench-pp 4096 --n 128 --must-fit; a2="$(tg_of)"
  printf '%-34s %8s %8s %8s %8s %9s %7s %4s  %s\n' "tg128 after 4K (tok/s)" A B B A "B vs A" drift wins "logits at 4K"
  LC_ALL=C awk -v a1="${a1:-0}" -v b1="${b1:-0}" -v b2="${b2:-0}" -v a2="${a2:-0}" -v lg="$lg" -v sw="$sw" 'BEGIN {
    dr = a1 > 0 ? a2 / a1 - 1 : 0; if (dr < 0) dr = -dr; bar = 1 + (dr > 0.005 ? dr : 0.005)
    w = a1 > 0 && a2 > 0 && b1 > a1 * bar && b2 > a2 * bar; pa = (a1 + a2) / 2; pb = (b1 + b2) / 2
    printf "%-34s %8.2f %8.2f %8.2f %8.2f %9s %7s %4s  %s\n", sw "=1", a1, b1, b2, a2,
      (pa > 0 ? sprintf("%+.1f %%", (pb / pa - 1) * 100) : ""), sprintf("%.1f %%", 100 * dr), (w ? "yes" : "no"), lg }'
  [ -n "$note" ] && echo "note: $note"
  return 0
}
# --- the kit's decode part (--attn-dec alone): the precise mode's attn_fa at one token a step. Candidates: fz (the
# work-group's z size: sub-groups over the (head group, split) pairs), and fcomb / fgate where the plan line has them
# (each flipped, then both); tg128 after 512 / 4K (A B B A, --prof-gen), 32K for 4K's winners
dec_cands() {  # (after attn_probe) -> D_CANDS
  D_CANDS=(); local z k s=""; local -a fl=()
  { [ "$A_ROUTE" = attn_fa ] && [ -n "${A_V[fz]:-}" ]; } || return 0
  for z in 1 2 4 8 16; do [ "$z" = "${A_V[fz]}" ] || D_CANDS+=("fz=$z"); done
  for k in fcomb fgate; do [ -n "${A_V[$k]:-}" ] && { fl+=("$k"); D_CANDS+=("$k=$((1 - A_V[$k]))"); }; done
  if [ ${#fl[@]} = 2 ]; then for k in "${fl[@]}"; do s+="${s:+,}$k=$((1 - A_V[$k]))"; done; D_CANDS+=("$s"); fi
  return 0
}
# (ARC_GEMM_PLAN=1: the plan's lines, the decode's "T 1 -> attn_fa" one printed per candidate)
dec_set() { DS="${1:+$1 }${2:+ARC_ATTN_PLAN=$2 }ARC_GEMM_PLAN=1"; }  # base plan -> DS
# tg128 after a prompt, --prof-gen -> DR "tg attn total", DR_NOFIT, DR_PLAN, DR_NOTE, DR_FAIL
dec_run() {  # model sset context
  run "$1" "$2" --bench-pp "$3" --n 128 --prof-gen --must-fit
  DR_NOFIT=0; grep -aq 'inferzero: does not fit' "$OUT" && DR_NOFIT=1
  local tg at
  tg="$(tg_of)"
  at="$(prof_rows | LC_ALL=C awk -F '\t' '{ t += $2 } $1 == "attention" || $1 == "attn_combine" || $1 == "attn_gate_quant" { s += $2 } END { printf "%.1f %.1f", s + 0, t + 0 }')"
  DR="${tg:-0} $at"
  DR_PLAN="$(grep -aoE '\| T 1 -> attn_fa[^|]*\| [^|]*\|' "$OUT" | head -n 1 | sed -E 's/^\| T 1 -> attn_fa[^|]*\| //; s/ *\|$//')"
  DR_NOTE="$(grep -aoE 'ARC_ATTN_PLAN=[^:]*: .*' "$OUT" | head -n 1 | sed -E 's/^ARC_ATTN_PLAN=[^:]*: //')"
  DR_FAIL="$(err_of)"
}
# A B B A -> DA_A1 DA_B1 DA_B2 DA_A2 ("tg attn total"), DA_OK, DA_DRIFT, DA_WIN, DA_NOFIT, DA_NOTE, DA_PLAN, DA_FAIL
dec_abba() {  # model sdef s context
  DA_NOFIT=0; DA_OK=0; DA_WIN=0; DA_DRIFT=0; DA_NOTE=""; DA_PLAN=""; DA_FAIL=""
  dec_run "$1" "$2" "$4"; DA_A1="$DR"; DA_A1_PLAN="$DR_PLAN"; local f1="$DR_FAIL"
  [ "$DR_NOFIT" = 1 ] && { DA_NOFIT=1; return 0; }
  dec_run "$1" "$3" "$4"; DA_B1="$DR"; DA_NOTE="$DR_NOTE"; DA_PLAN="$DR_PLAN"; local f2="$DR_FAIL"
  dec_run "$1" "$3" "$4"; DA_B2="$DR"; local f3="$DR_FAIL"
  dec_run "$1" "$2" "$4"; DA_A2="$DR"
  read -r DA_OK DA_DRIFT DA_WIN <<< "$(LC_ALL=C awk -v a="$DA_A1" -v b="$DA_B1" -v c="$DA_B2" -v d="$DA_A2" 'BEGIN {
    split(a, A1, " "); split(b, B1, " "); split(c, B2, " "); split(d, A2, " ")
    ok = A1[1] > 0 && B1[1] > 0 && B2[1] > 0 && A2[1] > 0; dr = ok ? A2[1] / A1[1] - 1 : 0; if (dr < 0) dr = -dr
    bar = 1 + (dr > 0.005 ? dr : 0.005); w = ok && B1[1] > A1[1] * bar && B2[1] > A2[1] * bar
    printf "%d %.6f %d", ok, dr, w }')"
  [ "$DA_OK" = 1 ] || DA_FAIL="$(printf '%s\n' "$f2" "$f3" "$f1" "$DR_FAIL" | grep -m1 .)"
  return 0
}
dec_model() {  # index
  local i=$1 m="${E_M[$1]}" c x sdef lg go="" hd nofit shown=0; local -a cands=() live=() list=() ctx=(512 4096 32768); declare -A KHS
  echo; echo "=== A, the attention kit's decode part: ${E_LABEL[$i]}"
  [ "${E_ROUTE[$i]}" = attn_fa ] || { echo "skipped: not the precise mode's float attention (attn_fa)"; return 0; }
  [ "${E_FZ[$i]}" = 1 ] || { echo "skipped: the plan line has no fz key (an older build)"; return 0; }
  [ "${E_H0[$i]}" = nofit ] && { echo "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return 0; }
  dec_set "${E_BASE[$i]}" ""; sdef="$DS"
  [ "$QUICK" = 1 ] && ctx=(512 4096)
  read -r -a cands <<< "${E_DC[$i]}"
  echo "${#cands[@]} candidates: $(printf '%s  ' "${cands[@]}" | sed 's/  $//')"
  for x in "${cands[@]}"; do
    attn_set "${E_BASE[$i]}" "$x"; kit_hash "$m" "$AS"; KHS[$x]="$KH"
    if [[ "$KH_NOTE" =~ left\ out|not\ known ]]; then echo "$x: left out: $KH_NOTE"; else live+=("$x"); fi
  done
  for c in "${ctx[@]}"; do
    if [ "$c" = 32768 ]; then read -r -a list <<< "$go"; else list=(${live[@]+"${live[@]}"}); fi
    echo
    if [ ${#list[@]} = 0 ]; then echo "--- tg128 after $c tokens: $([ "$c" = 32768 ] && echo "no candidate beat the drift at 4K" || echo "no candidate")"; continue; fi
    echo "--- tg128 after $c tokens: A B B A (--bench-pp $c --n 128 --prof-gen)$([ "$c" = 4096 ] && [ "${#ctx[@]}" = 3 ] && echo "; a candidate goes on to 32K when both pairs beat the drift")"
    hd=0; nofit=0
    for x in "${list[@]}"; do
      dec_set "${E_BASE[$i]}" "$x"
      dec_abba "$m" "$sdef" "$DS" "$c"
      [ "$DA_NOFIT" = 1 ] && { nofit=1; break; }
      [ "$shown" = 0 ] && [ -n "$DA_A1_PLAN" ] && { echo "the defaults' decode plan: $DA_A1_PLAN"; shown=1; }
      [ "$hd" = 1 ] || { printf '%-34s %8s %8s %8s %8s %9s %7s %9s %4s  %s\n' "plan (tg128 tok/s)" A B B A "B vs A" drift "attn ms" wins "logits at 4K"; hd=1; }
      if [ "${KHS[$x]}" = "${E_H0[$i]}" ]; then lg=same; elif [ "${KHS[$x]}" = failed ] || [ "${KHS[$x]}" = nofit ]; then lg="${KHS[$x]}"; else lg="differs: needs a KL check"; fi
      if [ "$DA_OK" != 1 ]; then printf '%-34s failed: %s\n' "$x" "${DA_NOTE:-${DA_FAIL:-no timing}}"; continue; fi
      LC_ALL=C awk -v x="$x" -v lg="$lg" -v a="$DA_A1" -v b="$DA_B1" -v c="$DA_B2" -v d="$DA_A2" -v dr="$DA_DRIFT" -v w="$DA_WIN" 'BEGIN {
        split(a, A1, " "); split(b, B1, " "); split(c, B2, " "); split(d, A2, " ")
        pa = (A1[1] + A2[1]) / 2; pb = (B1[1] + B2[1]) / 2; aa = (A1[2] + A2[2]) / 2; ba = (B1[2] + B2[2]) / 2
        printf "%-34s %8.2f %8.2f %8.2f %8.2f %9s %7s %9s %4s  %s\n", x, A1[1], B1[1], B2[1], A2[1],
          (pa > 0 ? sprintf("%+.1f %%", (pb / pa - 1) * 100) : ""), sprintf("%.1f %%", 100 * dr), (aa > 0 ? sprintf("%+.1f %%", (ba / aa - 1) * 100) : ""),
          (w == 1 ? "yes" : "no"), lg }'
      printf '%-34s its plan: %s\n' "" "${DA_PLAN:-(no plan line)}"
      [ "$c" = 4096 ] && [ "$DA_WIN" = 1 ] && go+="$x "
    done
    if [ "$nofit" = 1 ]; then echo "$c tokens skipped: the context does not fit this GPU (runz --must-fit)"; [ "$c" = 4096 ] && go=""; continue; fi
    if [ "$c" = 4096 ] && [ "${#ctx[@]}" = 3 ]; then read -r -a list <<< "$go"; if [ ${#list[@]} -gt 0 ]; then echo "to 32K: $(printf '%s  ' "${list[@]}" | sed 's/  $//')"; else echo "to 32K: none"; fi; fi
  done
  return 0
}
# --- the MoE layer's one-token part (--moe-dec; docs/plan-b60-generation.md step 2): the keys of ARC_MOE_PLAN
# (zero/gemm/moe_plan.h), each flipped from the kind's default, then all flipped where there are several; tg128 after
# 512 / 4K (A B B A, --prof-gen, ARC_LAUNCH_STATS=1): tok/s, the MoE kernels' ms, the launches a token
mdec_keys() {  # ("MoE plan: qin 0 ...", ARC_GEMM_PLAN=1's line, in $OUT) -> MK_KEYS MK_VALS (in their order)
  local l; local -a t; MK_KEYS=(); MK_VALS=()
  l="$(grep -aoE 'MoE plan: .*' "$OUT" | grep -v '(not on ' | head -n 1 | sed -E 's/^MoE plan: //')"
  read -r -a t <<< "$l"
  # (the one-token keys only, 0 / 1: the prompt's slab keys are not this sweep's)
  local k; for ((k = 0; k + 1 < ${#t[@]}; k += 2)); do
    [[ "${t[$((k + 1))]}" =~ ^[01]$ && "${t[$k]}" != slab* ]] &&
      { MK_KEYS+=("${t[$k]}"); MK_VALS+=("${t[$((k + 1))]}"); }
  done
  return 0
}
mdec_cands() {  # (after mdec_keys) -> M_CANDS
  M_CANDS=(); local k s=""
  for ((k = 0; k < ${#MK_KEYS[@]}; k++)); do M_CANDS+=("${MK_KEYS[$k]}=$((1 - MK_VALS[$k]))"); s+="${s:+,}${MK_KEYS[$k]}=$((1 - MK_VALS[$k]))"; done
  [ ${#MK_KEYS[@]} -gt 1 ] && M_CANDS+=("$s")
  return 0
}
mdec_set() { MS="${1:+$1 }${2:+ARC_MOE_PLAN=$2 }ARC_GEMM_PLAN=1 ARC_LAUNCH_STATS=1"; }  # base plan -> MS
# tg128 after a prompt, --prof-gen -> MR "tg moe launches", MR_NOFIT, MR_PLAN, MR_NOTE, MR_FAIL
mdec_run() {  # model sset context
  run "$1" "$2" --bench-pp "$3" --n 128 --prof-gen --must-fit
  MR_NOFIT=0; grep -aq 'inferzero: does not fit' "$OUT" && MR_NOFIT=1
  local tg ms ln
  tg="$(tg_of)"
  ms="$(prof_rows | LC_ALL=C awk -F '\t' '$1 ~ /^(moe_route|moe_gateup|moe_quant|swiglu_quant|gemm_down_sh|moe_down|moe_combine)$/ { s += $2 } END { printf "%.1f", s + 0 }')"
  ln="$(grep -aoE 'launches: [0-9.]+ per token' "$OUT" | tail -n 1 | grep -oE '[0-9.]+')"
  MR="${tg:-0} $ms ${ln:-0}"
  MR_PLAN="$(grep -aoE 'MoE plan: .*' "$OUT" | sed -E 's/^MoE plan: //' | paste -sd ';' - | sed 's/;/; /g')"
  MR_NOTE="$(grep -aoE 'ARC_MOE_PLAN=[^:]*: .*' "$OUT" | head -n 1 | sed -E 's/^ARC_MOE_PLAN=[^:]*: //')"
  MR_FAIL="$(err_of)"
}
mdec_abba() {  # model sdef s context -> MA_A1 MA_B1 MA_B2 MA_A2, MA_OK, MA_DRIFT, MA_WIN, MA_NOFIT, MA_NOTE, MA_PLAN, MA_FAIL
  MA_NOFIT=0; MA_OK=0; MA_WIN=0; MA_DRIFT=0; MA_NOTE=""; MA_PLAN=""; MA_FAIL=""
  mdec_run "$1" "$2" "$4"; MA_A1="$MR"; local f1="$MR_FAIL"
  [ "$MR_NOFIT" = 1 ] && { MA_NOFIT=1; return 0; }
  mdec_run "$1" "$3" "$4"; MA_B1="$MR"; MA_NOTE="$MR_NOTE"; MA_PLAN="$MR_PLAN"; local f2="$MR_FAIL"
  mdec_run "$1" "$3" "$4"; MA_B2="$MR"; local f3="$MR_FAIL"
  mdec_run "$1" "$2" "$4"; MA_A2="$MR"
  read -r MA_OK MA_DRIFT MA_WIN <<< "$(LC_ALL=C awk -v a="$MA_A1" -v b="$MA_B1" -v c="$MA_B2" -v d="$MA_A2" 'BEGIN {
    split(a, A1, " "); split(b, B1, " "); split(c, B2, " "); split(d, A2, " ")
    ok = A1[1] > 0 && B1[1] > 0 && B2[1] > 0 && A2[1] > 0; dr = ok ? A2[1] / A1[1] - 1 : 0; if (dr < 0) dr = -dr
    bar = 1 + (dr > 0.005 ? dr : 0.005); w = ok && B1[1] > A1[1] * bar && B2[1] > A2[1] * bar
    printf "%d %.6f %d", ok, dr, w }')"
  [ "$MA_OK" = 1 ] || MA_FAIL="$(printf '%s\n' "$f2" "$f3" "$f1" "$MR_FAIL" | grep -m1 .)"
  return 0
}
mdec_model() {  # index
  local i=$1 m="${E_M[$1]}" c x sdef lg h0 nofit k; local -a cands=() live=() ctx=(512 4096); declare -A KHS
  echo; echo "=== A, the MoE layer's one-token part: ${E_LABEL[$i]}"
  [ "${E_H0[$i]}" = nofit ] && { echo "skipped: a 4,096-token context does not fit this GPU (runz --must-fit)"; return 0; }
  mdec_set "${E_BASE[$i]}" ""; sdef="$MS"
  # (the kind's defaults from a short run's plan line)
  run "$m" "$sdef" --bench-pp 64 --n 4 --must-fit
  mdec_keys
  [ ${#MK_KEYS[@]} -gt 0 ] || { echo "skipped: no 'MoE plan' line (not a MoE model, or an older build)"; return 0; }
  echo "the defaults' MoE plan: $(for ((k = 0; k < ${#MK_KEYS[@]}; k++)); do printf '%s %s ' "${MK_KEYS[$k]}" "${MK_VALS[$k]}"; done | sed 's/ $//')"
  mdec_cands; cands=("${M_CANDS[@]}")
  echo "${#cands[@]} candidates: $(printf '%s  ' "${cands[@]}" | sed 's/  $//')"
  kit_hash "$m" "$sdef"; h0="$KH"
  for x in "${cands[@]}"; do
    mdec_set "${E_BASE[$i]}" "$x"; kit_hash "$m" "$MS"; KHS[$x]="$KH"
    if [[ "$KH_NOTE" =~ left\ out|not\ known ]]; then echo "$x: left out: $KH_NOTE"; else [ -n "$KH_NOTE" ] && echo "$x: $KH_NOTE"; live+=("$x"); fi
  done
  [ "$QUICK" = 1 ] && ctx=(512)
  for c in "${ctx[@]}"; do
    echo
    [ ${#live[@]} -gt 0 ] || { echo "--- tg128 after $c tokens: no candidate"; continue; }
    echo "--- tg128 after $c tokens: A B B A (--bench-pp $c --n 128 --prof-gen, ARC_LAUNCH_STATS=1)"
    printf '%-26s %8s %8s %8s %8s %9s %7s %9s %9s %4s  %s\n' "plan (tg128 tok/s)" A B B A "B vs A" drift "MoE ms" launches wins "logits at 4K"
    nofit=0
    for x in "${live[@]}"; do
      mdec_set "${E_BASE[$i]}" "$x"
      mdec_abba "$m" "$sdef" "$MS" "$c"
      [ "$MA_NOFIT" = 1 ] && { nofit=1; break; }
      if [ "${KHS[$x]}" = "$h0" ]; then lg=same; elif [ "${KHS[$x]}" = failed ] || [ "${KHS[$x]}" = nofit ]; then lg="${KHS[$x]}"; else lg="differs: needs a KL check"; fi
      if [ "$MA_OK" != 1 ]; then printf '%-26s failed: %s\n' "$x" "${MA_NOTE:-${MA_FAIL:-no timing}}"; continue; fi
      LC_ALL=C awk -v x="$x" -v lg="$lg" -v a="$MA_A1" -v b="$MA_B1" -v c="$MA_B2" -v d="$MA_A2" -v dr="$MA_DRIFT" -v w="$MA_WIN" 'BEGIN {
        split(a, A1, " "); split(b, B1, " "); split(c, B2, " "); split(d, A2, " ")
        pa = (A1[1] + A2[1]) / 2; pb = (B1[1] + B2[1]) / 2; am = (A1[2] + A2[2]) / 2; bm = (B1[2] + B2[2]) / 2; al = (A1[3] + A2[3]) / 2; bl = (B1[3] + B2[3]) / 2
        printf "%-26s %8.2f %8.2f %8.2f %8.2f %9s %7s %9s %9s %4s  %s\n", x, A1[1], B1[1], B2[1], A2[1],
          (pa > 0 ? sprintf("%+.1f %%", (pb / pa - 1) * 100) : ""), sprintf("%.1f %%", 100 * dr), (am > 0 ? sprintf("%+.1f %%", (bm / am - 1) * 100) : ""),
          (bl - al > 0 ? sprintf("+%.0f", bl - al) : sprintf("%.0f", bl - al)), (w == 1 ? "yes" : "no"), lg }'
      printf '%-26s its plan: %s\n' "" "${MA_PLAN:-(no plan line)}"
    done
    [ "$nofit" = 1 ] && echo "$c tokens skipped: the context does not fit this GPU (runz --must-fit)"
  done
  return 0
}
attn_kit() {  # kind
  local i j tot per32 nc ok dup alone=""; local -a gd=() cs de=() me=()
  [ "$ATTN_DEC" = 1 ] && alone="--attn-dec"; [ "$MOE_DEC" = 1 ] && alone="${alone:+$alone }--moe-dec"
  echo; echo "=== A, the attention kit ($([ -n "$alone" ] && echo "$alone, alone" || echo "--attn-kit")): GPU kind $1"
  phase_start "A kit" 1
  [ -n "$MODEL" ] && [ -z "$alone" ] && kit_prep "$MODEL" "" "$(basename -- "$MODEL"), the defaults" 0 "$1"
  if [ -n "$MOE_MODEL" ]; then
    kit_prep "$MOE_MODEL" "" "$(basename -- "$MOE_MODEL"), the defaults" 0 "$1"
    # (the fast mode: the kit's own share, and --moe-dec's second mode)
    [ "${E_ROUTE[$((E_N - 1))]}" = attn_fa ] && { [ -z "$alone" ] || [ "$MOE_DEC" = 1 ]; } && kit_prep "$MOE_MODEL" "ARC_FN_PRECISE=0" "$(basename -- "$MOE_MODEL"), the fast mode (ARC_FN_PRECISE=0)" 1 "$1"
  fi
  for ((i = 0; i < E_N; i++)); do [ "${E_ROUTE[$i]}" = attn_fa ] && [ "${E_QSA[$i]}" = 0 ] && de+=("$i"); done
  # (--moe-dec: --moe-model in each of its modes)
  for ((i = 0; i < E_N; i++)); do [ "${E_M[$i]}" = "$MOE_MODEL" ] && me+=("$i"); done
  if [ -n "$alone" ]; then
    [ "$ATTN_DEC" = 1 ] && [ ${#de[@]} = 0 ] && echo "--attn-dec skipped: it needs --moe-model with a precise mode (Qwen4 / Flash Next; attn_fa in its plan)"
    [ "$MOE_DEC" = 1 ] && [ ${#me[@]} = 0 ] && echo "--moe-dec skipped: it needs --moe-model"
    read -r tot per32 <<< "$( { [ "$ATTN_DEC" = 1 ] && for j in "${de[@]}"; do read -r -a cs <<< "${E_DC[$j]}"; echo "a ${#cs[@]} ${E_EST[$j]}"; done
        [ "$MOE_DEC" = 1 ] && for j in "${me[@]}"; do echo "m 1 ${E_EST[$j]}"; done; } |
      LC_ALL=C awk -v q="$QUICK" '{ L = $3; t4 = $4; g = $5
        if ($1 == "a") { tot += $2 * (2 * L + 1.25 * t4 + 4 * (2 * L + 1.125 * t4 + 4 * g)); p4 = 4 * (L + 10 * t4 + 2 * g); if (p4 > p) p = p4 }
        else { tot += 3 * L + 2.5 * t4 + 4 * (2 * L + 0.25 * t4 + 2 * g); if (q != 1) tot += 4 * (L + 1.125 * t4 + 2 * g) } }
        END { printf "%d %d", tot, p }')"
    echo "expected time: ~$(fmt_t "${tot:-0}")$([ "$ATTN_DEC" = 1 ] && [ ${#de[@]} -gt 0 ] && [ "$QUICK" != 1 ] && echo ", plus ~$(fmt_t "${per32:-0}") for each attention candidate that goes on to 32K")"
    if [ "$ATTN_DEC" = 1 ]; then for j in "${de[@]}"; do dec_model "$j"; done; fi
    if [ "$MOE_DEC" = 1 ]; then for j in "${me[@]}"; do mdec_model "$j"; done; fi
    return 0
  fi
  # (the GDN epi per DeltaNet model, never in the precise mode: its two-pass activations keep the separate gdn_conv)
  for ((i = 0; i < E_N; i++)); do
    { [ "${E_GDN[$i]}" = 1 ] && [ -n "${E_ROUTE[$i]}" ] && [ "${E_ROUTE[$i]}" != attn_fa ]; } || continue
    dup=0; for j in "${gd[@]}"; do [ "${E_M[$j]}" = "${E_M[$i]}" ] && dup=1; done
    [ "$dup" = 0 ] && gd+=("$i")
  done
  # the expected time: a 16K prompt pass ~4.5x the 4K's, a 32K one ~10x (the laptop's 27B and 35B-A3B: 3.8-4.7x,
  # 8.4-11.3x); a run's start and its warm-up (a 512 prompt) where a setting is new
  read -r tot per32 nc <<< "$( { for ((i = 0; i < E_N; i++)); do read -r -a cs <<< "${E_CANDS[$i]}"
        echo "${E_ROUTE[$i]:--} ${#cs[@]} ${E_EST[$i]} 0"; done
      for j in "${gd[@]}"; do echo "gdn 0 ${E_EST[$j]} 1"; done
      for j in "${de[@]}"; do read -r -a cs <<< "${E_DC[$j]}"; echo "dec ${#cs[@]} ${E_EST[$j]} 2"; done; } |
    LC_ALL=C awk '{ L = $3; t4 = $4; w = L + t4 / 8; r16 = L + 9 * t4; r32 = L + 20 * t4
      if ($6 == 1) { tot += 2 * (2 * w + L + t4 + 4 * (L + t4 + $5)); next }
      # (the decode part: each candidate 4K logits, then tg128 twice a run (--prof-gen) after 512 and 4K, A B B A)
      if ($6 == 2) { tot += $2 * (2 * L + 1.25 * t4 + 4 * (2 * L + 1.125 * t4 + 4 * $5)); q = 4 * (L + 10 * t4 + 2 * $5); if (q > p) p = q; nc += $2; next }
      if ($1 == "-") next
      tot += $2 * (w + L + t4 + 4 * r16); if (!$2) tot += 2 * r16; tot += 2 * r32; if (4 * r32 > p) p = 4 * r32; nc += $2 }
      END { printf "%d %d %d", tot, p, nc }')"
  echo "expected time: ~$(fmt_t "$tot") ($nc candidates in $E_N model / mode parts$([ "$nc" -gt 0 ] && echo ", plus ~$(fmt_t "$per32") for each candidate that goes on to 32K"))"
  for ((i = 0; i < E_N; i++)); do kit_model "$i" "$1"; done
  for j in "${gd[@]}"; do kit_gdn "$j" ARC_GDN_CONV_EPI; kit_gdn "$j" ARC_GDN_NORM_EPI; done
  for j in "${de[@]}"; do dec_model "$j"; done
}
attn_avg() { LC_ALL=C awk -v a="$1" -v b="$2" 'BEGIN { split(a, x, " "); split(b, y, " ")
  printf "%.1f %.1f %.2f", (x[1] + y[1]) / 2, (x[2] + y[2]) / 2, (x[3] + y[3]) / 2 }'; }
fld() { local -a f; read -r -a f <<< "$1"; echo "${f[$2]}"; }  # "pp attn tg" index
attn_sweep() {  # model base label qsa
  local model="$1" base="$2" c x s i h lg secs=0 t0 dt saved=0 runs_per=1
  echo; echo "=== A. the attention at depth: $3"
  phase_start "A" 1
  attn_probe "$model" "$base" "$4"
  if [ "$A_HPG" = 0 ] || [ -z "$A_ROUTE" ]; then echo "skipped: no attention plan lines (the model does not read ARC_ATTN_PLAN, or the build is older)"; return; fi
  ATTN_FA=0; [ "$A_ROUTE" = attn_fa ] && ATTN_FA=1
  attn_cands "$4"
  local vtxt dtxt k
  vtxt="$(for k in "${!A_V[@]}"; do echo "$k ${A_V[$k]}"; done | sort | paste -sd, - | sed 's/,/, /g')"
  if [ -n "$A_DEC" ]; then read -r -a x <<< "$A_DEC"; dtxt="decode split sg ${x[0]} smax ${x[1]} grf ${x[2]} kw8 ${x[3]} len ${x[4]}"
  else dtxt="decode through $A_ROUTE"; fi
  echo "the plan: $A_HPG q heads a kv head, $A_HD dims; prompt chunks $A_ROUTE ($vtxt); $dtxt"
  echo "${#A_CANDS[@]} candidates at $(printf '%s / ' "${ATTN_CTX[@]}" | sed 's| / $||') tokens$([ "$ATTN_ABBA" = 1 ] && echo ", each as defaults, it, it, defaults"): ${A_CANDS[*]}"
  [ "$ATTN_ABBA" = 1 ] && runs_per=4
  phase_start "A" $((${#ATTN_CTX[@]} * (3 + ${#A_CANDS[@]} * (runs_per + 1))))
  # the defaults at every context first, timed for the expected time
  declare -A D0 DH D1 RR HH DD
  attn_set "$base" ""; local sdef="$AS"
  for c in "${ATTN_CTX[@]}"; do
    t0=$SECONDS
    attn_run "$model" "$sdef" "$c"; D0[$c]="$AR"; attn_hash "$model" "$sdef" "$c"; DH[$c]="$H"
    dt=$((SECONDS - t0)); secs=$((secs + dt)); [ "$dt" -lt 2 ] && saved=1
  done
  if [ "$saved" = 0 ]; then
    echo "expected time: ~$(fmt_t "$(LC_ALL=C awk -v s="$secs" -v n="${#A_CANDS[@]}" -v r="$runs_per" 'BEGIN { printf "%d", s * (n * (1 + r / 2) + 1) }')") ($((2 * ${#ATTN_CTX[@]})) runs of the defaults took $secs s; each candidate costs about as much$([ "$ATTN_ABBA" = 1 ] && echo ", with its defaults twice"))"
  fi
  local a1 a2 b1 b2
  for c in "${ATTN_CTX[@]}"; do
    for x in "${A_CANDS[@]}"; do
      attn_set "$base" "$x"; s="$AS"
      if [ "$ATTN_ABBA" = 1 ]; then
        attn_run "$model" "$sdef" "$c"; a1="$AR"; attn_run "$model" "$s" "$c"; b1="$AR"; local note="$AR_NOTE"
        attn_run "$model" "$s" "$c"; b2="$AR"; attn_run "$model" "$sdef" "$c"; a2="$AR"
        RR["$x|$c"]="$(attn_avg "$b1" "$b2")"; DD["$x|$c"]="$(attn_avg "$a1" "$a2")"; AR_NOTE="$note"
      else attn_run "$model" "$s" "$c"; RR["$x|$c"]="$AR"; DD["$x|$c"]="${D0[$c]}"; fi
      if [[ "$AR_NOTE" =~ left\ out|not\ known ]]; then HH["$x|$c"]="-|$AR_NOTE"; else attn_hash "$model" "$s" "$c"; HH["$x|$c"]="$H"; fi
    done
  done
  for c in "${ATTN_CTX[@]}"; do attn_run "$model" "$sdef" "$c"; D1[$c]="$AR"; done
  local q b bp bpv btv bt pbar tbar same kl
  for c in "${ATTN_CTX[@]}"; do
    echo
    echo "--- A at $c tokens: the prompt (tok/s, the first pass), its attention kernels (ms, the profiled pass), tg256 at that depth, the logits$([ "$ATTN_ABBA" = 1 ] && echo "; each change against its own defaults' pair")"
    printf '%-36s %18s %18s %16s   %s\n' plan "pp$c" "attention ms" tg256 logits
    printf '%-36s %18s %18s %16s   %s\n' defaults "$(fld "${D0[$c]}" 0)" "$(fld "${D0[$c]}" 1)" "$(fld "${D0[$c]}" 2)" "${DH[$c]}"
    bp=""; bpv=0; bt=""; btv=0; kl=""
    for x in "${A_CANDS[@]}"; do
      q="${RR["$x|$c"]}"; b="${DD["$x|$c"]}"; h="${HH["$x|$c"]}"
      same=0; [ "$h" = "${DH[$c]}" ] && same=1
      if [[ "$h" == "-|"* ]]; then lg="left out: ${h#-|}"; elif [ "$same" = 1 ]; then lg=same; elif [ "$h" = failed ]; then lg=failed; else lg="differs: needs a KL check"; fi
      printf '%-36s %18s %18s %16s   %s\n' "$x" "$(fld "$q" 0) $(pct "$(fld "$q" 0)" "$(fld "$b" 0)")" "$(fld "$q" 1) $(pct "$(fld "$q" 1)" "$(fld "$b" 1)")" \
        "$(fld "$q" 2) $(pct "$(fld "$q" 2)" "$(fld "$b" 2)")" "$lg"
      [[ "$h" == "-|"* ]] || [ "$h" = failed ] && continue
      if [ "$ATTN_ABBA" = 1 ]; then pbar="$(fld "$b" 0)"; tbar="$(fld "$b" 2)"
      else
        pbar="$(fld "${D0[$c]}" 0)"; gt "$(fld "${D1[$c]}" 0)" "$pbar" && pbar="$(fld "${D1[$c]}" 0)"
        tbar="$(fld "${D0[$c]}" 2)"; gt "$(fld "${D1[$c]}" 2)" "$tbar" && tbar="$(fld "${D1[$c]}" 2)"
      fi
      pbar="$(LC_ALL=C awk -v b="$pbar" 'BEGIN { print b * 1.02 }')"; tbar="$(LC_ALL=C awk -v b="$tbar" 'BEGIN { print b * 1.02 }')"
      if { gt "$(fld "$q" 0)" "$pbar" || gt "$(fld "$q" 2)" "$tbar"; } && [ "$same" = 0 ]; then kl+="  $x"; continue; fi
      [ "$same" = 1 ] && gt "$(fld "$q" 0)" "$pbar" && gt "$(fld "$q" 0)" "$bpv" && { bpv="$(fld "$q" 0)"; bp="$x"; }
      [ "$same" = 1 ] && gt "$(fld "$q" 2)" "$tbar" && gt "$(fld "$q" 2)" "$btv" && { btv="$(fld "$q" 2)"; bt="$x"; }
    done
    printf '%-36s %18s %18s %16s\n' "defaults again (drift)" "$(fld "${D1[$c]}" 0) $(pct "$(fld "${D1[$c]}" 0)" "$(fld "${D0[$c]}" 0)")" \
      "$(fld "${D1[$c]}" 1) $(pct "$(fld "${D1[$c]}" 1)" "$(fld "${D0[$c]}" 1)")" "$(fld "${D1[$c]}" 2) $(pct "$(fld "${D1[$c]}" 2)" "$(fld "${D0[$c]}" 2)")"
    if [ -n "$bp" ]; then echo "pp$c: ARC_ATTN_PLAN=$bp $(pct "$bpv" "$(fld "${D0[$c]}" 0)")"; else echo "pp$c: the defaults (no plan 2 % faster with the same logits)"; fi
    if [ -n "$bt" ]; then echo "tg256 at $c: ARC_ATTN_PLAN=$bt $(pct "$btv" "$(fld "${D0[$c]}" 2)")"; else echo "tg256 at $c: the defaults (no plan 2 % faster with the same logits)"; fi
    [ -n "$kl" ] && echo "faster with other logits (a KL check first):$kl"
  done
  return 0
}

# --- X: every gemm_xw8 form (bin/xw_peak --all), then its winners in the model at each context
xw_all() {  # model
  local model="$1" xp="$ROOT/bin/xw_peak" envf="$STATE/xw_env.txt" rep="$STATE/xw_report.txt" c s l i
  echo; echo "=== X. every form of the XMX prompt GEMM (gemm_xw8 on 8 lanes, gemm_xw on 16) (bin/xw_peak --all), then the best in the model at each context"
  [ -x "$xp" ] || { echo "skipped: bin/xw_peak not found (./build.sh xw_peak)"; return; }
  ctx_values "$model"; [ -n "$MAX_NOTE" ] && { echo "$MAX_NOTE"; MAX_NOTE=""; }
  local ms; ms="$(for c in "${CV[@]}"; do [ "$c" -gt 4096 ] && echo 4096 || echo $((c / 32 * 32)); done | sort -n -u | paste -sd, -)"
  if [ ! -f "$rep" ]; then
    rm -f "$envf"  # (an interrupted xw_peak may have left part of it)
    phase_start "X" 1; progress "xw_peak --all (its own progress bar)"; progress_done
    # (its progress bar on the terminal through stderr; the report through stdout into the results)
    # shellcheck disable=SC2086
    if ! "$xp" --all --ms "$ms" --kernels "$ROOT/zero/kernels" --env-out "$envf" $XW_ARGS > "$TMP/xw.txt" || [ ! -f "$envf" ]; then
      cat "$TMP/xw.txt"; echo "xw_peak --all failed: X stops here"; return
    fi
    cp "$TMP/xw.txt" "$rep"
  fi
  cat "$rep"
  # (each winner's switches, the 3 best per chunk size, once each)
  local -a SETS=() NAMES=()
  local m p t rest
  while read -r m p t rest; do
    [ -n "$rest" ] || continue
    [[ " ${SETS[*]} " == *" $rest "* ]] && continue
    SETS+=("$rest"); NAMES+=("x${#SETS[@]} (#$p at $m tokens)")
  done < "$envf"
  [ ${#SETS[@]} -gt 0 ] || { echo "(no winner in $envf)"; return; }
  phase_start "X" $((1 + ${#SETS[@]} + ${#CV[@]} * (${#SETS[@]} + 2)))
  echo "--- X. the winners in the model: prompt tok/s at each context (the defaults first and last); logits against the defaults"
  local ref; hash_of "$model" ""; ref="$H"
  local -a HS=()
  for ((i = 0; i < ${#SETS[@]}; i++)); do hash_of "$model" "${SETS[$i]}"; [ "$H" = "$ref" ] && HS+=("same") || HS+=("differs ($H)"); done
  declare -A RR D0 D1
  for c in "${CV[@]}"; do
    pp_at "$model" "" "$c"; D0[$c]="$R"
    for ((i = 0; i < ${#SETS[@]}; i++)); do pp_at "$model" "${SETS[$i]}" "$c"; RR["$i|$c"]="$R"; done
    pp_at "$model" "" "$c"; D1[$c]="$R"
  done
  local out; out="$(printf '%-26s' form)"; for c in "${CV[@]}"; do out+="$(printf ' %18s' "pp$c")"; done; echo "$out   logits"
  out="$(printf '%-26s' defaults)"; for c in "${CV[@]}"; do out+="$(printf ' %18s' "${D0[$c]}")"; done; echo "$out"
  for ((i = 0; i < ${#SETS[@]}; i++)); do
    out="$(printf '%-26s' "${NAMES[$i]}")"
    for c in "${CV[@]}"; do out+="$(printf ' %18s' "${RR["$i|$c"]} $(pct "${RR["$i|$c"]}" "${D0[$c]}")")"; done
    echo "$out   ${HS[$i]}"
  done
  out="$(printf '%-26s' "defaults again (drift)")"; for c in "${CV[@]}"; do out+="$(printf ' %18s' "${D1[$c]} $(pct "${D1[$c]}" "${D0[$c]}")")"; done; echo "$out"
  for c in "${CV[@]}"; do
    # (the bar is 2 % over the defaults, then the fastest form past it: a form had to beat the best one so far by 2 %,
    #  so a later, faster one was not named; skipzx-lab's B60, issue #57)
    local b=-1 bv=0 base="${D0[$c]}" thr; ge "${D1[$c]}" "$base" && base="${D1[$c]}"
    thr="$(LC_ALL=C awk -v b="$base" 'BEGIN { print b * 1.02 }')"
    for ((i = 0; i < ${#SETS[@]}; i++)); do
      [ "${HS[$i]}" = same ] && ge "${RR["$i|$c"]}" "$thr" && ge "${RR["$i|$c"]}" "$bv" && { bv="${RR["$i|$c"]}"; b=$i; }
    done
    if [ "$b" -ge 0 ]; then echo "pp$c: ${NAMES[$b]} $(pct "$bv" "${D0[$c]}"): ${SETS[$b]}"
    else echo "pp$c: the defaults (no form 2 % faster with the same logits)"; fi
  done
  for ((i = 0; i < ${#SETS[@]}; i++)); do echo "  ${NAMES[$i]%% *}: ${SETS[$i]}"; done
}

# --- D: drafting, on a coding question (Qwen chat format, thinking off: the answer starts at once)
QUESTION="$TMP/question.txt"
printf '%s' $'<|im_start|>user\nWrite a Python module with a class LRUCache (get, put, a capacity, O(1) operations using '\
$'a dict and a doubly linked list), docstrings, and unit tests with unittest.<|im_end|>\n<|im_start|>assistant\n'\
$'<think>\n\n</think>\n\n' > "$QUESTION"
gen_tps() { grep -aoE 'generation: [0-9]+ tokens in [0-9.]+ ms \([0-9.]+ t/s\)' "$OUT" | tail -n 1 | grep -oE '[0-9.]+ t/s' | cut -d' ' -f1; }
text_hash() { awk '/^----- text -----$/ { on = 1; next } /^----------------$/ { on = 0 } on' "$OUT" | sha256sum | cut -c1-12; }
drafting() {  # model
  local model="$1" ref t h d
  echo; echo "=== D. drafting: one coding question, 256 tokens, the best of 2 runs (tok/s); every text against plain"
  local nd=8; [ -n "$DFLASH" ] && nd=10
  phase_start "D" $((nd * 2))
  local -a RUNS=("plain|" "mtp (default drafts)|--mtp")
  for d in 2 3 4 5 6 7; do RUNS+=("mtp, $d drafts|--mtp --mtp-drafts $d"); done
  [ -n "$DFLASH" ] && RUNS+=("dflash (auto)|--dflash $DFLASH --draft auto" "dflash only|--dflash $DFLASH --draft dflash")
  ref=""
  for x in "${RUNS[@]}"; do
    local name="${x%%|*}" args="${x#*|}" best=0
    for rep in 1 2; do
      # shellcheck disable=SC2086
      run "$model" "" --text-file "$QUESTION" --n 256 --show $args
      t="$(gen_tps)"; [ -n "$t" ] || t=0
      LC_ALL=C awk -v a="$t" -v b="$best" 'BEGIN { exit !(a > b) }' && best="$t"
    done
    h="$(text_hash)"; [ -z "$ref" ] && ref="$h"
    local acc; acc="$(grep -aoE 'MTP: [0-9]+ drafts, [0-9]+ accepted \([0-9.]+ %\)' "$OUT" | tail -n 1)"
    printf '%-24s %8s tok/s  %-9s %s%s\n' "$name" "$best" "$( [ "$name" = plain ] && echo "" || pct "$best" "$PLAIN_TPS" )" \
      "$( [ "$h" = "$ref" ] && echo "same text" || echo "TEXT DIFFERS from plain" )" "${acc:+; $acc}"
    [ "$name" = plain ] && PLAIN_TPS="$best"
  done
}
PLAIN_TPS=0

# --- T: the XMX tile per GEMM kind
tiles() {  # model
  local model="$1" r i j N name e
  local -a SETS
  if [ "$LANES8" = 1 ]; then SETS=("${TILES8[@]}"); else SETS=("${TILES16[@]}"); fi
  [ "$QUICK" = 1 ] && SETS=("${SETS[@]:0:4}")
  echo; echo "=== T. the XMX tile per GEMM kind (the prompt's --prof, ms; the lower of 2 rounds, alternating order)"
  phase_start "T" $((1 + 2 * ${#SETS[@]}))
  local RES="$TMP/tiles.tsv"; : > "$RES"; N=${#SETS[@]}
  run "$model" "" --bench-pp 4096 --n 0  # (untimed: the first measured setting ran ~8 % slow without it)
  for ((r = 1; r <= 2; r++)); do
    for ((i = 0; i < N; i++)); do
      j=$i; [ $r = 2 ] && j=$((N - 1 - i))
      name="${SETS[$j]%%|*}"; e="${SETS[$j]#*|}"
      run "$model" "$e" --bench-pp 4096 --n 0 --prof
      prof_rows | awk -v s="$name" -F'\t' '$1 ~ /^gemm_/ { print s "\t" $1 "\t" $2 }' >> "$RES"
      printf '%s\t@pp\t%s\n' "$name" "$(best_pp)" >> "$RES"
      grep -aE 'H8 GEMMs on XMX with|gemm_xw.* differs|not supported' "$OUT" | head -n 1 |
        awk -v s="$name" '{ sub(/^[ \t]+/, ""); print s "\t@note\t" $0 }' >> "$RES"
    done
  done
  LC_ALL=C awk -F'\t' -v sets="$(printf '%s\n' "${SETS[@]%%|*}")" '
    BEGIN { n = split(sets, S, "\n"); while (n > 0 && S[n] == "") n-- }
    $2 == "@pp" { if (!(($1) in pp) || $3 + 0 > pp[$1]) pp[$1] = $3 + 0; next }
    $2 == "@note" { note[$1] = $3; next }
    { k = $2; if (!(k in seen)) { seen[k] = 1; K[++nk] = k }
      key = $1 SUBSEP k; if (!(key in ms) || $3 + 0 < ms[key]) ms[key] = $3 + 0 }
    END {
      printf "%-16s", "GEMM"; for (i = 1; i <= n; i++) printf " %15s", S[i]; printf "   fastest\n"
      for (q = 1; q <= nk; q++) {
        k = K[q]; printf "%-16s", k; best = ""; bv = 1e30
        for (i = 1; i <= n; i++) { key = S[i] SUBSEP k
          if (key in ms) { printf " %15.1f", ms[key]; if (ms[key] < bv) { bv = ms[key]; best = S[i] } } else printf " %15s", "-" }
        d = S[1] SUBSEP k
        if (d in ms) { sd += ms[d]; sb += bv; printf "   %s (%+.1f %%)\n", best, 100 * (bv / ms[d] - 1) } else printf "   %s\n", best
      }
      printf "%-16s", "prompt tok/s"; for (i = 1; i <= n; i++) printf " %15s", (S[i] in pp) ? sprintf("%.1f", pp[S[i]]) : "failed"
      printf "\nall GEMMs at the default: %.1f ms; each GEMM at its fastest tile: %.1f ms (%+.1f %%)\n", sd, sb, (sd > 0 ? 100 * (sb / sd - 1) : 0)
      for (i = 1; i <= n; i++) printf "  %-16s %s\n", S[i], (S[i] in note) ? note[S[i]] : "(no tile line)"
    }' "$RES"
}

# --- K: where the time goes, the defaults against a settings set
kernels() {  # model what(prompt|generation) sset label
  local model="$1" what="$2" sset="$3" label="$4"
  local -a a
  if [ "$what" = prompt ]; then a=(--bench-pp 4096 --n 0 --prof); else a=(--bench-pp 128 --n 64 --prof-gen); fi
  run "$model" "" "${a[@]}"; prof_rows > "$TMP/k0.tsv"
  local r0="$( [ "$what" = prompt ] && best_pp || tg_of )"
  if [ -n "$sset" ]; then run "$model" "$sset" "${a[@]}"; prof_rows > "$TMP/k1.tsv"; else cp "$TMP/k0.tsv" "$TMP/k1.tsv"; fi
  local r1="$( [ "$what" = prompt ] && best_pp || tg_of )"
  echo "--- K. $label, $what by kernel (ms of the last profiled $( [ "$what" = prompt ] && echo "4K prompt" || echo "generation" )); defaults $r0 tok/s, best $r1 tok/s while profiled (slower than unprofiled runs)"
  LC_ALL=C awk -F'\t' '
    FNR == NR { a[$1] = $2; t0 += $2; if (!($1 in o)) { o[$1] = 1; K[++n] = $1 } next }
    { b[$1] = $2; t1 += $2; if (!($1 in o)) { o[$1] = 1; K[++n] = $1 } }
    END {
      printf "%-22s %10s %7s %10s %7s %9s\n", "kernel", "defaults", "share", "best", "share", "change"
      for (i = 1; i <= n && i <= 25; i++) { k = K[i]; x = a[k] + 0; y = b[k] + 0
        printf "%-22s %10.1f %6.1f%% %10.1f %6.1f%% %+8.1f%%\n", k, x, (t0 ? 100 * x / t0 : 0), y, (t1 ? 100 * y / t1 : 0), (x ? 100 * (y / x - 1) : 0) }
      if (n > 25) printf "(%d more kernels)\n", n - 25
      printf "%-22s %10.1f %7s %10.1f %7s %+8.1f%%\n", "total", t0, "", t1, "", (t0 ? 100 * (t1 / t0 - 1) : 0)
    }' "$TMP/k0.tsv" "$TMP/k1.tsv"
}

# --- --grf: the register-file sweep (ARC_GRF). Every run's whole output goes to $GRF_FILE too (with the model's path
# first, so a reader of the file knows which model each table is)
GRF_FILE=""
grf_log() { [ -n "$GRF_FILE" ] && { printf '\n===== %s\n' "$1"; [ "${2:-1}" = 1 ] && cat "$OUT"; } >> "$GRF_FILE"; return 0; }
grf_set() { GS="$1"; [ -n "$2" ] && GS="${GS:+$GS }ARC_GRF=$2"; return 0; }  # base list -> GS
# one run -> GR_RATE (the prompt's best pass, or generation's tok/s), GR_NOFIT, GR_FAIL; the profile's rows in
# $TMP/grf_<tag>.tsv, each row's kernels (runz's grf-names lines) added to $TMP/grfn.tsv
grf_run() {  # model sset phase tag
  local s="$2"; local -a a
  case "$3" in
    pp4096) a=(--bench-pp 4096 --n 0 --prof --must-fit) ;;
    pp16384) a=(--bench-pp 16384 --n 0 --prof --must-fit); s="${s:+$s }ARC_BENCH_RUNS=1" ;;
    *) a=(--bench-pp 512 --n 64 --prof-gen --must-fit) ;;
  esac
  run "$1" "$s" "${a[@]}"
  grf_log "$1 | $3 | ${2:-defaults} | ${a[*]}"
  GR_NOFIT=0; grep -aq 'inferzero: does not fit' "$OUT" && GR_NOFIT=1
  if [ "$3" = gen ]; then GR_RATE="$(tg_of)"; else GR_RATE="$(best_pp)"; fi
  GR_RATE="${GR_RATE:-0}"; GR_FAIL="$(err_of)"
  prof_rows > "$TMP/grf_$4.tsv"
  grep -a '^grf-names ' "$OUT" | sed -E 's/^grf-names ([^:]+):[ ]?/\1\t/' >> "$TMP/grfn.tsv"
  # (the all=128 runs' spill lines, zero/clrt.h's warning: kernel name and bytes a thread, to $TMP/grfs.tsv)
  case "$4" in l1|l2) grep -aoE 'kernel [A-Za-z0-9_]+ spills [0-9]+ bytes per thread' "$OUT" |
    awk '{ print $2 "\t" $4 }' >> "$TMP/grfs.tsv" ;; esac
  return 0
}
# one model (and mode): the logits, then each phase's D L H H L D and its table; the picks (kernel, phase, 128 / 256)
# added to $TMP/grf_picks.tsv; GRF_FN=1 when the model has HC mixers (Qwen4 / Flash Next: a fast mode too)
grf_part() {  # model base label
  local m="$1" base="$2" ph h0 hl hh d1 d2 l1 l2 h1 h2 f t; local -a phs
  echo; echo "=== GRF, the register-file sweep: $3"
  grf_log "model $m ($3)" 0
  : > "$TMP/grf_picks.tsv"; GRF_FN=0
  grf_set "$base" ""; hash_of "$m" "$GS"; h0="$H"
  grf_set "$base" all=128; hash_of "$m" "$GS"; hl="$H"
  grf_set "$base" all=256; hash_of "$m" "$GS"; hh="$H"
  lgx() { if [ "$1" = failed ] || [ "$h0" = failed ]; then echo failed; elif [ "$1" = "$h0" ]; then echo same; else echo "differs (a kernel's numbers depend on its register file: a bug to report)"; fi; }
  echo "logits (a short prompt, 8 tokens): defaults $h0; all=128 $hl: $(lgx "$hl"); all=256 $hh: $(lgx "$hh")"
  if [ "$QUICK" = 1 ]; then phs=(pp4096 gen); else phs=(pp4096 pp16384 gen); fi
  for ph in "${phs[@]}"; do
    : > "$TMP/grfn.tsv"; : > "$TMP/grfs.tsv"
    grf_set "$base" ""; grf_run "$m" "$GS" "$ph" d1; d1="$GR_RATE"; f="$GR_FAIL"
    if [ "$GR_NOFIT" = 1 ]; then echo; echo "--- $ph: skipped, the context does not fit this GPU (runz --must-fit)"; continue; fi
    # (runz failed with the defaults: its error, and nothing more on this model and mode; the whole output in the file)
    if awk -v r="$d1" 'BEGIN { exit !(r + 0 <= 0) }'; then
      echo; echo "--- $ph: runz failed with the defaults (${f:-no rate in its output}); the rest of $3 skipped, its output in $GRF_FILE"; break
    fi
    grf_set "$base" all=128; grf_run "$m" "$GS" "$ph" l1; l1="$GR_RATE"; f="${f:-$GR_FAIL}"
    grf_set "$base" all=256; grf_run "$m" "$GS" "$ph" h1; h1="$GR_RATE"; f="${f:-$GR_FAIL}"
    grf_run "$m" "$GS" "$ph" h2; h2="$GR_RATE"; f="${f:-$GR_FAIL}"
    grf_set "$base" all=128; grf_run "$m" "$GS" "$ph" l2; l2="$GR_RATE"; f="${f:-$GR_FAIL}"
    grf_set "$base" ""; grf_run "$m" "$GS" "$ph" d2; d2="$GR_RATE"; f="${f:-$GR_FAIL}"
    grep -q '^hc_' "$TMP/grf_d1.tsv" && GRF_FN=1
    if [ "$ph" = gen ]; then t="tg64 tok/s"; else t="$ph tok/s"; fi
    echo; echo "--- $ph: defaults, all=128, all=256, all=256, all=128, defaults (profiled: slower than plain runs)"
    LC_ALL=C awk -v t="$t" -v d1="$d1" -v d2="$d2" -v l1="$l1" -v l2="$l2" -v h1="$h1" -v h2="$h2" 'BEGIN {
      printf "%-12s %9s %9s %9s %9s\n", t, "run 1", "run 2", "mean", "vs dflt"; dm = (d1 + d2) / 2
      n = split("defaults all=128 all=256", L, " "); a[1] = d1; b[1] = d2; a[2] = l1; b[2] = l2; a[3] = h1; b[3] = h2
      for (i = 1; i <= 3; i++) { mm = (a[i] + b[i]) / 2
        printf "%-12s %9.1f %9.1f %9.1f %9s\n", L[i], a[i], b[i], mm, (dm > 0 ? sprintf("%+.1f %%", (mm / dm - 1) * 100) : "") } }'
    [ -n "$f" ] && echo "note: $f"
    LC_ALL=C awk -F'\t' -v ph="$ph" -v picks="$TMP/grf_picks.tsv" '
      FILENAME ~ /grfn\.tsv$/ { names[$1] = $2; next }
      FILENAME ~ /grfs\.tsv$/ { if ($2 + 0 > sp[$1]) sp[$1] = $2 + 0; next }
      { f = FILENAME; sub(/.*grf_/, "", f); sub(/\.tsv$/, "", f); v[f, $1] = $2 + 0
        if (f == "d1" && !($1 in o)) { o[$1] = 1; K[++n] = $1 } }
      END {
        for (i = 2; i <= n; i++) { x = K[i]; j = i - 1; while (j > 0 && v["d1", K[j]] < v["d1", x]) { K[j + 1] = K[j]; j-- } K[j + 1] = x }
        printf "%-22s %10s %10s %10s %5s %9s  %s\n", "kernel (ms)", "defaults", "128", "256", "wins", "vs dflt", "kernels"
        for (i = 1; i <= n; i++) { k = K[i]; d = (v["d1", k] + v["d2", k]) / 2; l = (v["l1", k] + v["l2", k]) / 2; h = (v["h1", k] + v["h2", k]) / 2
          l1 = v["l1", k]; l2 = v["l2", k]; h1 = v["h1", k]; h2 = v["h2", k]; w = ""
          if (l1 > 0 && l2 > 0 && h1 > 0 && h2 > 0) {
            lx = l1 > l2 ? l1 : l2; ln = l1 < l2 ? l1 : l2; hx = h1 > h2 ? h1 : h2; hn = h1 < h2 ? h1 : h2
            if (lx < hn && l < h * 0.98) w = "128"; else if (hx < ln && h < l * 0.98) w = "256" }
          best = w == "128" ? l : (w == "256" ? h : d)
          if (i <= 30) printf "%-22s %10.1f %10.1f %10.1f %5s %9s  %s\n", k, d, l, h, (w == "" ? "-" : w),
            (w != "" && d > 0 ? sprintf("%+.1f %%", (best / d - 1) * 100) : ""), names[k]
          # (a 128 winner that spilled in the all=128 runs stays the winner, named below: gpu_sweep.ps1 says why)
          if (w != "") { c = split(names[k], kn, " ")
            for (j = 1; j <= c; j++) if (kn[j] != "") {
              if (w == "128" && sp[kn[j]] > 0) { if (!(kn[j] in ex)) X[++nx] = kn[j]; ex[kn[j]] = sp[kn[j]] }
              print kn[j] "\t" ph "\t" w >> picks } } }
        if (n > 30) printf "(%d more kernels)\n", n - 30
        if (nx) { s = ""; for (i = 1; i <= nx; i++) s = s (i > 1 ? ", " : "") X[i] " (" ex[X[i]] " bytes)"
          print "128 winners that spill at 128 (for information, bytes a thread): " s }
      }' "$TMP/grfn.tsv" "$TMP/grfs.tsv" "$TMP/grf_d1.tsv" "$TMP/grf_d2.tsv" "$TMP/grf_l1.tsv" "$TMP/grf_l2.tsv" "$TMP/grf_h1.tsv" "$TMP/grf_h2.tsv"
  done
  return 0
}
# the picks as an ARC_GRF list -> GL: a kernel two phases want differently is left out
grf_list() {
  GL="$(LC_ALL=C sort -u "$TMP/grf_picks.tsv" | LC_ALL=C awk -F'\t' '{ k = $1; if (!(k in a)) { a[k] = $3; K[++n] = k } else if (a[k] != $3) a[k] = "x" }
    END { s = ""; for (i = 1; i <= n; i++) if (a[K[i]] != "x") s = s (s == "" ? "" : ",") K[i] "=" a[K[i]]; print s }')"
}
grf_confirm() {  # model base label list
  local m="$1" base="$2" ph a1 b1 b2 a2 h0 hx; local -a phs
  echo; echo "--- $3: the defaults against ARC_GRF=${4:-(nothing won)}, A B B A"
  [ -n "$4" ] || return 0
  if [ "$QUICK" = 1 ]; then phs=(pp4096 gen); else phs=(pp4096 pp16384 gen); fi
  grf_set "$base" "$4"; hash_of "$m" "$GS"; hx="$H"; grf_set "$base" ""; hash_of "$m" "$GS"; h0="$H"
  if [ "$hx" = "$h0" ]; then echo "logits: same"; else echo "logits: differs ($hx against $h0): a bug to report"; fi
  printf '%-10s %9s %9s %9s %9s %9s %7s %4s\n' phase A B B A "B vs A" drift wins
  for ph in "${phs[@]}"; do
    : > "$TMP/grfn.tsv"
    grf_set "$base" ""; grf_run "$m" "$GS" "$ph" a1; a1="$GR_RATE"
    [ "$GR_NOFIT" = 1 ] && { printf '%-10s skipped: does not fit\n' "$ph"; continue; }
    grf_set "$base" "$4"; grf_run "$m" "$GS" "$ph" b1; b1="$GR_RATE"; grf_run "$m" "$GS" "$ph" b2; b2="$GR_RATE"
    grf_set "$base" ""; grf_run "$m" "$GS" "$ph" a2; a2="$GR_RATE"
    LC_ALL=C awk -v p="$ph" -v a1="$a1" -v b1="$b1" -v b2="$b2" -v a2="$a2" 'BEGIN {
      ok = a1 > 0 && a2 > 0 && b1 > 0 && b2 > 0; dr = ok ? a2 / a1 - 1 : 0; if (dr < 0) dr = -dr
      bar = 1 + (dr > 0.005 ? dr : 0.005); w = ok && b1 > a1 * bar && b2 > a2 * bar; pa = (a1 + a2) / 2; pb = (b1 + b2) / 2
      printf "%-10s %9.1f %9.1f %9.1f %9.1f %9s %7s %4s\n", p, a1, b1, b2, a2, (pa > 0 ? sprintf("%+.1f %%", (pb / pa - 1) * 100) : ""),
        sprintf("%.1f %%", 100 * dr), (w ? "yes" : "no") }'
  done
  return 0
}
grf_sweep() {  # kind
  local m l1 l2 fn; local -a ms=()
  GRF_FILE="$PWD/grf-sweep-$1-$(date +%Y%m%d-%H%M).txt"
  echo; echo "=== GRF, the register-file sweep (--grf): GPU kind $1; every run's output in $GRF_FILE"
  phase_start "GRF" 1
  for m in "$MODEL" "$MOE_MODEL" "${GRF_MODELS[@]}"; do [ -n "$m" ] && [[ " ${ms[*]} " != *" $m "* ]] && ms+=("$m"); done
  for m in "${ms[@]}"; do
    grf_part "$m" "" "$(basename -- "$m"), the defaults"; fn="$GRF_FN"; grf_list; l1="$GL"; l2=""
    if [ "$fn" = 1 ]; then grf_part "$m" "ARC_FN_PRECISE=0" "$(basename -- "$m"), the fast mode (ARC_FN_PRECISE=0)"; grf_list; l2="$GL"; fi
    grf_confirm "$m" "" "$(basename -- "$m"), the defaults" "$l1"
    [ "$fn" = 1 ] && grf_confirm "$m" "ARC_FN_PRECISE=0" "$(basename -- "$m"), the fast mode (ARC_FN_PRECISE=0)" "$l2"
  done
  return 0
}

echo "inferzero gpu_sweep: $(for f in "$MODEL" "$MOE_MODEL" "${GRF_MODELS[@]}"; do [ -n "$f" ] && basename -- "$f"; done | paste -sd, - | sed 's/,/, /g'); device ${DEVICE:-default}; phases $(if [ "$GRF" = 1 ]; then echo "GRF (the register-file sweep)"; elif [ "$ATTN_KIT" = 1 ]; then echo "A (the attention kit)"; else echo "$PHASES"; fi)$([ "$QUICK" = 1 ] && echo ", quick"); $(date -u '+%Y-%m-%d %H:%M UTC')"
git -C "$ROOT" log -1 --format='commit %h %ad' --date=short 2> /dev/null
# (2026-11-21: another inferzero run on the GPU at the same time made a whole phase's numbers wrong: wait for it, up
#  to 30 minutes, then go on with a warning)
for w in $(seq 1 180); do
  pgrep -x 'runz|serverz|xw_peak' > /dev/null 2>&1 || break
  [ "$w" = 1 ] && echo "Another inferzero program is running ($(pgrep -lx 'runz|serverz|xw_peak' | tr '\n' ' ')): waiting for it to finish" >&2
  sleep 10
done
pgrep -x 'runz|serverz|xw_peak' > /dev/null 2>&1 && echo "Still running after 30 minutes: going on, but the numbers may be low" >&2
run "$M0" "" --bench-pp 1024 --n 1  # (warm-up: kernels compiled, caches filled)
grep -aE '^inferzero: (GPU|XMX|H8|the H8|prompt attention|kernels compiled)|^loaded:' "$OUT" | head -n 8
if [ "$GRF" = 1 ]; then
  # (the register-file sweep alone; the other phases not run)
  kind_of; grf_sweep "$KIND"
  rm -rf "$STATE"
  echo; echo "done: paste everything above into your GPU's issue, and attach $GRF_FILE"
  exit 0
fi
if [ "$ATTN_KIT" = 1 ]; then
  # (the kit alone: --model's part, --moe-model's part or both; the other phases not run)
  kind_of; attn_kit "$KIND"
  rm -rf "$STATE"
  echo; echo "done: paste everything above into your GPU's issue"
  exit 0
fi
LANES8=1; grep -aq 'no 8-lane sub-groups' "$OUT" && LANES8=0
XMX=1; grep -aqE 'XMX on for the prompt GEMMs|H8 GEMMs on XMX' "$OUT" || XMX=0

GEN_BEST=""; PP_BEST=""
if has G; then sweep "G. generation" "$MODEL" gen GEN; check_and_combine "$MODEL" gen; GEN_BEST="$BEST_SET"; fi
if has P; then sweep "P. the prompt" "$MODEL" pp PP; check_and_combine "$MODEL" pp; PP_BEST="$BEST_SET"; fi
if has A; then
  # (each model; Qwen4 / Flash Next, whose precise mode runs attn_fa, then in the fast mode too: attn_q8 on the sparse masks)
  for am in "$MODEL" ${MOE_MODEL:+"$MOE_MODEL"}; do
    ATTN_FA=0
    attn_sweep "$am" "" "$(basename -- "$am"), the defaults" 0
    [ "$ATTN_FA" = 1 ] && attn_sweep "$am" "ARC_FN_PRECISE=0" "$(basename -- "$am"), the fast mode (ARC_FN_PRECISE=0)" 1
  done
fi
if has X; then
  if [ "$XMX" = 1 ]; then xw_all "$MODEL"  # (8 or 16 lanes: xw_peak takes the GPU's own, gemm_xw8 or gemm_xw)
  else echo; echo "=== X. skipped: this GPU's log shows no XMX prompt GEMMs"; fi
fi
if has D; then drafting "$MODEL"; fi
if has T; then
  if [ "$XMX" = 1 ]; then tiles "$MODEL"; else echo; echo "=== T. skipped: this GPU's log shows no XMX prompt GEMMs (no tiles to choose)"; fi
fi
if has K; then
  echo; echo "=== K. where the time goes"
  phase_start "K" 4
  kernels "$MODEL" prompt "$PP_BEST" "the prompt's best combination"
  kernels "$MODEL" generation "$GEN_BEST" "generation's best combination"
fi
if has M && [ -n "$MOE_MODEL" ]; then
  run "$MOE_MODEL" "" --bench-pp 1024 --n 1
  sweep "M. MoE generation" "$MOE_MODEL" gen MOE; check_and_combine "$MOE_MODEL" gen; MG="$BEST_SET"
  sweep "M. MoE prompt" "$MOE_MODEL" pp MOE; check_and_combine "$MOE_MODEL" pp; MP="$BEST_SET"
  if has K; then
    kernels "$MOE_MODEL" prompt "$MP" "the MoE prompt's best combination"
    kernels "$MOE_MODEL" generation "$MG" "MoE generation's best combination"
  fi
fi
rm -rf "$STATE"  # (finished: a new run measures again)
echo; echo "done: paste everything above into the issue"
