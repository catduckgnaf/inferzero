#!/usr/bin/env bash
# One OpenCL kernel through a given Intel ocloc, for its spills and size: the scratch (spill) messages in its GPU
# assembly, the compiler's own spill line, and the instruction count. The Linux counterpart of tools/kernel_isa.ps1,
# for the users' compiler: since 2026-11-23 every DG2 (A770) / BMG (B-series) spill check runs on the compute
# runtime the users have (26.40.40196.8, IGC 2.42.6), not oneAPI's ocloc (26.24 on Windows), which called a 32 x 48
# GEMM tile spill-free in its K loop where 26.40 spills it (skipzx-lab's A770, #45: 1,440 B a thread, -18.6 % at 4K).
#   tools/kernel_isa.sh DEVICE FILE.cl[,FILE2.cl...] KERNEL "BUILD OPTIONS" [LABEL]   (several files: joined in order,
#   as the engine builds decode_moe.cl after decode.cl)
#   e.g. tools/kernel_isa.sh dg2-g10 zero/kernels/gemm_xw8.cl gemm_xw8 "-cl-intel-256-GRF-per-thread -DXW_SLM ..."
# OCLOC_ROOT: the unpacked runtime's root (default ~/intel-ocloc-26.40/root: usr/bin/ocloc-26.40.1 and its
# libraries under usr/lib/x86_64-linux-gnu and usr/local/lib), or OCLOC: an ocloc on the PATH's way.
set -u
dev=$1; file=$2; kern=$3; opts=$4; label=${5:-$kern}
root=${OCLOC_ROOT:-$HOME/intel-ocloc-26.40/root}
if [ -n "${OCLOC:-}" ]; then oc=$OCLOC
elif [ -x "$root/usr/bin/ocloc-26.40.1" ]; then
  oc=$root/usr/bin/ocloc-26.40.1
  export LD_LIBRARY_PATH=$root/usr/lib/x86_64-linux-gnu:$root/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
else
  oc=$(command -v ocloc) || { echo "no ocloc: set OCLOC_ROOT or OCLOC"; exit 2; }
fi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
case $file in
  *,*) IFS=, read -ra parts <<< "$file"
       cat "${parts[@]}" > "$out/joined.cl" || exit 1
       file=$out/joined.cl ;;
esac
log=$("$oc" compile -device "$dev" -file "$file" -options "$opts" -output k -out_dir "$out" 2>&1)
bin=$(find "$out" -maxdepth 1 -name "*.bin" | head -1)
if [ -z "$bin" ]; then
  echo "== $label: build failed"
  printf '%s\n' "$log" | grep -iE "error" | head -5
  exit 1
fi
( cd "$out" && "$oc" disasm -file "$bin" -device "$dev" -dump dis >/dev/null 2>&1 )
# (named .text.<kernel>.asm: a dot file, so not a plain glob. The exact name: "*$kern*" took the first of every kernel
#  whose name holds this one, gemv's count from gemv_v's or gemv_mt's file; 2026-11-26)
asm=$(find "$out" -name ".text.$kern.asm" | head -1)
[ -n "$asm" ] || { echo "== $label: no assembly for $kern"; exit 1; }
# (scratch: the older families' "scratch block" messages, and Xe2's (bmg, lnl, ptl): an LSC load / store through the
#  scratch surface, "load.ugm.d32x32t.a32.ss[a0.2][A-0x10000]", which never says "scratch". Before 2026-12-04 only the
#  first was counted, so every Xe2 spill read 0: h8r_act -DQ2 on bmg-g21 has 10 of them)
sc=$(grep -ciE 'scratch|ugm[^;]*\.ss\[' "$asm")  # (grep -c prints 0 and fails on no match: no '|| echo' here)
# (the lines that run without the lanes' mask start with "(W)" in the first column, and inline code with M1_NM is all
#  such lines: until 2027-01-01 only indented lines were counted, 1,723 of h8r_decode16's 4,181)
ins=$(sed -E 's/^\s*(\([^)]*\))?\s*//' "$asm" | grep -E '^[a-z][A-Za-z0-9_.]*(\s|$)' | grep -cvE '^illegal')
spl=$(printf '%s\n' "$log" | grep -ioE "allocated [0-9]+ regs and spilled[^,;]*" | head -1)
# (the split DPAS, dpasw, works on a fused EU pair only: a kernel whose .ze_info says require_disable_eufusion runs
#  without the pair, and each sub-group gets its own four activation rows twice: wrong results. The compiler sets it
#  when a branch or a loop around the split DPAS hangs on the group's own id or on memory read with it; pass such a
#  bound through work_group_broadcast. A kernel with dpasw and that flag fails here; 2026-12-26)
dw=$(grep -cE '\bdpasw' "$asm")
info=$(find "$out" -name "*ze_info*" | head -1)
off=$([ -n "$info" ] &&
  awk -v k="$kern" '/- name: /{on=($NF==k)} on&&/require_disable_eufusion: *true/{print 1; exit}' "$info")
fuse=""
[ "$dw" -gt 0 ] && fuse=", dpasw $dw"
[ "$dw" -gt 0 ] && [ -z "$info" ] && fuse="$fuse (no .ze_info: the pairing not checked)"
[ -n "$off" ] && fuse="$fuse, EU fusion off"
echo "== $label: scratch messages $sc, instructions ~$ins$fuse${spl:+ | compiler: $spl}"
if [ "$dw" -gt 0 ] && [ -n "$off" ]; then
  echo "== $label: ERROR: a split DPAS with EU fusion off (require_disable_eufusion): wrong results"
  exit 1
fi
