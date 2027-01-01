#!/usr/bin/env bash
# The split DPAS (dpasw, on the fused EU pairs of Alchemist and the Arc 140T / 130T) in every kernel form that has one,
# without a GPU: compiled for dg2-g10 and arl-h with the users' ocloc 26.40 through tools/kernel_isa.sh, a form fails
# where the compiler turned the pairing off (require_disable_eufusion in its .ze_info). Such a kernel builds and runs,
# and each sub-group silently gets its own half of the activation rows twice: wrong sums (ARC_MOE_DPASW's expert tiles
# until 2026-12-26). The compiler does it where a branch or a loop around the split DPAS hangs on the group's own id,
# or on memory read with it: such a bound goes through work_group_broadcast. A form of these kernels with new options
# gets its line here.
#   bash tests/test_dpasw_pairs.sh          (exit 1: a form fails; exit 2: no ocloc, nothing checked)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
K=zero/kernels
BASE="-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread"
n=0
bad=0
form() {  # label, files, kernel, options
  local d o rc
  for d in dg2-g10 arl-h; do
    o=$(bash tools/kernel_isa.sh "$d" "$2" "$3" "$BASE $4" "$d $1")
    rc=$?
    echo "$o"
    [ $rc = 2 ] && { echo "dpasw_pairs: NOTHING CHECKED"; exit 2; }
    n=$((n + 1))
    # (a form that built without any dpasw is no split form: the options no longer reach it)
    if [ $rc != 0 ] || ! grep -q "dpasw" <<< "$o"; then
      echo "dpasw_pairs: FAILED: $d $1"
      bad=$((bad + 1))
    fi
  done
}
BIG="-DXW_TM=32 -DXW_NC=2 -DXW_PACKA -DXW_PACKW -DXW_SLM -DXW_EPI2 -DXW_PTR -DXS_DPASW"
for wg in "4 4" "4 8"; do
  w="-DXW_WGX=${wg% *} -DXW_WGY=${wg#* }"
  form "gemm_xw8 $wg" $K/gemm_xw8.cl gemm_xw8 "$BIG $w"
  form "gemm_xw8 $wg, split barrier, work-group order" $K/gemm_xw8.cl gemm_xw8 "$BIG $w -DXS_SPLIT -DXS_WGLA -DXS_WGLB"
  form "gemm_xw8 $wg, gate + up" $K/gemm_xw8.cl gemm_xw8 "$BIG $w -DXS_SPLIT -DXS_WGLA -DXS_WGLB -DXW_GU"
done
form "gemm_xw8_w2, two planes" $K/gemm_xw8.cl gemm_xw8_w2 \
  "-DXW_W2 -DXW_SLM -DXW_PACKA -DXW_PACKW -DXW_TM=32 -DXW_NC=1 -DXW_WGX=8 -DXW_WGY=4 -DXS_DPASW"
for q in 100 101; do
  form "gemm_x8 expert tile, layout $q" $K/gemm_x8.cl gemm_x8 "-DACT32 -DMOE_TILES -DQTYPE=$q -DX8_DPASW"
done
for q in 100 101 102 103 8; do
  for f in "" "-DFFN_GELU"; do
    form "gemm_w8x, layout $q ${f#-D}" $K/gemm/tile.h.cl,$K/gemm_w8x.cl gemm_w8x \
      "-DACT32 -DQTYPE=$q -DW8X_TM=32 -DW8X_NC=1 -DW8X_WGX=2 -DW8X_DPASW $f"
  done
done
DEC=$K/ink_conv.h.cl,$K/decode.cl,$K/decode_moe.cl
for q in 8 20 21 23; do
  form "moe_rg, type $q" "$DEC" moe_rg "-DMOE_RG -DQT=$q -DRG_XMX -DRG_SG8 -DRG_DPASW"
  form "moe_rg, type $q, expert cache" "$DEC" moe_rg "-DMOE_RG -DQT=$q -DXCACHE -DRG_XMX -DRG_SG8 -DRG_DPASW"
done
echo "dpasw_pairs: $n forms, $bad failed"
[ $bad = 0 ]
