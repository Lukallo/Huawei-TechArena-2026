#!/usr/bin/env bash
# fm-bomb-2 H2: exact per-user MAP of u (full MNL likelihood) vs Rocchio, gate over A1.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
D=docs/LOOP_feinmaster/diag
run fm_b2_umap_6 $D/fm_b2_umap_6.out 4 python3 fm_peak.py python3 $D/fm_b2_umap.py 6
echo "$(date +%T) DRIVER_B2X2 finished"
