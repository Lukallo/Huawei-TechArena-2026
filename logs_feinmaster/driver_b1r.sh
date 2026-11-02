#!/usr/bin/env bash
# local rerun (2 Nov): bayes_replica (no data) in background; rebuild lsphfit C4 vectors (lost with container), then
# fm_b1_ceiling with NE_PLUG=15000 plug-in events (cloud run OOM at 13.32 GB with 60000).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run_bg fm_b1_bayes_replica_r docs/LOOP_feinmaster/diag/fm_b1_bayes_replica.out 4 python3 fm_peak.py python3 docs/LOOP_feinmaster/diag/fm_b1_bayes_replica.py 5.0
LW="FT_LOGW=0.3 FT_EPOCHS=16"; c=$((1737331200 + 4*86400))
[ -f data/ft_c${c}_k24_r0.4_c0.35_e16_lw0.3.npz ] || run lft_k24_d4 logs_feinmaster/lft_k24_d4.log 4 K_SVD=24 $LW N_THREADS=4 "$PY" fm_peak.py "$PY" -u build_ft.py 4 || exit 1
[ -f data/sphfit_c${c}_k24_lw.npy ] || run lsph_k24_d4 logs_feinmaster/lsph_k24_d4.log 4 VAL_DAY=4 K_SVD=24 $LW N_THREADS=4 "$PY" fm_peak.py "$PY" -u lsphfit.py || exit 1
NE_PLUG=15000 run fm_b1_ceiling_r docs/LOOP_feinmaster/diag/fm_b1_ceiling.out 7 python3 fm_peak.py python3 docs/LOOP_feinmaster/diag/fm_b1_ceiling.py
wait
echo "$(date +%T) DRIVER_B1R finished"
