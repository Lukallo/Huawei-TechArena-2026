#!/usr/bin/env bash
# fm-executor F5 real: B6 recipe for VAL_DAY=4, K=24 (docs/R5_LOOP/QUEUE_A.md B6 driver): log-FT cache, then lsphfit sphere vectors
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
LW="FT_LOGW=0.3 FT_EPOCHS=16"; c=$((1737331200 + 4*86400))
[ -f data/ft_c${c}_k24_r0.4_c0.35_e16_lw0.3.npz ] || run lft_k24_d4 logs_feinmaster/lft_k24_d4.log 4 K_SVD=24 $LW N_THREADS=4 "$PY" fm_peak.py "$PY" -u build_ft.py 4 || exit 1
[ -f data/sphfit_c${c}_k24_lw.npy ] || run lsph_k24_d4 logs_feinmaster/lsph_k24_d4.log 4 VAL_DAY=4 K_SVD=24 $LW N_THREADS=4 "$PY" fm_peak.py "$PY" -u lsphfit.py || exit 1
echo "$(date +%T) DRIVER6 finished"
