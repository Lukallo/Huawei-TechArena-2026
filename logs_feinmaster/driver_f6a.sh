#!/usr/bin/env bash
# fm-executor F6: log-FT cache + lsphfit sphere vectors at the far cutoff C1 = T0 + 1 d (B6 recipe, K=24, as driver6_f5real.sh)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
LW="FT_LOGW=0.3 FT_EPOCHS=16"; c=$((1737331200 + 1*86400))
[ -f data/ft_c${c}_k24_r0.4_c0.35_e16_lw0.3.npz ] || run f6_lft_k24_d1 logs_feinmaster/f6_lft_k24_d1.log 4 K_SVD=24 $LW N_THREADS=6 "$PY" fm_peak.py "$PY" -u build_ft.py 1 || exit 1
[ -f data/sphfit_c${c}_k24_lw.npy ] || run f6_lsph_k24_d1 logs_feinmaster/f6_lsph_k24_d1.log 4 VAL_DAY=1 K_SVD=24 $LW N_THREADS=6 "$PY" fm_peak.py "$PY" -u lsphfit.py || exit 1
echo "$(date +%T) DRIVER f6a finished"
