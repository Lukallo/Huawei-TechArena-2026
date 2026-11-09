#!/usr/bin/env bash
# R157 box5 lane, day-6 forward read (pre-declared 04:52): rows + val-shaped cache from the FINAL R18-K16 cache, per-cut features
# (jb015bu03 via magpie's mg_r101_f24pp CUTDAY/ROWS, fresh OUTD per cut; R102 MODE=rows with val constants), 4 seeds, 4-seed rank avg.
set -uo pipefail; B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate; O=$B/box/work/box5_r157_d6
python box/box5_r157_d6.py rows || exit 1
for d in 1 2 3 4 5 6; do
  (cd ../box5_r109 && DATA_DIR=data CUTDAY=$d ROWS=$O/rows_b$d.npy OUTD=$O/f24_b$d BUA=0.3 JBUA=0.15 ARMS=f24 NT=12 python -u $B/tools/loop/mg_r101_f24pp.py > $B/box/logs/box5_r157d6_f24_b$d.log 2>&1) &
  MODE=rows ROWS=$O/rows_b$d.npy CUT=$((1737331200 + d*86400)) REF_MU=0.340814 REF_SD=0.238863 OUT=$O/r102_b$d.npy python tools/loop/mg_r102_bb.py > box/logs/box5_r157d6_r102_b$d.log 2>&1 &
done; wait
for d in 1 2 3 4 5 6; do [ -f $O/f24_b$d/r101_f24_b14_bua0.3_jbua0.15_va.npy ] && [ -f $O/r102_b$d.npy ] || { echo "missing features for block $d"; exit 1; }; done
python box/box5_r157_d6.py inputs || exit 1
T=box5_r157d6
for s in 0 1 2 3; do EXPO_TR=$O/mx_e_tr.npy EXPO_VA=$O/mx_e_va.npy LOSS=mnl SEED=$s TAG=$T DATA_DIR=$O/c CACHE_PRE=v_ N_THREADS=20 \
  python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1 & done; wait
for s in 0 1 2 3; do echo "  s$s: $(grep -h 'SlateNet' box/logs/${T}_s$s.log | tail -1)"; done
python -c "
import numpy as np; from scipy.stats import rankdata
c='$O/c/'; xs=[rankdata(np.load(c+f'v_${T}_va_seed{s}.npy')) for s in range(4)]; v=sum(xs)/(4*len(xs[0])); np.save('$O/box5_r157_d6_pred.npy', v)
from sklearn.metrics import roc_auc_score as A; y=np.load(c+'v_yva.npy'); print('  R157 d6 4-seed AUC', round(A(y,v),5), 'rows', len(v))"
echo "R157 d6 done $(date -u +%T)"
