#!/usr/bin/env bash
# osprey: FINAL of the R18 J26-K24 net (laptop 10:13). Final cache = box6's item2cols FINAL=1 _r18g (osprey d1-4 + box1 d5-7 guarded R18),
# inputs = box4_j26_inputs.py MODE=final (expo_final + G6 final + L14 b0 final cols), seeds 0-3, FINAL_K=24; then 2- and 4-seed rank avgs.
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
C=box/work/i2c_r18g; O=box/work/osp_r10; PK=box/drivers/box6_peak.py; L=box/logs
until [ -f $C/FINAL_CACHE_DONE ] || ls $C/final_Xev.npy >/dev/null 2>&1 && [ -f $O/g6x_final.npz ]; do sleep 60; done; sleep 60
ls $C/final_Xtr.npy $C/final_Xev.npy $C/final_Rtr.npy $C/final_Rev.npy $C/final_meta.txt || { echo "final cache incomplete"; exit 1; }
cmp -s $C/final_Rtr.npy box/work/k24/final_Rtr.npy && cmp -s $C/final_Rev.npy box/work/k24/final_Rev.npy || { echo "final rows differ from k24"; exit 1; }
[ -f $O/mx_a_ftr.npy ] || MODE=final DIR=box/work/k24 G6X=$O/g6x_final.npz L14=/home/dcvetkovic/work/perftest/box6_jobs/j18k24/data_l15/l14 OUT=$O/mx_a python -u box/box4_j26_inputs.py | tail -n 1
net() { s=$1; [ -f $C/osp_j26r18g_ev_seed$s.npy ] || EXPO_TR=$O/mx_a_ftr.npy EXPO_EV=$O/mx_a_fev.npy LOSS=mnl SEED=$s TAG=osp_j26r18g DATA_DIR=$C FINAL_K=24     N_THREADS=22 python $PK python box/box3_mnlx.py final > $L/osp_j26r18g_final_s$s.log 2>&1; tail -n 1 $L/osp_j26r18g_final_s$s.log; }
net 0 & net 1 & net 2 & net 3 & wait
python - <<'P'
import numpy as np; from scipy.stats import rankdata
C = "box/work/i2c_r18g/"
e = [np.load(C + f"osp_j26r18g_ev_seed{s}.npy") for s in range(4)]
np.save("../box6_tmp/r10/box6_j26k24r18g_ev.npy", (rankdata(e[0]) + rankdata(e[1])) / (2 * len(e[0])))
np.save("../box6_tmp/r10/box6_j26k24r18gs4_ev.npy", sum(rankdata(x) for x in e) / (4 * len(e[0])))
print("seed corr ev 0/1", round(np.corrcoef(rankdata(e[0]), rankdata(e[1]))[0, 1], 4))
P
cp box/work/k24/final_Rev.npy ../box6_tmp/r10/box6_j26k24r18g_Rev.npy
for f in box6_j26k24r18g_ev box6_j26k24r18gs4_ev box6_j26k24r18g_Rev; do python box/ghrel.py upload box-results ../box6_tmp/r10/$f.npy; done
echo J26R18_FINAL_DONE
