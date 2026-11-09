#!/usr/bin/env bash
# box4 R60: seed-bag box4_mnlx_g6s23 (J23, combo13 w 0.4/48) to 4 seeds: add seeds 0,1 with the identical recipe / inputs / K24 cache
# (box4_mnlg6b.sh), 4-seed rank average -> box4_mnlx_g6s23s4_{va,Rva,ev,Rev}.npy on box-results; pretest over combo13.
#   nohup bash box/drivers/box4_mnlg6s4.sh > box/logs/box4_mnlg6s4.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24; W=box/work/box4; TAG=box4_mnlx_g6; PK="python box/drivers/box4_peak.py"
echo "=== R60 box4_mnlx_g6s23 -> 4 seeds start $(date -u '+%F %T') UTC"
val() { [ -f $D/v_${TAG}_va_seed$1.npy ] || EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy LOSS=mnl SEED=$1 TAG=$TAG DATA_DIR=$D CACHE_PRE=v_ \
  N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${TAG}_s$1.log 2>&1; }
fin() { [ -f $D/${TAG}_ev_seed$1.npy ] || EXPO_TR=$W/mx_g6_ftr.npy EXPO_EV=$W/mx_g6_fev.npy LOSS=mnl SEED=$1 TAG=$TAG DATA_DIR=$D FINAL_K=24 \
  N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${TAG}_final_s$1.log 2>&1; }
val 0 & v0=$!; val 1 & v1=$!; fin 0 & f0=$!; fin 1 & f1=$!
wait $v0; wait $v1; wait $f0; wait $f1
for s in 0 1 2 3; do grep -hE "AUC" box/logs/${TAG}_s$s.log | tail -1; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
D="box/work/k24/"; T="box4_mnlx_g6"
V=[np.load(D+f"v_{T}_va_seed{s}.npy") for s in range(4)]; Ev=[np.load(D+f"{T}_ev_seed{s}.npy") for s in range(4)]
assert len({len(v) for v in V}) == 1 and len({len(e) for e in Ev}) == 1
np.save(D+"v_box4_mnlx_g6s23s4_va.npy", sum(rankdata(v) for v in V) / (4 * len(V[0])))
ev = sum(rankdata(e) for e in Ev) / (4 * len(Ev[0])); assert np.isfinite(ev).all(); np.save(D+"box4_mnlx_g6s23s4_ev.npy", ev)
R=np.corrcoef([rankdata(v) for v in V]); print("val seed rank corr min", R[np.triu_indices(4,1)].min().round(4))
y=np.load(D+"v_yva.npy"); from sklearn.metrics import roc_auc_score
print("val AUC 2-seed s23", round(roc_auc_score(y, np.load(D+"v_box4_mnlx_g6s23_va.npy")),5), "4-seed", round(roc_auc_score(y, np.load(D+"v_box4_mnlx_g6s23s4_va.npy")),5))
PY
python box/pretest.py --name box4_mnlx_g6s23s4 --val $PWD/$D/v_box4_mnlx_g6s23s4_va.npy --val-rows $PWD/$D/v_Rva.npy --base $PWD/box/work/combo13/combo13_va.npy > box/logs/box4_pretest_mnlx_g6s23s4.log 2>&1 || true
tail -n 4 box/logs/box4_pretest_mnlx_g6s23s4.log
U=box/work/box4_upload; mkdir -p $U
cp $D/v_box4_mnlx_g6s23s4_va.npy $U/box4_mnlx_g6s23s4_va.npy; cp $D/v_Rva.npy $U/box4_mnlx_g6s23s4_Rva.npy
cp $D/box4_mnlx_g6s23s4_ev.npy $U/box4_mnlx_g6s23s4_ev.npy; cp $D/final_Rev.npy $U/box4_mnlx_g6s23s4_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/box4_mnlx_g6s23s4_$f.npy; done
md5sum $U/box4_mnlx_g6s23s4_*.npy | cut -c1-8,34-
touch $W/MNLG6S4_DONE; echo "=== R60 box4 done $(date -u '+%F %T') UTC"
