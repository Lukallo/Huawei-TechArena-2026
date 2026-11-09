#!/usr/bin/env bash
# R56 (coordinator 3 Nov 13:10): DRIFT columns into the GBDT family on box5's K16 lineage.
#   (1) box/box5_r56_drift.py (= box4's R55 drift, K/WTAG params) on box/work/k16 rows, production sphere _lw for g_drift and the K16 R25
#       vectors (_lw_r25) for u_late_cos, block d uses clicks < c_d -> box/work/box5_r56/drift_{val,final}.npz (+ md5);
#   (2) box/box3_famx.py on the K16 R25 cache (box/work/i2c_r25_k16, rows = k16's) with FEXTRA = G6 (+) drift (merged on rows) vs the
#       control FEXTRA = G6 only, SEEDS 3,4 both -> box5_r56drift_k16 / box5_r56ctl_k16; standalone + pretest over combo13 for both.
#   Val only here; the J26-K16 drift net (3) only if (2) shows >= +0.00005 over combo13.
#   nohup bash box/drivers/box5_r56.sh > box/logs/box5_r56.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
O=$B/box/work/box5_r56; C=$B/box/work/i2c_r25_k16; BASE13=box/work/combo13/combo13_va.npy; mkdir -p $O
say() { echo "$(date -u '+%F %T') UTC $*"; }
upva() { U=box/work/box5_upload; cp $2 $U/$1_va.npy && cp $3 $U/$1_Rva.npy && for f in va Rva; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done && say "uploaded $1_{va,Rva}"; }
say "R56 start"
cmp -s box/work/k16/v_Rtr.npy $C/v_Rtr.npy && cmp -s box/work/k16/v_Rva.npy $C/v_Rva.npy || { say "K16 R25 cache rows differ"; exit 1; }
for m in val final; do [ -f $O/drift_$m.npz ] || MODE=$m DIR=box/work/k16 OUTD=$O VDIR=box/work/k16 VR25=box/work/k16 K=16 WTAG=_lw_r25 \
    OMP_NUM_THREADS=8 python box/drivers/box5_rss.py python -u box/box5_r56_drift.py > box/logs/box5_r56_drift_$m.log 2>&1 & done; wait
for m in val final; do grep -h -E 'R56_OK|box5_rss|Traceback|Error' box/logs/box5_r56_drift_$m.log | sed 's/cmd=.*//'; [ -f $O/drift_$m.npz ] || { say "drift $m FAILED"; exit 1; }; done
echo "  md5 $(md5sum $O/drift_val.npz $O/drift_final.npz | awk '{print $2": "$1}' | tr '\n' ' ')"
python - <<'PY'
import numpy as np
O = "box/work/box5_r56/"; G = "box/work/k16/"
for m in ("val", "final"):
    g = np.load(G + f"box5_g6x_{m}.npz"); d = np.load(O + f"drift_{m}.npz")
    assert str(g["mode"]) == m == str(d["mode"]) and np.array_equal(g["Rtr"], d["Rtr"]) and np.array_equal(g["Rte"], d["Rte"]), m
    np.savez(O + f"g6drift_{m}.npz", Ftr=np.hstack([g["Ftr"], d["Ftr"]]).astype(np.float32), Ate=np.hstack([g["Ate"], d["Ate"]]).astype(np.float32),
             names=np.r_[g["names"], d["names"]], Rtr=g["Rtr"], Rte=g["Rte"], mode=m)
    print(f"  merged {m}: G6 {g['Ftr'].shape[1]} + drift {d['Ftr'].shape[1]} cols, rows equal", flush=True)
PY
fam() { [ -f $C/fam_$1_VAL_DONE ] || FEXTRA=$2 MODE=val DIR=$C NAME=$1 SEEDS=3,4 N_THREADS=32 OMP_NUM_THREADS=32 \
    python box/drivers/box5_rss.py python box/box3_famx.py > box/logs/box5_fam_$1.log 2>&1; grep -E "FEXTRA|VAL |box5_rss" box/logs/box5_fam_$1.log | sed 's/cmd=.*//'; }
fam box5_r56ctl_k16 box/work/k16/box5_g6x_val.npz & fam box5_r56drift_k16 $O/g6drift_val.npz & wait
for N in box5_r56ctl_k16 box5_r56drift_k16; do
  python box/pretest.py --name ${N}_c13 --val $C/fam_${N}_pva_bag.npy --val-rows $C/fam_${N}_Rva.npy --base $BASE13 > box/logs/box5_pretest_${N}_c13.log 2>&1 || true
  echo "  $N over combo13: $(grep -h -E 'alone|^PRETEST' box/logs/box5_pretest_${N}_c13.log | tr '\n' ' ')"
  upva $N $C/fam_${N}_pva_bag.npy $C/fam_${N}_Rva.npy
done
python - <<'PY'
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
C = "box/work/i2c_r25_k16/"; T = np.load("data/train.npz")
R = np.load(C + "v_Rva.npy"); y = np.load(C + "v_yva.npy"); ev = T["r_ev"][R]
a = np.load(C + "fam_box5_r56ctl_k16_pva_bag.npy"); b = np.load(C + "fam_box5_r56drift_k16_pva_bag.npy")
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
d = [roc_auc_score(y[fold == f], b[fold == f]) - roc_auc_score(y[fold == f], a[fold == f]) for f in range(4)]
print(f"  R56 standalone drift - control: {roc_auc_score(y, b) - roc_auc_score(y, a):+.5f} folds {np.round(d, 5)} ({sum(x > 0 for x in d)}/4)", flush=True)
PY
say "R56 val done"
