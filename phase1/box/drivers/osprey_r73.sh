#!/usr/bin/env bash
# osprey R73g: J26 slate transformer + grounded item-id path (box/osprey_r73.py) vs the plain J26 net, same K24 production cache,
# same arm-a inputs (box/work/osp_r10/mx_a_*), seeds 0,1 each; val only (milestone). WD_EMB 1e-3 on the id delta.
cd "$(dirname "$0")/../.."; . .venv/bin/activate; L=box/logs; O=box/work/osp_r10; D=box/work/k24; PK=box/drivers/box6_peak.py
net() { sc=$1; tag=$2; s=$3; shift 3; [ -f $D/v_${tag}_va_seed$s.npy ] || env "$@" EXPO_TR=$O/mx_a_tr.npy EXPO_VA=$O/mx_a_va.npy LOSS=mnl SEED=$s TAG=$tag \
  DATA_DIR=$D CACHE_PRE=v_ N_THREADS=20 python $PK python $sc val > $L/${tag}_s$s.log 2>&1; grep -h "SlateNet\|epoch 8" $L/${tag}_s$s.log | tail -n 2; }
net box/box3_mnlx.py osp_r73ctl 0 & net box/box3_mnlx.py osp_r73ctl 1 & net box/osprey_r73.py osp_r73g 0 WD_EMB=1e-3 & net box/osprey_r73.py osp_r73g 1 WD_EMB=1e-3 & wait
python - <<'P'
import numpy as np; from scipy.stats import rankdata; from sklearn.metrics import roc_auc_score
D = "box/work/k24/"; y = np.load(D + "v_yva.npy")
for t in ("osp_r73ctl", "osp_r73g"):
    v = [np.load(D + f"v_{t}_va_seed{s}.npy") for s in (0, 1)]; p = (rankdata(v[0]) + rankdata(v[1])) / (2 * len(y))
    np.save(f"../box6_tmp/r10/box6_{t}_va.npy", p); print(t, "seeds", [round(roc_auc_score(y, x), 5) for x in v], "2-seed", round(roc_auc_score(y, p), 5))
P
cp $D/v_Rva.npy ../box6_tmp/r10/box6_osp_r73_Rva.npy
for t in osp_r73ctl osp_r73g; do python box/pretest.py --name ${t}_c13 --val ../box6_tmp/r10/box6_${t}_va.npy --val-rows $D/v_Rva.npy --base ../box6_dl/box2_combo13_va.npy 2>&1 | grep -E "^PRETEST|alone"; done
echo R73_DONE
