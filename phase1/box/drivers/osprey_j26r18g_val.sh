#!/usr/bin/env bash
# osprey: J26-K24 VAL nets on the GUARDED R18 val cache (box6_item2cols _r18g), seeds 0-3, so val and final use the same vectors.
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
C=box/work/i2c_r18g; O=box/work/osp_r10; PK=box/drivers/box6_peak.py; L=box/logs
until [ -f $C/v_Xva.npy ] && [ -f $C/v_Rva.npy ] && grep -q "val cache done" box/logs/osp_r18g_i2c_final.out; do sleep 30; done
cmp -s $C/v_Rva.npy box/work/k24/v_Rva.npy && cmp -s $C/v_Rtr.npy box/work/k24/v_Rtr.npy || { echo "val rows differ"; exit 1; }
net() { s=$1; [ -f $C/v_osp_j26r18g_va_seed$s.npy ] || EXPO_TR=$O/mx_a_tr.npy EXPO_VA=$O/mx_a_va.npy LOSS=mnl SEED=$s TAG=osp_j26r18g DATA_DIR=$C CACHE_PRE=v_ \
    N_THREADS=20 python $PK python box/box3_mnlx.py val > $L/osp_j26r18g_s$s.log 2>&1; grep -h SlateNet $L/osp_j26r18g_s$s.log; }
net 0 & net 1 & net 2 & net 3 & wait
python - <<'P'
import numpy as np; from scipy.stats import rankdata
C = "box/work/i2c_r18g/"; v = [np.load(C + f"v_osp_j26r18g_va_seed{s}.npy") for s in range(4)]
np.save("../box6_tmp/r10/box6_j26k24r18g_va.npy", (rankdata(v[0]) + rankdata(v[1])) / (2 * len(v[0])))
np.save("../box6_tmp/r10/box6_j26k24r18gs4_va.npy", sum(rankdata(x) for x in v) / (4 * len(v[0])))
P
cp box/work/k24/v_Rva.npy ../box6_tmp/r10/box6_j26k24r18g_Rva.npy
for n in box6_j26k24r18g box6_j26k24r18gs4; do python box/drivers/box6_peak.py python box/pretest.py --name ${n}_c10b4 --val ../box6_tmp/r10/${n}_va.npy --val-rows box/work/k24/v_Rva.npy --base ../box6_dl/box2_combo10bag4_va.npy 2>&1 | grep -E "^PRETEST|alone"; done
for f in box6_j26k24r18g_va box6_j26k24r18gs4_va box6_j26k24r18g_Rva; do python box/ghrel.py upload box-results ../box6_tmp/r10/$f.npy; done
echo J26R18G_VAL_DONE
