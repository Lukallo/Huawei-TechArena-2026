#!/usr/bin/env bash
# R157 (pre-registered arm, box/final/PREREG_R157.md): J40d-K16 net + 2 feature cols (jb015bu03 + R102 per training block at its own cut),
# box5_r18j40dk16s4 recipe (box3_mnlx LOSS=mnl on the R18 K16 cache), seeds 0-3 val; 4-seed rank avg -> box/work/box5_r157/box5_r157_va.npy.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; C=$PWD/box/work/i2c_r18_k16; O=$PWD/box/work/box5_r157; T=box5_r157j40de
for s in 0 1 2 3; do [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$O/mx_e_tr.npy EXPO_VA=$O/mx_e_va.npy LOSS=mnl SEED=$s TAG=$T DATA_DIR=$C CACHE_PRE=v_ N_THREADS=20 \
  python box/box3_mnlx.py val > box/logs/${T}_val_s$s.log 2>&1 & done; wait
for s in 0 1 2 3; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_val_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+')"; done
python - <<'PY'
import numpy as np, pandas as pd; from scipy.stats import rankdata
C = "box/work/i2c_r18_k16/"; T = "box5_r157j40de"; xs = [rankdata(np.load(C + f"v_{T}_va_seed{s}.npy")) for s in range(4)]
v = sum(xs) / (4 * len(xs[0])); R = np.load(C + "v_Rva.npy"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
pos = pd.Series(np.arange(len(R)), index=R).reindex(vri).values; assert not np.isnan(pos).any()
np.save("box/work/box5_r157/box5_r157_va.npy", v[pos.astype(int)]); np.save("box/work/box5_r157/box5_r157_Rva.npy", vri)
old = [rankdata(np.load(C + f"v_box5_r18j40dk16_va_seed{s}.npy")) for s in range(4)]; o = sum(old) / (4 * len(old[0]))
np.save("box/work/box5_r157/box5_r18j40dk16s4_poolva.npy", o[pos.astype(int)])
from sklearn.metrics import roc_auc_score as A; y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"]
print("  R157 4-seed", round(A(y, v[pos.astype(int)]), 5), "| current member box5_r18j40dk16s4", round(A(y, o[pos.astype(int)]), 5), "| corr", round(np.corrcoef(v, o)[0, 1], 4))
PY
echo "R157 val done $(date -u +%T)"
