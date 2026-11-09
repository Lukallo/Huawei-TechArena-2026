#!/usr/bin/env bash
# R170 (two-origin weights, box3 09:59): box5's three P5 members at origin C3, exact P5 recipes, scored on box3_c3_rows order.
#   box5_r18_k20g6     = box3_famx (G6 family, SEEDS 1,2) on i2c_r18_k20 + FEXTRA g6x(k20); VAL_CDAY=3; n* FIXED from the C4 member (NSTAR_FROM)
#   box5_mnlx_g6s01_k16 = box3_mnlx mnl net on k16 + box5_mx_g6 expo, seeds 0,1 rank-avg (fixed 8 epochs, last epoch)
#   box5_r18j40dk16s4  = box3_mnlx mnl net (J40d) on i2c_r18_k16 + mx_d expo, seeds 0-3 rank-avg
# Caches: box/box5_r170_c3.py (c3_ prefix; train = final blocks 1-2 with e_ts < C3, test = box3_c3_rows in final block 3).
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; J=box/work/box5_r170; L=box/logs/r170; mkdir -p $L
FEXTRA=$J/g6x_k20_c3.npz MODE=val DIR=box/work/i2c_r18_k20 PRE=c3_ VAL_CDAY=3 NAME=box5_r18_k20g6_c3 SEEDS=1,2 \
  NSTAR_FROM=box/work/i2c_r18_k20/fam_box5_r18_k20g6_nstar.json N_THREADS=24 OMP_NUM_THREADS=24 python -u box/box3_famx.py > $L/k20g6.log 2>&1 &
for s in 0 1; do EXPO_TR=$J/mx_g6_k16_c3_tr.npy EXPO_VA=$J/mx_g6_k16_c3_va.npy LOSS=mnl SEED=$s TAG=box5_mnlx_g6_k16 DATA_DIR=box/work/k16 \
  CACHE_PRE=c3_ N_THREADS=12 python -u box/box3_mnlx.py val > $L/mnlx_g6_k16_s$s.log 2>&1 & done
for s in 0 1 2 3; do EXPO_TR=$J/mx_d_k16_c3_tr.npy EXPO_VA=$J/mx_d_k16_c3_va.npy LOSS=mnl SEED=$s TAG=box5_r18j40dk16 DATA_DIR=box/work/i2c_r18_k16 \
  CACHE_PRE=c3_ N_THREADS=12 python -u box/box3_mnlx.py val > $L/j40d_s$s.log 2>&1 & done
wait
python - <<'PY'
import numpy as np, hashlib
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
J = "box/work/box5_r170/"; rows = np.load("../box5_dl/r170/box3_c3_rows.npy"); y = np.load("../box5_dl/r170/box3_c3_y.npy").astype(int)
def avg(paths): xs = [rankdata(np.load(p)) for p in paths]; return sum(xs) / (len(xs) * len(xs[0]))
out = {"box5_r18_k20g6": np.load("box/work/i2c_r18_k20/fam_box5_r18_k20g6_c3_pva_bag.npy"),
       "box5_mnlx_g6s01_k16": avg([f"box/work/k16/c3_box5_mnlx_g6_k16_va_seed{s}.npy" for s in (0, 1)]),
       "box5_r18j40dk16s4": avg([f"box/work/i2c_r18_k16/c3_box5_r18j40dk16_va_seed{s}.npy" for s in range(4)])}
assert np.array_equal(np.load("box/work/i2c_r18_k20/fam_box5_r18_k20g6_c3_Rva.npy"), rows)
for n, v in out.items():
    assert len(v) == len(rows) and np.isfinite(v).all(); f = J + f"{n}_c3_va.npy"; np.save(f, v.astype(np.float64))
    print(f"{n}_c3_va.npy: rows {len(v):,}, C3 AUC {AUC(y, v):.5f}, md5 {hashlib.md5(open(f, 'rb').read()).hexdigest()}", flush=True)
PY
echo "R170 box5 members done $(date -u +%T)"
