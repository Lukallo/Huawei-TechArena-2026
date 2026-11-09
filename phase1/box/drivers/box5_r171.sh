#!/usr/bin/env bash
# R171 (R170 d6 leg, Marsellus 11:29): box5 three P5 members at origin C6, exact P5 recipes, scored on box5_d6_rows order.
#   box5_r18_k20g6     = box3_famx (G6 family, SEEDS 1,2) on i2c_r18_k20 + FEXTRA g6x(k20); VAL_CDAY=3; n* FIXED from the C4 member (NSTAR_FROM)
#   box5_mnlx_g6s01_k16 = box3_mnlx mnl net on k16 + box5_mx_g6 expo, seeds 0,1 rank-avg (fixed 8 epochs, last epoch)
#   box5_r18j40dk16s4  = box3_mnlx mnl net (J40d) on i2c_r18_k16 + mx_d expo, seeds 0-3 rank-avg
# Caches: box/box5_r170_c3.py CUTD=6 PFX=c6_ (train = final blocks 1-5 with e_ts < C6, test = box5_d6_rows in final block 6).
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; J=box/work/box5_r170; L=box/logs/r171; mkdir -p $L
FEXTRA=$J/g6x_k20_c6.npz MODE=val DIR=box/work/i2c_r18_k20 PRE=c6_ VAL_CDAY=6 D6ROWS=box/work/box5_r152/box5_d6_rows.npy NAME=box5_r18_k20g6_c6 SEEDS=1,2 \
  NSTAR_FROM=box/work/i2c_r18_k20/fam_box5_r18_k20g6_nstar.json N_THREADS=24 OMP_NUM_THREADS=24 python -u box/box3_famx.py > $L/k20g6.log 2>&1 &
for s in 0 1; do EXPO_TR=$J/mx_g6_k16_c6_tr.npy EXPO_VA=$J/mx_g6_k16_c6_va.npy LOSS=mnl SEED=$s TAG=box5_mnlx_g6_k16 DATA_DIR=box/work/k16 \
  CACHE_PRE=c6_ N_THREADS=12 python -u box/box3_mnlx.py val > $L/mnlx_g6_k16_s$s.log 2>&1 & done
for s in 0 1 2 3; do EXPO_TR=$J/mx_d_k16_c6_tr.npy EXPO_VA=$J/mx_d_k16_c6_va.npy LOSS=mnl SEED=$s TAG=box5_r18j40dk16 DATA_DIR=box/work/i2c_r18_k16 \
  CACHE_PRE=c6_ N_THREADS=12 python -u box/box3_mnlx.py val > $L/j40d_s$s.log 2>&1 & done
wait
python - <<'PY'
import numpy as np, hashlib
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
J = "box/work/box5_r170/"; rows = np.load("box/work/box5_r152/box5_d6_rows.npy"); y = np.load("box/work/box5_r152/box5_d6_y.npy").astype(int)
def avg(paths): xs = [rankdata(np.load(p)) for p in paths]; return sum(xs) / (len(xs) * len(xs[0]))
out = {"box5_r18_k20g6": np.load("box/work/i2c_r18_k20/fam_box5_r18_k20g6_c6_pva_bag.npy"),
       "box5_mnlx_g6s01_k16": avg([f"box/work/k16/c6_box5_mnlx_g6_k16_va_seed{s}.npy" for s in (0, 1)]),
       "box5_r18j40dk16s4": avg([f"box/work/i2c_r18_k16/c6_box5_r18j40dk16_va_seed{s}.npy" for s in range(4)])}
assert np.array_equal(np.load("box/work/i2c_r18_k20/fam_box5_r18_k20g6_c6_Rva.npy"), rows)
for n, v in out.items():
    assert len(v) == len(rows) and np.isfinite(v).all(); f = J + f"{n}_c6_va.npy"; np.save(f, v.astype(np.float64))
    print(f"{n}_c6_va.npy: rows {len(v):,}, C6 AUC {AUC(y, v):.5f}, md5 {hashlib.md5(open(f, 'rb').read()).hexdigest()}", flush=True)
PY
echo "R171 box5 members done $(date -u +%T)"
