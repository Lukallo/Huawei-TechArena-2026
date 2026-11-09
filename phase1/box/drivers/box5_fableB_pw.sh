#!/usr/bin/env bash
# Marla's PW member (box/fableB_pw_clogit.py, cross-event pairwise objective), run on box5. Declared before any read (box5 msg):
# seeds 0,1 (as R95 shipped); ROUNDS FIXED = 250 (R95's shipped n*, FIXVAL) on every leg (oldboy 12:59: no val-label selection);
# val curve to NMAX 600 recorded only; d6 = MODE=c6 on box1's C6 frames (box5_d6_rows); ev = MODE=final (250 x 1.42) on the r84s frames.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/fableB_pw; L=box/logs/fableB_pw; mkdir -p $O $L
for s in 0 1; do MODE=val SEED=$s FR=../box5_dl/r84r/x OUT=$O FIXVAL=250 NMAX=600 NT=40 python -u box/fableB_pw_clogit.py > $L/val_s$s.log 2>&1 & done; wait
for s in 0 1; do grep -q '"nstar": 250' $O/fableB_pw_s${s}_nstar.json || { echo "seed $s: nstar json not 250"; exit 1; }
  MODE=c6 SEED=$s FR=../box5_dl/r171/r84c6 OUT=$O NT=24 python -u box/fableB_pw_clogit.py > $L/c6_s$s.log 2>&1 &
  MODE=final SEED=$s FR=../box5_dl/r84s OUT=$O NT=24 python -u box/fableB_pw_clogit.py > $L/final_s$s.log 2>&1 & done; wait
python - <<'PY'
import numpy as np, hashlib
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
O = "box/work/fableB_pw/"
def bag(tag): xs = [rankdata(np.load(O + f"fableB_pw_s{s}_{tag}.npy")) for s in (0, 1)]; return sum(xs) / (2 * len(xs[0]))
y_va = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"]; y6 = np.load("box/work/box5_r152/box5_d6_y.npy")
for tag, y in (("va", y_va), ("c6_va", y6), ("ev", None)):
    v = bag(tag); f = O + f"fableB_pw2_{tag}.npy"; np.save(f, v)
    print(f"fableB_pw2_{tag}.npy rows {len(v):,}" + (f" AUC {AUC(y, v):.5f}" if y is not None else "") + f" md5 {hashlib.md5(open(f, 'rb').read()).hexdigest()}", flush=True)
PY
echo "PW done $(date -u +%T)"
