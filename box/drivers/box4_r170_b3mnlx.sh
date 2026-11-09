#!/bin/bash
# box4 for box3 (10:31): box3_mnlx_g6s01 at C3 = box3_mnlg6b.sh's val recipe exactly (LOSS=mnl, N_THREADS=30, seeds 0 and 1, 2-seed rank average),
# CACHE_PRE=c3_ on box/work/k24 (K24 C3 cache) with EXPO = the G6 MNL inputs at C3 (box4_mnlx_inputs_pre.py on box3_g5_extra.py G6=1 PRE=c3_ VAL_DAY=3,
# mia-cleared 10:25); last epoch, no C3-label selection; mapped to box3_c3_rows a75a00e6 with the same asserts as box4_r170.sh + labels == box3_c3_y.
set -e; cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
D=box/work/k24; M=box/work/box4/mx_g6_c3
for s in 0 1; do EXPO_TR=${M}_tr.npy EXPO_VA=${M}_va.npy LOSS=mnl SEED=$s TAG=box3_mnlx_g6_c3 DATA_DIR=$D CACHE_PRE=c3_ N_THREADS=30 \
  python box/box3_mnlx.py val > box/logs/box4_r170_b3mnlx_s$s.log 2>&1 & done; wait
python - <<'PY'
import numpy as np, hashlib
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
D = "box/work/k24"; T = np.load("data/train.npz"); C3, C4 = 1737590400, 1737676800
rows = np.load("../box4_r98/c3/box3_c3_rows.npy"); assert hashlib.md5(open("../box4_r98/c3/box3_c3_rows.npy", "rb").read()).hexdigest()[:8] == "a75a00e6"
y3 = np.load("../box4_r98/c3/box3_c3_y.npy").ravel(); assert hashlib.md5(open("../box4_r98/c3/box3_c3_y.npy", "rb").read()).hexdigest()[:8] == "69228ea1"
ts = T["e_ts"][T["r_ev"][rows]]; assert ((ts >= C3) & (ts < C4)).all()
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; assert len(np.intersect1d(T["r_ev"][rows], T["r_ev"][vri])) == 0
Rte = np.load(f"{D}/c3_Rva.npy"); pos = {r: k for k, r in enumerate(Rte)}; idx = np.array([pos[r] for r in rows])
assert np.array_equal(np.load(f"{D}/c3_yva.npy")[idx].astype(int), y3.astype(int)), "labels != box3_c3_y"
a, b = (np.load(f"{D}/c3_box3_mnlx_g6_c3_va_seed{s}.npy") for s in (0, 1)); v = (rankdata(a) + rankdata(b)) / (2 * len(a))
p = "../box4_r98/c3/box3_mnlx_g6s01_c3_va.npy"; np.save(p, v[idx].astype(np.float64))
print("box3_mnlx_g6s01_c3", len(rows), hashlib.md5(open(p, "rb").read()).hexdigest()[:8], "seed rank corr", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4),
      "C3 AUC (record only)", round(A(y3, np.load(p)), 5))
PY
echo B3MNLX_DONE $(date -u +%H:%M)
