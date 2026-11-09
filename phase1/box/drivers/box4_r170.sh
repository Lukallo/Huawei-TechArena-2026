#!/bin/bash
# box4 R170 (Marsellus 09:59, box3 09:59): box4_k24g6 and box4_mnlx_g6s23s4 rebuilt at the C3 origin with their ORIGINAL recipes; only the cut moves.
#  K24 pipeline cache VAL_DAY=3 (box/work/k24, c3_)  ->  G6 extras at C3 (box3_g5_extra.py G6=1 PRE=c3_ VAL_DAY=3)
#  k24g6: box3_famx.py (FEXTRA g6x_c3) with family.py VAL_CDAY=3 PRE=c3_, SEEDS 5,6 (the original box4_g6fam.sh seeds), n* from training folds as always
#  mnlx: box4_mnlx_inputs_pre.py (expo_val_c3_.npz + g6x_c3) -> box3_mnlx.py val LOSS=mnl CACHE_PRE=c3_ seeds 0-3, last epoch (no val selection), 4-seed rank avg
#  Outputs mapped to box3_c3_rows (a75a00e6) order; asserts: rows subset of the cache's test rows, e_ts in [C3, C4), no overlap with the C4 pool.
set -e; cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
D=box/work/k24; X=box/work/box4_g6x_c3.npz; M=box/work/box4/mx_g6_c3; export OMP_NUM_THREADS=24
while pgrep -f "CACHE_PRE=c3_|pipeline.py val" >/dev/null && ! [ -s $D/c3_Xva.npy ]; do sleep 30; done
while [ -n "$(for p in $(pgrep -f 'pipeline.py val'); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -x CACHE_PRE=c3_; done)" ]; do sleep 30; done
echo "c3 cache done $(date -u +%H:%M)"
[ -s $X ] || MODE=val CACHE=$D PRE=c3_ VAL_DAY=3 G6=1 OUT=$X python box/box3_g5_extra.py > box/logs/box4_r170_g6x.log 2>&1
echo "g6x done $(date -u +%H:%M)"
[ -f $D/fam_box4_k24g6_c3n_VAL_DONE ] || env VAL_CDAY=3 PRE=c3_ FEXTRA=$X NSTAR_FROM=$D/fam_box4_k24g6_nstar.json MODE=val DIR=$D NAME=box4_k24g6_c3n SEEDS=5,6 N_THREADS=24 python box/box3_famx.py > box/logs/box4_r170_k24g6.log 2>&1
echo "k24g6 c3 done $(date -u +%H:%M): $(grep -h 'VAL ' box/logs/box4_r170_k24g6.log | tail -1)"
MODE=val DIR=$D PRE=c3_ EXPO_NPZ=$D/expo_val_c3_.npz G6X=$X OUT=$M python box/box4_mnlx_inputs_pre.py > box/logs/box4_r170_mxin.log 2>&1
for s in 0 1 2 3; do EXPO_TR=${M}_tr.npy EXPO_VA=${M}_va.npy LOSS=mnl SEED=$s TAG=box4_mnlx_g6_c3 DATA_DIR=$D CACHE_PRE=c3_ N_THREADS=20 \
  python box/box3_mnlx.py val > box/logs/box4_r170_mnlx_s$s.log 2>&1 & done; wait
echo "mnlx c3 done $(date -u +%H:%M)"
python - <<'PY'
import numpy as np, glob, hashlib
from scipy.stats import rankdata
D = "box/work/k24"; T = np.load("data/train.npz"); C3, C4 = 1737590400, 1737676800
rows = np.load("../box4_r98/c3/box3_c3_rows.npy"); assert hashlib.md5(open("../box4_r98/c3/box3_c3_rows.npy", "rb").read()).hexdigest()[:8] == "a75a00e6"
ts = T["e_ts"][T["r_ev"][rows]]; assert ((ts >= C3) & (ts < C4)).all(), "c3 rows outside [C3, C4)"
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; assert len(np.intersect1d(T["r_ev"][rows], T["r_ev"][vri])) == 0, "c3 events overlap C4 pool"
Rte = np.load(f"{D}/c3_Rva.npy"); pos = {r: k for k, r in enumerate(Rte)}; assert all(r in pos for r in rows), "c3 rows not all in the cache test rows"
idx = np.array([pos[r] for r in rows])
def out(name, v):
    p = f"../box4_r98/c3/{name}_c3_va.npy"; np.save(p, v[idx].astype(np.float64)); print(name, len(rows), hashlib.md5(open(p, "rb").read()).hexdigest()[:8])
fam = np.load(f"{D}/fam_box4_k24g6_c3n_pva_bag.npy"); assert np.array_equal(np.load(f"{D}/fam_box4_k24g6_c3n_Rva.npy"), Rte); out("box4_k24g6", fam)   # -> box4_k24g6_c3_va.npy; the posted R170 file is box4_k24g6_c3n_va.npy b916184d (same mapping)
V = [np.load(f) for f in sorted(glob.glob(f"{D}/c3_box4_mnlx_g6_c3_va_seed*.npy"))]; assert len(V) == 4 and all(len(v) == len(Rte) for v in V)
out("box4_mnlx_g6s23s4", sum(rankdata(v) for v in V) / (4 * len(Rte)))
y = np.load("../box4_r98/c3/box3_c3_y.npy").ravel(); from sklearn.metrics import roc_auc_score as A
for n in ("box4_k24g6", "box4_mnlx_g6s23s4"): print(n, "C3 AUC (record only)", round(A(y, np.load(f"../box4_r98/c3/{n}_c3_va.npy")), 5))
PY
echo R170_BOX4_DONE $(date -u +%H:%M)
