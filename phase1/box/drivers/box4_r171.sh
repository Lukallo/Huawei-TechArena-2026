#!/bin/bash
# box4 R171 (Marsellus 11:29): the SAME three members box4 built at C3 (R170), now at origin C6, identical recipes:
#  box4_k24g6 (box3_famx + G6, SEEDS 5,6), box4_mnlx_g6s23s4 (mnl seeds 0-3, rank avg), box3_mnlx_g6s01 (mnl seeds 0,1, rank avg).
#  K24 cache VAL_DAY=6 (box/work/k24 d6_, built + asserted this morning: train events < C6, test rows == box5_d6_rows, zero event overlap)
#  G6 extras at C6 (box3_g5_extra.py G6=1 PRE=d6_ VAL_DAY=6); family.py VAL_CDAY=6 PRE=d6_ D6ROWS=box5_d6_rows (asserts train < C6, test == d6 rows,
#  no event overlap); mnlx inputs from family's expo_val_d6_.npz; last epoch; outputs in box5_d6_rows (dec258b6) order, labels == box5_d6_y (1d9fc130).
set -e; cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
D=box/work/k24; X=box/work/box4_g6x_d6.npz; M=box/work/box4/mx_g6_d6; R6=../box4_r98/d6/box5_d6_rows.npy; export OMP_NUM_THREADS=24
[ -s $X ] || MODE=val CACHE=$D PRE=d6_ VAL_DAY=6 G6=1 OUT=$X python box/box3_g5_extra.py > box/logs/box4_r171_g6x.log 2>&1
echo "g6x d6 done $(date -u +%H:%M)"
[ -f $D/fam_box4_k24g6_d6n_VAL_DONE ] || env VAL_CDAY=6 PRE=d6_ D6ROWS=$R6 FEXTRA=$X NSTAR_FROM=$D/fam_box4_k24g6_nstar.json MODE=val DIR=$D NAME=box4_k24g6_d6n SEEDS=5,6 N_THREADS=24 python box/box3_famx.py > box/logs/box4_r171_k24g6.log 2>&1
echo "k24g6 d6 done $(date -u +%H:%M): $(grep -hE 'asserts OK|VAL ' box/logs/box4_r171_k24g6.log | tr '\n' ' ' | cut -c1-200)"
MODE=val DIR=$D PRE=d6_ EXPO_NPZ=$D/expo_val_d6_.npz G6X=$X OUT=$M python box/box4_mnlx_inputs_pre.py > box/logs/box4_r171_mxin.log 2>&1
for s in 0 1 2 3; do EXPO_TR=${M}_tr.npy EXPO_VA=${M}_va.npy LOSS=mnl SEED=$s TAG=box4_mnlx_g6_d6 DATA_DIR=$D CACHE_PRE=d6_ N_THREADS=14 \
  python box/box3_mnlx.py val > box/logs/box4_r171_mnlx_s$s.log 2>&1 & done
for s in 0 1; do EXPO_TR=${M}_tr.npy EXPO_VA=${M}_va.npy LOSS=mnl SEED=$s TAG=box3_mnlx_g6_d6 DATA_DIR=$D CACHE_PRE=d6_ N_THREADS=14 \
  python box/box3_mnlx.py val > box/logs/box4_r171_b3mnlx_s$s.log 2>&1 & done; wait
echo "mnlx d6 done $(date -u +%H:%M)"
python - <<'PY'
import numpy as np, hashlib, glob
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
D = "box/work/k24"; T = np.load("data/train.npz"); C6 = 1737849600
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
RP, YP = "../box4_r98/d6/box5_d6_rows.npy", "../box4_r98/d6/box5_d6_y.npy"; assert md5(RP) == "dec258b6" and md5(YP) == "1d9fc130"
rows, y6 = np.load(RP), np.load(YP).astype(int).ravel(); assert (T["e_ts"][T["r_ev"][rows]] >= C6).all()
Rte = np.load(f"{D}/d6_Rva.npy"); assert np.array_equal(np.sort(Rte), np.sort(rows)); pos = {r: k for k, r in enumerate(Rte)}; idx = np.array([pos[r] for r in rows])
assert np.array_equal(np.load(f"{D}/d6_yva.npy")[idx].astype(int), y6), "labels != box5_d6_y"
Rtr = np.load(f"{D}/d6_Rtr.npy"); assert (T["e_ts"][T["r_ev"][Rtr]] < C6).all() and not (set(T["r_ev"][Rtr].tolist()) & set(T["r_ev"][rows].tolist()))
def out(name, v):
    p = f"../box4_r98/d6/{name}_d6_va.npy"; np.save(p, v[idx].astype(np.float64)); print(f"{name}_d6_va.npy {len(rows)} rows md5 {md5(p)}  d6 AUC (record only) {A(y6, np.load(p)):.5f}")
assert np.array_equal(np.load(f"{D}/fam_box4_k24g6_d6n_Rva.npy"), Rte); out("box4_k24g6", np.load(f"{D}/fam_box4_k24g6_d6n_pva_bag.npy"))
for tag, name, n in (("box4_mnlx_g6_d6", "box4_mnlx_g6s23s4", 4), ("box3_mnlx_g6_d6", "box3_mnlx_g6s01", 2)):
    V = [np.load(f) for f in sorted(glob.glob(f"{D}/d6_{tag}_va_seed*.npy"))]; assert len(V) == n and all(len(v) == len(Rte) for v in V), (tag, len(V))
    out(name, sum(rankdata(v) for v in V) / (n * len(Rte)))
PY
echo R171_BOX4_DONE $(date -u +%H:%M)
