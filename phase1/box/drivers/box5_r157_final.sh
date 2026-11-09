#!/usr/bin/env bash
# R157 box5 lane, EVAL side (vincent 04:53): the same arm (J40d-K16 net + jb015bu03 + R102 cols, 4 seeds) on box5's FINAL R18-K16 cache.
# Per final block d = 1..6 (all events in [C_d, C7)): jb015bu03 at C_d via magpie's mg_r101_f24pp (CUTDAY / ROWS; the per-cut joint cache is
# copied from the d6 run's OUTD of the same cut, the fit depends only on the cut), R102 MODE=rows with the val constants. Eval rows (C7):
# jb015bu03 = magpie_f24jb015bu03_ev (716525fe, eval.npz order, same tool), R102 = MODE=final re-standardised with the VAL constants.
# Waits for the d6 run to finish (CPU). Output box/work/box5_r157/box5_r157_{ev,Rev}.npy (4-seed rank avg, final_Rev order).
set -uo pipefail; B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
O=$B/box/work/box5_r157f; D6=$B/box/work/box5_r157_d6; C=$B/box/work/i2c_r18_k16; mkdir -p $O
until grep -qE 'R157 d6 done|missing' box/logs/box5_r157_d6.log 2>/dev/null; do sleep 30; done
python - <<'PY'
import numpy as np
T = np.load("data/train.npz"); C = "box/work/i2c_r18_k16/"; O = "box/work/box5_r157f/"; R = np.load(C + "final_Rtr.npy").astype(np.int64)
ets = T["e_ts"][T["r_ev"]][R]; blk = np.zeros(len(R), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]): blk[s:] = b + 1
for d in range(1, 7):
    pos = np.flatnonzero(blk == d); np.save(O + f"pos_f{d}.npy", pos); np.save(O + f"rows_f{d}.npy", R[pos]); print("final block", d, len(pos))
PY
for d in 1 2 3 4 5 6; do mkdir -p $O/f24_f$d; cp $D6/f24_b$d/joint_b14_jbua0.15_cut*.npz $O/f24_f$d/ 2>/dev/null
  (cd ../box5_r109 && DATA_DIR=data CUTDAY=$d ROWS=$O/rows_f$d.npy OUTD=$O/f24_f$d BUA=0.3 JBUA=0.15 ARMS=f24 NT=12 python -u $B/tools/loop/mg_r101_f24pp.py > $B/box/logs/box5_r157f_f24_f$d.log 2>&1) &
  MODE=rows ROWS=$O/rows_f$d.npy CUT=$((1737331200 + d*86400)) REF_MU=0.340814 REF_SD=0.238863 OUT=$O/r102_f$d.npy python tools/loop/mg_r102_bb.py > box/logs/box5_r157f_r102_f$d.log 2>&1 &
done
MODE=final OUT=$O/r102_ev_own.npy python tools/loop/mg_r102_bb.py > box/logs/box5_r157f_r102_ev.log 2>&1 &
wait
python - <<'PY'
import numpy as np, re
O = "box/work/box5_r157f/"; C = "box/work/i2c_r18_k16/"; J = "box/work/box5_j40d/"
log = open("box/logs/box5_r157f_r102_ev.log").read(); mu, sd = map(float, re.search(r"REF_MU ([-\d.]+) REF_SD ([-\d.]+)", log).groups())
raw = np.load(O + "r102_ev_own.npy").astype(np.float64) * sd + mu; r_ev = ((raw - 0.340814) / 0.238863).astype(np.float32)   # val constants
R = np.load(C + "final_Rtr.npy"); Rev = np.load(C + "final_Rev.npy"); M = np.load(J + "mx_d_ftr.npy", mmap_mode="r"); MV = np.load(J + "mx_d_fev.npy")
assert len(M) == len(R) and len(MV) == len(Rev)
f = np.zeros(len(R), np.float32); r = np.zeros(len(R), np.float32); cov = np.zeros(len(R), bool)
for d in range(1, 7):
    pos = np.load(O + f"pos_f{d}.npy"); f[pos] = np.load(O + f"f24_f{d}/r101_f24_b14_bua0.3_jbua0.15_va.npy"); r[pos] = np.load(O + f"r102_f{d}.npy"); cov[pos] = True
assert cov.all()
fev = np.load("../box5_dl/p78/magpie_f24jb015bu03_ev.npy").astype(np.float32).ravel(); assert len(fev) == len(Rev) == len(r_ev)
fev, r_ev2 = fev[Rev], r_ev[Rev]   # eval.npz order -> final_Rev order
np.save(O + "mx_e_ftr.npy", np.c_[np.asarray(M), f, r].astype(np.float32)); np.save(O + "mx_e_fev.npy", np.c_[MV, fev, r_ev2].astype(np.float32))
print("final inputs:", M.shape[1] + 2, "cols; tr", len(R), "ev", len(Rev), "| R102 ev raw mu/sd", round(mu, 4), round(sd, 4))
PY
T=box5_r157j40de
for s in 0 1 2 3; do EXPO_TR=$O/mx_e_ftr.npy EXPO_EV=$O/mx_e_fev.npy LOSS=mnl SEED=$s TAG=$T DATA_DIR=$C FINAL_K=16 N_THREADS=20 \
  python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1 & done; wait
python -c "
import numpy as np; from scipy.stats import rankdata
C='box/work/i2c_r18_k16/'; xs=[rankdata(np.load(C+f'${T}_ev_seed{s}.npy')) for s in range(4)]; v=sum(xs)/(4*len(xs[0]))
Rev=np.load(C+'final_Rev.npy'); n=len(np.load('data/eval.npz')['r_rowid']); assert len(v)==len(Rev)==n and np.isfinite(v).all() and len(np.unique(Rev))==n
np.save('box/work/box5_r157/box5_r157_ev.npy', v); np.save('box/work/box5_r157/box5_r157_Rev.npy', Rev)
print('R157 ev 4-seed: rows', n, 'seed corr min', round(np.corrcoef(xs)[np.tril_indices(4,-1)].min(),4))"
echo "R157 final done $(date -u +%T)"
