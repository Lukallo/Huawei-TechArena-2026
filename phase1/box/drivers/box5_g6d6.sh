#!/usr/bin/env bash
# box5: G6 vs control on the VAL_DAY=6 K24 cache (box3 23:32 UTC). Both arms via box/box5_famx_d6.py, SEEDS=1,2, NMAX 960.
#   nohup bash box/drivers/box5_g6d6.sh > box/logs/box5_g6d6.log 2>&1 &   -> box/work/k24_b18d6/fam_box5_d6{ctl,g6}_*, report in the log
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24_b18d6; X=$D/box5_g6x_d6.npz
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24 BOX_SLOTS=6
arm() { [ -f $D/fam_$1_VAL_DONE ] || python box/drivers/box5_rss.py env $2 B18_VD=6 MODE=val DIR=$D PRE=v6_ NAME=$1 SEEDS=1,2 NMAX=960 \
    N_THREADS=24 python box/box5_famx_d6.py > box/logs/box5_fam_$1.log 2>&1; grep -E "split check|FEXTRA|AUC at|VAL |box5_rss" box/logs/box5_fam_$1.log; }
arm box5_d6ctl "" & a=$!
until [ -f $X ] && ! pgrep -f "OUT=$X" >/dev/null; do sleep 30; done; grep -E "G5X_OK|box5_rss" box/logs/box5_g6x_d6.log | cut -c1-120
arm box5_d6g6 "FEXTRA=$X" & b=$!
wait $a; wait $b
python - <<'PY'
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
D = "box/work/k24_b18d6/"; T = np.load("data/train.npz")
R = np.load(D + "v6_Rva.npy"); y = np.load(D + "v6_yva.npy"); ev = T["r_ev"][R]
c = np.load(D + "fam_box5_d6ctl_pva_bag.npy"); g = np.load(D + "fam_box5_d6g6_pva_bag.npy")
assert np.array_equal(np.load(D + "fam_box5_d6ctl_Rva.npy"), R) and np.array_equal(np.load(D + "fam_box5_d6g6_Rva.npy"), R)
rng = np.random.default_rng(0); ue = np.unique(ev); fold = pd.Series(rng.integers(0, 4, len(ue)), index=ue).loc[ev].values
a = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
d = [a(g, fold == f) - a(c, fold == f) for f in range(4)]
df = pd.DataFrame({"e": ev, "c": c, "g": g}); gb = df.groupby("e")
rc, rg = gb["c"].rank(), gb["g"].rank(); rc -= rc.groupby(df.e).transform("mean"); rg -= rg.groupby(df.e).transform("mean")
rho = ((rc * rg).groupby(df.e).sum() / np.sqrt((rc ** 2).groupby(df.e).sum() * (rg ** 2).groupby(df.e).sum()).replace(0, np.nan)).mean()
print(f"G6D6 day-6 (5 frames, {len(y):,} rows, {len(ue):,} events): control {a(c):.5f}  G6 {a(g):.5f}  d {a(g) - a(c):+.5f}  "
      f"event folds {np.round(d, 5)} ({sum(x > 0 for x in d)}/4)  within rho G6 vs ctl {rho:.4f}")
PY
echo "=== G6 day-6 check done $(date '+%F %T')"
