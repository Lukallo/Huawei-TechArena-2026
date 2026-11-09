#!/usr/bin/env bash
# box4 J40b: 'oo' fine-tune vectors (JOB-magpie-31 lineage b3oo24) in a NO-backbone production family + G6, vs the same-recipe
# control lineage b3ctl24; gated as an addition over combo9 with box/pretest.py (base box/work/combo9/combo9_va.npy).
# Lineages live in box4's job worktree ../job_b3/box/work/{b3oo24,b3ctl24}. Finals only if arm passes and beats control.
#   nohup bash box/drivers/box4_j40b.sh > box/logs/box4_j40b.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; JB=$(cd $B/../job_b3/box/work && pwd -P)
say() { echo "$(date -u '+%F %T') UTC $*"; }
export OMP_NUM_THREADS=22 OPENBLAS_NUM_THREADS=22 MKL_NUM_THREADS=22
say "J40b start"
g6() { L=$1; m=$2; o=$B/box/work/box4_g6x_${L}_$m.npz
  [ -f $o ] || G6=1 MODE=$m CACHE=$JB/$L OUT=$o $PK python -u box/box3_g5_extra.py > box/logs/box4_j40b_g6_${L}_$m.log 2>&1
  [ -f $o ] && echo "  g6 $L $m ok $(grep -h 'Maximum resident' box/logs/box4_j40b_g6_${L}_$m.log)" || echo "  g6 $L $m FAILED"; }
g6 b3oo24 val & g6 b3ctl24 val & g6 b3oo24 final & g6 b3ctl24 final & wait
fam() { L=$1; N=$2; m=$3
  [ -f $JB/$L/fam_${N}_$( [ $m = val ] && echo VAL || echo FINAL )_DONE ] || NOINIT=1 FEXTRA=$B/box/work/box4_g6x_${L}_$m.npz MODE=$m DIR=$JB/$L \
     NAME=$N SEEDS=1,2 N_THREADS=22 $PK python box/box3_famx.py > box/logs/box4_j40b_fam_${N}_$m.log 2>&1
  grep -hE "FEXTRA|VAL |wrote|Maximum resident" box/logs/box4_j40b_fam_${N}_$m.log | sed "s/^/  $N $m: /"; }
say "families val"; fam b3oo24 box4_b3oo_g6ni val & fam b3ctl24 box4_b3ctl_g6ni val & wait
for p in "b3oo24 box4_b3oo_g6ni" "b3ctl24 box4_b3ctl_g6ni"; do set -- $p
  python box/pretest.py --name $2 --val $JB/$1/fam_$2_pva_bag.npy --val-rows $JB/$1/fam_$2_Rva.npy > box/logs/box4_j40b_pretest_$2.log 2>&1
  grep -hE "alone|PRETEST" box/logs/box4_j40b_pretest_$2.log; done
python - "$JB" <<'PY'
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata; from sklearn.metrics import roc_auc_score
JB = sys.argv[1]; Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
ev = np.load("data/train.npz")["r_ev"][vri]; fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
def ld(L, N):
    v = np.load(f"{JB}/{L}/fam_{N}_pva_bag.npy").ravel(); r = np.load(f"{JB}/{L}/fam_{N}_Rva.npy")
    return v[pd.Series(np.arange(len(r)), index=r).reindex(vri).values.astype(int)]
a, c = ld("b3oo24", "box4_b3oo_g6ni"), ld("b3ctl24", "box4_b3ctl_g6ni")
fa = np.array([roc_auc_score(y[fold == f], a[fold == f]) for f in range(4)]); fc = np.array([roc_auc_score(y[fold == f], c[fold == f]) for f in range(4)])
print(f"STANDALONE arm - ctl {roc_auc_score(y, a) - roc_auc_score(y, c):+.5f} folds {np.round(fa - fc, 5)} ({int((fa > fc).sum())}/4)")
PY
say "J40b val stage done (finals decided after reading the pretests)"
