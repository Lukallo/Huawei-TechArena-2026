#!/usr/bin/env bash
# box4 R23 (laptop 10:08): magpie's twin Bayes-ceiling chain at our data volume. Worktree ../box4_r23 = loop-magpie@4fbab32
# (data/ links to the real npz). Steps (each skipped if its output exists): (1) real K14 FT at C4 (pipeline defaults: e8, no
# logw) -> data/ft_c1737676800_k14_r0.4_c0.35_e8.npz, needed by the twin generator; (2) twin v3 (mg_c4_twin3.py, seeded);
# (3) pipeline format (mg_c4_twin3_fmt.py); (4) K14 FT on the twin; (5) lsphfit on the twin -> work_c4/twin3/sphfit_c..._k14_lw.npy;
# (6) Langevin BURN=1500 STEPS=6000 THIN=60 EPS0=0.1; (7) oracle ARMS Q=twin sphfit, P=posterior predictive, ab=truth.
# py3.9 venv: no `python -P`; PYTHONPATH=. instead.   nohup bash box/drivers/box4_r23.sh > box/logs/box4_r23.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); W=$(cd $B/../box4_r23 && pwd -P); cd $W; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; L=$B/box/logs; C4=1737676800; export PYTHONPATH=.
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "R23 start in $W"; mkdir -p work_c4/twin3 work_c5
[ -f data/ft_c${C4}_k14_r0.4_c0.35_e8.npz ] || { say "(1) real K14 FT"; DATA_DIR=data K_SVD=14 N_THREADS=16 $PK python -u build_ft.py 4 > $L/box4_r23_ft_real.log 2>&1; }
[ -f work_c4/twin3/twin.npz ] || { say "(2) twin v3"; OMP_NUM_THREADS=16 $PK python -u tools/loop/mg_c4_twin3.py > $L/box4_r23_twin.log 2>&1; }
[ -f work_c4/twin3/train.npz ] || { say "(3) twin format"; $PK python -u tools/loop/mg_c4_twin3_fmt.py > $L/box4_r23_fmt.log 2>&1; }
[ -f work_c4/twin3/ft_c${C4}_k14_r0.4_c0.35_e8.npz ] || { say "(4) twin K14 FT"; DATA_DIR=work_c4/twin3 K_SVD=14 N_THREADS=16 $PK python -u build_ft.py 4 > $L/box4_r23_ft_twin.log 2>&1; }
[ -f work_c4/twin3/sphfit_c${C4}_k14_lw.npy ] || { say "(5) lsphfit on twin"; DATA_DIR=work_c4/twin3 VAL_DAY=4 K_SVD=14 N_THREADS=16 $PK python -u lsphfit.py > $L/box4_r23_lsphfit.log 2>&1; }
grep -hE "best dev|within" $L/box4_r23_lsphfit.log 2>/dev/null | tail -2 || true
[ -f work_c5/r23_samples.npz ] || { say "(6) Langevin 1500 + 6000"; BURN=1500 STEPS=6000 THIN=60 EPS0=0.1 NT=16 $PK python -u tools/loop/mg_r23_langevin.py > $L/box4_r23_langevin.log 2>&1; }
tail -n 12 $L/box4_r23_langevin.log
say "(7) oracle"; ARMS="Q=work_c4/twin3/sphfit_c${C4}_k14_lw.npy,P=work_c5/r23_samples.npz,ab" $PK python -u tools/loop/mg_c4_oracle.py > $L/box4_r23_oracle.log 2>&1
tail -n 30 $L/box4_r23_oracle.log
say "R23 done"
