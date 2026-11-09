#!/usr/bin/env bash
# box4 R23b (magpie 10:43): clean test of R23. Worktree ../box4_r23 (twin v3 + twin sphfit from R23), mg_r23_langevin.py @ loop-magpie 4dee7b0.
# Arms in parallel: A PARAMS=est NOISE=1 (realistic posterior predictive); B PARAMS=true NOISE=0 (MAP with true params);
# C PARAMS=est NOISE=0 (MAP with estimated params). R23's true-param samples kept as work_c5/r23_true.npz. Then the 5-arm oracle.
#   nohup bash box/drivers/box4_r23b.sh > box/logs/box4_r23b.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); W=$(cd $B/../box4_r23 && pwd -P); cd $W; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; L=$B/box/logs; export PYTHONPATH=.
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "R23b start"
arm() { n=$1; shift; [ -f work_c5/r23_$n.npz ] || env "$@" OUTS=work_c5/r23_$n.npz NT=16 $PK python -u tools/loop/mg_r23_langevin.py > $L/box4_r23b_$n.log 2>&1; tail -n 2 $L/box4_r23b_$n.log | sed "s/^/  $n: /"; }
arm est PARAMS=est NOISE=1 BURN=1500 STEPS=6000 THIN=60 EPS0=0.1 &
arm truemap PARAMS=true NOISE=0 BURN=1500 STEPS=600 THIN=600 EPS0=0.1 &
arm estmap PARAMS=est NOISE=0 BURN=1500 STEPS=600 THIN=600 EPS0=0.1 &
wait
grep -hE "fit|beta|gamma|c1" $L/box4_r23b_est.log | head -4
say "oracle (5 arms)"
ARMS="Q=work_c4/twin3/sphfit_c1737676800_k14_lw.npy,P=work_c5/r23_est.npz,P=work_c5/r23_truemap.npz,P=work_c5/r23_estmap.npz,P=work_c5/r23_true.npz" $PK python -u tools/loop/mg_c4_oracle.py > $L/box4_r23b_oracle.log 2>&1
tail -n 12 $L/box4_r23b_oracle.log
say "R23b done"
