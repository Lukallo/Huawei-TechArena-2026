#!/usr/bin/env bash
# box4 R23b follow-up (magpie 10:46): oracle with the production-like full-feature sphfit arm V= first (decision bar A vs V),
# plus Q, A (est), B (truemap), C (estmap), R23 (true). Waits for box4_r23b.sh's "R23b done" line (a log file, not a process).
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); W=$(cd $B/../box4_r23 && pwd -P); L=$B/box/logs
until grep -q "R23b done" $L/box4_r23b.log 2>/dev/null; do grep -q Traceback $L/box4_r23b.log 2>/dev/null && exit 1; sleep 20; done
cd $W; . .venv/bin/activate; export PYTHONPATH=.
S=work_c4/twin3/sphfit_c1737676800_k14_lw.npy
ARMS="V=$S,Q=$S,P=work_c5/r23_est.npz,P=work_c5/r23_truemap.npz,P=work_c5/r23_estmap.npz,P=work_c5/r23_true.npz" \
  python $B/box/drivers/box4_peak.py python -u tools/loop/mg_c4_oracle.py > $L/box4_r23b_oracle_v.log 2>&1
tail -n 12 $L/box4_r23b_oracle_v.log; echo "$(date -u '+%F %T') UTC R23b V-oracle done"
