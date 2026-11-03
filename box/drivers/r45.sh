#!/usr/bin/env bash
# box1 R45 (staged; launch only once magpie's real-data check (a) passes): real-data Langevin (box4_r45_langevin_real.py, box4's
# settings) at the given cutoffs, init from box1's R25 _r25gb1 vectors at that cutoff. Upload each npz to box-results.
#   nohup bash box/drivers/r45.sh <day> [<day> ...] > box/logs/r45.log 2>&1 &
cd "$(dirname "$0")/../.."; . .venv/bin/activate; mkdir -p box/work/r45
for d in "$@"; do c=$((1737331200 + d*86400)); (
  CUT=$c SPH_INIT=box/work/r25/sphfit_c${c}_k24_r25gb1.npy BURN=1500 STEPS=6000 THIN=60 EPS0=0.1 NT=16 OMP_NUM_THREADS=16 \
    OUTS=box/work/r45/r45_real_c$d.npz python -u box/box4_r45_langevin_real.py > box/logs/r45_c$d.log 2>&1 &&
  python box/ghrel.py upload box-results box/work/r45/r45_real_c$d.npz && echo "$(date -u +%T) c$d uploaded" || echo "$(date -u +%T) c$d FAILED" ) &
done; wait
