#!/usr/bin/env bash
# box1 R45-anchored at C4: arms k0=5, k0=20 (vMF anchor on V to R25), short chain (BURN 200 STEPS 1000 THIN 10, no anchor). Score each with
# mg_r45_score.py (POINT+PP, bar +0.0010).
cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/r45a; mkdir -p $O; c=1737676800; VI=box/work/r25/sphfit_c${c}_k24_r25gb1.npy
run() { n=$1; shift; env "$@" DATA_DIR=data CUT=$c VINIT=$VI PARAMS=est EPS0=0.1 NT=16 OMP_NUM_THREADS=16 OUTS=$O/r45_c4_$n.npz \
  python -u box/box1_r45_anchor.py > box/logs/r45a_$n.log 2>&1 &&
  CUT=$c VPOINT=$VI SAMPLES=$O/r45_c4_$n.npz OMP_NUM_THREADS=16 python -u tools/loop/mg_r45_score.py > box/logs/r45a_${n}_score.log 2>&1; }
run k5 ANCHOR_K0=5 BURN=1500 STEPS=6000 THIN=60 &
run k20 ANCHOR_K0=20 BURN=1500 STEPS=6000 THIN=60 &
run short ANCHOR_K0=0 BURN=200 STEPS=1000 THIN=10 &
wait; touch $O/DONE
