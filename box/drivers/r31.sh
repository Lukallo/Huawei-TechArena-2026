#!/usr/bin/env bash
# box1: magpie R31(b) — sALS16 / l1PQ views aligned into R18g's frame, passed through osprey's R18 mixer, then the R30 grid; days 3 and 4.
cd "$(dirname "$0")/../.."; . .venv/bin/activate; export OMP_NUM_THREADS=8
D=box/work/k24; R=box/work/r25; G=box/work/r18; O=box/work/r31; M=$G/r18_model.pt   # = box6_r18_model.pt (md5 f5bba8f5)
one() { c=$1; v=$2
  python box/magpie_r31_align.py $D $c $G/sphfit_c${c}_k24_r18gb1.npy $R/${v}_c$c.npy $O/${v}al_c$c.npy &&
  STEP=feat DATA_DIR=$D VHAT=$O/${v}al_c$c.npy CUT=$c OUT=$O/f_${v}_c$c.npz python box/osprey_r18.py &&
  STEP=apply FEAT=$O/f_${v}_c$c.npz MODEL=$M OUT=$O/${v}r18_c$c.npy python box/osprey_r18.py; }
for c in 1737590400 1737676800; do for v in sals16 l1pq; do one $c $v > box/logs/r31_${v}_$c.log 2>&1 & done; done; wait
for c in 1737590400 1737676800; do X=""; [ $c = 1737590400 ] && X="CUT=$c"
  env $X R18G=$G/sphfit_c${c}_k24_r18gb1.npy SALS=$O/sals16r18_c$c.npy L1PQ=$O/l1pqr18_c$c.npy python tools/loop/mg_r30_grid.py > box/logs/r31_grid_$c.log 2>&1 & done; wait
touch $O/DONE
