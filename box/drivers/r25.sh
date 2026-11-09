#!/usr/bin/env bash
# box1 (laptop 10:15): R25 = unit(0.65 R18g + 0.35 aligned sALS16/l1PQ) on box1's K24 lineage, days 1-7 -> sphfit_c<c>_k24_r25gb1.npy
# R18 input: box/work/r18tw (d1-4 _r18gb1, d5-7 _r18g). Uploads each file to box-results as it lands (d1-4 first).
cd "$(dirname "$0")/../.."; . .venv/bin/activate; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
D=box/work/k24; O=box/work/r25
one() { c=$1; python box/r25_sals_any.py $D $c 0.25 rand $O/sals16_c$c.npy > box/logs/r25_s_$c.log 2>&1 &
  python box/r25_sals_any.py $D $c 0.1 svd $O/l1pq_c$c.npy > box/logs/r25_l_$c.log 2>&1 & wait
  python box/r25_build.py $D $c box/work/r18tw/sphfit_c${c}_k24_r18tw.npy $O/sals16_c$c.npy $O/l1pq_c$c.npy $O/sphfit_c${c}_k24_r25gb1.npy >> box/logs/r25_b.log 2>&1; }
for d in 1 2 3 4 5 6 7; do one $((1737331200 + d*86400)) & done; wait
for d in 1 2 3 4 5 6 7; do f=$O/sphfit_c$((1737331200 + d*86400))_k24_r25gb1.npy; [ -f $f ] && python box/ghrel.py upload box-results $f; done
touch $O/DONE
