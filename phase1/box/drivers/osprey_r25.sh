#!/usr/bin/env bash
# osprey: R25 vectors (laptop 10:15 recipe: box/r25_sals_any.py x2 + box/r25_build.py on osprey's guarded R18 _r18g) per cutoff, K24, box6 lineage.
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate; K=box/work/k24; W=box/work/osp_r25; mkdir -p $W; L=box/logs
one() { c=$1; [ -f $K/sphfit_c${c}_k24_r25g.npy ] && return 0
  OMP_NUM_THREADS=8 python -u box/r25_sals_any.py data $c 0.25 rand $W/sals16_c$c.npy > $L/osp_r25_sals_c$c.log 2>&1 &
  OMP_NUM_THREADS=8 python -u box/r25_sals_any.py data $c 0.1 svd $W/l1pq_c$c.npy > $L/osp_r25_l1pq_c$c.log 2>&1 & wait
  OMP_NUM_THREADS=8 python -u box/r25_build.py data $c $K/sphfit_c${c}_k24_r18g.npy $W/sals16_c$c.npy $W/l1pq_c$c.npy $K/sphfit_c${c}_k24_r25g.npy > $L/osp_r25_build_c$c.log 2>&1
  echo "c$c: $(tail -n 1 $L/osp_r25_build_c$c.log | cut -c1-160)"; }
for c in ${CUTS:-1737417600 1737504000 1737590400 1737676800}; do one $c & done; wait; echo R25_DONE
