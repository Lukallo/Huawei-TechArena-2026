#!/usr/bin/env bash
# box2 combo2 variants, one at a time (fork pool + threaded BLAS deadlocked when three ran at once): single-threaded BLAS
cd "$(git rev-parse --show-toplevel)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for k in ${KS:-2a 2b 2c}; do
  /usr/bin/time -v .venv/bin/python -u box/box2_combo.py --kept-combo box/work/box2_kept_combo$k.json --out box2_a2_combo$k.csv \
    --nb 16 --jobs ${JOBS:-60} > box/logs/box2_combo$k.log 2> box/logs/box2_combo$k.time
  echo "EXIT $?" > box/logs/box2_combo$k.done
done
