#!/usr/bin/env bash
# A1/A2/A4 pre-test (box/embtest.py) at K=$1 in box/work/emb: ref first (builds the production FT cache), then oo/cat/pw in parallel.
#   nohup bash box/drivers/emb.sh 14 > box/logs/emb_k14.log 2>&1 &      done marker: box/work/emb/EMB_K$1_DONE
set -e
cd "$(dirname "$0")/../.."; . .venv/bin/activate
K=$1; W=box/work/emb; mkdir -p $W
for f in train eval meta; do [ -e $W/$f.npz ] || ln -s ../../../data/$f.npz $W/$f.npz; done
export DATA_DIR=$W K_SVD=$K FT_LOGW=0.3 FT_EPOCHS=16 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
run() { [ -f $W/embtest_$1_k$K.json ] || /usr/bin/time -v env VARIANT=$1 python box/embtest.py > $W/embtest_$1_k$K.log 2>&1;
        grep -hE "EMBTEST|Maximum resident" $W/embtest_$1_k$K.log; }
run ref
run oo & run cat & run pw & wait
touch $W/EMB_K${K}_DONE; echo "EMB K$K done $(date '+%F %T')"
