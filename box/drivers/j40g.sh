#!/usr/bin/env bash
# box1 J40g: Q14 SGNS item2vec (sg16) + arm L4 (sg16l4) at the K24 val cutoffs (days 1,2,3 = train blocks, 4 = C4 test),
# 8 trainings x 4 threads in parallel (32 threads), then assemble box/work/q14/{sg16,sg16l4}_val.npz, then the pre-test.
#   nohup bash box/drivers/j40g.sh > box/logs/j40g.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
say() { echo "$(date -u '+%F %T') UTC $*"; }
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
EP=${EPOCHS:-30}
say "J40g start (EPOCHS=$EP)"
for A in sg16 sg16l4; do for d in 1 2 3 4; do c=$((1737331200 + d * 86400))
  [ -f box/work/q14/emb_${A}_c$c.npz ] && continue
  STEP=train CUT=$c ARM=$A EPOCHS=$EP N_THREADS=4 /usr/bin/time -v python -u box/q14_sgns_c.py > box/logs/j40g_train_${A}_d$d.log 2>&1 &
done; done; wait
grep -h "EMB_OK\|Maximum resident" box/logs/j40g_train_*.log
for A in sg16 sg16l4; do STEP=assemble ARM=$A python -u box/q14_sgns_c.py > box/logs/j40g_asm_$A.log 2>&1 & done; wait
grep -h "Q14X_OK" box/logs/j40g_asm_*.log
say "pretest"; NT=32 python -u box/q14_pretest.py > box/logs/j40g_pretest.log 2>&1; tail -30 box/logs/j40g_pretest.log
say "J40g done"
