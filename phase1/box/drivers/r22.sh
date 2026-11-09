#!/usr/bin/env bash
# magpie R22 (claude-dev@13ecacd, box1): 4 arms (R22_OFF x R22_SKW) of the R10 umix_nc w1.5 sphfit on box1's K24 lineage @C4, then mg_r8_eval.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; PY=.venv/bin/python
export DATA_DIR=box/work/k24 PYTHONPATH=. VAL_DAY=4 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=8 OMP_NUM_THREADS=8 R10_MODE=umix_nc SF_WARM_W=1.5 OUT_DIR=box/work/r22
R22_OFF=1 R22_SKW=0 $PY -u box/magpie_r22_sphfit.py > box/logs/r22_10.log 2>&1 &
sleep 60   # let arm 10 build the K20 group cache first
for a in '0 0' '0 1' '1 1'; do set -- $a; R22_OFF=$1 R22_SKW=$2 $PY -u box/magpie_r22_sphfit.py > box/logs/r22_$1$2.log 2>&1 & done; wait
unset DATA_DIR; ls box/work/r22/*.npy
$PY tools/loop/mg_r8_eval.py box/work/r22/sphfit*.npy > box/logs/r22_eval.log 2>&1
grep -h 'lam' box/logs/r22_*.log | tail -8; grep '\[a' box/logs/r22_eval.log
