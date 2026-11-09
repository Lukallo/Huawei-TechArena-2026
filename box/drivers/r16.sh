#!/usr/bin/env bash
# magpie R16 (box1): 17 bootstrap sphfits (b=0 control, R10 umix_nc w1.5) on box1's K24 lineage, then mg_r8_eval.py.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; mkdir -p box/work/r16; PY=.venv/bin/python
export DATA_DIR=box/work/k24 PYTHONPATH=. VAL_DAY=4 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=4 R10_MODE=umix_nc SF_WARM_W=1.5 OUT_DIR=box/work/r16 OMP_NUM_THREADS=4
for b in $(seq 0 16); do BOOT=$b $PY -u box/magpie_r16_sphfit.py > box/logs/r16_b$b.log 2>&1 & done; wait
ls box/work/r16/ | head -20
unset DATA_DIR
$PY tools/loop/mg_r8_eval.py box/work/r16/*_boot0*.npy 'BAG=box/work/r16/*_boot[1-9]*.npy' > box/logs/r16_eval.log 2>&1
cat box/logs/r16_eval.log | tail -20
