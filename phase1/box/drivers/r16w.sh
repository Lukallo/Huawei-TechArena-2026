#!/usr/bin/env bash
# magpie R16 amendment (claude-dev@4fd8725, box1): weighted-likelihood bootstrap sphfits b=0..16, then mg_r8_eval at M = 1/2/4/8/16.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; mkdir -p box/work/r16; PY=.venv/bin/python
export DATA_DIR=box/work/k24 PYTHONPATH=. VAL_DAY=4 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=4 R10_MODE=umix_nc SF_WARM_W=1.5 OUT_DIR=box/work/r16 OMP_NUM_THREADS=4
for b in $(seq 0 16); do BOOT=$b $PY -u box/magpie_r16_sphfit.py > box/logs/r16w_b$b.log 2>&1 & done; wait
unset DATA_DIR; C=$(ls box/work/r16/*_cu0_own_wb0_nd1.npy | head -1); echo "control $C"
for g in '*_wboot*.npy' '*_wboot1.npy' '*_wboot[12].npy' '*_wboot[1-4].npy' '*_wboot[1-8].npy'; do
  echo "=== BAG $g"; $PY tools/loop/mg_r8_eval.py $C "BAG=box/work/r16/$g" 2>&1 | grep -E '^\[a|a\+c|BAG|control|NLL' | head -12
done > box/logs/r16w_eval.log
cat box/logs/r16w_eval.log
