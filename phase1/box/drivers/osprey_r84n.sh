#!/usr/bin/env bash
# osprey R84n: the R84 net (box/osprey_r84.py, 8 epochs, the shipped recipe) on box1's round-6 model-ready frames, per prefix:
#   wait for the 7 <PFX>* files, download into ../box6_dl/<tag>, 4 seeds val, rank-avg, pretest vs combo13s, upload box6_r84<tag>_{va,Rva}.
cd "$(dirname "$0")/../.."; . .venv/bin/activate
PFX=$1; TAG=$2; D=../box6_dl/$TAG; mkdir -p $D
until [ "$(PFX=$PFX python ../box6_tmp/r84_list.py 2>/dev/null | wc -l)" -ge 7 ]; do sleep 60; done
( cd $D && for n in $(cd ../../Huawei-TechArena-2026 && PFX=$PFX python ../box6_tmp/r84_list.py); do [ -f ${n#$PFX} ] || { python ../../Huawei-TechArena-2026/box/ghrel.py download box-results $n >/dev/null && mv $n ${n#$PFX}; }; done )
echo "[$TAG] frames: $(ls $D | wc -l) files, $(du -sh $D | cut -f1)"
for s in 0 1 2 3; do VARIANT=$TAG FRAMES=$D OUT=$D SEED=$s EPOCHS=8 N_THREADS=12 python -u box/osprey_r84.py > box/logs/osprey_r84${TAG}_s$s.log 2>&1 & done; wait
python - <<P
import numpy as np; from scipy.stats import rankdata; from sklearn.metrics import roc_auc_score
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"]; v = [np.load(f"$D/r84${TAG}_val_seed{s}.npy") for s in range(4)]
p = sum(rankdata(x) for x in v) / (4 * len(y)); np.save("../box6_tmp/r10/box6_r84${TAG}_va.npy", p); np.save("../box6_tmp/r10/box6_r84${TAG}_Rva.npy", Z["va_rowidx"])
a = np.load("../box6_tmp/r10/box6_r84s4_va.npy")
print("[$TAG] seeds", [round(roc_auc_score(y, x), 5) for x in v], "4-seed", round(roc_auc_score(y, p), 5), "| Spearman vs R84s4", round(np.corrcoef(rankdata(p), rankdata(a))[0, 1], 4))
P
python box/pretest.py --name osp_r84${TAG}_c13s --val ../box6_tmp/r10/box6_r84${TAG}_va.npy --base ../box6_dl/r89/box2_combo13s_va.npy 2>&1 | grep -E "^PRETEST|alone"
for f in box6_r84${TAG}_va box6_r84${TAG}_Rva; do python box/ghrel.py upload box-results ../box6_tmp/r10/$f.npy 2>&1 | tail -1; done
echo "R84N_${TAG}_DONE"
