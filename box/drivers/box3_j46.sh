#!/usr/bin/env bash
# box3 J46: K24 production family with avgsals vectors (sphfit (+) signed-ALS average, magpie tools/loop/mg_c5_avgsals.py, W 0.65),
# + G6 (box3_famx.py FEXTRA), seeds 1,2; vs the same-recipe control box3_k24g6 (k24 sphfit _lw + G6, seeds 1,2, val 0.81470).
# Gates: house vs pool + kept; pretest as an ADDITION over combo10 (and the control's, for the arm - control difference).
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
S=box/work/k24; A=box/work/k24avg; W=box/work/box3
echo "== J46 start $(date -u +%T)"
# 1. avgsals vectors next to the production sphfit files (new files only)
DATA_DIR=$S K=24 IN_TAG=_lw OUT_TAG=_avgsals DAYS=1,2,3,4,5,6,7 OMP_NUM_THREADS=12 python -P tools/loop/mg_c5_avgsals.py > box/logs/box3_j46_avgsals.log 2>&1
ls $S/sphfit_c*_k24_avgsals.npy | wc -l
# 2. lineage dir with the prep files linked (fam2.sh then skips build_ft/sphfit) + caches with SPHFIT_TAG=_avgsals
mkdir -p $A/F
for f in $S/ft_c*_k24_*.npz $S/sphfit_c*_k24_lw.npy $S/sphfit_c*_k24_avgsals.npy; do ln -sf $(pwd -P)/$f $A/$(basename $f); done
bash box/drivers/fam2.sh k24avg 24 "SPHFIT_TAG=_avgsals" > box/logs/box3_fam_k24avg.log 2>&1
cmp <(python -c "import numpy as np;print(np.load('$S/v_Rtr.npy').tobytes().hex()[:64], len(np.load('$S/v_Rtr.npy')))") <(python -c "import numpy as np;print(np.load('$A/v_Rtr.npy').tobytes().hex()[:64], len(np.load('$A/v_Rtr.npy')))") && echo "rows = k24's"
# 3. family + G6 (g6x rows asserted inside famx against this cache), seeds 1,2
FEXTRA=$W/g6x_val.npz MODE=val DIR=$A NAME=box3_k24avg_g6 SEEDS=1,2 N_THREADS=64 /usr/bin/time -v python box/box3_famx.py > box/logs/box3_j46_fam_val.log 2>&1
# 4. gates
python box/gate.py gate --name box3_k24avg_g6 --val $A/fam_box3_k24avg_g6_pva_bag.npy --val-rows $A/fam_box3_k24avg_g6_Rva.npy > box/logs/box3_gate_j46.log 2>&1 || true
for n in box3_k24avg_g6:$A box3_k24g6:$S; do nm=${n%%:*}; d=${n##*:}
  python box/pretest.py --name ${nm}_c10 --val $d/fam_${nm}_pva_bag.npy --val-rows $d/fam_${nm}_Rva.npy --base $W/repro/combo10_va.npy > box/logs/box3_pretest_j46_$nm.log 2>&1 || true; done
touch $W/J46_VAL_DONE; echo "== J46 val done $(date -u +%T)"
