#!/usr/bin/env bash
# osprey (laptop 11:29): J26 K20 R25 twin of box6_j26k20a on box6's own K20 lineage (box6_fam2.sh k20 20).
# 1 R10 umix_nc w1.5 sphfit d1-4 -> 2 R18 (box6_r18_model.pt, zero-click guard) -> 3 R25 (r25_build.py; the sALS16 / l1PQ fits are data-only
# and reused from box/work/osp_r25) -> 4 K20 val cache with SPHFIT_TAG=_r25g (as item2cols step 2, K_SVD=20; waits for combo13's final
# cache on box6) -> 5 J26 K20 val nets seeds 0-3 on box6_j26k20 arm-a inputs (K20 rows) -> pretest over combo10bag4 -> upload.
set -uo pipefail
cd "$(dirname "$0")/../.."; B=$PWD; . .venv/bin/activate
K=box/work/k20; R=box/work/osp_r25; M=box/work/osp_r18; PK=box/drivers/box6_peak.py; L=box/logs; O=box/work/box6_j26k20
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
CUTS="1737417600 1737504000 1737590400 1737676800"
step123() { c=$1; d=$(( (c - 1737331200) / 86400 ))
  [ -f $K/sphfit_c${c}_k20_lw_r10umix_nc_w1.5.npy ] || env PYTHONPATH=$B DATA_DIR=$K K_SVD=20 FT_LOGW=0.3 FT_EPOCHS=16 VAL_DAY=$d N_THREADS=8 OMP_NUM_THREADS=8 \
     R10_MODE=umix_nc SF_WARM_W=1.5 python -u box/osprey_sphfit_r10.py > $L/osp_k20r25_sph_c$c.log 2>&1
  STEP=feat DATA_DIR=data VHAT=$K/sphfit_c${c}_k20_lw_r10umix_nc_w1.5.npy CUT=$c OUT=$M/real_feat_k20_c$c.npz python -u box/osprey_r18.py > $L/osp_k20r25_feat_c$c.log 2>&1
  STEP=apply FEAT=$M/real_feat_k20_c$c.npz MODEL=$M/mixer.pt OUT=$K/sphfit_c${c}_k20_r18g.npy python -u box/osprey_r18.py > $L/osp_k20r25_apply_c$c.log 2>&1
  OMP_NUM_THREADS=8 python -u box/r25_build.py data $c $K/sphfit_c${c}_k20_r18g.npy $R/sals16_c$c.npy $R/l1pq_c$c.npy $K/sphfit_c${c}_k20_r25g.npy > $L/osp_k20r25_build_c$c.log 2>&1
  say "c$c: $(grep -h 'best dev' $L/osp_k20r25_sph_c$c.log | cut -c1-60) | $(tail -n 1 $L/osp_k20r25_build_c$c.log | cut -c1-90)"; }
for c in $CUTS; do step123 $c & done; wait
for c in $CUTS; do [ -f $K/sphfit_c${c}_k20_r25g.npy ] || { say "missing R25 K20 c$c"; exit 1; }; done
# 4. K20 R25 val cache (after combo13's R18 final cache on box6 is built)
until [ -f box/work/i2c_r18g/final_meta.txt ]; do sleep 60; done
W=box/work/i2c20_r25g; mkdir -p $W
for f in $K/train.npz $K/eval.npz $K/meta.npz $K/ft_c*_k20_*.npz $K/sphfit_c*_k20_lw.npy $K/sphfit_c*_k20_r25g.npy; do ln -sf $(cd $(dirname $f) && pwd -P)/$(basename $f) $W/$(basename $f); done
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
[ -f $W/VAL_CACHE_DONE ] || { OMP_NUM_THREADS=8 python $PK env $BASE SPHFIT_TAG=_r25g K_SVD=20 VAL_DAY=4 CACHE_PRE=v_ N_THREADS=16 DATA_DIR=$W python pipeline.py val > $L/osp_k20r25_val.log 2>&1; [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE; }
cmp -s $K/v_Rtr.npy $W/v_Rtr.npy && cmp -s $K/v_Rva.npy $W/v_Rva.npy || { say "K20 R25 cache rows differ from box/work/k20"; exit 1; }
say "K20 R25 val cache done"
# 5. J26 K20 nets
net() { s=$1; [ -f $W/v_osp_j26k20r25_va_seed$s.npy ] || EXPO_TR=$O/mx_a_tr.npy EXPO_VA=$O/mx_a_va.npy LOSS=mnl SEED=$s TAG=osp_j26k20r25 DATA_DIR=$W CACHE_PRE=v_ \
    N_THREADS=20 python $PK python box/box3_mnlx.py val > $L/osp_j26k20r25_s$s.log 2>&1; grep -h SlateNet $L/osp_j26k20r25_s$s.log; }
net 0 & net 1 & net 2 & net 3 & wait
python - <<'P'
import numpy as np; from scipy.stats import rankdata
W = "box/work/i2c20_r25g/"; v = [np.load(W + f"v_osp_j26k20r25_va_seed{s}.npy") for s in range(4)]
np.save("../box6_tmp/r10/box6_j26k20r25_va.npy", (rankdata(v[0]) + rankdata(v[1])) / (2 * len(v[0])))
np.save("../box6_tmp/r10/box6_j26k20r25s4_va.npy", sum(rankdata(x) for x in v) / (4 * len(v[0])))
P
cp $K/v_Rva.npy ../box6_tmp/r10/box6_j26k20r25_Rva.npy
for n in box6_j26k20r25 box6_j26k20r25s4; do python box/pretest.py --name ${n}_c10b4 --val ../box6_tmp/r10/${n}_va.npy --val-rows $K/v_Rva.npy --base ../box6_dl/box2_combo10bag4_va.npy 2>&1 | grep -E "^PRETEST|alone"; done
for f in box6_j26k20r25_va box6_j26k20r25s4_va box6_j26k20r25_Rva; do python box/ghrel.py upload box-results ../box6_tmp/r10/$f.npy; done
say J26K20R25_VAL_DONE
