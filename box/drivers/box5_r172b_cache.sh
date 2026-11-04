#!/usr/bin/env bash
# R172b (box5 lineage owner, Marsellus 15:50 GO): the K16 production lineage (= fam2.sh recipe exactly: build_ft + sphfit per cut, FT_LOGW 0.3
# FT_EPOCHS 16, K_SVD 16; pipeline.py val with fam2's BASE flags) on a CUT-MATCHED twin dir (box6_r172 generator, fixed strict-ts fmt), to get the
# TRAINING frames only (mia 15:46 (1): the twin has no events >= its cut, so the val block is empty; pipeline saves {pt_}Xtr/ytr/Rtr before
# building val). marla 15:52 prereg: DATA_DIR = the twin dir ITSELF (every vector / feature file lives there), CACHE_PRE=tw_.
# Args: <twin dir> <score day D>.
set -uo pipefail; cd "$(dirname "$0")/../.."; R=$(pwd -P); . .venv/bin/activate
W=$(readlink -f $1); D=$2; K=16
for f in train eval meta; do [ -f $W/$f.npz ] && [ ! -L $W/$f.npz ] || { echo "missing / symlinked $W/$f.npz"; exit 1; }; done
python -c "import json, numpy as np; c=json.load(open('$W/r6_twin3.json'))['cut']; t=np.load('$W/train.npz')['e_ts']; assert c == 1737331200 + $D * 86400 and t.max() < c, (c, t.max()); print('twin cut', c, 'events', len(t))" || exit 1
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export DATA_DIR=$W OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
prep_day() { d=$1; c=$((1737331200 + d * 86400))
  ls $W/ft_c${c}_k${K}_*.npz >/dev/null 2>&1 || env K_SVD=$K $FT N_THREADS=4 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
  [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT N_THREADS=4 python sphfit.py > $W/prep_sph_d$d.log 2>&1
  echo "  $W prep day$d $(date -u +%T) $(ls $W/ft_c${c}_k${K}_*.npz $W/sphfit_c${c}_k${K}_lw.npy 2>/dev/null | wc -l)/2"; }
for d in $(seq 1 $D); do prep_day $d & done; wait
mkdir -p $W/run; (cd $W/run && env $BASE K_SVD=$K VAL_DAY=$D CACHE_PRE=tw_ CACHE_ONLY=1 N_THREADS=16 OMP_NUM_THREADS=8 DATA_DIR=$(readlink -f $W) \
  python $R/pipeline.py val > $(readlink -f $W)/pipe.log 2>&1); echo "  pipeline exit $? ($W)"
[ -f $W/tw_Xtr.npy ] && echo "  $W tw_Xtr $(python -c "import numpy as np;print(np.load('$W/tw_Xtr.npy',mmap_mode='r').shape)")" || echo "  $W NO tw_Xtr"
echo "R172b cache done $W $(date -u +%T)"
