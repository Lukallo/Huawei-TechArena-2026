#!/usr/bin/env bash
# box6: G6 VAL_DAY=6 robustness check on box6's K20 lineage (box3 request 2 Nov 23:33 UTC; box5 does the same on K24).
# 1 day-6 K20 cache (= mg_b18_driver.sh build6: pipeline.py val VAL_DAY=6, fam2.sh BASE/FT flags, K_SVD=20, own dir k20_b18d6)
# 2 split check (mg_b18_nscale.py chk)  3 day-6 expo (EXPO_ONLY)  4 G6 extras at day-6 cutoffs (box3_g5_extra.py VAL_DAY=6)
# 5 control vs +G6 families (box/box6_famx_d6.py = family.py + B18 day-6 hooks [+ FEXTRA]), SEEDS 1,2, NMAX 1200.
set -uo pipefail
cd "$(dirname "$0")/../.."; ROOT=$PWD; . .venv/bin/activate
D=box/work/k20; K=20; VD=6; W6=${D}_b18d$VD; P6=v${VD}_; L=box/logs; PK=box/drivers/box6_peak.py; NT=${NT:-24}
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
mkdir -p $W6/run
if [ ! -f $W6/VAL_CACHE_DONE ]; then
  for f in $D/train.npz $D/eval.npz $D/meta.npz $D/ft_*.npz $D/sphfit_*.npy; do b=$(basename $f); [ -e $W6/$b ] || ln -s ../$(basename $D)/$b $W6/$b; done
  ( cd $W6/run && env $BASE K_SVD=$K VAL_DAY=$VD CACHE_PRE=$P6 N_THREADS=24 DATA_DIR=$ROOT/$W6 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
      MKL_NUM_THREADS=8 python $ROOT/$PK python -u $ROOT/pipeline.py val ) > $L/box6_g6d6_pipe.log 2>&1 || { say "day-6 pipeline FAILED"; exit 1; }
  cmp -s $W6/${P6}cols.txt $D/v_cols.txt || { say "day-6 columns differ from $D/v_cols.txt"; exit 1; }
  touch $W6/VAL_CACHE_DONE; fi
say "day-6 cache: $(grep -E 'VAL bag|peak RSS' $L/box6_g6d6_pipe.log | tail -2 | tr '\n' ' ')"
DIR6=$W6 PRE=$P6 VD=$VD python mg_b18_nscale.py chk | tail -2; DIR6=$W6 PRE=$P6 VD=$VD python mg_b18_nscale.py chk | grep -q CHK_OK || { say "split chk FAILED"; exit 1; }
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
[ -f $W6/expo_val_d$VD.npz ] || EXPO_ONLY=1 B18_VD=$VD MODE=val DIR=$W6 PRE=$P6 NAME=box6_expo SEEDS=1,2 N_THREADS=$NT \
    python $PK python -u box/box6_famx_d6.py > $L/box6_g6d6_expo.log 2>&1 || { say "expo FAILED"; exit 1; }
say "expo: $(tail -n 1 $L/box6_g6d6_expo.log)"
[ -f $W6/g6x_val_d$VD.npz ] || G6=1 VAL_DAY=$VD MODE=val CACHE=$W6 PRE=$P6 OUT=$W6/g6x_val_d$VD.npz DATA_DIR=data \
    python $PK python -u box/box3_g5_extra.py > $L/box6_g6d6_g6x.log 2>&1 || { say "G6 extras FAILED"; exit 1; }
say "g6x: $(tail -n 1 $L/box6_g6d6_g6x.log)"
fam() { n=$1; shift; [ -f $W6/fam_${n}_VAL_DONE ] || env "$@" B18_VD=$VD MODE=val DIR=$W6 PRE=$P6 NAME=$n SEEDS=1,2 N_THREADS=$NT NMAX=1200 \
    python $PK python -u box/box6_famx_d6.py > $L/box6_g6d6_fam_$n.log 2>&1; grep -hE "B18 split|FEXTRA|VAL |peak RSS" $L/box6_g6d6_fam_$n.log; }
fam box6_d6k20ctl & fam box6_d6k20g6 FEXTRA=$W6/g6x_val_d$VD.npz & wait
say "G6 day-6 K20 done"; touch $W6/G6D6_DONE
