#!/usr/bin/env bash
# box4 R70p seed 7 PRE-STAGE (Marsellus 15:48, speculative): twin v5 seed 7 (osprey's v5 patch on box4's twin worktree, base
# loop-magpie 4fbab32 + v5 hooks; QS 0.3, WS 1.6, VHC 0.87, TWIN_SEED 7, QSEED 66), pipeline format, per-row true p*
# (twin.npz p, aligned to train.npz rows, asserted), then the K24 production VAL cache = osprey_r70p_cache.sh's recipe
# (= fam2.sh val: FT K24 + sphfit _lw days 1-4, pipeline.py val VAL_DAY=4) in box/work/tw5s7. Each step skipped if done.
#   nohup bash box/drivers/box4_r70p_s7.sh > box/logs/box4_r70p_s7.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); WT=$(cd $B/../box4_r23 && pwd -P); TWR=work_c4/twin5s7
say() { echo "$(date -u '+%F %T') UTC $*"; }
cd $WT; . .venv/bin/activate; export PYTHONPATH=.
[ -f $TWR/twin.npz ] || { say "gen v5 s7"; TWIN_OUT=$TWR TWIN_SEED=7 TWIN_QS=0.3 TWIN_WS=1.6 TWIN_VHC=0.87 TWIN_QSEED=66 OMP_NUM_THREADS=24 \
  python $B/box/drivers/box4_peak.py python -u tools/loop/mg_c4_twin3.py > $B/box/logs/box4_r70p_s7_gen.log 2>&1; }
if [ ! -f $TWR/train.npz ]; then
  sed "s#^OUT = 'work_c4/twin3'#OUT = '$TWR'#" tools/loop/mg_c4_twin3_fmt.py > tools/loop/box4_fmt_twin5s7.py
  grep -q "^OUT = '$TWR'" tools/loop/box4_fmt_twin5s7.py; say "format"; python -u tools/loop/box4_fmt_twin5s7.py > $B/box/logs/box4_r70p_s7_fmt.log 2>&1
fi
[ -f $TWR/pstar.npy ] || python - <<PY
import numpy as np
Z = np.load('$TWR/twin.npz'); T = np.load('$TWR/train.npz')
assert (np.diff(T['r_ev']) >= 0).all() and np.array_equal(T['r_item'], Z['C'].reshape(-1).astype(T['r_item'].dtype))
assert np.array_equal(T['r_click'].astype(int), Z['y'].reshape(-1).astype(int))
np.save('$TWR/pstar.npy', Z['p'].reshape(-1).astype(np.float32)); print('p* rows', Z['p'].size, 'mean', float(Z['p'].mean()), 'ctr', float(Z['y'].mean()))
PY
say "twin ready: $(md5sum $TWR/train.npz | cut -c1-8) train, $(md5sum $TWR/pstar.npy | cut -c1-8) pstar"
deactivate; cd $B; . .venv/bin/activate
W=box/work/tw5s7; K=24; mkdir -p $W
for f in train eval meta; do ln -sf $WT/$TWR/$f.npz $W/$f.npz; done
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export DATA_DIR=$W OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
prep_day() { d=$1; c=$((1737331200 + d * 86400))
  ls $W/ft_c${c}_k${K}_*.npz >/dev/null 2>&1 || env K_SVD=$K $FT N_THREADS=8 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
  [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT N_THREADS=8 python sphfit.py > $W/prep_sph_d$d.log 2>&1
  say "  prep day$d done"; }
for d in 1 2 3 4; do prep_day $d & done; wait
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
[ -f $W/VAL_CACHE_DONE ] || { python box/drivers/box4_peak.py env $BASE K_SVD=$K VAL_DAY=4 CACHE_PRE=v_ N_THREADS=32 python pipeline.py val > $W/val.log 2>&1; [ -f $W/v_Xva.npy ] && touch $W/VAL_CACHE_DONE; }
cmp -s $W/v_cols.txt box/work/k24/v_cols.txt && say "cols == real K24 v_cols.txt" || say "COLS DIFFER"
grep -E "Maximum resident|Elapsed" $W/val.log | tail -2 || true
say "R70P_S7_DONE"
