#!/usr/bin/env bash
# box4 R40 (laptop 10:57): R25 twin of box4_mnlx_g6s23 (J23: MNL exposure net + G6, K24, seeds 2,3). R25 sphere vectors =
# box1 K24 lineage _r25gb1 (box-results, d1-7) in box/work/k24r25; FT / train / eval links from box4's box/work/k24 (FT vectors are
# not swapped by any R25 twin). K24 val + final caches rebuilt with SPHFIT_TAG=_r25gb1 (fam2.sh BASE + final_meta.txt), rows asserted
# == k24 so J23's inputs box/work/box4/mx_g6_* (expo + G6, vector-free) are reused. Nets seeds 2,3 val + final, 2-seed rank avg,
# pretest over combo10 (and combo13 if its val file is on box-results), upload box4_mnlx_g6s23r25_{va,Rva,ev,Rev}.npy.
#   nohup bash box/drivers/box4_r40.sh > box/logs/box4_r40.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; K24=$B/box/work/k24; A=$B/box/work/k24r25; J=$B/box/work/box4; T=box4_mnlx_g6s23r25
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "R40 twin start"
for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d * 86400)); [ -f $A/sphfit_c${c}_k24_r25gb1.npy ] || { say "missing R25 day $d"; exit 1; }; done
mkdir -p $A/F $A/l1
for f in train eval meta; do [ -e $A/$f.npz ] || ln -s $K24/$f.npz $A/$f.npz; [ -e $A/F/$f.npz ] || ln -s $K24/$f.npz $A/F/$f.npz; done
for f in $K24/ft_*.npz; do b=$(basename $f); [ -e $A/$b ] || ln -s $f $A/$b; [ -e $A/F/$b ] || ln -s $f $A/F/$b; done
for f in $A/sphfit_c*_k24_r25gb1.npy; do b=$(basename $f); [ -e $A/F/$b ] || ln -s ../$b $A/F/$b; done
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cval() { [ -f $A/VAL_CACHE_DONE ] || { env $BASE SPHFIT_TAG=_r25gb1 K_SVD=24 VAL_DAY=4 CACHE_PRE=v_ N_THREADS=8 DATA_DIR=$A $PK python pipeline.py val > $A/val.log 2>&1 && [ -f $A/v_Xva.npy ] && touch $A/VAL_CACHE_DONE; }; }
cfin() { [ -f $A/FINAL_CACHE_DONE ] || { env $BASE SPHFIT_TAG=_r25gb1 K_SVD=24 N_THREADS=8 DATA_DIR=$A/F PRED_OUT=$A/l1/sf_ev.npy $PK python pipeline.py final > $A/final.log 2>&1 && for f in $A/F/final_*; do ln -sf F/$(basename $f) $A/$(basename $f); done && printf "K_SVD=24\nSPHFIT_TAG=_r25gb1\n" > $A/final_meta.txt && touch $A/FINAL_CACHE_DONE; }; }
say "caches"; cval & cfin & wait
[ -f $A/VAL_CACHE_DONE ] && [ -f $A/FINAL_CACHE_DONE ] || { say "cache build failed"; exit 1; }
grep -h "VAL LightGBM AUC" $A/val.log | tail -1 | sed 's/^/  R25 cache /'; grep -h "VAL LightGBM AUC" $K24/val.log | tail -1 | sed 's/^/  production cache /'
python - <<'PY'
import numpy as np
a, k = "box/work/k24r25/", "box/work/k24/"
for f in ("v_Rtr", "v_Rva", "final_Rtr", "final_Rev"):
    assert np.array_equal(np.load(a + f + ".npy"), np.load(k + f + ".npy")), f
print("ROWS_OK: k24r25 cache rows == k24 (J23 mx_g6 inputs reusable)")
PY
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $A/v_${T}_va_seed$s.npy ] || EXPO_TR=$J/mx_g6_tr.npy EXPO_VA=$J/mx_g6_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$A CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $A/${T}_ev_seed$s.npy ] || EXPO_TR=$J/mx_g6_ftr.npy EXPO_EV=$J/mx_g6_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$A FINAL_K=24 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
say "nets"; net 2 val & net 3 val & net 2 final & net 3 final & wait
for s in 2 3; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
A = "box/work/k24r25/"; T = "box4_mnlx_g6s23r25"
a, b = (np.load(A + f"v_{T}_va_seed{s}.npy") for s in (2, 3)); e0, e1 = (np.load(A + f"{T}_ev_seed{s}.npy") for s in (2, 3))
np.save(A + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a))); np.save(A + f"{T}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print("seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
PY
for n in "$T:$A/v_${T}_va.npy" "box4_mnlx_g6s23:$K24/v_box4_mnlx_g6s23_va.npy"; do nm=${n%%:*}; f=${n#*:}
  python box/pretest.py --name ${nm}_vs_combo10 --val $f --val-rows $K24/v_Rva.npy --base box/work/combo10/combo10_va.npy > box/logs/box4_pretest_${nm}_combo10.log 2>&1 || true
  echo "  $nm vs combo10: $(grep -hE 'alone|PRETEST' box/logs/box4_pretest_${nm}_combo10.log | tr '\n' ' ')"; done
U=box/work/box4_upload
cp $A/v_${T}_va.npy $U/${T}_va.npy; cp $A/v_Rva.npy $U/${T}_Rva.npy; cp $A/${T}_ev.npy $U/${T}_ev.npy; cp $A/final_Rev.npy $U/${T}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${T}_$f.npy; done
say "R40 twin done"
