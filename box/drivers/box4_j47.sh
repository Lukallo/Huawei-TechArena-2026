#!/usr/bin/env bash
# box4 J47: magpie's avgsals vectors (sphfit (+) signed-ALS average, tools/loop/mg_c5_avgsals.py @ loop-magpie a911469) inside the
# J26 K24 MNL net. (1) avgsals files days 1-7 next to box/work/k24's production sphfit (new files only); (2) K24 val + final caches
# rebuilt in box/work/k24avg with the fam2.sh recipe + SPHFIT_TAG=_avgsals (ft / sphfit files symlinked from k24); rows asserted
# identical to k24's so box4's J26 arm-a exposure/G6/L14 inputs (box/work/box4_j26/mx_a_*) are reused; (3) nets seeds 0,1 (after
# J43 frees the cores); (4) pretests over combo10 (J47 and box4_j26a4s side by side) + box4 gates vs kept and over kept + j26a4s.
#   nohup bash box/drivers/box4_j47.sh > box/logs/box4_j47.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; K24=$B/box/work/k24; A=$B/box/work/k24avg; J=$B/box/work/box4_j26; T=box4_j47
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "J47 start"
# 1. avgsals vectors
DATA_DIR=$K24 K=24 IN_TAG=_lw OUT_TAG=_avgsals DAYS=1,2,3,4,5,6,7 OMP_NUM_THREADS=16 $PK python -u tools/loop/mg_c5_avgsals.py > box/logs/box4_j47_avgsals.log 2>&1
grep -hE "day|wrote|saved|lstsq|Maximum" box/logs/box4_j47_avgsals.log | tail -10
for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d * 86400)); [ -f $K24/sphfit_c${c}_k24_avgsals.npy ] || { say "missing avgsals day $d"; exit 1; }; done
# 2. caches with SPHFIT_TAG=_avgsals (fam2.sh BASE recipe)
mkdir -p $A/F $A/l1
for f in train eval meta; do [ -e $A/$f.npz ] || ln -s $K24/$f.npz $A/$f.npz; done
for f in $K24/ft_*.npz $K24/sphfit_*.npy; do b=$(basename $f); [ -e $A/$b ] || ln -s $f $A/$b; [ -e $A/F/$b ] || ln -s $f $A/F/$b; done
for f in train eval meta; do [ -e $A/F/$f.npz ] || ln -s $K24/$f.npz $A/F/$f.npz; done
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cval() { [ -f $A/VAL_CACHE_DONE ] || { env $BASE SPHFIT_TAG=_avgsals K_SVD=24 VAL_DAY=4 CACHE_PRE=v_ N_THREADS=8 DATA_DIR=$A $PK python pipeline.py val > $A/val.log 2>&1 && [ -f $A/v_Xva.npy ] && touch $A/VAL_CACHE_DONE; }; }
cfin() { [ -f $A/FINAL_CACHE_DONE ] || { env $BASE SPHFIT_TAG=_avgsals K_SVD=24 N_THREADS=8 DATA_DIR=$A/F PRED_OUT=$A/l1/sf_ev.npy $PK python pipeline.py final > $A/final.log 2>&1 && for f in $A/F/final_*; do ln -sf F/$(basename $f) $A/$(basename $f); done && printf "K_SVD=24\nSPHFIT_TAG=_avgsals\n" > $A/final_meta.txt && touch $A/FINAL_CACHE_DONE; }; }   # final_meta: r5b_slatenet_expo Q31 guard
say "caches"; cval & cfin & wait
[ -f $A/VAL_CACHE_DONE ] && [ -f $A/FINAL_CACHE_DONE ] || { say "cache build failed ($A/val.log, $A/final.log)"; exit 1; }
grep -h "VAL LightGBM AUC" $A/val.log | tail -1 | sed 's/^/  avgsals cache /'; grep -h "VAL LightGBM AUC" $K24/val.log | tail -1 | sed 's/^/  production cache /'
python - <<'PY'
import numpy as np
a, k = "box/work/k24avg/", "box/work/k24/"
for f in ("v_Rtr", "v_Rva", "final_Rtr", "final_Rev"):
    assert np.array_equal(np.load(a + f + ".npy"), np.load(k + f + ".npy")), f
print("ROWS_OK: k24avg cache rows == k24 (J26 arm-a inputs reusable)")
PY
# 3. nets (wait for J43's nets to finish so the cores are free)
# (J43 finished before this point; the earlier wait loop matched its own launcher shell and never exited: removed)
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $A/v_${T}_va_seed$s.npy ] || EXPO_TR=$J/mx_a_tr.npy EXPO_VA=$J/mx_a_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$A CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $A/${T}_ev_seed$s.npy ] || EXPO_TR=$J/mx_a_ftr.npy EXPO_EV=$J/mx_a_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$A FINAL_K=24 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
say "nets"; net 0 val & net 1 val & net 0 final & net 1 final & wait
for s in 0 1; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<'PY'
import numpy as np, json; from scipy.stats import rankdata
A = "box/work/k24avg/"; T = "box4_j47"; P = "/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/k24/"
a, b = (np.load(A + f"v_{T}_va_seed{s}.npy") for s in (0, 1)); e0, e1 = (np.load(A + f"{T}_ev_seed{s}.npy") for s in (0, 1))
np.save(A + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a))); np.save(A + f"{T}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print("seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
K = json.load(open("box4_kept/kept_live8.json"))
K.append(dict(name="box4_j26a4s", w=8.0, val=P + "v_box4_j26a4s_va.npy", val_rows=P + "v_Rva.npy", ev=P + "box4_j26a4s_ev.npy", ev_rows=P + "final_Rev.npy"))
json.dump(K, open("box4_kept/kept_live8_plus_j26a4s.json", "w"), indent=1)
PY
# 4. gates
for n in "$T:$A/v_${T}_va.npy" "box4_j26a4s:$K24/v_box4_j26a4s_va.npy"; do nm=${n%%:*}; f=${n#*:}
  python box/pretest.py --name ${nm}_vs_combo10 --val $f --val-rows $K24/v_Rva.npy --base box/work/combo10/combo10_va.npy > box/logs/box4_pretest_${nm}_combo10.log 2>&1 || true
  echo "  $nm vs combo10: $(grep -hE 'alone|PRETEST' box/logs/box4_pretest_${nm}_combo10.log | tr '\n' ' ')"; done
for base in live8 live8_plus_j26a4s; do g=box/logs/box4_gate_${T}_$base.log
  [ -s $g ] || bash box/drivers/box4_gate.sh box4_kept/kept_$base.json gate --name ${T}_vs_$base --val $A/v_${T}_va.npy --val-rows $A/v_Rva.npy > $g 2>&1 || true
  echo "  vs $base: $(grep -h -E '^GATE|alone|house refit' $g | tr '\n' ' ')"; done
U=box/work/box4_upload
cp $A/v_${T}_va.npy $U/${T}_va.npy; cp $A/v_Rva.npy $U/${T}_Rva.npy; cp $A/${T}_ev.npy $U/${T}_ev.npy; cp $A/final_Rev.npy $U/${T}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${T}_$f.npy; done
say "J47 done"
