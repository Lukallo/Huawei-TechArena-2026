#!/usr/bin/env bash
# loop-magpie B18 (docs/LOOP_magpie/QUEUE.md B18, AUDIT.md F8): VAL_DAY=6 check of the final-mode round scaling.
# Production families pick n* on VAL_DAY=4 (3 frames) and ship finals on 6 frames at n* x 1.42 (box/family.py GROW).
# Here: a VAL_DAY=6 cache of the K24 lineage (5 frames, eval-like day-6 targets), the production exposure family
# (k24g = tsfx24g recipe) trained on it and scored at n*_4 x {1.0, 1.2, 1.3, 1.42, 1.6} (+ the 1.42-at-6-frames
# equivalent and the day-6 oracle n*), plus the standalone order of {pipeline bag, k24g, ARMS ablations} day 4 vs day 6.
# Run from the BOX repo root (claude-dev checkout: .venv, data/{train,eval}.npz, pipeline.py, r5b_expo.py, box/family.py,
# a K24 lineage dir from box/drivers/fam2.sh: v_* val cache, final_Rtr.npy, ft_/sphfit_ files for days 1-7) with
# mg_b18_nscale.py + this file copied in. Nothing existing is edited; the day-6 cache lives in ${DIR}_b18d6.
#   bash mg_b18_driver.sh dry      # inputs, compile, PATCH_OK, CHK on the day-4 cache, cost notes -> DRY_OK
#   bash mg_b18_driver.sh smoke    # patched family on the EXISTING day-4 cache (B18_VD=4, SEEDS 1, NMAX 20) + the
#                                  # multiplier table + report on it; outputs removed -> SMOKE_OK (~5-10 min)
#   nohup bash mg_b18_driver.sh run > box/logs/b18_driver.out 2>&1 &
# Env: DIR (box/work/k24), K (24), EXTRA (fam2.sh EXTRA of that lineage, "" for k24), REF (day-4 production family name
#      in DIR whose fam_REF_nstar.json gives n*_4; built with box/family.py if absent; k24g), SEEDS (1,2), NT (threads
#      per family, 24), NTP (pipeline threads, 24), MULTS (1.0,1.2,1.3,1.42,1.6), ARMS ("noq23 noexpo"; "" = sweep only),
#      VD (6).
# Cost (estimates, measure): day-6 cache = pipeline.py val VAL_DAY=6 (5 training cutoffs + day-6 targets + its own
#   early-stop LightGBM and 4-model bag) ~40-60 min; day-6 exposure features ~20 min; 1 + len(ARMS) day-6 families to
#   ~960 rounds on 1.7x the day-4 rows ~45-60 min in parallel; day-4 ARMS (if absent) run during the cache build.
#   Total ~2 h wall (~1.5 h with ARMS=""); disk ~1.7x the size of DIR/v_Xtr.npy; RAM peak ~25 GB per family.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-dry}
DIR=${DIR:-box/work/k24}; DIR=${DIR%/}; K=${K:-24}; EXTRA=${EXTRA:-}; REF=${REF:-k24g}; SEEDS=${SEEDS:-1,2}
NT=${NT:-24}; NTP=${NTP:-24}; VD=${VD:-6}; ARMS=${ARMS-"noq23 noexpo"}
export B18_MULTS=${MULTS:-1.0,1.2,1.3,1.42,1.6}
W6=${DIR}_b18d$VD; PRE6=v${VD}_; L=box/logs; ROOT=$PWD
mkdir -p $L
. .venv/bin/activate
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
TV=""; [ -x /usr/bin/time ] && TV="/usr/bin/time -v"
FT="FT_LOGW=0.3 FT_EPOCHS=16"     # = box/drivers/fam2.sh FT and BASE (the K24 lineage recipe)
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
knob() { case $1 in k24g) echo "";; noq23) echo "NOQ23=1";; noexpo) echo "NOEXPO=1";; noinit) echo "NOINIT=1";;
         *) echo "unknown arm $1" >&2; return 1;; esac; }

check() {
  local bad=0 c
  for f in data/train.npz data/eval.npz pipeline.py r5b_expo.py box/family.py mg_b18_nscale.py; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }; done
  for f in v_Rtr.npy v_ytr.npy v_Xtr.npy v_Rva.npy v_yva.npy v_Xva.npy v_cols.txt v_pva_bag.npy final_Rtr.npy train.npz; do
    [ -e "$DIR/$f" ] || { echo "MISSING $DIR/$f"; bad=1; }; done
  for d in $(seq 1 $VD); do c=$((1737331200 + d * 86400))
    ls $DIR/ft_c${c}_k${K}_*.npz >/dev/null 2>&1 || { echo "MISSING $DIR/ft_c${c}_k${K}_*.npz (run box/drivers/fam2.sh first)"; bad=1; }
    [ -e $DIR/sphfit_c${c}_k${K}_lw.npy ] || { echo "MISSING $DIR/sphfit_c${c}_k${K}_lw.npy"; bad=1; }; done
  [ -e $DIR/expo_val.npz ] && echo "  $DIR/expo_val.npz present" || echo "  NOTE $DIR/expo_val.npz absent: day-4 families build it (~20 min)"
  [ -f $DIR/fam_${REF}_nstar.json ] && echo "  n*_4 from $DIR/fam_${REF}_nstar.json: $(cat $DIR/fam_${REF}_nstar.json)" \
    || echo "  NOTE $DIR/fam_${REF}_nstar.json absent: box/family.py val NAME=$REF builds it (~25 min, during the cache build)"
  [ -f $W6/VAL_CACHE_DONE ] && echo "  day-$VD cache present ($W6)" \
    || echo "  day-$VD cache to build in $W6 (~40-60 min); DIR/v_Xtr.npy is $(du -h $DIR/v_Xtr.npy | cut -f1), expect ~1.7x"
  python -m py_compile mg_b18_nscale.py || bad=1
  B18_COMPILE_ONLY=1 python mg_b18_nscale.py fam | grep -q PATCH_OK && echo "  PATCH_OK" || { echo "PATCH FAILED"; bad=1; }
  DIR6=$DIR PRE=v_ VD=4 python mg_b18_nscale.py chk | tail -2 | grep -q CHK_OK && echo "  CHK_OK on the day-4 cache" \
    || { echo "CHK FAILED on the day-4 cache"; bad=1; }
  for a in $ARMS; do knob $a >/dev/null || bad=1; done
  echo "DIR $DIR K $K EXTRA [$EXTRA] REF $REF SEEDS $SEEDS NT $NT NTP $NTP VD $VD MULTS $B18_MULTS ARMS [$ARMS] W6 $W6," \
       "free RAM $(free -g | awk 'NR==2{print $7}') GB, free disk $(df -h --output=avail $DIR | tail -1)"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

fam4() {      # day-4 family, box/family.py unchanged: fam4 NAME KNOBS
  local n=$1 lg=$L/b18_fam4_$1.log; shift
  [ -f $DIR/fam_${n}_VAL_DONE ] && { echo "  day-4 $n: done"; return 0; }
  env "$@" MODE=val DIR=$DIR PRE=v_ NAME=$n SEEDS=$SEEDS N_THREADS=$NT $TV python -u box/family.py > $lg 2>&1 \
    || { echo "day-4 family $n FAILED ($lg)"; tail -20 $lg; return 1; }
  grep -E "VAL |Maximum resident" $lg || true
}

fam6() {      # day-VD family through the patched exec: fam6 NAME KNOBS
  local n=$1 lg=$L/b18_fam6_$1.log; shift
  [ -f $W6/fam_${n}_VAL_DONE ] && [ -f $W6/mg_b18_${n}_mults.json -o "$n" != mg_b18_k24g ] && { echo "  day-$VD $n: done"; return 0; }
  env "$@" B18_VD=$VD MODE=val DIR=$W6 PRE=$PRE6 NAME=$n SEEDS=$SEEDS N_THREADS=$NT NMAX=$NMAX6 B18_REFDIR=$DIR \
    $TV python -u mg_b18_nscale.py fam > $lg 2>&1 || { echo "day-$VD family $n FAILED ($lg)"; tail -20 $lg; return 1; }
  grep -E "B18|VAL |x1|oracle|cfg [01]: n|Maximum resident" $lg || true
}

build6() {
  [ -f $W6/VAL_CACHE_DONE ] && { echo "  day-$VD cache: done"; return 0; }
  mkdir -p $W6/run
  for f in $DIR/train.npz $DIR/eval.npz $DIR/meta.npz $DIR/ft_*.npz $DIR/sphfit_*.npy; do
    [ -e "$f" ] || continue; b=$(basename $f); [ -e $W6/$b ] || ln -s ../$(basename $DIR)/$b $W6/$b; done
  ( cd $W6/run && env $BASE $EXTRA K_SVD=$K VAL_DAY=$VD CACHE_PRE=$PRE6 N_THREADS=$NTP DATA_DIR=$ROOT/$W6 \
      OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 $TV python -u $ROOT/pipeline.py val ) > $L/b18_pipe_d$VD.log 2>&1 \
    || { echo "day-$VD pipeline FAILED ($L/b18_pipe_d$VD.log)"; tail -20 $L/b18_pipe_d$VD.log; return 1; }
  cmp -s $W6/${PRE6}cols.txt $DIR/v_cols.txt || { echo "day-$VD columns differ from $DIR/v_cols.txt (lineage flags?)"; return 1; }
  grep -E "train matrix|VAL LightGBM|VAL bag|Maximum resident|Elapsed" $L/b18_pipe_d$VD.log || true
  touch $W6/VAL_CACHE_DONE; echo "  day-$VD cache done $(date +%T)"
}

case $MODE in
  dry) check ;;
  smoke)
    check
    S=$L/b18_smoke; mkdir -p $S; printf '{"0": 10, "1": 10}' > $S/n4.json
    B18_NSTAR4=$S/n4.json B18_MULTS=1.0,1.42,2.0 B18_VD=4 MODE=val DIR=$DIR PRE=v_ NAME=mg_b18_smoke SEEDS=1 \
      N_THREADS=$NT NMAX=20 B18_REFDIR=$DIR python -u mg_b18_nscale.py fam > $S/fam.log 2>&1 \
      || { echo "smoke family FAILED"; tail -20 $S/fam.log; exit 1; }
    grep -E "B18|VAL |x1|x2|oracle|cfg [01]: n" $S/fam.log
    DIR=$DIR W6=$DIR PRE6=v_ REF=mg_b18_smoke D6MAIN=mg_b18_smoke ARMS="" python mg_b18_nscale.py report > $S/report.txt 2>&1 \
      || { echo "smoke report FAILED"; cat $S/report.txt; exit 1; }
    cat $S/report.txt
    grep -q "B18 split check OK" $S/fam.log && grep -q "B18 RECOMMENDATION" $S/report.txt && ok=1 || ok=0
    rm -f $DIR/fam_mg_b18_smoke_* $DIR/mg_b18_mg_b18_smoke_mults.json
    [ $ok = 1 ] && echo SMOKE_OK || { echo SMOKE_FAILED; exit 1; } ;;
  run)
    check
    echo "== $(date +%T) day-$VD cache build || day-4 n*_4 ($REF) + day-4 arms [$ARMS]"
    build6 & pb=$!
    p4=""
    ( [ -f $DIR/fam_${REF}_nstar.json ] || fam4 $REF ) & p4="$p4 $!"
    for a in $ARMS; do fam4 mg_b18_$a $(knob $a) & p4="$p4 $!"; done
    wait $pb || { echo "day-$VD cache failed"; exit 1; }
    for p in $p4; do wait $p || true; done
    [ -f $DIR/fam_${REF}_nstar.json ] || { echo "no n*_4 ($DIR/fam_${REF}_nstar.json)"; exit 1; }
    DIR6=$W6 PRE=$PRE6 VD=$VD python mg_b18_nscale.py chk | tee $L/b18_chk.txt | tail -2; grep -q CHK_OK $L/b18_chk.txt
    export B18_NSTAR4_FILE=$DIR/fam_${REF}_nstar.json
    NMAX6=$(NSTAR4=$B18_NSTAR4_FILE python mg_b18_nscale.py nmax); echo "  n*_4 $(cat $B18_NSTAR4_FILE), day-$VD grid cap $NMAX6"
    echo "== $(date +%T) day-$VD exposure features ($W6/expo_val_d$VD.npz)"
    [ -f $W6/expo_val_d$VD.npz ] || EXPO_ONLY=1 B18_VD=$VD MODE=val DIR=$W6 PRE=$PRE6 NAME=mg_b18_expo SEEDS=$SEEDS \
      N_THREADS=$NT $TV python -u mg_b18_nscale.py fam > $L/b18_expo_d$VD.log 2>&1 || { echo "expo FAILED"; tail -20 $L/b18_expo_d$VD.log; exit 1; }
    echo "== $(date +%T) day-$VD families: mg_b18_k24g (multiplier sweep) + arms [$ARMS]"
    p6=""
    fam6 mg_b18_k24g B18_NSTAR4=$B18_NSTAR4_FILE & p6="$p6 $!"
    for a in $ARMS; do fam6 mg_b18_$a $(knob $a) & p6="$p6 $!"; done
    for p in $p6; do wait $p || true; done
    echo "== $(date +%T) report"
    DIR=$DIR W6=$W6 PRE6=$PRE6 REF=$REF D6MAIN=mg_b18_k24g ARMS="$ARMS" python mg_b18_nscale.py report | tee $L/b18_summary.txt
    echo "B18_RUN_DONE $(date '+%F %T')" ;;
  *) echo "usage: $0 dry|smoke|run"; exit 2 ;;
esac
