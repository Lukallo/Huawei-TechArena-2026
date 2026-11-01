#!/usr/bin/env bash
# loop-magpie L5: the team's production recipe (log fine-tune -> leak-free sphfit -> pipeline caches -> box/family.py
# exposure family -> box/gate.py) with the fine-tune's SVD init replaced by L1's signed-ALS item factors Q.
#
# Run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> with mg_l5_l1init.py, mg_l5_build_ft.py, mg_l5_driver.sh
# copied in from loop-magpie (they are the only non-claude-dev files used). BOX = the box's main repo root (has .venv,
# data/{train,eval,meta}.npz, adx/pool_rg/, box/kept.json); the gate runs from there so it sees pool + kept.
#   BOX=/path/to/box/repo bash mg_l5_driver.sh dry      # check every input exists (seconds)
#   BOX=/path/to/box/repo bash mg_l5_driver.sh smoke    # day 4 only: L1 fit (2 sweeps) -> FT 1 epoch -> sphfit 1 epoch
#   BOX=/path/to/box/repo nohup bash mg_l5_driver.sh run > box/logs/l5_driver.out 2>&1 &
# Env: ARMS (K:FT_EPOCHS list, default "16:16 16:4 16:0"), ARM_P (arms at once, default 2), QP (parallel Q fits, 7),
#      NT (family.py threads, 12), FINAL (all|pass, default all: family final for every arm, not only gate passes).
# Outputs per arm NAME=l5k{K}e{E}, in box/work/NAME (own DATA_DIR, nothing shared with the box's caches):
#   fam_NAME_pva_bag.npy + fam_NAME_Rva.npy   VAL_DAY=4 family scores + train-row indices (gate --val / --val-rows)
#   l1/fam_NAME_ev.npy + final_Rev.npy         final eval scores + eval-row indices (gate keep --ev / --ev-rows)
#   v_pva_bag.npy + v_Rva.npy, l1/sf_ev.npy    the pipeline's own LightGBM on the same caches (no exposure), bonus
#   fam_NAME_GATED                             gate output; summary in box/logs/l5_summary.txt
# Resumable: every step skips outputs that exist (Q files, ft files with .l5init markers, fam2.sh / family.py markers).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
ARMS=${ARMS:-"16:16 16:4 16:0"}; ARM_P=${ARM_P:-2}; QP=${QP:-7}; NT=${NT:-12}; FINAL=${FINAL:-all}
DAYS="1 2 3 4 5 6 7"; QDIR=data_l5q; PY=$ROOT/.venv/bin/python
export ROOT BOX PY QDIR DAYS NT FINAL

# ---- worktree links (venv + the three data files only; caches never shared)
[ -e .venv ] || ln -s "$BOX/.venv" .venv
mkdir -p data box/logs box/work
for f in train eval meta; do [ -e data/$f.npz ] || ln -s "$BOX/data/$f.npz" data/$f.npz; done

check() {
  local bad=0
  for f in data/train.npz data/eval.npz data/meta.npz "$PY" pipeline.py build_ft.py softmax_ft.py sphfit.py mf.py \
           r5b_expo.py box/family.py box/gate.py box/drivers/fam2.sh mg_l5_l1init.py mg_l5_build_ft.py \
           "$BOX/adx/pool_rg/pool_r6_rg.npz" "$BOX/adx/pool_rg/pool_r6_rg.json" "$BOX/box/gate.py"; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  grep -q "companion rates from impressions before c only" sphfit.py || { echo "sphfit.py lacks the leak fix: wrong commit"; bad=1; }
  command -v flock >/dev/null || { echo "MISSING flock"; bad=1; }
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time (fam2.sh uses it)"; bad=1; }
  "$PY" -m py_compile mg_l5_l1init.py mg_l5_build_ft.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn, lightgbm, torch, pandas" || { echo "venv lacks a package"; bad=1; }
  echo "worktree HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?'), arms [$ARMS], disk free $(df -h . | awk 'NR==2{print $4}')"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

link_npz() { for f in train eval meta; do [ -e $1/$f.npz ] || ln -s ../../../data/$f.npz $1/$f.npz; done; }
export -f link_npz

if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  W=box/work/l5_smoke; mkdir -p $W; link_npz $W; c=$((1737331200 + 4 * 86400))
  SMOKE=1 K=16 OUT=data_l5q_smoke OMP_NUM_THREADS=8 "$PY" -u mg_l5_l1init.py 4 > box/logs/l5_smoke.log 2>&1
  env DATA_DIR=$W K_SVD=16 FT_LOGW=0.3 FT_EPOCHS=1 FT_INIT_DIR=data_l5q_smoke N_THREADS=8 OMP_NUM_THREADS=8 \
      "$PY" -u mg_l5_build_ft.py 4 >> box/logs/l5_smoke.log 2>&1
  env DATA_DIR=$W VAL_DAY=4 K_SVD=16 FT_LOGW=0.3 FT_EPOCHS=1 SF_EPOCHS=1 N_THREADS=8 OMP_NUM_THREADS=8 \
      "$PY" -u sphfit.py >> box/logs/l5_smoke.log 2>&1
  ls -l data_l5q_smoke/mg_l5_Q_K16_c$c.npz $W/ft_c${c}_k16_*_e1_lw0.3.npz $W/ft_c${c}_k16_*_e1_lw0.3.npz.l5init \
        $W/sphfit_c${c}_k16_lw.npy && echo SMOKE_OK || { echo "SMOKE_FAILED (box/logs/l5_smoke.log)"; exit 1; }
  grep -E "L5 init|softmax|log-ft|within|best dev|saved" box/logs/l5_smoke.log | tail -8 || true
  exit 0
fi

[ "$MODE" = run ] || { echo "usage: mg_l5_driver.sh dry|smoke|run"; exit 2; }
check
echo "=== L5 run start $(date '+%F %T')"

# ---- 1. L1 Q at every cutoff day 1..7 for each K used by an arm (one process per (K, day), 4 BLAS threads)
KS=$(for a in $ARMS; do echo ${a%%:*}; done | sort -u)
qfit() {
  k=$1; d=$2; c=$((1737331200 + d * 86400))
  [ -f $QDIR/mg_l5_Q_K${k}_c$c.npz ] && return 0
  env K=$k OUT=$QDIR OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      /usr/bin/time -v "$PY" -u mg_l5_l1init.py $d > box/logs/l5_q_k${k}_d$d.log 2>&1 &&
    echo "  Q k$k day$d done $(date +%T)" || echo "  Q k$k day$d FAILED (box/logs/l5_q_k${k}_d$d.log)"
}
export -f qfit
for k in $KS; do for d in $DAYS; do echo "$k $d"; done; done | xargs -P "$QP" -n 2 bash -c 'qfit "$0" "$1"'
for k in $KS; do for d in $DAYS; do c=$((1737331200 + d * 86400))
  [ -f $QDIR/mg_l5_Q_K${k}_c$c.npz ] || { echo "Q fits incomplete (K$k day$d): stop"; exit 1; }; done; done
echo "=== Q fits done $(date +%T)"

# ---- 2-4. per arm: L5 fine-tune (days 1..7) -> fam2.sh (sphfit, val + final caches) -> family val -> gate -> final
arm() {
  set -e
  K=${1%%:*}; E=${1##*:}; NAME=l5k${K}e${E}; W=box/work/$NAME; L=box/logs/l5_$NAME.log
  mkdir -p $W; link_npz $W
  {
    echo "=== $NAME (K$K FT_EPOCHS=$E) $(date '+%F %T')"
    ftday() {
      d=$1; c=$((1737331200 + d * 86400))
      ls $W/ft_c${c}_k${K}_*.npz.l5init >/dev/null 2>&1 && return 0
      env DATA_DIR=$W K_SVD=$K FT_LOGW=0.3 FT_EPOCHS=$E FT_INIT_DIR=$QDIR N_THREADS=4 \
          OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -u mg_l5_build_ft.py $d > $W/l5_ft_d$d.log 2>&1
    }
    pids=""; for d in $DAYS; do ftday $d & pids="$pids $!"; done
    for p in $pids; do wait $p || true; done
    # guard: every day must have the L5 ft file AND its marker, else fam2.sh would build an SVD-init one
    for d in $DAYS; do c=$((1737331200 + d * 86400))
      f=$W/ft_c${c}_k${K}_r0.4_c0.35_e${E}_lw0.3.npz
      [ -f $f ] && [ -f $f.l5init ] || { echo "$NAME: L5 ft missing for day $d ($W/l5_ft_d$d.log): stop arm"; return 1; }
    done
    echo "  L5 ft days 1-7 done $(date +%T)"
    bash box/drivers/fam2.sh $NAME $K "FT_EPOCHS=$E" > box/logs/fam_$NAME.log 2>&1 || true
    [ -f $W/VAL_CACHE_DONE ] || { echo "$NAME: val cache failed (box/logs/fam_$NAME.log, $W/val.log)"; return 1; }
    export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
    expo() { flock $W/.expo_$1.lock env MODE=$1 DIR=$W NAME=expo EXPO_ONLY=1 "$PY" box/family.py >> $W/expo_$1.log 2>&1; }
    [ -f $W/fam_${NAME}_VAL_DONE ] || { expo val; /usr/bin/time -v env MODE=val DIR=$W NAME=$NAME N_THREADS=$NT \
        "$PY" box/family.py > $W/fam_${NAME}_val.log 2>&1; }
    grep -E "VAL |Maximum resident" $W/fam_${NAME}_val.log || true
    (cd "$BOX" && .venv/bin/python box/gate.py gate --name $NAME --val "$ROOT/$W/fam_${NAME}_pva_bag.npy" \
        --val-rows "$ROOT/$W/fam_${NAME}_Rva.npy") | tee $W/fam_${NAME}_GATED
    if [ -f $W/v_pva_bag.npy ] && [ -f $W/v_Rva.npy ]; then   # the pipeline's own LightGBM (no exposure), for reference
      (cd "$BOX" && .venv/bin/python box/gate.py gate --name ${NAME}_sf --val "$ROOT/$W/v_pva_bag.npy" \
          --val-rows "$ROOT/$W/v_Rva.npy") | tee $W/sf_${NAME}_GATED || true
    fi
    if [ "$FINAL" = all ] || grep -q PASS $W/fam_${NAME}_GATED; then
      [ -f $W/FINAL_CACHE_DONE ] || { echo "$NAME: final cache failed ($W/final.log)"; return 1; }
      [ -f $W/fam_${NAME}_FINAL_DONE ] || { expo final; env MODE=final DIR=$W NAME=$NAME N_THREADS=$NT \
          "$PY" box/family.py > $W/fam_${NAME}_final.log 2>&1; }
      tail -1 $W/fam_${NAME}_final.log
    fi
    echo "=== $NAME done $(date '+%F %T')"
  } > $L 2>&1
}
export -f arm
for a in $ARMS; do echo $a; done | xargs -P "$ARM_P" -I{} bash -c 'arm "{}" && echo "  arm {} done $(date +%T)" || echo "  arm {} FAILED (see box/logs/l5_*.log)"'

# ---- summary
{
  echo "L5 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null), arms [$ARMS]"
  for a in $ARMS; do K=${a%%:*}; E=${a##*:}; N=l5k${K}e${E}; W=box/work/$N
    echo "--- $N"; cat $W/fam_${N}_GATED 2>/dev/null || echo "  no gate output"
    cat $W/sf_${N}_GATED 2>/dev/null | head -3 || true
    ls -l $W/fam_${N}_pva_bag.npy $W/fam_${N}_Rva.npy $W/l1/fam_${N}_ev.npy $W/final_Rev.npy 2>/dev/null || true
  done
} | tee box/logs/l5_summary.txt
echo "=== L5 run end $(date '+%F %T')"
