#!/usr/bin/env bash
# loop-magpie B1 pre-test (docs/LOOP_magpie/BIGSTEP.md §2 B1, QUEUE.md B1): out-of-fold full-window item vectors for
# the TRAINING frames vs the normal as-of-cutoff vectors, VAL_DAY=4, one light LightGBM, same features otherwise.
#
# RULE FLAG: the OOF arms' training rows use labels AFTER their own cutoff (other events before the split end; never the
# row's own event's fold, never val/eval labels). That crosses the team's self-imposed leak rule for training rows.
# This driver is a MEASUREMENT only (val mode). No final/eval build may run without Luka's explicit OK (pipeline.py
# refuses FT_OOF in final mode unless B1_LUKA_OK=1; this driver never sets it).
#
# Run from a loop-magpie@<COMMIT> worktree (uses this branch's pipeline.py with the FT_OOF hook, build_ft.py,
# softmax_ft.py, mf.py, mg_b1_oof_ft.py, mg_b1_eval.py). BOX = the box's main repo root (.venv, data/{train,eval,meta}.npz).
#   BOX=/path/to/box/repo bash mg_b1_driver.sh dry      # inputs + compile + hook present (seconds)
#   BOX=/path/to/box/repo bash mg_b1_driver.sh smoke    # FT_EPOCHS=1 fits (control day 3/4 + 5 event folds) + hookcheck
#   BOX=/path/to/box/repo nohup bash mg_b1_driver.sh run > box/logs/b1_driver.out 2>&1 &
# Env: P (parallel ft fits, 8), FT_T (BLAS threads per fit, 4), NT (LightGBM threads, 16), PIPE_P (pipelines at once, 3),
#      USERFOLD (1: also the user-fold arm), LINK_CTRL (1: link the box's cached data/ft_c*_k14_r0.4_c0.35_e8.npz
#      control files instead of rebuilding them; default 0 = rebuild with this worktree's code).
# Outputs in box/work/b1 (own DATA_DIR): ft / OOF files, b1{c,e,u}_ caches, b1s_ sanity val frame, logs; summary in
# box/logs/b1_summary.txt (VERDICT line). Resumable: every step skips outputs that exist.
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
P=${P:-8}; FT_T=${FT_T:-4}; NT=${NT:-16}; PIPE_P=${PIPE_P:-3}; USERFOLD=${USERFOLD:-1}; LINK_CTRL=${LINK_CTRL:-0}
PY=$ROOT/.venv/bin/python; K=14; C3=$((1737331200 + 3 * 86400)); C4=$((1737331200 + 4 * 86400))
# every env flag that could change the plain fine-tune / feature set is cleared, then the spec's flags are set
CLEAN="env -u FT_LOGW -u SPHFIT -u SPHFIT_TAG -u WARM -u WARM_W -u WARM_S -u WARM_TILT -u WARM_EXPO -u WARM_KAPPA -u FT_SEED
  -u FT_OOF -u FT_VALSWAP -u TARGETS -u STEP_H -u MF -u BACKBONE -u JOINT -u BETAU -u LOO -u MCIV -u SLATE -u SPH2 -u DTAG
  -u COCLICK -u CACHE_ONLY -u B1_LUKA_OK -u FT_EPOCHS -u HOOKCHECK_SWAP -u SVD_ROW -u SVD_COL -u DECAY -u SPH_D -u PIPE_SEED"
FLAGS="VAL_DAY=4 K_SVD=$K FT=1 SPH=1 KAPPA=1 POST=1 POST_ITEM=1 POST_FIT=1 PSKIP=1 UCU=1 RATES=1 NOCAL=1 OE=1 EV=1 BAG=0"
export ROOT PY K CLEAN FLAGS FT_T

banner() {
  echo "=================================================================================================="
  echo "B1 RULE FLAG: OOF arms' training rows use labels after their own cutoff (never their own event's fold,"
  echo "never val/eval labels): crosses the team's leak rule for training rows. MEASUREMENT ONLY. No final/eval"
  echo "build may run without Luka's explicit OK."
  echo "=================================================================================================="
}

[ -e .venv ] || ln -s "$BOX/.venv" .venv
mkdir -p data box/logs box/work
for f in train eval meta; do [ -e data/$f.npz ] || ln -s "$BOX/data/$f.npz" data/$f.npz; done
link_npz() { mkdir -p $1; for f in train eval meta; do [ -e $1/$f.npz ] || ln -s "$ROOT/data/$f.npz" $1/$f.npz; done; }

check() {
  local bad=0
  for f in data/train.npz data/eval.npz data/meta.npz "$PY" pipeline.py build_ft.py softmax_ft.py mf.py \
           mg_b1_oof_ft.py mg_b1_eval.py; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time"; bad=1; }
  grep -q "_build_b1(c, D, evs, with_label)" pipeline.py || { echo "pipeline.py lacks the B1 hook: wrong commit"; bad=1; }
  "$PY" -m py_compile pipeline.py mg_b1_oof_ft.py mg_b1_eval.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn, lightgbm" || { echo "venv lacks a package"; bad=1; }
  echo "worktree HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?'), disk free $(df -h . | awk 'NR==2{print $4}')"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

# one fine-tune job: "ctl DAY" (plain build_ft.py) or "event F" / "user F" (OOF fit at day 4); $1 = DATA_DIR, $2 = epochs
ftjob() {
  W=$1; E=$2; kind=$3; a=$4; T="OMP_NUM_THREADS=$FT_T OPENBLAS_NUM_THREADS=$FT_T MKL_NUM_THREADS=$FT_T N_THREADS=$FT_T"
  if [ $kind = ctl ]; then
    c=$((1737331200 + a * 86400)); f=$W/ft_c${c}_k${K}_r0.4_c0.35_e$E.npz; [ -f $f ] && return 0
    $CLEAN $T DATA_DIR=$W K_SVD=$K FT_EPOCHS=$E "$PY" -u build_ft.py $a > $W/ft_ctl_d$a.log 2>&1 \
      && echo "  ctl ft day$a done $(date +%T)" || echo "  ctl ft day$a FAILED ($W/ft_ctl_d$a.log)"
  else
    $CLEAN $T DATA_DIR=$W K_SVD=$K FT_EPOCHS=$E B1_MODE=$kind "$PY" -u mg_b1_oof_ft.py fit 4 $a > $W/ft_${kind}_f$a.log 2>&1 \
      && echo "  OOF $kind fold $a done $(date +%T)" || echo "  OOF $kind fold $a FAILED ($W/ft_${kind}_f$a.log)"
  fi
}
export -f ftjob

need_files() {   # $1 = DATA_DIR, $2 = epochs, $3 = ctl days, $4 = OOF prefixes
  local miss=0
  for d in $3; do c=$((1737331200 + d * 86400)); [ -f $1/ft_c${c}_k${K}_r0.4_c0.35_e$2.npz ] || { echo "missing ctl ft day$d"; miss=1; }; done
  for p in $4; do for f in 0 1 2 3 4; do [ -f $1/${p}${f}_c${C4}_k${K}_r0.4_c0.35_e$2.npz ] || { echo "missing $p$f"; miss=1; }; done; done
  [ $miss = 0 ]
}

banner
if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  W=box/work/b1_smoke; link_npz $W
  { echo "ctl 3"; echo "ctl 4"; for f in 0 1 2 3 4; do echo "event $f"; done; } \
    | xargs -P "$P" -n 2 bash -c 'ftjob '"$W"' 1 "$0" "$1"'
  need_files $W 1 "3 4" "mg_oof" || { echo SMOKE_FAILED; exit 1; }
  grep -h "B1 fit\|fine-tune:" $W/ft_event_f*.log || true
  $CLEAN $FLAGS DATA_DIR=$W FT_EPOCHS=1 FT_OOF=mg_oof HOOKCHECK_SWAP=$C3 N_THREADS=8 OMP_NUM_THREADS=4 \
    "$PY" -u mg_b1_oof_ft.py hookcheck 3 2000 > box/logs/b1_smoke_hook.log 2>&1 || true
  grep -E "hookcheck|NON-TASTE|HOOK_" box/logs/b1_smoke_hook.log || true
  grep -q HOOK_OK box/logs/b1_smoke_hook.log && echo SMOKE_OK || { echo "SMOKE_FAILED (box/logs/b1_smoke_hook.log)"; exit 1; }
  exit 0
fi

[ "$MODE" = run ] || { echo "usage: mg_b1_driver.sh dry|smoke|run"; exit 2; }
check
W=box/work/b1; link_npz $W
echo "=== B1 run start $(date '+%F %T')"
# ---- 1. control ft files (as-of-cutoff, days 1-4) + 5 event-fold (+ 5 user-fold) OOF fits at C4, all in parallel
if [ "$LINK_CTRL" = 1 ]; then
  for d in 1 2 3 4; do c=$((1737331200 + d * 86400)); f=ft_c${c}_k${K}_r0.4_c0.35_e8.npz
    [ -e $W/$f ] || { [ -f "$BOX/data/$f" ] && ln -s "$BOX/data/$f" $W/$f && echo "  linked $f"; } || true; done
fi
PFX="mg_oof"; [ "$USERFOLD" = 1 ] && PFX="mg_oof mg_oofu"
{ for d in 1 2 3 4; do echo "ctl $d"; done; for f in 0 1 2 3 4; do echo "event $f"; done
  [ "$USERFOLD" = 1 ] && for f in 0 1 2 3 4; do echo "user $f"; done; true; } \
  | xargs -P "$P" -n 2 bash -c 'ftjob '"$W"' 8 "$0" "$1"'
need_files $W 8 "1 2 3 4" "$PFX" || { echo "ft fits incomplete: stop"; exit 1; }
grep -h "B1 fit\|fine-tune:" $W/ft_event_f*.log $W/ft_user_f*.log 2>/dev/null || true
echo "=== ft fits done $(date +%T)"

# ---- 2. hook equivalence on the real files (4,000 events of the day-3 frame + 500 val events)
[ -f $W/HOOK_OK ] || {
  $CLEAN $FLAGS DATA_DIR=$W FT_OOF=mg_oof HOOKCHECK_SWAP=$C3 N_THREADS=8 OMP_NUM_THREADS=4 \
    "$PY" -u mg_b1_oof_ft.py hookcheck 3 4000 > $W/hookcheck.log 2>&1 || true
  grep -E "hookcheck|NON-TASTE|HOOK_" $W/hookcheck.log || true
  grep -q HOOK_OK $W/hookcheck.log && touch $W/HOOK_OK || { echo "hookcheck failed ($W/hookcheck.log): stop"; exit 1; }
}

# ---- 3. pipelines on the same DATA_DIR: control, event-fold arm, user-fold arm, + sanity val frame (same BLAS threads)
pipe() {
  W=$1; nm=$2; ex=$3; pre=b1${nm}_
  [ -f $W/${pre}Xva.npy ] && [ -f $W/${pre}Xtr.npy ] && return 0
  /usr/bin/time -v $CLEAN $FLAGS $ex CACHE_X=1 CACHE_PRE=$pre DATA_DIR=$W N_THREADS=$NT OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -u pipeline.py val > $W/pipe_$nm.log 2>&1 \
    && echo "  pipeline $nm done $(date +%T)" || echo "  pipeline $nm FAILED ($W/pipe_$nm.log)"
}
sanity() {
  W=$1; [ -f $W/b1s_Xva.npy ] && return 0
  $CLEAN $FLAGS FT_VALSWAP=$C3 CACHE_PRE=b1s_ DATA_DIR=$W N_THREADS=8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 "$PY" -u mg_b1_oof_ft.py valframe > $W/sanity.log 2>&1 \
    && echo "  sanity val frame done $(date +%T)" || echo "  sanity val frame FAILED ($W/sanity.log)"
}
export -f pipe sanity; export NT
{ echo "c:"; echo "e:FT_OOF=mg_oof"; [ "$USERFOLD" = 1 ] && echo "u:FT_OOF=mg_oofu"; echo "s:"; true; } \
  | xargs -P "$PIPE_P" -I{} bash -c 'a="{}"; n=${a%%:*}; x=${a#*:}; if [ $n = s ]; then sanity '"$W"'; else pipe '"$W"' $n "$x"; fi'
for n in c e; do [ -f $W/b1${n}_Xva.npy ] || { echo "pipeline $n produced no cache: stop"; exit 1; }; done
grep -h "VAL LightGBM AUC\|B1 FT_OOF\|Maximum resident" $W/pipe_*.log || true

# ---- 4. evaluation: identity asserts, light LightGBM per arm, paired bootstrap, verdict
{
  banner
  echo "B1 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null), USERFOLD=$USERFOLD"
  for n in c e u; do [ -f $W/pipe_$n.log ] && echo "pipeline $n (own ES LightGBM, 127 leaves): $(grep 'VAL LightGBM AUC' $W/pipe_$n.log | tail -1)"; done
  DATA_DIR=$W NT=$NT OMP_NUM_THREADS=8 "$PY" -u mg_b1_eval.py
} 2>&1 | tee box/logs/b1_summary.txt
echo "=== B1 run end $(date '+%F %T')"
