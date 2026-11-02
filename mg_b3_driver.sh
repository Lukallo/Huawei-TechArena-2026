#!/usr/bin/env bash
# loop-magpie B3 (docs/LOOP_magpie/BIGSTEP.md §2 B3, QUEUE.md B3): the box's A1 `oo` item fine-tune (outside option,
# no-click slates as examples) as a BACKBONE SWAP inside one K24 exposure family, next to a same-recipe control.
#
#   arm  b3oo24 : mg_b3_oo_ft.py writes ft_c{c}_k24_r0.4_c0.35_e16_lw0.3.npz (+ .b3oo marker) for days 1..7 into
#                 box/work/b3oo24 first; box/drivers/fam2.sh then finds them, skips build_ft.py, runs the leak-fixed
#                 sphfit.py on them and builds the val (VAL_DAY=4, frames days 1-3) and final (frames 1-6, eval C7) caches.
#   ctl  b3ctl24: box/drivers/fam2.sh unchanged (build_ft.py = production get_ft_log) in box/work/b3ctl24.
#   Both: box/family.py MODE=val (exposure recipe, K24) -> box/gate.py gate from $BOX (pool + kept) -> paired net verdict
#   (mg_b3_oo_ft.py net: per house half, arm minus control). PASS: net >= +0.00015 with 4/4 halves > 0.
#   family.py MODE=final for the arm (and the control, for a keep with a replacement) only on PASS unless FINAL=all.
#
# Run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> with mg_b3_oo_ft.py and mg_b3_driver.sh copied in from
# loop-magpie (the only non-claude-dev files). BOX = the box's main repo root (.venv, data/{train,eval,meta}.npz,
# adx/pool_rg/, box/kept.json); the gate runs from there.
#   BOX=/path/to/box/repo bash mg_b3_driver.sh dry      # inputs, compile, leak-fixed sphfit present (seconds) -> DRY_OK
#   BOX=/path/to/box/repo bash mg_b3_driver.sh smoke    # K24 day 4, 1 epoch: port check (PORT_OK) + oo ft + sphfit 1 ep
#   BOX=/path/to/box/repo nohup bash mg_b3_driver.sh run > box/logs/b3_driver.out 2>&1 &
# Env: FTP (oo fine-tunes at once, 7), NT (family.py threads, 12), FINAL (pass|all|none, default pass).
# Resumable: ft files with .b3oo markers, fam2.sh / family.py markers, gate outputs are all skipped when present.
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
FTP=${FTP:-7}; NT=${NT:-12}; FINAL=${FINAL:-pass}
K=24; E=16; DAYS="1 2 3 4 5 6 7"; PY=$ROOT/.venv/bin/python; ARM=b3oo24; CTL=b3ctl24
# flags that would change the ft file name, the fine-tune or the cache recipe must come only from fam2.sh
unset FT_OOF FT_VALSWAP B1_LUKA_OK SPHFIT_TAG DTAG FT_SEED SVD_ROW SVD_COL SPH_D FT_INIT_DIR B3_CHECK || true
export ROOT BOX PY K E NT FINAL

[ -e .venv ] || ln -s "$BOX/.venv" .venv
mkdir -p data box/logs box/work
for f in train eval meta; do [ -e data/$f.npz ] || ln -s "$BOX/data/$f.npz" data/$f.npz; done
link_npz() { mkdir -p $1; for f in train eval meta; do [ -e $1/$f.npz ] || ln -s ../../../data/$f.npz $1/$f.npz; done; }
export -f link_npz
ftname() { echo "box/work/$1/ft_c$((1737331200 + $2 * 86400))_k${K}_r0.4_c0.35_e${3:-$E}_lw0.3.npz"; }
export -f ftname

check() {
  local bad=0
  for f in data/train.npz data/eval.npz data/meta.npz "$PY" pipeline.py build_ft.py softmax_ft.py sphfit.py mf.py \
           r5b_expo.py box/family.py box/gate.py box/drivers/fam2.sh mg_b3_oo_ft.py \
           "$BOX/adx/pool_rg/pool_r6_rg.npz" "$BOX/adx/pool_rg/pool_r6_rg.json" "$BOX/box/gate.py"; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  grep -q "companion rates from impressions before c only" sphfit.py || { echo "sphfit.py lacks the leak fix: wrong commit"; bad=1; }
  grep -q "def get_ft_log" pipeline.py || { echo "pipeline.py lacks get_ft_log: wrong commit"; bad=1; }
  grep -q 'FT="FT_LOGW=0.3 FT_EPOCHS=16"' box/drivers/fam2.sh || { echo "fam2.sh FT flags changed: ft names would not match"; bad=1; }
  grep -q 'ls \$W/ft_c\${c}_k\${K}_\*.npz' box/drivers/fam2.sh || { echo "fam2.sh no longer skips existing ft files"; bad=1; }
  grep -q '^K = 24\|; K = 24' box/family.py || echo "note: box/family.py exposure K is not 24 (check)"
  command -v flock >/dev/null || { echo "MISSING flock"; bad=1; }
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time (fam2.sh uses it)"; bad=1; }
  "$PY" -m py_compile mg_b3_oo_ft.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn, lightgbm, torch, pandas" || { echo "venv lacks a package"; bad=1; }
  for n in $ARM $CTL; do
    if ls box/work/$n/ft_c*_k${K}_*.npz >/dev/null 2>&1; then echo "note: box/work/$n already has ft files (resume)"; fi
  done
  echo "worktree HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?'), disk free $(df -h . | awk 'NR==2{print $4}')"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  W=box/work/b3_smoke; link_npz $W; c=$((1737331200 + 4 * 86400)); L=box/logs/b3_smoke.log
  : > $L
  env DATA_DIR=$W K_SVD=$K FT_LOGW=0.3 FT_EPOCHS=1 B3_CHECK=1 N_THREADS=8 OMP_NUM_THREADS=8 \
      "$PY" -u mg_b3_oo_ft.py 4 >> $L 2>&1 || { grep -E "port check|Error|assert" $L | tail -5; echo "SMOKE_FAILED: port check ($L)"; exit 1; }
  grep -q PORT_OK $L || { echo "SMOKE_FAILED: no PORT_OK ($L)"; exit 1; }
  env DATA_DIR=$W K_SVD=$K FT_LOGW=0.3 FT_EPOCHS=1 N_THREADS=8 OMP_NUM_THREADS=8 "$PY" -u mg_b3_oo_ft.py 4 >> $L 2>&1
  env DATA_DIR=$W VAL_DAY=4 K_SVD=$K FT_LOGW=0.3 FT_EPOCHS=1 SF_EPOCHS=1 N_THREADS=8 OMP_NUM_THREADS=8 \
      "$PY" -u sphfit.py >> $L 2>&1
  f=$W/ft_c${c}_k${K}_r0.4_c0.35_e1_lw0.3.npz
  ls -l $f $f.b3oo $W/sphfit_c${c}_k${K}_lw.npy && cat $f.b3oo && echo && echo SMOKE_OK || { echo "SMOKE_FAILED ($L)"; exit 1; }
  grep -E "port check|b3 oo|B3 oo|within|best dev|saved" $L | tail -8 || true
  exit 0
fi

[ "$MODE" = run ] || { echo "usage: mg_b3_driver.sh dry|smoke|run"; exit 2; }
check
echo "=== B3 run start $(date '+%F %T')"

# ---- arm: oo fine-tune at every cutoff day 1..7 (own DATA_DIR), BEFORE fam2.sh so it never builds a production file
oo_arm() {
  set -e
  W=box/work/$ARM; L=box/logs/b3_$ARM.log; link_npz $W
  {
    echo "=== $ARM (K$K, oo fine-tune e$E) $(date '+%F %T')"
    ftday() {
      d=$1; f=$(ftname $ARM $d)
      [ -f $f ] && [ -f $f.b3oo ] && return 0
      env DATA_DIR=$W K_SVD=$K FT_LOGW=0.3 FT_EPOCHS=$E N_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
          MKL_NUM_THREADS=4 /usr/bin/time -v "$PY" -u mg_b3_oo_ft.py $d > $W/b3_ft_d$d.log 2>&1
    }
    export -f ftday; export W
    for d in $DAYS; do echo $d; done | xargs -P "$FTP" -I{} bash -c 'ftday {} || echo "  oo ft day {} FAILED ($W/b3_ft_d{}.log)"'
    for d in $DAYS; do f=$(ftname $ARM $d)
      [ -f $f ] && [ -f $f.b3oo ] || { echo "$ARM: oo ft missing for day $d ($W/b3_ft_d$d.log): stop arm"; return 1; }
    done
    echo "  oo ft days 1-7 done $(date +%T); c0 per day: $(for d in $DAYS; do grep -o '"c0": [-0-9.e]*' $(ftname $ARM $d).b3oo; done | tr '\n' ' ')"
    lineage $ARM
  } > $L 2>&1
}

# ---- control: fam2.sh exactly as production (build_ft.py inside)
ctl_arm() {
  set -e
  W=box/work/$CTL; L=box/logs/b3_$CTL.log; link_npz $W
  {
    echo "=== $CTL (K$K, production fine-tune e$E) $(date '+%F %T')"
    if ls $W/*.b3oo >/dev/null 2>&1; then echo "$CTL: found .b3oo markers in the control dir: stop"; return 1; fi
    lineage $CTL
  } > $L 2>&1
}

# ---- shared: fam2.sh (sphfit days 1-7, val + final caches) -> family.py val -> gate from $BOX
lineage() {
  N=$1; W=box/work/$N
  bash box/drivers/fam2.sh $N $K "" > box/logs/fam_$N.log 2>&1 || true
  [ -f $W/VAL_CACHE_DONE ] || { echo "$N: val cache failed (box/logs/fam_$N.log, $W/val.log)"; return 1; }
  for d in 4; do grep -h "best dev\|within" $W/prep_sph_d$d.log 2>/dev/null | tail -2 | sed "s/^/  sphfit d$d: /" || true; done
  export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
  flock $W/.expo_val.lock env MODE=val DIR=$W NAME=expo EXPO_ONLY=1 "$PY" box/family.py >> $W/expo_val.log 2>&1
  [ -f $W/fam_${N}_VAL_DONE ] || /usr/bin/time -v env MODE=val DIR=$W NAME=$N N_THREADS=$NT \
      "$PY" box/family.py > $W/fam_${N}_val.log 2>&1
  grep -E "VAL |Maximum resident" $W/fam_${N}_val.log || true
  [ -s $W/fam_${N}_GATED ] || (cd "$BOX" && .venv/bin/python box/gate.py gate --name $N \
      --val "$ROOT/$W/fam_${N}_pva_bag.npy" --val-rows "$ROOT/$W/fam_${N}_Rva.npy") > $W/fam_${N}_GATED
  cat $W/fam_${N}_GATED
  echo "=== $N val done $(date '+%F %T')"
}
export ARM CTL DAYS FTP
export -f oo_arm ctl_arm lineage

oo_arm & pa=$!; ctl_arm & pc=$!
ra=0; rc=0; wait $pa || ra=$?; wait $pc || rc=$?
echo "  arm exit $ra, control exit $rc $(date +%T)"

# ---- paired net verdict
S=box/logs/b3_summary.txt
{
  echo "B3 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null), arm $ARM vs control $CTL (K$K)"
  for n in $ARM $CTL; do echo "--- $n"; cat box/work/$n/fam_${n}_GATED 2>/dev/null || echo "  no gate output"
    grep -h "VAL " box/work/$n/fam_${n}_val.log 2>/dev/null | tail -2 || true; done
  for d in $DAYS; do f=$(ftname $ARM $d).b3oo; [ -f $f ] && echo "  day$d $(cat $f)"; done
  if [ -s box/work/$ARM/fam_${ARM}_GATED ] && [ -s box/work/$CTL/fam_${CTL}_GATED ]; then
    "$PY" mg_b3_oo_ft.py net box/work/$ARM/fam_${ARM}_GATED box/work/$CTL/fam_${CTL}_GATED || echo "B3 VERDICT: PARSE_ERROR (gate output format)"
  else
    echo "B3 VERDICT: INCOMPLETE (a gate output is missing; see box/logs/b3_$ARM.log, b3_$CTL.log)"
  fi
} | tee $S

# ---- finals (arm, and the control so a replacement keep is possible) only on PASS unless FINAL=all
if [ "$FINAL" = all ] || { [ "$FINAL" = pass ] && grep -q "B3 VERDICT: PASS" $S; }; then
  for n in $ARM $CTL; do W=box/work/$n
    [ -f $W/FINAL_CACHE_DONE ] || { echo "$n: final cache failed ($W/final.log)"; continue; }
    flock $W/.expo_final.lock env MODE=final DIR=$W NAME=expo EXPO_ONLY=1 "$PY" box/family.py >> $W/expo_final.log 2>&1
    [ -f $W/fam_${n}_FINAL_DONE ] || env MODE=final DIR=$W NAME=$n N_THREADS=$NT "$PY" box/family.py > $W/fam_${n}_final.log 2>&1
    tail -1 $W/fam_${n}_final.log; ls -l $W/l1/fam_${n}_ev.npy $W/final_Rev.npy 2>/dev/null || true
  done | tee -a $S
fi
echo "=== B3 run end $(date '+%F %T')"
