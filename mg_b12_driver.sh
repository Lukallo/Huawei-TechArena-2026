#!/usr/bin/env bash
# loop-magpie B12 (docs/LOOP_magpie/QUEUE.md B12, PANEL.md B12): the exposure sampler fitted by its own likelihood
# (Poisson / softmax MF of the pre-cutoff impression matrix with user and item offsets) instead of r5b_expo's
# sqrt-normalised SVD; then, on PASS, the new exposure block as a drop-in inside one K24 exposure family.
#
#   stage 1 (pre-test, ~15-30 min): mg_b12_poisexpo.py fitarm for ARMS (default k24 = rank 23 + offsets on r5b's binary
#           matrix, k16, k24raw = impression counts), P at once, at the VAL_DAY=4 cutoff on the r6_rg pool rows; then
#           eval: r5b control (REPRO vs box4 mixexpo 0.5696), within table, paired bootstrap, residual harness (box3
#           resmine calibration + shallow arm) over the kept blend -> VERDICT B12: PASS / PARK / DEAD.
#   stage 2 (build, only on PASS or BUILD=all; ~1-1.5 h): control dir b12ctl24 and arm dir b12pe24, both linking the
#           cache files of the production K24 lineage FAMSRC; ctl uses the production expo_val.npz, the arm an
#           expo_val.npz whose r5b columns are the Poisson drop-in (same 38 names; Q23 copied). box/family.py MODE=val
#           in both -> box/gate.py gate from $BOX (pool + kept) -> paired net (arm - ctl per house half, PASS
#           >= +0.00010 4/4). SIB=<kept K24 family name>: both also gated with SIB left out of the base (loo dir;
#           $BOX/box/kept.json untouched). Finals (expo final build + family.py final for arm and ctl) only on a
#           family PASS unless FINAL=all|none. Nothing is kept: Luka keeps.
#
# Run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> with mg_b12_poisexpo.py and mg_b12_driver.sh copied in from
# loop-magpie (no other non-claude-dev file; no existing file edited). BOX = the box's main repo root (.venv,
# data/{train,eval,meta}.npz, adx/pool_rg/, box/gate.py, box/kept.json).
#   BOX=/path/to/box bash mg_b12_driver.sh dry      # inputs, compile, torch, SELFTEST_OK, FAMSRC files -> DRY_OK
#   BOX=/path/to/box bash mg_b12_driver.sh smoke    # 1-epoch k24 fitarm + eval (RROUNDS 20) + build test block -> SMOKE_OK
#   BOX=/path/to/box nohup bash mg_b12_driver.sh run > box/logs/b12_driver.out 2>&1 &
#   BOX=/path/to/box bash mg_b12_driver.sh build    # stage 2 by hand (e.g. after a PARK, with BUILD=all semantics)
# Env: ARMS ("k24:24:bin k16:16:bin k24raw:24:raw"), MAIN (k24), P (arms at once, 3), NT (threads per fit, 16),
#      FAMSRC ($BOX/box/work/k24: a K24 lineage dir with v_* / final_* caches), FAMLINK (extra file names to link from
#      FAMSRC, e.g. EXTRA npz), FAMENV (extra env for both family.py runs, e.g. "EXTRA=g6x"), FNT (family threads, 12),
#      SIB (kept family to leave out for the replacement reading), BASE (residual base npy; built from $BOX if unset),
#      BUILD (pass|all|none), FINAL (pass|all|none), plus the fit knobs of mg_b12_poisexpo.py (EPOCHS, LR, LAMU, ...).
# Resumable: pre_*.npz, base, expo npz, family VAL/FINAL markers, GATED files are skipped when present.
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
ARMS=${ARMS:-"k24:24:bin k16:16:bin k24raw:24:raw"}; MAIN=${MAIN:-k24}; P=${P:-3}; NT=${NT:-16}
FAMSRC=${FAMSRC:-$BOX/box/work/k24}; FAMLINK=${FAMLINK:-}; FAMENV=${FAMENV:-}; FNT=${FNT:-12}; SIB=${SIB:-}
BUILD=${BUILD:-pass}; FINAL=${FINAL:-pass}
PY=$ROOT/.venv/bin/python; W=box/work/b12; ARM=b12pe24; CTL=b12ctl24; S=box/logs/b12_summary.txt
POOL=$BOX/adx/pool_rg/pool_r6_rg.npz; BASE=${BASE:-$ROOT/$W/base_kept_va.npy}
CACHE="v_Xtr.npy v_ytr.npy v_Rtr.npy v_Xva.npy v_Rva.npy v_yva.npy v_cols.txt final_Xtr.npy final_ytr.npy final_Rtr.npy final_Xev.npy final_Rev.npy final_cols.txt"
export ROOT BOX PY NT POOL MAIN W

[ -e .venv ] || ln -s "$BOX/.venv" .venv
mkdir -p data box/logs $W
for f in train eval meta; do [ -e data/$f.npz ] || ln -s "$BOX/data/$f.npz" data/$f.npz; done

check() {
  local bad=0
  for f in data/train.npz data/eval.npz "$PY" r5b_expo.py box/family.py mg_b12_poisexpo.py "$POOL" \
           "$BOX/adx/pool_rg/pool_r6_rg.json" "$BOX/box/gate.py" "$BOX/box/kept.json"; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  grep -q "def exposure_feats(base_u, base_i, tgt_u, tgt_i, first_mask, k=24, pw=0.5)" r5b_expo.py \
    || { echo "r5b_expo.py signature changed: wrong commit"; bad=1; }
  grep -q 'XC = f"{DIR}/expo_{MODE}.npz"' box/family.py || { echo "box/family.py no longer caches expo_{mode}.npz"; bad=1; }
  grep -q "names = sorted(Fte)" box/family.py || { echo "box/family.py expo column order changed"; bad=1; }
  "$PY" -m py_compile mg_b12_poisexpo.py || bad=1
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time (fitarm logs use it)"; bad=1; }
  "$PY" -c "import numpy, scipy, sklearn, lightgbm, torch, pandas" || { echo "venv lacks a package"; bad=1; }
  NT=4 "$PY" mg_b12_poisexpo.py selftest > $W/selftest.log 2>&1 && grep -h "selftest\|SELFTEST_OK" $W/selftest.log \
    || { tail -20 $W/selftest.log; echo "SELFTEST failed ($W/selftest.log)"; bad=1; }
  local miss=""
  for f in $CACHE; do [ -e "$FAMSRC/$f" ] || miss="$miss $f"; done
  if [ -n "$miss" ]; then echo "note: FAMSRC $FAMSRC lacks:$miss (stage 2 val needs the v_* files, finals the final_* ones)"; fi
  [ -e "$FAMSRC/expo_val.npz" ] || echo "note: $FAMSRC/expo_val.npz missing: stage 2 builds it in the control dir (EXPO_ONLY)"
  [ -n "$SIB" ] && { grep -q "\"$SIB\"" "$BOX/box/kept.json" || { echo "SIB $SIB not in $BOX/box/kept.json"; bad=1; }; }
  echo "kept: $(grep -o '"name": "[^"]*"' "$BOX/box/kept.json" | cut -d'"' -f4 | tr '\n' ' ')"
  echo "worktree HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?'), disk free $(df -h . | awk 'NR==2{print $4}'), nproc $(nproc)"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

mkbase() {
  [ -s "$BASE" ] && return 0
  (cd "$BOX" && "$PY" "$ROOT/mg_b12_poisexpo.py" base "$BASE") > $W/base.log 2>&1 || { cat $W/base.log; return 1; }
  grep -h "base:\|BASE_NOTE" $W/base.log
}

link_dir() {   # $1 = dir: cache files (+ FAMLINK) of FAMSRC as symlinks; never an expo npz or a family output
  mkdir -p $1
  for f in $CACHE $FAMLINK; do [ -e "$FAMSRC/$f" ] && [ ! -e $1/$f ] && ln -s "$FAMSRC/$f" $1/$f; done; return 0
}

prod_expo() {  # $1 = val|final: production expo npz in the control dir (linked from FAMSRC or built there)
  local m=$1 C=box/work/$CTL
  [ -e $C/expo_$m.npz ] && return 0
  if [ -e "$FAMSRC/expo_$m.npz" ]; then ln -s "$FAMSRC/expo_$m.npz" $C/expo_$m.npz; return 0; fi
  env OMP_NUM_THREADS=$FNT MODE=$m DIR=$C NAME=expo EXPO_ONLY=1 "$PY" box/family.py > $C/expo_$m.log 2>&1
}

famrun() {     # $1 = name/dir, $2 = val|final
  local N=$1 m=$2 D=box/work/$1 U; U=$(echo $2 | tr a-z A-Z)
  [ -f $D/fam_${N}_${U}_DONE ] && return 0
  env $FAMENV OMP_NUM_THREADS=$FNT OPENBLAS_NUM_THREADS=$FNT MKL_NUM_THREADS=$FNT MODE=$m DIR=$D NAME=$N N_THREADS=$FNT \
      "$PY" box/family.py > $D/fam_${N}_$m.log 2>&1
}

gate() {       # $1 = name, $2 = gate root (dir holding box/kept.json), $3 = output file
  local N=$1 D=box/work/$1
  [ -s $3 ] && return 0
  (cd "$2" && "$BOX/.venv/bin/python" "$BOX/box/gate.py" gate --name $N --val "$ROOT/$D/fam_${N}_pva_bag.npy" \
      --val-rows "$ROOT/$D/fam_${N}_Rva.npy") > $3.tmp && mv $3.tmp $3
}

stage2() {
  echo "=== B12 stage 2 (build) $(date '+%F %T'): FAMSRC $FAMSRC, arm $ARM vs control $CTL"
  for f in v_Xtr.npy v_Rtr.npy v_Rva.npy v_cols.txt; do [ -e "$FAMSRC/$f" ] || { echo "FAMSRC lacks $f: stop"; return 1; }; done
  link_dir box/work/$CTL; link_dir box/work/$ARM
  prod_expo val || { echo "production expo_val failed (box/work/$CTL/expo_val.log)"; return 1; }
  [ -s box/work/$ARM/expo_val.npz ] || env NT=$NT MODE=val SRC=box/work/$ARM PEXPO=box/work/$CTL/expo_val.npz \
      OUT=box/work/$ARM/expo_val.npz "$PY" -u mg_b12_poisexpo.py build > $W/build_val.log 2>&1 \
      || { tail -20 $W/build_val.log; echo "build val failed"; return 1; }
  grep -h "test block\|BUILD_OK" $W/build_val.log || true
  famrun $CTL val & pc=$!; famrun $ARM val & pa=$!
  wait $pc || echo "control family val failed (box/work/$CTL/fam_${CTL}_val.log)"
  wait $pa || echo "arm family val failed (box/work/$ARM/fam_${ARM}_val.log)"
  for n in $CTL $ARM; do gate $n "$BOX" box/work/$n/fam_${n}_GATED || echo "gate $n failed"; cat box/work/$n/fam_${n}_GATED 2>/dev/null || true; done
  "$PY" mg_b12_poisexpo.py net box/work/$ARM/fam_${ARM}_GATED box/work/$CTL/fam_${CTL}_GATED | tee $W/family_net.txt \
    || echo "B12 FAMILY VERDICT: INCOMPLETE"
  if [ -n "$SIB" ]; then
    L=$ROOT/$W/loo_$SIB; [ -d $L ] || "$PY" mg_b12_poisexpo.py loo "$BOX" "$SIB" $L
    for n in $CTL $ARM; do gate $n $L box/work/$n/fam_${n}_GATED_loo || echo "loo gate $n failed"; done
    echo "--- replacement reading: base = pool + kept minus $SIB"
    "$PY" mg_b12_poisexpo.py net box/work/$ARM/fam_${ARM}_GATED_loo box/work/$CTL/fam_${CTL}_GATED_loo | tee $W/family_net_loo.txt || true
  fi
  if [ "$FINAL" = all ] || { [ "$FINAL" = pass ] && grep -q "B12 FAMILY VERDICT: PASS" $W/family_net.txt $W/family_net_loo.txt 2>/dev/null; }; then
    for f in final_Xtr.npy final_Rtr.npy final_Rev.npy final_cols.txt; do [ -e "$FAMSRC/$f" ] || { echo "FAMSRC lacks $f: no finals"; return 1; }; done
    prod_expo final || { echo "production expo_final failed"; return 1; }
    [ -s box/work/$ARM/expo_final.npz ] || env NT=$NT MODE=final SRC=box/work/$ARM PEXPO=box/work/$CTL/expo_final.npz \
        OUT=box/work/$ARM/expo_final.npz "$PY" -u mg_b12_poisexpo.py build > $W/build_final.log 2>&1 \
        || { tail -20 $W/build_final.log; echo "build final failed"; return 1; }
    famrun $CTL final & pc=$!; famrun $ARM final & pa=$!; wait $pc || true; wait $pa || true
    for n in $CTL $ARM; do tail -1 box/work/$n/fam_${n}_final.log 2>/dev/null; ls -l box/work/$n/l1/fam_${n}_ev.npy 2>/dev/null || true; done
    echo "keep (Luka decides): cd \$BOX && .venv/bin/python box/gate.py keep --name $ARM --val $ROOT/box/work/$ARM/fam_${ARM}_pva_bag.npy" \
         "--val-rows $ROOT/box/work/$ARM/fam_${ARM}_Rva.npy --ev $ROOT/box/work/$ARM/l1/fam_${ARM}_ev.npy" \
         "--ev-rows $ROOT/box/work/$ARM/final_Rev.npy --w <best w from the GATED line>"
  fi
  echo "=== B12 stage 2 end $(date '+%F %T')"
}

if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  SW=$W/smoke; mkdir -p $SW            # smoke files live in $SW only (B12_WD), never in $W where run looks
  mkbase || { echo "SMOKE_FAILED: base"; exit 1; }
  env SMOKE=1 NT=$NT B12_WD=$SW "$PY" -u mg_b12_poisexpo.py fitarm k24 24 bin > $SW/fit.log 2>&1 \
    || { tail -20 $SW/fit.log; echo "SMOKE_FAILED: fitarm"; exit 1; }
  grep -h "fit k24\|fold-in\|FITARM_OK" $SW/fit.log | tail -6
  env SMOKE=1 NT=$NT MAIN=k24 B12_WD=$SW "$PY" -u mg_b12_poisexpo.py eval "$BASE" > $SW/eval.log 2>&1 \
    || { tail -20 $SW/eval.log; echo "SMOKE_FAILED: eval"; exit 1; }
  grep -h "REPRO\|MAIN\|calibrated\|exm7\|control\|VERDICT" $SW/eval.log
  if [ -e "$FAMSRC/v_Rtr.npy" ]; then
    mkdir -p box/work/$CTL; link_dir box/work/$CTL; prod_expo val || { echo "SMOKE_FAILED: production expo_val"; exit 1; }
    env SMOKE=1 NT=$NT MODE=val SRC=box/work/$CTL PEXPO=box/work/$CTL/expo_val.npz "$PY" -u mg_b12_poisexpo.py build \
        > $SW/build.log 2>&1 || { tail -20 $SW/build.log; echo "SMOKE_FAILED: build"; exit 1; }
    grep -h "test block\|BUILD_SMOKE_OK" $SW/build.log
  else
    echo "note: FAMSRC caches missing: build smoke skipped"
  fi
  echo SMOKE_OK; exit 0
fi

if [ "$MODE" = build ]; then check; stage2 2>&1 | tee -a $S; exit 0; fi

[ "$MODE" = run ] || { echo "usage: mg_b12_driver.sh dry|smoke|run|build"; exit 2; }
check
echo "=== B12 run start $(date '+%F %T'), ARMS $ARMS, MAIN $MAIN"
mkbase || { echo "base failed ($W/base.log)"; exit 1; }
fitone() {
  IFS=: read -r name k cnt <<< "$1"
  [ -s $W/pre_$name.npz ] && return 0
  /usr/bin/time -v env NT=$NT "$PY" -u mg_b12_poisexpo.py fitarm $name $k $cnt > $W/fit_$name.log 2>&1 \
    || echo "  fitarm $name FAILED ($W/fit_$name.log)"
}
export -f fitone
for a in $ARMS; do echo $a; done | xargs -P "$P" -I{} bash -c 'fitone {}'
for a in $ARMS; do n=${a%%:*}; grep -h "FITARM_OK\|Maximum resident\|Elapsed" $W/fit_$n.log 2>/dev/null | sed "s/^/  $n: /" || true; done
{
  echo "B12 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null), ARMS $ARMS, MAIN $MAIN"
  grep -h "base:\|BASE_NOTE" $W/base.log || true
  for a in $ARMS; do n=${a%%:*}; grep -h "J/imp\|fold-in\|singular" $W/fit_$n.log 2>/dev/null | sed -n '1p;$p' | sed "s/^/  $n: /"; done
  "$PY" -u mg_b12_poisexpo.py eval "$BASE" 2>&1 | tee $W/eval.log
} | tee $S
if [ "$BUILD" = all ] || { [ "$BUILD" = pass ] && grep -q "VERDICT B12: PASS" $S; }; then
  stage2 2>&1 | tee -a $S
else
  echo "stage 2 not run (BUILD=$BUILD; pre-test verdict: $(grep -o 'VERDICT B12: [A-Z_]*' $S || echo none))" | tee -a $S
fi
echo "=== B12 run end $(date '+%F %T')"
