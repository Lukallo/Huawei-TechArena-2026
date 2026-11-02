#!/usr/bin/env bash
# loop-magpie B11 (docs/LOOP_magpie/QUEUE.md B11, BIGSTEP.md Round 3): per-user EB attention slope w_u on the exposure hinge / ex_cos.
# Run from the BOX repo root (claude-dev checkout: .venv, data/{train,eval}.npz, adx/pool_rg/pool_r6_rg.npz, box/gate.py,
# box/kept.json, box/family.py, box/box3_famx.py, a K24 cache dir) with mg_b11_slope.py + this file copied in.
#   bash mg_b11_driver.sh dry        # inputs, compile, imports -> DRY_OK (seconds)
#   bash mg_b11_driver.sh smoke      # pretest SMOKE (1/5 events, 40 rounds) + val npz SMOKE (LEAKTEST) -> SMOKE_OK (~10 min)
#   bash mg_b11_driver.sh pretest    # residual harness over pool + kept -> VERDICT B11: PASS / PARK / DEAD (~10 min)
#   nohup bash mg_b11_driver.sh run > box/logs/b11_driver.out 2>&1 &
#                                    # pretest; on PASS (or FORCE=1): FEXTRA npz val+final for DIR, control + b11 K24
#                                    # families (box3_famx.py), both gated vs pool + kept, finals for b11 on a gate PASS
# Env: DIR (K24 cache dir, box/work/k24), PRE (v_), SEEDS (1,2), NT (threads, 44), CTL (control family name; an existing
#      DIR/fam_<CTL>_pva_bag.npy with the same SEEDS is reused, e.g. CTL=box3_k24ctl on box3), NAME (mg_b11_k24),
#      GATE (gate command, "python box/gate.py"), FORCE (1 = build the family even on PARK), FINAL (auto | 1 | 0),
#      MERGE (an FEXTRA npz, e.g. box/work/box3/g6x_val.npz, whose columns are kept and B11 appended: then the arm is
#      G6 + B11 and CTL should be the G6 family: set MERGE_FINAL too).
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-dry}
DIR=${DIR:-box/work/k24}; PRE=${PRE:-v_}; SEEDS=${SEEDS:-1,2}; NT=${NT:-44}
CTL=${CTL:-mg_b11_ctl}; NAME=${NAME:-mg_b11_k24}; GATE=${GATE:-python box/gate.py}
FORCE=${FORCE:-0}; FINAL=${FINAL:-auto}; MERGE=${MERGE:-}; MERGE_FINAL=${MERGE_FINAL:-}
W=box/work/b11; L=box/logs; mkdir -p $W $L
. .venv/bin/activate
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT

check() {
  local bad=0
  for f in data/train.npz data/eval.npz adx/pool_rg/pool_r6_rg.npz box/gate.py box/kept.json box/family.py \
           box/box3_famx.py mg_b11_slope.py r5b_expo.py; do [ -e "$f" ] || { echo "MISSING $f"; bad=1; }; done
  for f in ${PRE}Rtr.npy ${PRE}Rva.npy ${PRE}Xtr.npy final_Rtr.npy final_Rev.npy final_Xev.npy; do
    [ -e "$DIR/$f" ] || { echo "MISSING $DIR/$f (family step)"; bad=1; }; done
  python -m py_compile mg_b11_slope.py box/box3_famx.py || bad=1
  python -c "import numpy, pandas, lightgbm, sklearn, scipy" || bad=1
  [ -z "$MERGE" ] || [ -e "$MERGE" ] || { echo "MISSING MERGE $MERGE"; bad=1; }
  [ -f $DIR/fam_${CTL}_pva_bag.npy ] && echo "control $CTL: reusing $DIR/fam_${CTL}_pva_bag.npy (must be SEEDS=$SEEDS)" \
    || echo "control $CTL: will be built"
  echo "DIR $DIR PRE $PRE SEEDS $SEEDS NT $NT NAME $NAME FINAL $FINAL MERGE ${MERGE:-none}, free RAM $(free -g | awk 'NR==2{print $7}') GB"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

pretest() {   # pretest [SMOKE]
  local sm=${1:-0} lg=$W/pretest$([ "${1:-0}" = 1 ] && echo _smoke || true).log
  MODE=pretest SMOKE=$sm NT=$NT /usr/bin/time -v python -u mg_b11_slope.py > $lg 2>&1 || { echo "pretest FAILED ($lg)"; tail -20 $lg; exit 1; }
  grep -E "^(GATE0|EXCOS_MATCH|base|calib|X |P |PX|X - |P - |PX - |VERDICT)|Maximum resident" $lg
}

xnpz() {      # xnpz val|final [SMOKE] -> $W/b11x_<mode>.npz
  local m=$1 sm=${2:-0} o=$W/b11x_$1.npz lg=$W/xnpz_$1$([ "${2:-0}" = 1 ] && echo _smoke || true).log
  [ "$sm" = 0 ] && [ -s $o ] && { echo "  $o exists"; return 0; }
  MODE=$m SMOKE=$sm CACHE=$DIR PRE=$PRE OUT=$o /usr/bin/time -v python -u mg_b11_slope.py > $lg 2>&1 \
    || { echo "xnpz $m FAILED ($lg)"; tail -20 $lg; exit 1; }
  grep -E "LEAKTEST|B11X_OK|block|Maximum resident" $lg
  if [ "$sm" = 0 ] && [ -n "$MERGE" ]; then     # prepend the MERGE columns (rows asserted equal)
    local mz=$MERGE; [ $m = final ] && mz=${MERGE_FINAL:?MERGE_FINAL}
    MODE=merge OUT=$o MERGE=$mz python mg_b11_slope.py || { echo "merge $m FAILED"; rm -f $o; exit 1; }
  fi
}

fam() {       # fam val|final NAME FEXTRA
  local m=$1 n=$2 x=$3 tag; tag=$([ $1 = val ] && echo VAL || echo FINAL)
  [ -f $DIR/fam_${n}_${tag}_DONE ] && { echo "  $n $m: done"; return 0; }
  FEXTRA=$x MODE=$m DIR=$DIR NAME=$n SEEDS=$SEEDS N_THREADS=$NT /usr/bin/time -v python box/box3_famx.py > $L/b11_fam_${n}_$m.log 2>&1 \
    || { echo "family $n $m FAILED ($L/b11_fam_${n}_$m.log)"; tail -20 $L/b11_fam_${n}_$m.log; exit 1; }
  [ $m = val ] && touch $DIR/fam_${n}_VAL_DONE
  grep -E "FEXTRA|Maximum resident" $L/b11_fam_${n}_$m.log || true
}
gate() {      # gate NAME
  local n=$1 g=$W/gate_$1.log
  [ -s $g ] || $GATE gate --name $n --val $PWD/$DIR/fam_${n}_pva_bag.npy --val-rows $PWD/$DIR/fam_${n}_Rva.npy > $g 2>&1 || true
  grep -E "^GATE|house|standalone|Spearman|PASS|FAIL" $g || tail -5 $g
}

case $MODE in
  dry) check ;;
  smoke)
    check; pretest 1; grep -q "EXCOS_MATCH.*OK" $W/pretest_smoke.log || { echo "SMOKE_FAILED (EXCOS_MATCH)"; exit 1; }
    xnpz val 1; grep -q "LEAKTEST OK" $W/xnpz_val_smoke.log && grep -q B11X_OK $W/xnpz_val_smoke.log && echo SMOKE_OK || { echo SMOKE_FAILED; exit 1; } ;;
  pretest) pretest 0 ;;
  run)
    check
    [ -s $W/pretest.log ] && grep -q "^VERDICT B11" $W/pretest.log || pretest 0
    v=$(grep "^VERDICT B11" $W/pretest.log | awk '{print $3}'); echo "pretest verdict: $v"
    if [ "$v" != PASS ] && [ "$FORCE" != 1 ]; then echo "B11 stops at the pre-test ($v); no family built"; exit 0; fi
    xnpz val
    [ -f $DIR/fam_${CTL}_pva_bag.npy ] || fam val $CTL "" &
    fam val $NAME $PWD/$W/b11x_val.npz & wait
    [ -f $DIR/fam_${CTL}_VAL_DONE ] || [ -f $DIR/fam_${CTL}_pva_bag.npy ] || { echo "control val failed"; exit 1; }
    [ -f $DIR/fam_${NAME}_VAL_DONE ] || { echo "b11 val failed"; exit 1; }
    echo "== gate control $CTL"; gate $CTL
    echo "== gate b11 $NAME"; gate $NAME
    MODE=cmp CTL_VA=$DIR/fam_${CTL}_pva_bag.npy CTL_R=$DIR/fam_${CTL}_Rva.npy B11_VA=$DIR/fam_${NAME}_pva_bag.npy \
      B11_R=$DIR/fam_${NAME}_Rva.npy python mg_b11_slope.py | tee $W/b11_vs_ctl.txt || true
    case $FINAL in
      0) echo "FINAL=0: no finals" ;;
      1) xnpz final; fam final $NAME $PWD/$W/b11x_final.npz ;;
      auto) if grep -qE "PASS" $W/gate_$NAME.log; then xnpz final; fam final $NAME $PWD/$W/b11x_final.npz
            else echo "b11 family did not PASS its gate: no finals (FINAL=1 to force)"; fi ;;
    esac
    echo "B11_RUN_DONE $(date '+%F %T')" ;;
  *) echo "usage: $0 dry|smoke|pretest|run"; exit 2 ;;
esac
