#!/usr/bin/env bash
# loop-magpie B17 (docs/LOOP_magpie/QUEUE.md B17, AUDIT.md F4): exact 11-way slate-MNL objective (outside option) mixed
# with binary log loss, as a LightGBM custom objective, on the production exposure family (box/family.py, K24 caches).
# Run from the BOX repo root (claude-dev checkout: .venv, data/{train,eval}.npz, r5b_expo.py, box/family.py, box/gate.py,
# box/kept.json, adx/pool_rg/, a K24 cache dir with v_* + final_* + expo_{val,final}.npz) with mg_b17_mnlobj.py + this
# file copied in. box/family.py is not edited (mg_b17_mnlobj.py fam execs it with three textual hooks).
#   bash mg_b17_driver.sh dry      # inputs, compile, LightGBM >= 4, FD SELFTEST, patched family.py compiles -> DRY_OK
#   bash mg_b17_driver.sh smoke    # 3k cache events: FD check on 5 events, 20 rounds per m; then the patched family on
#                                  # 3k events x 20 rounds end to end (smoke outputs removed) -> SMOKE_OK (~5-10 min)
#   nohup bash mg_b17_driver.sh run > box/logs/b17_driver.out 2>&1 &
#                                  # control m=0 (= box/family.py unchanged) + arms m in ARMS_M, same caches and SEEDS,
#                                  # paired val compare, gate of the best arm vs pool + kept, finals only on PASS
# Env: DIR (box/work/k24), PRE (v_), SEEDS (1,2), NT (threads per family, 24), ARMS_M ("0.3 0.7 1"; add 0 to run the
#      m=0 objective through the callable as a plumbing check vs the control), CTL (control name mg_b17_m0; an existing
#      DIR/fam_<CTL>_pva_bag.npy with the same SEEDS is reused, e.g. CTL=k24g), B17_OUTC (fit | 0 | col:<column>),
#      B17_BAG (event | row | none), B17_EBAG (0.8), GATE ("python box/gate.py"), FINAL (auto | 1 | 0), BOOT (50).
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-dry}
DIR=${DIR:-box/work/k24}; PRE=${PRE:-v_}; SEEDS=${SEEDS:-1,2}; NT=${NT:-24}; ARMS_M=${ARMS_M:-"0.3 0.7 1"}
CTL=${CTL:-mg_b17_m0}; GATE=${GATE:-python box/gate.py}; FINAL=${FINAL:-auto}; BOOT=${BOOT:-50}
export B17_OUTC=${B17_OUTC:-fit} B17_BAG=${B17_BAG:-event} B17_EBAG=${B17_EBAG:-0.8}
W=box/work/b17; L=box/logs; mkdir -p $W $L
. .venv/bin/activate
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
arm_name() { echo "mg_b17_m$(echo $1 | tr -d .)"; }      # 0.3 -> mg_b17_m03, 1 -> mg_b17_m1

check() {
  local bad=0
  for f in data/train.npz data/eval.npz r5b_expo.py box/family.py box/gate.py box/kept.json adx/pool_rg/pool_r6_rg.npz \
           mg_b17_mnlobj.py; do [ -e "$f" ] || { echo "MISSING $f"; bad=1; }; done
  for f in ${PRE}Rtr.npy ${PRE}ytr.npy ${PRE}Xtr.npy ${PRE}Rva.npy ${PRE}yva.npy ${PRE}Xva.npy ${PRE}cols.txt \
           final_Rtr.npy final_Xtr.npy final_Rev.npy final_Xev.npy final_cols.txt; do
    [ -e "$DIR/$f" ] || { echo "MISSING $DIR/$f"; bad=1; }; done
  for m in val final; do [ -e $DIR/expo_$m.npz ] && echo "  $DIR/expo_$m.npz present" \
    || echo "  NOTE $DIR/expo_$m.npz absent: family.py builds it first (slow, ~30+ min)"; done
  python -m py_compile mg_b17_mnlobj.py || bad=1
  python -c "import lightgbm as l; assert int(l.__version__.split('.')[0]) >= 4, l.__version__; print('lightgbm', l.__version__)" || bad=1
  python -u mg_b17_mnlobj.py selftest | tail -3 | grep -q SELFTEST_OK && echo "  SELFTEST_OK" || { echo "SELFTEST FAILED"; bad=1; }
  B17_COMPILE_ONLY=1 python mg_b17_mnlobj.py fam | grep -q PATCH_OK && echo "  PATCH_OK" || { echo "PATCH FAILED"; bad=1; }
  [ -n "$B17_OUTC" ] && case $B17_OUTC in col:*) grep -qw "${B17_OUTC#col:}" $DIR/${PRE}cols.txt \
    || { echo "B17_OUTC column ${B17_OUTC#col:} not in $DIR/${PRE}cols.txt"; bad=1; } ;; esac
  [ -f $DIR/fam_${CTL}_pva_bag.npy ] && echo "control $CTL: reusing $DIR/fam_${CTL}_pva_bag.npy (must be SEEDS=$SEEDS)" \
    || echo "control $CTL: will be built (box/family.py unchanged)"
  echo "DIR $DIR PRE $PRE SEEDS $SEEDS NT $NT ARMS_M [$ARMS_M] OUTC $B17_OUTC BAG $B17_BAG $B17_EBAG FINAL $FINAL," \
       "free RAM $(free -g | awk 'NR==2{print $7}') GB"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

fam() {       # fam val|final NAME M   (M = ctl -> box/family.py unchanged)
  local m=$1 n=$2 mm=$3 tag lg; tag=$([ $1 = val ] && echo VAL || echo FINAL); lg=$L/b17_fam_${n}_$m.log
  [ -f $DIR/fam_${n}_${tag}_DONE ] && { echo "  $n $m: done"; return 0; }
  if [ "$mm" = ctl ]; then
    MODE=$m DIR=$DIR NAME=$n SEEDS=$SEEDS N_THREADS=$NT /usr/bin/time -v python -u box/family.py > $lg 2>&1 \
      || { echo "family $n $m FAILED ($lg)"; tail -20 $lg; return 1; }
  else
    B17_M=$mm MODE=$m DIR=$DIR NAME=$n SEEDS=$SEEDS N_THREADS=$NT /usr/bin/time -v python -u mg_b17_mnlobj.py fam > $lg 2>&1 \
      || { echo "family $n $m FAILED ($lg)"; tail -20 $lg; return 1; }
  fi
  grep -E "B17 objective|VAL |wrote|Maximum resident" $lg || true
}

gate() {      # gate NAME
  local n=$1 g=$W/gate_$1.log
  [ -s $g ] || $GATE gate --name $n --val $PWD/$DIR/fam_${n}_pva_bag.npy --val-rows $PWD/$DIR/fam_${n}_Rva.npy > $g 2>&1 || true
  grep -E "^GATE|house|alone" $g || tail -5 $g
}

case $MODE in
  dry) check ;;
  smoke)
    check
    DIR=$DIR PRE=$PRE NEV=3000 python -u mg_b17_mnlobj.py smoke > $W/smoke.log 2>&1 || { echo "smoke FAILED"; tail -20 $W/smoke.log; exit 1; }
    grep -E "FD|smoke m=|B17 objective|SMOKE_OK" $W/smoke.log
    B17_SUBEV=3000 NMAX=20 B17_M=0.7 MODE=val DIR=$DIR NAME=mg_b17_smoke SEEDS=1 N_THREADS=$NT \
      python -u mg_b17_mnlobj.py fam > $W/smoke_fam.log 2>&1 || { echo "smoke family FAILED"; tail -20 $W/smoke_fam.log; exit 1; }
    grep -E "SUBEV|B17|VAL " $W/smoke_fam.log
    grep -q "VAL mg_b17_smoke" $W/smoke_fam.log && grep -q SMOKE_OK $W/smoke.log && ok=1 || ok=0
    rm -f $DIR/fam_mg_b17_smoke_*
    [ $ok = 1 ] && echo SMOKE_OK || { echo SMOKE_FAILED; exit 1; } ;;
  run)
    check
    echo "== val families $(date +%T): control $CTL + arms m in [$ARMS_M]"
    pids=""
    [ -f $DIR/fam_${CTL}_pva_bag.npy ] || { fam val $CTL ctl & pids="$pids $!"; }
    arms=""
    for m in $ARMS_M; do n=$(arm_name $m); arms="$arms,$n:$m"; fam val $n $m & pids="$pids $!"; done
    for p in $pids; do wait $p || true; done
    [ -f $DIR/fam_${CTL}_pva_bag.npy ] || { echo "control val failed"; exit 1; }
    ok=""; for a in ${arms//,/ }; do n=${a%%:*}; [ -f $DIR/fam_${n}_VAL_DONE ] && ok="$ok,$a" || echo "arm $n val failed"; done
    [ -n "$ok" ] || { echo "no arm finished"; exit 1; }
    echo "== paired compare vs m=0"
    DIR=$DIR PRE=$PRE CTL=$CTL ARMS=${ok#,} BOOT=$BOOT python -u mg_b17_mnlobj.py cmp | tee $W/b17_cmp.txt
    best=$(awk '/^BEST/{print $2}' $W/b17_cmp.txt)
    echo "== gate control $CTL"; gate $CTL
    echo "== gate best arm $best"; gate $best
    python mg_b17_mnlobj.py verdict $W/gate_$best.log | tee $W/b17_verdict.txt
    mb=$(echo ",$ok," | grep -o ",$best:[^,]*" | cut -d: -f2)
    case $FINAL in
      0) echo "FINAL=0: no finals" ;;
      1) fam final $best $mb ;;
      auto) if grep -q "VERDICT B17: PASS" $W/b17_verdict.txt; then fam final $best $mb
            else echo "best arm did not PASS (+0.00010, 4/4): no finals (FINAL=1 to force)"; fi ;;
    esac
    if [ -f $DIR/fam_${best}_FINAL_DONE ]; then
      echo "keep (Luka decides; not run): python box/gate.py keep --name $best --val $PWD/$DIR/fam_${best}_pva_bag.npy" \
           "--val-rows $PWD/$DIR/fam_${best}_Rva.npy --ev $PWD/$DIR/l1/fam_${best}_ev.npy --ev-rows $PWD/$DIR/final_Rev.npy --w <w>"
    fi
    echo "B17_RUN_DONE $(date '+%F %T')" ;;
  *) echo "usage: $0 dry|smoke|run"; exit 2 ;;
esac
