#!/usr/bin/env bash
# loop-magpie B9 (docs/LOOP_magpie/QUEUE.md B9, BIGSTEP.md Round 3): joint MAP of U and V on the 8-ball under the exact
# 11-way MNL with an outside option + exposure hinge + repeat bonus (mg_b9_jointexpo.py), gated on box2's
# JOB-feinmaster-2 machinery (the a2 set = S + R + 0.105 J in $FM2).
# Run from the BOX repo root (claude-dev checkout: .venv, data/{train,eval}.npz, adx/pool_rg/pool_r6_rg.npz, r5b_expo.py,
# data/sphfit_c1737676800_k24_lw.npy, $FM2 = box2's ../fm2 with S_{va,ev}.npy and a2parts/) with mg_b9_jointexpo.py +
# this file copied in.
#   bash mg_b9_driver.sh dry     # inputs, compile, imports; extracts feinmaster's fm_joint_b14_va.npy / fm_pool_rva.npy
#                                # from the main-branch zip if missing -> DRY_OK (seconds)
#   bash mg_b9_driver.sh smoke   # SMOKE fits (SMOKE_U users, 20 steps, 1 round) J, S and a final-mode J, with GRADCHECK
#                                # and EXCOS_MATCH -> SMOKE_OK (~10 min)
#   nohup bash mg_b9_driver.sh run > box/logs/b9_driver.out 2>&1 &
#                                # arm J (must print REPRO_OK, else STOP), then arms S and S14 in parallel, then the gate
#                                # (VERDICT B9), then the C7 final of the passing arm (FINAL=auto)
#   bash mg_b9_driver.sh jsweep  # only if J printed REPRO_MISMATCH: 3 J variants (LSCALE 0.25 | UINIT zero | NSTEP 300),
#                                # within / Spearman per variant; rerun `run` with the env of the one that reproduces
# Env: NT (threads, 32; S and S14 get NT/2 each), FM2 (../fm2), POOL (adx/pool_rg/pool_r6_rg.npz), FINAL (auto | 1 | 0),
#      FARM (arm for FINAL=1, default the verdict arm or S), plus the fitter env (BETA C0 OUTER NSTEP LSCALE UINIT TQ NEWT
#      REPMODE HMATCH SMOKE_U) passed through.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-dry}
NT=${NT:-32}; FM2=${FM2:-../fm2}; POOL=${POOL:-adx/pool_rg/pool_r6_rg.npz}; FINAL=${FINAL:-auto}
export FM2 POOL
W=box/work/b9; L=box/logs; mkdir -p $W $L
[ -f .venv/bin/activate ] && . .venv/bin/activate
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
SPHV=data/sphfit_c1737676800_k24_lw.npy

check() {
  local bad=0
  for f in data/train.npz data/eval.npz $POOL r5b_expo.py mg_b9_jointexpo.py $SPHV \
           $FM2/S_va.npy $FM2/S_ev.npy $FM2/a2parts/a1terms_va.npy $FM2/a2parts/a1terms_ev.npy \
           $FM2/a2parts/j14cen_va.npy $FM2/a2parts/j14cen_ev.npy $FM2/a2parts/va_rowidx.npy $FM2/a2parts/ev_rowid.npy; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }; done
  [ -e $SPHV ] || echo "  (sphfit C4 cache: build it with the claude-dev sphfit.py at VAL_DAY=4 K_SVD=24, the *_lw.npy file A2 started from)"
  [ -e $FM2/S_va.npy ] || echo "  (FM2: box2's JOB-feinmaster-2 dir; recreate with python box/box2_fm2.py export after unzipping a2parts)"
  if [ ! -e data/fm_joint_b14_va.npy ] || [ ! -e data/fm_pool_rva.npy ]; then
    echo "extracting fm_joint_b14_va.npy + fm_pool_rva.npy from origin/main agent-exchange/2026-11-02_nihal-to-adarsh_a2-jointmap.zip"
    git fetch -q origin main || true
    git show origin/main:agent-exchange/2026-11-02_nihal-to-adarsh_a2-jointmap.zip > $W/a2jm.zip \
      && unzip -o -j $W/a2jm.zip '*fm_joint_b14_va.npy' '*fm_pool_rva.npy' -d data > /dev/null || true
  fi
  for f in data/fm_joint_b14_va.npy data/fm_pool_rva.npy; do [ -e $f ] || { echo "MISSING $f (A2 reproduction target)"; bad=1; }; done
  python -m py_compile mg_b9_jointexpo.py || bad=1
  python -c "import numpy, scipy, sklearn, torch, pandas; print('torch', torch.__version__)" || bad=1
  echo "NT $NT FM2 $FM2 POOL $POOL FINAL $FINAL, free RAM $(free -g 2>/dev/null | awk 'NR==2{print $7}') GB"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

fitarm() {   # fitarm ARM SMOKE NT LOG [extra env...]
  local a=$1 sm=$2 nt=$3 lg=$4; shift 4
  env "$@" MODE=fit ARM=$a SMOKE=$sm NT=$nt $TIME python -u mg_b9_jointexpo.py > $lg 2>&1 \
    || { echo "fit $a FAILED ($lg)"; tail -25 $lg; return 1; }
  grep -E "GRADCHECK|EXCOS_MATCH|warm-up|build cut|scalars|fit .* done|^.*arm .*cos AUC|vs arm J|NOTE|REPRO|WARN|Maximum resident" $lg || true
}

case $MODE in
  dry) check ;;
  smoke)
    check
    fitarm J 1 $NT $W/fit_J_smoke.log
    fitarm S 1 $NT $W/fit_S_smoke.log
    env MODE=final ARM=J SMOKE=1 NT=$NT $TIME python -u mg_b9_jointexpo.py > $W/final_J_smoke.log 2>&1 \
      || { echo "final smoke FAILED"; tail -25 $W/final_J_smoke.log; exit 1; }
    grep -E "GRADCHECK|warm-up|build cut|eval cos|B9_FINAL_DONE|Maximum resident" $W/final_J_smoke.log || true
    grep -q "GRADCHECK OK" $W/fit_J_smoke.log && grep -q "EXCOS_MATCH .* OK" $W/fit_J_smoke.log \
      && grep -q "GRADCHECK OK" $W/fit_S_smoke.log && grep -q B9_FINAL_DONE $W/final_J_smoke.log \
      && echo SMOKE_OK || { echo SMOKE_FAILED; exit 1; } ;;
  jsweep)
    check
    i=0
    for v in "LSCALE=0.25" "UINIT=zero" "NSTEP=300"; do
      i=$((i + 1)); mkdir -p box/work/b9_js$i
      fitarm J 0 $NT $W/jsweep_$i.log WORK=box/work/b9_js$i $v || true
      echo "== jsweep $v: $(grep -E 'REPRO_' $W/jsweep_$i.log || echo 'no REPRO line')"
    done
    echo "rerun: <the reproducing env> bash mg_b9_driver.sh run (delete $W/fit_J.log first)" ;;
  run)
    check
    if ! grep -q REPRO_OK $W/fit_J.log 2>/dev/null; then fitarm J 0 $NT $W/fit_J.log; fi
    if ! grep -q REPRO_OK $W/fit_J.log; then
      echo "STOP: arm J did not reproduce A2 (REPRO_MISMATCH): nothing else is read. Try: bash mg_b9_driver.sh jsweep"; exit 0
    fi
    h=$(( NT / 2 )); [ $h -ge 1 ] || h=1
    ok=1
    { grep -q "saved data/mg_b9_S_cos" $W/fit_S.log 2>/dev/null || fitarm S 0 $h $W/fit_S.log; } &
    { grep -q "saved data/mg_b9_S14_cos" $W/fit_S14.log 2>/dev/null || fitarm S14 0 $h $W/fit_S14.log; } &
    wait || ok=0
    [ -e data/mg_b9_S_cos_va.npy ] || { echo "arm S failed"; exit 1; }
    MODE=gate NT=$NT python -u mg_b9_jointexpo.py 2>&1 | tee $W/gate.log
    v=$(grep "^VERDICT B9" $W/gate.log | awk '{print $3}'); echo "gate verdict: $v"
    farm=${FARM:-$(python -c "import json; print(json.load(open('$W/verdict.json')).get('arm', 'S'))")}
    case $FINAL in
      0) echo "FINAL=0: no final" ;;
      1) env MODE=final ARM=$farm NT=$NT $TIME python -u mg_b9_jointexpo.py > $W/final_$farm.log 2>&1 || { tail -25 $W/final_$farm.log; exit 1; }
         grep -E "warm-up|build cut|scalars|eval cos|candidate|wrote|saved|B9_FINAL_DONE|Maximum resident" $W/final_$farm.log ;;
      auto) if [ "$v" = PASS ]; then
              env MODE=final ARM=$farm NT=$NT $TIME python -u mg_b9_jointexpo.py > $W/final_$farm.log 2>&1 || { tail -25 $W/final_$farm.log; exit 1; }
              grep -E "warm-up|build cut|scalars|eval cos|candidate|wrote|saved|B9_FINAL_DONE|Maximum resident" $W/final_$farm.log
            else echo "no PASS: no C7 final (FINAL=1 to force)"; fi ;;
    esac
    echo "B9_RUN_DONE $(date '+%F %T')" ;;
  *) echo "usage: $0 dry|smoke|run|jsweep"; exit 2 ;;
esac
