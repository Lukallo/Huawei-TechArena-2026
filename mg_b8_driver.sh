#!/usr/bin/env bash
# loop-magpie B8 (docs/LOOP_magpie/QUEUE.md B8, BIGSTEP.md Round 3): attention-weighted skips in the L14 b0 signed-ALS fit.
# Pre-test = mg_b8_attskip.py MODE=raw at the VAL_DAY=4 cutoff, one process per arm (b0 config, only SKIPW/SKIPA/SKIPPOS
# differ), then MODE=cmp on the 479,090 pool rows: within-AUC vs the control (= L14 b0 raw, REPRO line vs 0.79263 /
# 0.7925 / 0.8981), paired event bootstrap, Spearman vs b0 / blend / kept l15_l14hg. VERDICT B8: PASS >= +0.0030 within.
# On PASS (and HEAD=auto|1): the best arm's columns through the L15 head (mg_l15_driver.sh, l15 head + exposure block),
# arm b8_l14 (= l15_l14 with the B8 L14CFG), gated vs pool + kept by the l15 driver; finals with FINAL=pass.
#
# Run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py) with mg_b8_attskip.py, mg_b8_driver.sh and, for
# the head step, mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh mg_l9_adapters.py copied in from loop-magpie.
# BOX = the box's main repo root (.venv, data/{train,eval,meta}.npz, adx/pool_rg/pool_r6_rg.npz, box/gate.py, box/kept.json,
# K24 caches for the head step). No existing file is edited; box files are only read.
#   BOX=/path/to/box bash mg_b8_driver.sh dry       # inputs, compile, imports -> DRY_OK (seconds)
#   BOX=/path/to/box bash mg_b8_driver.sh smoke     # SMOKE=1 (SW 2, 2,000 events) ctl / lift a1 / excos / liftpos a-1 raw
#                                                   # + cmp on the smoke files -> SMOKE_OK (minutes); SMOKE_HEAD=1 also runs
#                                                   # the l15 smoke (LEAKTEST) on the b8 L14 columns (needs the val cache)
#   BOX=/path/to/box nohup bash mg_b8_driver.sh run > box/logs/b8_driver.out 2>&1 &
#   BOX=/path/to/box bash mg_b8_driver.sh head      # force the head step with B8_BEST=<arm> (e.g. after a PARK reading)
# Env: ARMS (name=SKIPW:SKIPA:SKIPPOS list, first = control), NEG (negative-control arm names), P (arm processes at once,
#      4), FIT_NT (BLAS threads per arm, 8), HEAD (auto = only on PASS | 1 | 0), HEAD_ARM (b8_l14 | b8_l14h = + L28 expoB),
#      HGREF / HGREF_ROWS (kept l15_l14hg val scores + row ids; auto-searched under $BOX if unset), EXPO_DIR (as l15).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
B0CFG="K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean HCUT=1"
ARMS=${ARMS:-"ctl=none:0:0 lift_a0.5=lift:0.5:0 lift_a1=lift:1:0 lift_a2=lift:2:0 excos_a1=excos:1:0 lift_am1=lift:-1:0 liftpos_am1=lift:-1:1"}
NEG=${NEG:-"lift_am1 liftpos_am1"}
P=${P:-4}; FIT_NT=${FIT_NT:-8}; HEAD=${HEAD:-auto}; HEAD_ARM=${HEAD_ARM:-b8_l14}
PY=$ROOT/.venv/bin/python; W=box/work/b8
export POOL=$BOX/adx/pool_rg/pool_r6_rg.npz
[ -e .venv ] || ln -s "$BOX/.venv" .venv
mkdir -p data box/logs $W
for f in train eval meta; do [ -e data/$f.npz ] || ln -s "$BOX/data/$f.npz" data/$f.npz; done

arm_env() {     # arm_env NAME -> "SKIPW=.. SKIPA=.. SKIPPOS=.."
  for a in $ARMS; do
    [ "${a%%=*}" = "$1" ] || continue
    IFS=: read -r w x p <<< "${a#*=}"; echo "SKIPW=$w SKIPA=$x SKIPPOS=$p"; return 0
  done
  echo "unknown arm $1" >&2; return 1
}
CTL=${ARMS%%=*}; CTL=${CTL%% *}
find_hg() {     # kept l15_l14hg (J20) val scores + rows, for the Spearman column (optional)
  if [ -n "${HGREF:-}" ]; then echo "$HGREF ${HGREF_ROWS:?HGREF_ROWS}"; return 0; fi
  v=$(find "$BOX" -maxdepth 6 -name '*l15_l14hgxm_va.npy' 2>/dev/null | head -1)
  [ -n "$v" ] || return 0
  r=$(dirname "$v")/$(basename "$v" | sed 's/xm_va\.npy$/_Rva.npy/')
  [ -f "$r" ] && echo "$v $r"
}

check() {
  local bad=0
  for f in data/train.npz "$PY" mg_b8_attskip.py "$POOL"; do [ -e "$f" ] || { echo "MISSING $f"; bad=1; }; done
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time"; bad=1; }
  "$PY" -m py_compile mg_b8_attskip.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn" || bad=1
  [ "$(arm_env $CTL)" = "SKIPW=none SKIPA=0 SKIPPOS=0" ] || { echo "first arm $CTL is not the control (none:0:0)"; bad=1; }
  for a in $ARMS; do arm_env ${a%%=*} >/dev/null || bad=1; done
  hg=$(find_hg || true); echo "l15_l14hg reference: ${hg:-none found (Spearman vs it skipped)}"
  if [ "$HEAD" != 0 ]; then
    for f in mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh mg_l9_adapters.py r5b_expo.py; do
      [ -e $f ] || { echo "MISSING $f (head step)"; [ "$HEAD" = 1 ] && bad=1; }; done
  fi
  echo "B0 [$B0CFG] arms [$ARMS] neg [$NEG] P $P FIT_NT $FIT_NT HEAD $HEAD ($HEAD_ARM), disk free $(df -h . | awk 'NR==2{print $4}')"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

raw_arm() {     # raw_arm NAME [SMOKE]: one day-4 fit + raw columns on the pool rows
  n=$1; sm=${2:-0}; sfx=$([ "$sm" = 1 ] && echo _smoke || true)
  o=data/b8_${n}${sfx}_rawcos_va.npy; lg=$W/raw_${n}${sfx}.log
  [ -s "$o" ] && { echo "  $n$sfx: exists"; return 0; }
  env $B0CFG $(arm_env $n) MODE=raw SMOKE=$sm OUTN=b8_$n FIT_NT=$FIT_NT OMP_NUM_THREADS=$FIT_NT \
      OPENBLAS_NUM_THREADS=$FIT_NT MKL_NUM_THREADS=$FIT_NT /usr/bin/time -v "$PY" -u mg_b8_attskip.py > $lg 2>&1 &&
    echo "  $n$sfx done $(date +%T): $(grep -h ' cosf ' $lg | head -1 | sed 's/^ *//')" ||
    { echo "  $n$sfx FAILED ($lg)"; return 1; }
}
cmp_arms() {    # cmp_arms [SMOKE] -> $W/cmp$sfx.log
  sm=${1:-0}; sfx=$([ "$sm" = 1 ] && echo _smoke || true); al=""
  for a in $ARMS; do n=${a%%=*}; [ "$n" = "$CTL" ] && continue
    [ -s data/b8_${n}${sfx}_rawcos_va.npy ] && al="$al $n=data/b8_${n}${sfx}_rawcos_va.npy"; done
  read -r hv hr <<< "$(find_hg || true)"
  env MODE=cmp CMP_CTRL=data/b8_${CTL}${sfx}_rawcos_va.npy CMP_ARMS="${al# }" CMP_NEG="$NEG" CMP_REF=0.79263,0.7925,0.8981 \
      ${hv:+HGREF=$hv HGREF_ROWS=$hr} OMP_NUM_THREADS=4 "$PY" -u mg_b8_attskip.py > $W/cmp$sfx.log 2>&1 ||
      { echo "cmp FAILED ($W/cmp$sfx.log)"; return 1; }
  grep -E "HGREF|control|REPRO|AUC|HARNESS|VERDICT|BEST" $W/cmp$sfx.log
}
export -f raw_arm arm_env
export ROOT BOX PY W B0CFG ARMS FIT_NT

head_dir() {    # b8head/: the l15 driver with mg_l14_sph.py := mg_b8_attskip.py and arms b8_l14 / b8_l14h added
  H=$ROOT/b8head; mkdir -p $H
  for f in "$ROOT"/*.py; do b=$(basename "$f"); [ "$b" = mg_l14_sph.py ] || ln -sf "$f" $H/$b; done   # incl. mg_l28_expoB.py if copied in
  rm -f $H/mg_l14_sph.py; cp mg_b8_attskip.py $H/mg_l14_sph.py   # imported by the l14 adapter (MODE=lib); SKIPW etc. via L14CFG
  for d in data .venv; do [ -e $H/$d ] || ln -s "$ROOT/$d" $H/$d; done
  sed -e 's/^\( *\)l15_l14) echo "LIN=l14";;/\1l15_l14) echo "LIN=l14";; b8_l14) echo "LIN=l14";; b8_l14h) echo "LIN=l14 EXPOB=1";;/' \
      -e 's/l15_l14|l15_l14_nox|l15_l1l14|l15_l14h)/l15_l14|l15_l14_nox|l15_l1l14|l15_l14h|b8_l14|b8_l14h)/' \
      mg_l15_driver.sh > $H/mg_l15_driver.sh
  grep -q 'b8_l14) echo "LIN=l14";;' $H/mg_l15_driver.sh && grep -q '|b8_l14|b8_l14h)' $H/mg_l15_driver.sh ||
    { echo "head_dir: patching the l15 driver copy failed (mg_l15_driver.sh changed?)"; return 1; }
}
head_cfg() { echo "MG_ADAPTERS=mg_l9_adapters $B0CFG $(arm_env $1)" | sed 's/ HCUT=1//'; }

if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  SA=""; for n in $CTL lift_a1 excos_a1 liftpos_am1; do arm_env $n >/dev/null 2>&1 && SA="$SA $n"; done
  for n in $SA; do echo $n; done | xargs -P "$P" -I{} bash -c 'raw_arm {} 1' || { echo "SMOKE_FAILED: raw arms"; exit 1; }
  grep -h -E "B8 cut|fit cut|sphere-end" $W/raw_*_smoke.log | head -20
  grep -q "B8 cut" $W/raw_lift_a1_smoke.log && ! grep -q "B8 cut" $W/raw_${CTL}_smoke.log ||
    { echo "SMOKE_FAILED: the lift arm did not reweight or the control did"; exit 1; }
  cmp_arms 1 || { echo "SMOKE_FAILED: cmp"; exit 1; }
  if [ "${SMOKE_HEAD:-0}" = 1 ]; then
    head_dir || { echo "SMOKE_FAILED: head_dir"; exit 1; }
    (cd b8head && env BOX="$BOX" SMOKE_LIN=l14 ARMS=$HEAD_ARM FINAL_ARMS=$HEAD_ARM CDR=data_b8 L14CFG="$(head_cfg lift_a1)" \
        bash mg_l15_driver.sh smoke) > box/logs/b8_head_smoke.log 2>&1 || { echo "SMOKE_FAILED: head smoke (box/logs/b8_head_smoke.log)"; exit 1; }
    grep -E "L14 \[|LEAKTEST|SMOKE_OK" box/logs/b8_head_smoke.log | tail -8
  fi
  echo SMOKE_OK; exit 0
fi

run_head() {    # run_head ARM: l15 head + gate (+ finals on PASS) on the B8 arm's L14 columns
  b=$1; arm_env $b >/dev/null || return 1
  head_dir || return 1
  echo "=== B8 head on arm $b [$(head_cfg $b)] arm $HEAD_ARM $(date +%T)"
  (cd b8head && env BOX="$BOX" ARMS=$HEAD_ARM FINAL_ARMS=$HEAD_ARM FINAL=${FINAL:-pass} CDR=data_b8 \
      L14CFG="$(head_cfg $b)" bash mg_l15_driver.sh run) > box/logs/b8_head.out 2>&1 || echo "  head driver rc != 0"
  cat b8head/box/logs/l15_summary_data_b8.txt 2>/dev/null || tail -30 box/logs/b8_head.out
}

if [ "$MODE" = head ]; then check; run_head "${B8_BEST:?set B8_BEST to an arm name}"; exit 0; fi
[ "$MODE" = run ] || { echo "usage: mg_b8_driver.sh dry|smoke|run|head"; exit 2; }
check
echo "=== B8 run start $(date '+%F %T')"
for a in $ARMS; do echo ${a%%=*}; done | xargs -P "$P" -I{} bash -c 'raw_arm {} 0' || echo "  (an arm failed; cmp on the rest)"
[ -s data/b8_${CTL}_rawcos_va.npy ] || { echo "control failed: stop"; exit 1; }
{
  echo "B8 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null || echo '?'), B0 [$B0CFG], arms [$ARMS]"
  grep -h -E "B8 cut|Maximum resident|Elapsed" $W/raw_*.log | grep -v _smoke || true
  for a in $ARMS; do n=${a%%=*}; echo "--- $n [$(arm_env $n)]"; grep -h -E " (cosf|dotf) " $W/raw_$n.log || true; done
  echo "--- cmp"; cmp_arms 0
} | tee box/logs/b8_summary.txt
V=$(grep -h "VERDICT B8:" $W/cmp.log | awk '{print $3}' || true); BEST=$(grep -h "^BEST " $W/cmp.log | awk '{print $2}' || true)
echo "verdict ${V:-?} best ${BEST:-?}"
if [ "$HEAD" = 1 ] || { [ "$HEAD" = auto ] && [ "${V:-}" = PASS ]; }; then
  run_head "$BEST" | tee -a box/logs/b8_summary.txt
else
  echo "no head step (HEAD=$HEAD, verdict ${V:-?})" | tee -a box/logs/b8_summary.txt
fi
echo "=== B8 run end $(date '+%F %T')"
