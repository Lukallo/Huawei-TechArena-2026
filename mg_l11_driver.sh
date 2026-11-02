#!/usr/bin/env bash
# loop-magpie L11: L1's signed-ALS column block INSIDE the production exposure family (box/family.py recipe) on the
# box's K24 production caches. Arms: l11_bb (backbone init), l11_nobb (NOINIT=1), l11_ref (same run without the L1
# block: the apples-to-apples reference), optional l11_refnobb.
#
# Run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> with mg_l1_sals.py, mg_l11_cols.py, mg_l11_family.py,
# mg_l11_driver.sh copied in from loop-magpie (no existing file is edited). BOX = the box's main repo root (has .venv,
# data/{train,eval,meta}.npz, adx/pool_rg/, box/kept.json and the K24 caches built by its J2). The box's caches are
# only READ; everything this job writes is in <job>/data_l11 and <job>/box/work/l11.
#   BOX=/path/to/box/repo bash mg_l11_driver.sh dry     # inputs + which K24 caches exist (seconds)
#   BOX=/path/to/box/repo bash mg_l11_driver.sh smoke   # needs the val cache: L1 cols (SW=2, 2,000 events/cutoff) for
#                                                       # val days 1-4 + final days 6-7, then family val SMOKE (20 rounds)
#   BOX=/path/to/box/repo nohup bash mg_l11_driver.sh run > box/logs/l11_driver.out 2>&1 &
# K24 caches (auto-detected, waited for in `run`): fam2.sh layout  $BOX/box/work/k24/{v_*,final_*} (+ *_CACHE_DONE), or
# caches.sh layout $BOX/data/s4b24_* + $BOX/data_fb24/final_*. Override: VDIR=... VPRE=... FDIR=...
# Env: ARMS (default "l11_bb l11_nobb l11_ref"), ARM_P (arms at once, 3), NT (family threads, 12), CP (L1 col processes
#      at once, 11), FINAL (all|pass, default all), L1CFG (default JOB-magpie-1's K16 config).
# Outputs per arm N: box/work/l11/fam_N_pva_bag.npy + fam_N_Rva.npy (gate --val/--val-rows),
#      box/work/l11/l1/fam_N_ev.npy + fam_N_Rev.npy (gate keep --ev/--ev-rows), fam_N_GATED, box/logs/l11_summary.txt.
# Resumable: L1 col files, the exposure cache and family done markers are skipped when present.
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
ARMS=${ARMS:-"l11_bb l11_nobb l11_ref"}; ARM_P=${ARM_P:-3}; NT=${NT:-12}; CP=${CP:-11}; FINAL=${FINAL:-all}
L1CFG=${L1CFG:-"K=16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0"}
PY=$ROOT/.venv/bin/python; W=box/work/l11; L1D=data_l11
export POOL=$BOX/adx/pool_rg/pool_r6_rg.npz
export ROOT BOX PY W L1D NT L1CFG FINAL

[ -e .venv ] || ln -s "$BOX/.venv" .venv
mkdir -p data box/logs $W $L1D
for f in train eval meta; do [ -e data/$f.npz ] || ln -s "$BOX/data/$f.npz" data/$f.npz; done

# ---- K24 cache locations (VDIR/VPRE val cache, FDIR final cache); empty = not ready yet
vready() { [ -s "$1/${2}Rva.npy" ] && [ -s "$1/${2}Xva.npy" ] && [ -s "$1/${2}Rtr.npy" ] && grep -qx postU_pclick "$1/${2}cols.txt"; }
fready() { [ -s "$1/final_Rev.npy" ] && [ -s "$1/final_Xev.npy" ] && [ -s "$1/final_Rtr.npy" ] && grep -qx postU_pclick "$1/final_cols.txt"; }
find_val() {
  if [ -n "${VDIR:-}" ]; then vready "$VDIR" "${VPRE:-v_}" && echo "$VDIR ${VPRE:-v_}"; return 0; fi
  if [ -f "$BOX/box/work/k24/VAL_CACHE_DONE" ] && vready "$BOX/box/work/k24" v_; then echo "$BOX/box/work/k24 v_"
  elif vready "$BOX/data" s4b24_; then echo "$BOX/data s4b24_"; fi
}
find_fin() {
  if [ -n "${FDIR:-}" ]; then fready "$FDIR" && echo "$FDIR"; return 0; fi
  if [ -f "$BOX/box/work/k24/FINAL_CACHE_DONE" ] && fready "$BOX/box/work/k24"; then echo "$BOX/box/work/k24"
  elif fready "$BOX/data_fb24"; then echo "$BOX/data_fb24"; fi
}
export -f vready fready

check() {
  local bad=0
  for f in data/train.npz data/eval.npz "$PY" r5b_expo.py box/family.py mg_l1_sals.py mg_l11_cols.py mg_l11_family.py \
           "$POOL" "$BOX/box/gate.py" "$BOX/box/kept.json"; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  command -v flock >/dev/null || { echo "MISSING flock"; bad=1; }
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time"; bad=1; }
  "$PY" -m py_compile mg_l1_sals.py mg_l11_cols.py mg_l11_family.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn, lightgbm" || { echo "venv lacks a package"; bad=1; }
  # mg_l11_family.py must be box/family.py plus the L1 block: same recipe constants as this worktree's box/family.py
  for pat in "BAG_CFGS = \[dict(num_leaves=31, min_data_in_leaf=1000" "NMAX, STEP, GROW = " "def q23(c, u, it, fm, KG=20):"; do
    grep -q "$pat" box/family.py && grep -q "$pat" mg_l11_family.py || { echo "recipe drift vs box/family.py: $pat"; bad=1; }
  done
  v=$(find_val || true); f=$(find_fin || true)
  echo "val cache: ${v:-NOT READY}; final cache: ${f:-NOT READY}"
  echo "worktree HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?'), arms [$ARMS], L1 [$L1CFG], disk free $(df -h . | awk 'NR==2{print $4}')"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

# one L1 column file: cols MODE DAY CACHE PRE OUT [extra env]
cols() {
  m=$1; d=$2; c=$3; p=$4; o=$5; shift 5
  [ -f $o/mg_l11_${m}_c$d.npz ] && return 0
  env $L1CFG "$@" L11_MODE=$m DAY=$d CACHE=$c PRE=$p OUT=$o OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      /usr/bin/time -v "$PY" -u mg_l11_cols.py > box/logs/l11_cols_$(basename $o)_${m}_d$d.log 2>&1 &&
    echo "  cols $m day$d done $(date +%T) $(grep -h 'Maximum resident' box/logs/l11_cols_$(basename $o)_${m}_d$d.log)" ||
    echo "  cols $m day$d FAILED (box/logs/l11_cols_$(basename $o)_${m}_d$d.log)"
}
export -f cols
expo() {   # exposure cache once per mode: reused from the box's lineage dir if it has one, else built into $W
  { [ -f "$2/expo_$1.npz" ] && [ -f "$2/VAL_CACHE_DONE" ]; } || [ -f $W/expo_$1.npz ] && return 0
  flock $W/.expo_$1.lock env MODE=$1 DIR=$2 PRE=${3:-v_} OUT=$W NAME=expo NOL1=1 EXPO_ONLY=1 N_THREADS=$NT \
      "$PY" -u mg_l11_family.py >> $W/expo_$1.log 2>&1
}
export -f expo
arm_env() { case $1 in l11_bb) echo "";; l11_nobb) echo "NOINIT=1";; l11_ref) echo "NOL1=1";; l11_refnobb) echo "NOL1=1 NOINIT=1";;
            *) echo "unknown arm $1" >&2; return 1;; esac; }
export -f arm_env

if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  read -r VD VP <<< "$(find_val)"; FD=$(find_fin || true)
  [ -n "${VD:-}" ] || { echo "SMOKE_FAILED: val cache not ready"; exit 1; }
  S=data_l11_smoke; mkdir -p $S
  pids=""
  for d in 1 2 3 4; do cols val $d "$VD" "$VP" $S SMOKE=1 & pids="$pids $!"; done
  if [ -n "$FD" ]; then for d in 6 7; do cols final $d "$FD" final_ $S SMOKE=1 & pids="$pids $!"; done; else echo "  (final cache not ready: final cols smoke skipped)"; fi
  for p in $pids; do wait $p || true; done
  for d in 1 2 3 4; do [ -f $S/mg_l11_val_c$d.npz ] || { echo "SMOKE_FAILED: val cols day $d"; exit 1; }; done
  [ -z "$FD" ] || for d in 6 7; do [ -f $S/mg_l11_final_c$d.npz ] || { echo "SMOKE_FAILED: final cols day $d"; exit 1; }; done
  grep -h -E "sanity AUC|columns,|saved" box/logs/l11_cols_data_l11_smoke_*.log | head -20 || true
  expo val "$VD" "$VP"
  env SMOKE=1 MODE=val DIR="$VD" PRE="$VP" OUT=$W L1DIR=$S NAME=l11_smoke N_THREADS=8 "$PY" -u mg_l11_family.py \
      > box/logs/l11_smoke_family.log 2>&1 || { echo "SMOKE_FAILED (box/logs/l11_smoke_family.log)"; exit 1; }
  grep -E "L1 day|L1 block|SANITY|VAL " box/logs/l11_smoke_family.log
  echo SMOKE_OK; exit 0
fi

[ "$MODE" = run ] || { echo "usage: mg_l11_driver.sh dry|smoke|run"; exit 2; }
check
echo "=== L11 run start $(date '+%F %T')"
for a in $ARMS; do arm_env $a >/dev/null; done

val_part() {
  until [ -n "$(find_val || true)" ]; do sleep 300; done; sleep 180   # let the cache's last np.save finish
  read -r VD VP <<< "$(find_val)"; echo "  val cache $VD ($VP) $(date +%T)"
  for d in 1 2 3 4; do echo $d; done | xargs -P "$CP" -I{} bash -c "cols val {} '$VD' '$VP' $L1D"
  for d in 1 2 3 4; do [ -f $L1D/mg_l11_val_c$d.npz ] || { echo "val cols day $d missing: stop val"; return 1; }; done
  expo val "$VD" "$VP" || { echo "expo val failed ($W/expo_val.log)"; return 1; }
  env MODE=val DIR="$VD" PRE="$VP" OUT=$W L1DIR=$L1D NAME=joincheck JOINCHECK=1 "$PY" -u mg_l11_family.py > box/logs/l11_joincheck_val.log 2>&1 \
    || { echo "val JOINCHECK failed (box/logs/l11_joincheck_val.log)"; return 1; }
  echo "  val cols + expo + join OK $(date +%T)"
  varm() {
    N=$1; L=$W/fam_${N}_val.log
    [ -f $W/fam_${N}_VAL_DONE ] || /usr/bin/time -v env $(arm_env $N) MODE=val DIR="$2" PRE="$3" OUT=$W L1DIR=$L1D NAME=$N \
        N_THREADS=$NT OMP_NUM_THREADS=$NT "$PY" -u mg_l11_family.py > $L 2>&1 || { echo "  $N val FAILED ($L)"; return 0; }
    grep -E "VAL |SANITY|Maximum resident" $L || true
    (cd "$BOX" && .venv/bin/python box/gate.py gate --name $N --val "$ROOT/$W/fam_${N}_pva_bag.npy" \
        --val-rows "$ROOT/$W/fam_${N}_Rva.npy") > $W/fam_${N}_GATED 2>&1 || true
    echo "  $N gate: $(grep -h -E "GATE|PASS|FAIL" $W/fam_${N}_GATED | tail -2 | tr '\n' ' ')"
  }
  export -f varm
  for a in $ARMS; do echo $a; done | xargs -P "$ARM_P" -I{} bash -c "varm {} '$VD' '$VP'"
}
final_prep() {
  until [ -n "$(find_fin || true)" ]; do sleep 300; done; sleep 180
  FD=$(find_fin); echo "  final cache $FD $(date +%T)"
  for d in 1 2 3 4 5 6 7; do echo $d; done | xargs -P "$CP" -I{} bash -c "cols final {} '$FD' final_ $L1D"
  for d in 1 2 3 4 5 6 7; do [ -f $L1D/mg_l11_final_c$d.npz ] || { echo "final cols day $d missing: stop final"; return 1; }; done
  expo final "$FD" || { echo "expo final failed ($W/expo_final.log)"; return 1; }
  env MODE=final DIR="$FD" OUT=$W L1DIR=$L1D NAME=joincheck JOINCHECK=1 "$PY" -u mg_l11_family.py > box/logs/l11_joincheck_final.log 2>&1 \
    || { echo "final JOINCHECK failed (box/logs/l11_joincheck_final.log)"; return 1; }
  echo "  final cols + expo + join OK $(date +%T)"
}
export -f val_part final_prep find_val find_fin
val_part & vp=$!; final_prep & fp=$!
vok=0; fok=0; wait $vp || vok=1; wait $fp || fok=1
echo "=== val part rc $vok, final prep rc $fok $(date +%T)"

if [ $fok = 0 ]; then
  FD=$(find_fin)
  farm() {
    N=$1; L=$W/fam_${N}_final.log
    [ -f $W/fam_${N}_VAL_DONE ] || { echo "  $N: no val run, no final"; return 0; }
    [ "$FINAL" = all ] || grep -q PASS $W/fam_${N}_GATED || { echo "  $N: gate did not pass, no final (FINAL=pass)"; return 0; }
    [ -f $W/fam_${N}_FINAL_DONE ] || env $(arm_env $N) MODE=final DIR="$2" OUT=$W L1DIR=$L1D NAME=$N N_THREADS=$NT \
        OMP_NUM_THREADS=$NT "$PY" -u mg_l11_family.py > $L 2>&1 || { echo "  $N final FAILED ($L)"; return 0; }
    echo "  $N final: $(tail -1 $L)"
  }
  export -f farm
  for a in $ARMS; do echo $a; done | xargs -P "$ARM_P" -I{} bash -c "farm {} '$FD'"
fi

{
  echo "L11 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null), arms [$ARMS], L1 [$L1CFG]"
  grep -h "sanity AUC" box/logs/l11_cols_data_l11_val_d4.log 2>/dev/null || true
  for N in $ARMS; do
    echo "--- $N [$(arm_env $N)]"
    grep -h -E "VAL |SANITY|Maximum resident" $W/fam_${N}_val.log 2>/dev/null || echo "  no val log"
    cat $W/fam_${N}_GATED 2>/dev/null || echo "  no gate output"
    ls -l $W/fam_${N}_pva_bag.npy $W/fam_${N}_Rva.npy $W/l1/fam_${N}_ev.npy $W/fam_${N}_Rev.npy 2>/dev/null || true
  done
} | tee box/logs/l11_summary.txt
echo "=== L11 run end $(date '+%F %T')"
