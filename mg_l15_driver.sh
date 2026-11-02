#!/usr/bin/env bash
# loop-magpie L15: head upgrade pack (mg_head.py) on the box's K24 production caches. First arm: L1's columns (JOB-magpie-1
# config) through the upgraded head = TARGETS=all frames (the cache's own training blocks, incl. later-first events) +
# production exposure block (cache XCOLS + expo_{mode}.npz Q11/Q23) + LightGBM 4 x 900 + 11-way MNL, rank-averaged.
# Control arm l15_l1_nox: the same head without any exposure column (prices the exposure block alone).
# L22 arms (opt-in through ARMS / FINAL_ARMS; the default ARMS are unchanged): l15_l14 = the same head on mg_l14_b0's
# columns (LIN=l14 via MG_ADAPTERS=mg_l9_adapters, L14CFG = the b0 config, K=24 explicit: the adapter's own defaults are
# a0/K16 and only fill unset keys), l15_l14_nox (its no-exposure control), l15_l1l14 (L1 + L14 columns in one head: the
# two lineages' column files merged per day by `mg_l9_adapters.py pack` into $CDR/l1l14, exact-copy columns dropped).
# Composite lineage = lin_parts; cols run per part, the pack runs after them (val and final), resumable.
# L25 arm (opt-in): l15_l1xp = l15_l1 + XPROD=1 (explicit taste x exposure columns in the head; same L1 column files).
# SMOKE_LIN (default l1): the lineage the smoke runs (l14, or l1l14 = both parts + a SMOKE pack of the val days).
#
# Run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> with mg_l1_sals.py, mg_l11_family.py (only its EXPO_ONLY path,
# to build the exposure cache when the box has none), mg_head.py, mg_l15_driver.sh copied in from loop-magpie. No existing
# file is edited. BOX = the box's main repo root (.venv, data/{train,eval,meta}.npz, adx/pool_rg/, box/kept.json, the K24
# caches from its J2). The box's caches are only READ; this job writes <job>/data_l15 and <job>/box/work/l15.
#   BOX=/path/to/box/repo bash mg_l15_driver.sh dry     # inputs + which K24 caches exist (seconds)
#   BOX=/path/to/box/repo bash mg_l15_driver.sh smoke   # needs the val cache: L1 cols (SW=2, 2,000 events/cutoff, LEAKTEST)
#                                                       # val days 1-4 (+ final days 6-7 if that cache exists), exposure
#                                                       # cache, head val SMOKE (20 rounds, 1 MNL epoch)
#   BOX=/path/to/box/repo nohup bash mg_l15_driver.sh run > box/logs/l15_driver.out 2>&1 &
# K24 caches (auto-detected, waited for in `run`): fam2.sh layout $BOX/box/work/k24/{v_*,final_*} (+ *_CACHE_DONE), or
# caches.sh layout $BOX/data/s4b24_* + $BOX/data_fb24/final_*. Override: VDIR=... VPRE=... FDIR=...
# Exposure cache: $VDIR/expo_{mode}.npz if box/family.py built it there, else $EXPO_DIR/expo_{mode}.npz if given (e.g. the
# L11 job's box/work/l11), else built once into box/work/l15 (mg_l11_family.py EXPO_ONLY=1 NOL1=1).
# Env: ARMS (default "l15_l1 l15_l1_nox"), FINAL_ARMS (default "l15_l1"), FINAL (all|pass, default pass), ARM_P (2),
#      NT (head threads, 16), CP (col processes at once, 11), L1CFG (default JOB-magpie-1's K16 config), HEAD_ENV (extra
#      env for every head, e.g. "NSEED=4 NR=900").
# Outputs per arm N: box/work/l15/N{x,m,xm}_va.npy + N_Rva.npy (gate --val/--val-rows), box/work/l15/l1/N{x,m,xm}_ev.npy +
#      N_Rev.npy (gate keep --ev/--ev-rows), N_GATED_{xm,x}, box/logs/l15_summary.txt. Resumable (done markers).
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
ARMS=${ARMS:-"l15_l1 l15_l1_nox"}; FINAL_ARMS=${FINAL_ARMS:-"l15_l1"}; FINAL=${FINAL:-pass}
ARM_P=${ARM_P:-2}; NT=${NT:-16}; CP=${CP:-11}; HEAD_ENV=${HEAD_ENV:-}
L1CFG=${L1CFG:-"K=16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0"}
# L14 b0 (kept as mg_l14_b0): every switch explicit; IVAR / SKAGG / BIAS are mg_l14_sph's defaults, pinned
L14CFG=${L14CFG:-"MG_ADAPTERS=mg_l9_adapters K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"}
SMOKE_LIN=${SMOKE_LIN:-l1}
PY=$ROOT/.venv/bin/python; W=box/work/l15; CDR=data_l15
export POOL=$BOX/adx/pool_rg/pool_r6_rg.npz
export ROOT BOX PY W CDR NT L1CFG L14CFG HEAD_ENV

[ -e .venv ] || ln -s "$BOX/.venv" .venv
mkdir -p data box/logs $W $CDR
for f in train eval meta; do [ -e data/$f.npz ] || ln -s "$BOX/data/$f.npz" data/$f.npz; done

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
export -f vready fready find_val find_fin

# arm -> "LIN=<lineage> <head env>"
arm_env() { case $1 in l15_l1) echo "LIN=l1";; l15_l1_nox) echo "LIN=l1 NOEXPO=1";; l15_l1_nolin) echo "LIN=l1 NOLIN=1";;
            l15_l1xp) echo "LIN=l1 XPROD=1";;
            l15_l14) echo "LIN=l14";; l15_l14_nox) echo "LIN=l14 NOEXPO=1";; l15_l1l14) echo "LIN=l1l14";;
            *) echo "unknown arm $1" >&2; return 1;; esac; }
arm_lin() { arm_env $1 | tr ' ' '\n' | sed -n 's/^LIN=//p'; }
lin_cfg() { case $1 in l1) echo "$L1CFG";; l14) echo "$L14CFG";; *) echo "unknown lineage $1" >&2; return 1;; esac; }
lin_parts() { case $1 in l1l14) echo "l1 l14";; *) echo "$1";; esac; }   # composite lineage -> its column lineages
col_lins() { for l in "$@"; do lin_parts $l; done | tr ' ' '\n' | sed '/^$/d' | sort -u | tr '\n' ' '; }
pack() {        # pack LIN MODE [SMOKE env]: merge the parts' column files of a composite lineage into $CDR-style dir $3
  l=$1; m=$2; o=$3; shift 3; src=""
  [ "$(lin_parts $l)" = "$l" ] && return 0
  for p in $(lin_parts $l); do src="$src $p=$(dirname $o)/$p"; done
  n=0; for d in $(seq 1 $([ $m = val ] && echo 4 || echo 7)); do [ -f $o/mg_head_${l}_${m}_c$d.npz ] || n=1; done
  [ $n = 0 ] && return 0
  env "$@" PACK_MODE=$m PACK_SRC="${src# }" PACK_OUT=$o PACK_NAME=$l "$PY" -u mg_l9_adapters.py pack \
      > box/logs/l15_pack_$(echo $o | tr / _)_$m.log 2>&1 && grep -h PACK_OK box/logs/l15_pack_$(echo $o | tr / _)_$m.log
}
export -f arm_env arm_lin lin_cfg lin_parts col_lins pack

check() {
  local bad=0
  for f in data/train.npz data/eval.npz "$PY" r5b_expo.py mg_l1_sals.py mg_l11_family.py mg_head.py \
           "$POOL" "$BOX/box/gate.py" "$BOX/box/kept.json"; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  command -v flock >/dev/null || { echo "MISSING flock"; bad=1; }
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time"; bad=1; }
  "$PY" -m py_compile mg_l1_sals.py mg_l11_family.py mg_head.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn, lightgbm, pandas, torch" || { echo "venv lacks a package (torch is needed for the MNL head)"; bad=1; }
  for a in $ARMS $FINAL_ARMS; do arm_env $a >/dev/null || bad=1; done
  cl=$(col_lins $(for a in $ARMS $FINAL_ARMS; do arm_lin $a 2>/dev/null; done) $([ "$MODE" = smoke ] && echo $SMOKE_LIN))
  for l in $cl; do lin_cfg $l >/dev/null || bad=1; done
  if echo " $cl " | grep -q " l14 "; then     # L22: the L14 adapter + lineage script
    for f in mg_l9_adapters.py mg_l14_sph.py; do [ -e $f ] || { echo "MISSING $f"; bad=1; }; done
    [ -e mg_l9_adapters.py ] && [ -e mg_l14_sph.py ] && { "$PY" -m py_compile mg_l9_adapters.py mg_l14_sph.py || bad=1; }
    echo "L14 [$L14CFG]"
  fi
  v=$(find_val || true); f=$(find_fin || true)
  echo "val cache: ${v:-NOT READY}; final cache: ${f:-NOT READY}"
  echo "worktree HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?'), arms [$ARMS], finals [$FINAL_ARMS] (FINAL=$FINAL), L1 [$L1CFG], disk free $(df -h . | awk 'NR==2{print $4}')"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

# one lineage column file: cols LIN MODE DAY CACHE PRE OUTDIR [extra env]
cols() {
  l=$1; m=$2; d=$3; c=$4; p=$5; o=$6; shift 6
  [ -f $o/mg_head_${l}_${m}_c$d.npz ] && return 0
  lg=box/logs/l15_cols_$(echo $o | tr / _)_${m}_d$d.log
  env $(lin_cfg $l) "$@" STEP=cols LIN=$l HMODE=$m DAY=$d CACHE=$c PRE=$p CD=$o OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      MKL_NUM_THREADS=4 /usr/bin/time -v "$PY" -u mg_head.py > $lg 2>&1 &&
    echo "  cols $l $m day$d done $(date +%T) $(grep -h 'Maximum resident' $lg)" ||
    echo "  cols $l $m day$d FAILED ($lg)"
}
export -f cols
expo_path() {   # expo_path MODE CACHEDIR -> the exposure cache this job uses
  if [ -f "$2/expo_$1.npz" ] && [ -f "$2/VAL_CACHE_DONE" ]; then echo "$2/expo_$1.npz"
  elif [ -n "${EXPO_DIR:-}" ] && [ -f "$EXPO_DIR/expo_$1.npz" ]; then echo "$EXPO_DIR/expo_$1.npz"
  else echo "$ROOT/$W/expo_$1.npz"; fi
}
expo() {        # expo MODE CACHEDIR PRE: build the exposure cache into $W once unless one is reusable
  [ -f "$(expo_path $1 $2)" ] && return 0
  flock $W/.expo_$1.lock env MODE=$1 DIR=$2 PRE=${3:-v_} OUT=$W NAME=expo NOL1=1 EXPO_ONLY=1 N_THREADS=$NT \
      "$PY" -u mg_l11_family.py >> $W/expo_$1.log 2>&1
  [ -f "$(expo_path $1 $2)" ]
}
export -f expo_path expo

if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  read -r VD VP <<< "$(find_val)"; FD=$(find_fin || true)
  [ -n "${VD:-}" ] || { echo "SMOKE_FAILED: val cache not ready"; exit 1; }
  S=data_l15_smoke; SL=$SMOKE_LIN; SP=$(lin_parts $SL)
  pids=""
  for l in $SP; do
    mkdir -p $S/$l
    for d in 1 2 3 4; do cols $l val $d "$VD" "$VP" $S/$l SMOKE=1 LEAKTEST=1 & pids="$pids $!"; done
    if [ -n "$FD" ]; then for d in 6 7; do cols $l final $d "$FD" final_ $S/$l SMOKE=1 LEAKTEST=1 & pids="$pids $!"; done; fi
  done
  [ -n "$FD" ] || echo "  (final cache not ready: final cols smoke skipped)"
  for p in $pids; do wait $p || true; done
  for l in $SP; do
    for d in 1 2 3 4; do [ -f $S/$l/mg_head_${l}_val_c$d.npz ] || { echo "SMOKE_FAILED: $l val cols day $d"; exit 1; }; done
    [ -z "$FD" ] || for d in 6 7; do [ -f $S/$l/mg_head_${l}_final_c$d.npz ] || { echo "SMOKE_FAILED: $l final cols day $d"; exit 1; }; done
    grep -h -E "training block|LEAKTEST|sanity AUC|columns,|saved" box/logs/l15_cols_data_l15_smoke_${l}_*.log 2>/dev/null | head -40 || true
    [ $(grep -l LEAKTEST_OK box/logs/l15_cols_data_l15_smoke_${l}_*_d*.log 2>/dev/null | wc -l) -ge 4 ] || { echo "SMOKE_FAILED: $l LEAKTEST"; exit 1; }
  done
  if [ "$SP" != "$SL" ]; then mkdir -p $S/$SL; pack $SL val $S/$SL SMOKE=1 || { echo "SMOKE_FAILED: pack (box/logs/l15_pack_*)"; exit 1; }; fi
  expo val "$VD" "$VP" || { echo "SMOKE_FAILED: expo val ($W/expo_val.log)"; exit 1; }
  env SMOKE=1 STEP=head LIN=$SL HMODE=val CACHE="$VD" PRE="$VP" CD=$S/$SL EXPO="$(expo_path val "$VD")" OUT=$W NAME=l15_smoke \
      NT=8 "$PY" -u mg_head.py > box/logs/l15_smoke_head.log 2>&1 || { echo "SMOKE_FAILED (box/logs/l15_smoke_head.log)"; exit 1; }
  grep -E "train rows|lineage block|cache exposure|production exposure|frame:|SANITY|MNL:|VAL |wrote" box/logs/l15_smoke_head.log
  echo SMOKE_OK; exit 0
fi

[ "$MODE" = run ] || { echo "usage: mg_l15_driver.sh dry|smoke|run"; exit 2; }
check
echo "=== L15 run start $(date '+%F %T')"
LINS=$(for a in $ARMS $FINAL_ARMS; do arm_lin $a; done | sort -u | tr '\n' ' '); export LINS
COLLINS=$(col_lins $LINS); export COLLINS          # = LINS unless a composite (l1l14) is asked for
echo "  lineages [$LINS], column lineages [$COLLINS]"

head_arm() {   # head_arm ARM MODE CACHE PRE
  N=$1; m=$2; L=$W/${N}_$m.log; l=$(arm_lin $N)
  env $(arm_env $N) $HEAD_ENV STEP=head HMODE=$m CACHE="$3" PRE="$4" CD=$CDR/$l EXPO="$(expo_path $m "$3")" OUT=$W NAME=$N \
      NT=$NT OMP_NUM_THREADS=$NT /usr/bin/time -v "$PY" -u mg_head.py > $L 2>&1
}
export -f head_arm
val_part() {
  until [ -n "$(find_val || true)" ]; do sleep 300; done; sleep 180   # let the cache's last np.save finish
  read -r VD VP <<< "$(find_val)"; echo "  val cache $VD ($VP) $(date +%T)"
  for l in $COLLINS; do mkdir -p $CDR/$l; for d in 1 2 3 4; do echo "$l $d"; done; done |
    xargs -P "$CP" -L 1 bash -c "cols \$0 val \$1 '$VD' '$VP' $CDR/\$0"
  for l in $COLLINS; do for d in 1 2 3 4; do [ -f $CDR/$l/mg_head_${l}_val_c$d.npz ] || { echo "val cols $l day $d missing: stop val"; return 1; }; done; done
  for l in $LINS; do mkdir -p $CDR/$l; pack $l val $CDR/$l || { echo "val pack $l failed (box/logs/l15_pack_*): stop val"; return 1; }; done
  expo val "$VD" "$VP" || { echo "expo val failed ($W/expo_val.log)"; return 1; }
  echo "  val cols + expo OK ($(expo_path val "$VD")) $(date +%T)"
  varm() {
    N=$1
    if [ ! -f $W/${N}_VAL_DONE ]; then head_arm $N val "$2" "$3" || { echo "  $N val FAILED ($W/${N}_val.log)"; return 0; }; fi
    grep -E "VAL |POOL |SANITY|Maximum resident" $W/${N}_val.log || true
    for k in xm x; do
      [ -f $W/${N}${k}_va.npy ] || continue
      (cd "$BOX" && .venv/bin/python box/gate.py gate --name ${N}$k --val "$ROOT/$W/${N}${k}_va.npy" \
          --val-rows "$ROOT/$W/${N}_Rva.npy") > $W/${N}_GATED_$k 2>&1 || true
      echo "  ${N}$k gate: $(grep -h -E "GATE|PASS|FAIL" $W/${N}_GATED_$k | tail -2 | tr '\n' ' ')"
    done
  }
  export -f varm
  for a in $ARMS; do echo $a; done | xargs -P "$ARM_P" -I{} bash -c "varm {} '$VD' '$VP'"
}
final_prep() {
  until [ -n "$(find_fin || true)" ]; do sleep 300; done; sleep 180
  FD=$(find_fin); echo "  final cache $FD $(date +%T)"
  for l in $COLLINS; do mkdir -p $CDR/$l; for d in 1 2 3 4 5 6 7; do echo "$l $d"; done; done |
    xargs -P "$CP" -L 1 bash -c "cols \$0 final \$1 '$FD' final_ $CDR/\$0"
  for l in $COLLINS; do for d in 1 2 3 4 5 6 7; do [ -f $CDR/$l/mg_head_${l}_final_c$d.npz ] || { echo "final cols $l day $d missing: stop final"; return 1; }; done; done
  for l in $LINS; do mkdir -p $CDR/$l; pack $l final $CDR/$l || { echo "final pack $l failed (box/logs/l15_pack_*): stop final"; return 1; }; done
  expo final "$FD" final_ || { echo "expo final failed ($W/expo_final.log)"; return 1; }
  echo "  final cols + expo OK ($(expo_path final "$FD")) $(date +%T)"
}
export -f val_part final_prep
val_part & vp=$!; final_prep & fp=$!
vok=0; fok=0; wait $vp || vok=1; wait $fp || fok=1
echo "=== val part rc $vok, final prep rc $fok $(date +%T)"

if [ $fok = 0 ]; then
  FD=$(find_fin)
  farm() {
    N=$1
    [ -f $W/${N}_VAL_DONE ] || { echo "  $N: no val run, no final"; return 0; }
    [ "$FINAL" = all ] || grep -q PASS $W/${N}_GATED_xm $W/${N}_GATED_x 2>/dev/null || { echo "  $N: no gate pass, no final (FINAL=pass)"; return 0; }
    [ -f $W/${N}_FINAL_DONE ] || head_arm $N final "$2" final_ || { echo "  $N final FAILED ($W/${N}_final.log)"; return 0; }
    echo "  $N final: $(grep -h wrote $W/${N}_final.log | tail -1)"
  }
  export -f farm
  for a in $FINAL_ARMS; do echo $a; done | xargs -P "$ARM_P" -I{} bash -c "farm {} '$FD'"
fi

{
  echo "L15 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null), arms [$ARMS], L1 [$L1CFG], head env [$HEAD_ENV]"
  echo " $COLLINS " | grep -q " l14 " && echo "L14 [$L14CFG]"
  for l in $COLLINS; do grep -h -E "training block|sanity AUC" box/logs/l15_cols_data_l15_${l}_val_d*.log 2>/dev/null || true; done
  for l in $LINS; do [ "$(lin_parts $l)" = "$l" ] || grep -h -E "dropping|PACK_OK" box/logs/l15_pack_data_l15_${l}_*.log 2>/dev/null || true; done
  for N in $ARMS; do
    echo "--- $N [$(arm_env $N)]"
    grep -h -E "train rows|frame:|LightGBM seed 0|SANITY|VAL |POOL |Spearman GBDT|Maximum resident" $W/${N}_val.log 2>/dev/null || echo "  no val log"
    for k in xm x; do echo "  gate ${N}$k:"; cat $W/${N}_GATED_$k 2>/dev/null || echo "  no gate output"; done
    ls -l $W/${N}xm_va.npy $W/${N}_Rva.npy $W/l1/${N}xm_ev.npy $W/${N}_Rev.npy 2>/dev/null || true
  done
} | tee box/logs/l15_summary.txt
echo "=== L15 run end $(date '+%F %T')"
