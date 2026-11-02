#!/usr/bin/env bash
# loop-magpie L9 ("L1x" column pack) on the box's K24 production caches, through the upgraded L15 head (mg_head.py).
# (a) each lineage's columns ALONE through the head: arms l9_l2 l9_l3 l9_l8 l9_l12 l9_l14 (+ l9_l7 when L7 is on);
#     L1 alone is JOB-magpie-15's l15_l1;
# (b) the PACK: every lineage's columns (prefixed l1_ l2_ l3_ l7_ l8_ l12_ l14_) joined on the same cache rows, exact
#     duplicate columns dropped (mg_l9_adapters.py pack), one head (LightGBM bag NR=1200 + 11-way MNL): arm l9_pack.
# Run AFTER JOB-magpie-15 has shown the upgraded head works (its smoke + l15_l1 gate line).
#
# Run from a job worktree = claude-dev@<CLAUDE_DEV_COMMIT> with these loop-magpie files copied in: mg_head.py,
# mg_l9_adapters.py, mg_l9_driver.sh, mg_l1_sals.py, mg_l2_mnl_box.py, mg_l3_clickals.py, mg_l7_bpmf.py, mg_l8_pairfac.py,
# mg_l12_hpf.py, mg_l14_sph.py, mg_l11_family.py (its EXPO_ONLY path only). BOX = the box's main repo root (.venv,
# data/{train,eval,meta}.npz, adx/pool_rg/, box/gate.py, box/kept.json, the K24 caches). Caches are only READ.
#   BOX=/path/to/box bash mg_l9_driver.sh dry     # inputs, compiles, cache status (seconds)
#   BOX=/path/to/box bash mg_l9_driver.sh smoke   # every adapter: val days 1-4 SMOKE + LEAKTEST (+ final days 6-7 if that
#                                                 # cache exists), the L7 lite path, cachecheck, pack merge, head SMOKE
#                                                 # for l9_pack and l9_l3
#   BOX=/path/to/box nohup bash mg_l9_driver.sh run > box/logs/l9_driver.out 2>&1 &   # resumable (done markers)
# Env:
#   L7 (auto|0|1, default auto): auto = on iff L7_CACHE_DIR is set (the L7 lineage job's data/mg_l7_cache: P-bar / Q-bar
#      reused, lite columns); L7=1 without L7_CACHE_DIR runs a 400-sweep chain per cutoff here (hours); L7=0 = off.
#   L12_CACHE_DIR: the L12 lineage job's data/mg_l12_cache (fits reused when the K24 config file exists, else refit).
#   L1_CD: existing L1 column files from JOB-magpie-15 (<job_l15>/data_l15/l1); used per mode when all days exist
#      (same cache => same rows; the pack asserts it), else L1 is computed here.
#   EXPO_DIR: reuse an exposure cache (e.g. <job_l15>/box/work/l15), else as L15 (box/work/k24 or built into box/work/l9).
#   ARMS (default: l9_<lin> per alone lineage + l9_pack), FINAL_ARMS (default l9_pack), FINAL (pass|all), ARM_P (2),
#   NT (head threads, 16), CP (col processes per leg, 8; val and final legs run at once), COL_NT (threads per col
#   process, 4), HEAD_ENV (every head), PACK_HEAD_ENV (pack head only, default "NR=1200"), L1CFG L2CFG L3CFG L7CFG L8CFG
#   L12CFG L14CFG (lineage configs, defaults below = each lineage job's first / default arm).
# Outputs per arm N: box/work/l9/N{x,m,xm}_va.npy + N_Rva.npy, box/work/l9/l1/N{x,m,xm}_ev.npy + N_Rev.npy,
#   N_GATED_{xm,x}, box/logs/l9_summary.txt; column files data_l9/<lin>/ and data_l9/pack/.
set -euo pipefail
cd "$(dirname "$0")"; ROOT=$(pwd -P)
MODE=${1:-dry}; BOX=${BOX:?set BOX to the box repo root}; BOX=$(cd "$BOX" && pwd -P)
L7=${L7:-auto}; L7_CACHE_DIR=${L7_CACHE_DIR:-}; L12_CACHE_DIR=${L12_CACHE_DIR:-}; L1_CD=${L1_CD:-}
if [ "$L7" = auto ]; then [ -n "$L7_CACHE_DIR" ] && L7=1 || L7=0; fi
ALONE="l2 l3 l8 l12 l14"; PACK_LINS="l1 l2 l3 l8 l12 l14"
if [ "$L7" = 1 ]; then ALONE="$ALONE l7"; PACK_LINS="$PACK_LINS l7"; fi
ARMS=${ARMS:-"$(for l in $ALONE; do printf 'l9_%s ' $l; done)l9_pack"}; FINAL_ARMS=${FINAL_ARMS:-"l9_pack"}
FINAL=${FINAL:-pass}; ARM_P=${ARM_P:-2}; NT=${NT:-16}; CP=${CP:-8}; COL_NT=${COL_NT:-4}
HEAD_ENV=${HEAD_ENV:-}; PACK_HEAD_ENV=${PACK_HEAD_ENV:-"NR=1200"}
L1CFG=${L1CFG:-"K=16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0"}
L2CFG=${L2CFG:-"K=16 A=0.3 LAM=3 WS=0.1 SW=20 INIT=svd COLS=l2"}            # EP: module default (7; SMOKE 1)
L3CFG=${L3CFG:-"K=32 ALPHA=20 LAM=1 BM25=1 SW=15 INIT=rand"}
L7CFG=${L7CFG:-"K=16 SIG2=0.25 A=0.3 WS=0.1 LAM=3 INIT=svd"}                 # SWEEPS/BURN/THIN/ALS_SW: module defaults
L8CFG=${L8CFG:-"K=16 LAM=3 WH=0.5 NOCLK=0 INIT=l1 SW=25"}                    #   (400/100/2/20 = JOB-magpie-L7 k16f TAG)
L12CFG=${L12CFG:-"K=24 HA=0.3 HC=0.3"}                                       # ITERS: module default (60 = JOB-magpie-L12 k24)
L14CFG=${L14CFG:-"INIT=svd K=16 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 WS=0.1 LAM=3 SW=20"}   # = JOB-magpie-L14 a0
PY=$ROOT/.venv/bin/python; W=box/work/l9; CDR=data_l9
export POOL=$BOX/adx/pool_rg/pool_r6_rg.npz MG_ADAPTERS=mg_l9_adapters
export FINAL ROOT BOX PY W CDR NT COL_NT HEAD_ENV PACK_HEAD_ENV L7 L7_CACHE_DIR L12_CACHE_DIR L1_CD PACK_LINS
export L1CFG L2CFG L3CFG L7CFG L8CFG L12CFG L14CFG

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

lin_cfg() { case $1 in l1) echo "$L1CFG";; l2) echo "$L2CFG";; l3) echo "$L3CFG";; l7) echo "$L7CFG";; l8) echo "$L8CFG";;
            l12) echo "$L12CFG";; l14) echo "$L14CFG";; *) echo "unknown lineage $1" >&2; return 1;; esac; }
ndays() { [ "$1" = val ] && echo 4 || echo 7; }
l1dir() {   # l1dir MODE [BASE]: L1_CD if every day of MODE exists there, else BASE/l1 (computed here)
  local b=${2:-$CDR}
  if [ -n "$L1_CD" ]; then
    local ok=1; for d in $(seq 1 $(ndays $1)); do [ -f "$L1_CD/mg_head_l1_$1_c$d.npz" ] || ok=0; done
    [ $ok = 1 ] && { echo "$L1_CD"; return 0; }
  fi
  echo "$b/l1"
}
lindir() { [ "$1" = l1 ] && l1dir $2 ${3:-$CDR} || echo "${3:-$CDR}/$1"; }   # lindir LIN MODE [BASE]
arm_lin() { case $1 in l9_pack) echo pack;; l9_*) echo ${1#l9_};; *) echo "unknown arm $1" >&2; return 1;; esac; }
export -f lin_cfg ndays l1dir lindir arm_lin

check() {
  local bad=0
  for f in data/train.npz data/eval.npz "$PY" r5b_expo.py mg_head.py mg_l9_adapters.py mg_l1_sals.py mg_l2_mnl_box.py \
           mg_l3_clickals.py mg_l7_bpmf.py mg_l8_pairfac.py mg_l12_hpf.py mg_l14_sph.py mg_l11_family.py \
           "$POOL" "$BOX/box/gate.py" "$BOX/box/kept.json"; do
    [ -e "$f" ] || { echo "MISSING $f"; bad=1; }
  done
  grep -q MG_ADAPTERS mg_head.py || { echo "mg_head.py lacks the MG_ADAPTERS hook (copy it from the same loop-magpie commit)"; bad=1; }
  grep -q '"lib"' mg_l2_mnl_box.py || { echo "lineage scripts lack MODE=lib (copy them from the same loop-magpie commit)"; bad=1; }
  command -v flock >/dev/null || { echo "MISSING flock"; bad=1; }
  [ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time"; bad=1; }
  "$PY" -m py_compile mg_head.py mg_l9_adapters.py mg_l1_sals.py mg_l2_mnl_box.py mg_l3_clickals.py mg_l7_bpmf.py \
      mg_l8_pairfac.py mg_l12_hpf.py mg_l14_sph.py mg_l11_family.py || bad=1
  "$PY" -c "import numpy, scipy, sklearn, lightgbm, pandas, torch" || { echo "venv lacks a package (torch: L2 + MNL head)"; bad=1; }
  for a in $ARMS $FINAL_ARMS; do arm_lin $a >/dev/null || bad=1; done
  [ "$L7" = 1 ] && [ -z "$L7_CACHE_DIR" ] && echo "WARNING: L7=1 without L7_CACHE_DIR: a 400-sweep Gibbs chain per cutoff runs here (hours)"
  v=$(find_val || true); f=$(find_fin || true)
  echo "val cache: ${v:-NOT READY}; final cache: ${f:-NOT READY}"
  echo "worktree HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?'), arms [$ARMS], finals [$FINAL_ARMS] (FINAL=$FINAL)"
  echo "pack [$PACK_LINS], L7=$L7 L7_CACHE_DIR=[${L7_CACHE_DIR}] L12_CACHE_DIR=[${L12_CACHE_DIR}] L1_CD=[${L1_CD}] EXPO_DIR=[${EXPO_DIR:-}]"
  echo "disk free $(df -h . | awk 'NR==2{print $4}')"
  [ $bad = 0 ] && echo DRY_OK || { echo DRY_FAILED; exit 1; }
}

# one lineage column file: cols LIN MODE DAY CACHE PRE OUTDIR [extra env]
cols() {
  local l=$1 m=$2 d=$3 c=$4 p=$5 o=$6; shift 6
  [ -f $o/mg_head_${l}_${m}_c$d.npz ] && return 0
  mkdir -p $o
  local lg=box/logs/l9_cols_$(echo $o | tr / _)_${m}_d$d.log
  env $(lin_cfg $l) "$@" STEP=cols LIN=$l HMODE=$m DAY=$d CACHE=$c PRE=$p CD=$o NT=$COL_NT OMP_NUM_THREADS=$COL_NT \
      OPENBLAS_NUM_THREADS=$COL_NT MKL_NUM_THREADS=$COL_NT /usr/bin/time -v "$PY" -u mg_head.py > $lg 2>&1 &&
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
pack() {        # pack MODE BASE [SMOKE]: merge the PACK_LINS column files of MODE into BASE/pack
  local m=$1 b=$2 s=${3:-0} src=""
  [ -f $b/pack/mg_head_l9pack_${m}_c$(ndays $m).npz ] && [ "$s" = 0 ] && return 0
  for l in $PACK_LINS; do src="$src $l=$(lindir $l $m $b)"; done
  env PACK_MODE=$m PACK_SRC="$src" PACK_OUT=$b/pack PACK_NAME=l9pack SMOKE=$s /usr/bin/time -v "$PY" -u mg_l9_adapters.py pack \
      > box/logs/l9_pack_$(echo $b | tr / _)_$m.log 2>&1
}
export -f expo_path expo pack

need_lins() {   # need_lins ARMS...: lineages whose column files these arms need
  for a in "$@"; do l=$(arm_lin $a); if [ "$l" = pack ]; then echo $PACK_LINS; else echo $l; fi; done | tr ' ' '\n' | sort -u | tr '\n' ' '
}
export -f need_lins

if [ "$MODE" = dry ]; then check; exit 0; fi

if [ "$MODE" = smoke ]; then
  check
  read -r VD VP <<< "$(find_val)"; FD=$(find_fin || true)
  [ -n "${VD:-}" ] || { echo "SMOKE_FAILED: val cache not ready"; exit 1; }
  S=data_l9_smoke; mkdir -p $S/l7lite_cache_empty; SL="l1 l2 l3 l7 l8 l12 l14"
  # every adapter, val days 1-4 (+ final 6-7), SMOKE + LEAKTEST; l7 in chain mode (full frame) here ...
  { for l in $SL; do for d in 1 2 3 4; do echo "$l val $d $VD $VP"; done
                     [ -z "$FD" ] || for d in 6 7; do echo "$l final $d $FD final_"; done; done; } |
    xargs -P "$CP" -L 1 bash -c 'L7_CACHE_DIR= cols $0 $1 $2 $3 $4 '$S'/$0 SMOKE=1 LEAKTEST=1'
  # ... and the L7 lite path (src=cache; the cache lookup is bypassed under LEAKTEST, the chain runs at SMOKE size)
  L7_CACHE_DIR=$ROOT/$S/l7lite_cache_empty cols l7 val 4 "$VD" "$VP" $S/l7lite SMOKE=1 LEAKTEST=1
  [ -n "$FD" ] || echo "  (final cache not ready: final cols smoke skipped)"
  fail=0
  for l in $SL; do
    for d in 1 2 3 4; do [ -f $S/$l/mg_head_${l}_val_c$d.npz ] || { echo "SMOKE: $l val day $d missing"; fail=1; }; done
    [ -z "$FD" ] || for d in 6 7; do [ -f $S/$l/mg_head_${l}_final_c$d.npz ] || { echo "SMOKE: $l final day $d missing"; fail=1; }; done
  done
  [ -f $S/l7lite/mg_head_l7_val_c4.npz ] || { echo "SMOKE: l7 lite path missing"; fail=1; }
  grep -h -E "training block|LEAKTEST|columns,|saved|Maximum resident" box/logs/l9_cols_data_l9_smoke_*.log 2>/dev/null | head -120 || true
  nlog=$(ls box/logs/l9_cols_data_l9_smoke_*.log 2>/dev/null | wc -l)
  nok=$(grep -l LEAKTEST_OK box/logs/l9_cols_data_l9_smoke_*.log 2>/dev/null | wc -l || true)
  echo "LEAKTEST_OK in $nok of $nlog smoke col logs"
  [ "$nok" = "$nlog" ] || { echo "SMOKE: LEAKTEST missing / failed in: $(grep -L LEAKTEST_OK box/logs/l9_cols_data_l9_smoke_*.log | tr '\n' ' ')"; fail=1; }
  [ $fail = 0 ] || { echo SMOKE_FAILED; exit 1; }
  { env $L7CFG CC_LINS=l7 "$PY" -u mg_l9_adapters.py cachecheck && env $L12CFG CC_LINS=l12 "$PY" -u mg_l9_adapters.py cachecheck; } > box/logs/l9_cachecheck.log 2>&1 ||
    { tail -20 box/logs/l9_cachecheck.log; echo "SMOKE_FAILED: cachecheck (box/logs/l9_cachecheck.log)"; exit 1; }
  grep -E "^l(7|12) |arrays OK|unset" box/logs/l9_cachecheck.log || true
  PACK_LINS="$SL" L1_CD= pack val $S 1 || { echo "SMOKE_FAILED: pack (box/logs/l9_pack_${S}_val.log)"; exit 1; }
  grep -h -E "pass 1|dropping|saved|PACK_OK" box/logs/l9_pack_${S}_val.log
  expo val "$VD" "$VP" || { echo "SMOKE_FAILED: expo val ($W/expo_val.log)"; exit 1; }
  for a in pack:l9pack:$S/pack l3:l3:$S/l3; do
    IFS=: read -r tag lin cdir <<< "$a"
    env SMOKE=1 STEP=head LIN=$lin HMODE=val CACHE="$VD" PRE="$VP" CD=$cdir EXPO="$(expo_path val "$VD")" OUT=$W \
        NAME=l9_smoke_$tag NT=8 "$PY" -u mg_head.py > box/logs/l9_smoke_head_$tag.log 2>&1 ||
      { echo "SMOKE_FAILED (box/logs/l9_smoke_head_$tag.log)"; exit 1; }
    grep -E "train rows|lineage block|frame:|SANITY|MNL:|VAL |wrote" box/logs/l9_smoke_head_$tag.log
  done
  echo SMOKE_OK; exit 0
fi

[ "$MODE" = run ] || { echo "usage: mg_l9_driver.sh dry|smoke|run"; exit 2; }
check
echo "=== L9 run start $(date '+%F %T')"
VLINS=$(need_lins $ARMS); FLINS=$(need_lins $FINAL_ARMS); export VLINS FLINS
echo "  val lineages [$VLINS], final lineages [$FLINS]"

head_arm() {   # head_arm ARM MODE CACHE PRE
  local N=$1 m=$2 L=$W/${1}_$2.log l; l=$(arm_lin $1)
  if [ "$l" = pack ]; then set -- LIN=l9pack CD=$CDR/pack $PACK_HEAD_ENV; else set -- LIN=$l CD=$(lindir $l $m); fi
  env "$@" $HEAD_ENV STEP=head HMODE=$m CACHE="$CACHE_" PRE="$PRE_" EXPO="$(expo_path $m "$CACHE_")" OUT=$W NAME=$N \
      NT=$NT OMP_NUM_THREADS=$NT /usr/bin/time -v "$PY" -u mg_head.py > $L 2>&1
}
export -f head_arm
leg_cols() {   # leg_cols MODE CACHE PRE LINS...: column files for every lineage x day of MODE
  local m=$1 c=$2 p=$3; shift 3
  for l in "$@"; do
    o=$(lindir $l $m); [ "$l" = l1 ] && [ "$o" != "$CDR/l1" ] && { echo "  l1 $m: reusing $o" >&2; continue; }
    for d in $(seq 1 $(ndays $m)); do echo "$l $d $o"; done
  done | xargs -P "$CP" -L 1 bash -c "cols \$0 $m \$1 '$c' '$p' \$2"
  for l in "$@"; do o=$(lindir $l $m); for d in $(seq 1 $(ndays $m)); do
    [ -f $o/mg_head_${l}_${m}_c$d.npz ] || { echo "  $m cols $l day $d missing"; return 1; }; done; done
}
export -f leg_cols
val_part() {
  until [ -n "$(find_val || true)" ]; do sleep 300; done; sleep 180   # let the cache's last np.save finish
  read -r VD VP <<< "$(find_val)"; echo "  val cache $VD ($VP) $(date +%T)"
  leg_cols val "$VD" "$VP" $VLINS || { echo "val cols incomplete: stop val"; return 1; }
  case " $ARMS " in *" l9_pack "*) pack val $CDR || { echo "val pack failed (box/logs/l9_pack_${CDR}_val.log)"; return 1; };; esac
  expo val "$VD" "$VP" || { echo "expo val failed ($W/expo_val.log)"; return 1; }
  echo "  val cols + pack + expo OK ($(expo_path val "$VD")) $(date +%T)"
  varm() {
    N=$1
    if [ ! -f $W/${N}_VAL_DONE ]; then CACHE_=$2 PRE_=$3 head_arm $N val || { echo "  $N val FAILED ($W/${N}_val.log)"; return 0; }; fi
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
  leg_cols final "$FD" final_ $FLINS || { echo "final cols incomplete: stop final"; return 1; }
  case " $FINAL_ARMS " in *" l9_pack "*) pack final $CDR || { echo "final pack failed (box/logs/l9_pack_${CDR}_final.log)"; return 1; };; esac
  expo final "$FD" final_ || { echo "expo final failed ($W/expo_final.log)"; return 1; }
  echo "  final cols + pack + expo OK ($(expo_path final "$FD")) $(date +%T)"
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
    [ -f $W/${N}_FINAL_DONE ] || CACHE_=$2 PRE_=final_ head_arm $N final || { echo "  $N final FAILED ($W/${N}_final.log)"; return 0; }
    echo "  $N final: $(grep -h wrote $W/${N}_final.log | tail -1)"
  }
  export -f farm
  for a in $FINAL_ARMS; do echo $a; done | xargs -P "$ARM_P" -I{} bash -c "farm {} '$FD'"
fi

{
  echo "L9 summary $(date '+%F %T'), worktree $(git rev-parse --short HEAD 2>/dev/null), arms [$ARMS], pack [$PACK_LINS], L7=$L7"
  echo "  configs: l1 [$L1CFG] l2 [$L2CFG] l3 [$L3CFG] l7 [$L7CFG] l8 [$L8CFG] l12 [$L12CFG] l14 [$L14CFG]; head env [$HEAD_ENV] pack [$PACK_HEAD_ENV]"
  grep -h -E "reused|not found" box/logs/l9_cols_data_l9_l*_val_d*.log 2>/dev/null | sort | uniq -c | head -20 || true
  grep -h -E "dropping|PACK_OK" box/logs/l9_pack_data_l9_val.log box/logs/l9_pack_data_l9_final.log 2>/dev/null || true
  for N in $ARMS; do
    echo "--- $N"
    grep -h -E "train rows|lineage block|frame:|LightGBM seed 0|SANITY|VAL |POOL |Spearman GBDT|Maximum resident" $W/${N}_val.log 2>/dev/null || echo "  no val log"
    for k in xm x; do echo "  gate ${N}$k:"; cat $W/${N}_GATED_$k 2>/dev/null || echo "  no gate output"; done
    ls -l $W/${N}xm_va.npy $W/${N}_Rva.npy $W/l1/${N}xm_ev.npy $W/${N}_Rev.npy 2>/dev/null || true
  done
} | tee box/logs/l9_summary.txt
echo "=== L9 run end $(date '+%F %T')"
