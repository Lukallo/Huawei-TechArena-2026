#!/usr/bin/env bash
# loop-wasabi box job 2 (W3 / Q17 steps 1-2): the Q11 exposure family vs its control at VAL_DAY=6.
# From data/{train,eval,meta}.npz only (no pool needed). Run from anywhere; paths are repo-relative.
#   nohup bash box/wasabi_job2.sh > box_out/wasabi_job2.out 2>&1 &
# Env: PY (default .venv/bin/python), NT threads per process (default 16).
# Steps (logs + PEAK lines in box_out/wasabi_job2/):
#   1. days 1-6, in parallel: warm fine-tune + sphere fit (skips days job 1 already built)            [driver1]
#   2. tsn24 VAL_DAY=6 cache -> data/spec/pt2d6tsn24_* (QUEUE_A A1's command: driver1's flags, VAL_DAY=6)
#   3. r5b_q11_family.py MODE=val VAL_DAY=6 CONTROL=1 -> data/pt2d6tsx24{e,c}_{pva_bag,Rva,yva}.npy and the line
#      "expo vs control bag: +x [lo, hi]" (day 4 reference: +0.00175). If job 1's day-4 control cache is present
#      (data/spec/wctl24_*), the same script also runs at VAL_DAY=4 on it in parallel, for a same-box day-4 reference.
set -u
cd "$(dirname "$0")/.." || exit 1
R="$PWD"; PY=${PY:-.venv/bin/python}; NT=${NT:-16}
O=box_out/wasabi_job2; mkdir -p "$O" data/spec "$O/run_d6/valpred_spec"  # pipeline saves valpred_{CACHE_PRE}*.npz in cwd
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1"
say() { echo "$(date '+%F %T') $*"; }
run() {
  local log=$1; shift; say "start $log"
  env "$@" > "$O/$log" 2>&1; local rc=$?
  say "end $log rc=$rc $(grep -h '^PEAK' "$O/$log" | tail -1)"; return $rc
}
day() {
  local d=$1 c=$((1737331200 + $1 * 86400))
  [ -f "data/ft_c${c}_k24_r0.4_c0.35_e8_w0.5s1t0.npz" ] || \
    run ft24_d$d.log WARM=1 WARM_W=0.5 K_SVD=24 $PY box/peak.py $PY build_ft.py $d || return 1
  [ -f "data/sphfit_c${c}_k24_prod.npy" ] || \
    run sph24_d$d.log VAL_DAY=$d K_SVD=24 N_THREADS=$NT $PY box/peak.py $PY sphere_fit.py \
      --lr 0.001 --dev random --patience 3 --epochs 40 --tag _prod || return 1
}
say "JOB2 start"
for f in data/train.npz data/eval.npz data/meta.npz; do [ -f "$f" ] || { say "missing $f"; exit 1; }; done

# 1. ft + sphere fits, days 1-6
pids=(); for d in 1 2 3 4 5 6; do day $d & pids+=($!); done
for p in "${pids[@]}"; do wait $p || { say "JOB2 stopped: ft/sphfit"; exit 1; }; done

# 2. the day-6 cache (training cutoffs days 1-5)
[ -f data/spec/pt2d6tsn24_Xva.npy ] || run val_d6tsn24.log $PROD N_THREADS=$NT K_SVD=24 VAL_DAY=6 CACHE_X=1 \
  CACHE_PRE=spec/pt2d6tsn24_ DATA_DIR="$R/data" $PY box/peak.py -C "$O/run_d6" $PY "$R/pipeline.py" val \
  || { say "JOB2 stopped: day-6 cache"; exit 1; }
grep -h "train matrix\|VAL LightGBM" "$O/val_d6tsn24.log"

# 3. Q11 exposure family vs control at day 6 (and day 4 on job 1's control cache, if present)
p4=
if [ -f data/spec/wctl24_Xva.npy ] && [ ! -f data/pt2wd4tsx24c_pva_bag.npy ]; then
  run q11_d4.log MODE=val VAL_DAY=4 VAL_DIR=data/spec VAL_PRE=wctl24_ TAG=wd4tsx24 CONTROL=1 N_THREADS=$NT \
    $PY box/peak.py $PY r5b_q11_family.py & p4=$!
fi
[ -f data/pt2d6tsx24c_pva_bag.npy ] || run q11_d6.log MODE=val VAL_DAY=6 VAL_DIR=data/spec VAL_PRE=pt2d6tsn24_ \
  TAG=d6tsx24 CONTROL=1 N_THREADS=$NT $PY box/peak.py $PY r5b_q11_family.py || { say "JOB2 stopped: q11 day 6"; exit 1; }
[ -n "$p4" ] && { wait $p4 || say "q11 day 4 reference failed (day-6 result stands)"; }
for f in q11_d6.log q11_d4.log; do [ -f "$O/$f" ] && { echo "== $f"; grep -h "VAL expo\|VAL control\|expo vs control" "$O/$f"; }; done
echo "day-4 reference from Adarsh's run (docs/R5_LOOP): expo vs control +0.00175"
mkdir -p "$O/bags"; cp data/pt2d6tsx24{e,c}_{pva_bag,Rva,yva}.npy "$O/bags/"
say "JOB2 done: upload $O/*.log and $O/bags/pt2d6tsx24{e,c}_{pva_bag,Rva,yva}.npy (day-6 val rows; W4/Q24 input)"
