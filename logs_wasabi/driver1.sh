#!/usr/bin/env bash
# loop-wasabi A0 (BLENDER): rebuild the tsf K24 VAL_DAY=4 cache (data/spec/pt2tsn24_*) and the tsfx24g exposure bag.
# Chain as Adarsh built it: build_ft.py (WARM=1 WARM_W=0.5 -> data/ft_c*_k24_r0.4_c0.35_e8_w0.5s1t0.npz)
#   -> sphere_fit.py --tag _prod (run_final_families.sh flags) -> pipeline.py val, PROD without BAG (run_mnl_tsf.sh
#   "tsn" form) with CACHE_PRE=spec/pt2tsn24_ (night_driver3 form) -> r6_q28_family.py ARMS=g MODE=val -> verify.
# Days 1-4 first (all A0 needs), days 5-7 after the verification (for finals and the A1 day-6 cache).
# Every step goes through the RAM gate; logs_wasabi/peakrun.py prints each step's peak working set into its log.
cd /c/Users/shaur/Documents/Huawei_hackathon/wasabi || exit 1
export PY=/c/Python314/python.exe
. tools/loop/wasabi_ramgate.sh
R="$PWD"; PK="logs_wasabi/peakrun.py"
mkdir -p data/spec logs_wasabi/run_v_tsn_k24
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1 N_THREADS=8"
step() {  # day: warm fine-tune then the sphere fit at cutoff day $1
  local d=$1 c=$((1737331200 + $1 * 86400))
  [ -f "data/ft_c${c}_k24_r0.4_c0.35_e8_w0.5s1t0.npz" ] || \
    run wasabi_ft24_d$d logs_wasabi/ft24_d$d.log 3.5 WARM=1 WARM_W=0.5 K_SVD=24 $PY $PK $PY build_ft.py $d || return 1
  [ -f "data/sphfit_c${c}_k24_prod.npy" ] || \
    run wasabi_sph24_d$d logs_wasabi/sph24_d$d.log 3.5 VAL_DAY=$d K_SVD=24 N_THREADS=4 $PY $PK $PY sphere_fit.py \
      --lr 0.001 --dev random --patience 3 --epochs 40 --tag _prod || return 1
  echo "$(date +%T) day $d: $(grep -h 'best dev' logs_wasabi/sph24_d$d.log | tail -1)"
}
echo "$(date +%T) DRIVER1 start"
for d in 1 2 3 4; do step $d || { echo "$(date +%T) DRIVER1 stopped at day $d"; exit 1; }; done
HEADROOM=1.0
[ -f data/spec/pt2tsn24_Xva.npy ] || \
  run wasabi_tsn24_val logs_wasabi/val_tsn24.log 6.6 $PROD K_SVD=24 VAL_DAY=4 CACHE_X=1 CACHE_PRE=spec/pt2tsn24_ \
    DATA_DIR="$R/data" $PY $PK -C logs_wasabi/run_v_tsn_k24 $PY "$R/pipeline.py" val || { echo "$(date +%T) DRIVER1 stopped: cache"; exit 1; }
HEADROOM=1.5
echo "$(date +%T) cache: $(grep -h 'VAL LightGBM\|train matrix' logs_wasabi/val_tsn24.log | tr '\n' ' ')"
[ -f data/pt2tsx24g_pva_bag.npy ] || \
  run wasabi_q28g_val logs_wasabi/q28g_val.log 3.5 MODE=val ARMS=g $PY $PK $PY r6_q28_family.py || { echo "$(date +%T) DRIVER1 stopped: q28"; exit 1; }
grep -h "VAL \[g\]\|HELD-OUT" logs_wasabi/q28g_val.log
$PY logs_wasabi/a0_verify.py > logs_wasabi/a0_verify.log 2>&1; cat logs_wasabi/a0_verify.log
$PY tools/loop/wasabi_gate.py tsfx24g_local:data/pt2tsx24g_pva_bag.npy:data/pt2tsx24g_Rva.npy > logs_wasabi/a0_gate.log 2>&1
tail -8 logs_wasabi/a0_gate.log
echo "$(date +%T) A0 build + verification done; now ft/sphfit days 5-7"
for d in 5 6 7; do step $d || { echo "$(date +%T) day $d failed"; break; }; done
echo "$(date +%T) DRIVER1 finished"
