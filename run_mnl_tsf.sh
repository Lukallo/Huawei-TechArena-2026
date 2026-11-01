#!/usr/bin/env bash
# 28 Oct: MNL SlateNets on the tsf feature caches (WARM + TARGETS=all + SPHFIT). Luka's MNL on SPHFIT features (mnlsf,
# val 0.81279) beat his GBDT on the same features and took 17/48 of the team greedy; we have no tsf nets yet.
# Per K: VAL_DAY=4 cache (prefix pt2tsn{K}_, no bag) + 2 MNL seeds, then the final cache + 2 MNL seeds. One heavy job
# at a time; outputs are picked up by team_greedy.py / super_v2.py (pt2*_*_va_seed* <-> *_ev_seed*).
set -u; cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1 N_THREADS=8"
cp -p data/final_Rev.npy data/final_Rev_backup.npy
for k in "$@"; do
  tag=mnl_tsf_k$k; pre=pt2tsn${k}_
  echo "=== $tag $(date +%H:%M)"
  mkdir -p "logs_pt2/run_v_tsn_k$k" "logs_pt2/run_f_tsn_k$k"
  [ -f "data/${pre}Xtr.npy" ] || { [ -f "data/${pre}${tag}_va_seed0.npy" ] && [ -f "data/${pre}${tag}_va_seed1.npy" ]; } || \
    ( cd "logs_pt2/run_v_tsn_k$k" && env $PROD K_SVD=$k VAL_DAY=4 CACHE_X=1 CACHE_PRE=$pre DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/val_tsn_k$k.log" 2>&1
  for s in 0 1; do
    [ -f "data/${pre}${tag}_va_seed$s.npy" ] || LOSS=mnl SEED=$s TAG=$tag CACHE_PRE=$pre DATA_DIR="$R/data" "$PY" slatenet.py val > "logs_pt2/nn_val_${tag}_s$s.log" 2>&1
  done
  rm -f "data/${pre}Xtr.npy"
  if [ ! -f "data/${tag}_ev_seed0.npy" ] || [ ! -f "data/${tag}_ev_seed1.npy" ]; then
    ( cd "logs_pt2/run_f_tsn_k$k" && env $PROD K_SVD=$k CACHE_X=1 CACHE_ONLY=1 DATA_DIR="$R/data" "$PY" "$R/pipeline.py" final ) > "logs_pt2/cache_tsn_k$k.log" 2>&1
    cmp -s data/final_Rev.npy data/final_Rev_backup.npy && echo "  final_Rev unchanged" || echo "  WARNING: final_Rev changed"
    for s in 0 1; do
      [ -f "data/${tag}_ev_seed$s.npy" ] || LOSS=mnl SEED=$s TAG=$tag DATA_DIR="$R/data" "$PY" slatenet.py final > "logs_pt2/nn_final_${tag}_s$s.log" 2>&1
    done
  fi
  echo "  done $tag $(date +%H:%M): val $(grep -h -i 'val auc\|AUC' logs_pt2/nn_val_${tag}_s0.log | tail -1)"
done
"$PY" team_greedy.py > logs_pt2/team_greedy_tsn.log 2>&1
echo "MNL_TSF_DONE $(date +%H:%M)"
