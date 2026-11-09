#!/usr/bin/env bash
# Diverse-but-strong families: the pipeline with whole components switched off, VAL_DAY=4, each with its own cache
# prefix (docs/PROBE_TRANSFORMER.md section 22). Predictions land in data/<prefix>pva_lgb.npy.
set -u
cd "$(dirname "$0")"; REPO="$(pwd)"
PY="${PY:-$HOME/.venvs/techarena/Scripts/python.exe}"
run () { pre=$1; shift; mkdir -p data/run_$pre; ( cd data/run_$pre && env "$@" K_SVD=14 VAL_DAY=4 CACHE_X=1 CACHE_PRE=$pre DATA_DIR="$REPO/data" "$PY" "$REPO/pipeline.py" val ) > data/twin_logs/val_$pre.txt 2>&1; rm -f data/${pre}Xtr.npy; echo "$pre: $(grep -o 'VAL LightGBM AUC: [0-9.]*' data/twin_logs/val_$pre.txt)"; }
run c2_ MF=1 FT=1 EV=1 RATES=1 NOCAL=1
run c3_ PSKIP=1 UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1
