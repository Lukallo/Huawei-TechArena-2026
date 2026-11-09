#!/usr/bin/env bash
# ChoiceNet runs on the VAL_DAY=4 split (docs/NEURAL_CHOICE_LIT.md section 5). Logs in data/cn_logs/.
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/.venvs/techarena/Scripts/python.exe}"
mkdir -p data/cn_logs
run () { tag=$1; shift; env "$@" TAG=$tag "$PY" choicenet.py data 2>&1 | grep -v Warning > data/cn_logs/$tag.txt; grep -E "best epoch|alone|gain" data/cn_logs/$tag.txt | sed "s/^/$tag: /"; }
run rfree_svd  DIM=32 K=2 INIT=svd
run rfree_rand DIM=32 K=2 INIT=rand LR=5e-3
run r8_svd     DIM=8 K=1 UNIT=1 BIAS=0 MLP=0 SLATE=0 INIT=svd LR=5e-3
