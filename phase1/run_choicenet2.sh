#!/usr/bin/env bash
# Second ChoiceNet round: causal tokens, warm start from the pipeline's fine-tuned vectors with a prior, and a
# better-regularised free run. Logs in data/cn_logs/.
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/.venvs/techarena/Scripts/python.exe}"
mkdir -p data/cn_logs
run () { tag=$1; shift; env "$@" TAG=$tag "$PY" choicenet.py data 2>&1 | grep -v Warning > data/cn_logs/$tag.txt; grep -E "best epoch|alone|gain" data/cn_logs/$tag.txt | sed "s/^/$tag: /"; }
run ft_p10_k1  DIM=14 K=1 INIT=ft PRIOR=10 LR=1e-3
run ft_p3_k2   DIM=14 K=2 INIT=ft PRIOR=3 LR=1e-3
run svd16_reg  DIM=16 K=2 INIT=svd WD=0.05 DROP=0.4
