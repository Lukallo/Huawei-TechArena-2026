#!/usr/bin/env bash
# Standalone final-mode submissions for the "slow starter" models (docs/PROBE_TRANSFORMER.md section 21): trained on
# all 7 train days, so their board scores show whether they catch up with LightGBM given the full data.
set -eu
cd "$(dirname "$0")"
PY="${PY:-$HOME/.venvs/techarena/Scripts/python.exe}"
mkdir -p data/cn_logs
K_SVD=14 "$PY" build_ft.py 7                                                    # fine-tuned vectors at the final cutoff
FINAL=1 DIM=14 K=1 INIT=ft PRIOR=10 LR=1e-3 TAG=final_ft "$PY" choicenet.py data > data/cn_logs/final_ft.txt 2>&1
"$PY" make_sub.py data/cn_ev_final_ft.npz submission_choicenet_ft.csv
FINAL=1 DIM=16 K=2 INIT=svd WD=0.05 DROP=0.4 TAG=final_svd16 "$PY" choicenet.py data > data/cn_logs/final_svd16.txt 2>&1
"$PY" make_sub.py data/cn_ev_final_svd16.npz submission_choicenet_free16.csv
FINAL=1 "$PY" freshmf.py > data/twin_logs/freshmf_final.txt 2>&1
"$PY" make_sub.py data/fm_ev.npz submission_freshmf.csv
