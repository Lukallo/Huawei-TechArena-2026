#!/usr/bin/env bash
# One-time setup on the box (Linux). Run from anywhere inside the repo: bash box/setup.sh
# Needs: the repo cloned with git's credential store on (token saved), python3 >= 3.10 with venv. Idempotent: safe to re-run.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"


[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt pandas
python -c "import torch" 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cpu

if [ ! -f data/train.npz ]; then
  python box/ghrel.py download data-npz-2026-11-01 techarena_data_npz.zip
  python -m zipfile -e techarena_data_npz.zip . && rm -f techarena_data_npz.zip
fi

if [ ! -f adx/pool_rg/pool_r6_rg.npz ]; then
  git fetch -q origin main
  mkdir -p adx/pool_rg
  git show origin/main:agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip > adx/pool_rg/pool.zip
  python -m zipfile -e adx/pool_rg/pool.zip adx/pool_rg && rm adx/pool_rg/pool.zip
fi

python box/gate.py show          # must print val 0.81747
echo "cores $(nproc), RAM $(free -g | awk '/Mem/{print $2}') GB, disk free $(df -h . | awk 'NR==2{print $4}')"
echo SETUP_OK
