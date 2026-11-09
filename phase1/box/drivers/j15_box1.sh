#!/usr/bin/env bash
# box1 J15: venv (py3.12) for YASASHWI70/techarena_ctr@40a4cab (cloned + audited + 2 env patches in box/ext/yasashwi and
# box/ext/yasashwi_v4), then box6's driver for v4 (val split) and final in parallel. NOT YET RUN: needs Luka's OK.
#   nohup bash box/drivers/j15_box1.sh > box/logs/j15_box1.log 2>&1 &
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026
V=box/ext/venv_yas
if [ ! -x $V/bin/python ]; then
  python3.12 -m venv $V && $V/bin/pip install -q --upgrade pip && $V/bin/pip install -q "numpy>=2.0" "pandas>=2.0" "scipy>=1.10" "xgboost>=2.0" "lightgbm>=4.0" \
    && $V/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu || { echo VENV_FAIL; exit 1; }
fi
$V/bin/python -c "import numpy, xgboost, lightgbm, torch; print('venv ok', numpy.__version__, xgboost.__version__, lightgbm.__version__, torch.__version__)"
THREADS=24 bash box/drivers/box6_j15.sh v4 > box/logs/j15_v4.log 2>&1 &
THREADS=24 bash box/drivers/box6_j15.sh final > box/logs/j15_final.log 2>&1 &
wait; ls box/logs/box6_j15_*.{done,failed} 2>/dev/null
# then: .venv/bin/python box/ext2fam.py yasashwi <v4 preds> <final preds>  and  box/gate.py gate (see QUEUE J15 steps 4-5)
