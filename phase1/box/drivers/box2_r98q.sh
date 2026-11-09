#!/usr/bin/env bash
# box2: f24's own between/within split + diagnostic (D), after the R101 gates (R97 dropped: box1 closed it as an offset, 22:31).
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in
until grep -q "^SHARE" box/logs/box2_r101gate_tau96.log 2>/dev/null; do sleep 20; done
F24=1 OMP_NUM_THREADS=1 .venv/bin/python -u box/box2_offsets2.py box/work/box2_kept_combo14b.json $C/fm_f24_va.npy 2>&1 | grep -v "^pool" > box/logs/box2_f24split.log
echo done > box/logs/box2_r98.done
