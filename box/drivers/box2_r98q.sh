#!/usr/bin/env bash
# box2 combo15 offset queue (after the R101 SWAP/BOTH gates): R97 D24 / D6 (row-binary: ADD / DEMEAN / SPLIT), then the f24 self-split.
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in
until grep -q "^SHARE" box/logs/box2_r101gate_tau96.log 2>/dev/null; do sleep 20; done
for n in box1_r97D24 box1_r97D6; do OMP_NUM_THREADS=1 .venv/bin/python -u box/box2_offsets2.py box/work/box2_kept_combo14b.json $C/${n}_pz_va.npy 2>&1 | grep -v "^pool" > box/logs/box2_r98_$n.log; done
F24=1 OMP_NUM_THREADS=1 .venv/bin/python -u box/box2_offsets2.py box/work/box2_kept_combo14b.json $C/fm_f24_va.npy 2>&1 | grep -v "^pool" > box/logs/box2_f24split.log
echo done > box/logs/box2_r98.done
