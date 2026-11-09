#!/usr/bin/env bash
# R178 (wolf 16:58 prereg): box5's 17 bootstrap joint-b14 refits with wolf's box/wolf_bootV.py (loop-wolf@39415c5, code read: events e_ts < CUT,
# warm-ups h_ts < T0, user-bootstrap multiplicity BSEED; numpy / torch). C7: BSEED 0-7 from wolfin_sphfit_c7_k24_lw (c41b7163);
# C6: BSEED -1 (full-data reference) + 0-7 from wolfin_joint_b14_c4 (f7506170). NT 4 each.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; I=../box5_dl/r178; O=box/work/r178; mkdir -p $O box/logs/r178
for b in 0 1 2 3 4 5 6 7; do CUTDAY=7 BSEED=$b VSTART=$I/wolfin_sphfit_c1737936000_k24_lw.npy OUT=$O/wolf_bootV_c7_b$b.npz TRAIN=data/train.npz NT=4 python -u box/wolf_bootV.py > box/logs/r178/c7_b$b.log 2>&1 & done
for b in -1 0 1 2 3 4 5 6 7; do CUTDAY=6 BSEED=$b VSTART=$I/wolfin_joint_b14_c4.npz OUT=$O/wolf_bootV_c6_b$b.npz TRAIN=data/train.npz NT=4 python -u box/wolf_bootV.py > box/logs/r178/c6_b$b.log 2>&1 & done
wait; ls $O/*.npz | wc -l; echo "R178 box5 refits done $(date -u +%T)"
