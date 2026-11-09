#!/usr/bin/env bash
# R178 (wolf 17:18): box5 also runs the 8 C4 bootstrap refits, wolf_bootV.py (read), VSTART wolfin_sphfit_c1737676800_k24_lw (4ebaa05b), NT 4.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; I=../box5_dl/r178; O=box/work/r178
md5sum $I/wolfin_sphfit_c1737676800_k24_lw.npy | grep -q ^4ebaa05b || { echo "VSTART md5 != 4ebaa05b"; exit 1; }
for b in 0 1 2 3 4 5 6 7; do CUTDAY=4 BSEED=$b VSTART=$I/wolfin_sphfit_c1737676800_k24_lw.npy OUT=$O/wolf_bootV_c4_b$b.npz TRAIN=data/train.npz NT=4 python -u box/wolf_bootV.py > box/logs/r178/c4_b$b.log 2>&1 & done
wait; ls $O/wolf_bootV_c4_b*.npz | wc -l; echo "R178 c4 refits done $(date -u +%T)"
