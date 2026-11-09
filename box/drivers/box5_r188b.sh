#!/usr/bin/env bash
# R188b (wolf 18:44 pre-reg): BL FIXED 5; ev (START = shipped w6b_joint_c7 c5c36a39) and d6 (MODE=rows CUTDAY=6 ROWS=box5_d6_rows,
# START = shipped c4 joint 660be726, refit on events < C6, as wolf_w6b_d6's lineage) for RC 1 / 0, 2 IS seeds; va already built at BL 5.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; J4=../box5_dl/r188/w6b_joint_c4.npz; J7=../box5_dl/r188/w6b_joint_c7.npz; L=box/logs/r188
md5sum $J7 | grep -q ^c5c36a39 || { echo "c7 joint md5"; exit 1; }
for rc in 1 0; do
  ( for s in 0 1; do MODE=ev RC=$rc BL=5 SA=0.5 SEED=$s START=$J7 JOINT=$J7 JSFX=_j SFX=_s$s OUTER=4 NT=8 OUTD=box/work/w6rc python -u box/box5_w6b_rc.py > $L/ev_rc${rc}_s$s.log 2>&1; done ) &
  ( for s in 0 1; do MODE=rows CUTDAY=6 ROWS=box/work/box5_r152/box5_d6_rows.npy RC=$rc BL=5 SA=0.5 SEED=$s START=$J4 JOINT=$J4 JSFX=_j SFX=_s$s OUTER=4 NT=8 OUTD=box/work/w6rc python -u box/box5_w6b_rc.py > $L/d6_rc${rc}_s$s.log 2>&1; done ) &
done; wait; echo "R188b ev+d6 done $(date -u +%T)"
