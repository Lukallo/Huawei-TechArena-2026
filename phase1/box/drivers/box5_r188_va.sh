#!/usr/bin/env bash
# R188 val leg (pre-registered): RC in {1, 0} x BL in {5, 6.5, 8}, START = shipped w6b_joint_c4 (660be726), OUTER 4, SA 0.5, seeds 0 then 1 (seed 1 reuses the fit).
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; J=../box5_dl/r188/w6b_joint_c4.npz; L=box/logs/r188
md5sum $J | grep -q ^660be726 || { echo "start joint md5"; exit 1; }
run() { rc=$1; bl=$2; for s in 0 1; do MODE=va RC=$rc BL=$bl SA=0.5 SEED=$s START=$J JOINT=$J JSFX=_j SFX=_s$s OUTER=4 NT=8 OUTD=box/work/w6rc python -u box/box5_w6b_rc.py > $L/va_rc${rc}_bl${bl}_s$s.log 2>&1; done; }
for rc in 1 0; do for bl in 5 6.5 8; do run $rc $bl & done; done; wait; echo "R188 va done $(date -u +%T)"
