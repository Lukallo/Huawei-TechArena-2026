#!/usr/bin/env bash
# mia 14:08 option (a): the R172 CONTROL re-run on the SAME code as box5's pt arm (fableB_np11.py AT 55d6e08 = the exact file the pt arm ran (HEAD is now NP11 v2)), PRETRAIN unset,
# seeds 0-3, val leg only, same MAXEV 8 / FRAMES first / EPOCHS 4, same box. TAG fableB_np11ctlH so nothing collides with box2's control files.
set -uo pipefail; cd "$(dirname "$0")/../.."; PY=.venv/bin/python
for s in 0 1 2 3; do MODE=va SEED=$s NT=${NT:-12} VPAT='box/work/vec/sphfit_c{CUT}_k24_r25gb1.npy' OUT=box/work/fableB ROWS=adx/pool_rg/pool_r6_rg.npz YROWS= \
  MAXEV=8 FRAMES=first EPOCHS=4 TAG=fableB_np11ctlH $PY -u box/fableB_np11_at55d6e08.py > box/logs/fableB_np11ctlH_va_s$s.log 2>&1 & done; wait
echo "ctlH done $(date -u +%T)"
