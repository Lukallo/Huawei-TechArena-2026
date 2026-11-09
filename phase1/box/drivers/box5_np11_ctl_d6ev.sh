#!/usr/bin/env bash
# R172 paired control, d6 + ev legs (box5 14:2x): fableB_np11.py @55d6e08 (box/fableB_np11_at55d6e08.py a37e48b3), PRETRAIN unset,
# seeds 0-3, MAXEV 8 / FRAMES first / EPOCHS 4, TAG fableB_np11ctlH. Starts after the val-leg control finishes.
set -uo pipefail; cd "$(dirname "$0")/../.."; PY=.venv/bin/python
until grep -q 'ctlH done' box/logs/box5_np11_ctl_head.log 2>/dev/null; do sleep 30; done
md5sum box/fableB_np11_at55d6e08.py | grep -q ^a37e48b3 || { echo "control file md5 changed"; exit 1; }
for s in 0 1 2 3; do (
  MODE=d6 SEED=$s NT=${NT:-12} VPAT='box/work/vec/sphfit_c{CUT}_k24_r25gb1.npy' OUT=box/work/fableB ROWS=box/work/fableB/box5_d6_rows.npy YROWS=box/work/fableB/box5_d6_y.npy \
    MAXEV=8 FRAMES=first EPOCHS=4 TAG=fableB_np11ctlH $PY -u box/fableB_np11_at55d6e08.py > box/logs/fableB_np11ctlH_d6_s$s.log 2>&1 &&
  MODE=ev SEED=$s NT=${NT:-12} VPAT='box/work/vec/sphfit_c{CUT}_k24_r25gb1.npy' OUT=box/work/fableB ROWS= YROWS= \
    MAXEV=8 FRAMES=first EPOCHS=4 TAG=fableB_np11ctlH $PY -u box/fableB_np11_at55d6e08.py > box/logs/fableB_np11ctlH_ev_s$s.log 2>&1 ) & done; wait
echo "ctlH d6+ev done $(date -u +%T)"
