#!/usr/bin/env bash
# osprey R54 follow-up: pretest both R54 arms over combo13 (box2's new base), after osprey_r54.sh is done.
cd "$(dirname "$0")/../.."; . .venv/bin/activate
until grep -q R54_VAL_DONE box/logs/osprey_r54.out; do pgrep -f "osprey_r54[.]sh" >/dev/null || break; sleep 60; done
R=box/work/i2c_r18g/v_Rva.npy
for n in box6_r54g_s4 box6_j26k24r18gs4; do python box/pretest.py --name ${n}_c13 --val ../box6_tmp/r10/${n}_va.npy --val-rows $R --base ../box6_dl/box2_combo13_va.npy 2>&1 | grep -E "^PRETEST|alone"; done
echo R54_C13_DONE
