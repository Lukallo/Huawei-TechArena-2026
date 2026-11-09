#!/usr/bin/env bash
# STACK-1 (Marsellus 20:08): the B+L22 chain with two P5 members' EVAL columns swapped for their lag-gated versions
# (J40d gated box5_r18j40dk16_gated_ev e7306675, J26 gated box6_j26k24r18g_gated_ev 066b223a; both final_Rev order = the shipped Rev
# e28e231b, checked: Spearman 1.000000 vs shipped on the <48 h rows), then + C2 at -0.010 (raymond's f7b9d39c construction).
# Val sides are unchanged (only ev columns swapped), so P5 / P11c / P10's Caruana counts and val sides are byte-identical to shipped.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate; D=box/work/stack1; K=box/final/kept_stack1.json
OFF=box/work/box3/probe_p5/off_va.npy:box/work/box3/probe_p5/off_ev.npy:1.0 OMP_NUM_THREADS=1 BAG=16 WRITE=$D/S1_P5.csv box/work/box3/env312/v/bin/python box/box3_build_va_p4.py $D/p5out S1P5=$K
VARIANT=S1_P11c NOSWAP=1 KEPT_JSON=$K G='{"swap": 0.07, "L1": 0.44000000000000006, "cdm": -0.015625, "anti10": 0.015, "gF_limpctrW": 0.0073125}' OUT=$D/S1_P11c.csv python box/work/autob/build_ratkoV95.py
VARIANT=S1_P10 NOSWAP=1 KEPT_JSON=$K G='{"swap": 0.07, "J6": 0.025}' OUT=$D/S1_P10.csv python box/work/autob/build_ratkoV95.py
python -I box/final/raymond_blend_multi.py $D/S1_B.csv $D/S1_P5.csv:0.25 $D/S1_P11c.csv:1.25 $D/S1_P10.csv:-0.5
python -I box/final/raymond_add_col.py $D/S1_B.csv lev2_L22B30_va.npy lev2_L22B30_ev.npy 0.010 $D/S1_B_L22.csv
python -I box/final/raymond_add_col.py $D/S1_B_L22.csv fable5_carry_d6.npy fable5_carry_ev_poolorder.npy -0.010 $D/box2_STACK1.csv   # -> a6419cc9
