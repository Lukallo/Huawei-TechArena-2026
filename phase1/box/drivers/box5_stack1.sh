#!/usr/bin/env bash
# STACK-1 (Marsellus 20:08), box5's independent rebuild: P5 / P11c / P10 through box3's exact build path (box3_build_va_p4.py in the
# pinned env312; P11c + P10 via build_ratkoV95.py) with ONLY the two gated member EV columns swapped (J40d e7306675, J26 066b223a);
# then B = raymond_blend_multi(P5 .25, P11c 1.25, P10 −.5), + L22@0.010, + C2@−0.010 (raymond_add_col). Acceptance arms (unswapped)
# must reproduce P11c 2200f7ea and P10 ba8dc2e5 (P5 c38dfb6f already reproduced in box/work/stack1/p5_accept).
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; W=box/work/stack1; L=box/logs/stack1; mkdir -p $L $W/p5g
KG=$W/kept_combo14a_gated.json; KS=box/work/box3/repro/kept_combo14a_local.json
GP11='{"swap": 0.07, "L1": 0.44000000000000006, "cdm": -0.015625, "anti10": 0.015, "gF_limpctrW": 0.0073125}'; GP10='{"swap": 0.07, "J6": 0.025}'
( OFF=box/work/box3/probe_p5/off_va.npy:box/work/box3/probe_p5/off_ev.npy:1.0 OMP_NUM_THREADS=1 BAG=16 WRITE=$W/P5g.csv \
    box/work/box3/env312/v/bin/python box/box3_build_va_p4.py $W/p5g P5=$KG > $L/p5g.log 2>&1 ) &
VARIANT=box5_s1_P11c_acc NOSWAP=1 G="$GP11" KEPT_JSON=$KS OUT=$W/P11c_acc.csv python box/work/autob/build_ratkoV95.py > $L/p11c_acc.log 2>&1 &
VARIANT=box5_s1_P10_acc NOSWAP=1 G="$GP10" KEPT_JSON=$KS OUT=$W/P10_acc.csv python box/work/autob/build_ratkoV95.py > $L/p10_acc.log 2>&1 &
VARIANT=box5_s1_P11c_g NOSWAP=1 G="$GP11" KEPT_JSON=$KG OUT=$W/P11cg.csv python box/work/autob/build_ratkoV95.py > $L/p11cg.log 2>&1 &
VARIANT=box5_s1_P10_g NOSWAP=1 G="$GP10" KEPT_JSON=$KG OUT=$W/P10g.csv python box/work/autob/build_ratkoV95.py > $L/p10g.log 2>&1 &
wait; md5sum $W/P5g.csv $W/P11c_acc.csv $W/P10_acc.csv $W/P11cg.csv $W/P10g.csv
echo "STACK1 members built $(date -u +%T)"
