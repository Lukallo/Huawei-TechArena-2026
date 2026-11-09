#!/bin/bash
# box4 R167 (Marsellus 09:30): W6b with 16 IS seeds, shipped settings (BL 5, SA 0.5; K / KS defaults), va / ev / d6 (rows, CUTDAY 6, C4 joint start).
# NOTE (box4 09:5x fix): SFX=_s<seed> gives each IS seed its own output file (it overwrote before); JSFX= keeps the seed-free joint-MAP cache name.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; mkdir -p box/work/w6b16
D6="MODE=rows CUTDAY=6 ROWS=../box4_r98/d6/box5_d6_rows.npy JOINT=box/work/wolfin/up/wolfin_joint_b14_c4.npz"
run() { env BL=5 SA=0.5 NT=4 SEED=$2 JSFX= SFX=_s$2 $1 .venv/bin/python -u box/box4_wolf_logitpp.py > box/logs/r167_$(echo $1 | grep -oE "MODE=[a-z]+" | cut -d= -f2)_s$2.log 2>&1; }
export -f run
# seed 0 first per side (builds the joint-MAP cache), in parallel across sides
run "MODE=va" 0 & run "MODE=ev" 0 & run "$D6" 0 & wait
echo "caches done $(date -u +%H:%M)"
for s in $(seq 1 15); do echo "MODE=va|$s"; echo "MODE=ev|$s"; echo "$D6|$s"; done | xargs -P 18 -I{} bash -c 'a="{}"; run "${a%|*}" "${a##*|}"'
echo R167_BUILT $(date -u +%H:%M)
