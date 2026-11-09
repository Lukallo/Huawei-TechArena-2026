#!/usr/bin/env bash
# box2 combo15 = P2 (14a members, bag-16, 0.07 fm_f24 + 0.02 R102) + G x R95 event-mean (G from the P2-base gate, shrunk). usage: G=0.xx bash ...
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in; S=/tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/e7cdf50e-16e8-49f7-93c6-f294cbb01222/scratchpad/probes
until [ -f $C/box5_r95clogit_ev.npy ] && [ -f $C/box5_r95clogit_Rev.npy ]; do (cd $C && for s in ev Rev; do python3 ../Huawei-TechArena-2026/box/ghrel.py download box-results box5_r95clogit_$s.npy >/dev/null 2>&1; done); sleep 30; done
.venv/bin/python box/box2_r95m_ev.py > box/logs/box2_P4.log 2>&1 || { echo "EXIT r95m ev" > box/logs/box2_P4.done; exit 1; }
OMP_NUM_THREADS=1 BAG=16 WRITE=box2_PROBE_P4.csv OFF=$C/fm_f24_va.npy:$C/fm_f24_ev.npy:0.07,box/work/r102/r102_va.npy:box/work/r102/r102_ev.npy:0.02,box/work/r95m_va.npy:box/work/r95m_ev.npy:$G \
  .venv/bin/python -u box/box2_combo_va.py $S/p4 P4=box/work/box2_kept_combo13r84.json >> box/logs/box2_P4.log 2>&1 || { echo "EXIT build" > box/logs/box2_P4.done; exit 1; }
cp $S/p4/P4_va.npy ../fm2/box2_PROBE_P4_va.npy
cp box/work/r95m_ev.npy ../fm2/upl/box2_r95m_ev.npy && python3 box/ghrel.py upload box-results ../fm2/upl/box2_r95m_ev.npy >> box/logs/box2_P4.log 2>&1
echo "EXIT 0 $(md5sum box2_PROBE_P4.csv | cut -c1-32)" > box/logs/box2_P4.done
