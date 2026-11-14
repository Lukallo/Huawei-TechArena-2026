export OMP_NUM_THREADS=2 N_THREADS=2
cd /home/user/Huawei-TechArena-2026/phase2/probes/2026-11-14_lanea_auc/R
python laneR_rank.py /tmp/claude-0/-home-user-Huawei-TechArena-2026/d287c916-ab6b-5ae8-aaa1-536e9363e1f6/scratchpad/r2/venue_data/round-2/phase-2-round-2-input/ 1 A > run_A_s1.out 2>&1
python laneR_rank.py /tmp/claude-0/-home-user-Huawei-TechArena-2026/d287c916-ab6b-5ae8-aaa1-536e9363e1f6/scratchpad/r2/venue_data/round-2/phase-2-round-2-input/ 1 B > run_B_s1.out 2>&1
python laneR_rank.py /tmp/claude-0/-home-user-Huawei-TechArena-2026/d287c916-ab6b-5ae8-aaa1-536e9363e1f6/scratchpad/r2/venue_data/round-2/phase-2-round-2-input/ 0 A none --control > ctl_A_s0.out 2>&1
echo ALLDONE > rest.done
