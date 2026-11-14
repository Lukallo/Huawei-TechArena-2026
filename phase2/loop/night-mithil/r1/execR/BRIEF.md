# Executor R (respawn; Opus). Lane A scorer scope. Folder: /home/user/Huawei-TechArena-2026/phase2/probes/2026-11-14_lanea_auc/R/ (continue there; write only there)
Read: /home/user/Huawei-TechArena-2026/AGENTS.md; /home/user/Huawei-TechArena-2026/phase2/probes/2026-11-14_lanea_auc/PREREG.md and PREREG2.md
(THE RULES, committed before any run; row R, decision variant R1 = lambdarank); your earlier files in R/ (laneR_rank.py, run_A_s0.out
has R1 split A seed 0: 0.7808 vs shipped 0.7742; run_A_s1.out partial; run_B_s0.out partial; ctl_A_s0.out). You were stopped by an
interrupt at ~23:16 UTC: finish the remaining cells (split B s0/s1, split A s1, controls on both splits), then the paired bootstrap
and the PREREG2 verdict for R1 (R2 = rank_xendcg reported only).
Data: /tmp/claude-0/-home-user-Huawei-TechArena-2026/d287c916-ab6b-5ae8-aaa1-536e9363e1f6/scratchpad/r2/venue_data/round-2/phase-2-round-2-input/
(read-only). 2 threads (export OMP_NUM_THREADS=2 N_THREADS=2). No git writes, no GitHub, no VM, no edits outside R/, leak-free,
no tuning on test slates. Report <= 20 lines: table variant -> within-slate AUC +- SE per split (seed 0), z vs shipped per split,
sign at seed 1, slate_acc diff, diff vs CTR / mode 2, trees kept, control values, the PREREG2 verdict for R1 with the clause, paths.
