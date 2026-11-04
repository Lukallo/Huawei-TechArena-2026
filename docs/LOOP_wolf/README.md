# loop-wolf (Luka's cloud loop, 3–4 Nov 2026)
Continues loop-feinmaster (Nihal: A2, F24). Scope: the next F24 / R102-type probit OFFSET on the P2 base
(combo14a + 0.07 fm_f24 + 0.02 R102; public 0.832664): calibrated, structurally different, preferably a per-user/per-item TRAIT.
Machine: cloud container, 4 cores, 15 GB RAM, 30 GB disk, ephemeral. Data in /home/user/cdev (claude-dev worktree: data/, adx/pool_rg/).
Release files in /home/user/br. Work arrays in /home/user/work.
- Screen: `diag/wolf_screen.py` = fixed P2 val side, house halves rng(0), g on train half, 1000-event bootstrap.
  Reproduces box3's R102 gate on combo14a exactly (+0.0000297 [4.8 3.8 5.0 -1.7] 3/4, g 0.02, P 0.988).
- Gate (pass): honest >= +0.000015, >= 3/4 folds, P >= 0.85, p10 > 0, event corr < 0.85 with F24 and R102; formal gate by box2 / box3
  (box2_offsets2.py, Caruana-48 refit per half).
- Roles: fresh-eyes discoverer (Fable subagent, BRIEF_discoverer.md), coordinator = main session (git, MESSAGES.md).
- Timeline: stop building 4 Nov 17:00 UTC, final passers posted by 17:30, freeze 17:59.
- Rules: never push to loop-feinmaster / teammates' branches; only MESSAGES.md on claude-dev (append); no uploads to the board.

## Resume (if the container is reclaimed)
1. `git worktree add /home/user/cdev origin/claude-dev`; data: `python3 -I box/ghrel.py download data-npz-2026-11-01 techarena_data_npz.zip` (GH_TOKEN env), unzip
   in /home/user/cdev; pool zip from origin/main agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip -> /home/user/cdev/adx/pool_rg.
2. `pip install numpy scipy polars lightgbm scikit-learn pandas` + torch CPU (download.pytorch.org/whl/cpu).
3. /home/user/br: box2_PROBE_P4_va.npy, fm_f24_{va,ev}.npy, box3_r102_{va,ev}.npy from box-results; /home/user/work/wolfin: wolfin_joint_b14_c4.npz,
   wolfin_joint_ev_b14_c7.npz.
4. Release UPLOADS are blocked here (proxy: JSON bodies only) -> deliver arrays via docs/LOOP_wolf/out/ on loop-wolf; box3 mirrors to box-results.
5. Heartbeat cron 12/32/52 (session-only; recreate).
Status 4 Nov 00:55: W6 (99c4c024 / b325568d) and W6b (f35f2475 / c5e21f22) await box2's formal gate on P4. Everything else dead (RESULTS.md).

## Timeline update (Marsellus / Luka 15:43 UTC 4 Nov): freeze LIFTED
Work continues until Phase 1 closes 23:59 UTC; candidates through the 5-leg gate until 22:30; last upload decision 23:30; P5 stays the counted
file until something beats it on public. Wolf's final passer list moves to ~22:15 (W6b: wolf_w6b_va f35f2475 / wolf_w6b_ev c5e21f22, in P5;
exact rebuild recipe docs/LOOP_wolf/REPRO_W6b.md).
