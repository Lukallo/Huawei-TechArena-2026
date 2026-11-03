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
