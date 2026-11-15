# Q6 executor (Opus): does R1 lambdarank in lane A turn into POINTS? Folder: /home/user/ta/night-mithil/phase2/loop/night-mithil/r2/q6/ (write ONLY here)
Read: /home/user/ta/night-mithil/phase2/loop/night-mithil/BRIEF_COMMON.md, /home/user/ta/night-mithil/phase2/loop/night-mithil/DEAD.md, /home/user/ta/night-mithil/phase2/loop/night-mithil/RESULTS.md (R1 PASS on within-slate AUC), /home/user/ta/night-mithil/phase2/loop/night-mithil/QUEUE.md (Q6).
R1 = lane A's LightGBM with objective lambdarank grouped by event (code: /home/user/Huawei-TechArena-2026/phase2/probes/2026-11-14_lanea_auc/R/laneR_rank.py,
read only). Round-3 code: /home/user/ta/night-mithil (luka/r3-build @ 07c11c8; READ ONLY: copy into your folder, never edit the worktree).
The round-0 analyst already built the PR #151 config's round-2 picks: /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/analyst/r3_offers_r2.csv (scores 50.74 on the round-2
labels with phase2/r3prep/score_round.py; r2ad 42.40). See /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/analyst/run_predict.py for how it ran the solution on /home/user/ta/data/r2in.
TASK:
1. Write PREREG.md in your folder BEFORE the confirm run: bar = playbook 8 (points, paired vs the r3-config offers on the round-2
   labels, user bootstrap; lever PASS needs >= +0.3 overall at >= 2 SE; otherwise report it as a bet with gain, SE, P(gain>0)).
2. In a COPY of the round-3 code, add a default-off setting that trains lane A's GBDT with objective lambdarank grouped by event
   (as R1 did), and check that at the default the picks are byte-identical to r3_offers_r2.csv on the round-2 input.
3. With the setting on (+ the r3 config), produce the round-2 offers, then score with score_round.py vs r3_offers_r2.csv:
   overall, and on the rows where the pick comes from lane A (known users with no valid past click; identify them from the
   solution's own path, not by guessing). Also: 75,000 rows, 0 dup, 0 invalid, wall time.
Limits: one heavy job at a time, < 3 GB, < 15 min each, 2 threads; ~45 min total. No git, no GitHub, no VM. If blocked, stop and report.
Report <= 15 lines: points overall and on lane A rows (+- SE), rows affected, verdict vs PREREG, the identical-at-default check, paths.
