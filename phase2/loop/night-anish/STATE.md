# STATE: Anish's night loop (orchestrator: Pickle, cloud sandbox, Linux 4 cores 15 GB)
- Updated: 2026-11-14 23:20 UTC
- Round: 3 = ROUND-2 LABELS REVIEW (labels landed 22:15, luka/round1-labels 63d2f8a0, sha256 ok). dry reset to 0.
- Board: #148. My area: the game, error-map row 1 (picks rivals offer only sometimes, 0<f<=0.5; 1.81 pts r2-weighted,
  Adarsh's map, "mostly LB artefact"). Anish asked for "no valid past click", but Adarsh's loop took it at 21:57 (Nami),
  and his map puts it at ~0.5 pts; so not duplicated.
- Anchor: REPRODUCED here (r0/harness/anchor_out.txt): T=4 anchor 93.06 / 57.69 / LB 53.69 (6,065 rows), round-3 policy
  LB 54.00 (dLB +0.31 SE 0.26); T=3 92.70 / 55.75 / 51.68, r3 52.44 (+0.76 SE 0.26). Placebo sd 0.24-0.25. Identical to Adarsh's Robin.
- Running: review_h1 (Fable). Combined branch anish/r3-cold-warm (worktree /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/r3cw, both patches + hand-merged 2 hunks + guarded env parse = review_cold nit 1) checks running: nohup /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/r3cw_check/run.sh, done marker r3cw_check/done. review_cold: SAFE WITH NITS.
- Round-2 labels: IN at /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r2lab (checked 22:51).
- Data (outside the repo): /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/{r1in,r1lab,r2in,r2_ours_submitted_model_r2riv.csv}. Harness: r0/harness (Adarsh's Robin copy, paths adapted).
- Worktree: /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish (branch anish/night-loop off adarsh/r3-combined 922ce245). Heartbeat cron 71066191 (7,27,47 past the hour, session-only).
- Hard rules (Anish): no VM, no submissions, no changes to adarsh/r3-combined or the round-3 config, NO merges, subagents no git writes.
- Resume after a restart: re-create the cron if CronList is empty, read this file, QUEUE.md, then the board, then continue §6.
