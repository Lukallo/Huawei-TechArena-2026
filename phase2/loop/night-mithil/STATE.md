# STATE: Mithil's night loop (orchestrator: Claude, cloud sandbox, Linux 4 cores 15 GB)
- Updated: 2026-11-14 23:27 UTC. Round: 0 running. dry = 0. Heartbeat cron 60a90055 (7,27,47; session-only).
- Board #148: TAKING (23:23) PR #151 blind review; staleness/ties on r3 config; in-round state + round-4 bets; lane A scorer on fallback rows.
- Base: luka/r3-build @ 07c11c8 (PR #151, proposed round-3 config mode 2 + missdecay + new_user_item). Not the 18:52 GO.
- Anchor: NOT yet reproduced here (round 0 running). Targets: emulation T=4 93.06/57.69/53.69, T=3 92.70/55.75/51.68;
  round-2 replay r2ad 42.40 realised, r3 config 50.74 (Luka's note 2026-11-15_luka-to-team_round3-runbook.md).
- Running (3/3): r0 analyst (Opus, r0/analyst), #151 reviewer (Fable, r0/review151), executor R respawn (Opus, r1/execR -> phase2/probes/.../R on claude branch). Waiting: U, P respawn; Q1 window test; S re-run by the coordinator.
- Lane A executors R/U/P/S/L (claude/blissful-hawking-vw73z7, phase2/probes/2026-11-14_lanea_auc/): L DONE (window 25 % best,
  +0.0145 AUC z 10.6); S PASS thin, coordinator re-run interrupted (redo); R/U/P stopped by an interrupt at ~23:16, respawn.
- Data (outside the repo): /home/user/ta/data/{r1in,r1lab,r2in,r2lab,r*_ours_*.csv}; r2 labels sha256 6720a8c6... OK.
- Worktrees: loop /home/user/ta/night-mithil (mithil/night-loop); main /home/user/ta/main-wt (claims + notes, use
  bash /home/user/Huawei-TechArena-2026/coord/claim.sh there; claim.sh isn't on main yet).
- Hard rules (Mithil): no VM, no submissions, no changes to the round-3 GO branch or config, NO merges, subagents no git writes.
  Passes -> default-off switch on a branch + [lever]/[bomb] issue + draft PR. Agents cap 3. Fable on the 6 triggers only.
- Morning brief: coord/notes/2026-11-15_mithil-to-team_night-loop-brief.md by 08:30 Sun.
- RESUME after a restart/limit: CronList (re-create the heartbeat if empty), read this file, QUEUE.md, the board tail,
  ListAgents; respawn dead roles from their briefs in r<k>/<role>/BRIEF.md; then continue playbook 6.
