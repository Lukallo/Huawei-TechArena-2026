# STATE: night loop shaurya (the orchestrator rewrites this every round and re-reads it at every heartbeat)

- **Last update:** 2026-11-15 01:55 UTC (L1 done: 0 at the probe bar; Q5 queued as a bet check; E2 spawned)
- **Round:** 0 (anchor + warm-row error map)
- **Dry counter:** 0
- **Fable:** allowed on the §6 triggers (Shaurya said yes). Fresh-eyes rounds due at 4 and 8, or after 2 dry rounds.
- **Area:** warm rows, literature angle (TAKING posted on board #148)
- **Anchors:** to be reproduced in round 0.
  - Emulation T=4: on-slate 93.06 / LB 53.69.
  - Round-3 config (missdecay) on the round-2 labels: 50.74 realised / 55.19 official.
- **Agents running:** analyst R0 (Opus), E1 on Q1–Q3 (Opus), E2 on Q4+Q5 (Opus). Next free slot: a bomb finder (Opus).
- **Queue:** Q1–Q3 RUNNING (E1), Q4+Q5 RUNNING (E2). Note the round-2 LB status-quo bias (74.4 % of missdecay picks = our submitted r2 item).
- **Heartbeat cron:** 7,27,47 * * * * (session job 6d13b263).
- **Keep-awake:** PID 57828 (hidden powershell, SetThreadExecutionState every 50 s); laptop on AC since ~01:44
- **Paths:**
  - worktree `C:/ta/night-shaurya` (branch `shaurya/night-loop`, base `luka/r3-build` 668056ce);
  - main worktree for claims and notes: `C:/ta/main-shaurya`;
  - data: `C:/ta/data`.
- **Hard rules:** no VM, no submissions, no merges, no changes to `luka/r3-build` or its config, subagents make no
  git writes. Passes become default-off switches plus a `[lever]`/`[bomb]` issue plus a draft PR.
- **Brief due:** `coord/notes/2026-11-15_shaurya-to-team_night-loop-brief.md` by 08:30 UTC.

## Resume routine (after a compaction or a pause)
Read this file, then QUEUE.md and RESULTS.md, then the tail of board #148. Run `ListAgents` and the playbook §11
checklist. If nothing is running, start the next round.
