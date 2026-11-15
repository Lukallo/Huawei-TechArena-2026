# STATE: night loop shaurya (the orchestrator rewrites this every round and re-reads it at every heartbeat)

- **Last update:** 2026-11-15 02:05 UTC (round 0 done; round 1 spawning)
- **Round:** 1 (area: warm rows. Question = choosing among several on-slate favourites, the 21.65-pt error-map row)
- **Dry counter:** 1 (round 0: nothing at the probe bar; Q5 bet check only)
- **Fable:** allowed on the §6 triggers (Shaurya said yes). Fresh-eyes rounds due at 4 and 8, or after 2 dry rounds.
- **Area:** warm rows, literature angle (TAKING posted on board #148)
- **Anchors (r0, exact):** emulation T=4 93.06 / 53.69; round-3 config 50.74 on round-2 labels (warm 44.79 / new 5.60 / no-valid 0.36). Harness: r0/analyst/score_warm.py. The emulation ranks warm rules backwards: decide on round 2.
  - Emulation T=4: on-slate 93.06 / LB 53.69.
  - Round-3 config (missdecay) on the round-2 labels: 50.74 realised / 55.19 official.
- **Agents running (round 1, 02:08):** E2 on Q4+Q5 (Opus), L2 lever finder: choosing among on-slate favourites (Opus), B1 bomb finder: big structural gain on warm rows (Opus).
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
