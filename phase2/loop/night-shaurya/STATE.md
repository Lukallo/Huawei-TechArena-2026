# STATE: night loop shaurya (the orchestrator rewrites this every round and re-reads it at every heartbeat)

- **Last update:** 2026-11-15 10:23 UTC: LOOP STOPPED by Shaurya (back to issue #91). Cron deleted, keep-awake stopped. The Fable reframe (r4) died on the usage limit and was not resumed.
- **Round:** 3 (yardstick = #152 rule; user-half splits). L3: rule after 36 h. B2: round-4 implications of round-3 feedback.
- **Dry counter:** 0 (reset: Fable Q7 cleared the probe bar)
- **Fable:** allowed on the §6 triggers (Shaurya said yes). Fresh-eyes rounds due at 4 and 8, or after 2 dry rounds.
- **Area:** warm rows, literature angle (TAKING posted on board #148)
- **Anchors (r0, exact):** emulation T=4 93.06 / 53.69; round-3 config 50.74 on round-2 labels (warm 44.79 / new 5.60 / no-valid 0.36). Harness: r0/analyst/score_warm.py. The emulation ranks warm rules backwards: decide on round 2.
  - Emulation T=4: on-slate 93.06 / LB 53.69.
  - Round-3 config (missdecay) on the round-2 labels: 50.74 realised / 55.19 official.
- **Agents running:** B2 bomb finder (round-4 implications, Opus).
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
