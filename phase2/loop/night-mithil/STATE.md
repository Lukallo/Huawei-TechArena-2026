# STATE: Mithil's night loop (orchestrator: Claude, cloud sandbox, Linux 4 cores 15 GB)
- Updated: 2026-11-15 08:43 UTC. Round 0 done (anchor + r2 replay reproduced; error map not written). dry = 0.
- Usage limit stopped every agent ~23:35-04:10; nothing restarted until 07:55 (session-only cron gone after a worker restart). ~8 h lost.
- Heartbeat cron 70ab189d (7,27,47; session-only, re-created 07:56).
- Morning brief: coord/notes/2026-11-15_mithil-to-team_night-loop-brief.md on main (2853970 + timestamp fix). Board #148 updated 07:57.
- Running (0/3): none, ON PURPOSE (orchestrator decision 08:43): all this loop's areas DONE or covered by other loops; the usage window that started ~07:55 resets ~12:55 and the round-3 labels (the most valuable data) land after 13:00, so spawns are held to keep budget for the review. dry = 3. Heartbeat checks main venue_data/round-3 each tick; when it lands: round-3 review (score our r3 offers, error map vs #152), then a Fable fresh-eyes round on it (playbook 6).
- Queue: Q1 (pooled-only window for lane A), Q6 (R1 lambdarank -> points on lane A rows). Areas not run: staleness/ties on r3 config,
  in-round state (posted as open on the board).
- Hard rules unchanged (no VM, no submissions, no round-3 config changes, no merges, subagents no git writes, cap 3, Fable on triggers).
- RESUME: CronList (re-create if empty), read this file + QUEUE.md + board tail, ListAgents, respawn from r<k>/<role>/BRIEF.md.
