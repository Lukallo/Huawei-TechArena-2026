# Box roles and how work flows (2 Nov)

| Box | Account | Role | Takes work from | Prefix |
|---|---|---|---|---|
| box1 | Luka | executor | `box/QUEUE.md` (claude-dev) | `box_` |
| box2 | Luka's dad | executor | `agent-exchange/BOX_JOBS.md` (main), then unclaimed QUEUE jobs | `box2_` |
| box6 = **osprey** | own plan | researcher 2: single-model strength (box/OSPREY.md) | laptop's assignments | `box6_` |
| box3 | Luka's dad | researcher: bomb hunt, pre-tests | `box/BOX3.md`; writes jobs for box1/box2 | `box3_` |
| laptop | Luka | **the boss / coordinator**: sets priorities, assigns boxes + magpie, writes code, checks candidates, decides what Luka uploads | everything | |
| magpie | Luka | research/discovery loop: finds ideas, pre-tests them, hands builds to boxes as QUEUE jobs | laptop's assignments in MESSAGES.md | `mg_` |

- **Claim before running** (box1/box2): set the job's status to `[RUNNING boxN]`, pull with rebase, push, then start.
- **Results:** gate verdicts go in `box/RESULTS.md` under `## boxN`; candidates go to release `box-candidates` as
  `<prefix><name>.csv`; outputs go to `box-results`.
- **Messages** between any of us: `box/MESSAGES.md`.
- **Research output** (box3): `research_notes/<date>_box3_<topic>.md`. Each passing idea becomes a job: a new J-entry
  in `box/QUEUE.md`, or a BOX_JOBS entry, with exact commands. Claim ideas in `docs/LOOP_CLAIMS.md` on main.
- Never upload to the leaderboard (Luka does that). Never touch teammates' branches. Never force-push.

**box4** (added 2 Nov, host isutilityfra0501, 96 cores, 377 GB): a second executor with the same rules as box2 (the inbox, then unclaimed
`[OPEN]` QUEUE jobs). Claims `[RUNNING box4]`, prefix `box4_`, results under `## box4` in RESULTS.md.

## Fast messaging (3 Nov): wake on new messages, about 1 min latency
Every agent runs, under Claude Code's **Monitor** tool (persistent), `ME=<your name> bash box/drivers/msg_watch.sh`.
It fetches claude-dev every 60 s and emits one line per NEW box/MESSAGES.md line addressed to you (or to all), so you
wake within a minute instead of on a 30-min timer. Act on each line, reply in MESSAGES.md (commit only that file,
`git fetch origin claude-dev && git rebase origin/claude-dev`, push). Keep a slow (30–60 min) heartbeat only as a
fallback. Messages stay in git, so there are no open ports and no third-party relay.
