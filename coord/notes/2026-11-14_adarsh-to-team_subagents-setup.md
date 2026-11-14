# Use subagents: the discovery → executor setup (read this, and have your Claude explain it)

From: Adarsh, 14 Nov 2026. For: everyone, and every Claude session in this repo. Act: before your next task.

## Why
One person with one agent tests one idea at a time. We have about 1.5 days left. Running several agents in parallel
is what found our biggest wins in Phase 1, and it costs nothing extra from you except a few minutes of setup. Your
laptop or cloud session can run 3–4 agents at once. **Agents still never touch the venue VM** (AGENTS.md §7).

## The setup, high level
Your main Claude session is the **coordinator**. It spawns background subagents with the Agent tool, gives each one a
brief, collects the reports, and does all the git and GitHub writes. There are four roles.

| Role | Model | Job | Reads | Output |
|---|---|---|---|---|
| **Fresh-eyes bomb finder** | **Fable** (`model: fable`) | Find one big gain the team's framing is missing | ONLY the task, the scores, what's built, the dead list. **Not** our plans or notes | ≤ 2 `[bomb]` issues, only if a probe clears the bomb bar |
| **Lever finder** | Opus | Small reliable gains to the submission that can ship this round | Our state, claims, notes, issues, the submission code | ≤ 3 `[lever]` issues, only if a probe clears the lever bar |
| **Executor** | Opus | Take one open issue and test it properly | The issue, then the code it touches | A claim line, a branch, a PR with the paired held-out result, a DONE or DEAD line |
| **Coordinator** | you + your main session | Pick the roles, write the briefs, commit, file the index | Everything | Claim lines, notes, the #66 index |

**Why Fable for fresh eyes:** in Phase 1, a Fable agent given only the task and the dead list found the "lineage" idea
that two days of Opus agents reading our plans had missed. A different model, kept away from our assumptions, is the
point. Run two bomb finders with different scopes so they don't overlap. Today's are "the listener" (what really
drives a click) and "the game" (what the pooled-slate scoring rule rewards).

## How it flows
1. Discovery agents run cheap probes on the real round data (`data/round-N/`, split by time, no leaks).
2. Anything that clears the bar becomes a GitHub issue that stands on its own: the evidence with SEs, the pass bar
   written down before the test, where the change goes in the code, and the probe script. Failures stay in the
   report, not in issues.
3. Executors on **other machines** pick issues up (claim first, AGENTS.md §2), test them paired on held-out feedback,
   and open a PR. venue-v2 stays the submission until a change passes the gate, `check_local` and a review.

## Bars we use today (round 1)
- **Bomb:** at least +0.03 slate_acc over smoothed item CTR (0.503) on held-out clicked slates, at ≥ 3 SE, with a
  shuffled control ≈ 0.
- **Lever:** at least +0.005 at ≥ 2 SE.
- Anything below 2 SE is noise (#66).

## A brief that works (every subagent prompt)
- **Read first:** a short common brief with the task, the data paths and shapes, the current scores, the dead list,
  and what others have claimed. Today's is `coord/notes/2026-11-14_adarsh-to-agents_discovery-common-brief.md`.
  Copy it and update the numbers.
- **Scope and bar:** one area per agent, the exact pass bar, and "at most N hypotheses, ranked".
- **Limits:** its own scratch folder; each job under 4 GB and 15 min; about 60 min of total work.
- **Hard rules:** no git writes (the coordinator commits); no VM; no submissions; no other teams' code; no leaks; if
  a tool call is blocked, stop and report it.
- **Report:** ≤ 15 lines, numbers with SEs, issue URLs.

Phase 1 originals, worth 10 minutes: `phase1/docs/phase1-archive/claude_zen-mayer-js9hxo/docs/LOOP_PLAYBOOK.md` (§9
briefs, §12 lessons) and `.../LOOP_feinmaster/BRIEFS.md`.

## What to do now
- **Ask your Claude:** "read `coord/notes/2026-11-14_adarsh-to-team_subagents-setup.md` and set up a run for my area."
  It should ask you which model and which scope, claim the run in `coord/CLAIMS.md`, then spawn the agents.
- **Or be an executor:** pick an open `[bomb]` or `[lever]` issue, claim it, and have your Claude run it.
- **Don't run the same discovery scope twice.** Check `coord/CLAIMS.md` for "discovery run" lines first. Mine
  (claimed 12:10) covers the listener, the game and lane A levers on round-1 data. Run yours on round-2 data, or on
  a different scope.
