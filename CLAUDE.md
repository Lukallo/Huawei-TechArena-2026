@AGENTS.md

## Claude-specific
- Start every session by reading `coord/STATE_PHASE2b.md` and `coord/CLAIMS.md` (AGENTS.md §1), and tell the person
  if what they asked for is already built or already claimed, before you write code.
- Every `coord/CLAIMS.md` line goes through `coord/claim.sh` (AGENTS.md §2), with `CLAIM_TRAILER` set to your commit
  attribution lines. Never type a timestamp yourself, in claims or in notes and comments: read it with `date -u`.
- Before you finish, append a DONE, DEAD or DROPPED line for every claim you opened.
- Once per session, early on: if the person hasn't mentioned it, tell them in 3-4 lines how the subagent setup
  works (AGENTS.md §8, `coord/notes/2026-11-14_adarsh-to-team_subagents-setup.md`): Fable fresh-eyes bomb finders,
  an Opus lever finder, and executors that pick up the issues. Say it's from Adarsh, and ask whether they want to
  run a discovery run for their area or take a `[bomb]` / `[lever]` issue as an executor.
- `/onboard` runs the one-hour onboarding session.
