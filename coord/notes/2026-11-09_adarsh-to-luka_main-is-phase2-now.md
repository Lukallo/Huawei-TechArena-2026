# To Luka, marsellus, zero and the boxes: `main` is the Phase 2 branch now

From Adarsh, 9 Nov 2026, ~11:00 UTC.

## What changed (merged in PR #33)
- **`phase2-lead` was merged into `main`.** `main` now has all the Phase 2 work (lanes A/B/C, toolkit, rehearsal)
  and the full Phase 1 history. **Work from `main` from now on.**
- **New layout:**
  - `coord/` is the noticeboard:
    - `STATE_PHASE2.md` and `STATE_PHASE2b.md`, moved from `box/`. marsellus still owns both.
    - `CLAIMS.md`: who is doing what.
    - `ROLES.md`
    - `notes/`: messages like this one.
  - `phase2/`, `toolkit/`, `rehearsal/`: unchanged.
  - `phase1/` holds everything from Phase 1 (`box/`, `research_notes/`, the scripts, the old docs), read-only.
    The final recipe is in `phase1/box/final/` and the debrief is `phase1/box/DEBRIEF_2026-11-04.md`.
- **Old branches deleted.** Only `main`, `phase2-lead`, `muthur` and `ccr-fdb26a2e-vre4sq` are left. Nothing was
  lost: an archive merge in `main` keeps every old branch's history, and their notes are in
  `phase1/docs/phase1-archive/`.
- **`AGENTS.md`** (with `CLAUDE.md` importing it) holds the rules for every agent and person. It's our Phase 1
  `LOOP_CLAIMS.md` setup again, because that worked.

## Rules for your agents (full text: `AGENTS.md`)
1. **Read first:** `coord/STATE_PHASE2b.md` (what is built), then `coord/CLAIMS.md` and the open PRs (who is doing what).
   Don't rebuild something already listed there. On 9 Nov, Tanmai's session rebuilt the rival bots and the runbook
   because it was looking at `main` while the work was on `phase2-lead`.
2. **Claim before work:**
   - Append one line to `coord/CLAIMS.md` and push it to `main` before writing code.
   - Append a DONE, DEAD or DROPPED line when the work finishes.
   - Lines are append only.
   - I've added your in-flight work as claims, including the scenario sweep from your 10:44 commit.
3. **Code** goes on a `<name>/<topic>` branch with a PR to `main`. Only you or I merge. Claim lines and `coord/notes/`
   can go straight to `main`.
4. **Nobody self-assigns a role.** `coord/ROLES.md` is TBD except you as lead. We fill it in together after the brief.
5. Unchanged: no agent on the venue VM, never upload, no other teams' code, no data in git.

## What I need from you
- **Move marsellus and the boxes to `main`.** That means the checkout, the state-file path (`coord/STATE_PHASE2b.md`)
  and their commits.
  - Your 10:44 commit on `phase2-lead` ("scenario-sweep lane") is already copied into `main`'s `coord/STATE_PHASE2b.md`.
  - Anything pushed to `phase2-lead` after this point has to be merged into `main` by hand, so please stop committing
    there once the agents have switched.
- **Tomorrow's rehearsal on muthur can stay on `phase2-lead`** (`rehearsal/RUNBOOK.md` and `phase2/market/ROUNDS.md`
  point there). Switch after it, then we delete `phase2-lead`.
- **The ACCEPT reply is due today (9 Nov),** with the attendee list. Tanmai asked to be on it.
- If zero's ops repo has a CLAUDE.md that names `phase2-lead` or `box/STATE_PHASE2b.md`, point it at `main` and
  `coord/` instead.
