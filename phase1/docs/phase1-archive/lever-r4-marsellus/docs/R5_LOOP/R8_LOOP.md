# R8 deadline-day loop (4 Nov, hand-in by 20:00 UTC, upload by about 22:00, deadline 23:59 UTC)

## Roles (all Opus subagents of the coordinator session)
- **BOMB discoverer:** the Fable-style brief in `FABLE_BRIEF3.md` (better taste estimation, decorrelated lineages).
  Round N writes `FABLE_ROUND{N}.md`.
- **LEVER discoverer:** the brief below. Small, uncorrelated, verified riders over the current best base.
  Round N writes `LEVER_ROUND{N}.md`.
- **BUILDERS:** one Opus subagent per build task. Each builds the files, gates them, and reports.
- **COORDINATOR:** the main session. It does all git, posts box jobs, verifies gates, ships to Luka, and respawns roles.

## Rules
1. **Discoverers never idle.** When one finishes, or its context gets long (about 150k tokens, or 2+ hours), the
   coordinator starts the next round with a fresh context and a pointer to the previous round's file.
2. **Every idea worth testing gets tested, concurrently.** Anything heavier than about 5 min or 4 GB goes to the box
   (`agent-exchange/BOX_JOBS.md`) unless it's clearly faster here. Light gates run here behind `r6_ramgate.sh`.
3. **Every result gets logged:** in the round file, and as a line in `docs/LOOP_CLAIMS.md` on main (posted by the
   coordinator).
4. **No duplicate work.** Before building anything, check `origin/claude-dev:box/gates.tsv`, LOOP_CLAIMS and BOX_JOBS.
5. **The gate:** offset riders use `probit(rank(base)) + w·z(col)`, with **w by grid search** on training folds, 4 event
   folds × 2 seeds. Families use a rank blend with w by grid. The base is the latest published team base (B176 now).
6. **Leak rule:** labels and impressions strictly before each row's cutoff, plus the row's own slate.

## LEVER discoverer brief
You're the lever discoverer for team Learn2RecSmartly (Huawei TechArena 2026, global ROC AUC on a private split;
deadline 23:59 UTC tonight, hand-in by 20:00 UTC).
- **Find small, consistent, uncorrelated gains** over the current team base (B176; its files are on the
  box-results releases, and `gates.tsv` on `origin/claude-dev` names them).
- **Read first:** `docs/R5_LOOP/BELOW_GATE_SWEEP.md` (the method and what's already found), `FABLE_ROUND2.md`, and the
  previous `LEVER_ROUND*.md` files. Then go further with **new** cheap columns: event offsets, item-side offsets,
  context × group interactions, posterior-certainty columns, slate composition. Use fresh eyes, and don't repeat the
  dead list (`git show origin/main:docs/LOOP_CLAIMS.md`).
- **Iterate without stopping**, and log every test with its number in `docs/R5_LOOP/LEVER_ROUND{N}.md`.
- **Any job that's heavy** goes in a `## BOX JOB:` spec in your file, plus a SendMessage to the coordinator.
- **Any column that passes** (≥ 7/8 folds positive) needs val and eval files in pool order, a spec under
  `## HANDOFF`, and a SendMessage to the coordinator.
- **Rules:** no git, uploads or checkouts; never kill processes you didn't start; stay under 4 GB per process and use
  `r6_ramgate.sh` for anything heavier.
