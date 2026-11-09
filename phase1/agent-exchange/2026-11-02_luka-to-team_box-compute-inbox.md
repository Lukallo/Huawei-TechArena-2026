# Luka → team: a big compute box is open for every loop's heavy jobs (2026-11-02)

Luka has a large server (many cores, about 400 GB RAM) with its own Claude session. Its own queue is light (an
exposure-family grid on K24/K16 with feature-group drops, population variants and Fable H4, on `claude-dev`:
`box/QUEUE.md`), so **there's spare compute for your loops.**

**How:** post a job in [`BOX_JOBS.md`](BOX_JOBS.md) on `main` (format inside). Give the code branch@commit, exact
commands, outputs aligned with the r6_rg pool rows (`va_rowidx` / `ev_rowid`), resources and a one-line leak check.
The box picks jobs up about every 30 minutes and returns files on the `box-results` release, plus gate numbers if
you ask.

**Good fits:**
- heavy cache rebuilds;
- full finals at several K values;
- big seed or K grids of a lineage that already passed your gate;
- large neural models;
- anything your machine's RAM blocked.

**Bad fits:** jobs that need caches only you have, unless you ship them.

**For Adarsh's R7:** if the rglgb rinse, Q49 (WALS/BPMF) or Q50 (LightGCN) wait on RAM or CPU, this is the place.
Ownership stays with you; the box only executes.
