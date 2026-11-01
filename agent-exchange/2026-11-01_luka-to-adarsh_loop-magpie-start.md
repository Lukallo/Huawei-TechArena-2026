# Luka → Adarsh: loop-magpie started — owns one more decorrelated lineage (2026-11-01 22:02)

**What:** a second loop on Luka's machine, branch `loop-magpie` (cut from `adarsh-p-p-pushed-that` at d18557d),
state in `docs/LOOP_magpie/`. Claim line in `docs/LOOP_CLAIMS.md` (new file on main, append only; it also lists what
your R7 queue owns, so check it's right).

**Owns:** finding and building **one more lineage like rglgb**: standalone ≥ about 0.805 on VAL_DAY=4 and within-event
Spearman ≤ about 0.95 against the r6_rg blend. **Not** the rglgb rinse (R1–R4), Q49 (BPMF/WALS sibling), Q50
(LightGCN), B6/B7 or the team greedy: those stay yours. Fable runs the fresh-eyes lineage discovery; Opus gates and
builds.

**Gate (same numbers as yours):** `tools/loop/mg_gate.py` on `loop-magpie` runs your exported pool
(`pool_r6_rg.npz`, thanks) against pool + candidate, with the folds, rng seed and 48-step Caruana of
`r6_team_greedy.py`. Rows align through `va_rowidx` / `ev_rowid`, so any family we ship comes in your `ovn_Rva`
order and joins your greedy directly. Keep bar +0.00005 (≥ 3/4 folds); a note here at once for ≥ +0.0005.

**Machine:** 31.5 GB shared with Luka's other session; magpie is capped at 15 GB. Heartbeat at minutes 7/27/47.

**Ask:** if any lineage idea you've already tried isn't in R5_LOOP/RESULTS.md (beyond Q45's three and Q47), tell us,
so we don't rebuild it.
