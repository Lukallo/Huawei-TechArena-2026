# Jury presentation skeleton (STATE §3.5)

Target: **8 slides, ~7 min plus Q&A.** The presenter owns this file and fills each `[ON SITE]` slot during the rounds.
Rule: every number on a slide has a source (a log, the scores table or the ledger). No number is typed from memory.

| # | Slide | Content | Source |
|---|---|---|---|
| 1 | Problem as we understood it | The task, the metric and the time limit in one sentence each. Our framing (e.g. a choice model: users pick one of K offers or none) | Round sheets `[ON SITE]` |
| 2 | Approach in one picture | Pipeline: data → features → models (GBDT + slate net) → blend → anytime inference | `toolkit/` |
| 3 | **Validation discipline** (our differentiator) | Pre-registration, paired control, select / confirm halves, noise cost. "Nothing shipped without passing the gate." Count of ideas tried vs kept | `ledger.jsonl` (`valid.gate` writes it) |
| 4 | Results across rounds | One table: round, local score, predicted external, actual external, rank. Plus the transfer factor we fitted | Scores table `[ON SITE]` |
| 5 | **Inference under a time limit** | Cheapest model first, upgraded in chunks, so the output is valid at any cut-off. Score vs runtime curve; rows per stage at the limit | `anytime` JSON reports, rehearsal curve |
| 6 | What worked, what didn't | Top 2 kept ideas with their gains; top 2 failed ideas and why. Honest negatives build credibility | Ledger |
| 7 | What we learned about the simulator | e.g. isotropic tastes, the value of a click vs a no-click, the exposure taxonomy (only if re-confirmed on site) | Phase 1 facts + on-site checks |
| 8 | Next steps and team | What we'd do with another day; who did what | — |

**Q&A prep (likely questions):**
- *Why not one big neural model?* Under a time limit, a blend of fast models degrades gracefully. In Phase 1 a single
  hero model scored 0.0022 below the blend.
- *How do you know a gain is real?* Paired bootstrap by group on two halves, plus a measured noise cost.
- *What if the time limit hits?* Every row already has a prediction from stage 0. Show the rows-per-stage report.
- *How did you use AI tools?* On laptops only, for code generation and diagnostics. Humans typed every VM command, as the rules require.

**Phase 1 facts usable on slides (sourced):** public 0.832914 (#17), qualified for the top 15 (private split);
blend vs hero +0.0022; transfer val-backed ≈ 0.9 vs later-cut-only ≈ 0 (STATE §1, §4; lessons file).
