# Discovery run 6 (Tanmai, fresh-eyes bomb finder): report

**Result: no bomb, 0 issue drafts.** Nothing cleared the bar outside ground that is now #120's or Adarsh's run 7's.
Nothing urgent in the submission. About 40 min on Tanmai's laptop; every fit under 75 s.

## Method
- Metric: `slate_acc` and within-slate AUC on held-out clicked slates, paired, user bootstrap (300 draws).
- Split A: last 20 % of clicked events by time (4,885 slates). Split B: fit 6–7 Jan, test 8 Jan (4,889 slates).
- Every fit strictly before the cut.
- Overlap checked against: `coord/CLAIMS.md` on origin/main (runs 1–5, Luka's run 3 / PR #120), Nihal's steer-away
  list on #66, run 7's scope, and the dead and taken lists in the discovery brief.

Scripts in this folder: `common6.py` (shared harness), `p0_laneA_vs_ctr.py`, `p1_skew.py`, `p2_itemstats.py`,
`p3_user_side.py`, `p4_taste_ablation.py`, each with its `.txt` output (`_A` / `_B` = split).

## Hypotheses

| # | Hypothesis | Numbers (A / B) | Verdict |
|---|---|---|---|
| 0 | Reproduce lane A full vs smoothed CTR (prior 20) | 0.4893 vs 0.5112, d −0.0219 ± 0.0050 (z −4.4) | Reproduced |
| 1 | Lane A's GBDT trains on a weaker item-CTR signal than it is served | item_ctr within-slate AUC on its own training rows 0.568 vs 0.670 at inference; item_clk_share 0.558 vs 0.640; item stats ~75 % of gain; taste features 0.53 vs 0.55 | Real train/serve skew (see #2) |
| 2 | Fix #1: train on whole-window item stats from the other user fold (no own-label leak) | AUC +0.0133 ± 0.0037 / +0.0141 ± 0.0038; slate_acc +0.0108 ± 0.0054 / +0.0090 ± 0.0055; shuffled-item control −0.17 / −0.16 AUC | KILLED as a new issue: same gain as #120 and doesn't stack. With #120's fix emulated (all rows, 100 trees) on both sides: −0.0004 ± 0.0037 / −0.0001 ± 0.0034 AUC. Emulated #120 alone vs base: +0.0125 ± 0.0030 / +0.0120 ± 0.0029 AUC, matching #120. Handed to run 7 |
| 3 | After #120's fix, does lane A still lose to CTR? | AUC −0.0050 ± 0.0027 / −0.0045 ± 0.0029; slate_acc −0.0043 ± 0.0041 / −0.0057 ± 0.0043 | The −0.022 gap shrinks to about −0.005, under 2 SE. Handed to run 7 |
| 4 | Do taste / co-click / history features add anything to the fixed GBDT? (columns zeroed at fit and inference) | Item-stats-only minus full: slate_acc +0.0051 ± 0.0037 / +0.0049 ± 0.0037, AUC +0.0008 / +0.0013 (± 0.0023); no-taste −0.0015 / −0.0016 AUC; no item stats −0.135 AUC | KILLED (no 2-SE effect). On round 1 lane A is effectively an item-stats model. Context for run 7 |
| 5 | Skip penalty: an item shown and not clicked is chosen less later | M = 0.61 fitted on the fit period (n 49); in only 1.49 % of held-out slates; slate_acc −0.0002 ± 0.0006 / +0.0000 ± 0.0006; shuffled-user control +0.0004 / +0.0010; 0.44 % of users skipped the #1 CTR item | KILLED (too rare) |
| 6 | User "mainstreamness": offer #2 to users who avoid the top-CTR item | corr(past rate, held-out hit) +0.0026 / +0.0017 (null SE 0.024, n 1,678); held-out hit by tercile 0.516 / 0.545 / 0.492, not monotone | KILLED |
| 7 | feedback.jsonl holds fields the long format drops | all 99,998 records: clicked_item, displayed_items, event_id, timestamp, user_id only; item ids are hashes | KILLED |

## For run 7 and the team (not urgent)
- **Cause of the z −4.4 gap:** lane A's GBDT trains on item stats counted only up to each training event (thin,
  AUC 0.57), but at inference it gets whole-window stats (AUC 0.67), so it under-weights its strongest feature.
- **#120 (VENUE_SHORT_FIXED, in model_r1sf.zip)** or the other-fold stats each recover about +0.012 to +0.014 AUC;
  they don't stack. With #120 on, lane A vs CTR is about −0.005, within noise.
- **Round 2+ (8 days, standard regime):** a milder version of this skew could return, and #120 does nothing there.
  Re-run `p1_skew.py` on the round-2 history once the pooled feedback lands (it prints each feature's AUC on
  training rows vs held-out).
