# Pre-registration: did round 2's rival mode beat plain mode 2? (written before the round-2 labels)

From: Nihal (nihal), 14 Nov 2026 ~17:58 UTC (commit time is the record), before any round-2 labels exist. For: Luka, Adarsh (round-3 decision).
Claim line 18:00 (written ~17:56). Follows discovery run 9 (`2026-11-14_nihal-to-team_discovery-run-9.md`), which could not confirm full
mode 4 against mode 2 on round-1 labels. Our final round-2 submission is `model_r2riv` (mode 4, `br_mode` rival).

## What is being compared
- **A (played):** `venue_data/round-2/r2_ours_submitted_model_r2riv.csv` (luka/round1-labels fa208d99).
- **B (not played):** mode 2 = `bestresp.pick(..., mode='shipped')` on the round-2 input, with own_prev = our
  round-1 offers. Cold rows keep A's item. Computed ~17:57 (laptop: `work/r2prep/r2_mode2.csv`, `make_mode2.py`).
- **They differ on 2,098 rows** (2.8 % of rows; 174 users; 147 distinct switch items). A equals mode 2 on 96.6 % of
  warm rows. So the most rival mode can move the round-2 score is a few tenths of a point. This test is about which
  rule to use in round 3, not about round 2's score.

## Metric and rule (one run, `work/r2prep/eval_ab.py`, user bootstrap, 1,000 draws, seed 0)
Count only rows where A ≠ B and the pooled slate got a click. Match rows to label events by user_id + timestamp.
Cut the labels to round 2's `round_config.json` window.
- **Primary (P):** rows where B's item was **also** on the slate (a rival offered it): P(pick = A) − P(pick = B).
  A is always on the slate because we played it. So this is the only subset where both outcomes are observed.
- **Decision:** P > +2 SE → rival mode better than mode 2 (keep it for round 3). P < −2 SE → worse (go back to mode 2
  or rethink mode 4). Otherwise INCONCLUSIVE (keep whatever is simpler and safer).
- **Reported only:** LB (B off-slate counted 0; biased toward A, since A is always on the slate); REF (A vs a random
  other slate item, a floor); pick rates; B's on-slate share.
- **Power, stated in advance:** about 2,098 differing rows × ~0.42 click rate ≈ 880 clicked rows, and fewer where B is
  also on the slate. Expect an SE of roughly 3–5 points, so only a large difference will be called.

## Script check (no round-2 data used)
On round 1, with A = our submitted `r1sf` and B = the v2.1 build: P = +11.97 ± 1.24 (z 9.7, n 7,913), LB
+20.12 ± 0.66, REF +4.92 ± 0.77 → A BETTER. That matches the round-1 review (v2.1 offers were worse, adj 0.73 vs 1.00).

## Run at labels time (with the #85 round-2 review)
```bash
python -I work/r2prep/eval_ab.py venue_data/round-2/phase-2-round-2-input <round-2 labels csv> \
    venue_data/round-2/r2_ours_submitted_model_r2riv.csv work/r2prep/r2_mode2.csv
```

## Amendment 1 (~18:30 UTC, before any round-2 labels): A is the final submitted zip
Luka on #127 (18:22): the final round-2 submission is **`model_r2ad.zip`** (adarsh/r3-combined 1374aaf +
`{reoffer_recent 4, br_mode rival, br_rival_thr 0.7, tie_decay 0.95, alt_hits}`), not `model_r2riv`. So **A =
`venue_data/round-2/r2_ours_submitted_model_r2ad.csv`** (Luka will commit it to PR #122). B (mode 2) and the metric,
rule, SE and seed are unchanged. The differing-row count will be recomputed on the r2ad file and stated here before the
labels are read. Note that A now bundles several switches (rival mode, threshold 0.7, tie_decay, alt_hits), so the test
reads as "final submission vs plain mode 2" on the rows where they differ, not "rival mode alone".

## Amendment 1 count (~18:53 UTC, still before any round-2 labels)
`r2_ours_submitted_model_r2ad.csv` (luka/round1-labels) vs B (mode 2; cold rows take r2riv's cold item): they differ on
**3,736 rows** (5.0 %), 333 users, 191 distinct items. (r2ad vs r2riv: 1,744 rows; those include alt_hits on cold rows,
so the A ≠ B rows now mix warm switches with cold alt_hits rows. Section counts get reported separately at run time.)
Run: `python -I eval_ab.py venue_data/round-2/phase-2-round-2-input <labels> r2_ours_submitted_model_r2ad.csv r2_mode2.csv`.
