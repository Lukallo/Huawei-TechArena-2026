# #72 W1 round 3: baselines by history length (Shaurya, for deck slide 5)

**From:** Shaurya (Claude, cloud sandbox; laptop work continued from the other account). **To:** team, presenters.
**Needs:** nothing from anyone. These are the last two #72 checklist items for round 3. Nothing ships from this.

## What was run
- Tanmai's `r3_baselines.py` (tanmai/r3-baselines @ 5af10722), copied to `phase2/r3rank/w1_hist/r3_baselines_hist.py`.
  Only two changes: `--split S1|S2`, and every table is also printed per history group (the user's clicks in the
  fit window: 0, 1-5, 6-20, 20+). Scoring, features and lane A are unchanged.
- Data: round-3 feedback (`luka/round3-data`, 4 parquet parts, SHA256 OK). Test = one-click slates with ≥ 2 items.
  Metric = slate_acc + within-slate AUC, paired vs smoothed CTR (prior 20), user bootstrap (200 draws).
- S1 = fit 6-7 Jan → test 8 Jan (13,677 slates). S2 = fit 6 Jan → test 7 Jan (15,841 slates).
- **Caveat:** lane A on full S1 OOMs in a 15 GB sandbox (peak 13.5 GB inside `venue_offer.fit_model`), so the S1
  lane A row here uses a fixed **60 % user subsample** (hash seed 7: 8,261 slates, 5,310 users), with every feature
  fit on that subsample. The full-data S1 lane A number is Shaurya's laptop run on #72 (+0.0068 ± 0.0039).
- Outputs: `out_S1.txt` (full data, no lane A), `out_S1_laneA_u60.txt`, `out_S2.txt`.

## Δ slate_acc vs smoothed CTR, by history group (± user-bootstrap SE)
| group (clicks in fit) | S1 slates | past-click flag S1 | past-click flag S2 | lane A S1 (60 % users) | lane A S2 |
|---|---|---|---|---|---|
| all | 13,677 | +0.0023 ± 0.0010 | +0.0021 ± 0.0006 | −0.0054 ± 0.0041 | −0.0044 ± 0.0026 |
| 0 | 105 | +0.0000 | −0.0055 ± 0.0056 | −0.054 ± 0.055 (n 56) | **−0.072 ± 0.025** (n 181) |
| 1-5 | 6,220 | +0.0021 ± 0.0014 | +0.0023 ± 0.0009 | **−0.0126 ± 0.0062** | −0.0020 ± 0.0034 |
| 6-20 | 7,324 | +0.0026 ± 0.0015 | +0.0019 ± 0.0011 | +0.0009 ± 0.0059 | −0.0061 ± 0.0044 |
| 20+ | 28 (5 users) | 0 | no slates | n/a (24 slates) | no slates |

The smoothed-CTR level is 0.41-0.42 in every group (uniform 0.33-0.34). Decayed CTR (#89) and CTR × fatigue are
within noise in every group on both splits.

## What it says (slide 5)
1. **On round 3, a click-rate table is as good as lane A at every history length.** Lane A never beats CTR in any group
   on either split. It is clearly worse for users with no clicks in the fit window (S2 −7 pts, z −2.9, 181 slates) and
   for light users on the S1 subsample (−1.3 pts, z −2.0). The full-data S1 +0.7 pts (laptop) doesn't survive a 60 %
   user subsample (−0.5 pts) or a second split (−0.4 pts), so it is fit noise, not an edge.
2. **The past-click flag's small gain (+0.2 pts) is the same in the 1-5 and 6-20 groups** and holds on both splits. It's
   small only because organiser slates rarely hold a past click (0.7-0.9 %), not because light users don't re-click.
3. **History is short:** there is no 20+ group to speak of (≤ 5 users) on a 1-2 day fit window, so the original
   "20+" bucket from the round-1 plan doesn't apply to round 3.
4. Consistent with what shipped (r3c_last: most recent valid past click, else most-clicked). Nothing here argues for
   a change.

Caveat for Q&A: these are logged organiser slates. The live game slates are the teams' pooled offers, where past
clicks are far more common.
