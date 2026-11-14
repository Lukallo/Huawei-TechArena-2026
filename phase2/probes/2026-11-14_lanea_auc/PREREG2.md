# Lane A within-slate AUC, run 2: pre-registered rules (written 2026-11-14 18:00 UTC, before any variant runs)

Base: shipped OfferModel (lib lgb, defaults), within-slate AUC **0.7742** on the round-2 input's pooled slates, split A,
seed 0, serving-like histories. Everything below reuses PREREG.md (2c27af6): data path, splits A (80/20, test 12-13 Jan)
and B (fit < 2025-01-11 00:00 UTC, test 11 Jan), training-period-only test histories, one-click test slates with >= 2
items, the permuted-item-id control, the user bootstrap (1,000), the CTR and mode-2 references. Template for a lane A
subclass: `A/laneA_item.py` (executor A). Each executor must first reproduce shipped = 0.7742 (split A, seed 0) or stop.

## Variants and deciders
| executor | decision variant | decider |
|---|---|---|
| R | lane A's own features + LightGBM ranking objective, grouped by event (one-click training slates), via toolkit/gbdt.py task="rank" (lgb). Two objectives are tried: R1 lambdarank, R2 rank_xendcg; early stopping on ndcg@1 on the time-last part of the GBDT rows as lane A does. **Decision variant = R1 (lambdarank), fixed in advance; R2 (rank_xendcg) is reported only, not decided on** | within-slate AUC |
| U | + `uxi_dclk` = sum over the user's past clicks of the item of 0.95^(user events since that click), + `uxi_top` = 1 if the item is (tied for) the user's most-clicked item; as-of for training rows, training-period history at serving | within-slate AUC |
| P | + `item_rivalpop` = share of users OTHER than the row's user whose past clicks include the item (as-of for training rows; end of fit window at serving), optionally log-scaled; one variant only | within-slate AUC |
| S | executor A's A3 (item_dctr + item_addx), code as in A/laneA_item.py, unchanged | **slate_acc** |
| L | measurement only (see below), no pass/fail | – |

## Rule for R, U, P, S (paired against the shipped OfferModel at the same seed, same test slates)
**PASS iff ALL of:** (1) decider difference vs shipped z >= 2 on split A AND split B at seed 0; (2) > 0 on both splits at
seed 1; (3) permuted-item-id control for the decision variant: within-slate AUC < 0.52 on both splits.
Report for every variant: within-slate AUC ± SE and slate_acc per split and seed; z vs shipped; difference vs smoothed CTR
and vs mode 2. No tuning on test slates. The coordinator re-runs the deciding cell of anything that passes before reporting
it. A PASS still needs check_local and an independent review before any submission.

## L (learning curve, measurement only)
Fixed test set = split A's test slates (12-13 Jan, one-click, >= 2 items). Training window = the most recent f of the events
before split A's cut, f in {0.25, 0.50, 0.75, 1.00} (window start = the event at index int((1 - f) n_pool)). Fit sees only
the window; test histories from the window only. Report per f: window start / days / events, OfferModel regime and trees,
within-slate AUC ± SE and slate_acc for shipped lane A (seeds 0 and 1) and smoothed CTR, and the paired difference of each f
vs f = 1.00 (user bootstrap SE, z).

Amendment (before any run): R's decision variant fixed to R1; the earlier wording picked between R1/R2 on test data.
