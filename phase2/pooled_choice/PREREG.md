# #95 L1 stage 2: choice model on pooled slates (Adarsh + Claude agent, written 14 Nov 2026 ~13:15 UTC, before any real-data run)

Stage 1 (Nihal, origin/nihal/choice 25db44f2) is DEAD: lambdarank on 3-item round-1 slates was -0.0143 +- 0.0038
within-slate AUC vs decayed CTR alone, and stopped at iteration 2. Stage 2 is a different setup, fixed here before
any pooled data is seen:

- data: POOLED slates (every team's offer for the event + the user's pick), from the round-1 labels onward;
- model: conditional logit (softmax over the slate items of each event, a LightGBM custom objective) with
  **decayed CTR as a fixed offset** (`init_score = k * log dctr`, k fitted by 1-D conditional logit on train), so the
  trees only learn residuals over dctr; early stopping on held-out conditional log-likelihood (not ndcg@1);
- training data: several days (every pooled day before the test cut), with per-day as-of features.

Nothing below is changed after a real-data result. One result per pre-registration: a re-run with any change needs
a new version of this file committed first.

## Data and splits
- Inputs: `make_pooled.py` per-event tables. HISTORY = the round's input feedback (stats only). POOLED = the
  labels (train/test events). Stats for an event on UTC day d use every history + pooled row with timestamp < d 00:00
  (as-of; never the event's own day). No lane A score as a feature (fit on the same days).
- Split by time: the pooled UTC days sorted; TEST = the last ceil(0.4 x n_days) days, TRAIN = the days before.
  Early stopping on the last 25 % of TRAIN events by time. Only events with a pick (clicked_item in the slate) are
  trained / scored: a no-click event has no winner, and offline we can't observe how our offer changes the no-click
  probability (stated limitation).
- Select / confirm halves: `toolkit.valid.halves(user_id, valid.SPLIT_SEED)` on the TEST users.
- Bag: model seeds 0, 1, 2 (bagging 0.8, feature_fraction 0.9); the bag (margins averaged) is what would ship;
  between-fit variance enters the SE (as phase2/offer/gate_policy.py).

## Features per (event, slate item), as-of the event's day
item: smoothed CTR (n 20), decayed CTR (tau 48 h, n 20, #89), log1p impressions, log1p clicks, log1p decayed
impressions (how often teams offer it lately: the rival-overlap structure), mean past multiplicity (teams offering
it in one slate; 1 if the slates collapse duplicates), hours since first seen; user: log1p clicks, log1p impressions
(user rank, #91); event: distinct slate size (a stratum; only enters through interactions). NOT used: the item's
multiplicity in the CURRENT slate (rivals' current offers are unknown when we serve), slate position, item id.

## Scorers (each picks ONE item of the pooled slate; tie = uniform over the argmax set)
- `DCTR`: decayed CTR alone.
- `LANEA`: lane A as shipped. If `--lanea-scores` (event_id,item,score over slate items) is given: lane A's argmax
  within the slate (clean). Else lane A's REALISED offer from `--ours` (rowid,itemID via nihal/dump_preds.py).
- `CHOICE`: conditional logit without the offset.
- `BLEND` (the lever): conditional logit with the dctr offset (score = offset + trees).
- `CONTROL`: BLEND trained on shuffled labels: each training event's pick redrawn from the baseline model
  p(i) ~ dctr_i^k, so the labels carry the dctr signal and nothing else; a gain over DCTR would be manufactured.

## Metric
Primary: **paired chosen rate of the pick** over held-out clicked pooled events: win_e(s) = 1 if scorer s's pick is
the item the user chose (1/|argmax| on ties). Delta = mean_e win(BLEND) - win(comparator). Because the observed slate
also contains our realised offer, a pick other than ours competes with it, so the observed win of a different pick
UNDER-states its counterfactual win (conservative for the lever) except vs DCTR, which has the same choice set.
Secondary: within-slate AUC (chosen vs each other slate item, per-user sums). Reported only: all-events rate (no-click
events count 0), per slate-size bin, CHOICE.
SE: user bootstrap (1,000 reps, multinomial over test users), SE_total = sqrt(SE_users^2 + Var_j(d_j) / 3) with d_j
the paired delta of seed member j.

## Decision (one verdict)
**PASS iff all of:**
1. BLEND - DCTR >= +0.005 and >= 2 SE_total (full test set);
2. BLEND - DCTR > 0 with P(better) >= 0.85 in BOTH the select and the confirm half;
3. BLEND - LANEA >= +0.005 and >= 2 SE_total, when LANEA exists (else marked n/a, and the PASS is "vs dctr only");
4. CONTROL - DCTR <= 2 SE_total (the harness does not manufacture a gain from shuffled picks).
Otherwise FAIL. AUC never overrides the chosen-rate verdict (toolkit/valid.py's Phase 2 rule).

## What happens with the result
- PASS: ship as a **re-ranker of lane A's top-K candidates** (score = k log dctr + trees, same features as-of the
  row's time), behind a switch in solution.py SETTINGS (`POOLED_CHOICE`, **default off**), only after the paired
  check, check_local and a review. The switch is flipped by the coordinator, not by this lane.
- FAIL: note it on #95 with the numbers; no venue change.

## Amendment (13:18 UTC, after the first SYNTHETIC run, before any real pooled data)
The control was first "pick moved to a uniformly random slate item". With the dctr offset, the trees then learn to
undo the offset (uniform picks say dctr is useless), so CONTROL landed at -0.18 vs DCTR on the planted world: it
passed rule 4 but tested nothing. It is now the baseline-redrawn picks above (about 0 on every synthetic world).
Nothing else changed. Power at the bar: SE_total was 0.0041 with 6.7k held-out clicked events and 0.0025 with 16.6k,
so on one round of ~75k rows (~25 % clicked, ~7.5k clicked test events) the bar needs a true gain of about +0.008.

## Synthetic validation (done before the labels; results in RESULT_synth.txt)
`synth_pooled.py` plants a choice driven by item quality, user rank x rival-offer propensity (active users prefer
items rivals rarely offer) and a no-click option; `--null` makes picks uniform within the slate. Expected: PLANTED ->
BLEND - DCTR clearly > 0; NULL -> about 0 (|z| < 2), CONTROL about 0 on both.
