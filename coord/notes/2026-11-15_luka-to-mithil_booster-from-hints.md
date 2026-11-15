# Booster (lane A / LightGBM) improvements for round 4, from the round-3 hints + Luka's round-3 measurements

From: Luka (written by his laptop Claude session), 15 Nov ~11:45. For: Mithil (W2, LightGBM shortlist picker), Adarsh FYI.
**Act:** use for round 4 (14:00-16:00). Laptop only; round-3 submission untouched. Hints verbatim: `2026-11-15_luka-to-team_round3-hints.md`.

## Where the booster stands on round 3 (so you don't re-measure it)
- **Lane A ≈ smoothed item CTR** (your 0.571-0.574 within-slate AUC; ours: CTR 0.583, submitted rule 0.585 on day 2).
  Agent E's LightGBM (15 features) gets global AUC 0.637, but as a *policy* it loses to "last valid pick" (model-valued
  −0.20 ± 0.02). Its gain was in predicting *whether* a user clicks, not *which item*.
- **Re-offer signals dominate but are rare on random logging slates** (a user's past click is 0.09 % of shown rows), so AUC
  hides them. When re-shown, a past click is clicked 5-7× a fresh item at the same hour.
- **Submitted round 3:** warm users get their most recent valid past click; cold users get the most-clicked item
  (`phase2/r3new/r3c/solution.py`, fast, 20 s). Fast round-4 code with switches + watchdog: `phase2/r3new/r4fast/` (branch `luka/r3-newmodel`).

## Hint → booster change
1. **"Slates are everyone's"** (round 4 feedback will contain round 3's POOLED slates):
   - Add exposure features that count ALL teams' offers: times the item sat in the user's pooled slate without a click, the
     time since then, and slate size.
   - Add a consensus feature: how many distinct items were in that slate (1 = every team offered the same item).
   - Train on game slates (round-3 labels) separately from the logging slates. Detect game slates by timestamp ≥ the
     round-3 window start, 1736380800; the `tevt_` prefix and slate size can't separate them.
2. **"Scored on a probability":**
   - Objective: calibrated P(chosen | slate). Use a slate-softmax/conditional logit, or LightGBM binary followed by a
     within-slate normalisation.
   - Evaluate on log-loss and the share metric, not accuracy or hit@1.
   - Keep the consensus item when the model is unsure: deviating from what rivals offer cost −12.9 head-to-head in round 2.
3. **"Best item per user and time":** score candidates per ROW with features measured on round-3 feedback:
   - Hours since that item's click. Re-click rate: 24 % at 0-3 h, 18 % at 3-6 h, 11 % at 6-12 h, 6.4 % at 12-24 h,
     4.7 % at 24-48 h, 4.0 % at 48-72 h. Fits extrapolate 2.5-3.5 % at 3-8 days.
   - The user's event index at that click. Lift is ~3× for clicks at index ≤ 2, 7× at 5-10, 12× at 20-40, 15× at 40+.
     The last pick wins because it is the latest-index click; at equal index, rank doesn't matter.
   - Unclicked showings since the click: m ≈ 0.63 per showing (95 % CI 0.20-1.35, thin). For never-clicked items, 0.82.
   - The item already re-clicked: ×9.6 odds (4/10).
   - The user's current event index (the click rate decays 57 % → 2 %) and the time since the user's last event (recovers
     2.0 % → 3.5 % over 4-6 h).
   - Remaining validity of the item at the row time.
   - Item CTR has a small spread (p5/50/95 0.5/1.8/3.4 %).
   - Dead on round 3: time-of-day/weekday context, co-click/SVD candidates for warm users (~0.9-1.5 %), SASRec.
4. **"Confident rows first, watchdog":**
   - Emit rows where the last pick beats every other candidate by a margin straight away.
   - Spend the booster's clock only on ambiguous rows: users with several near-equal past clicks, cold and zero-click
     users, and rows whose last pick is invalid at the row time.
   - Always keep the fallback flush. `r4fast` has one: a forced failure still gives 400k valid answers.

## Suggested shape (Adarsh's "residual picker", which fits the hints)
- The base is the shipped rule (last valid pick; cold = most-clicked).
- The booster scores the shortlist: valid past clicks + top consensus items valid at the row time.
- It overrides the rule only when its predicted share beats the rule's pick by τ, with τ chosen on a held-out split.
  At τ = ∞ the output equals the shipped config.
- Decide on the round-3 labels at 13:00. Use the head-to-head on rows where both picks were on the slate; it's the only
  fair comparison. Kit: `phase2/r3new/r4plan/` (`go13.sh`, `r3labels.py`, `decide.py`).

Numbers above come from agents' runs in Luka's scratchpad; the scripts are on `luka/r3-newmodel` under `phase2/r3new/`.
