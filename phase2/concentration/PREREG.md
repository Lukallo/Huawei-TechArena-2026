# Concentration / winner's-curse check for the appeal blend (executor for Adarsh, 14 Nov 2026, written BEFORE any run)

Question: PR #86 ships `logit(lane A p) + alpha * logit(item CTR)`. At alpha 1 the offers collapse onto a few items picked
for their high fit-window CTR. Do those items stay strong 2 days later (x_pred is ~1-2 days after feedback ends)?

## Setup
- Fit window: round-1 feedback 6 Jan only (t < 1736208000 = 7 Jan 00:00 UTC). Cut input built like
  phase2/dctr/make_cut_input.py, then venue/solution/prepare.py (PR #86 worktree) -> history.parquet, item_ids.json.
  Lane A = venue_offer.fit_model(hist, [], nI, seed), seeds 0,1,2, seed bag = mean of logits. 7 Jan is never read.
- Test: 8 Jan feedback (t >= 1736294400). Nothing from 8 Jan enters the fit, the CTR priors, the popularity list or the
  histories.
- Rows to offer: every 8 Jan event (user, timestamp) = 33,494 rows. History = the user's 6 Jan clicks, last 50.
- Candidates, as solution.py score_rows: model.candidates(h, 50) + the 10 most-clicked 6 Jan items (popularity), offer =
  argmax of the blend over candidates. Deviation: catalog validity windows cover only the round window (9 Jan on), so no
  validity filter is applied on 8 Jan (every fit-window item treated as valid).
- CTR priors from 6 Jan impressions (one per displayed item): plain = (clicks + 20 m)/(imps + 20), m = global CTR;
  decayed = phase2/dctr item_rates, tau 48 h, t_end = last 6 Jan timestamp.
- Settings: alpha {0, 0.5, 1} x {plain, dctr} (alpha 0 is one setting), plus alpha 1 dctr with an item-share cap
  c in {5%, 10%}.
- **Cap rule (exact):** N = number of rows to offer, cap = floor(c * N). Rows are processed in timestamp order
  (x_pred order). For each row, rank its candidates by the blend score (best first); offer the first candidate whose
  running count < cap; if every candidate is at the cap, offer the top one. Then add 1 to that item's count.

## Metrics
- V = realised 8 Jan CTR of the offered item, averaged over rows (offer-weighted): ctr8(i) = 8 Jan clicks of i /
  8 Jan impressions of i (raw). Rows whose item has no 8 Jan impression are dropped (coverage reported).
  SE: paired user bootstrap (1,000 reps over 8 Jan users; a rep reweights both the rows and the impressions/clicks that
  define ctr8). Reported as dV = V(setting) - V(alpha 0).
- Within-slate AUC on 8 Jan clicked slates (displayed items scored by the blend), paired user bootstrap vs alpha 0.
  (The cap does not change within-slate ranking: its AUC = alpha 1 dctr.)
- Distinct items offered, top-1 and top-10 item share of rows, 8 Jan impressions behind each offered item
  (offer-weighted median; share of rows whose item has < 20 8 Jan impressions = thin).
- Persistence: top 10 items by offer share at alpha 1 (plain and dctr): 6 Jan CTR, 8 Jan CTR, impressions, and their
  lift over that day's global CTR (CTR levels drift day to day). Retention = offer-weighted log-lift on 8 Jan /
  log-lift on 6 Jan.

## Decision bars (fixed now)
- A setting is "good" iff dV >= 2 SE above 0 AND its AUC is not below alpha 0's by more than 2 SE.
- **alpha 1 dctr** if it is good, retention >= 0.5, and its top-1 share <= 50%. If good and retention >= 0.5 but top-1 >
  50%, pick the cap variant instead when that cap is good and its dV is within 1 SE of alpha 1 dctr's (5% preferred
  over 10% when both qualify).
- Else a **cap** (5% before 10%) if good.
- Else **alpha 0.5** (dctr before plain) if good.
- Else **no change** (alpha 0). If retention < 0.5 for the alpha-1 top items, say "regresses hard" whatever dV says.
- Limits: one 2-day horizon, round-1 (organiser) slates not pooled-team slates, ~14 impressions per item per day, so
  per-item ctr8 is noisy; the bootstrap carries that noise.
