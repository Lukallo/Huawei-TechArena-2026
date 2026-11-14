# #91 rank-weighted item CTR on held-out round-1 slates (Shaurya, 14 Nov 2026, written before any result)

The git commit time of this file is authoritative: it was pushed before `eval_rank.py` was run.

**Why:** #91 found that a user's click selectivity rises with their rank r (the number of slates they've been shown so
far). Clicks at low rank carry little information about the item. Weighting each impression and click by
`w(r) = min(1, (r + 0.5) / 6)` should give a better item CTR. #86 (marsellus) already gated a blend
`logit(lane A) + 1.0 * logit(smoothed CTR)` for round 2, so the useful question is whether rank weighting improves
that CTR, as well as lane A alone.

## Setup (the same split and path as #86 `phase2/appeal/PREREG.md`, so the numbers are comparable)
- Fit: round-1 input feedback with timestamp < 1736294400 (6–7 Jan), through the real path (`prepare.py` →
  `venue_offer.fit_model`, lane A defaults), seeds 0, 1, 2 (seed bag = mean of logits).
- Held out: the 8 Jan clicked slates. Histories = clicks before 8 Jan, last 50, as served.
- `r` = the user's earlier events in the full round-1 input feedback, ordered by (timestamp, event_id). Past events
  only, so it is known at offer time. Item counts come from the fit window only.

## Scores per displayed item
| name | score |
|---|---|
| `A` | lane A p(click), seed bag |
| `R20` | smoothed CTR (clicks + 20 m) / (imps + 20), #86's |
| `R5` | smoothed CTR, k = 5, unweighted |
| `Rw` | rank-weighted smoothed CTR, k = 5: every impression and click weighted by w(r) |
| `Rw_perm` | as `Rw`, with r permuted across the fit events (control) |
| `B1` | logit A + logit R20 (#86's decision) |
| `Bw` | logit A + logit Rw |
| `Bw_perm` | logit A + logit Rw_perm |

## Metrics
- Primary: **slate_acc**, the share of held-out clicked slates whose clicked item scores highest among the shown items
  (random tie-break, seed 0).
- Secondary: within-slate AUC (#86's metric).
- Paired user bootstrap, 1,000 draws, seed 0.

## Decision rules (slate_acc)
1. **#91's bar, vs lane A as built:** PASS iff `Bw − A ≥ +0.010` and `> 2 SE`.
2. **Ship decision, vs #86:** propose replacing #86's CTR with the rank-weighted CTR iff `Bw − B1 > 2 SE`. Between
   0 and 2 SE: no change (#86 stays as gated). Below 0: the weighting hurts in the blend; report it.
3. **Control:** `Rw_perm − R5` must be within 0 ± 1 SE. If not, rules 1–2 are void: something other than the rank
   ordering would be doing the work.
4. Reported, not deciding: `Rw − R20`, `Rw − R5`, `Rw − A`, and the same comparisons by AUC.

## Descriptive (not deciding)
`rank_table.py` reproduces #91's tables on the round-1 input: click rate by rank, and cross-fit slate_acc of item CTR
by rank bin.

## Not in this pre-registration
The in-model changes (rank-weighted `clk` / `imp` / `iclk` features, a `user_rank` feature, a `w(r)` sample weight in
lane A) get their own pre-registration, written after the result above and before they are run.
