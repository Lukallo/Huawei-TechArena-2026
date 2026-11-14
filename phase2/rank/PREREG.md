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

## Result (RESULT_r1.txt): VOID by rule 3
The run was committed after this file. The harness reproduces #86: lane A AUC 0.6530 (#86: 0.6531), R20 0.6698
(0.6698), on the same 4,983 held-out clicked slates.

| slate_acc | delta | z | rule |
|---|---|---|---|
| Bw − A | +0.0253 ± 0.0047 | +5.4 | rule 1 bar (+0.010, > 2 SE) met on the numbers |
| Bw − B1 | +0.0093 ± 0.0042 | +2.2 | rule 2 (> 2 SE) met on the numbers (AUC +0.0107 ± 0.0029, z 3.7) |
| **Rw_perm − R5** | **−0.0045 ± 0.0044** | **−1.02** | **rule 3 (within 0 ± 1 SE) missed by 0.02 SE → rules 1–2 void** |

By the rules above this is **not a pass**. Nothing ships from it.

### Reading, post hoc (written after seeing the result; not a decision)
- The control fails on the side expected from noise, not from leakage. Random weights cut the counts' effective
  sample size, so a permuted-weight CTR should be a little *worse* than an unweighted one, not equal. Rule 3 asked
  for 0 ± 1 SE without allowing for that. `Bw_perm − B1` (−0.0112 ± 0.0037) points the same way.
- The rank ordering does the work: `Rw` 0.5230 vs `Rw_perm` 0.5015 slate_acc (+0.0215; no paired SE printed).
  Rank weighting also beats #86's CTR alone (`Rw − R20` +0.0118 ± 0.0048, z 2.4) and in the blend.
- Proposed confirmation, **to be pre-registered before it runs** if Adarsh or Luka want it: an independent split
  (#91's split A, fit the first 80 % / test the last 20 %), with the control defined as `Rw − mean over 20
  permuted-rank draws` (must be > 2 SE), plus the same rules 1–2.
