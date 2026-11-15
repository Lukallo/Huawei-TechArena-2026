# #91 on round 3: selectivity by impression count, and rank-weighted item CTR (Shaurya, 15 Nov 2026, before any scored run)

The git commit time of this file is authoritative: it was pushed before `rank3.py` was run on the test day.

**Why:** #91 (rounds 1–2) found that a user's click rate falls and their selectivity rises with the number of slates
they've been shown, and that weighting item CTR by that rank improved held-out slate accuracy. Adarsh reopened
#91 for round 3 (`coord/notes/2026-11-15_adarsh-to-team_round3-new-world.md`). The round-3 feedback is 2.0M
organiser 3-item slates over 6–8 Jan, with no game history, which is the format #91's original finding came from.
Item CTR matters most for the 14.6 % of `x_pred` users with no clicks (workstream W3, Anish). These numbers are for
W3 and W2 (lane A, Mithil). Analysis only.

## Data
`venue_data/round-3/phase-2-round-3-input/` (branch `luka/round3-data`; SHA256SUMS checked). The four
`feedback_long.part*of4.parquet` files are concatenated. 1,999,900 events: day 0 (6 Jan) 666,076, day 1
666,752, day 2 667,072. 109,047 clicked.

## Definitions
- **Rank** `r` = the user's earlier events in the feedback, ordered by (timestamp, event_id). It uses past events
  only.
- **User half** = `int(md5(user_id), 16) % 2` (as in `night-shaurya` r3).

## 1. Descriptive (reported, not deciding)
- P(click per slate) by rank bin {0, 1, 2–3, 4–9, 10–19, 20–49, 50–99, 100+}.
- Within-slate accuracy of cross-fit item CTR (5 user folds) by the same bins. The #91 fact: does the click become
  more item-driven as the rank grows?

## 2. Estimator test (the decision)
- **Fit:** events on days 0–1 (timestamp < 1736294400). **Test:** day-2 clicked 3-item slates.
- **Scores per shown item, from the fit window only:**

| name | score |
|---|---|
| `R` | plain smoothed CTR, (clicks + 20 g) / (shows + 20), g = global rate |
| `Rd` | decayed CTR (#89): every show and click weighted exp(−(t_end − t) / 48 h), k 20 |
| `Rsq` | event-index weighted CTR, weight sqrt(r + 1) (discovery run 7's best, #105), k 20 |
| `Rw6`, `Rw20`, `Rw50` | rank-weighted CTR (#91), weight min(1, (r + 0.5) / R0), k 5 |
| `Rw_perm` | the selected `Rw`, with r permuted across fit events (mean of 5 permutations, seeds 1–5) |

- **Metrics on day-2 clicked slates:**
  - **within-slate accuracy:** the clicked item has the highest score among the shown items, random tie-break
    (seed 0);
  - **within-slate log-loss:** P(i) ∝ score_i over the shown items.
  - Paired user bootstrap, 1,000 draws (seed 0).
  - Reported for all users, and for **cold-like users**: users with 0 clicks in the fit window, the W3 segment.
- **Selection:** pick the best of `Rw6` / `Rw20` / `Rw50` by accuracy on user half 0. Report every one.
- **Decision** (Adarsh's round-3 bar):
  - **PASS:** the selected `Rw` − `R` on **user half 1** is ≥ 2.5 SE on accuracy, positive on half 0 too, and
    `Rw_perm` − `R` is within 1 SE of 0.
  - **Reported head-to-heads:** `Rw` vs `Rd`, `Rw` vs `Rsq`, and the same on cold-like users. A PASS is
    useful to W3 only if `Rw` also beats `Rsq`, since that is the current best event-index weight.
