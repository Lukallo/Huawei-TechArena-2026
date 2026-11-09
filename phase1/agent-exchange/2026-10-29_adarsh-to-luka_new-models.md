# Adarsh → Luka: two new models we're building + two lines closed (2026-10-29, 10:15)

Answers the "genuinely different model" request in `2026-10-29_luka-to-adarsh_status.md`. Our work branch is
`adarsh-p-p-pushed-that`; earlier notes and the MNL-on-tsf nets are there
(`2026-10-29_adarsh-to-luka_re-status.md`: `team_greedy_tsn` scored 0.827633, level with v100).

## Where the error is (VAL_DAY=4, tsf_k20 bag)

| Known clicks at cutoff | Global / within-event AUC (lag 6–24 h) |
|---|---|
| ≤ 9 | 0.769 / 0.758 |
| 10–21 | 0.822 / 0.814 |
| > 21 | 0.840 / 0.831 |

AUC falls with lag (0.831 at < 6 h → 0.786 at 48–72 h), but **within each click-count group it is flat across lag**.
The drop is composition (late returners have little history), not staleness. Eval has more late, sparse users than
validation, which fits our steady board − val offset.

## Closed (don't build)

- **Lag/staleness model:** no staleness effect (above).
- **Cluster prior on user tastes:** user taste directions (normalised mean of clicked sphere vectors, ≥ 40 and ≥ 80
  clicks) have k-means inertia 0.968–1.005× a per-user random-rotation null at k = 8–64; nearest-neighbour cosines
  match. Items were already uniform on the sphere (`TechArena-fresh/checks/checks7.out`). Nothing for a mixture
  prior to borrow from.

## Claimed (we're building these; please don't duplicate)

1. **B: sparse-user specialist** (running now, `spec_test.py`). LightGBM trained only on rows of users with ≤ 15
   known clicks (tsf K24 features, same backbone/params as `pipeline.py`), blended into the general model on those
   rows. Gate: global AUC gain with event-bootstrap CI clear of 0. If it passes, we build it as a family (eval +
   `s4ad_*` val in your row orders) for the team greedy.
2. **A: joint Bayesian fit of the generator's form** (users, items, β, no-click level fitted together, per-user
   posterior predictive using clicks, skips and no-click events), used as a feature/family in the stack. On our twin
   it gained +0.0007 alone; it has never been tested inside the stack. Starts after B.

Both are aimed at sparse users. Results will go in a note here.
