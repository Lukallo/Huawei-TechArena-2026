# phase2/policy: off-policy evaluation + capped assignment (red-team items 9 and 12)

Owner: winston (claim in `coord/CLAIMS.md`, PR #45). Pure numpy (+ scipy only in the tests). Nothing here imports
the market or a model, so it can ship inside a submission.

| File | What |
|---|---|
| `ope.py` | IPS, SNIPS, DM, DR, SNDR with standard errors and 95% CIs; bootstrap intervals; item-level propensities; cross-fitted Platt calibration of a reward model |
| `solver.py` | One offer per user, at most `cap[i]` users per item, maximum total value. Forward auction (gap to the optimum ≤ n·ε), greedy fallback, `strict` mode. `policy()` = INTERFACE `policy()` with a `cap` knob |
| `test_policy.py` | 34 checks, ~20 s: unbiasedness + CI coverage over 300 bandit replications, DR fixing a biased model, solver vs scipy's LP optimum, 100k × 50 timing |
| `validate_ope.py` | OPE vs exact counterfactuals in the practice market (needs a `marsellus/market-v3` checkout) |

```python
import ope, solver
mu = ope.item_propensity(arm_probs_logging, picks, logged_items)    # picks (K arms, n), item-level
pi = ope.item_propensity(np.eye(K)[k], picks, logged_items)         # target = arm k
est = ope.estimate_all(y, mu, pi, q_log, q_pi)                      # {IPS, SNIPS, DM, DR, SNDR}: Est(value, se, lo, hi, n, ess)
print(ope.table(est))

items, info = solver.solve(values, cand, cap=solver.cap_from_share(n_users, 0.02))   # <= 2% of users per item
items = solver.policy(scores, cand, rival_p, cap=500, lam=0.5)                       # INTERFACE policy() + cap
```

## OPE in the practice market (validate_ope.py, 9 Nov, market-v3 @ 9889759)
Round 1, logged with the stateless learner's own randomisation: arm 0 (lane A best) with probability 1 − ε, each of
the 5 arms ε/5. Truth for each arm: the same round replayed with that arm for every user. The market's noise is
keyed by (seed, round, user, item), so this is the exact counterfactual. 7 worlds (base, c0_hi, beta_lo, popbias,
h2_clones, h2_twin, v3_typed) × seeds 0–3, 2000 users, 1000 items, **1000 requests** (about the venue scale).

| ε | estimator | bias | RMSE | 95% CI coverage | picks the truly best arm | mean / worst regret |
|---|---|---|---|---|---|---|
| 0.1 | SNIPS | −0.011 | 0.058 | 0.90 | 46% | 0.014 / 0.077 |
| 0.1 | DR | −0.008 | 0.068 | 0.93 | 39% | 0.018 / 0.077 |
| 0.1 | SNDRc (calibrated) | −0.011 | 0.056 | 0.89 | 46% | 0.014 / 0.077 |
| 0.1 | DM (lane A p, no correction) | −0.035 | 0.058 | **0.03** | 71% | 0.003 / 0.024 |
| 0.3 | SNIPS | +0.003 | 0.031 | 0.99 | 64% | 0.007 / 0.047 |
| 0.3 | DR | +0.006 | 0.034 | 0.99 | 71% | 0.007 / 0.047 |
| 0.3 | SNDR | +0.004 | 0.030 | 0.99 | 68% | 0.006 / 0.047 |
| any | "keep arm 0" (no OPE) | | | | 71% | |

What this means for the venue:
- **The estimators are honest, but at ~1000 requests per round they can't rank the learner's arms.** At ε = 0.1,
  non-prior arms have RMSE 0.05–0.08. The true differences between arms are 0.02–0.06 in most worlds, and only
  0.10–0.21 against clones, a twin or popularity bias.
- **The best arm is pinned down; the alternatives are not.** RMSE is 0.004 for "best" (855 of 1000 rows offer its
  item) and 0.045–0.066 for the others.
- **Picking by any unbiased estimate is right 36–46% of the time (ε = 0.1) and 61–71% (ε = 0.3).** "Keep arm 0" is
  right 71% of the time. DM looks good only because lane A's p is highest for lane A's own pick, so DM always
  "chooses" arm 0. DM's level is off by −0.035 and its CIs are useless (coverage 0.03).
- **So the stateless learner's rule (switch only if better by > z·SE, z = 1, ≥ 30 rows) is the right shape.** Do not
  lower z. A switch on one round of data is justified only for big gaps (≥ 0.1, the clone/twin/popbias worlds).
- **DR doesn't beat SNIPS here.** Lane A's p barely separates the arms within a user. Calibrating it (DRc/SNDRc)
  helps a little. Use SNIPS or SNDR, and always print the SE.
- At ε = 0.1, SNIPS/SNDR intervals under-cover slightly (0.89–0.90; ESS ≈ 67); IPS/DR intervals are closer to 95%.
- **More data fixes it.** At n_req 5000 (4 worlds × 4 seeds, `results/OPE_n5000.md`), ε = 0.1 gives SNIPS RMSE 0.025
  and picks the best arm 88% of the time; ε = 0.3 gives RMSE 0.013–0.014 and 94%. Coverage is 0.96–0.99. RMSE
  scales about as 1/√(n·ε): to tell apart arms 0.03 apart (2 SE) you need about n·ε ≥ 1500 logged rows per round.
  For example, ε = 0.3 at 5000 requests, or pooling rounds.

Reproduce (CPU, ~4 min, 2 processes):
```bash
git worktree add ../mv3 origin/marsellus/market-v3
python phase2/policy/validate_ope.py --market-repo ../mv3 --worlds base,c0_hi,beta_lo,popbias --seeds 0,1,2,3 --eps 0.1,0.3 --out ope_a
python phase2/policy/validate_ope.py --market-repo ../mv3 --worlds h2_clones,h2_twin,v3_typed --seeds 0,1,2,3 --eps 0.1,0.3 --out ope_b
```

## Solver
- Small cases (400 users, 10 candidates, Zipf popularity, caps 5 and 12; 12 cases): **gap to scipy's LP optimum
  0.0000%** (mean and worst). Plain greedy by value is 5.95% below the optimum. A first Lagrangian/repair version
  was 0.87% below (2.2% worst); it was replaced by the auction.
- 100k users × 50 candidates, 20k items, cap 1% of users: **1.5 s**, 40 auction rounds, caps hold, no overflow.
- **Does a cap help the score?** (`cap_market_check.py`, `results/CAP.md`, seeds 0–3, 4 rounds, paired; EXPLORATORY,
  not pre-registered.) Lane A already spreads 1000 users over ~430 items, so caps ≥ 1% barely bind.

  | world | cap 0.2% (2 users/item) − lane A | cap 0.5% − lane A |
  |---|---|---|
  | base | −0.006 (4/4 seeds negative) | +0.002 |
  | B_crowd_bots | +0.019 (4/4 seeds) | +0.011 |
  | h2_clones | +0.012 (4/4) | +0.003 |
  | B_crowd_clones | +0.032 (4/4) | +0.009 |
  | h2_twin | +0.042 (4/4) | +0.012 |

  A tight cap breaks collisions with clone rivals (collisions drop from 1.00 to 0.69 against a twin) and avoids crowded
  items. It costs a little when rivals are plain bots. This is the same mechanism as `laneA_mask` (market-v3) and of
  the same size.
- **Pre-registered confirm on top of laneA_mask** (`PREREG_cap.md`, seeds 4–7, `results/CAP_confirm.md`): **FAIL at
  both levels.**
  - Cap 0.2%: +0.011 to +0.030 in all 4 clone/crowd worlds (16/16 seed differences positive; every world passes).
    It fails the base guard: −0.0066 against a limit of −0.003 (3/4 seeds negative). v3_full −0.002.
  - Cap 0.5%: passes only B_crowd_bots (1/4); base +0.0005, v3_full +0.003.
  - **Reading:** masking already takes part of the clone gain. A tight cap adds +0.01 to +0.03 against clones and
    crowding, but costs ~0.007 in an ordinary world. So it's **not a default**. As a switch rule it would need a
    reliable clone detector (release=all showing rivals on our best item), which this test didn't cover. Not
    adopted; the solver stays available.
