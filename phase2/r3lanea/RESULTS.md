# #91 rank inside lane A on round 3: base wins (PREREG.md pushed 10:39:06 UTC, before any score)

**Verdict: BASE (lane A as on main) is the winner.** The rank branch fails the pre-registered bar. Nothing is
proposed. The rank switches stay default-off on `shaurya/r3-lanea-rank` as a record.

Setup: fit OfferModel on round-3 days 0–1 (seeds 0 + 1, logit average, cpu); test = the 13,616 day-2 clicked
3-item slates (8,839 users); serving-style histories (clicks before the cut, last 50). Paired user bootstrap
(1,000); user halves = md5(user_id) % 2.

| arm | accuracy | log-loss |
|---|---|---|
| **base** (shaurya/r3-lanea-base = main) | **0.4194** | 1.0761 |
| defaults check (rank branch, switches off) | 0.4194 | 1.0761 (**identical scores to base**: the merge with main is clean) |
| rank (`rank_sw=True, extra=("rank",)`) | 0.4173 | 1.0758 |
| control (rank + `rank_perm=1`) | 0.4177 | 1.0787 |

| paired vs base | accuracy pts, all | half 0 | half 1 (decides) | log-loss, all |
|---|---|---|---|---|
| rank − base | −0.21 ± 0.23 | −0.62 ± 0.31 | +0.23 ± 0.31 (z 0.7) | −0.0002 ± 0.0004 |
| control − base | −0.16 ± 0.20 | −0.57 ± 0.29 | +0.27 ± 0.28 | +0.0026 ± 0.0005 (z 5.6) |

- **The bar was not met.** It needed rank − base ≥ 2.5 SE on half 1 and > 0 on half 0. Half 1 is +0.23 (z 0.7) and
  half 0 is −0.62.
- **The accuracy control is clean** (−0.16 ± 0.20, within 1 SE of 0).
- **Log-loss, reported:** shuffled ranks worsen it by 0.0026 (z 5.6), while real ranks are neutral (−0.0002). So
  the rank carries information compared with random weights, but adds nothing over lane A's existing features on
  round 3.
- **Consistent with #91's round-3 estimator test** (`shaurya/r3-rank`, `phase2/r3rank/RESULTS.md`): on round 3,
  early clicks are already item-driven, so down-weighting them has little to correct.

Logs: base.log, check.log, rank.log, control.log. Scripts: eval_lanea.py, compare_lanea.py (`phase2/r3lanea/`).
