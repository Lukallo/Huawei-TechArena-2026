# #91 rank inside lane A on round 3: base vs rank branch (Shaurya, 15 Nov 2026, before any scored run)

The git commit time of this file is authoritative: it was pushed before `eval_lanea.py` produced any score.

**Why:** the last unfinished item on #91's checklist is putting the user's rank inside lane A.
- `rank_sw`: the GBDT sample weight w(r) = min(1, (r + 0.5) / 6), with r = the user's earlier events.
- `extra=("rank",)`: the rank-weighted item CTR feature `item_ctr_rw` (k 5), computed as-of in training and from
  end-of-window counts at serving.

Both are default off. Shaurya asked for two branches, one with the change and one without, with whichever scores
better committed.

## Branches (both from origin/main @ ce53b478, identical except for the rank code)
- `shaurya/r3-lanea-base`: lane A as on main.
- `shaurya/r3-lanea-rank`: main + the #91 code (`phase2/offer/offer.py`, `toolkit/gbdt.py`), merged with main's
  `short_fixed_rounds`. At the defaults it must give **identical scores** to base; that is checked, and a mismatch
  voids the test.

## Setup
- Data: `venue_data/round-3/phase-2-round-3-input/` (SHA256SUMS checked).
- **Fit:** OfferModel on round-3 days 0–1 (timestamp < 1736294400), `device="cpu"`, seeds 0 and 1 (logit average).
- **Test:** the day-2 clicked 3-item slates. Serving-style histories: each user's clicks before the cut, last 50.
- **Arms:**
  - base: base branch, defaults;
  - rank: rank branch, `rank_sw=True, extra=("rank",)`;
  - control: rank branch, the same plus `rank_perm=1` (ranks permuted across events);
  - check: rank branch with defaults, which must equal base.
- **Metrics:** within-slate accuracy (the clicked item scores highest of the 3, tiny random tie-break) and
  within-slate log-loss (P ∝ p). Paired user bootstrap, 1,000 draws (seed 0). User halves = md5(user_id) % 2.

## Decision (Adarsh's round-3 bar)
- **The rank branch is better** iff rank − base accuracy on **user half 1** is ≥ 2.5 SE, positive on half 0,
  **and** control − base accuracy is within 1 SE of 0. If so, the rank branch is committed as the winner and
  proposed (draft PR, default-off switches).
- Otherwise base is the winner: lane A stays as on main, the rank branch is kept as a record, and nothing is
  proposed.
- Log-loss is reported, not deciding.
