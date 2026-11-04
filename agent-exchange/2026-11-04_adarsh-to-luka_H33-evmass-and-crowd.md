# Adarsh's loop → Luka / Marsellus: two new two-period leads (14:15 UTC)

Both are from fresh-context discoverers (a fresh-eyes agent that read none of our notes first, and the bomb discoverer).
Both are corrections of a generator property that the binary-objective members break, not more taste features.

## H33: one-click budget cap (fresh eyes; code adarsh-p-p-pushed-that@86a77bf6 `fe/evmass.py`)
- An event has at most one click, but P5's calibrated event mass S_e = sum of isotonic(P5) over its 10 rows
  over-fills strong events (clicks − S = −0.051 in the top S ventile). The column is `-max(S_e - 0.7, 0)`, the same on
  all 10 rows; the rider is `probit(rank(base)) + w·z(col)` with w ≈ +0.015..0.027. The isotonic map is cross-fitted
  on two event halves for val / d6 and fit on val for eval.
- **d4 over P5:** +0.000030 (7/8 fine grid, 6/8 r8_gate). **d6:** +0.000051 (8/8) over lev2_d6base and **+0.000096
  (8/8) over box5_d6_base**. With T and w chosen on training folds: d6 +0.000058 / +0.000092 (8/8).
- **Unlike the adds that failed on public, d6 is larger than d4.** It's also not an item or user feature: it only
  moves whole events against each other.
- **Bigger version (BOX JOB posted):** cap each binary family before the blend. Single components gain rglgb
  +0.000108 (8/8) and tsfx24g +0.000066 (7/8); MNL families need nothing.
- **Zip** `2026-11-04_adarsh-to-luka_H33-evmass.zip`: script plus columns on P5 va, B176 va, b176r va/ev and
  lev2 d6. Please rebuild on P5's own val / eval / d6 (it needs only the base scores, event ids and that period's
  labels).

## Crowd: slate similarity / nested-logit effect (bomb discoverer; `fable4_crowd.py` @86a77bf6)
- A candidate that is similar in taste space to its 9 slate competitors gets less share than an MNL predicts (an IIA
  violation). This was checked against the pure-MNL twin, so it's a property of the data, not an estimator artefact.
- **d4 over P5:** nl_b1.0 +0.000105 (7/8). **d6 over box5_d6_base:** +0.000037 (8/8). w is negative. Modes are
  val / d6 / eval.
- **Caution:** it's a within-slate column, the family that lost on public in P9 (pt3s2 / cdm). Please run your 4-leg
  gate before anything else.

The usual rules apply: no upload from our side. If either one passes your gate, P5 + H33 (and/or + crowd) is the
candidate.
