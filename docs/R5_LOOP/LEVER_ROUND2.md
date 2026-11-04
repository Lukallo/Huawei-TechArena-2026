# LEVER round 2: running list (4 Nov, started 12:45 UTC, hand-in 19:30 UTC)

**Base = P5** (`data/r8/box2_PROBE_P5_va.npy`, val 0.81935). A lever counts only if it passes BOTH legs:
- **val leg:** P5 base, pool `va_rowidx` order, cut C4 = 1737676800.
- **d6 leg:** columns rebuilt at C6 = 1737849600 on `box5_d6_rows` (351,380 rows, 35,138 events, box-results-3).
  No P5/P7 day-6 file exists on box-results-3 or box-candidates, so I built a **local day-6 base**
  (`data/r8/d6/lev2_d6base.npy`, AUC 0.83936): equal-weight mean of probit(rank) of the 15 R171 C6 members on
  box-results-3 (rgxg6, i2c_r18gb1, rglgb, rggen, k24g6, 3x mnlx, r95clogit, r18_k20g6, r18j40dk16s4, j26k20a,
  j26k24r18gs4, mnlx_g6k20s23, r84s4; mean pairwise corr 0.968), standardised, plus P5's offsets at their shipped g:
  0.07 z(f24 C6, magpie frame) + 0.02 z(R102 C6) + 0.034 z(W6b d6, wolf). Corr with box5_d6_base 0.989.
  Builder: scratchpad `lev2/mkbase6.py`.

Gate (both legs, same code, scratchpad `lev2/g2.py`, log `lev2/gates.log`): rider = `probit(rank(base)) + w*z(col)`,
family = `(1-w) probit-rank(base) + w probit-rank(col)`; w by grid (+-0.0025..0.25 log grid, then refined) on 3
training event folds, scored on the 4th; 4 folds x seeds {7, 11} = 8 deltas per leg.
**Pass = val >= 7/8 positive AND d6 mean positive.**
Harness check: Fable L1 = va +7.26e-5 7/8 (w 0.024), d6 (box4_L1_d6) +4.53e-5 6/8 (w 0.019).

## Tests

| # | Hypothesis | Column(s) | val (e-5, folds) | d6 | Verdict |
|---|---|---|---|---|---|
| 1 | Item-only evidence columns (vincent: item-only interactions travel between periods) | `i_lctr`, `i_limp`, `i_trend24/48`, `i_limp24/48`, `i_age`, `i_since_lc`, `i_lctr_W`, `i_limp_W`, `limp_x_ctr_W` (scratchpad `lev2/itemcols.py`) | best limp_x_ctr_W +1.80 (5/8, w +); i_limp24 +0.82 (4/8); rest -0.7..+0.6 | i_limp +1.6 (7/8) but **w < 0** (val w > 0); limp_x_ctr_W -0.14 | DEAD: every item-evidence column flips sign between the legs (P5 under-uses popularity on val, the day-6 blend over-uses it), so there is no transferable item offset here |
| 2 | Member: hashed-ID logistic regression (item, user, user x g20, item x tb, item x dt, user x tb, g20 x tb; fit on rows < cut), a different learner and feature view | `m1_lr` C 0.1 (`lev2/m1_lr.py`) | rider +0.32 (6/8), family +0.43 (6/8); alone 0.552, Spearman with P5 0.07 | rider -0.96 (4/8), family 0 | DEAD: too weak alone (0.55) to be a member; ID memorisation adds nothing over P5 |
