# Area A results (no-click rows on the official scale)
PASS: none yet
CANDIDATE BOMB: none

## A1 (round 1) Q1: predictability of click / no-click from INPUT only
Script r1/feat_a.py (21 features: history click rate, events since last click, rest times, hour/day, 15-row position,
gaps between the user's x_pred rows, #valid past clicks), r1/auc_a.py, output r1/auc_out.txt.
- LightGBM train r1 labels -> test r2: AUC 0.638 (r2 -> r1: 0.671). Without in-round timing features 0.575; click rate alone 0.580.
- Top univariate: nvalid (#valid past clicks) 0.611, nitems_clk 0.607, pos 0.588 (later rows click more), u_clk 0.577, gap_prev 0.575.
- Deciles of predicted p (r2): realised click rate 0.26 (bottom, 68 % new users, slate 3.9 items) -> 0.68 (top, slate 2.6).
- Verdict: weakly predictable. Low-propensity rows = new / light users on bigger slates.

## A2 (round 1) Q2: alternative picks on low-propensity rows (r1/alts_a.py, r1/onslate_a.py, r1/headroom_a.py; *_out.txt)
Estimator validation (r3 minus r2ad, per propensity quintile, clicked rows: q-diff vs realised diff):
  +0.247/+0.263(SE .019), +0.084/+0.087(.010), +0.072/+0.060(.008), +0.054/+0.047(.006), +0.043/+0.044(.005). Agrees within ~1-1.5 SE.
  No-click rows: q-diff is ~half the clicked-row q-diff in every quintile (estimator compresses differences on no-click rows).
Alternatives (changed rows vs r3; official pts / realised pts over all; alt on-slate share of changed rows):
  CONS (5-day most-clicked valid)   bottom decile -0.84(.06) / -0.37 ; all deciles negative; on-slate 5.4 %
  SHOWCONS (5-day most-shown)       bottom decile -0.86(.06) / -0.38 ; on-slate 9.0 %
  USHOW (user's most-shown valid)   bottom decile -0.76(.06) / -0.34 ; on-slate 21.5 %
  URIV (rivals' r1 offers to user)  bottom decile -0.76(.06) / -0.34 ; on-slate 6.1 %
  Restricted to rows where the alt IS on the slate (selected, favourable to alt): every alt loses in every quintile,
  per-row q-diff -0.06 .. -0.19 (SE .015-.037), on clicked AND no-click rows; realised agrees.
  -> FAIL (all four, both scales). No rule to patch (Q3 n/a).
Headroom (best on-slate q minus r3 q): 16.4 official pts total, 7.4 on no-click rows. Bottom quintile: argmax is a
never-shown item 77 % (new users); quintiles 1-4: argmax is another past click of the user 53-91 % (ranker = DEAD).
New users (10,020 rows): r3's CONS item is the argmax on 46 %; losing rows' argmax is one of only 4 consensus items, each
with lower mean q than CONS (0.11-0.23 vs 0.43 for itm_034de...) -> idiosyncratic, no fixed better item. (r1/newuser_items.txt)
Theory note: official value per row is P(chosen | slate, click); the click probability does not enter the per-row argmax,
so a propensity-conditioned switch can only help if the r3 ranking is miscalibrated in that stratum. Data say it isn't
for these alternatives.

## A3 (round 2) Propensity-split missdecay (m,d) for low-propensity known users only -> FAIL
Scripts r2/md_split.py (exact re-implementation of r3 missdecay: matches p_miss on 100.00 % of 61,610 warm rows), r2/select_out.txt,
r2/select_grid.csv, r2/PREREG.md, r2/confirm_out.txt.
Grid: 32 variants = {rate40 (history click rate < 0.294), p40 (r1->r2 click model p < 0.552)} x m{0,.05,.2,.4} x d{0,.05,.2,.4};
~25.8k rows in each low group; everyone else keeps r3.
Select cell (half 0, days 0-1), official-scale diff: best +0.040 (SE .052) [p40 m.05 d.2]; median -0.46; 31/32 <= +0.034.
  Larger m raises realised (up to +0.39, SE .23) but lowers official (-0.75, SE .20): on-slate share of changed picks drops to ~77 %.
Confirm (half 1, days 2-4) of p40 m.05 d.2: official -0.150 (SE .064), realised -0.205 (SE .099); pooled -0.074 (.037) / -0.056 (.055);
  h0 -0.02, h1 -0.13, d01 -0.03, d24 -0.11. Shuffled-user control (same #users, random known users): -0.55 (.14) confirm.
Verdict: FAIL (below probe bar on select; negative on confirm). The r3 m=.1,d=.1 is also locally best for light users.
