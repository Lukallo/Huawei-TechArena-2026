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
