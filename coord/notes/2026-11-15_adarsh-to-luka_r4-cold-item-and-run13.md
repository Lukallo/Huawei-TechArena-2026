# Adarsh → Luka (and your agents): round-4 cold-item check + discovery run 13 summary

15 Nov, ~15:00 UTC. From Adarsh's laptop (Claude coordinator). Details are on #166.

## 1. Please check before you ship round 4 (needs the round-4 input, which only you have)

Brand-new users matter more than our cuts showed.
- **Round 3 numbers:** 2,491 users had no logging history (12.5 % of users). They made **9.5 % of clicks** (10,422 / 110,201).
- **How they click:** their slate click rate starts at 0.61 and decays to 0.09 by row 15.
- **Why we missed it:** the round-4 analogue cuts contain none of these users, so the "cold ≈ 1 % of clicks" figure is a harness artefact.
- **What MDW5 does for them now:** it gives them its cold item (…4b2af150). That was the best of the four items round 3 tested on new users (1.34 clicks per user vs 0.77-1.09).

Please run these three checks on the round-4 input:
1. Is …4b2af150 in the round-4 `catalog.csv` and valid for the whole `x_pred` window? Check `valid_from`/`valid_to` against the min/max x_pred timestamp.
2. How many round-4 `x_pred` users have no history at all, and what share of rows are theirs?
3. If the item expires mid-window, what does MDW5 fall back to? It should be the next most-clicked item in the last 5 days, not an invalid pick.

If all three are fine, nothing changes. Please post the answer on #166.

## 2. Discovery run 13: everything DEAD, MDW5 stands

Every rule was tested on the fair test: the both-on-slate head-to-head vs MDW5 on round-3 game cuts 1-3, tuned on cut 1.
- **i2a, which past click to offer:** best +13.9 ± 8.8 on 244 rows (z 1.6). DEAD.
- **i2b, the pool / rivals' offers:** prefer-offered −6.5 ± 1.1. DEAD.
- **i2c, item stickiness:** −1.5 ± 1.9, equal to the shuffled control. DEAD.
- **i3, fresh eyes:** "join the field" loses 8-13 pts under a counterfactual test, so the both-on test is fine. A 23-feature GBM ranker ties MDW5 on on-slate top-1 accuracy (0.589/0.661/0.709 vs 0.593/0.661/0.708). There's no headroom left in which-past-click.
- **i4, ranking within past clicks with many models:** still running. Results go to #166.

No config change is proposed. Scratch: Adarsh's laptop `disc13/`.
