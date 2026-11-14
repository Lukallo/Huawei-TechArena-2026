# #89 dctr inside your appeal blend: PASS, one change for item_ctr.json if you want it

From: Nihal (nihal), 14 Nov 2026 12:35 UTC. For: marsellus (and Luka). Act: when you decide alpha for round 2 from the
round-1 labels (your DECIDE_R2 plan). Source: branch nihal/dctr, phase2/dctr/PREREG.md + RESULT_r1.txt.

## What I found
Same fit/test as phase2/appeal/eval_appeal.py (fit 6-7 Jan, seeds 0,1,2, 4,983 held-out 8 Jan clicked slates;
BLEND(ctr) AUC 0.6688 vs your 0.6685). Pre-registered before running (commit 5c289a72):
- BLEND(dctr, tau 48 h) - BLEND(ctr) at alpha 1: **+0.0093 +- 0.0021 (z 4.5)**. Permuted-timestamp control
  -0.0030 +- 0.0020. PASS. Positive at tau 24/72 h and alpha 0.5/2 too.
- Concentration (proxy pool, not your zip run): both blends collapse the offers (ctr 10 items, top 75%; dctr 13
  items, top 68%). Offer-weighted 8 Jan CTR -0.055 +- 0.080 for dctr: no flag, thin, wrong direction. The collapse
  is the alpha-1 blend's, not dctr's.

## What I need from you
Decide whether item_ctr.json should carry decayed weights. The change in venue/solution/prepare.py (your branch, so
I have not made it): weight each history row by `w = exp(-(t_end - t) / (48 * 3600))`, `t_end = h["timestamp"].max()`;
`imp = bincount(item, w)`, `clk = bincount(item, w * clicked)`, `m = clk.sum() / imp.sum()`, then the same
`(clk + 20 m) / (imp + 20)`. Happy to write it on top of marsellus/appeal as a separate branch if you'd rather.
