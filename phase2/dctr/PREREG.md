# #89 time-decayed item CTR inside the appeal blend (Nihal / nihal, written 14 Nov 2026 12:30 UTC, before any result)

Why: the discovery run (#89) found a time-decayed smoothed CTR (tau 48 h) ranks held-out round-1 slates better than
plain smoothed CTR, alone and inside a lane A blend. marsellus/appeal is shipping
`logit(lane A p) + alpha * logit(plain smoothed CTR)` with alpha 1 (gate PASS, phase2/appeal/PREREG.md). The question
here: does swapping plain CTR for dctr inside that same blend help, and does it collapse the offers further?

## Setup (identical to phase2/appeal/eval_appeal.py, so the two results are comparable)
- Fit: round-1 feedback before 8 Jan 00:00 UTC (t < 1736294400) through prepare.py -> venue_offer.fit_model,
  lane A defaults, seeds 0,1,2, seed bag = mean of logits. Held out: 8 Jan clicked slates, histories = clicks before
  8 Jan, last 50.
- ctr  = (clicks + 20 m) / (impressions + 20), fit window, m = global CTR (as in prepare.py / eval_appeal.py).
- dctr = (sum w*clicked + 20 g) / (sum w + 20), w = exp(-(t_end - t) / tau), tau = 48 h, t_end = the latest
  fit-window timestamp, g = the weighted global CTR (sum w*clicked / sum w). One weight per impression.
- control: dctr computed with impression timestamps permuted across impressions (seed 0).

## Decision metric (one comparison decides)
Within-slate AUC on held-out clicked slates, all users; paired user bootstrap, 1,000 reps.
- **D = BLEND(dctr) - BLEND(ctr)**, BLEND(x) = logit(A) + 1.0 * logit(x).
- **PASS iff D >= +0.005 and D >= 2 SE, AND C = BLEND(dctr_permuted) - BLEND(ctr) is within 2 SE of 0.**
- Reported only (don't decide): tau 24 h / 72 h, alpha 0.5 / 2, dctr alone vs ctr alone.

## Safety check (concentration; reported with its own rule, decided before running)
marsellus found alpha 1 collapses round offers to a handful of items. dctr leans harder on recent items, so it could
collapse them further. Proxy (no zip build): one x_pred row per user (each user's first row, 5,000 rows), candidate
pool = the 300 most-clicked fit-window items valid at the row's timestamp, offer = argmax of the blend over the pool,
lane A seed bag. Report distinct items, top-item share and top-5 share for BLEND(ctr) and BLEND(dctr), and
offer-weighted held-out 8 Jan CTR of the offered items with a bootstrap over 8 Jan events.
- **Flag (don't ship without a human decision) if BLEND(dctr)'s top-item share exceeds BLEND(ctr)'s by > 10 points,
  or its offer-weighted 8 Jan CTR is below BLEND(ctr)'s by more than 2 SE.**
- This pool is a proxy for solution.py's candidates (history + k_pop), so it compares the two priors on equal terms;
  it is not the shipped offer distribution.

## What happens with the result
- PASS and no flag: recommend the one change (prepare.py writes decayed weights into item_ctr.json, tau 48 h) to
  marsellus on top of marsellus/appeal; shipping still needs test_solution, check_local CHECK PASS and a review.
- FAIL or flag: note it on #89 and stop. Re-run once on round-2 feedback either way (round-2 slates are teams' offers).

## Result (12:32 UTC, RESULT_r1.txt, run after the pre-registration commit 5c289a72): PASS, no safety flag
Held-out 8 Jan clicked slates 4,983, users 2,997; lane A seed bag 0,1,2 (AUC 0.6516; BLEND(ctr) 0.6688, matching
phase2/appeal's 0.6685).
- **D = BLEND(dctr48) - BLEND(ctr) = +0.0093 +- 0.0021 (z 4.5)**: >= +0.005 and >= 2 SE.
- **C = BLEND(dctr48, permuted timestamps) - BLEND(ctr) = -0.0030 +- 0.0020 (z -1.5)**: within 2 SE of 0.
- Reported only: tau 24 h +0.0096 +- 0.0027, tau 72 h +0.0087 +- 0.0017; alpha 0.5 +0.0082 +- 0.0017, alpha 2
  +0.0111 +- 0.0022; dctr alone vs ctr alone +0.0104 +- 0.0026 (the discovery run had +0.0103 +- 0.0026).

Safety (proxy pool, 5,000 rows): both blends collapse the offers. BLEND(ctr) 10 distinct items, top item 75.4%,
top-5 98.5%; BLEND(dctr48) 13 distinct, top item 68.3%, top-5 99.2%. Offer-weighted 8 Jan CTR 0.2429 +- 0.0818 vs
0.1874 +- 0.0706, difference -0.0554 +- 0.0802 (z -0.7). No flag by the rule (top share -7.2 pts; CTR not below by
> 2 SE), but the CTR estimate rests on a handful of items and points the wrong way: as with marsellus's alpha check,
the evidence is thin. The concentration is a property of the alpha-1 blend itself, not of dctr.

Recommendation: dctr (tau 48 h) in place of plain CTR in item_ctr.json, on top of marsellus/appeal, decided together
with alpha after the round-1 labels (marsellus's DECIDE_R2 plan). Shipping still needs test_solution, build_zip +
check_local CHECK PASS and a review. Re-run on round-2 feedback before round 3.
