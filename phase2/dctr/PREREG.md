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
