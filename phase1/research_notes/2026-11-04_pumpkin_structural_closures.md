# Structural evidence-weighting checks that came back NULL (Pumpkin, 4 Nov 2026, 18:20–18:30 UTC)
Held-out last train day [C5, C6), vMF posterior-predictive score (β 4.6, skip w 0.03), item concentration A(2n+0.1m); AUC by user bucket.
Baseline (shipped form): ALL 0.8059 | users ≤2 pre clicks 0.6939 | 3–9 clicks 0.7908 | ≥10 clicks 0.8301.

| check | script | result |
|---|---|---|
| Weight the user's clicked items by ITEM precision A(κ_j) inside the user posterior (Bayes: M_u = βΣA_j v_j) instead of unit vectors | `pumpkin/kc9_user_sum_item_precision.py` | NULL / slightly worse: A(2n) 0.8048, A(2n+0.1m) 0.8055, sqrt 0.8058, on skips too 0.8055 (≤2-click users 0.6909–0.6934 vs 0.6939). Only 3–4 % of clicks land on items with <3 pre clicks, so there is no leverage. |
| Repeated clicks on the same item: count once / weight 1/r / 0.5 / 1.5 instead of full weight | `pumpkin/kc10_repeat_clicks.py` | NULL: 0.8056–0.8060 vs 0.8059 (repeats are 6.6 % of clicks, 1.3 % for ≤2-click users). |
| Does a click carry more direction information when the user rarely clicks (per-user outside utility ⇒ 'harder' choice)? cos(first-k direction, future) vs #no-click events before the k-th click; then κ_u scaled by the user's click rate | `pumpkin/kc11_click_rate_evidence.py` | Information per click is FLAT in the click rate (cos 0.366/0.363/0.365/0.377 at 0/1/2–3/4–7 no-click events, k=1; corr +0.002). Scaling κ_u by (mean rate/rate)^0.5: ALL 0.8063 vs 0.8059, ≤2-click users 0.6947 vs 0.6939 — +0.0004/+0.0008 on the structural score, below the lane bar; opposite sign hurts (0.8045). |

Data fact (for the record): history clicks (h_ts) start 2026-01-06, two weeks before the first logged event (2026-01-20), in both
train and eval — the 'warm-up' clicks the fleet already folds into the fits (R10).
| P1 (20:4x): does the (decayed) mean of ALL items SHOWN to a warm user (the policy's belief) add to the click Rocchio for predicting FUTURE clicks? Ridge on [Rocchio, shown-mean] vs Rocchio, 50/50 user split, held-out cosine | `pumpkin/kc12_shown_mean.py` | DEAD. k=1/2/3/5: Rocchio 0.3689/0.4622/0.5253/0.5821; ridge[R] 0.3687/0.4618/0.5249/0.5815; ridge[R, shown-mean] 0.3679/0.4615/0.5245/0.5808 (decayed hl 3 events identical). Shown-mean alone +0.07..+0.12 cosine, only because it contains the clicked items; ‖shown-mean‖ 0.27→0.12 ≈ 1/√(10·events), i.e. the sampler is user-independent. |
