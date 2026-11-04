# Item-side precision for rarely clicked items (Pumpkin, 4 Nov 2026 18:10 UTC) — held-out pre-tests on the release data

Setup (`research_notes/pumpkin/kc5_item_rare.py`, `kc6_item_shrink.py`, `kc7_item_conc.py`; ~10 s each): item vectors fitted at
cutoff C5 (`sphfit_c1737849600_k24_lw.npy`, 8-d unit) are evaluated on the 97,951 train events of the LAST day [C5, C6).
User direction = skip-aware Rocchio from pre-C5 rows (λ=0.03) with the same vectors; rows of users with ≥3 pre-C5 clicks.
n_j = item's pre-C5 clicks, m_j = pre-C5 impressions (medians: n=0 → 53 impressions, n=1 → 57, n=2 → 63, n=5-9 → 98, n=50+ → 735).

## 1. Learning curve of the item vector (AUC of u·v on rows whose candidate has n_j pre-C5 clicks)
| n_j | 0 | 1 | 2 | 3-4 | 5-9 | 10-19 | 20-49 | 50+ |
|---|---|---|---|---|---|---|---|---|
| held-out AUC | **0.706** | 0.763 | 0.788 | 0.793 | 0.811 | 0.826 | 0.835 | 0.846 |
| random vectors | 0.479 | 0.503 | 0.496 | 0.501 | 0.502 | 0.504 | 0.498 | 0.480 |
A 0-click item already has a usable direction (0.71) — pinned by the ~50 users who were shown it and did not click. Within the 0-click
bucket, items with more impressions are better pinned (AUC 0.677 for m < 46 vs 0.734 for m ≥ 69). Day-to-day stability
cos(v_C5, v_C6 after Procrustes) is 0.77–0.79 for n ≤ 4 vs 0.82 for n ≥ 20: rare-item vectors are NOT much noisier than warm ones.

## 2. Shrinkage toward neighbours' mean vector: DEAD (Marsellus's question)
8,946 rare items (n<3). v' ∝ n_j v_j + k_s·m̄_j with m̄_j the mean C5 vector of well-estimated (n≥10) co-click or co-exposure neighbours.
AUC on the 84,956 held-out rows with rare candidates: raw v_j **0.7709**; co-click neighbours k_s = 0.5/1/2/4/8/∞ → 0.7667/0.7604/0.7484/0.7309/0.7120/0.6744;
co-exposure neighbours → 0.7694/0.7648/0.7512/0.7190/0.6643/0.5053. Monotone loss at every weight; co-exposure means have norm 0.27 and
cos ≈ 0 with the item (sampler carries no taste, cf. R33/R65); co-click means (norm 0.59) only re-encode the item's own clickers.

## 3. Impression-aware item concentration: POSITIVE (new lane)
The pipeline's item-uncertainty shrinkage is A(sc·clicks) (vMF mean resultant length, POST_ITEM / posterior_fit.py `Ai`), i.e. a
0-click item's direction is multiplied by ~0 although §1 shows it carries AUC 0.71 of information. Scoring the held-out day with
s = A(κ_j)·(u·v_j):
| κ_j | raw u·v (no shrink) | 2·n (pipeline form) | 2n + 0.05m | 2n + 0.1m | 2n + 0.2m | n + 0.2m | 0.2m (impressions only) |
|---|---|---|---|---|---|---|---|
| global AUC | 0.8146 | 0.8120 | 0.8151 | **0.8156** | 0.8155 | 0.8155 | 0.8154 |
| rare rows (n<3) | 0.7709 | 0.7593 | 0.7709 | **0.7716** | 0.7715 | — | 0.7710 |
Controls show it is not a popularity proxy: u·v + c·log(m) ≤ 0.8149 for every c, u·v + item CTR ≤ 0.8149, u·v·log m 0.8149.
So ~1 impression ≈ 0.05 clicks of item evidence in the concentration; the current form loses 0.0036 global / 0.012 on rare rows
against the impression-aware one on the structural score alone.

**Recipe (≤2 h):** in the item-uncertainty step (POST_ITEM; posterior_fit.py `Ai = ive(d/2, sc*icl)/ive(d/2-1, sc*icl)`), replace the
click count `icl` by `icl + r·imp` with imp = the item's pre-cutoff impression count and r ≈ 0.05 (sweep r ∈ {0.02, 0.05, 0.1},
refit `sc` jointly by the slate NLL as posterior_fit.py already does); re-export postF/postU/postJ (+ the f24-family offsets that
use the same item shrink), one LightGBM bag on the K24 cache, house halves, read cold-user slice, rare-item rows and global.
Est. Δ global through the stack +0.0001..+0.0005 (structural-alone +0.0036 vs the shipped form; GBDT impression columns will
absorb part). Risk: low; item-level and cross-event, so it should transfer; check that the vMF predictive integral still uses `Ai`
consistently (the same `Vi = Vs*Ai` enters k2).

## 4. Confirmation inside the vMF posterior-PREDICTIVE score (`kc8_item_conc_predictive.py`, the form the pipeline uses)
pp = log C_8(κ_u) − log C_8(|κ_u μ_u + β A_j v_j|), M_u = β(Σv_click − w Σv_skip) from pre-C5 rows, held-out day, ALL users:
| β, w | no item shrink | A(2n) (pipeline) | A(2.55n) | A(2n + 0.1m) | A(2.55n + 0.1m) | A(n + 0.2m) |
|---|---|---|---|---|---|---|
| 4.6, 0.03 — all users | 0.8051 | 0.8001 | 0.8016 | 0.8059 | 0.8060 | **0.8062** |
| 4.6, 0.03 — users with ≤2 pre clicks | 0.6937 | 0.6828 | 0.6852 | 0.6939 | 0.6941 | **0.6953** |
| 4.6, 0.03 — users ≥3 clicks | 0.8152 | 0.8107 | 0.8121 | 0.8160 | 0.8161 | **0.8162** |
| 6.7, 0.1 — all users | 0.8020 | 0.7976 | 0.7991 | 0.8032 | 0.8032 | **0.8034** |
Rare-item rows (n<3): A(2n) 0.7484 → A(2n+0.1m) 0.7627. So inside the predictive the impression-aware concentration is worth
+0.006 global and +0.0125 on the ≤2-click users (the diagnosed cohort) over the shipped click-only form, on the structural score.
Note the shipped click-only shrink is WORSE than no item shrink at all on this held-out day (0.8001 vs 0.8051): with unit sphfit
vectors already pinned by impressions, zeroing rare items' directions throws information away.

## 5. Context that caps the expected value of §3–§4 (added 18:30 UTC after the item-side literature reader)
- Theory agrees with the measurement: the item-vector Fisher information under house parameters is β² Σ_showings p(1−p)(1−(u·v)²)/7
  ≈ 0.118 per impression ≈ 1.9 per EXPECTED click (research_papers/S_mnl_item_fisher_info_clicks_not_impressions_firth_closure.md),
  i.e. κ_j ≈ 0.1·m_j — exactly the optimum found above. The shipped A(2·realised clicks) under-states rare items because realised
  clicks (0–2) sit far below expected clicks (≈3–4 for 50 impressions).
- BUT the fleet already tested item-concentration variants THROUGH THE STACK: R17 (skip- / CTR-smoothed item precision swapped into
  POST_ITEM: flat) and R109 (Fisher κ_i from showings as an item posterior predictive at β14: +0.000016, killed). The GBDT has
  impression columns and absorbs the structural gain. Downgraded to a 30-min check: POST_ITEM OFF vs A(2n) in the K24 postF/postU/postJ
  columns (the arm R17 did not run; on the structural predictive 'no shrink' beats A(2n) by 0.005). Expect ≤ +0.00003.
- The item-side lane that is NOT yet tested is regression calibration of the sphfit user target
  (research_papers/S_mnl_item_fit_regression_calibration_noisy_user_vectors.md): sphfit.py user() fits V against the LOO MEAN of the
  user's clicked vectors (norm 1 for a 1-click user, ≈0.6 for 20 clicks), the inverse of the Bayes posterior-mean norm, so thin users'
  events (cos 0.37 to their true direction, §kc2) enter rare items' gradients ≈2× too strongly.
