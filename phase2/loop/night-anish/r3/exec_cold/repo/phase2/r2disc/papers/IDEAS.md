# Repeat-consumption literature: formulas and probes (papers agent, 14 Nov ~16:20)

## Verdict
No published repeat-consumption formula beats the shipped rule (most-clicked, tie -> most recent) by more than
about +0.1..+0.7 on the lower bound, and the gain shrinks to ~0 (within 1 SE) on the T=4 split, the one closest to
round 2. Nothing here is near the +2 threshold. The points between 55 and 70 are not in the recency/frequency
weighting of past clicks: with only ~8 days of history, every sensible decay collapses to "count", and any decay
strong enough to matter loses 1-9 points.

All gains below come from a higher ON-SLATE SHARE (+0.3..+1.0 pt), not from a higher on-slate win rate (on-slate
score is flat or slightly lower at T=4). So they are lower-bound gains whose real value depends on the unknown
off-slate outcome; treat them as "at most this much".

## Method
Emulated round 2 as in the brief: history = pre-round + round-1 events before day T; test = later clicked rows
with at least one valid past-click item; candidates = the user's valid past-clicked items; T = 2, 3, 4.
Rows: 18,241 / 12,121 / 6,065. Shipped rule in this harness: lower bound 49.30 / 51.68 / 53.69, on-slate share
92.6 / 92.7 / 93.1 %, on-slate score 53.3 / 55.7 / 57.7 (brief quotes 53.5 / 57.5 at T=4; the small gap is a row
filter difference, not investigated). dLB = lower-bound difference vs shipped on the same rows, user-bootstrap SE
(400 draws). Parameters were selected on user half 0 pooled over T=2,3 and confirmed on half 1.
Notation: user's past clicks on item i at times t_j, row time t, age a_j = (t - t_j) in days, k_j = number of
the user's clicks (any item) after click j (0 = latest click), n_i = click count.

## Ranked ideas

### 1. Hawkes / self-exciting kernel: score_i = sum_j exp(-a_j / tau), tau = 6 days  (Wang et al. 2019; Du et al. 2016)
Selected tau = 6 on half 0 (half-0 dLB by tau: 2: +0.17, 3: +0.38, 4: +0.38, 6: +0.55, 8: +0.46, 16: +0.46, 64: +0.43).
| split | dLB all users (SE) | dLB half 1 (SE) | on-slate share vs shipped | on-slate score vs shipped | LB vs shipped |
|---|---|---|---|---|---|
| T=2 | +0.70 (0.18) | +0.79 (0.27) | 93.54 vs 92.57 | 53.45 vs 53.25 | 49.99 vs 49.30 |
| T=3 | +0.49 (0.14) | +0.48 (0.19) | 93.26 vs 92.70 | 55.94 vs 55.75 | 52.17 vs 51.68 |
| T=4 | +0.07 (0.16) | +0.10 (0.21) | 93.54 vs 93.06 | 57.47 vs 57.69 | 53.75 vs 53.69 |
Short kernels are harmful: tau = 1 day gives -1.29 / -2.52 / -4.86; tau = 2 gives +0.15 / -0.28 / -1.86.

### 2. Geometric decay over click index (TIFU-KNN style): score_i = sum_j r^(k_j), r = 0.85..0.98  (Hu et al. 2020)
Selected r = 0.85 on half 0 (0.99: +0.44, 0.95: +0.43, 0.9: +0.51, 0.85: +0.61, 0.8: +0.33).
| split | dLB all users (SE) | dLB half 1 (SE) | on-slate share | on-slate score | LB |
|---|---|---|---|---|---|
| T=2 | +0.58 (0.15) | +0.69 (0.23) | 93.61 vs 92.57 | 53.28 vs 53.25 | 49.87 vs 49.30 |
| T=3 | +0.67 (0.17) | +0.58 (0.25) | 93.49 vs 92.70 | 55.99 vs 55.75 | 52.35 vs 51.68 |
| T=4 | +0.13 (0.21) | +0.00 (0.26) | 93.54 vs 93.06 | 57.54 vs 57.69 | 53.82 vs 53.69 |
The flatter r = 0.98 is the most stable across splits: +0.57 (0.16) / +0.41 (0.17) / +0.28 (0.18), on-slate share
93.8 / 93.7 / 93.9. r = 0.6 loses 2.1 / 2.8 / 4.6.
Minimal-change variant (keeps the shipped rule, changes only the tie-break): "most-clicked, tie -> highest
sum_j 0.95^(k_j)": +0.56 (0.15) / +0.42 (0.18) / +0.26 (0.17). "Tie -> lowest mean click age": +0.71 (0.19) /
+0.39 (0.20) / +0.20 (0.19).

### 3. ACT-R base-level activation: B_i = ln sum_j a_j^(-d)  (Reiter-Haas et al. 2021; Anderson & Schooler power law)
Fitted d = 0.3 on half 0, but the half-0 curve is flat from 0.05 to 0.4 (+0.31..+0.34) and drops after
(0.5: +0.19, 0.75: -0.02). The standard ACT-R value d = 0.5 is too steep here.
| split | dLB all users (SE) | dLB half 1 (SE) | on-slate share | on-slate score | LB |
|---|---|---|---|---|---|
| T=2 | +0.48 (0.15) | +0.61 (0.25) | 93.23 vs 92.57 | 53.39 vs 53.25 | 49.77 vs 49.30 |
| T=3 | +0.17 (0.13) | +0.00 (0.11) | 92.91 vs 92.70 | 55.80 vs 55.75 | 51.84 vs 51.68 |
| T=4 | -0.18 (0.14) | -0.17 (0.19) | 93.32 vs 93.06 | 57.33 vs 57.69 | 53.50 vs 53.69 |
Full d grid (all users, T=2/3/4): d=0.1: +0.53/+0.24/+0.03; 0.5: +0.38/-0.01/-0.49; 0.75: +0.08/-0.29/-1.42;
1.0: -0.16/-0.64/-2.56; 1.5: -0.70/-1.63/-4.35. A 1-day offset, (a_j + 1)^(-d), is slightly better and flatter:
d = 0.1..0.3 gives +0.55 / +0.25 / +0.06. ACT-R does not confirm: not recommended.

### Tested and rejected (all users, T=2/3/4 dLB)
- Anderson et al. recency-rank power law, sum_j (k_j+1)^(-d): d=0.1: +0.20/+0.18/+0.02; d=1.0: -2.56/-2.67/-3.97.
- RepeatNet-style bonus for the last-clicked item, n_i + b*[last click]: b=1: -2.08/-1.50/-1.58; b=2: -3.23/-2.90/-3.94.
  Bonus for the last 3 clicks, b=0.5: +0.18/+0.51/-0.03.
- Pure recency (Anderson et al.'s strongest single predictor): -4.19/-6.17/-9.41.
- ACT-R spacing effect, distinct click-days: n_i + 1*days: -0.19/-0.14/+0.05; days first, then count: -0.32/-0.44/-0.12.
- Tie -> oldest first click (long-lived favourite): -3.53/-1.78/-1.29.
- Benson et al. boredom/satiation and item "lifetime" terms were not probed: the earlier skip/loss penalties in the
  brief are the same mechanism and were already negative.

## If one change is wanted
Replace the tie-break only: most-clicked, tie -> highest sum_j 0.95^(k_j) (or equivalently score = sum_j 0.98^(k_j)).
Expected lower-bound effect +0.3 (range 0..+0.6), driven by on-slate share, zero risk of a multi-point loss.
It is O(clicks) per user and runs in well under a second for 75k rows. It is within noise at T=4, so not shipping
it is equally defensible.

## References
1. The Dynamics of Repeat Consumption. A. Anderson, R. Kumar, A. Tomkins, S. Vassilvitskii. WWW 2014.
   https://www.cs.toronto.edu/~ashton/slides/repeat-consumption-www2014-slides.pdf (slides; paper in WWW'14 proceedings pp. 419-430)
2. Modeling User Consumption Sequences. A. R. Benson, R. Kumar, A. Tomkins. WWW 2016.
   https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf
3. Predicting Music Relistening Behavior Using the ACT-R Framework. M. Reiter-Haas, E. Parada-Cabaleiro, M. Schedl,
   E. Motamedi, M. Tkalcic, E. Lex. RecSys 2021. https://arxiv.org/abs/2108.02138
4. Modeling Item-Specific Temporal Dynamics of Repeat Consumption for Recommender Systems (SLRC, Hawkes).
   C. Wang, M. Zhang, W. Ma, Y. Liu, S. Ma. WWW 2019. https://doi.org/10.1145/3308558.3313594
5. A Next Basket Recommendation Reality Check. M. Li, S. Jullien, M. Ariannezhad, M. de Rijke. ACM TOIS 2023.
   https://arxiv.org/abs/2109.14233
6. RepeatNet: A Repeat Aware Neural Recommendation Machine for Session-based Recommendation. P. Ren, Z. Chen, J. Li,
   Z. Ren, J. Ma, M. de Rijke. AAAI 2019. https://arxiv.org/abs/1812.02646
Also used from memory, link not checked: Modeling Personalized Item Frequency Information for Next-basket
Recommendation (TIFU-KNN), H. Hu, X. He, J. Gao, Z.-L. Zhang, SIGIR 2020; Recurrent Marked Temporal Point Processes,
N. Du et al., KDD 2016.

## Scripts (this folder)
prep.py (builds flat_T{2,3,4}.pkl from r2policy/ev.pkl), probe.py (first grid), probe2.py (tie-breaks, spacing,
half-0 selection / half-1 confirmation).
