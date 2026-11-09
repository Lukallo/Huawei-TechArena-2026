# box4: mixed-membership exposure models vs r5b_expo ex_cos (laptop / ChatGPT #2 + Perplexity cheap arms), 2 Nov ~15:25 UTC

Script `box/box4_mixexpo.py` (164 s, 2.4 GB peak). Day-4 cutoff, label-free inputs exactly as r5b_expo (train impressions with
e_ts < C4 + each scored event's own slate), scored on the r6_rg pool val rows (47,909 first events, 30,145 clicked). Metric:
within-event AUC of the exposure-compatibility score alone on clicked events (Adarsh's ex_cos 0.5585 was on another setup;
recomputed here on identical rows).

| arm | within-AUC |
|---|---|
| **r5b_expo ex_cos** (SVD k24, row/col^0.5, factor 0 dropped) | **0.5696** |
| r5b_expo ex1_17 / ex1_5 | 0.5689 / 0.5464 |
| (ii) spectral groups: within-slate co-occurrence (38.8 M nnz), degree-normalised SVD, k-means K=20; user share of g(i) | 0.5605 |
| same, lift over the group's global share | 0.5570 |
| (i) LDA K=20 (sklearn online, user x item impression counts), lift log q - log p_i | 0.5459 |
| LDA q = theta_u . phi_i | 0.5439 |
| LDA max responsibility / -entropy | 0.5266 / 0.5283 |

Both cheap mixture arms lose to the SVD by 0.009-0.026. Diagnostics say why: the co-occurrence spectrum after the popularity
component is smooth (0.117 0.115 0.110 0.104 0.100 0.096 0.092 ...), no gap at ~20; slates are never single-group (mean max
group share 0.32, quantiles 0.2/0.3/0.5, 0 % single-group); LDA topics and spectral groups barely agree (NMI 0.147). The
impression generator has no discrete ~20-group mixture to recover; exposure is a continuous low-rank structure, which is what the
SVD already models. Per the laptop's rule (go to PLMIX / EM mixture-of-PL only if a cheap arm is clearly better): **DEAD, not built
into the head.**

# P4 (laptop / Perplexity): per-history-item similarity columns, screen vs the pool: DEAD
Script `box/box4_p4hist.py` (44 s). Sphere-8 vectors (box4 K24 sphfit, day-4 cutoff), each val event's own history. Conditional
logit over the 10 rows of the 30,145 clicked val events: pool rank-probit blend + one z-scored column (pool alone within 0.8052).

| column | own within | beta | LR | pool + column within |
|---|---|---|---|---|
| max cos to a history item | 0.7441 | -0.009 | 0.5 | 0.8051 |
| mean of top-3 cos | 0.7717 | +0.006 | 0.1 | 0.8052 |
| cos to last 1 / mean last 3 / last 5 | 0.6903 / 0.7496 / 0.7685 | -0.020 / +0.002 / +0.009 | 5.5 / 0.0 / 0.5 | 0.8051-0.8053 |
| count cos > 0.5 / > 0.7 | 0.7353 / 0.6538 | -0.045 / -0.047 | 29.9 / 68.2 | 0.8051 / 0.8054 |
| mean-profile cos (reference) | 0.7913 | +0.068 | 12.6 | 0.8051 |
| all 8 together | | | 107.8 | 0.8051 |

Nothing moves the pool's within-AUC by more than +0.0002; the significant LRs are small negative corrections on similarity counts
that the pool's heads already absorb. The kept l15_l14 head also carries hmean_cos / hmax_cos / last_cos in L14 space. Not built.

# P6: signed ALS with per-(user,item) repeat-skip weight: DEAD
`SKAGG=log1p` added to box4's worktree copy of mg_l14_sph.py (../box4_j10, not on any branch): duplicate skip pairs get weight
mean(w) x log1p(n)/log 2, so a single skip keeps b0's weight and only repeated non-click showings are up-weighted. Arms on the b0
config (K24 SPH8 end, ANC 0.3, WSNC 0.1, WS 0.1, LAM 3): SKAGG mean (= b0, control) / sum / log1p; raw cos within + rho first.

Result (day-4 fit, raw columns on the pool rows; the control reproduces the kept b0 raw line exactly):

| arm | raw cosf AUC | within | rho blend / rglgb |
|---|---|---|---|
| SKAGG mean (b0 control) | 0.79263 | 0.7925 | 0.8981 / 0.9104 |
| SKAGG sum (linear in n) | 0.79264 | 0.7926 | 0.8981 / 0.9104 |
| SKAGG log1p (n=1 = b0) | 0.79264 | 0.7925 | 0.8981 / 0.9104 |

Identical to 4 decimals: repeated non-click showings of the same item to the same user are too rare (re-shows ~2.6 % of rows,
round 3) to move the fit. Heads stopped; no gate.
