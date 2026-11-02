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
