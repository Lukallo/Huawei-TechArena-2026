# R6 GENERATOR FORM: likelihood shoot-out on real held-out events (magpie, 3 Nov ~08:00 UTC)

`tools/loop/mg_r6_forms.py`. First event per user in [C4, C7) (days 4-6), users with a pre-C4 click history: 47,376 events
(has-click 0.631). History = deduped clicks < C4 (newest 100), item vectors fixed. 11-way choice with outside option:
z_j = beta f(u, v_j) + gamma rep_j [+ item terms], z_0 = c0 + c1 logit(user has-click rate < C4). Scalars fitted on one
half of the events, NLL per event on the other (2-fold). Within AUC = f alone on single-click events.

| form | sphfit K24: dNLL vs (a) (SE) | within AUC(f) | FT K16 lw0.3: dNLL | within |
|---|---|---|---|---|
| (a) mean direction (current) | 0 (NLL 1.73598) | **0.79507** | 0 (1.77413) | **0.77945** |
| (a2) mean vector, length kept | +0.0308 (0.0008) | 0.79507 | +0.0298 | 0.77945 |
| (d) distance -\|u - v\|^2 | +0.0229 (0.0009) | 0.79507 | +0.0227 | 0.77945 |
| (b) soft-max over history items, t = 2 / 5 / 10 / 20 | +0.037 / +0.063 / +0.100 / +0.125 | 0.7924 .. 0.7532 | +0.035 .. +0.103 | 0.7768 .. 0.7400 |
| (b) max over history items | +0.142 | 0.7465 | +0.121 | 0.7315 |
| (b) k-means K=2 / 3 / 4, max | +0.061 / +0.087 / +0.102 | 0.772 / 0.762 / 0.756 | | |
| (b) k-means K=2 / 3 / 4, size-weighted LSE t 5 | +0.028 / +0.038 / +0.043 | 0.786 / 0.783 / 0.782 | +0.015 / +0.023 | 0.774 / 0.772 |
| (c) item norm = a + b log1p(n_i) | **-0.0067 (0.0005)** | 0.79507 | **-0.0022 (0.0003)** | 0.77945 |
| (c) item intercept (pre-C4 CTR) | -0.0017 (0.0003) | | | |
| (c) both | -0.0070 (0.0005) | | -0.0023 | |
| (e) recency half-life 6 / 24 / 72 / 168 h | +0.161 / +0.099 / +0.037 / +0.009 | 0.718 .. 0.792 | (72/168 h) +0.030 / +0.006 | |

Reading: the single mean direction is the best user form, by a wide margin and for both vector families (sphfit's
vectors were trained against that form; FT's were not, and the ranking is the same). Users are not multi-interest at
this data size: every centroid split loses, and the more local the form (max over history, short half-life) the
worse. Length-kept and distance forms lose because |u| is noise for short histories. The only forms that beat (a)
are on the item side: evidence-dependent sharpness (|v_i| growing with log clicks) and an item intercept. Production
already carries both (POST_ITEM's A_i shrinkage multiplies the taste score by evidence; item CTR / popularity columns).
No form gets a box1 pre-test. The generator's taste form (mean-direction user, dot product) is right.
