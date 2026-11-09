# Research round 5b: hunting the +0.004 lever (30 Oct 2026)

Running log. VAL_DAY=4 throughout. Best current single validation: tsf_k20 LightGBM `data/pt2tsf20_pva_lgb.npy`
global 0.81308. Direction (Adarsh, mid-round): only candidates that could alone be worth about +0.004.

## 0. Where global AUC lives (`r5b_decomp.py`, `r5b_twin_decomp.py`)

Real validation, tsf_k20: global 0.8131; event-level AUC of sum(p) for has-click 0.671; share-only (constant P(any))
0.8077. So P(any) currently contributes only +0.005 of global AUC, and within-event shares carry the rest.

Twin (β 5.75, calibrated to real: pipeline global 0.8115 vs real 0.8131):

| Score | Global | Event AUC | Share-only |
|---|---|---|---|
| Our pipeline on twin | 0.8115 | 0.661 | 0.807 |
| True generator probabilities | 0.9060 | 0.760 | 0.898 |
| True P(any) × our share | 0.8198 (+0.008) | | |
| Our P(any) × true share | 0.9011 (+0.090) | | |

Reading: under the twin, perfect has-click is worth only +0.008; perfect within-event shares (taste/items) +0.090.
A +0.004 lever is therefore either (i) half of all possible has-click information, or (ii) about 5% of the
estimation gap. (ii) is the far larger reservoir, unless the real generator has has-click structure the twin lacks.

## Tests

| # | Hypothesis | Script | Number | Verdict |
|---|---|---|---|---|
| T1 | **H8 twin null** (nested no-click). Same estimator (ft k14 sphere, Rocchio+skips) and same regression on real and twins | `r5b_iia.py` | competitor coef: real −0.175 (se 0.013); twin β4.7 −0.144, β5.75 −0.125, β7 −0.092 (se 0.011–0.016) | **Mostly artefact** of noisy utilities. Residual ≈ −0.04 (z≈2.2) at most. The whole has-click channel is worth ≤ +0.008 even when perfect (sec. 0), so this residual is far below +0.004. Closed |
| T2 | **Exact user posterior** (importance sampling over (u, c_u) under the exact 11-way MNL incl. skips, no-clicks, warm-up), standalone | `r5b_is.py` | twin, TRUE V: plug-in Rocchio 0.8547 → IS 0.8567 global (within 0.8474 → 0.8464; event 0.663 → 0.687). twin, ft V: 0.8068 → 0.8094. Truth 0.9060 | **User side is at its information limit.** Exact Bayes over u adds nothing within-event; the +0.002 is c_u (event AUC), which the GBDT's postU/u_noclick features already carry. Closed |
| T3 | **Item oracle**: V refit by MLE given the TRUE users (twin) | `r5b_em.py MODE=trueU` | cos(V, truth) ft init 0.8334 → **0.8444**; standalone 0.8290 (inflated: V absorbs truth about val users) | Even perfect users lift item vectors only +0.011 cos on 4 days of data. Items are data-limited too |
| T4 | **Sensitivity of global AUC to item quality** (true V + isotropic noise, IS users) | `r5b_is.py VSRC=r5b_vnoise_*` | cos 0.825 → 0.7910; 0.836 → 0.7946; 0.848 → 0.7996; 0.869 → 0.8075 | **+0.004 global needs ≈ +0.01 cos on items**, i.e. about the whole true-U oracle gain. A better item estimator alone is unlikely to reach +0.004 |
| T5 | **Monte-Carlo EM, users integrated out** (E: IS posterior; M: V on sphere, β fixed at truth), with and without leave-one-event-out draws | `r5b_em.py` | twin cos 0.8334 → 0.8134 → … → 0.7989 (plain); → 0.7987 → … → 0.7864 (LOO); global 0.8086 → 0.7990 / 0.7941 | **Negative**, as `mcem.py` was. Unregularised item M-step overfits (~80 impressions/item at day 4). Closed |
| T6 | **Dedicated event-level P(any click) model** (LightGBM on mean/max/min/std of all 141 features per event), recombined with GBDT shares | `r5b_event.py` | event AUC 0.6697 vs GBDT-implied 0.6702; global 0.81099 vs 0.81107 | **Saturated.** The GBDT already extracts the has-click signal in its features. Closed |
| T7 | **Real vs twin by segment** (same pipeline): any segment where real lags the twin marks structure the 8-D MNL lacks | `r5b_seg.py` | global 0.8099 vs 0.8115; by h_len, u_imp, i_imp, lag: within ±0.007 everywhere, same shape | The twin reproduces real performance segment by segment. No missing-structure segment |
| T8 | Has-click by context / gap since the user's previous event | inline | real: tb/hour/day_type flat (0.624–0.632); gap <0.1 h 0.622 → >24 h 0.632 (twin flat 0.628) | Real but tiny (±0.005 in rate). Closed |
| T9 | **Warm-up clicks vs train-window clicks as taste evidence** (N random clicks of each kind per user, within-event AUC on val) | `r5b_warmcmp.py` | real N=3: warm 0.7489 vs train 0.7529; twin: 0.7340 vs 0.7636. N=6: real 0.7806 vs 0.7864; twin 0.7754 vs 0.7918 | Real warm-up clicks are as informative as logged clicks (same no-click-conditioned process; the twin's forced-choice warm-up is wrong). Says WARM pseudo-slates should be weighted ≈1 with an outside option, but it is a WARM_W-sized lever. Logged |
| T10 | **Non-uniform prior on users/items** (clusters would give an empirical-Bayes shrinkage target for sparse users) | `r5b_prior.py` | heavy users / popular items: second-moment eigenvalues 0.10–0.15 (uniform 0.125), kNN10 cos 0.8978 vs uniform 0.8979; items 0.8608 vs 0.8608 | **Uniform on S⁷.** No shrinkage target. Closed |

## 1. Found: the slate sampler has its own latent space, and it carries click signal (30 Oct, evening)

| # | Hypothesis | Script | Number | Verdict |
|---|---|---|---|---|
| T11 | **How many latent dims does the data have?** Split users in half, SVD k=24–40 of each half's click matrix, canonical correlations of item factors | `r5b_dim.py` | twin (true d=8): 9 dims at 0.79–0.84, then a cliff to 0.14. **Real: 13 dims at 0.81–0.92, then 0.75, 0.68, 0.67, 0.65, 0.59 … (≈16–20 replicable dims)** | Real clicks have far more structure than an 8-D MNL |
| T12 | Do extra dims help within-event taste? Rocchio on ft vectors projected to D dims | `r5b_dimscore.py` | real K24: D=8 0.7920, 10 0.7883, 12 0.7836, 16 0.7758, 24 0.7651 | Taste is 8-D. The extra click dims are not taste in our space |
| T13 | **Impression matrix dims** (shown items only) | `r5b_dim_imp.py` | real and twin identical (twin replays real slates): ~19 dims at 0.57–0.98 | **The sampler has a ~19-D latent exposure space.** Extra click dims = exposure structure |
| T14 | Is our 8-D taste contaminated by exposure? R² of taste dims on 24 exposure item factors | `r5b_contam.py` | real 0.001–0.002 (null 0.0005), twin 0.002 | Clean separation. Not a bias in our vectors |
| T15 | **Does exposure affinity e_u·f_i predict clicks?** (exposure SVD before cutoff, no labels) | `r5b_expo_val.py` | within-event AUC on FRESH candidates: **real 0.5585, twin 0.4978**. Rocchio taste 0.7967 → taste + 0.2×affinity **0.8003** (twin: hurts). Signal spread over factors 1–24, not just popularity (factor 0 alone 0.5235) | **Real, new mechanism**: the sampler's space carries click information beyond 8-D taste. Not the H1 popularity lean |
| T16 | **Full stack**: exposure-affinity features (dot, cos, dmax, rank; all and factors 1–24; user norm, n_imp) in the residual LightGBM over tsf_k20 | `r5b_expo_stack.py` | **+0.00078 [+0.00055, +0.00102]**; with the target slates added to the exposure SVD (transductive, label-free) **+0.00102 [+0.00075, +0.00133]** (residual global 0.81252 → 0.81351) | **First measured positive lever this round.** Not +0.004 by itself; the mechanism is now being pinned down |
| T17 | **What is the exposure space?** Slate centre vs history and vs the user's other-day slates (f-space, popularity factor dropped) | `r5b_sampler.py` | cos(slate centre, own other-day profile) 0.527 (null 0.012); vs history items 0.221 newest → 0.186 at position 9 (null 0.003). Fresh-candidate click AUC: other-day profile 0.5953, history f-mean 0.5634 | Static per-user exposure position, weakly history-linked. The user's own slates (label-free) predict their clicks |
| T18 | Is the click signal leaked clicks (re-shown clicked items)? Profile from pure skips only (never-clicked impressions) | `r5b_profile.py` | fresh-candidate AUC: svd 0.5585, all impressions 0.5631, **pure skips 0.5617**; taste+0.2: 0.8018 / 0.8025 / 0.8023 (taste 0.7967). Twin: 0.497, hurts | **Signal comes from the sampler itself, not from clicks** |
| T19 | Is exposure a nonlinear (quadratic) function of 8-D taste? CCA of exposure factors vs v and vec(vvᵀ) | `r5b_quad.py` | top canonical corr 0.07 (linear), 0.07 (quadratic) | **A separate latent space**, independent of 8-D taste |
| T20 | **Learn how exposure enters utility**: 11-way conditional logit z = b_t·taste + b_r·rep + e_uᵀ A f_i (A 24×24), fit on day-3 events as of day 3, scored on val as of day 4 (Procrustes-aligned bases) | `r5b_bilin.py` | standalone global **0.79510 → 0.80024 (+0.0051)**, within 0.7928 → 0.7976. A ≈ positive diagonal (2.4 … 0.3) on factors 1–17, ≈0 on factor 0 (popularity). Twin: −0.0002 | Utility contains ≈ λ·e_u·f_i in the sampler's space |
| T21 | Same, transductive (the target slates added to the impression data; label-free, available for eval) | `r5b_bilin.py TRANS=1` | standalone **0.80102 (+0.0059)**; KF=40 no better than 24 (0.79993) | |
| T22 | **Full stack**: bilinear score (+dmax, rank, event lse, p) in the residual LightGBM over tsf_k20 | `r5b_bilin_stack.py` | **+0.00156 [+0.00131, +0.00189]** (expo dot features alone +0.00078; both +0.00139) | Largest single measured stack gain in rounds 3–5 |
| T23 | Production-form features (blocks of per-factor products 1–4 … 17–23 and 1–16, dmax, rank, cos, user norm, n_imp; GBDT learns the weights) and the transductive bilinear, residual stack | `r5b_expo_feats.py` | blocks +0.00123 [+0.00097, +0.00156]; blocks transductive +0.00159 [+0.00130, +0.00187]; bilinear transductive +0.00183 [+0.00154, +0.00211]; **blocks_trans + bil_trans +0.00207 [+0.00182, +0.00238]** (residual global 0.81252 → 0.81455; base 0.81308) | Gains stack. Adding warm-up clicks to the profile (HISTP=3): standalone 0.80102 → 0.80168, stack unchanged (+0.00210) |
| T24 | Replication on VAL_DAY=6 (standalone bilinear, transductive) | `r5b_bilin.py VAL_DAY=6` | **0.81846 → 0.82518 (+0.0067)**, within 0.8154 → 0.8212 | Replicates and grows with more data, so the eval (7 days + eval slates) should gain at least as much as day 4 |
| T25 | **Full-stack GBDT family (no residual frame)**: tsf K24 cache, production 2×2 rank bag, ± 38 exposure features (leak-safe definition `r5b_expo.py`: impressions strictly before the cutoff + own slate) | `r5b_q11_family.py MODE=val` | control bag 0.81279 → **exposure bag 0.81455, +0.00175 [+0.00143, +0.00208]** (200-draw event bootstrap). Every one of the 4 bag members gains +0.0017–0.0018. `ex_cos` becomes the #1 feature by gain | **Pass.** +0.0016 over the best existing family (tsf_k20 0.81298). Final eval family: `MODE=final` → `data/l1/tsfx24e_ev.npy` |
| T26 | Eval GBDT family + held-out team greedy | `r5b_q11_family.py MODE=final`, `r5b_team_greedy_valonly.py` | `data/l1/tsfx24e_ev.npy` written. Held-out team greedy 0.81407 → **0.81501 (+0.00094, 4/4 folds > 0)**; full-val greedy weight 30/48 | Board estimate ≈ 0.8286 (val + 0.0137) |
| T27 | MNL SlateNet + share-only exposure branch (added to candidate logits, not to no-click) | `r5b_slatenet_expo.py` | val **0.81463** vs same net without 0.81289 (**+0.00174**), the best single model we have | Final net training |
| T28 | Board CSV: light Caruana over {tsfx24e, mnlx net, greedy-picked partners} | `r5b_blend_small.py` | held-out **+0.00119** vs the same pool without exposure families (0.81517 vs 0.81398, 4/4 folds); full-val 0.81521 | `submission_r5b_expo_blend.csv`, expected board ≈ 0.829 |
