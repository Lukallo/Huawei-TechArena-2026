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
