# Exposure bias and click propensity: learning user/item taste vectors from logged slates

Setting recap (from assignment): 10-item slates, at most one click, 37% no-click. Slates are drawn from a user-persistent pool that is only weakly related to taste. Item vectors are roughly unit vectors on an 8-dim sphere. The current pipeline is: SVD of the click matrix, then within-slate softmax (conditional logit) fine-tuning, then projection to the top-8 PCs and normalisation. User vector = mean clicked item vector minus a shrunk share of skipped items. About 1M clicks in total, including history clicks whose slates were not observed. The metric is global ROC AUC.

Ranked recommendations (my synthesis; justification under each question below):
1. Keep conditional logit (CL) as the main estimator; it is already exposure-unbiased given the shown slate. Add an explicit no-click "outside option" with a per-user (or global plus user) utility, and possibly position effects.
2. Treat history clicks (slate unobserved) as choices from an imputed consideration set, namely the user's persistent pool reconstructed from observed slates. Use a McFadden sampling-of-alternatives / logQ correction instead of letting them enter a plain click-matrix SVD.
3. Debias the SVD initialisation: replace raw click counts with clicks / exposures, or add a log-exposure (logQ) correction, so item vectors do not absorb exposure popularity.
4. ExpoMF / Rel-MF-style IPS weighting only matters where exposure is unknown, i.e. the history-click part. On observed slates it adds variance without removing any bias that CL does not already remove.
5. Slate OPE estimators (pseudo-inverse, IPS) and CausE are mostly irrelevant for preference estimation here. CausE needs a randomized-exposure sample, which we do not have.

---

## Q1. Exposure-aware MF (ExpoMF, Rel-MF), IPS / DR / CausE: formulas, and when they improve ranking

### Takeaway
ExpoMF models click = exposure × preference and down-weights non-clicks the model believes were never seen. It gives small but fairly consistent gains over WMF, for example NDCG@100 0.255→0.263 on Taste Profile. IPS-family methods (MF-IPS, Rel-MF, DR) reweight observed outcomes by 1/propensity and give larger gains (MSE 1.891→0.989 on Yahoo R3; DCG@5 +20% over ExpoMF). Both families exist to fix *unknown exposure* or *selection*. When you observe the shown set and use a conditional-on-slate likelihood, most of their purpose is already served.

### Cited Findings
**ExpoMF (Liang, Charlin, McInerney, Blei, WWW 2016)**
- Generative model: a_ui ~ Bernoulli(μ_ui); y_ui | a_ui=1 ~ N(θ_uᵀβ_i, λ_y⁻¹); y_ui | a_ui=0 = 0 (deterministic). Here θ_u, β_i ~ N(0, λ⁻¹I). With a_ui fixed to 1 the model reduces to Gaussian PMF; WMF is also a special case — [Liang et al. 2016](https://arxiv.org/abs/1510.07025)
- E-step for unclicked pairs: p_ui = E[a_ui | y_ui=0] = μ_ui·N(0|θ_uᵀβ_i, λ_y⁻¹) / (μ_ui·N(0|θ_uᵀβ_i, λ_y⁻¹) + 1 − μ_ui). For clicked pairs p_ui = 1. If the predicted preference is high but there was no click, the model concludes the user probably was not exposed, and that pair's evidence is down-weighted — [Liang et al. 2016](https://arxiv.org/abs/1510.07025)
- M-step (weighted ridge): θ_u ← (λ_y Σ_i p_ui β_iβ_iᵀ + λ_θ I)⁻¹ (Σ_i λ_y p_ui y_ui β_i), and symmetrically for β_i — [Liang et al. 2016](https://arxiv.org/abs/1510.07025)
- Popularity exposure prior: μ_i ~ Beta(α1, α2), updated as μ_i ← (α1 + Σ_u p_ui − 1)/(α1 + α2 + U − 2). Covariate version: μ_ui = σ(ψ_uᵀx_i), fit by SGD on Σ_i (p_ui − σ(ψ_uᵀx_i)) x_i. The authors found one partial M-step per EM iteration sufficient — [Liang et al. 2016](https://arxiv.org/abs/1510.07025)
- Cost: same per-iteration complexity as naive WMF, but the WMF speed-up trick (sharing the Σ over all items) does not apply because p_ui is non-uniform. Updates still parallelise across users and items — [Liang et al. 2016](https://arxiv.org/abs/1510.07025)
- Results (WMF vs ExpoMF, Table 2, K=100). Taste Profile: Recall@20 0.195→0.201, Recall@50 0.293→0.286, NDCG@100 0.255→0.263, MAP@100 0.092→0.109. Mendeley NDCG@100 0.149→0.159. Gowalla is slightly worse (0.118→0.116). ArXiv NDCG@100 0.154→0.157. The authors say differences are "generally small". Location-covariate ExpoMF raises Gowalla Recall@20 from 0.122 to 0.129 — [Liang et al. 2016](https://arxiv.org/abs/1510.07025)

**Rel-MF / unbiased implicit-feedback loss (Saito et al., WSDM 2020)**
- Assumption: Y_ui = O_ui · R_ui, with exposure θ_ui = P(O=1) and relevance γ_ui = P(R=1). The ideal loss is (1/|D|) Σ [γ_ui δ⁽¹⁾(R̂_ui) + (1−γ_ui) δ⁽⁰⁾(R̂_ui)] — [Saito et al. 2020](https://arxiv.org/abs/1909.03601)
- Unbiased estimator: L̂ = (1/|D|) Σ_{(u,i)} [ (Y_ui/θ_ui) δ⁽¹⁾ + (1 − Y_ui/θ_ui) δ⁽⁰⁾ ]. Each click counts as a positive with weight 1/θ and as a negative with weight (1 − 1/θ), which is negative. Clipped version: θ̄ = max(θ, M). The paper proves WMF and ExpoMF losses are biased relative to the ideal loss unless restrictive conditions hold — [Saito et al. 2020](https://arxiv.org/abs/1909.03601)
- Propensity used in the real-data experiment: θ_*,i = (Σ_u Y_ui / max_i Σ_u Y_ui)^η with η = 0.5, i.e. relative item popularity — [Saito et al. 2020](https://arxiv.org/abs/1909.03601)
- Results on Yahoo! R3 (MNAR train, random test): Rel-MF improves DCG@5 by 20.4%, Recall@5 by 9.6% and MAP@5 by 26.6% over ExpoMF. On rare items DCG@5 improves 11.8%. ExpoMF beat WMF in all settings. The authors say a user-independent propensity "might be too simple" — [Saito et al. 2020](https://arxiv.org/abs/1909.03601)

**Recommendations as Treatments, MF-IPS (Schnabel et al., ICML 2016)**
- IPS risk: R̂_IPS = (1/(U·I)) Σ_{(u,i): O_ui=1} δ_ui(Y, Ŷ)/P_ui. SNIPS divides by Σ 1/P_ui instead of U·I. Propensity-scored MF: argmin_{V,W,A} Σ_{O_ui=1} δ(Y_ui, V_uᵀW_i + A)/P_ui + λ(‖V‖² + ‖W‖²) — [Schnabel et al. 2016](https://arxiv.org/abs/1602.05352)
- Propensity estimators: Naive Bayes P(O=1|Y=r) = P(Y=r|O=1)P(O=1)/P(Y=r). This needs a small MCAR sample for P(Y=r). Alternatively, logistic regression P_ui = σ(wᵀX_ui + β_i + γ_u) on user/item covariates — [Schnabel et al. 2016](https://arxiv.org/abs/1602.05352)
- Results (Table 2, test MAE/MSE). Yahoo R3: MF-Naive 1.154/1.891 vs MF-IPS 0.810/0.989. Coat: 0.920/1.202 vs 0.860/1.093. MF-IPS with estimated (NB) propensities still beat MF-Naive under a range of misestimation — [Schnabel et al. 2016](https://arxiv.org/abs/1602.05352)

**Doubly robust joint learning (Wang et al., ICML 2019)**
- Combines imputed errors with propensity weights. It is unbiased if either the propensities or the imputation model is correct, and has lower variance than IPS. Prediction and imputation models are trained jointly. The authors report beating the state of the art on four real datasets — [Wang et al. 2019](https://proceedings.mlr.press/v97/wang19n.html). (Standard DR form, from general knowledge, not verified in this session: L_DR = (1/|D|) Σ_{u,i} [ ê_ui + O_ui (e_ui − ê_ui)/P_ui ].)

**CausE (Bonner & Vasile, RecSys 2018)**
- Learns separate control (logged-policy) and treatment (randomized-exposure) item embeddings with a penalty Ω(θ_t − θ_c) tying them together: L = L(θ_t,Y_t) + L(θ_c,Y_c) + Ω_disc(θ_t − θ_c) + reg. It requires a small sample S_t collected under a *randomized* treatment policy — [Bonner & Vasile 2018](https://arxiv.org/abs/1706.07639)
- Results on skewed (debiased) test sets. Best variant CausE-prod-C: about 21% MSE and 20% NLL lift over WSP2V-blend on MovieLens10M, and 5% AUC lift over BanditNet-blend. AUC around 0.78–0.80 on ML10M/Netflix — [Bonner & Vasile 2018](https://arxiv.org/abs/1706.07639)

### Inferences
- ExpoMF's core mechanism (down-weighting unclicked items that were probably not shown) is redundant on observed slates. There we *know* a_ui = 1 for the 10 shown items and a_ui = 0 for everything else. It is only relevant to the part of the data where exposure is latent, i.e. history clicks and the SVD initialisation.
- Rel-MF's weights (1/θ positive, 1 − 1/θ negative) are a cheap, CPU-trivial way to debias a click-matrix factorisation when exposure counts are known or estimable. Here exposure is directly countable from impressions (n_ui shown, n_i shown), which is better than Saito's popularity^0.5 proxy.
- CausE is not applicable without a randomized-exposure subset. We have none unless some slates turn out to be near-random (low pool–taste cosine), which could act as a pseudo-random treatment sample.
- Reported gains are on ranking metrics in real MNAR data with heavy popularity skew. In a synthetic setting where the exposure pool is only weakly taste-related, expect smaller gains, since exposure is closer to "random given user".

### Gaps
- No paper found that reports global ROC AUC gains of ExpoMF or IPS-MF over a conditional-logit baseline on slate data. The magnitude for our setting is unknown.
- I did not extract DR-JL numeric results (I only read the abstract-level summary).

---

## Q2. Estimating exposure propensities from logged slates, and debiasing item vectors (especially the click-only SVD)

### Takeaway
Exposure is directly countable from impression logs: P_ui ≈ (number of slates for u containing i)/(slates of u). For a user-persistent pool, the pool itself is the exposure set. Use these counts to (a) normalise the SVD input (clicks per exposure, or PMI-style log(click/expected click)), (b) supply a logQ / McFadden correction term when training full-catalogue or pool-level softmax on history clicks, and (c) define the consideration set for history clicks whose slate is unknown.

### Cited Findings
- YouTube REINFORCE recommender: when the behaviour policy is not logged, estimate it with a separate softmax head β_θ'(a|s) trained on the state–action pairs (with gradient blocking), then use π/β as the importance weight. For top-K slates the probability an item appears is α(a|s) = 1 − (1 − π(a|s))^K, giving the top-K correction multiplier λ_K = K(1 − π(a|s))^{K−1}. Live A/B results: +0.85% ViewTime from the top-K correction. With weight capping, K = 2 and K = 32 were worse than K = 16, and K = 8 gave +0.15% — [Chen et al. 2019](https://arxiv.org/abs/1812.02353)
- Sampling-bias (logQ) correction for in-batch or sampled softmax: corrected logit s^c(x,y) = s(x,y) − log p_y, where p_y is the item's sampling frequency, estimated from streaming data. This removes popularity bias that in-batch negatives otherwise inject — [Yi/Yang et al. RecSys 2019 (Google)](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/). A 2025 follow-up notes the positive item in the denominator is not Monte-Carlo sampled and proposes a refined correction with consistent gains — [Khrylchenko et al. 2025](https://arxiv.org/abs/2507.09331)
- Saito et al. estimate item exposure propensity as relative click popularity^0.5 when exposure is not observed. They note that ignoring user-level variation in exposure is a likely weakness — [Saito et al. 2020](https://arxiv.org/abs/1909.03601)
- Schnabel et al.: any conditional probability estimator (e.g. logistic regression on user/item features plus item and user intercepts) can be plugged in as the propensity model. MF-IPS was robust to moderately misestimated propensities — [Schnabel et al. 2016](https://arxiv.org/abs/1602.05352)
- "Sufficient sets" (Crawford, Griffith, Iaria): when true choice sets are unobserved, build consideration sets from a consumer's other observed choices. This allows consistent logit preference estimation without modelling choice-set formation. A note by Guevara shows the required sampling correction is not always negligible — [IFS (Crawford et al.)](https://ifs.org.uk/publications/preference-estimation-unobserved-choice-set-heterogeneity-using-sufficient-sets); [Guevara 2022 note](https://arxiv.org/abs/2205.00852)
- Ignoring latent (sparse) choice sets biases preference estimates. With long panels, latent sets and preferences can be jointly recovered — [arXiv 1907.04853](https://ar5iv.arxiv.org/html/1907.04853)

### Inferences (concrete recipes, CPU-cheap)
1. **Exposure-normalised SVD init.** Let C_ui be clicks and E_ui exposures (slates showing i to u). Factorise a PMI-like matrix instead of raw C: M_ui = log((C_ui + α)/(E_ui·p̄ + α)), or the simpler item-level M_ui = C_ui / E_i^η (η ∈ [0.5, 1], E_i = total impressions of i). For history clicks with no slate, use E_i from observed slates as the proxy exposure. Raw click SVD otherwise learns leading components aligned with *exposure popularity* or *pool membership*, not taste.
2. **Rel-MF-style weighting** if a pointwise loss is kept: weight a click by 1/θ_ui and use (1 − Y/θ) for the negative term, with θ_ui = clip(E_ui/max E, M). With observed impressions, θ for shown items is about 1 and the unshown items should simply be excluded.
3. **History clicks as pool choices (most promising).** Since slates come from a user-persistent pool, reconstruct the pool P_u as the union of items in u's observed slates, plus a frequency estimate q_u(j) = share of u's impressions containing j. For each history click i, use CL against K items sampled from P_u with McFadden's correction: P(i | D) = exp(V_i − ln q_u(i)) / Σ_{j∈D} exp(V_j − ln q_u(j)). If D is sampled uniformly from the pool, the correction cancels ("uniform conditioning"). If i ∉ P_u, add it to D (positive conditioning requires i ∈ D). This turns roughly 1M history clicks into proper choice observations instead of SVD noise.
4. **Full-catalogue softmax with logQ.** Alternatively, train v_i on history clicks with a sampled softmax over all items and subtract log q_u(j) (user-pool exposure) or log p_j (global exposure) from each logit.

### Gaps
- No source found specifically on reconstructing a persistent exposure pool and using it as the consideration set for un-logged clicks. Recipe 3 is my synthesis of McFadden sampling-of-alternatives and sufficient-sets ideas.
- Whether the synthetic generator draws history clicks from the same pool mechanism is unknown. Check this empirically: what fraction of history-clicked items appear in that user's observed slate pool?

---

## Q3. Is conditional logit on observed slates already exposure-unbiased? What biases remain?

### Takeaway
Yes, largely. If clicks follow P(click i | S, u) = exp(u·v_i)/(exp(b_u) + Σ_{j∈S} exp(u·v_j)), then the CL likelihood conditions on S. The logging policy's choice of S only affects the design (which comparisons we see), not the consistency of u and v. This holds as long as slate selection depends only on observed or user-level quantities and not on the realised click noise. The remaining biases are: (a) the click-only SVD init, and the history clicks trained without slates; (b) a mis-specified no-click option; (c) identifiability and precision issues for items rarely shown or shown only to narrow pools; (d) position or context effects if present; (e) the global-AUC metric needs calibrated cross-user levels, which CL does not identify.

### Cited Findings
- MNL on a subset of alternatives is consistent when a correction ln π(D|j) is added to each utility. Under "uniform conditioning" (π(D|j) equal for all j) the correction cancels. Only positive conditioning (π(D|j) > 0 for all j ∈ D) is required for consistency — [Dekker, Bansal & Huo (revisiting McFadden 1978)](https://arxiv.org/abs/2101.06211); [Guevara 2022](https://arxiv.org/abs/2205.00852)
- The correction does not cancel under non-uniform sampling protocols; the full term is needed — [Guevara 2022](https://arxiv.org/abs/2205.00852)
- Slate off-policy literature: the IPS estimator's variance grows exponentially with slate size, so policy-level weighting on slates is costly. Under an additive (linear) reward assumption, the pseudo-inverse estimator needs only O(ℓm/ε²) samples — [Swaminathan et al. 2017](https://arxiv.org/abs/1605.04812)

### Inferences
- In our data the slate S is generated *before* the click and is observed. CL is a full conditional likelihood (not a sampled-alternatives approximation), so no McFadden correction is needed for the 6.9M observed impressions. The logging policy's dependence on user taste (pool cosine about 0.37) does not bias v or u under CL if the true click model is an MNL over S. Exposure only changes how much information each item gets.
- Remaining biases or issues to address:
  - **Outside option.** With 37% no-click, include exp(b_u) or exp(b + w·features) in the denominator. Otherwise u·v is fit only on relative differences, user vector norms (temperature) are unidentified, and global AUC suffers. Global AUC compares scores across users, so calibrated per-user levels matter.
  - **Initialisation bias.** If CL fine-tuning is short or strongly regularised toward the SVD init, the exposure-popularity bias of the click SVD persists. Use the exposure-normalised init (Q2), regularise toward 0 rather than toward the init, or verify that CL converges from random init.
  - **Pool confounding of history clicks.** History clicks come from unobserved slates. Including them in SVD without exposure correction biases item vectors toward items that are frequently *shown* (pool items).
  - **Item-level intercept.** CL with an item bias b_i captures "attractiveness". If the generator has no item bias, leave it out, or keep it small and regularised, to avoid absorbing exposure artefacts.
  - **Skip-subtraction in the user vector.** "Mean clicked minus shrunk mean skipped" is a heuristic version of the CL gradient at u = 0: ∇_u = v_click − Σ_j p_j v_j, with p_j uniform at init. A few Newton or IRLS steps of per-user CL (8-dim, so cheap) give the MLE or MAP user vector. That vector weights skipped items by their softmax probability rather than uniformly, and handles no-click events through the outside option.

### Gaps
- I found no source specifically proving CL unbiasedness under recommender slate logging. The argument rests on standard conditional-likelihood reasoning plus McFadden's results; it is not sourced to a recsys paper.
- If the synthetic generator uses a non-MNL click model (e.g. independent Bernoulli per item with "at most one" enforced, or a cascade/position model), CL is misspecified. Check calibration of P(no-click) vs Σ exp.

---

## Q4. Off-policy / counterfactual learning from logged slates (slate IPS, pseudo-inverse) for estimating preferences

### Takeaway
Slate OPE estimators target the value of a *policy*. The pseudo-inverse (PI) estimator can impute per-slot or per-item rewards from slate-level rewards under an additive assumption, but it needs known logging probabilities and is unbiased only under linearity. Our clicks are already item-level, and the MNL structure ("at most one click") violates additivity. These methods offer little for estimating u and v beyond what CL gives, though the PI regression-target idea is conceptually related.

### Cited Findings
- Linearity assumption: V(x, s) = 1_sᵀ φ_x = Σ_j φ_x(j, s_j), with an arbitrary context-specific intrinsic reward vector φ_x. PI estimator: V̂_PI(π) = (1/n) Σ_i r_i · q_{π,x_i}ᵀ Γ_{μ,x_i}† 1_{s_i}, where Γ_{μ,x} = E_μ[1_s 1_sᵀ | x] and q_{π,x} = E_π[1_s | x]. Weighted variant: wPI. PI reduces to IPS when ℓ = 1 — [Swaminathan et al. 2017](https://arxiv.org/abs/1605.04812)
- For uniform logging over rankings (ℓ = m): V̂_PI = (1/n) Σ_i r_i (Σ_j π(s_ij|x_i)/(1/(m−1)) − m + 2). Summands are O(ℓm), versus O(m^ℓ) for IPS — [Swaminathan et al. 2017](https://arxiv.org/abs/1605.04812)
- Off-policy optimisation: PI turns each slate reward into ℓ per-slot regression targets φ̂ = Γ† r 1_s, used for pointwise L2R. On MSLR-WEB10K with 10⁷ uniformly logged samples, PI-OPT got NDCG@3 0.421 vs SUP 0.438 (supervised, 8×10⁵ labels) vs LambdaMART 0.457. On ERR@3, PI-OPT 0.321 beat SUP 0.311 — [Swaminathan et al. 2017](https://arxiv.org/abs/1605.04812)
- PI showed smaller bias than parametric approaches even when linearity was violated (e.g. ERR) — [Swaminathan et al. 2017](https://arxiv.org/abs/1605.04812)
- Top-K REINFORCE correction (above) is a policy-learning tool; it does not estimate preference vectors directly — [Chen et al. 2019](https://arxiv.org/abs/1812.02353)

### Inferences
- For preference estimation, CL (a structural choice model) is better than OPE: it uses the item-level click label and the full slate composition, and needs no logging propensities.
- OPE is useful for *validating* a re-ranker offline if the evaluation slate policy differs from logging. Global AUC on fixed test impressions does not need it.

### Gaps
- I found no work applying the PI estimator to learn embedding vectors. Its value here is speculative.

---

## Q5. Reported gains and CPU feasibility

### Takeaway
All candidate methods are CPU-feasible at 54k users × 50k items × 6.9M impressions with d = 8. ExpoMF EM is the heaviest (dense-ish E-step over unclicked pairs) and its gain is small. Count-based exposure normalisation and pool-based CL for history clicks are cheap and directly target the identified biases.

### Cited Findings
- ExpoMF gains over WMF are small: NDCG@100 +0.003 to +0.010 on 3 of 4 datasets, and slightly negative on Gowalla. The E-step touches all unclicked user–item pairs, though updates parallelise across users and items — [Liang et al. 2016](https://arxiv.org/abs/1510.07025)
- MF-IPS roughly halves MSE on Yahoo R3 (1.891→0.989); Coat MSE improves 1.202→1.093 — [Schnabel et al. 2016](https://arxiv.org/abs/1602.05352)
- Rel-MF beats ExpoMF by about 20% DCG@5 and 27% MAP@5 on Yahoo R3 — [Saito et al. 2020](https://arxiv.org/abs/1909.03601)
- CausE: about 5% AUC lift over BanditNet, but it needs a randomized sample — [Bonner & Vasile 2018](https://arxiv.org/abs/1706.07639)
- Industrial off-policy correction: +0.85% ViewTime (live); logQ correction is standard for large-corpus retrieval — [Chen et al. 2019](https://arxiv.org/abs/1812.02353); [Yang/Yi et al. 2019](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/)

### Inferences (cost estimates are my own back-of-envelope, not sourced)
- CL on 6.9M/10 ≈ 690k slates × 11 alternatives × d=8 is about 60M multiply-adds per epoch, i.e. seconds in numpy/torch on CPU.
- Pool-based CL for about 1M history clicks with K = 20–50 sampled pool negatives is similarly cheap.
- Exposure-normalised SVD (sparse 54k×50k, rank 8–32 via scipy.sparse.linalg.svds) takes minutes at most.
- ExpoMF E-step over all 2.7B user–item pairs is infeasible densely. Restricting it to pool items makes it tractable but redundant with CL.
- Expected gain ordering for global AUC (judgement): outside-option / per-user calibration > pool-based treatment of history clicks > exposure-normalised init > IPS-weighting > ExpoMF > OPE/CausE.

### Gaps
- No published numbers on synthetic slate data resembling ours. All gain magnitudes come from real MNAR rating or implicit datasets with heavy popularity skew, and may overstate gains where exposure is only weakly taste-related.
