# Neural / learned discrete choice models with an outside option and set-dependent effects (2022–2026), and what they mean for our 10-item slate CTR task

Setting recap (from the assignment): 10 candidates per event, at most one click, 37% no-click events. The generator appears to be an MNL, P(j) ∝ exp(β·u·v_j + γ·repeat_j) with no-click utility c, where u and v are unit vectors on S^7. Our current setup is a Bayesian posterior-predictive MNL feature fed into LightGBM with about 120 features. The metric is global ROC AUC.

Note on extraction: the RUMnet, "Deep Learning for Choice Modeling" and TCNet numbers below come from the arXiv PDFs, converted with `pdftotext -layout`. The table columns were realigned by hand from the layout text. Each value was checked against row order, but a misalignment within a row is still possible.

---

## 1. Neural, attention-based and context-dependent choice models: formulas, when they beat MNL, results on MNL-generated data

### Takeaway
The 2022–2026 neural choice models fall into three groups:
- **Mixture-of-MNL nets:** RUMnet.
- **Assortment-encoding nets:** Assort-Net, TCNet, FATE, DeepHalo, and self-attention halo-MNL.
- **Boosted-utility RUMs:** RUMBoost.

On real data they beat linear MNL by large margins, because real data has nonlinear utility, latent heterogeneity and context effects. On synthetic data where the truth is MNL, every paper that tested it found they only match the MNL MLE or the oracle. None beat it, and with small samples they were slightly worse. Our generator looks like an MNL, so these architectures are not expected to add signal beyond a well-specified MNL, except through heterogeneity or misspecification that the MNL feature leaves out. That matches our observation that the slate transformer roughly ties LightGBM.

### Cited Findings

**RUMnet (Aouad & Désir, Management Science; arXiv 2207.12877)**
- Formula: P(x | z, A) = (1/K²) Σ_{k1=1..K} Σ_{k2=1..K} softmax_{x∈A}[ U(x, N_{k1}(x), z, N_{k2}(z)) ]. U is a feed-forward network, and N_{k1}(x), N_{k2}(z) are K learned samples of unobserved product and customer attributes. With Gumbel noise, the model is a discrete mixture of K² MNLs. RUMnets can approximate any RUM arbitrarily closely, and every RUMnet is a RUM. — [arXiv 2207.12877](https://arxiv.org/abs/2207.12877); [Management Science DOI 10.1287/mnsc.2023.02189](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.2023.02189)
- Synthetic setup: T = 10,000 customers, each shown an assortment of 10 products drawn from a universe of 50 (close to our slate size). Setting 1 has an MNL ground truth, U = βᵀx + ε. In Setting 1, the out-of-sample log-likelihood "is insensitive to the complexity of the feed-forward neural network … as well as the number of samples K." Despite heavy over-parametrisation, RUMnets "almost recover the ground truth's performance". They do not exceed it. — [arXiv 2207.12877 PDF §5](https://arxiv.org/pdf/2207.12877)
- Setting 2 has nonlinear utility (quadratic in x1, x2). Here RUMnet improves as network depth and width grow, and more latent samples K add little. Setting 3 is a 2-class latent-class MNL with Pr(class 1) = 0.3. Here RUMnet improves with K but not with depth. Lesson: depth captures nonlinear utility, K captures heterogeneity, and neither substitutes for the other. — [arXiv 2207.12877 PDF §5.2](https://arxiv.org/pdf/2207.12877)
- Setting 4 is a well-specified 4-class model. RUMnet and LC-MNL converge to the ground truth at T ≈ 10⁴ and shrink to plain MNL at T ≈ 10². At T ≈ 10³ they differ significantly, with a gap of about 4% in log-likelihood. — [arXiv 2207.12877 PDF §5.2](https://arxiv.org/pdf/2207.12877)
- Real data, 10-fold out-of-sample results:

  | Model | Swissmetro NLL | Swissmetro acc | Expedia NLL | Expedia acc |
  |---|---|---|---|---|
  | MNL | 0.842 | 0.623 | 2.482 | 0.306 |
  | LC-MNL | 0.764 | 0.652 | 2.434 | 0.317 |
  | TasteNet | 0.568 | 0.782 | 2.092 | 0.413 |
  | DeepMNL | 0.592 | 0.771 | 2.069 | 0.412 |
  | RUMnet | 0.561 | 0.793 | 2.018 | 0.425 |
  | Vanilla NN | 0.612 | 0.749 | 2.407 | 0.328 |
  | Random forest | 0.523 | 0.776 | 2.712 | 0.309 |

  The authors say that "it is impossible to 'make up' for the lack of latent heterogeneity using a more complex utility function". — [arXiv 2207.12877 PDF Table 1](https://arxiv.org/pdf/2207.12877)
- Random forests overfit badly on Expedia (assortments of up to 39 items). In a synthetic test with an MNL ground truth, RF performance falls toward random guessing as the product universe P grows from 5 to 100. RUMnet stays near the ground truth for every P. On Expedia, RUMnet adds an outside-option alternative with all features zero except a no_purchase = 1 dummy. — [arXiv 2207.12877 PDF §6.4, App. E](https://arxiv.org/pdf/2207.12877)

**Assortment-aware nets (Cai, Wang, Talluri & Li, "Deep Learning for Choice Modeling", arXiv 2208.09325)**
- Gated-Assort-Net (GAsN) maps the binary assortment vector S to P(·|S) through fully connected layers, with an output gate that sets P(i|S) = 0 for i ∉ S. Res-Assort-Net (RAsN) feeds S into every residual block. The no-purchase option is handled as one extra product that is always in S. — [arXiv 2208.09325](https://arxiv.org/pdf/2208.09325)
- MNL ground truth: "when the true model is MNL, we know the method of MLE is provably asymptotically optimal and this is unsurprisingly verified from our experiment." The networks only help when the truth is a Markov-chain (MCCM) or nonparametric ranking model. With 1,000 samples, the networks are worse than the MNL MLE. — [arXiv 2208.09325 Table 2](https://arxiv.org/pdf/2208.09325)
- Feature-based MNL ground truth (n = 50, m = 100,000, d = 5), test cross-entropy: MNL(f)-MLE 2.903, GAsN 2.921, GAsN(f) 2.918, RAsN 2.914, RAsN(f) 2.914, oracle 2.900. The flexible nets lose about 0.011–0.018 CE to the correctly specified MLE even with 100k samples. — [arXiv 2208.09325 Table 3](https://arxiv.org/pdf/2208.09325)
- Real data, test CE:

  | Model | SwissMetro CE | Expedia CE |
  |---|---|---|
  | MNL-MLE | 0.883 | 2.827 |
  | MNL(f)-MLE | 0.810 | 2.407 |
  | TasteNet | 0.681 | 2.436 |
  | DeepMNL | 0.741 | 2.374 |
  | Random forest | 0.633 | 2.458 |
  | GAsN(f) | 0.598 | 2.403 |
  | RAsN(f) | 0.607 | 2.325 |

  — [arXiv 2208.09325 Table 4](https://arxiv.org/pdf/2208.09325)

**Transformer Choice Net, TCNet (Wang, Li & Talluri; arXiv 2310.08716; INFORMS J. Data Science, DOI 10.1287/ijds.2025.0116)**
- Architecture:
  - An assortment encoder (L layers of per-item FFN, then self-attention, then FFN) produces latent features X̃_S.
  - A candidate encoder adds cross-attention to the assortment: Att(X W_Q, X̃_S W_K, X̃_S W_V).
  - A shared FFN decoder outputs a scalar utility ũ_i, followed by a softmax.
  - The no-purchase option is a ground-set item that is always in the assortment.
  - Any single-choice model can be written as u_i^S = Σ_{S'⊆S∖i} v_i^{S'}. MNL captures only the 0th-order terms, and an L-layer TCNet captures up to L-th order interactions.
  — [arXiv 2310.08716](https://arxiv.org/pdf/2310.08716); [IJDS](https://pubsonline.informs.org/doi/10.1287/ijds.2025.0116)
- Test NLL, single choice:

  | Dataset | TCNet | DeepMNL | FATENet | Mixed-MNL |
  |---|---|---|---|---|
  | Car | 1.517 | 1.578 | 1.521 | 1.579 |
  | Sushi | 1.747 | 1.789 | 1.750 | 1.764 |

  SDANet ties TCNet on both datasets (1.517 and 1.747). — [arXiv 2310.08716 Table 2](https://arxiv.org/pdf/2310.08716)
- Other test NLL results: Expedia sequential booking, TCNet 2.314 vs DeepMNL 2.408 and Mixed-MNL 2.351. Expedia click, multi-choice, TCNet 2.863 vs DeepMNL 2.913 and Mixed-MNL 2.924. — [arXiv 2310.08716 Table 2](https://arxiv.org/pdf/2310.08716)
- The paper reports no synthetic MNL-ground-truth experiment (none found in the text). For datasets that record only purchases, the authors add auxiliary no-purchase records (for one dataset, four per purchase). — [arXiv 2310.08716 App.](https://arxiv.org/pdf/2310.08716)

**DeepHalo / "Deep Context-Dependent Choice Model" (ICML 2025 / NeurIPS 2025; arXiv 2601.04616)**
- Featureless decomposition: u_j(S) = v_j(∅) + Σ_k v_j({k}) + Σ v_j({k1,k2}) + … , followed by a softmax. Halo-MNL keeps only the pairwise terms.
- Feature-based architecture:
  - Base embedding: z_j⁰ = χ(x_j), a shared MLP.
  - Context summary at layer l: Z̄ˡ = (1/|S|) Σ_k Wˡ z_kˡ⁻¹.
  - Residual update: z_jˡ = z_jˡ⁻¹ + (1/H) Σ_h Z̄ˡ_h · φˡ_h(z_j⁰).
  - Output utility: u_j = βᵀ z_jᴸ.
  - Layer l adds interactions of order l. A quadratic-activation variant reaches order 2^(L−1).
  - Identifiable relative context effect: α_jk(T) = (v_j(T) + v_j(T∪{k})) − (v_k(T) + v_k(T∪{j})).
  — [arXiv 2601.04616 (HTML)](https://arxiv.org/html/2601.04616v1); [ICML 2025](https://icml.cc/virtual/2025/50204); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115265)
- Test NLL on feature-based data:

  | Model | LPMC | Expedia |
  |---|---|---|
  | MNL | 0.8643 | 2.6244 |
  | MLP | 0.6857 | 2.5758 |
  | TasteNet | 0.7001 | 2.5776 |
  | RUMnet | 0.6830 | 2.5776 |
  | DLCL | 0.6977 | 2.5601 |
  | ResLogit | 0.6833 | 2.5715 |
  | FateNet | 0.6774 | 2.5515 |
  | TCNet | 0.6487 | 2.5340 |
  | DeepHalo | 0.6430 | 2.5263 |

  On Expedia, the context-aware models (FateNet, TCNet, DeepHalo) gain about 0.02–0.05 NLL over context-free neural MNLs. — [arXiv 2601.04616](https://arxiv.org/html/2601.04616v1)
- The synthetic experiments use arbitrary choice probabilities drawn uniformly from the simplex to test expressiveness. They do not use MNL-generated data. — [arXiv 2601.04616](https://arxiv.org/html/2601.04616v1)

**Other context-dependent models**
- Self-attention choice model (arXiv 2311.07607, 2023): a low-rank generalisation of Halo-MNL. It needs O(m) samples versus Ω(m²) for Halo-MNL, where m is the number of products. — [arXiv 2311.07607](https://arxiv.org/abs/2311.07607v2)
- FATE / FETA (Pfannschmidt, Gupta & Hüllermeier):
  - FATE embeds each object, averages the embeddings into a context representative, and scores each object conditional on that average.
  - FETA is a first-order (pairwise) decomposition of context-dependent utility.
  - Code is in the `csrank` package. The authors say the theory of which context effects these models capture is "still weakly developed".
  — [arXiv 1901.10860](https://arxiv.org/pdf/1901.10860); [csrank](https://pypi.org/project/csrank/)
- XTra (NeurIPS 2026 listing): a transformer that splits utility into intrinsic, assortment-context and basket effects, tested on retail data. No numbers were retrieved. — [NeurIPS 2026](https://neurips.cc/virtual/2026/171786)

**RUMBoost (arXiv 2401.11954, 2024)**
- Each alternative's utility is an alternative-specific constant plus a sum of per-variable LightGBM ensembles, with softmax across alternatives and optional monotone and interaction constraints.
- LPMC holdout CE: MNL 0.7085, unconstrained LightGBM 0.6537, RUMBoost-GBUV 0.6737. The constrained model trails unconstrained GBDT by about 0.02.
- The paper does not describe initialising from MNL utilities or using them as offsets.
— [ar5iv 2401.11954](https://ar5iv.labs.arxiv.org/html/2401.11954)

### Inferences
- In every source above, the gains over MNL come from three things: (a) nonlinear utility, (b) latent heterogeneity, and (c) set-dependent (halo or decoy) effects. If the generator really is P ∝ exp(β·u·v + γ·rep) with a constant c, none of (a)–(c) exists at the population level. The experiments with an MNL ground truth (RUMnet Setting 1; Assort-Net Tables 2 and 3) show the best achievable result is a tie with the well-specified MLE or Bayes model.
- Our posterior-predictive MNL feature is itself a continuous mixture of MNLs (integrating over posterior uncertainty in u). It is therefore already the "RUMnet-style" model with the right mixing distribution. That explains why the slate transformer ties LightGBM.
- Ranking by expected AUC gain for our setting:
  1. Heterogeneity extensions of the structural model: per-user temperature (β_u), per-user outside utility (c_u), and possibly per-user γ. These are the only kind of gain RUMnet shows survives when the utility is linear (Settings 3 and 4).
  2. A check for nonlinear utility of u·v, e.g. a learned spline f(u·v) inside the softmax (the DeepMNL/RUMBoost idea).
  3. Context/halo models (DeepHalo, TCNet), which should give no gain if the generator has no set effects.
  4. Generic deep set models, which can only tie.

### Gaps
- No 2023–2026 paper was found that reports neural-choice results on data generated by an MNL with low-dimensional latent embeddings u·v (as in our case).
- RUMnet's Setting 1 numbers are only available as a figure (an NLL band of about 2.1–2.3), not exact values.
- TCNet and DeepHalo do not report synthetic MNL-ground-truth results.

---

## 2. Outside option / no-purchase estimation with heterogeneous consumers

### Takeaway
The standard tools are:
- an always-available no-purchase alternative with a learned utility (all the neural papers above do this);
- latent-class or mixed MNL estimated by EM, Frank-Wolfe (conditional gradient), or Bayesian methods;
- rank-based or nonparametric models estimated by EM.

Heterogeneity in how often users choose no-click is the most promising remaining misspecification in our setting.

### Cited Findings
- Hu, Simchi-Levi & Yan (NeurIPS 2022; Management Science) give a Frank-Wolfe algorithm that learns both the mixture weights and the component logit parameters of a mixed MNL. It converges for any number of mixtures and comes with a sample-complexity analysis. — [NeurIPS 2022 paper](https://proceedings.nips.cc/paper_files/paper/2022/file/3d6d1bdb10e7c4855721bc44e992585c-Paper-Conference.pdf); [Mgmt Sci](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.2022.03792)
- Jagabathula, Subramanian & Venkataraman (Management Science 2020) fit the mixing distribution of a mixture of logits nonparametrically. They pose likelihood maximisation as a convex program solved by conditional gradient. The method grows the support of the mixing distribution step by step, and they report speed and fit gains over EM. — [Mgmt Sci 10.1287/mnsc.2019.3373](https://pubsonline.informs.org/doi/fpi/10.1287/mnsc.2019.3373)
- van Ryzin & Vulcano (Operations Research 2017) use EM to jointly estimate customer arrival rates and a rank-based choice distribution that includes the no-purchase option, from sales and availability data. — [Oper. Res. 10.1287/opre.2016.1559](https://pubsonline.informs.org/doi/10.1287/opre.2016.1559)
- Cho, Ferguson, Pekgün & Vakhutinsky (M&SOM 2023) combine clustering with a mixture of MNLs and estimate it with Bayesian inference, for settings where no-purchases are unobserved and customers are heterogeneous. — [IDEAS M&SOM 2023](https://ideas.repec.org/a/inm/ormsom/v25y2023i4p1245-1262.html)
- Fiebig, Keane, Louviere & Wasi (Marketing Science 2010) introduce G-MNL, which nests scale-heterogeneity MNL (S-MNL) and mixed logit:
  - Much of the apparent taste heterogeneity is a pure scale effect, where all weights move up or down together. Some consumers simply choose more randomly.
  - Across 10 datasets, models with scale heterogeneity (G-MNL or S-MNL) beat mixed logit on BIC/CAIC in all 10.
  — [IDEAS abstract](https://ideas.repec.org/a/inm/ormksc/v29y2010i3p393-421.html); [INFORMS](https://pubsonline.informs.org/doi/fpi/10.1287/mksc.1090.0508)
- In RUMnet, the outside option is coded as an extra alternative with zero features and a no_purchase dummy. — [arXiv 2207.12877 App. E](https://arxiv.org/pdf/2207.12877)

### Inferences
- In our generator, P(no click) = e^c / (e^c + Σ_j exp(β u·v_j + γ rep_j)). Per-user differences in no-click rates can come from either a per-user c_u or a per-user temperature β_u. The two have different signatures:
  - β_u changes how sharp the within-slate distribution is.
  - c_u shifts the outside share without changing the within-slate ranking.
- Within-slate rank features cannot separate these, but per-user statistics can: the user's empirical no-click rate, and the average posterior probability of the clicked item. This is the S-MNL/G-MNL point applied to our setting.
- Under global AUC, errors in event-level P(no click) affect all 10 rows of an event at once, so they shift the event's ranking against every other event. Per-user c_u and β_u estimates with Bayesian shrinkage (hierarchical prior, empirical Bayes) are the most direct structural fix.
- A 2-class or 3-class latent-class MNL fitted by EM (or Frank-Wolfe) on (β, c, γ) is a cheap test of whether the "single MNL" hypothesis hides segments. If the fitted mixture does not improve held-out NLL over the single MNL, heterogeneity is not the missing piece.

### Gaps
- No 2023–2026 paper was found that targets no-purchase estimation for slates of recommendation candidates with latent embedding utilities specifically.
- The quantitative results of Hu et al. and of Cho et al. were not retrieved. Only their methods are cited.

---

## 3. Do flexible models help when the generator IS an MNL? Where misspecification can remain

### Takeaway
No, as long as the MNL is correctly specified and well estimated. MLE or Bayes is asymptotically optimal, and flexible models at best tie and lose slightly in finite samples. Any remaining gain must come from:
- misspecification of the fitted MNL relative to the generator (per-user β, c or γ; a nonlinear link of u·v; interactions between repeat and taste);
- estimation error in the user and item vectors, where a better posterior helps more than a better architecture.

### Cited Findings
- With an MNL ground truth, MLE is "provably asymptotically optimal". Flexible networks lose about 0.01–0.02 CE to the correctly specified MNL MLE even with 100k samples (2.914–2.921 vs 2.903; oracle 2.900). — [arXiv 2208.09325 Tables 2–3](https://arxiv.org/pdf/2208.09325)
- RUMnet with an MNL ground truth "almost recover[s] the ground truth's performance" and is insensitive to depth and K. Under nonlinear utility, depth helps. Under latent classes, K helps. — [arXiv 2207.12877 §5.2](https://arxiv.org/pdf/2207.12877)
- Model-free learners (random forests) degrade toward random guessing as the dimension grows, even when the truth is MNL. Structured RUM models do not. — [arXiv 2207.12877 §6.4](https://arxiv.org/pdf/2207.12877)
- Scale heterogeneity (per-person temperature) is common and empirically important in real choice data. — [Fiebig et al. 2010](https://ideas.repec.org/a/inm/ormksc/v29y2010i3p393-421.html)

### Inferences
The following are candidate places where the generator could differ from our fitted model. Each can be tested by adding one parameter to the Bayesian MNL and checking held-out NLL.
- **Per-user β_u (temperature), S-MNL style.** Diagnostic: bin users by posterior confidence and check calibration of P(clicked item) within slate.
- **Per-user c_u (outside utility).** Diagnostic: residual variance of no-click rates across users beyond binomial noise.
- **Nonlinear f(u·v).** Fit a monotone spline of the cosine inside the softmax. Because u and v are uniform on S^7, cosines are concentrated near 0 with SD ≈ 1/√8 ≈ 0.35, so a nonlinearity in the tails would show up only on a small number of rows.
- **Repeat effects interacting with taste or time,** e.g. γ that differs with recency or with u·v.
- **Item-level popularity or bias terms b_j,** if the generator has them.
- **Posterior quality.** With 8-dim vectors and few events per user, AUC is likely limited by uncertainty in u_i and v_j. Improvements could come from a better prior (e.g. the exact uniform-on-sphere prior via von Mises–Fisher posteriors rather than Gaussian approximations), joint updates of users and items, and full posterior-predictive integration instead of plug-in estimates.

These follow from the MNL-optimality results above, but none were tested in the literature on this exact generator.

### Gaps
- No paper found quantifies AUC (rather than NLL) gains of flexible models over a correctly specified MNL.
- Nothing was found on posterior-predictive vs plug-in MNL for spherical latent embeddings.

---

## 4. Practical guidance: combining a structural choice model with a GBDT for global AUC

### Takeaway
The literature offers boosting inside a RUM (RUMBoost), hybrid ranking-plus-calibration losses for CTR (JRC), and evidence that structure beats model-free learners in high dimensions. No paper was found on an "MNL as offset, then GBDT residual" scheme for choice data specifically. On first principles, the most promising combination is to start the GBDT from the structural log-odds and let it learn only residual corrections. Event-level no-click calibration matters for global AUC.

### Cited Findings
- RUMBoost builds per-alternative utilities from LightGBM ensembles inside a softmax, with monotone and interaction constraints. It recovers most of the gap between MNL and unconstrained GBDT (CE 0.6737 vs MNL 0.7085 vs LightGBM 0.6537 on LPMC). — [ar5iv 2401.11954](https://ar5iv.labs.arxiv.org/html/2401.11954)
- JRC (Sheng et al., KDD 2023, Alibaba) jointly optimises ranking and calibration:
  - It contrasts logits across samples with different labels, and ties the predicted probability to the difference between logits.
  - It reports gains in both ranking and calibration on public and industrial data, plus online A/B tests, and went live in May 2022.
  - The AUC figures were not retrieved.
  — [arXiv 2208.06164](https://arxiv.org/pdf/2208.06164); [abs](https://arxiv.org/abs/2208.06164v1)
- Random forests overfit and lose to structured choice models when assortments are large or high-dimensional (Expedia NLL: RF 2.712 vs RUMnet 2.018). Tree models fed raw slate features can therefore underuse the choice structure. — [arXiv 2207.12877](https://arxiv.org/pdf/2207.12877)

### Inferences
These are not sourced to a specific paper; they are recommendations based on the findings above.
- **Offset and residual learning.** Pass the logit of the structural posterior-predictive P(click_j) as LightGBM `init_score` (a base margin), so the trees learn only corrections. Use a strong learning-rate shrinkage. A residual model that stays at zero when the structure is correct is safer than one that has to re-learn the MNL from about 120 features.
- **Choice-consistent output.** After the GBDT, renormalise within the event: p_j' ∝ exp(score_j) together with a learned no-click score. This keeps Σ_j p_j + p_0 = 1, which matters for global AUC because it pools across events. It is the softmax head that RUMBoost, TCNet and the other papers use.
- **Two-stage factorisation.** Write P(click_j) = P(any click | event) × P(j | click, slate). Fit the "any click" part with user-propensity and log-sum-exp features, against the structural e^c / (e^c + Σ_j e^{u_j}). Fit the within-slate part with the MNL softmax plus a GBDT residual. The two parts have different error sources: c_u and β_u heterogeneity for the first, and taste-estimate error for the second.
- **Why LambdaRank and stacking failed.** Within-slate ranking losses ignore the between-event comparisons that global AUC rewards. A JRC-style hybrid (pointwise log-loss plus a within-event softmax term) is only worth testing if within-event ranking is the bottleneck. Given the MNL-optimality results, the event-level no-click level is the likelier bottleneck.

### Gaps
- No peer-reviewed source was found that benchmarks "structural choice model as GBDT offset" against stacking for AUC.
- The JRC AUC deltas were not extracted.
- LightGBM `init_score` semantics were not re-verified from documentation in this session.
