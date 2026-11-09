# Uncertainty-aware / Bayesian click prediction: turning embedding uncertainty into better-ranked predictions

Context: 8-dim unit-sphere user/item tastes, softmax over 10 candidates of beta*u.v plus a repeat bonus, with a no-click outside option. We already use the one-sided vMF posterior predictive E[exp(beta u.v)] = c8(kappa)/c8(|kappa*mu + beta*v|), and we shrink item vectors by A8(s*n_item). Notation: nu = d/2 - 1 = 3, c_d(k) ∝ k^nu / I_nu(k), A_d(k) = I_{d/2}(k)/I_{d/2-1}(k).

Ranked shortlist of things to try (my ranking, justified in the sections below):
1. **Exact joint user+item vMF predictive (Gegenbauer / Funk–Hecke series).** This is my own derivation, and I checked it numerically. It replaces "one-sided vMF on the user plus a shrunk item point estimate". It is the highest expected benefit for cold items.
2. **Mean-field Gaussian-softmax (Lu, Ie & Sha) for the softmax-with-outside-option denominator.** Today we use the ratio of expectations E[e^{s_j}]/(1+Σ E[e^{s_k}]). Mean-field corrects the bias in that ratio and is cheap.
3. **Count-dependent uncertainty schedules as features or priors**, e.g. sigma_i = alpha/(1+n_i)^gamma (Jeunen 2026), plus explicit epistemic-uncertainty features for the GBDT stack (CREU, EUMR).
4. **Gaussian (non-spherical) closed form** E[exp(beta u^T v)] with Gaussian uncertainty on both sides. It is a fallback or extra feature, and I checked it numerically.
5. Exploration-type methods (Thompson sampling / ENR, vMF-exp, DINOSAUR). These matter less for offline AUC and are listed for completeness.

## Q1. Recent Bayesian / probabilistic-embedding work for recommendation and CTR (2023–2026)

### Takeaway
Recent recommendation work on embedding uncertainty is mostly about **exploration, coverage and cold start**. Typical methods are Gaussian or vMF sampling, ensembles and EpiNets. Few papers report a clean offline-AUC gain from posterior-predictive scoring alone. The most transferable concrete recipes are: (a) uncertainty that shrinks with interaction count, (b) Gaussian embeddings for cold items with learned priors, and (c) epistemic-uncertainty features or gating.

### Cited Findings
- **DINOSAUR (Jeunen, arXiv June 2026).**
  - It turns a point-estimate retriever into an uncertainty-aware one. It indexes S samples per item and can also sample the user embedding, so retrieval "marginalises over embedding uncertainty". It needs no architecture changes and recovers point-estimate retrieval as uncertainty vanishes. — [arXiv 2606.04603](https://arxiv.org/abs/2606.04603)
  - Per-item std is **sigma_i = alpha/(1+n_i)^gamma** with alpha=0.1 and gamma=0.25, where n_i is the interaction count. Perturbations are unit-direction noise scaled by sigma_i. The experiments fix S_u = 1, so only the item side is studied. — [arXiv 2606.04603 html](https://arxiv.org/html/2606.04603v1)
  - Results on MovieLens-32M with iALS, d=128, K=1000:

    | Method | Recall@1000 | Coverage |
    |---|---|---|
    | Flat | 0.9247 | 16.01% |
    | IVFFlat | 0.9135 | 23.52% |
    | DINOSAUR S=5 | 0.9094 | 62.97% |

    In the least-popular quintile, coverage goes from 0% to 81.88%. The trade is coverage against a small recall loss, not an accuracy gain. — [arXiv 2606.04603 html](https://arxiv.org/html/2606.04603v1)
- **Epistemic Neural Recommendation (ENR, Zhu & Van Roy, CIKM 2023).**
  - It uses an EpiNet-style auxiliary network: one function predicts the mean, a separate one estimates uncertainty, and an epistemic index draws posterior samples for Thompson sampling. — [arXiv 2306.14834](https://arxiv.org/html/2306.14834v1)
  - In two large-scale real-world experiments it reports **at least +9% CTR** and at least +6% ratings over neural contextual-bandit baselines. It matches the best baseline with at least 29% fewer interactions, at orders of magnitude less compute. These numbers are from the authors' abstract. — [Meta AI](https://ai.meta.com/research/publications/scalable-neural-contextual-bandit-for-recommender-systems)
- **vMF-exp (Bendada, Salha-Galvan et al., Deezer; 2024 workshop, 2025 arXiv).**
  - It samples a state embedding from a vMF centred on the user's hyperspherical embedding, then explores its nearest-neighbour actions.
  - Under its assumptions it asymptotically matches Boltzmann (softmax) exploration probabilities without computing the full softmax.
  - It reports +11% liked recommended songs and +35% playlist diversity at Deezer. — [arXiv 2507.00518](https://arxiv.org/html/2507.00518v1); [ICML 2024 workshop pdf](https://www.lamsade.dauphine.fr/~cazenave/papers/vmfexp-icml2024-workshop.pdf)
- **W-GAT (2024, IEEE TCSS 2025).**
  - It learns a Gaussian embedding for each user and item, with a graph attention network built on the Wasserstein distance.
  - It argues that KL-based similarity between Gaussian embeddings "suffers from degradation problem and demands an exponential number of samples". — [arXiv 2404.05962](https://arxiv.org/html/2404.05962v1)
- **VELF (JD.com, WWW 2022; foundational).**
  - It treats CTR ID embeddings as distributions with learned, parameterised priors drawn from side information.
  - For very rare or new IDs, the prior means stand in for the unreliable posteriors. This is the same idea as our A8 shrinkage toward 0. — [arXiv 2201.10980](https://arxiv.org/pdf/2201.10980)
- **EUMR (Li & Kong, Neurocomputing 2025/26).** It models warm items' feature embeddings as multivariate Gaussians and estimates each distribution's uncertainty from the variance of statistics, for cold-start item recommendation. It claims consistent offline and online gains; I did not see the numbers. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0925231225028164)
- **CREU (Xiang et al., 2025).** It uses epistemic uncertainty to improve cold-start CTR prediction. — [arXiv 2502.16256](https://arxiv.org/html/2502.16256)
- **Uncertainty-aware adaptive recommendation across the user lifecycle (arXiv 2605.17788, 2026).** It separates out epistemic uncertainty and filters high-uncertainty items for low-activity users. An online A/B test showed fewer detrimental recommendations; it reports no offline AUC. — [arXiv 2605.17788](https://arxiv.org/html/2605.17788v1)
- **Predictive Relevance Uncertainty (PRU, Amazon, WWW 2024).** It gives single-pass uncertainty for CTR models, based on distance to the training data's predictive-relevance samples. It is used for selective prediction, OOD detection and active learning. — [Amazon Science pdf](https://cdn.amazon.science/c1/54/3c69ac7548fb8e76a7870bbe9ce0/predictive-relevance-uncertainty-for-recommendation-systems.pdf)
- **Bayesian deep learning for CTR (Entropy 2023).** It uses MC dropout and separates epistemic from aleatoric uncertainty, with mutual information as the epistemic measure. — [PMC10048037](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10048037/)
- **BDECF (2025).** It is a Bayesian deep-ensemble CF model with epistemic uncertainty, for rating prediction. — [arXiv 2504.10753](https://arxiv.org/html/2504.10753v1)

### Inferences
- The industrial "uncertainty" literature mostly uses uncertainty to choose what to show: exploration, coverage, risk filtering. Our task is to rank given impressions for AUC. So the parts that transfer are the **predictive-averaging formulas**, not the bandit machinery.
- The sigma_i ∝ (1+n)^(-gamma) schedule with gamma=0.25 is heuristic. For a vMF posterior with a uniform prior, the concentration grows roughly linearly in n (kappa ≈ beta*|Σv|). That is a principled count-to-uncertainty map, which we already have via A8(s*n).
- Exact posterior predictive (Q2) should help most where exact and plug-in differ most: cold items, cold users, and pairs where both are moderately uncertain.

### Gaps
- I found no 2024–2026 CTR paper that reports an offline AUC gain from replacing point-estimate dot products with posterior-predictive expectations alone. Most report exploration or online metrics.
- I did not obtain CREU's and EUMR's AUC tables.
- I could not confirm the 2025 session-based paper (arXiv 2504.10005, Balcer & Lipinski) as a vMF method; its abstract mentions only a "stochastic process in the latent space" and a uniformity regulariser. — [arXiv 2504.10005](https://arxiv.org/abs/2504.10005)

## Q2. Joint uncertainty over BOTH user and item vectors in a dot-product model (closed forms / approximations, incl. vMF)

### Takeaway
There is an **exact, cheap series** for E[exp(beta u.v)] when u ~ vMF(mu_u, kappa_u) and v ~ vMF(mu_v, kappa_v) are independent. It is the Gegenbauer expansion of exp(beta x) combined with Funk–Hecke vMF moments. I derived it and checked it by Monte Carlo. For Gaussian embeddings, the joint MGF is also closed form. Our current method makes the user side exact and only shrinks the item side, so it **substantially underestimates** the joint expectation. In one test it gave 1.22 against the exact 1.97.

### Cited Findings
- **vMF density and normaliser** on S^{d-1}: f(x) = C_d(kappa) exp(kappa mu^T x), with C_d(kappa) = (2π)^{-d/2} kappa^{d/2-1} / I_{d/2-1}(kappa). — [TensorFlow Probability VonMisesFisher](https://www.tensorflow.org/probability/api_docs/python/tfp/substrates/numpy/distributions/VonMisesFisher)
- The vMF concentration kappa is used directly as an interpretable uncertainty measure for hyperspherical embeddings (probabilistic contrastive learning; vision and OOD experiments). — [arXiv 2405.16460](https://arxiv.org/html/2405.16460v1)
- **Gaussian–sigmoid probit approximation** (Bishop / MacKay): E[sigma(a)], a ~ N(mu, s^2), ≈ sigma(mu / sqrt(1 + lambda0*s^2)), with lambda0 = π/8 or 3/π². — [Lu, Ie & Sha, arXiv 2006.07584](https://arxiv.org/pdf/2006.07584)
- Lu et al. note that the Gaussian-softmax approximation is **exact in the last-layer setting where the logit is linear in the uncertain parameter**. For us that holds when only one side (u or v) is uncertain, because then s = beta*u.v is Gaussian under a Gaussian posterior. — [arXiv 2006.07584](https://arxiv.org/pdf/2006.07584)

### Inferences (derivations; I verified both numerically, see below)

**(A) Exact joint vMF predictive.** This is the top recommendation. Let nu = d/2 - 1 (nu = 3 for d = 8), let x = mu_u . mu_v, and let C_n^nu be the Gegenbauer polynomials. Define r_n(kappa) = I_{nu+n}(kappa)/I_nu(kappa). Note that r_1 = A_d, the mean resultant length we already use.

- **Step 1.** Expand the exponential (Gegenbauer expansion of the plane wave):
  exp(beta t) = Γ(nu) (beta/2)^{-nu} Σ_{n≥0} (nu+n) I_{nu+n}(beta) C_n^nu(t)
- **Step 2.** Funk–Hecke gives E_{u~vMF(mu,kappa)}[C_n^nu(u.w)] = r_n(kappa) C_n^nu(mu.w). Apply it to u, then to v. Independence gives:
  **E[exp(beta u.v)] = Γ(nu)(beta/2)^{-nu} Σ_n (nu+n) I_{nu+n}(beta) r_n(kappa_u) r_n(kappa_v) C_n^nu(mu_u . mu_v)**
- **Checks.**
  - For kappa_v → ∞, r_n → 1, and the formula collapses to our current one-sided formula.
  - For kappa_u = kappa_v = 0 it gives the uniform-sphere value Γ(nu+1)(beta/2)^{-nu} I_nu(beta).
  - Each extra order is damped by r_n(kappa_u) r_n(kappa_v) and by I_{nu+n}(beta), so the series converges quickly. For beta ≤ ~10, roughly 20–40 terms are plenty.
- **Implementation.** Precompute I_{nu+n}(beta) once. r_n(kappa) is a function of kappa only, so tabulate it on a grid of kappa = s*n_clicks. C_n^nu(x) follows a 3-term recurrence, so the cost per row is O(N_terms).
- **Inputs for our model.**
  - User posterior: kappa_u*mu_u = beta*Σ(clicked v), as now.
  - Item posterior: kappa_v = s*item_clicks, mu_v = the item's estimated direction. This replaces the A8 shrinkage.
- **Numerical check (d=8, beta=4, kappa_u=3, kappa_v=10, random mu's):**

  | Method | E[exp(beta u.v)] |
  |---|---|
  | Series | 1.9686 |
  | Monte Carlo, 400k draws | 1.9700 |
  | Plug-in exp(beta mu_u.mu_v) | 0.370 |
  | Current one-sided, item shrunk by A8 | 1.223 |

  So the current method under-weights joint uncertainty, which is large when both kappas are small.
- **Caveat.** This assumes the user and item posteriors are independent. In our model they are not: the user posterior uses the same item vectors that are uncertain. The independence approximation is standard (it is mean-field).

**(B) Gaussian closed form for both sides.** Take u ~ N(m_u, aI) and v ~ N(m_v, bI), independent, with beta²ab < 1:
**E[exp(beta u^T v)] = (1 - beta²ab)^{-d/2} · exp( [beta m_u.m_v + (beta²/2)(a|m_v|² + b|m_u|²)] / (1 - beta²ab) )**
- Derivation: integrate over u first to get exp(beta m_u^T v + beta² a |v|²/2), then take the Gaussian expectation of an exponential-quadratic in v.
- For general covariances, replace the scalars with det(I - beta² Σ_u^{1/2} Σ_v Σ_u^{1/2})^{-1/2} and the corresponding quadratic form.
- Numerical check (d=8, beta=2, a=0.05, b=0.1): closed form 0.9675 vs MC (2M draws) 0.9686.

**(C) Moments of the score.** These are useful as GBDT features or for the probit/mean-field formulas in Q3.
- Gaussian: E[u.v] = m_u.m_v, and Var[u.v] = m_u^T Σ_v m_u + m_v^T Σ_u m_v + tr(Σ_u Σ_v).
- vMF: E[u.v] = A(kappa_u) A(kappa_v) mu_u.mu_v. This is the n=1 term of (A).
- vMF second moment: it follows from the n=2 Gegenbauer term plus E[(u.v)²] for uniform directions. This is my inference; I did not find it in a cited source.

### Gaps
- I found no 2023–2026 recsys paper that uses the Gegenbauer/Funk–Hecke series for a vMF–vMF dot-product MGF. A web search turned up no closed form. The expansion of exp(beta t) and the Funk–Hecke vMF moments are classical directional statistics (Mardia & Jupp, *Directional Statistics*), but I did not fetch a URL for them. The formula above should be treated as **our derivation, validated by Monte Carlo**.
- I found no source for a Laplace approximation of user and item embeddings in a softmax recommender from 2024–2026.

## Q3. Posterior predictive for softmax / multinomial logit with an outside option under parameter uncertainty

### Takeaway
The exact quantity is P(j) = E[ e^{s_j} / (1 + Σ_k e^{s_k}) ], which is not E[e^{s_j}] / (1 + Σ_k E[e^{s_k}]). The mean-field Gaussian-softmax family (Lu, Ie & Sha 2020; Daunizeau 2017) gives cheap closed-form corrections. For ranking within a session, the ratio form keeps the order of the E[e^{s_j}] numerators. But **global AUC compares rows across sessions**, so denominator bias matters, especially the outside-option share.

### Cited Findings
- **Mean-field Gaussian-softmax (mfGS)** (Lu, Ie & Sha, arXiv 2006.07584, building on Daunizeau arXiv 1703.00091). Rewrite softmax_k = 1 / (1 + Σ_{i≠k} exp(-(a_k - a_i))), then apply the probit/sigmoid approximation to each pairwise term. — [arXiv 2006.07584](https://arxiv.org/pdf/2006.07584)
  - **mf0** ignores the variance of the other logits. It is a softmax with a per-class temperature T_k = sqrt(1 + lambda0 s_k²): e_k ≈ softmax_k(mu / T).
  - **mf1** treats the logits as independent. With (a_k - a_i) ~ N(mu_k - mu_i, s_i² + s_k²):
    e_k ≈ 1 / (1 + Σ_{i≠k} exp( -(mu_k - mu_i) / sqrt(1 + lambda0 (s_i² + s_k²)) )).
  - **mf2** uses the full covariance, s_i² + s_k² - 2 s_ik.
  - lambda0 = π/8 or 3/π².
  - Results: all mean-field variants beat Monte Carlo sampling of the Gaussian-softmax integral on both in-domain and OOD metrics. Overall the method is "on par" in-domain and strongest on OOD detection, compared with deep ensembles, temperature scaling, dropout and BNNs. Exact numbers per table were not extracted.
- **Mucsányi, Da Costa & Hennig (arXiv 2502.03366, v4 Feb 2026).**
  - They argue the Gaussian-softmax predictive has no analytic solution and MC is costly and noisy.
  - They propose replacing softmax with an **element-wise normCDF or sigmoid link**, so the Gaussian predictive becomes exact in closed form.
  - Alternatively, they approximate the Gaussian pushforward with a **Dirichlet via moment matching**.
  - They report better uncertainty quantification than MC with Laplace, HET and SNGP on ImageNet and CIFAR, without MC overhead. — [arXiv 2502.03366](https://arxiv.org/abs/2502.03366)
- The multi-class probit approximation built on Lu et al. is also derived in the NeurIPS 2022 "Posterior Refinement" supplement. — [NeurIPS 2022 supplement](https://papers.neurips.cc/paper_files/paper/2022/file/c3f9c42965b7572d4f06ec0e983df0aa-Supplemental-Conference.pdf)

### Inferences
- **Concrete recipe for our model.** For each impression with candidates k = 1..10 and an outside option fixed at logit 0:
  1. Get each candidate's score moments: mu_k = E[beta u.v_k + repeat_k] and s_k² = Var. Use the vMF or Gaussian moments from Q2(C).
  2. Apply mf1 with the outside option as a zero-variance class:
     P(j) ≈ 1 / ( exp(-mu_j/sqrt(1+lambda0 s_j²)) + Σ_{i≠j} exp(-(mu_j - mu_i)/sqrt(1+lambda0(s_i²+s_j²))) )
  3. Treat lambda0 as a fitted parameter, since lambda0 is effectively a calibration knob. With the outside option this costs one extra parameter.
- **Cross-candidate covariance.** All candidates in a row share the same uncertain user vector u, so their scores are positively correlated: s_ik = beta² v_i^T Σ_u v_k. mf2 lets that shared uncertainty cancel in the pairwise differences. This matters for the within-session split. The candidate-versus-outside-option term has no such cancellation, so user uncertainty mostly shifts the **click / no-click** mass. That is plausibly where global AUC gains sit.
- **Alternative hybrid.** Keep our exact vMF numerators N_k = E[e^{s_k}] and correct only the denominator with a second-order (delta-method) term:
  E[X/(1+Y)] ≈ E[X]/(1+E[Y]) - Cov(X,Y)/(1+E[Y])² + E[X] Var(Y)/(1+E[Y])³
  - X = e^{s_j}, and Y = Σ_k e^{s_k} (Y includes X).
  - The needed second moments E[e^{s_j + s_k}] are again vMF MGFs, with beta*(v_j + v_k) in place of beta*v, so they are closed form via the same c_d ratio.
  - This is standard Taylor expansion of a ratio, not taken from a cited paper.
- For a GBDT stack, the cheapest high-value additions are features such as **s_k (score std)**, **the mf1 probability**, and **(exact joint predictive) − (current one-sided predictive)**.

### Gaps
- I found no 2023–2026 paper that applies mean-field Gaussian-softmax to a recommender's softmax with an outside option ("no-click"). The econometrics mixed-logit literature covers random coefficients but was not searched in depth here.
- I did not extract Lu et al.'s exact table numbers.

## Q4. Empirical evidence that posterior-predictive scoring beats point estimates (AUC / calibration, cold users or items)

### Takeaway
The evidence is indirect. In ML generally, closed-form Gaussian-softmax predictives improve calibration and OOD over MC and plug-in. In recsys, uncertainty-aware methods win on exploration, coverage and cold start. **Our own result (0.8159 → 0.8237 global AUC) is stronger evidence than anything I found in the literature for offline AUC.**

### Cited Findings
- Mean-field Gaussian-softmax beats MC sampling of the same Gaussian on in-domain and OOD metrics, and is competitive with deep ensembles. — [arXiv 2006.07584](https://arxiv.org/pdf/2006.07584)
- Sampling-free normCDF/sigmoid and Dirichlet predictives improve uncertainty quantification over MC softmax on ImageNet and CIFAR. — [arXiv 2502.03366](https://arxiv.org/abs/2502.03366)
- ENR: at least +9% CTR and at least +6% ratings online; uses at least 29% fewer interactions to reach the same performance. — [arXiv 2306.14834](https://arxiv.org/html/2306.14834v1)
- DINOSAUR: coverage@1000 rises from 23.5% to 63.0%, and to 81.9% on the least-popular quintile, for a 0.004 recall cost. — [arXiv 2606.04603](https://arxiv.org/html/2606.04603v1)
- Alibaba DUAL (2020; foundational): a GP prior over CTR gives uncertainty estimates; reported +8.2% social welfare and +8.0% revenue in an online A/B test. — [arXiv 2012.02298](https://ar5iv.labs.arxiv.org/html/2012.02298)
- FAB-COST (2020; foundational): EP/ADF posteriors instead of Laplace for logistic contextual-bandit cold start; reported at one point more than 16% more clicks, on 670k+ autotrader impressions. — [arXiv 2008.08038](https://arxiv.org/pdf/2008.08038)

### Inferences
- Expected AUC gains from the upgrades ranked at the top of this document should concentrate on rows where **both** user and item have few clicks. Evaluate AUC by (user-clicks bucket × item-clicks bucket) to confirm.
- On calibration: global AUC across rows is sensitive to probability scale across users. That is why moving uncertainty into the click-vs-outside-option mass (Q3 inferences) is likely to matter more than within-session reordering.

### Gaps
- I found no 2024–2026 study that reports offline AUC broken down by cold and warm users for posterior predictive versus plug-in dot-product scoring.

## Q5. Hyperspherical embeddings with vMF likelihoods in recommenders (2023–2026)

### Takeaway
vMF on the sphere shows up in recommenders mostly as an **exploration sampler** (Deezer vMF-exp) and as a **concentration-as-uncertainty** idea (probabilistic contrastive learning). I found no 2023–2026 recommender that uses a full vMF likelihood or posterior over both users and items for CTR scoring. Our approach, extended with the joint series in Q2(A), appears to be ahead of the published recsys work on this point.

### Cited Findings
- vMF-exp samples a vMF around the user embedding and explores the nearest-neighbour items. It is asymptotically equivalent to Boltzmann exploration while scaling to millions of actions, and gave +11% liked songs and +35% diversity at Deezer. — [arXiv 2507.00518](https://arxiv.org/html/2507.00518v1)
- An ICLR 2025 tiny paper validates vMF-exp on GloVe vectors, because the original work lacked public real-world data. — [FPI ICLR 2025 Tiny Paper](https://www.lamsade.dauphine.fr/~cazenave/papers/FPI_ICLR_2025_Tiny_Paper.pdf)
- Probabilistic contrastive learning uses kappa as an explicit, interpretable uncertainty measure on the hypersphere. — [arXiv 2405.16460](https://arxiv.org/html/2405.16460v1)
- The vMF loss (Scott, Gallagher & Mozer 2021; foundational) gives competitive and better-calibrated classifiers on spherical embedding geometries. — [arXiv 2103.15718](https://arxiv.org/pdf/2103.15718)

### Inferences
- In our generator the true vectors are uniform on S^7, so a uniform prior with a vMF likelihood term exp(beta u.v) is conjugate for u given v. That is why the one-sided formula is exact.
- The remaining approximation errors are, in order of likely size:
  1. ignoring item-direction uncertainty jointly, fixed by Q2(A);
  2. the ratio-of-expectations softmax, addressed in Q3;
  3. ignoring user–item posterior coupling, which no simple closed form handles. Our candidates are a few rounds of alternating vMF updates (variational mean-field / CAVI) and the "softmax over 10 candidates" likelihood (exact vMF conjugacy holds only for the numerator; the softmax denominator breaks conjugacy).
- A possible refinement of step 3: the softmax-over-candidates likelihood also carries information from **non-clicked** shown items, which push u away. A first-order version is kappa*mu = beta*(Σ clicked v − Σ_shown p_k v_k), using the model's own p_k from the previous iteration. This is a Laplace/EM-style update and my inference; it is not from a cited source.

### Gaps
- I found no paper that applies a vMF likelihood over user–item pairs with per-user and per-item kappa to CTR prediction.
- I could not verify vMF details for arXiv 2504.10005.
