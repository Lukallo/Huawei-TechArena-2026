# Joint Bayesian inference of user and item vectors on the hypersphere under a slate MNL with an outside option

Notation used throughout. Unit sphere S^{d-1}, d = 8. Slate s belongs to user i(s) and has candidates k in S_s (|S_s| = K = 10). Utilities are eta_sk = beta u_i.v_k + gamma r_sk, with the outside option at utility c. y_sk is in {0,1}, and sum_k y_sk <= 1. Variational factors are q(u_i) = vMF(m_i, k_i) and q(v_j) = vMF(n_j, l_j). A_d(k) = I_{d/2}(k)/I_{d/2-1}(k) is the Bessel ratio. The vMF moments are E[u] = A_d(k) m and S = E[uu^T] = (A_d(k)/k) I + (1 - d A_d(k)/k) m m^T. The trace of S is 1, which checks the formula (standard vMF identity, derived here and not taken from a cited source).

## Q1. VI / EM for vMF latent factor models, and handling the softmax likelihood (JJ/Bohning bounds, Polya-Gamma, Laplace on the sphere)

### Takeaway
I found no published "vMF-vMF matrix factorization with a softmax choice likelihood". The parts needed to build one are well established, though. Polya-Gamma (PG) augmentation, or the equivalent Jaakkola-Jordan (JJ) quadratic bound, makes each item's conditional likelihood exactly Gaussian-form in v_j via the Holmes-Held C_sj trick. The Bohning bound, or an exact Newton/Laplace step, handles the user side, where u enters every term of the softmax. Restricted to the sphere, the resulting "Gaussian-form" factor is a Fisher-Bingham density. A Laplace approximation in the tangent space collapses it to a vMF.

### Cited Findings
- **PG identity.** For b > 0 and kappa = a - b/2: (e^psi)^a/(1+e^psi)^b = 2^{-b} e^{kappa psi} ∫ e^{-omega psi^2/2} p(omega) d omega, with omega ~ PG(b,0). Then omega | psi ~ PG(b, psi), and E[omega] = (b/(2c)) tanh(c/2). For a linear predictor x^T beta, the conditional is beta | omega ~ N(m, V) with V = (X^T Omega X + B^{-1})^{-1} and m = V(X^T kappa + B^{-1} b), where kappa_i = y_i - n_i/2 — [Polson, Scott, Windle 2013](https://arxiv.org/html/1205.0310v3)
- **Multinomial logit via PG (Holmes-Held style).** Take C_ij = log sum_{k != j} exp(x_i^T beta_k) and eta_ij = x_i^T beta_j - C_ij. Conditional on beta_{-j}, the likelihood for beta_j is exactly a binary logit in eta_ij. The update is omega_ij ~ PG(n_i, eta_ij), then beta_j ~ N(m_j, V_j) with V_j^{-1} = X^T Omega_j X + V_0^{-1} and m_j = V_j(X^T(kappa_j - Omega_j c_j) + V_0^{-1} m_0). On the glass data, an independence MH sampler failed (ill-conditioned Hessian) while PG worked — [Polson, Scott, Windle 2013, S6.3](https://arxiv.org/html/1205.0310v3)
- **PG efficiency.** On binary logit, PG beat the next-best data-augmentation scheme on all 8 datasets, typically by 200-500% in effective sample size (ESS). A well-tuned Metropolis sampler sometimes had a higher ESS per second (5 of 8 datasets). The PG Gibbs sampler for logistic regression is uniformly ergodic (Choi and Hobert) — [Polson, Scott, Windle 2013](https://arxiv.org/html/1205.0310v3)
- **The PG restriction.** The multinomial PG extension requires alternative-specific parameters, so a shared parameter such as a user vector entering all alternatives is not directly conjugate. Mixed-MNL work uses PG to avoid Metropolis steps — [Bansal et al. 2019, Polya-Gamma DA for mixed MNL](https://arxiv.org/pdf/1904.07688)
- **Gamma augmentation alternative.** A gamma-augmentation scheme for Bayesian multinomial logit decouples the category-specific updates, conditional on one auxiliary variable per subject. The conditionals are non-conjugate (MH or elliptical slice sampling) — [arXiv 2208.14537](https://arxiv.org/html/2208.14537v2)
- **JJ bound.** sigma(x) >= sigma(t) exp((x-t)/2 - lambda(t)/2 (x^2 - t^2)), with lambda(t) = (sigma(t) - 1/2)/t = tanh(t/2)/(2t), which equals the PG mean E[omega]. The bound is conjugate to a Gaussian, but "its performance can be poor". In the toy logistic test, the quadratic bound "has the largest errors for the posterior mean, and the posterior variance is severely underestimated" — [Knowles and Minka, NIPS 2011](https://proceedings.neurips.cc/paper/2011/file/5c936263f3428a40227908d5a3847c0b-Paper.pdf)
- **Softmax bounds.** The Bouchard bound is log sum_k e^{x_k} <= a + sum_k log(1 + e^{x_k - a}), combined with JJ (the "quadratic bound", conjugate, "results are often poor"). The Knowles-Minka tilted bound is E log sum_i e^{x_i} <= ½ sum_j a_j^2 v_j + log sum_i e^{m_i + (1 - 2a_i) v_i / 2}, with an O(K) fixed point a := sigma[m + ½(1 - 2a)·v]. They also compare against the multivariate Bohning quadratic bound. Their conclusion is that constraining to quadratic bounds for conjugacy is suboptimal for parameter estimates, marginal likelihood and predictive performance — [Knowles and Minka, NIPS 2011](https://proceedings.neurips.cc/paper/2011/file/5c936263f3428a40227908d5a3847c0b-Paper.pdf)
- **Bohning bound.** It is a quadratic upper bound on log-sum-exp with a fixed curvature matrix that does not depend on the variational parameter. It is less accurate than JJ-type bounds but faster — [Marlin et al. NIPS 2010 poster](https://people.cs.umass.edu/~marlin/research/presentations/nips2010-poster.pdf) (the page's certificate failed when fetched; the details come from the search snippet)
- **vMF in variational models.** In hyperspherical VAEs, vMF posteriors and priors replace Gaussians. With a uniform prior, the KL term depends only on the concentration kappa, and fixing kappa avoids KL collapse — [Xu and Durrett, EMNLP 2018](https://aclanthology.org/D18-1480/); [Davidson et al. 2018, S-VAE](https://arxiv.org/pdf/1804.00891.pdf)
- **vMF divergences.** There are closed-form f-divergences, including KL, between two vMFs and between a vMF and the uniform distribution on the sphere. These are useful for an ELBO or for monitoring convergence — [Kitagawa and Rowley 2022](https://arxiv.org/pdf/2202.05192)
- **Bayesian vMF mixtures.** Gopal and Yang have fast variational methods and collapsed Gibbs samplers for Bayesian, hierarchical and temporal vMF mixtures. The concentration M-step solves A_d(kappa) = ||sum_i q_i x_i|| / sum_i q_i — [Gopal and Yang, ICML 2014](https://proceedings.mlr.press/v32/gopal14.html); [PyTorch vMF mixture note](https://arxiv.org/pdf/2102.05340)
- **Mean-field VI for choice models.** Mean-field VI has been used for choice models with latent item attributes, log-bilinear (softmax) in user preferences times item attributes (SHOPPER). It was chosen over MCMC because it scales better in non-conjugate models — [Ruiz, Athey, Blei, SHOPPER](https://arxiv.org/pdf/1711.03560)

### Inferences (derived update equations; not copied from any one paper)

**(a) Item factor: PG / JJ, exact conditional logit.** For item j and each impression (s, j), define the offset o_sj = gamma r_sj - C_sj. Here C_sj = log(e^c + sum_{k in S_s, k != j} exp(eta_hat_sk)). eta_hat can be the current expected utilities; a better choice is log E[exp(eta)] from the existing vMF/Gegenbauer predictive. Set psi_sj = beta u.v_j + o_sj and kappa_sj = y_sj - ½.

The VB factor for PG is q(omega_sj) = PG(1, xi_sj) with xi_sj^2 = E[psi_sj^2]:

```
E[psi^2] = beta^2 tr(S_u S_v) + 2 beta o_sj E[u]^T E[v] + o_sj^2     (expectation over q(u_i) and q(v_j))
omega_bar = tanh(xi/2) / (2 xi)
```

The item log-factor is then

```
log q(v_j) = b_j^T v - ½ v^T Λ_j v + const   on |v| = 1
b_j = beta * sum_{s∋j} [ kappa_sj + omega_bar_sj * (C_sj - gamma r_sj) ] * E[u_i(s)]
      + beta * sum_{history clicks h on j} E[u_i(h)]
Λ_j = beta^2 * sum_{s∋j} omega_bar_sj * S_{u,i(s)}
```

This density is Fisher-Bingham (Kent-like) on the sphere.

**(b) Treating history clicks without slates as conjugate.** If the unobserved slate is roughly isotropic (items uniform on the sphere), then Z(u) = sum_k exp(beta u.v_k) is approximately constant in u. A history click then contributes only the linear term beta E[v] to the user's natural parameter, and beta E[u] to the item's. This makes the history clicks exactly vMF-conjugate. It matches the current approach's "sum of clicked vectors" term and justifies it.

**(c) User factor.** u enters all K+1 terms, so per-alternative PG is not conjugate. There are two options.

- **Bohning.** Prepend the outside option as row 0 with vector 0 and offset c, so M = K+1 = 11. Use A = ½(I_M - 1 1^T / M). Linearise at û (current mode) with g_s = softmax(eta_hat_s). This gives

  ```
  b_i = beta * sum_s E[V_s]^T (y_s - g_s) + beta^2 * sum_s E[V_s^T A V_s] û + beta * sum_hist E[v]
  Λ_i = beta^2 * sum_s E[V_s^T A V_s]
  E[V^T A V] = ½ ( sum_k S_{v,k} - (1/M) [ sum_k S_{v,k} + sum_{k≠l} E[v_k] E[v_l]^T ] )
  ```

  (y_s includes the no-click indicator in row 0.)
- **Exact local Laplace.** Replace A by the exact softmax curvature diag(p) - p p^T at û. This is tighter than Bohning, which never adapts its curvature. Per the Knowles-Minka results, fixed quadratic bounds give poor variances.

**(d) Collapsing to a vMF by tangent-space Laplace on the sphere.** Maximise f(v) = b^T v - ½ v^T Λ v subject to |v| = 1. Stationarity gives v* = (Λ + λ I)^{-1} b, where λ solves ||(Λ + λ I)^{-1} b|| = 1. This is a 1-D secular equation after an 8×8 eigendecomposition, the same as a trust-region subproblem. At v*, the Riemannian Hessian is -(P Λ P + λ P) with P = I - v* v*^T. Matching it to a vMF, whose Hessian is -κ P, gives

```
mean direction = v*
kappa = λ + tr(P Λ P) / (d - 1)
```

where λ = b^T v* - v*^T Λ v*. When Λ ≈ 0 this reduces to the current "natural-parameter" rule, vMF(b/|b|, |b|). The current user rule (clicked minus p-weighted skipped) is the Λ = 0, first-order special case of (c).

**(e) Hyperparameters (EM M-step).** beta, gamma and c can be updated by maximising the expected log-likelihood (a 3-D Newton step on held-out or all slates) between sweeps. Our "s" shrink factor becomes unnecessary in principle, but a tempering scalar on kappa tuned on validation is still a sensible hedge, because mean-field underestimates variance (Knowles and Minka).

### Gaps
- I found no paper implementing VI with vMF factors on both sides of a bilinear softmax. The equations above are my derivation and should be validated on the synthetic twin.
- I could not extract the Bohning-versus-tilted numerical tables from Knowles and Minka (their Section 6 figures), or Gopal and Yang's exact variational E-step.
- I found no published Laplace/Kent-to-vMF approximation for this exact setting. The tangent-space matching in (d) is standard Riemannian Laplace but not sourced here.

## Q2. Alternating user/item posterior refinement (mean-field, EP), convergence and overfitting

### Takeaway
Alternating mean-field VB for matrix factorization converges in fewer than 10 sweeps and does not overfit, unlike MAP or EM-SVD. Its gain over MAP grows with model capacity. EP/ADF (Matchbox) is a single-pass alternative that is more complex to get right. The main known failure mode is underestimated posterior variance under mean-field, so a calibration temper is advisable.

### Cited Findings
- **VB versus MAP on Netflix (Lim and Teh).** Validation RMSE by rank, VB versus MAP: rank 5, 0.9367 vs 0.9389 (0.24% better); rank 10, 0.9242 vs 0.9291 (0.53%); rank 20, 0.9168 vs 0.9238 (0.76%); rank 30, 0.9141 vs 0.9227 (0.94%). Cinematch scored 0.9474. VB "converged after less than 10 iterations" (within 10 iterations if initialised from EM-SVD or GRF) and "does not exhibit any overfitting". In their training-versus-validation plot, MAP's training RMSE keeps falling while its validation RMSE degrades. The authors attribute VB's growing advantage to the other methods becoming "more prone to overfitting as the rank increases" — [Lim and Teh, KDD Cup 2007](https://www.stats.ox.ac.uk/~teh/research/bayesml/kddcup2007.pdf)
- **EM-SVD comparison.** EM-SVD had not converged after 40 iterations (RMSE 0.9583), while VB from a random initialisation converged in fewer than 10 — [Lim and Teh 2007](https://www.stats.ox.ac.uk/~teh/research/bayesml/kddcup2007.pdf)
- **Matchbox (EP + VMP).** Users and items get Gaussian latent vectors with bilinear similarity, and the model supports binary, ordinal and rating feedback. Inference combines EP and Variational Message Passing, trained by Assumed-Density Filtering (one pass, online). Multiple EP passes improve results further when resources allow — [Stern, Herbrich, Graepel, WWW 2009](https://www.microsoft.com/research/publication/matchbox-large-scale-bayesian-recommendations/)
- **VMP versus EP.** VMP (mean-field) "is more stable than EP under certain circumstances", while EP can have better properties because of the KL direction it minimises — [Knowles and Minka 2011](https://proceedings.neurips.cc/paper/2011/file/5c936263f3428a40227908d5a3847c0b-Paper.pdf)
- **Non-Gaussian joint posteriors.** BPMF Gibbs samples of user and movie vectors "appear to be non-Gaussian", shown for rare users and movies (<10 ratings) versus frequent ones (>100). This is a reason to expect mean-field Gaussian/vMF approximations to miss some structure for sparse entities — [Salakhutdinov and Mnih, ICML 2008](https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf)

### Inferences
**Recommended alternating scheme (Algorithm AVL: Alternating vMF-Laplace).**

0. Initialise q(v_j) from the current pipeline: n_j is the projected SVD/softmax vector, and l_j comes from the current A8 shrink, inverted to a kappa. Initialise q(u_i) from the current user formula.
1. **Item sweep.** Compute eta_hat for all 6.9M impressions using the current q's. Compute C_sj with a slate-wise logsumexp minus self, then xi and omega_bar. Accumulate b_j (8 columns) and Λ_j (36 unique entries) per item with np.bincount or a sorted reduceat. Apply the Laplace collapse in (d).
2. **User sweep.** Do the same with the Bohning or exact-curvature version of (c), plus the conjugate history terms.
3. **Damping.** Update natural parameters as theta <- (1 - rho) theta_old + rho theta_new, with rho ≈ 0.5. All items are updated in parallel (Jacobi), but items in the same slate interact through C_sj, so damping prevents oscillation.
4. **M-step** for beta, gamma, c (optional). Then repeat from step 1, for 3-10 sweeps, monitoring validation log-loss or AUC with the existing Gegenbauer predictive.
5. **Gauge.** The likelihood is invariant to a global rotation (u, v) -> (Ou, Ov). Mean-field keeps the gauge from initialisation, and predictions depend only on dot products, so no fix is needed.

**Self-influence.** A slate counts toward both its user's and its items' posteriors, which mean-field handles consistently. The current two-stage approach, by contrast, conditions users on item point estimates that were fitted to those same slates, which double-counts. That probably explains part of why the heuristic item shrink had to be tuned.

**Expected behaviour.** Based on Lim and Teh, expect convergence within about 5-10 sweeps. With d = 8 (low capacity), expect a smaller VB-versus-MAP gap than at rank 30 — roughly the rank-5 to rank-10 regime (0.2-0.5% RMSE in their setting). Our users are very sparse (~13 slates plus ~18 history clicks each), and there the Bayesian gain should be largest.

**MCMC gold standard (for the synthetic twin, and possibly the final run).** Run PG-Gibbs for the items. Each item's conditional is exactly the Gaussian-form factor in (a), with sampled omega, restricted to the sphere, i.e. a Fisher-Bingham draw: sample it by a rejection or MH step with a vMF proposal from (d). For users, run vectorised MH with vMF proposals. The predictive is the average of softmax probabilities over samples, which captures the u-v posterior correlation that mean-field drops. One caveat: updating all items simultaneously given a stale C_sj is not exact Gibbs, since items co-occur in slates. Either accept it as approximate or use a joint geodesic Langevin/HMC on the product of spheres (Byrne and Girolami, "Geodesic Monte Carlo on embedded manifolds", 2013, not verified in this session).

### Gaps
- I found no published convergence or overfitting results for alternating VB with vMF factors or a softmax-with-outside-option likelihood.
- I did not obtain the Matchbox paper's quantitative EP-versus-ADF numbers.

## Q3. Item posteriors computed from the slates they appeared in

### Takeaway
The principled replacement for "shrink by A8(s·item_clicks)" is the PG/JJ conditional-logit factor in Q1(a). Every impression contributes. Clicks add +½ and skips add -½ (kappa_sj = y - ½), corrected by omega_bar (C - gamma r), and each is weighted by the clicking or skipping user's posterior mean E[u]. The curvature Λ_j = beta^2 sum omega_bar S_u sets the concentration, so exposure without clicks still increases certainty. Users with diffuse posteriors (small A_d(k_i)) automatically contribute little.

### Cited Findings
- The conditional likelihood of one category's parameter, given all the others, is an exact binary logit with offset -C_ij. With PG, its conditional is Gaussian with precision X^T Omega X and mean V X^T(kappa - Omega c) — [Polson, Scott, Windle 2013, S6.3](https://arxiv.org/html/1205.0310v3). In our model, "X" is the user vectors (beta E[u_i]) of the slates where item j appeared. This is the "alternative-specific parameter" case where PG is exactly conjugate: v_j enters only alternative j's utility ([Bansal et al. 2019](https://arxiv.org/pdf/1904.07688) notes the multinomial PG requires this).
- The PG mean, which plays the role of an impression weight, is E[omega] = tanh(psi/2)/(2 psi) — [Polson, Scott, Windle 2013](https://arxiv.org/html/1205.0310v3). It is about ¼ near psi = 0 and decays for confident predictions, so already well-explained impressions carry less curvature.
- Fixed quadratic bounds understate the posterior variance — [Knowles and Minka 2011](https://proceedings.neurips.cc/paper/2011/file/5c936263f3428a40227908d5a3847c0b-Paper.pdf). This argues for keeping a validation-tuned temper on l_j.

### Inferences
- **Cheapest high-value step (Variant A).** Do one item sweep from Q1(a) and (d), holding the current user vMFs fixed, and swap the resulting (n_j, l_j) into the existing Gegenbauer predictive. That is roughly one pass over 6.9M impressions plus 50k 8×8 eigensolves, about seconds to a minute in numpy on CPU.
- **First-order shortcut (no Λ).** theta_j = beta sum_s (y_sj - p_sj) E[u_i(s)] + beta sum_hist E[u] mirrors the current user rule. However, it ignores that p_sj depends on v_j itself, so it is only right near uniformity. Since items have about 138 impressions each (690k × 10 / 50k), use the Laplace version.
- **Sanity check on the synthetic twin.** Compare cos(n_j, v_true) and calibration of l_j against the empirical spread of n_j·v_true. Under correct calibration, E[cos] should be about A_d(l_j).

### Gaps
- I found no published comparison of click-count shrinkage against slate-likelihood item posteriors.

## Q4. Reported gains of fully Bayesian joint inference over two-stage or MAP estimation

### Takeaway
On Netflix, the canonical evidence shows Bayesian integration over both factor sides beats tuned MAP by 1.7-3.4% RMSE (MCMC, BPMF) and 0.2-0.9% (VB). The gains grow with dimension, are largest for infrequent users, and come with no overfitting with iteration count. I found no reported AUC or ranking results for slate or softmax choice models specifically.

### Cited Findings
- **BPMF (MCMC) versus linear PMF (MAP), Netflix.** Validation RMSE by dimension, BPMF vs PMF: D=30, 0.8994 vs 0.9154 (1.74% better); D=40, 0.8968 vs 0.9135 (1.83%); D=60, 0.8954 vs 0.9150 (2.14%); D=150, 0.8931 vs 0.9178 (2.69%); D=300, 0.8920 vs 0.9231 (3.37%). Test RMSE: D=30, 0.9029 vs 0.9188; D=300, 0.8954 vs 0.9265. Plain SVD reaches about 0.9280 and "after about 10 epochs begins to overfit heavily", and logistic PMF reaches 0.9097 — [Salakhutdinov and Mnih, ICML 2008](https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf)
- **Infrequent users.** MCMC "significantly increases the model's predictive accuracy, especially for the infrequent users", compared with PMF trained by MAP with regularisation carefully tuned on validation — [Salakhutdinov and Mnih 2008](https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf)
- **BPMF runtime.** The number-of-samples panel shows about 5.7 h (30-D) to 188 h (60-D, 512 samples) on 2008 hardware for 100M ratings, with gains continuing as samples increase — [Salakhutdinov and Mnih 2008](https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf) (read from the figure annotations)
- **VB versus MAP.** VB beats MAP by 0.24-0.94% RMSE at ranks 5-30 — [Lim and Teh 2007](https://www.stats.ox.ac.uk/~teh/research/bayesml/kddcup2007.pdf)

### Inferences
- **Ranking by expected benefit for our setting** (the first three are CPU-feasible at 690k slates, 54k users and 50k items):
  1. **Variant A: one slate-based item posterior sweep** (Q1(a)+(d)), with users fixed. This replaces the A8(s·clicks) heuristic, which is the least principled part of the current pipeline. Cost is seconds to a minute. Expected gain is small to moderate, concentrated on low-exposure items.
  2. **Full AVL alternating VB** (Q2), 3-10 damped sweeps, with users via exact-curvature Laplace and optional beta/gamma/c M-steps. Each sweep costs about 2 × 6.9M impression evaluations plus about 100k batched 8×8 eigensolves, roughly 10-60 s in vectorised numpy. Expected gain is consistent, VB-like: modest, with no overfitting.
  3. **MCMC** (PG/MH for items and MH for users, or geodesic HMC), 100-500 sweeps, averaging the predictive over samples. It is the only option that captures u-v posterior correlation and non-vMF shape, which matters most for sparse users per BPMF. Cost is minutes to about an hour on CPU, because d = 8 keeps per-impression work tiny, PG draws dominate, and an approximate PG (truncated sum or the tanh moment) is cheaper. Use it first on the synthetic twin to measure the gap between mean-field and MCMC.
  4. **EP/ADF à la Matchbox.** It could give better-calibrated variances than mean-field, but requires vMF moment matching of tilted 8-D distributions (quadrature or importance sampling) and careful damping. It is the highest engineering risk for an uncertain gain over option 2.
- The synthetic twin is already near the information limit for point estimates (cos 0.917 users, 0.91 items). Further gains will therefore come from better-calibrated uncertainty, i.e. better predictive averaging, rather than better means. That matches the observation that the posterior predictive, not better point estimates, produced the recent leaderboard gains. It also suggests the main payoff of options 1-3 is a correct, item-specific l_j and user k_i.

### Gaps
- I found no AUC or NDCG results comparing joint Bayesian and two-stage estimation for slate/MNL click models, or for vMF/spherical embeddings.
- The RMSE numbers come from explicit ratings (Gaussian likelihood). How they transfer to an 11-way softmax with a 37% outside option is unknown.
