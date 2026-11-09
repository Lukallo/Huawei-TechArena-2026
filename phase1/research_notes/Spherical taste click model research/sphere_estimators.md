# Estimators for latent unit-sphere user/item vectors from slate-choice (click) data

Context assumed: d = 8, items uniform on S^7, slates of 10 items plus a no-click option (37% of events), ~370k clicked slates, ~1M slate-less historical clicks, ~54k users and 50k items. Current pipeline: SVD, then within-slate softmax fine-tuning, then centring, top-8 PCA and normalisation; user taste is a Rocchio vector (mean of clicks minus 0.8 x the shrunk mean of skips). Per-user MAP did not help.

Ranked shortlist (expected benefit, my judgement; justification is in the sections below):
1. Replace hard top-8 PCA truncation with **optimal continuous shrinkage** of the component weights (Gavish-Donoho / spiked-model weights). The finding that "components 9-11 at half weight help" is a symptom of this.
2. **Item-side alternating refinement on the sphere** using the full conditional-logit likelihood with an outside option: Riemannian (project-and-renormalise) steps for items, with users fixed at their current estimates, plus a global temperature tau and no-click utility b.
3. **User side: posterior-mean (not MAP) direction under the same logit likelihood**, plus an **empirical-Bayes vMF / vMF-mixture prior** that shrinks low-click users toward a population or cluster direction. A uniform-prior vMF posterior on clicks alone gives back exactly the mean direction, so gains can only come from (a) a non-uniform prior or (b) using skips and no-clicks properly.
4. Estimate the concentration kappa (Banerjee approximation) to set the relative weights of prior pseudo-counts, historical clicks and slate clicks in a principled way.

---

## Spherical matrix factorization / embeddings on the sphere

### Takeaway
Optimising with unit-norm constraints is standard and cheap: take the Euclidean gradient, project it onto the tangent space (I - x x^T)g, step, then renormalise. This "project + retract" step is exactly Riemannian gradient descent on S^{d-1}. There is some evidence that strict sphere constraints help recommenders. When the true generative vectors are unit norm (as here), constraining the estimator to the sphere is the correct model rather than a heuristic.

### Cited Findings
- Riemannian GD on the sphere: s_k = -grad f(x_k), where the Riemannian gradient is the tangent-space projection (I - x x^T) of the Euclidean gradient; x_{k+1} = R_{x_k}(h s_k), with the retraction R_x(v) = (x+v)/||x+v||. The retraction is not unique. — [Connecting Sphere Manifolds Hierarchically (arXiv 2106.13549)](https://arxiv.org/pdf/2106.13549); same projection (I - x x^T)z on products of spheres in [AIMS Math 2024](https://www.aimspress.com/article/doi/10.3934/math.2024946); general framework (a Riemannian structure plus a retraction, with a line-search step) in [Absil slides](https://www.math.u-bordeaux.fr/~npapadak/old_gdr_mia/events/optimgeo-14/program/slides/absil.pdf)
- A recommender paper argues that metric-learning recommenders usually only relax the norm constraint. It proposes "calibrated Riemannian optimization" to enforce strict unit-sphere constraints on user and item embeddings, and claims prior recommendation work had not optimised under strict spherical constraints. — [Multi-Facet Recommender Networks with Spherical Optimization (arXiv 2103.14866)](https://arxiv.org/pdf/2103.14866)
- Unified spherical MF: norm constraints on the factors unify Euclidean and angular distance, with a convergence-guaranteed solver. — [Kai Liu, Spherical Matrix Factorization (arXiv 1605.04764)](https://www.arxiv.org/pdf/1605.04764)
- Magnitude-bounded MF reparametrises rows and columns in spherical coordinates so that norm bounds are built in. — [arXiv 1807.05515](https://arxiv.org/pdf/1807.05515)
- Caution: cosine similarity of *unconstrained* MF embeddings can be arbitrary or non-unique, depending on the regularisation (the scheme that regularises AB^T differs from one that regularises A and B separately). — [Steck, Ekanadham, Kallus 2024 (arXiv 2403.05440)](https://arxiv.org/pdf/2403.05440)
- On the unit sphere, cosine and squared-Euclidean distance give identical neighbour rankings (||x-y||^2 = 2 - 2x^T y). This is a single-author preprint. — [arXiv 2602.19393](https://arxiv.org/pdf/2602.19393)

### Inferences
- Steck et al. imply that the pipeline's "SVD, then fine-tune, then PCA-project, then normalise" step is not innocuous. The free-norm fine-tuning puts popularity and confidence into the norms and arbitrary rotations or scalings into the factors, and normalising afterwards throws some of that away in an uncontrolled way. Fine-tuning *directly on the sphere* (renormalising every item vector after each step, with a learned global temperature tau) matches the true generative model and removes the need for a separate PCA-and-normalise step. Dimension can be enforced by optimising in 8-d from the start, initialised from the current top-8 PCs.
- Concrete item update with users fixed. For event e with user estimate u_e, slate S_e, clicked item c (or none), and logit p_{ej} = exp(tau u_e^T x_j) / (exp(b) + sum_{k in S_e} exp(tau u_e^T x_k)):
  g_j = tau * sum_e u_e ( 1[j = c_e] - p_{ej} ) over events where j was shown, plus historical-click terms;
  x_j <- normalise( x_j + eta (I - x_j x_j^T) g_j ).
  All of this is sparse matrix work: 3.7M impressions x 8 dims runs in seconds per epoch on CPU.
- Joint alternating optimisation (users fixed, then items fixed) on the product of spheres is the spherical analogue of ALS. It is likely more stable than the free-embedding SlateNet that overfit (see memory), because the sphere constraint removes the scale degrees of freedom.

### Gaps
- I found no head-to-head benchmark on a choice/slate dataset showing spherical MF beating unconstrained MF by a stated margin. The 2103.14866 claims were not checked beyond the abstract.

---

## von Mises-Fisher (vMF) models: densities, kappa estimation, mixtures, Bayesian posteriors

### Takeaway
The vMF distribution is the sphere's Gaussian. With a vMF likelihood and a vMF (or uniform) prior, the posterior on the mean direction is again vMF, with natural parameter kappa_0 mu_0 + kappa * sum_i x_i. The posterior direction is therefore a *weighted resultant*: prior pseudo-vector plus observed unit vectors. kappa can be estimated with Banerjee's closed form. A vMF mixture (soft-moVMF EM) gives cluster-based priors.

### Cited Findings
- Density: f(x | mu, kappa) = c_d(kappa) exp(kappa mu^T x), with c_d(kappa) = kappa^{d/2-1} / ((2 pi)^{d/2} I_{d/2-1}(kappa)), where I_r is the modified Bessel function of the first kind. kappa = 0 gives the uniform distribution. — [Banerjee, Dhillon, Ghosh, Sra, JMLR 2005](https://www.jmlr.org/papers/volume6/banerjee05a/banerjee05a.pdf)
- MLE: mu_hat = r/||r|| with r = sum_i x_i. kappa solves A_d(kappa) = I_{d/2}(kappa)/I_{d/2-1}(kappa) = r_bar = ||r||/n. — [Banerjee et al. 2005](https://www.jmlr.org/papers/volume6/banerjee05a/banerjee05a.pdf)
- Closed-form approximation: **kappa_hat = r_bar (d - r_bar^2) / (1 - r_bar^2)**. The cruder kappa ~ d r_bar/(1 - r_bar^2) is corrected by -r_bar^3/(1 - r_bar^2). For more accuracy, refine with Newton steps on A_d(kappa) - r_bar = 0, using A'_d(kappa) = 1 - A_d(kappa)^2 - ((d-1)/kappa) A_d(kappa). The classical Mardia-Jupp approximations assume kappa >> d, which fails in high dimensions. — [Banerjee et al. 2005](https://www.jmlr.org/papers/volume6/banerjee05a/banerjee05a.pdf); refinements: Tanabe et al. 2007 bounds and fixed-point method, [Sra 2012 truncated Newton](https://ei.is.mpg.de/publications/7045), [sharper bounds 2013](https://link.springer.com/article/10.1007/s00180-013-0471-0); implementation in R [movMF](https://kurthornik.r-universe.dev/movMF/doc/manual.html)
- Mixture of vMF (soft-moVMF) EM. E-step: p(h|x_i) = alpha_h f_h(x_i) / sum_l alpha_l f_l(x_i). M-step: alpha_h = (1/n) sum_i p(h|x_i); r_h = sum_i x_i p(h|x_i); mu_h = r_h/||r_h||; A_d(kappa_h) = ||r_h|| / sum_i p(h|x_i). The hard-assignment variant is spherical k-means with kappa. — [Banerjee et al. 2005](https://www.jmlr.org/papers/volume6/banerjee05a/banerjee05a.pdf)
- Conjugate updates for the vMF mean (and concentration). With prior parameters (a, b, mu_0) and data X_i: **a_N = a + n, b_N mu_N = b mu_0 + sum_i X_i**. Under the improper limiting prior: a_N = n, b_N = n R_n, mu_N = X_bar_n/R_n (proper when 0 < R_n < 1). — [arXiv 2609.05096 (2026 preprint)](https://arxiv.org/pdf/2609.05096). On properness of conjugate and Jeffreys priors: [Hornik & Grün, WU](https://research.wu.ac.at/de/publications/on-conjugate-families-and-jeffreys-priors-for-von-mises-fisher-di-7). For the circular case, the posterior of mu given kappa is von Mises, and the posterior of kappa has no tractable inverse CDF: [Forbes & Mardia 2014 (arXiv 1402.3569)](https://arxiv.org/pdf/1402.3569)
- Stein's-method moment estimators for vMF kappa are reported to be near-efficient. The mean-direction estimator remains the directional sample mean. — [Fischer, Gaunt, Swan 2024 (arXiv 2407.02299)](https://arxiv.org/pdf/2407.02299)

### Inferences
- **Uniform prior gives no gain on direction.** With prior kappa_0 = 0, the posterior on u is vMF(r/||r||, kappa ||r||). The posterior-mean vector is A_d(kappa||r||) * r/||r||: the same direction as the plain mean, only shortened. So a "Bayesian vMF with uniform prior" cannot improve within-event ranking; it changes only the *magnitude* (confidence). That is useful as a feature for LightGBM to mix taste with popularity, e.g. a taste feature A_d(kappa||r||) * u_hat^T x_j instead of a raw cosine.
- **Empirical-Bayes shrinkage that can change direction:** posterior direction ∝ kappa_0 mu_0 + kappa_click * sum_{clicks} x_i - kappa_skip * sum_{skips} w_j x_j. Here mu_0 is a population or cluster mean direction and kappa_0/kappa_click is the number of "pseudo-clicks". With uniform items there is probably no global mean direction (the population resultant is ~0). But if *users* cluster (fit soft-moVMF on the taste vectors of heavy users, K ~ 10-50), then low-click users can be shrunk toward a responsibility-weighted cluster mean: mu_0 = sum_h p(h|data) mu_h, kappa_0 = kappa_h. Test whether user taste vectors are clustered: if their PCs also show kurtosis near -0.55 (uniform), skip this.
- **Calibrating weights via kappa.** Estimate kappa_click from heavy users: compute r_bar of their clicked items and apply Banerjee's formula with d = 8. Similarly estimate kappa_hist for historical clicks; if historical clicks are less concentrated around taste, they should carry weight kappa_hist/kappa_click < 1 in the resultant. This is a principled replacement for hand-tuned weights.
- Expected kappa magnitude: for d = 8 and r_bar = 0.3, kappa ~ 0.3(8 - 0.09)/(1 - 0.09) ~ 2.6. Clicked items then sit only weakly around the taste direction, so per-user estimates from ~5-10 clicks are very noisy. Where the user has few clicks, the prior (if informative) or other features matter.

### Gaps
- I found no published Stein / James-Stein shrinkage estimator specific to the vMF mean *direction*; the search returned only moment and robust M-estimators. Brandwein & Strawderman (1990, Statistical Science 5:356-369) covers Stein estimation for spherically symmetric distributions, not directional means.
- I did not verify the formulas of the 2026 preprint (2609.05096) beyond the snippet.

---

## Multinomial / conditional logit with an outside option: identification, latent attributes, EM

### Takeaway
In MNL, location is fixed by setting the outside (no-click) utility to 0 and scale by the Gumbel error variance. With unit-norm user and item vectors the "temperature" tau becomes an identified free parameter, because the norm constraint removes the usual scale freedom. Low-rank / latent-attribute MNL is a convex or near-convex MLE problem in each block. The log-likelihood gradient for a user, tau * sum_e (x_{c_e} - sum_j p_{ej} x_j), is a *probability-weighted Rocchio*.

### Cited Findings
- Identification: adding a constant to all utilities (outside option included) leaves choices unchanged, so the outside option is normalised to utility 0, which gives the "1 +" in the share denominator. Scale is fixed because Type-I extreme-value errors have covariance (pi^2/6) I. — [arXiv 2603.27762](https://arxiv.org/pdf/2603.27762); [SAS BCHOICE docs](https://support.sas.com/documentation/cdl/en/statug/67523/HTML/default/statug_bchoice_details09.htm)
- Low-rank MNL from comparisons and choices: a nuclear-norm convex relaxation that is minimax-optimal up to log factors, with error controlled by the spectrum of the sampling graph. — [Negahban, Oh, Thekumparampil, Xu, JMLR 2018](https://www.jmlr.org/beta/papers/v19/17-607.html); [NeurIPS 2015 version](https://proceedings.neurips.cc/paper_files/paper/2015/file/dabd8d2ce74e782c65a973ef76fd540b-Paper.pdf)
- Personalised preferences from assortment (slate) choices under a low-rank MNL. — [Revealed Preference at Scale (arXiv 1509.05113)](https://arxiv.org/pdf/1509.05113)
- A low-rank context-dependent random utility model beats MNL and mixed MNL where IIA is rejected; its embeddings reveal item relations. — [Seshadri, Peysakhovich, Ugander, ICML 2019 (arXiv 1902.03266)](https://arxiv.org/pdf/1902.03266)
- MNL learning from choices is convex MLE, and inner-product utilities give embeddings. — [Cornell discrete-choice notes](https://www.cs.cornell.edu/~kt/post/discrete-choice-models)

### Inferences
- Model to fit: P(click j | e) = exp(tau u^T x_j) / (exp(b_u) + sum_{k in S_e} exp(tau u^T x_k)), with P(no click) = exp(b_u)/(...). Both ||u|| = ||x|| = 1. tau is global (or per-user tau_u = "taste strength"); b is global plus a per-user offset (activity). The 37% no-click events identify b relative to tau. tau is identified because utilities cannot be rescaled freely when the vectors are unit norm.
- Rocchio connection. One Newton/gradient step from u = 0 gives u ∝ sum_e (x_{c_e} - sum_j p_{ej} x_j) with p_{ej} ≈ 1/(10 + e^b) at u = 0. That is exactly "clicked mean minus ~skip mean", and **the empirically good 0.8 skip weight is consistent with the first-order logit score**. Higher-order refinements weight skips by their softmax probability (skips that "should" have been clicked count more). No-click events contribute -sum_j p_{ej} x_j (all items pushed away), which the current Rocchio may ignore.
- Why per-user MAP likely failed: with ~5-20 events per user and kappa ~ 2-3, the MAP overfits the direction. The **posterior mean** under the logit likelihood is a better target, and in 8-d it is cheap. Draw M (e.g. 4096) quasi-uniform unit vectors once, compute per-user log-lik over the grid (sparse events x grid matmul, in user batches), softmax over the grid, and average: u_post = sum_m w_m z_m. Use its direction for ranking and its length (= posterior concentration) as a confidence feature. This is the slate-likelihood analogue of the vMF posterior above, and it uses skips and no-clicks properly. Importance sampling around the Rocchio direction (z ~ vMF(u_Rocchio, kappa_q)) reduces M.
- EM for latent-class logit: if users form K taste classes, the E-step gives class responsibilities from the per-class slate likelihood, and the M-step gives per-class directions by Riemannian steps. This is the choice-data analogue of soft-moVMF and gives the cluster prior for item 3 of the shortlist.

### Gaps
- I did not retrieve Train's textbook passages directly. The identification statements come from the econometrics papers and docs cited above.
- I found no paper estimating unit-sphere item attributes from slates with an outside option specifically.

---

## Denoising estimated embeddings: eigenvalue/eigenvector shrinkage, rank choice, soft vs hard projection

### Takeaway
Random-matrix theory says hard truncation is suboptimal. The MSE-optimal estimator shrinks each observed singular value continuously, and the estimated singular vectors are only partially aligned with the true ones, with a closed-form cosine. Keeping components 9-11 at half weight is an ad-hoc version of optimal shrinkage. Use the Gavish-Donoho threshold and shrinker to choose the rank of the initial click-matrix SVD, and spiked-model weights to set component weights.

### Cited Findings
- Optimal hard threshold, m x n matrix, beta = m/n, known noise sigma: tau* = lambda*(beta) sqrt(n) sigma, with **lambda*(beta) = sqrt( 2(beta+1) + 8 beta / ((beta+1) + sqrt(beta^2 + 14 beta + 1)) )**. Square case: 4/sqrt(3) ~ 2.309. Unknown noise: tau* = omega(beta) * y_med (median singular value), with **omega(beta) ≈ 0.56 beta^3 - 0.95 beta^2 + 1.82 beta + 1.43** (2.858 when square). Here omega(beta) = lambda*(beta)/sqrt(mu_beta), where mu_beta is the Marchenko-Pastur median. — [Gavish & Donoho 2014, arXiv 1305.5870](https://arxiv.org/abs/1305.5870)
- Worst-case AMSE guarantees for a rank-r signal: 3nr sigma^2 for optimal hard thresholding, 5nr sigma^2 for TSVD (truncation at the true rank), 6nr sigma^2 for tuned soft thresholding, and 2nr sigma^2 for the best possible shrinker. — [Gavish & Donoho](https://purl.stanford.edu/vf424xn4662)
- Optimal Frobenius shrinker (square, noise sigma): y -> sqrt(y^2 - 4 n sigma^2) for y >= 2 sqrt(n) sigma, else 0; it achieves AMSE 2nr sigma^2. — [Gavish & Donoho, Optimal Shrinkage of Singular Values (arXiv 1405.7511)](https://arxiv.org/abs/1405.7511)
- Correlated or unknown-structure noise: the ScreeNOT threshold (Donoho, Gavish, Romanov, Annals of Statistics 2023), implemented in an R package. — [ScreeNOT CRAN](https://stat.ethz.ch/CRAN/web/packages/ScreeNOT/ScreeNOT.pdf)
- Spiked rectangular model (n x m Gaussian noise of variance 1/m, c = n/m, signal theta u v^T): the top singular value converges to sqrt((1+theta^2)(c+theta^2))/theta if theta > c^{1/4}, else to the bulk edge 1+sqrt(c). **|<u_hat,u>|^2 → 1 - c(1+theta^2)/(theta^2(theta^2+c))** and **|<v_hat,v>|^2 → 1 - (c+theta^2)/(theta^2(theta^2+1))** above the transition, 0 below. — [Benaych-Georges & Nadakuditi 2012 (arXiv 1103.2221)](https://ar5iv.labs.arxiv.org/html/1103.2221)

### Inferences
- For the user x item matrix, beta = 50k/54k ≈ 0.926, so lambda* ≈ 2.27 and omega ≈ 2.75 (computed from the formulas above). Count data is heteroscedastic, so first apply a variance-stabilising normalisation, e.g. (X - E)/sqrt(E) with E = row_sum x col_sum / total, or the existing normalisation. Then compare the singular values to 2.75 x the median singular value, or use ScreeNOT. Given that the true dimension is 8 and ~12 was found useful upstream, expect the threshold to fall around rank 8-12.
- **Soft projection for the final 8-d item vectors.** Rather than keeping PCs 1-8 at weight 1 and 9-11 at 0.5, weight each PC k by its estimated signal fraction. For the covariance of fine-tuned item vectors (eigenvalues lambda_k, noise level sigma^2 estimated from the tail eigenvalues 9-12), a Wiener-type weight w_k = max(0, (lambda_k - sigma^2)/lambda_k) or the optimal shrinker sqrt(y^2 - edge^2)/y is the principled version. Because the true taste is exactly 8-d, the residual value of components 9-11 means the top-8 *subspace* is mis-rotated (cos^2 < 1 per the Benaych-Georges formula), not that true dimensions 9-11 exist. Two things should help more than tuning component weights: more fine-tuning signal (the item-side updates above) and an explicit sphere-constrained 8-d refit started from the soft-projected vectors.
- After any projection, renormalise to unit length. Uniformity on the sphere also allows a final "whitening" check: the covariance of the true items is I/8, so rescale each PC to equal variance before normalising. Unequal PC variances after the fit indicate leftover anisotropic noise or popularity contamination.
- Standard spiked-covariance (BBP) formulas, from memory and *not verified in this session*: an observed eigenvalue lambda = ell (1 + gamma/(ell - 1)) for population spike ell > 1 + sqrt(gamma), with gamma = p/n; eigenvector cos^2 = (1 - gamma/(ell-1)^2)/(1 + gamma/(ell-1)). Use the Benaych-Georges singular-vector formulas above as the cited version.

### Gaps
- The optimal shrinker formula for non-square beta (Gavish-Donoho 2017) was not retrieved; only the square case was confirmed.
- I found no work specifically on denoising *post-hoc* embeddings produced by a fine-tuned softmax (as opposed to raw noisy matrices); the RMT results apply only approximately there.

---

## Better user-vector estimators from few choices on a sphere

### Takeaway
Under a uniform prior and vMF clicks, the mean direction is the Bayes direction, so "James-Stein on the sphere" cannot help unless there is a non-uniform target (a cluster or population direction, or a prior from other data). Real gains come from (i) proper weighting of each signal type (slate clicks, historical clicks, skips, no-clicks) through their kappas and the logit likelihood, (ii) posterior-mean rather than MAP estimation, and (iii) outputting posterior *confidence* as a feature.

### Cited Findings
- MLE of the mean direction is r/||r||, and kappa is from A_d(kappa) = r_bar. — [Banerjee et al. 2005](https://www.jmlr.org/papers/volume6/banerjee05a/banerjee05a.pdf)
- The conjugate update b_N mu_N = b mu_0 + sum X_i shows how a vMF prior acts as pseudo-observations: posterior direction ∝ b mu_0 + sum X_i. — [arXiv 2609.05096](https://arxiv.org/pdf/2609.05096)
- The standard mean-direction estimator is the directional sample mean; robust alternatives exist (Ko & Chang 1993 M-estimators). — [Fischer et al. 2024](https://arxiv.org/html/2407.02299v1); [Ko & Chang, JMVA 1993](https://ideas.repec.org/a/eee/jmvana/v45y1993i1p104-136.html)

### Inferences
- Recommended user estimator, in order of cost:
  1. **Weighted resultant:** r_u = kappa_slate sum_{slate clicks} x + kappa_hist sum_{hist clicks} x - sum_e sum_{j in S_e} p_{ej} x_j (logit-weighted skips, including no-click events) + kappa_0 mu_0 (only if clusters exist). Fit the weights from kappa estimates instead of tuning them by hand.
  2. **Posterior mean under the logit likelihood** via a fixed sphere grid or importance sampling (described in the logit section). Use the direction for ranking and the resultant length as confidence.
  3. Pass the **expected score** E_post[u]^T x_j = A_d(kappa_post) u_hat^T x_j and the posterior concentration to LightGBM; this handles the low-click / late-event users without shrinkage retuning.
- Recency weighting hurt (per memory), which is consistent with a stationary taste model in which all clicks are exchangeable vMF draws.
- James-Stein-type shrinkage of the *Euclidean* mean vector toward 0, m_bar * max(0, 1 - (d-2)/(n kappa ||m_bar||^2)), leaves the direction unchanged and only rescales. It is useful only as a confidence feature, not for within-event ranking. The formula is my own analogue and has not been sourced.

### Gaps
- I found no paper showing an estimator that beats the mean direction for vMF data under a uniform prior. By the posterior derivation above, none should exist for squared-chordal loss in that setting.
- I found no empirical recommender study comparing posterior-mean and MAP user vectors on the sphere.
