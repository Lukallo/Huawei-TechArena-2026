# Bayesian Meta-Prior Learning Using Empirical Bayes
- **Authors / venue / year:** Sareh Nabi, Houssam Nassif, Joseph Hong, Hamed Mamani, Guido Imbens / Management Science 2022 (arXiv 2020) / 2020
- **URL:** https://arxiv.org/abs/2002.01129
- **Topic lane:** 1 cold-start
- **Licence / PDF stored:** link only
## 3-line takeaway
1. In a Bayesian GLM for click prediction, the prior variance of each feature *group* is estimated by Empirical Bayes from the already-fitted posteriors of many deployed models ("meta-prior"), giving an unbiased, consistent variance estimator.
2. Decoupling prior variances per group (first-order vs interaction features) yields different effective learning rates: sparse groups get strong shrinkage, dense groups adapt fast; the gain is largest at low traffic (cold-start).
3. Validated by simulation and live Amazon experiments; the method is a drop-in change to prior hyperparameters, not a new model.
## Relevance to our problem
Our Bayesian posterior-taste model uses a fixed prior on the unit ball; our rate features (user CTR, item CTR, user x cluster rates) are presumably Laplace/Beta-smoothed with hand-chosen pseudo-counts. The EB recipe says: estimate the pseudo-count (prior precision) per feature family from the data by maximising marginal likelihood, separately for users bucketed by n. For thin users this changes the shrinkage of every rate feature, which is "estimator precision" — the diagnosed problem.
## Testable in ≤3 h on our features?
**yes.** How: for each Beta-smoothed rate feature (user CTR, user-x-item-cluster CTR, user-x-taste-bin CTR), fit the Beta(a,b) prior by method-of-moments / marginal-likelihood on the training users (the standard EB formula from the mean and variance of per-user empirical rates with their counts), replacing the fixed pseudo-count; recompute features for train and eval; retrain one LightGBM bag. Additionally add the posterior *variance* a*b/((a+b)^2 (a+b+1)) of each rate as a feature so the GBM can down-weight imprecise rates. Compare thin-slice AUC.
## Expected effect on global AUC and risk
Thin-slice +0.001–0.005, global +0.0001–0.0003. Risk: low — monotone re-smoothing, cheap, but GBMs are partially invariant to monotone transforms of a single feature so the gain mainly comes from the variance feature and from cross-feature consistency.
