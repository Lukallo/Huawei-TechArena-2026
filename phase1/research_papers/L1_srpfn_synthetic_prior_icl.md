# One Sequential Recommendation Model Pretrained from Synthetic Priors Predicts Multiple Datasets (SRPFN)
- **Authors / venue / year:** Woosung Kang, Jiwon Jeong, Jonghyeok Shin, Jeongwhan Choi, Noseong Park / KDD 2026 / 2026
- **URL:** https://arxiv.org/abs/2606.15752
- **Topic lane:** 1 cold-start
- **Licence / PDF stored:** link only
## 3-line takeaway
1. A Prior-data Fitted Network (TabPFN-style transformer) is pretrained on 25.6M sequences sampled from a *synthetic* generative prior over item-transition structures; at inference it is given a support set of (history, next item) examples from the target dataset and predicts in one forward pass with no gradient updates.
2. Since the transformer approximates the Bayesian posterior predictive under the synthetic prior, it performs amortised Bayesian inference — exactly "average over the posterior of the latent structure" rather than fitting a point estimate.
3. Best or second-best on 5 benchmarks against 10 trained baselines, with far lower compute; the related RecPFN (SAP, arXiv Aug 2026) reports the same for zero-shot.
## Relevance to our problem
Our data is (likely) simulated from latent user/item taste vectors — i.e. it IS a draw from a structured prior. A PFN trained on the *right* prior (users ~ unit-ball R^8, items ~ unit-ball R^8, click ~ softmax/sigmoid of dot product with slate size 10 and no-click option) would give the Bayes-optimal posterior predictive for a user with 0–2 clicks, which is the ceiling our cold slice is far below. The paper's prior is item-transition based, not taste-vector based, so we would use the idea, not the checkpoint.
## Testable in ≤3 h on our features?
**no (full PFN); yes (its Bayesian ceiling check).** How: the 3-h proxy is to compute the exact posterior predictive under our own generative assumptions: for a cold user with clicked item vectors v_1..v_n (from our MAP item taste), draw 256 user vectors from the prior (uniform unit ball R^8), weight by likelihood of the observed slates (softmax over the 10+1 options), and average sigmoid/softmax click probability for each eval candidate — importance-sampled posterior predictive, pure numpy, vectorised over 53k eval users. Export as a feature + blend member. This directly tests "posterior-mean vs MAP" on cold users without any training.
## Expected effect on global AUC and risk
If the simulation hypothesis is right, thin-slice +0.01–0.02 and global +0.0005–0.001 (largest upside in this lane). If the data is not simulated as assumed, ~0. Risk: medium-high on the hypothesis, low on engineering; needs the item vectors to be well estimated (they are, items are warm).
