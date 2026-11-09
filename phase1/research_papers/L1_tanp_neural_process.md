# Task-adaptive Neural Process for User Cold-Start Recommendation (TaNP)
- **Authors / venue / year:** Xixun Lin, Jia Wu, Chuan Zhou, Shirui Pan, Yanan Cao, Bin Wang / WWW 2021 / 2021
- **URL:** https://arxiv.org/abs/2103.06137
- **Topic lane:** 1 cold-start
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Treats each user as a "task": an encoder aggregates the user's few observed (item, label) pairs into a latent task vector z (a distribution, not a point), and a decoder predicts preference for query items conditioned on z — a neural process, no inner-loop gradient steps.
2. The predictive distribution is obtained by sampling/marginalising z, so a user with 1–2 clicks gets a wide posterior and predictions shrink toward the population instead of a brittle MAP vector.
3. A task-adaptive module gates global decoder parameters by task relevance (soft clustering of users), i.e. learned "user-type" backoff.
## Relevance to our problem
Exactly our failure mode: 26% of eval rows are users with 0–2 prior events whose taste vector cannot be pinned down. Our Bayesian MAP taste plugs a point estimate into the click model; TaNP's amortised encoder is the discriminative analogue of "average the click probability over the posterior of the user vector". With simulated latent-taste data, the (clicked item vector) -> (user vector posterior) map is smooth and low-dimensional, which is where an amortised set-encoder shines. The task-adaptive gating is also a learned version of the KMeans-cluster backoff we already compute.
## Testable in ≤3 h on our features?
**yes.** How: skip the full TaNP; build a "lite" set-encoder in PyTorch: input = mean/sum of the frozen MAP item taste vectors (R^8) of the user's last ≤20 clicks plus count n and recency weights; output = (mu_u, log sigma_u) in R^8; score = E_z[ sigmoid(z·v_item + b_item) ] via 8 MC samples. Train on the train-period slates with BCE on the 10-candidate rows, 1 epoch is enough (687k events). Export the MC-averaged probability and sigma_u as 2 new LightGBM features and as a Caruana blend member. Compare against the existing MAP-taste dot-product feature on the thin-user slice.
## Expected effect on global AUC and risk
Cold/thin slice +0.005–0.015 AUC is plausible (posterior-averaging vs MAP typically helps most at n<=2); global +0.0002–0.0008. Risk: medium — if our MAP-taste features already use the posterior covariance, gain collapses; the encoder could overfit heavy users (mitigate by subsampling history length during training, "history dropout").
