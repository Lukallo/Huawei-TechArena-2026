# MeLU: Meta-Learned User Preference Estimator for Cold-Start Recommendation
- **Authors / venue / year:** Hoyeop Lee, Jinbae Im, Seongwon Jang, Hyunsouk Cho, Sehee Chung / KDD 2019 / 2019
- **URL:** https://arxiv.org/abs/1908.00413
- **Topic lane:** 1 cold-start
- **Licence / PDF stored:** link only
## 3-line takeaway
1. MAML applied to recommendation: a global initialisation of the user-preference MLP is meta-learned so that 1–5 gradient steps on a new user's handful of ratings yield a good personalised model.
2. Embedding/feature layers are shared and updated only in the outer loop; only the "decision" layers are personalised per user — this keeps adaptation stable with very few support examples.
3. Reported gains concentrate on the user-cold-start split (new users, existing items), which is our eval split.
## Relevance to our problem
Our eval = each user's first post-cutoff event; heavy users are fine, thin users are not. MeLU's recipe says: do not fit a free per-user vector (MAP) from 1–2 clicks; instead learn the *initialisation* and the *learning rate* of per-user adaptation from the population of warm users. In our latent-taste simulation that is equivalent to learning the correct prior strength (shrinkage) for the user vector as a function of n, which our fixed-prior Bayesian MAP may be getting wrong.
## Testable in ≤3 h on our features?
**yes (cheap proxy), no (full MAML).** How: the cheap proxy is "learn the prior scale": re-fit our Bayesian posterior-taste step with the user-prior precision chosen by maximising held-out slate likelihood on users truncated to n in {1,2,3} support clicks (meta-train = warm users with histories artificially truncated). Then re-export the taste dot-product feature for the cold slice only. Full MAML (per-user inner loop over 53k users) is feasible compute-wise but not within 3 h of engineering.
## Expected effect on global AUC and risk
If the prior scale is currently mis-set for n<=2, thin-slice +0.003–0.008, global +0.0001–0.0004. Risk: low-medium — small, easily validated, but may already be implicitly handled by LightGBM reweighting the taste feature by the event count.
