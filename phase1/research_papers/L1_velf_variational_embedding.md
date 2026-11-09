# Alleviating Cold-start Problem in CTR Prediction with A Variational Embedding Learning Framework (VELF)
- **Authors / venue / year:** Xiaoxiao Xu, Chen Yang, Qian Yu, Zhiwei Fang, Jiaxing Wang, Chaosheng Fan, Yang He, Changping Peng, Zhangang Lin, Jingping Shao / WWW 2022 / 2022
- **URL:** https://arxiv.org/abs/2201.10980
- **Topic lane:** 1 cold-start
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Replaces point user/ad ID embeddings in a CTR model with Gaussian variational embeddings q(e_u) = N(mu_u, sigma_u^2) trained end-to-end with reparameterisation; sparse IDs get large sigma and automatically shrink to the prior.
2. The prior is itself parameterised (a learned, regularised function of coarse attributes) rather than N(0,I), and the KL term is what regularises cold IDs — the authors show parameterised priors beat fixed priors.
3. At inference the click probability is computed from the sampled/expected embedding, i.e. an uncertainty-aware prediction rather than a MAP plug-in.
## Relevance to our problem
VELF is the industrial CTR version of "marginalise the user vector". We have no side attributes, but a prior can be parameterised by what we do have: n_prior_clicks bucket, time-of-first-event, and the mean item-taste vector of the first clicks. The sigma_u it produces is a direct "estimator precision" feature, which is what the diagnosis says our blend lacks for thin users.
## Testable in ≤3 h on our features?
**yes.** How: implement a minimal VELF in PyTorch on our 10-candidate slates: user embedding q(e_u)=N(mu_u,diag sigma_u^2) in R^8, item embedding fixed to our existing MAP item taste vectors (or free), prior mean = linear map of [mean taste of first clicks, log n], KL weight 1/N_u. Train 1–2 epochs, 687k events. Export (a) expected click prob under 16 MC samples, (b) sigma_u norm, (c) KL-shrinkage ratio ||mu_u||/||prior mean|| as LightGBM features; also add (a) to the Caruana blend. Validate on the thin-user slice of our holdout.
## Expected effect on global AUC and risk
Thin-slice +0.004–0.012, global +0.0002–0.0006. Risk: medium — overlaps with the TaNP-lite test (choose one; VELF is simpler to code); KL weight needs one or two tuning runs or cold users collapse to the prior and lose the information in their 1–2 clicks.
