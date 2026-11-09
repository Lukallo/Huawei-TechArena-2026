# Diffusion Augmentation for Sequential Recommendation (DiffuASR)
- **Authors / venue / year:** Qidong Liu, Fan Yan, Xiangyu Zhao, Zhaocheng Du, Huifeng Guo, Ruiming Tang, Feng Tian (Xi'an Jiaotong / CityU HK / **Huawei Noah's Ark Lab**); CIKM 2023; 2023
- **URL:** https://arxiv.org/abs/2309.12858
- **Topic lane:** snowball from NVIDIA RecSys22 cropping (forward, level 2 — cites ASReP; explicitly frames "most users have few interactions and SRS models underperform them" as the long-tail *user* problem)
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Generates M pseudo-prior items (M ∈ {4..16}, tuned) to prepend to every user's sequence with a diffusion model over item embeddings (a "sequential U-Net" conditioned on the mean history embedding), with classifier-guided or classifier-free guidance toward the user's real first item; the diffusion model is trained on sequences longer than M using their first M items as targets.
2. On the short-sequence group (3–5 interactions) **every** augmentation method — Random (catalogue items), Random-Seq (the user's own items), ASReP, DiffuASR — improves SASRec and S3Rec; DiffuASR wins mostly by degrading long users *less*; Random-Seq hurts because of repetition.
3. Huawei (Noah's Ark) co-authors, so this is the closest public hint of how the host's own recommendation group thinks about short-history users: augment the input sequence, do not change the model.
## Relevance to our problem
Confirms the two protocol rules for any pseudo-history idea in our pipeline (ASReP note, MELT note): apply it only to rows with short histories and measure the warm-row degradation separately; and the pseudo items must come from other users' transitions, not from re-using the user's own clicks. The finding that even *Random* catalogue items help short users suggests the mechanism is partly regularisation of the user encoder (pulling a 1-click representation toward the population), which our Bayesian posterior already does in closed form — so the testable residual for us is small.
## Testable in ≤3 h on our features?
**no** for the diffusion generator (>3 h, GPU training). **yes** for the protocol it validates: run the ASReP-style pseudo-history (see `S_lance_asrep_pseudo_prior_items.md`) with a third variant where the pseudo items are the top-5 globally most-clicked items (DiffuASR's "Random/popular" control, 10 min extra); if the popular-control gives the same cold-slice gain as the transition-based one, the effect is prior-shrinkage, already covered by our posterior, and the lane can be closed early.
## Expected effect on global AUC and risk
Same bracket as ASReP for the testable part: global +0.0001..+0.0006 if transition-based beats the popular control, ~0 otherwise. Risk: low — the control is a diagnostic, not a member. Full DiffuASR: not worth it here (no side features, static tastes, 3-h cap).
