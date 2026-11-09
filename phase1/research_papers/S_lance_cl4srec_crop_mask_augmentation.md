# Contrastive Learning for Sequential Recommendation (CL4SRec)
- **Authors / venue / year:** Xu Xie, Fei Sun, Zhaoyang Liu, Shiwen Wu, Jinyang Gao, Jiandong Zhang, Bolin Ding, Bin Cui (Peking Univ. / Alibaba); ICDE 2022 (arXiv 2020); 2020/2022
- **URL:** https://arxiv.org/abs/2010.14395
- **Topic lane:** snowball from NVIDIA RecSys22 cropping (backward, level 1 — the paper that named "crop / mask / reorder" as sequence augmentations; CoSeRec arXiv 2108.06479 adds substitute/insert)
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Three label-free augmentations of a user's history: **crop** (random contiguous sub-sequence of length η·n, η ≈ 0.6), **mask** (randomly replace γ·n items by a mask token, γ ≈ 0.3), **reorder** (shuffle a window of β·n items); two views of the same user are pulled together with an InfoNCE loss, jointly with next-item prediction.
2. Gains are largest for users with **short** sequences (Table on sparsity splits): on the shortest buckets CL4SRec improves SASRec by 10–20 % HR@5, on the longest by 1–3 % — the augmentations act as a regulariser that stops the encoder over-fitting long histories.
3. CoSeRec shows the same with "informative" augmentations (substitute with a correlated item, insert a correlated item) and finds them safer for very short sequences, where crop/mask destroy too much.
## Relevance to our problem
For the MNL slate transformer / SASRec members, CL4SRec gives a principled recipe to make the user encoder robust to short, partial histories without changing the label: views of a heavy user with a cropped or masked history should produce the same slate scores. In our simulated latent-taste world this is nearly exact (taste is static), so a *consistency* regulariser between full-history and cropped-history slate logits is well-founded and cheaper than full InfoNCE. It complements A1 (which changes the data) with a loss-side change.
## Testable in ≤3 h on our features?
**yes (consistency variant); no (full InfoNCE + two encoders).** How: in the slate transformer training step, for each batch compute logits z_full from the real history and z_aug from an augmented history where with p = 0.5 the history is suffix-cropped to the last k ~ Uniform{0,1,2,3} clicks and with p = 0.5 γ = 0.3 of clicks are masked; loss = MNL(z_full) + MNL(z_aug) + λ·KL(softmax(z_full) ‖ softmax(z_aug)) over the 10 slate items + no-click, λ ∈ {0.1, 0.5}. One extra forward pass per batch (~1.5× train time), one seed (~1.5–2 h), re-export the member, re-fit the blend on half A, read half B.
## Expected effect on global AUC and risk
Sequence-member cold-slice +0.002..+0.006; global via the blend +0.0001..+0.0003. Risk: low-moderate — the consistency term is a within-user, not within-event, change; the real risk is time (two forward passes) and that the KL pulls the full-history view toward the uninformed one (use a stop-gradient on z_full as teacher).
