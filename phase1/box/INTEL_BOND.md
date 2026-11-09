# INTEL_BOND: competitor profiles and technique lanes

Huawei Ireland Tech Arena 2026, Phase 1 (slate click prediction, global ROC AUC).
Author: Bond (research agent). Written 2026-11-04, 16:52–17:05 UTC.
Committed by Marsellus on Bond's behalf, because Bond's session has no GitHub access.
Sources are public and professional only. No team's competition code was opened, downloaded or used.

> **Marsellus triage (17:08 UTC):** this report is useful context, but none of its lanes are new for us.
> - Section 6 lanes 1–3 and PREREQ are already covered:
>   - Slate-normalised features are already encoded in P5 (tyler 16:56 residual check: correlation ≈ 0; the J6 block failed).
>   - Event propensity is covered by pskip and the MNL no-click option.
>   - CatBoost and lambdarank were tried in R77, R84 and rankgbdt (negligible).
>   - The eval-mimicking validation is VAL_DAY=4 first events.
>   - stack_rg / l2stack (fit on the VAL_DAY=4 time holdout) came out at −0.00074.
> - The open gap is cold / thin users. That work is in R184 (tyler) and Bond-2's cold-user batches.

## 1. Team profiles (#1–#6)

All six teams are **unidentifiable** from public professional sources.

| Team | Confidence | Facts | Inference |
|---|---|---|---|
| **#1 Latent Space** | none | No public link between the name and this competition. Results are swamped by the unrelated latent.space newsletter. The organiser publishes no leaderboard or team names. | Generic ML-term name, probably a newly formed team. No method signal. |
| **#2 Cybots** | none | github.com/Cybots is empty. Every name collision is unrelated. | Ad-hoc student team. No method signal. |
| **#3 NextToken** | none | No link to the competition. Collisions (thenexttoken, NextTokenAI, HF next-token, toy LMs) ruled out. | The name hints at a next-item generative framing (SASRec / HSTU / semantic IDs), but no evidence either way. |
| **#4 access-1** | very low | github.com/access-1 is empty. kaggle.com/access1 has nothing tying it to Ireland. | Probably a platform-generated handle. |
| **#5 CSDT** | none | No team, lab or profile linked to Ireland or recsys. | Probably an acronym for a centre or course group. |
| **#6 The Dark Triad** | none | Only unrelated hits. | "Triad" suggests 3 people. Nothing more. |

### Context from prior editions

Prior Ireland editions had different tasks:

| Year | Task | Winner |
|---|---|---|
| 2023 | AI assistant | not published |
| 2024 | Server-fleet optimisation | DCU PhD team, LP solution |
| 2025 | LLM inference | Dynamo A (UCD + DCU) |

The 2022 recsys/CTR edition never published its winners' methods.

**Cross-year pattern (medium confidence):** winners were research-heavy DCU / UCD / TU Dublin teams with simple, well-explained solutions.
- Huawei's 2026 guidance: "establish a strong baseline, and then iterate. Test assumptions rather than simply adding complexity" (https://www.siliconrepublic.com/machines/how-huaweis-tech-arena-2026-aims-to-develop-irelands-ai-talent).
- The Huawei Ireland Research Centre recsys roadmap covers semantic IDs, transformer sequential rec, efficient long-sequence attention and unified recall+ranking (https://huaweiireland.teamtailor.com/jobs/7730755-2026-personalization-and-recommendation-expert-permanent). This is relevant to Phase 2.

## 2. Task facts (organiser instructions as mirrored in participant docs)

- **Data:** synthetic. Train has 686,824 events / 6.87M rows; eval has 52,939 events, one per user, each user's first event after the cutoff.
- **Columns:** include time_bucket (0–3) and day_type (0 / 1). Histories are prior clicks only, ≤20, may repeat items, and may include warm-up clicks. Some eval users are unseen in train and/or have an empty history.
- **Metric and submissions:** global ROC AUC on a random public/private row split; the private split decides. 10 submissions per day.
- **Starter:** popularity + user propensity + co-click. Organisers say matrix factorisation should do "meaningfully better". The baseline guidance is <15 min on a laptop, no GPU.
- **Phase 2 (inference):** "Generative sequential / agents compete / runtime constraints" most likely describes the onsite Phase 2.

## 3. Flags

- **Our repo:** it is PRIVATE (an anonymous fetch returns 404). The description surfaced only through the search API with our own token. Consider changing the description before any public sharing.
- **Public 2026 participant repos:** these exist with self-reported scores of 0.816–0.828, using GBDT over MF / iALS / co-click features. They were NOT opened and must not be used. None could be tied to a leaderboard team name.
- **Data redistribution:** https://github.com/chidozieonyejelem/csv-files appears to redistribute the competition data. Flagged only, not downloaded.

## 4. What wins comparable competitions

| Competition | Winning method | Source |
|---|---|---|
| RecSys 2023, 1st (Layer6) | Transformer over quantile-binned features with contrastive SSL, 5-seed averaging | https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf |
| RecSys 2023, 2nd (Intel) | GBDTs plus GNN user–item embeddings as features | https://github.com/intel/recsys2023-intel-submission |
| RecSys 2024, 1st (:D) | Set-aware transformer plus LightGBM / CatBoost LambdaRank, stage-2 stacker, retrain on the latest data | https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning |
| RecSys 2024, academic (FeatureSalad / Polimi) | Within-impression normalisations, 2-tier stacking | https://iris.polito.it/retrieve/handle/11583/2993487/754739 |
| RecSys 2025 | GRU autoencoder (Sber); causal transformer multi-task (Yandex) | https://arxiv.org/pdf/2508.07748v1 ; https://arxiv.org/pdf/2508.06970 |
| KDD Cup 2023 (NVIDIA) | Co-visitation plus embeddings feeding a GBDT reranker | https://openreview.net/pdf?id=J3wj55kK5t |

The BARS benchmark (FuxiCTR) shows that the choice of CTR DNN architecture is worth only about 0.001–0.002 AUC.

## 5–6. Bond's ranked lanes

These are recorded as Bond wrote them. See the triage note at the top for what we have already covered.

- **PREREQ:** eval-mimicking validation.
- **Lane 1:** slate-contextual tier-2 stacker.
- **Lane 2:** event-propensity × item-share fusion.
- **Lane 3:** listwise GBDT (lambdarank / YetiRank).
- **Lane 4:** set-aware transformer over the slate plus history, using cached features.
- **Lane 5:** LightGCN / PPMI-SVD graph embeddings as features.
- **Lane 6:** DIN / DCNv2.
- **Cheap checks:** slot-position handling, adversarial validation, time_bucket × day_type interactions.

## 7. Addendum (17:13 UTC): cold / thin-user lanes (Bond)

**Theory.** Global AUC = Σ w_ij AUC_ij over pairs of segments (Sudjianto & Liu 2025, https://arxiv.org/abs/2508.07495; xAUC, Kallus & Zhou 2019, https://arxiv.org/pdf/1902.05826).
- With 26 % cold rows, the off-diagonal (cold × warm) pairs are ~38 % of all pairs.
- Within-cold AUC at h_len = 0 is only 0.583, so the posterior is close to the prior. Cold scores should therefore be compressed toward the cold base rate (4.35 %).

**Lanes:**

0. **Diagnostic (20 min):** the 5×5 AUC_ij matrix by h_len bucket, plus the "replace h_len = 0 scores by the segment mean" proxy. → **assigned to butch** with L2.
1. **Per-bucket level + slope shrinkage** of the final blend logit: s' = μ_seg + λ_seg (s − μ_seg).
2. **Per-bucket Platt / coarse isotonic** on the final blend: fit on the select half, confirm on the other. Do 1 OR 2. → **butch**, as an alternative arm to L2.
3. **Segment-wise Caruana weights** (top ~8 columns in the cold buckets), or a low-capacity logistic model over [blend logit, spline(h_len), blend × bucket].
4. **Cold-segment item target encoding:** item CTR among users with h_len ≤ 2, and among empty-history users; ratio to the overall CTR. → **bob**.
5. **Slate-centroid user proxy** for zero-history users: cos(item, mean ALS vector of the 10 shown items), its within-slate rank, slate coherence. → **bob**.
6. **Posterior-variance / coldness interaction features.**
7. **Neighbour-propagated negative feedback** from exposures that were shown but not clicked.
8. **Cold-only LightGBM** (= R184).
9. **Predicted user factor** regressed from cold-available inputs.

**Counter-view (Bond):** competition evidence for segment-wise blending is thin; top teams fixed cold users through features. The diagnostic decides which of the two views holds.

## 8. Optimising pooled AUC across segments (Bond, 17:17 UTC)

**Neither paper has an AUC optimiser.**
- Sudjianto & Liu (2508.07495) is a diagnostic decomposition only.
- Kallus & Zhou's Appendix E minimises xAUC *disparity*, and it lowered overall AUC in 3 of 4 datasets. Do NOT copy it.

**Recipes for butch's arm (b):**

- **8a. Per-segment affine transform on the final blend logit.** s'_k = a_k s + b_k over the 5 h_len buckets, with one bucket fixed (8 free parameters).
  - Fit by maximising exact pooled AUC on the select half (Nelder–Mead), then confirm on the other half.
  - The monotone piecewise-linear version (~20 parameters) costs the same.
- **8b. Reweight val to the EVAL h_len mix before fitting** (eval's histories are observable). Weight = eval bucket share / val bucket share, using a bucket base rate taken from val.
- **8c.** Per-segment Caruana weights for the top ~8 columns, with 8a on top.
- **8d.** If all a_k ≈ 1, a single offset per segment is the whole fix.
- **8f. Smooth surrogate** (from Kallus & Zhou §6, under a Gaussian assumption):

  AUC_surr = Σ_ij w_ij Φ((a_i μ_i1 + b_i − a_j μ_j0 − b_j) / √(a_i² σ_i1² + a_j² σ_j0²))

  Fit it with BFGS, then confirm with the exact AUC on the confirm half.
- **Quantile-map variant:** align each segment's positive-score distribution to a warm reference segment. Treat it as one more candidate transform.

**Order:** 8b → 8f → exact confirm → 8d → 8c. Report pooled AUC and the 5×5 AUC_ij matrix before and after.
