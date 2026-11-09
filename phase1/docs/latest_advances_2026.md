# Latest advances in CTR / recommendation / discrete-choice (late-2025 → 2026)

**Compiled:** 2026-10-22
**Scope:** genuinely new 2025–2026 work that could add AUC on our task.
**Our task (for transfer judgement):** synthetic recommendation data, 10 candidates per event, ≤1 click, 37% no-click, **global ROC AUC**. Our model: user/item taste as unit vectors on an **8-dim sphere** with a **multinomial-logit (MNL) choice model** (softmax over `beta·user·item` + repeat bonus + per-user no-click option), estimated with a **Bayesian von Mises–Fisher posterior**, then LightGBM + feature transformer. Currently ~**0.824 AUC**, tight pack. Already ruled out: SASRec/sequence models, HistNet, Item2Vec, XGBoost, exposure debiasing, pseudo-labeling, end-to-end joint MLE, graph smoothing.

> **How to read the verdicts.** TRANSFER = plausibly >0.001 AUC on a *static 8-dim latent MNL with no rich side features*. MAYBE = worth a cheap experiment, uncertain. HYPE (for us) = real result on its own benchmark but structurally mismatched to our task (needs high-cardinality categorical crosses, large item vocabularies, or genuine sequence signal we've already ruled out).

---

## TL;DR honest assessment

**Most of the headline 2025–2026 progress is in families we've structurally excluded** — generative/semantic-ID recommenders, diffusion CTR, deep feature-interaction nets, and sequence models. These win by exploiting large item vocabularies, high-cardinality categorical crosses, or long histories. Our task is a near-saturated static latent-factor MNL with an 8-dim sphere and no side features, so those gains will not transfer.

**The three 2025–2026 directions that could plausibly add >0.001 AUC for us**, in priority order:

1. **Cross-slate / group-wise calibration as an auxiliary objective** (GroupCE, WWW/arXiv 2025). Our metric is *global* ROC AUC, which is governed by how comparable scores are *across* slates — exactly where a per-user softmax is weakest. Adding an explicit calibration loss + hierarchical negatives reported **+0.004–0.014 AUC / +0.004 GAUC** on KuaiRand/Taobao. This targets our known bottleneck (cross-event comparability of the no-click option).
2. **Non-Gumbel / flexible-error discrete-choice (RUM-NN, 2025).** Relaxing the logit IIA assumption on the *within-slate* choice is the one place our MNL is rigidly parametric, and within-event ranking is our stated bottleneck. Lower-risk than full joint MLE (already dead) because it only changes the error distribution.
3. **Epistemic-uncertainty-weighted scoring for low-information events** (arXiv 2502.16256, Feb 2025). Directly addresses our documented "AUC falls with lag (0.816→0.770) on low-click users" problem by down-weighting / shrinking high-uncertainty predictions. We already have a vMF posterior, so this is a scoring tweak, not a new model.

**Treat as HYPE for us** (won't transfer): generative/semantic-ID recommenders (GRAM, UniGRec, DGenCTR), feature-interaction CTR nets (de-correlated experts, generative-paradigm CTR), partial-AUC losses (metric mismatch — we optimize *full* global AUC, not top-K), and graph/network-effect choice models.

**No directly matching competition exists.** RecSys Challenge 2025 was universal user representations; KDD Cup 2025 was RAG; WSDM Cup 2026 is multilingual retrieval. The closest grouped-impression ranking contest is **KDD Cup 2026 Tencent UniRec** (sequence + feature-interaction ads ranking) — but winners used large-vocabulary dense-feature methods we've excluded.

---

## Q1. Newest (2025–2026) CTR / recommendation methods with benchmark gains — and do they transfer?

### Takeaway
2025–2026 CTR/recsys SOTA is dominated by (a) generative/semantic-ID recommenders and (b) deep feature-interaction refinements. Both exploit structure our synthetic 8-dim latent task does not have. Reported gains on Criteo/Avazu/KuaiRand/Taobao are typically **a few hundredths to a few tenths of a point AUC**, and are feature-engineering- or vocabulary-driven.

### Cited findings
- **Generative paradigm for CTR** reframes CTR from feature *interaction* to feature *generation*, benchmarked on FuxiCTR Criteo x1 / Avazu x4 (arXiv 2512.14041, late 2025) — [arXiv](https://arxiv.org/pdf/2512.14041).
- **DGenCTR** — discrete-diffusion generative CTR, compared vs DeepFM/FiBiNET on Criteo (~0.80 baseline) and Avazu (~0.78) (arXiv 2508.14500, 2025) — [arXiv](https://arxiv.org/pdf/2508.14500).
- **De-correlated expert networks** for CTR, on Criteo (33.0M/8.3M/4.6M) and Avazu (arXiv 2505.17925, May 2025) — [arXiv](https://arxiv.org/pdf/2505.17925).
- **GRAM** (ACL 2025) — hierarchical semantic-ID generative recommender, **+16.0% Recall@5 and +13.6% NDCG@5** over prior generative recommenders across four datasets — [ACL](https://aclanthology.org/2025.acl-long.1596.pdf).
- **"Understanding Generative Recommendation with Semantic IDs"** (arXiv 2509.25522, 2025) — text-based generative recsys scales better than semantic-ID, **~20%** over best semantic-ID model; a much larger LLM encoder adds little over 77M params — [arXiv](https://arxiv.org/pdf/2509.25522).
- Typical margins on Criteo/Avazu historically are small: a 2023 dynamic-attention model reported **+0.65% AUC on Avazu, +0.25% on Criteo**; the Helen optimizer reported **+0.36%/0.07%/0.42%** on Avazu/Criteo/Taobao — [arXiv 2403.00798](https://arxiv.org/pdf/2403.00798).

### Inferences
- These methods win by modeling **high-cardinality categorical feature crosses** (Criteo/Avazu) or **large item vocabularies with sequence context** (generative/semantic-ID). Our task has neither: taste is an 8-dim unit vector, items are ~uniform on the sphere, and sequence models are already ruled out. **Verdict: HYPE for us** — structurally mismatched; expected transfer ≈ 0.
- Semantic-ID / generative recommendation is the single biggest 2025 trend but is the *same family* as SASRec/Item2Vec we already killed, scaled up. No reason to expect it beats a correctly-specified MNL on synthetic latent data.

### Gaps
- I did not pull the exact headline AUC *deltas* from the 2512.14041 and 2505.17925 result tables (snippets cut off); margins are reported as "small" (≤0.3% AUC), consistent with the field.

---

## Q2. Calibrated / AUC-optimized losses; posterior-predictive scoring; cold-start under sparsity; MF revivals; discrete-choice with outside options

### Takeaway
This is where the transferable ideas live. The strongest leads for us are **group-wise listwise ranking + explicit calibration losses** (because our metric is global AUC), **flexible-error neural discrete choice** (relaxes our MNL's IIA on the within-slate bottleneck), and **epistemic-uncertainty scoring** (fixes our high-lag low-information events). MF "revivals" mostly reaffirm that well-tuned linear/latent models match deep nets — reassuring but not a new lever. Partial-AUC losses are a **metric mismatch** for us.

### Cited findings — calibration & AUC-optimized ranking losses
- **GroupCE / Hierarchical Group-wise Ranking** (Credit Karma, arXiv 2506.12756, 15 Jun 2025): residual-vector-quantized user codes form trie-structured groups; a **listwise ranking loss (ListCE)** is applied within each group (shallow levels = easy negatives, deep = hard), plus **calibration losses** on original & quantized embeddings and uncertainty-based level weighting. Results vs LogLoss baseline: **KuaiRand AUC 0.7510→0.7556 (+0.0046), GAUC +0.0042, LogLoss −0.0054; Taobao AUC +0.0136, GAUC +0.0037**. Cold users GAUC +0.0068. Calibration claim is only evidenced by LogLoss (no ECE/reliability diagram) — [arXiv](https://arxiv.org/html/2506.12756).
- **Lower-Left Partial AUC (LLPAUC)** (WWW 2024): optimizes the lower-left ROC corner for **top-K** recommendation; plain AUC "treats all items equally" and may not improve top-K — [PDF](http://staff.ustc.edu.cn/~hexn/papers/www24-LLPAUC.pdf).
- **Windowed Partial AUC** (arXiv 2604.22504, 2026): argues GRPO-trained LLM recommenders under binary reward are equivalent to maximizing AUC, which is "misaligned with top-K"; proposes windowed selection over beam-search negatives — [arXiv](https://arxiv.org/pdf/2604.22504).
- **AUC-driven neural retrieval (MW loss)** (arXiv 2510.00137, 2025): BCE over positive–negative score *differences*; reports consistent AUC + retrieval gains over contrastive training — [arXiv](https://arxiv.org/html/2510.00137v1).
- **Rank-Gap-Sensitive Deep AUC maximization for CTR** (Pattern Recognition / ScienceDirect, 2025): weights pairs by rank-gap, since large-gap pairs contribute more to AUC — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320325001566).
- General caveat corroborated by multiple sources: **global AUC ignores calibration** — a model can be badly miscalibrated yet score perfect AUC; ads systems typically add a separate calibration layer after the ranker — [Calibration Matters, ar5iv 2205.09809](https://ar5iv.arxiv.org/html/2205.09809).

### Cited findings — discrete-choice neural models (with/around outside options)
- **RUM-NN** (Bagheri, Ghasri & Barlow, *Journal of Choice Modelling* 2025; arXiv 2501.05221): neural approximation of choice probabilities for a **broad class of discrete-choice models with parametric distributions for the unobserved error components** — i.e., not restricted to Gumbel/logit — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1755534525000466).
- **Neural estimation for discrete choice with arbitrary error distributions** — same direction, relaxing the logit error assumption (2025) — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1755534525000466).
- **Embedding Foundation Model Predictions in Discrete-Choice Models with Structural Guarantees** (arXiv 2606.26432, 2026): injects ML predictions into a choice model while preserving economic/structural guarantees — [arXiv](https://arxiv.org/pdf/2606.26432).
- **GCN for discrete choice with network effects** (Villarraga & Daziano, arXiv 2503.09786, Mar 2025): designed to *induce* IIA in the multinomial setting and keep interpretability — [arXiv](https://arxiv.org/html/2503.09786v1).
- **GEV + deep learning (Alternative GNN)** for travel-mode choice (arXiv 2509.07123, 2025) — [arXiv](https://arxiv.org/pdf/2509.07123).
- I found **no 2025–2026 paper that explicitly centers the "no-click / outside option"** in a neural choice model (see Gaps).

### Cited findings — posterior-predictive / variance reduction
- **No 2025 paper combining posterior-predictive scoring + recommendation + variance reduction** was found. Closest general method: **Predictive Variational Inference (PVI)** — tunes the posterior so the *posterior predictive* is optimal under a proper scoring rule (arXiv 2410.14843) — [arXiv](https://arxiv.org/html/2410.14843v4).

### Cited findings — cold-start under extreme sparsity
- **Epistemic uncertainty for cold-start** (arXiv 2502.16256, Feb 2025): uses epistemic (model) uncertainty to measure how efficiently the system uses available knowledge and to improve cold-start recommendations — [arXiv](https://arxiv.org/pdf/2502.16256).
- **BinRec** (Applied Intelligence, Jul 2025): biclustering neighbor search, "remarkable improvement in environments with high data sparsity" — [Springer](https://link.springer.com/article/10.1007/s10489-025-06725-6).

### Cited findings — latent-factor / MF revivals on small data
- **"Does Weighting Improve Matrix Factorization?"** (Netflix/Cornell/Alberta, **WWW '25**; arXiv 2510.10440, 12 Oct 2025): derives closed-form weighted-MF solutions via preconditioned conjugate gradient. Key result: **weighting is not reliably helpful — large unweighted linear models often match/beat weighted ones; weighting mainly helps low-rank models.** **EASE** (full-rank item-item, unweighted) is an exception that "can outperform weighted MF and some deep methods." ML-20M d=1000 full-rank: unweighted Recall@20 **0.376** vs weighted 0.360. No AUC reported — [arXiv](https://arxiv.org/html/2510.10440v1).
- Historical anchor (Dacrema et al., 2019): neural Deep-MF was "outperformed on 3 of 4 datasets by long-known baselines" — the reproducibility result that still holds — [arXiv 1911.07698](https://arxiv.org/pdf/1911.07698).

### Cited findings — spherical / von Mises–Fisher recsys (closest to our geometry)
- **vMF-exp** (Bendada et al., arXiv 2507.00518, Jul 2025): samples a state vector on the unit hypersphere and explores approximate nearest-neighbor items; scales to millions of candidates; appendix applies to large-scale music recommendation; framed as RL exploration — [arXiv](https://arxiv.org/html/2507.00518v1).
- **Session interest as a stochastic process in latent space** (arXiv 2504.10005, Apr 2025): models user interest in a session as a **von Mises–Fisher random variable on the sphere**, then scores items by dot product with item embeddings — conceptually the closest published method to our vMF-posterior MNL — [arXiv](https://arxiv.org/pdf/2504.10005).

### Inferences / transfer verdicts
- **Group-wise calibration (GroupCE): MAYBE → highest-value cheap experiment.** We already do a per-slate softmax (listwise within event). The *new* idea is an auxiliary **calibration loss** so no-click/click scores are comparable across events — the exact lever for *global* ROC AUC. But their +0.004–0.014 is on noisy real data; on a near-saturated synthetic MNL it may shrink. Try as an auxiliary term on our existing scores before any architecture change.
- **Flexible-error neural choice (RUM-NN): MAYBE.** Our MNL assumes Gumbel errors (→ softmax, IIA). If the synthetic generator's within-slate noise is not Gumbel, a non-Gumbel error head could improve within-event ranking (our bottleneck). Lower-risk than the already-dead joint MLE because it changes only the error distribution, not the whole pipeline. Risk: synthetic data may *be* generated by a clean logit, in which case gain ≈ 0.
- **Epistemic-uncertainty scoring: MAYBE.** We already have a Bayesian vMF posterior with item uncertainty; this suggests using epistemic uncertainty to down-weight/shrink predictions for high-lag low-click users (our documented 0.816→0.770 lag decay). A scoring tweak, not a new model.
- **Partial-AUC losses (LLPAUC, windowed): HYPE for us (metric mismatch).** They optimize *top-K* / lower-left ROC. Our metric is **full global ROC AUC**, so partial-AUC objectives optimize the wrong region. Skip.
- **MF/EASE revival: LOW.** Reassures us that a well-tuned latent model is the right family (we're already there). EASE is item-item co-occurrence; our synthetic items are ~uniform on the sphere with taste-only structure, so item-item adds little. Not a new lever.
- **vMF session/exp papers: LOW-direct but validating.** They confirm vMF-on-sphere + dot-product scoring is current SOTA-adjacent practice. vMF-exp is RL exploration (not our offline static task). The session-vMF stochastic-process scoring is essentially our posterior-predictive integration — unlikely to add on top of what we do.

### Gaps
- No neural choice model explicitly formalizing the **no-click outside option** was found; RUM-NN is the closest (flexible errors) but does not headline the opt-out alternative.
- No recsys-specific **posterior-predictive variance-reduction** paper exists; PVI is a general Bayesian method that would need adapting.
- GroupCE reports no true calibration metric (ECE), so its "improved calibration" claim rests only on LogLoss.

---

## Q3. 2025–2026 competitions with a grouped-impression / synthetic-CTR task

### Takeaway
**No 2025–2026 competition matches our task.** The nearest grouped-impression ads-ranking contest is **KDD Cup 2026 Tencent UniRec**, but the published winning solutions use large-vocabulary dense-feature and sequence methods we've already excluded.

### Cited findings
- **RecSys Challenge 2025** (organized by Synerise): task was **universal behavioral user representations** scored across several (some hidden) downstream tasks via Borda count over AUROC/novelty/diversity — *not* a grouped-impression CTR task. Winner: team **rec2** (1st overall) — [Winners](https://recsys.synerise.com/results/winners); [1st-place repo](https://github.com/yukia18/recsys-challenge-2025-1st-place). 4th-place write-up blends sequential embeddings, graphs, and engineered features — [arXiv 2508.06970](https://arxiv.org/html/2508.06970v1).
- **KDD Cup 2025** was the **Meta CRAG-MM RAG** challenge (retrieval-augmented generation on Llama) — not recommendation — [AIcrowd](https://www.aicrowd.com/challenges/meta-crag-mm-challenge-2025).
- **WSDM Cup 2026** is a **multilingual retrieval** task (English queries over ~10M Chinese/Persian/Russian docs) — not CTR — [WSDM Cup 2026](https://wsdmcup-2026.github.io/).
- **KDD Cup 2026 Tencent UniRec** (prize pool up to $885k): unified **sequence modeling + feature interaction** for large-scale ads ranking. Winning/near-winning solutions: **QueryFormer** ([arXiv 2609.16548](https://arxiv.org/pdf/2609.16548)) and a **"Dense Feature Representation over Sequence Modeling"** solution ([arXiv 2609.19787](https://arxiv.org/pdf/2609.19787)).
- **WWW 2025 EReL@MIR** workshop ran a **Multimodal CTR Prediction Challenge**; 1st-place solution posted ([arXiv 2505.03543](https://arxiv.org/pdf/2505.03543)) — multimodal, large-vocabulary, not synthetic latent.

### Inferences
- The KDD Cup 2026 UniRec winners' headline — **"dense feature representation beats sequence modeling"** — is a weak directional echo of our own finding (latent/dense features > sequence models), but their methods assume rich real features and large vocabularies, so no concrete technique transfers.

### Gaps
- If the organizers (Huawei TechArena) based our synthetic generator on a published benchmark, I could not identify it; no public write-up of a 2025–2026 *synthetic* grouped-CTR contest was found.

---

## Q4. Honest final verdict — what could add >0.001 AUC, what is hype

### Worth a cheap experiment (ranked)
1. **Add a cross-slate calibration / global-consistency auxiliary loss** to the scores feeding the final ranker (GroupCE-style). Rationale: global ROC AUC is calibration-across-slates, which per-slate softmax does not optimize. This is the single best-motivated lever and does not require abandoning the MNL. — [arXiv 2506.12756](https://arxiv.org/html/2506.12756)
2. **Swap the Gumbel/logit error for a flexible-error choice head (RUM-NN style)** to attack the within-slate ranking bottleneck. Only changes the error distribution, so it is far lower-risk than the already-dead joint MLE. — [JoCM 2025](https://www.sciencedirect.com/science/article/abs/pii/S1755534525000466)
3. **Epistemic-uncertainty-weighted scoring** for high-lag / low-click users, using the vMF posterior we already have, to arrest the 0.816→0.770 lag decay. — [arXiv 2502.16256](https://arxiv.org/pdf/2502.16256)

### Likely hype / won't transfer (do not spend time)
- **Generative / semantic-ID recommenders** (GRAM, UniGRec, "text vs semantic-ID") — need large item vocab + sequence; same family as our dead SASRec/Item2Vec. — [ACL 2025](https://aclanthology.org/2025.acl-long.1596.pdf)
- **Diffusion / generative-paradigm CTR** (DGenCTR, 2512.14041) and **deep feature-interaction nets** (de-correlated experts) — rely on high-cardinality categorical crosses we don't have. — [arXiv 2508.14500](https://arxiv.org/pdf/2508.14500), [arXiv 2505.17925](https://arxiv.org/pdf/2505.17925)
- **Partial-AUC / top-K losses** (LLPAUC, windowed partial AUC) — optimize the wrong ROC region for a *global* full-AUC metric. — [LLPAUC](http://staff.ustc.edu.cn/~hexn/papers/www24-LLPAUC.pdf)
- **Graph / network-effect choice models** (GCN-choice, GEV-GNN) — no graph/network structure in our synthetic slates. — [arXiv 2503.09786](https://arxiv.org/html/2503.09786v1)
- **EASE / item-item MF** — items are ~uniform on the sphere; little co-occurrence structure to exploit beyond taste. — [arXiv 2510.10440](https://arxiv.org/html/2510.10440v1)

### Caveats on expected magnitude
- Reported real-world gains for the transferable ideas are **+0.004–0.014 AUC** on noisy datasets (KuaiRand/Taobao). On a near-saturated synthetic MNL where incremental gains are already ±0.0005, expect **substantial shrinkage** — the honest expectation for each is "possibly +0.001, plausibly ~0." They are the *best-motivated* experiments, not guaranteed wins.
- The recurring independent finding (Dacrema 2019 → WWW'25 MF paper) that **well-tuned latent/linear models match deep nets** is strong evidence that our MNL-on-sphere is the right model class and that chasing deep architectures is a trap for this task.
