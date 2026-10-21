# Cold-start users and rarely-clicked items: methods for improving ranking and click AUC

Setting reminder: slates of 10 items, at most one click per slate. Items have 8-dim unit taste vectors; a user's vector is the mean of clicked-item vectors minus a shrunk share of skipped-item vectors. The final model is LightGBM over taste features, scored on global ROC AUC. Weak segments are users with few clicks (within-slate AUC ~0.77 vs 0.83 for active users) and items with fewer than 15 clicks (pair-AUC 0.64-0.74 vs 0.81 for popular items). Already tried without gain: shrinkage toward the population mean, the user's shown-item centroid, and per-user MAP fitting.

Suggested priority for this setting (reasoning is under Inferences in each section):
1. Uncertainty and count features plus score-by-confidence interaction features for the GBDT (cheap; targets global AUC directly).
2. Item-vector smoothing over a co-click or co-user item graph, with degree-aware weights, used only for low-count items, plus Beta-binomial smoothed item CTR.
3. Proper Bayesian posteriors (BPMF-style or von Mises-Fisher) used as variance features rather than as point-estimate replacements.
4. Meta-learning (MeLU, MAMO, PAML): low priority. Reported gains are small or contested, and tuned standard models match them.

## 1. Bayesian / hierarchical shrinkage for user and item embeddings: when does it help ranking?

### Takeaway
Full Bayesian treatment (BPMF, trained with MCMC) is reported to help infrequent users most, and so does "constrained PMF", which shifts a sparse user's vector using which items they interacted with. In this setting, though, simple scalar shrinkage cannot change a user's within-slate ranking. Its only possible effect is on cross-user score calibration, which matters for global AUC. That fits the observation that shrinkage toward the mean did not help.

### Cited Findings
- Bayesian PMF (Salakhutdinov & Mnih, ICML 2008): MCMC-based Bayesian treatment "significantly increases the model's predictive accuracy, especially for the infrequent users, compared to the standard PMF models trained using MAP." — [ICML 2008 paper](https://icml.cc/imls/conferences/2008/papers/600.pdf) (claim as summarised in search results; I could not extract the per-frequency numbers from the PDF)
- Constrained PMF (NIPS 2007) assumes "users who rated similar sets of movies have similar preferences" and "generalizes considerably better for users with very few ratings." — [Mnih & Salakhutdinov, PMF, NIPS 2007](https://papers.nips.cc/paper/3208-probabilistic-matrix-factorization)
- Constrained PMF formula: E[r_ij] = (U_i + (1/n_i) Σ_k I_ik W_k)^T V_j. Here W_k is a learned latent offset for each item the user has interacted with, and n_i is the user's interaction count. Users with few ratings have a posterior near the prior, so the W-term moves them toward the users who rated the same items. — [Severinski & Salakhutdinov, BPMF: A User Frequency Analysis, arXiv 1407.7840](https://ar5iv.arxiv.org/html/1407.7840)
- MovieLens-1M Gibbs BPMF test RMSE by user frequency, without vs with the side-feature (constrained) term: ≤25 ratings 0.9120 → 0.9035 (+0.92%); 26-71: 0.8674 → 0.8608 (+0.76%); 72-146: 0.8561 → 0.8494 (+0.78%); 172-301: 0.8193 → 0.8155 (+0.46%); 485-829: +0.03%; 830-2313: +0.01%. The gain shrinks monotonically as user activity rises. — [arXiv 1407.7840](https://ar5iv.arxiv.org/html/1407.7840)
- Same paper: robust (per-user) precisions vs constant precision changed RMSE by at most ±0.4% and favoured no frequency group. Variational inference underestimated variance and overfit; the authors recommend MCMC. The paper does not compare MAP with Bayesian estimates per frequency bucket. — [arXiv 1407.7840](https://ar5iv.arxiv.org/html/1407.7840)
- Distributed SG-MCMC BPMF cut RMSE by 4.1% on Netflix and 1.8% on Yahoo Music relative to their baseline, and was about 10x faster than Gibbs sampling at similar accuracy. — [Ahn et al., KDD 2015, arXiv 1503.01596](https://arxiv.org/pdf/1503.01596)
- Hierarchical smoothing for rare-event CTR: Yahoo work borrows strength from a data hierarchy, clusters and time continuity to estimate CTR for sparse ads, and reports more accurate CTRs in production. — [Wang et al., CTR Estimation for Rare Events in Online Advertising](https://www.igi-global.com/chapter/online-multimedia-advertising/51951); [Agarwal et al., KDD 2007, Estimating Rates of Rare Events at Multiple Resolutions](https://faculty.mccombs.utexas.edu/deepayan.chakrabarti/mywww/papers/kdd07-estimating.pdf)

### Inferences
- For one user, shrinking the taste vector toward zero (u' = c·u with c > 0) leaves the ranking of the 10 slate items unchanged. Shrinking toward the population mean μ gives u'·v = (n·u·v + k·μ·v)/(n+k). Within a slate this only blends in the global-popularity direction μ·v. If the GBDT already sees μ·v or item popularity, the shrinkage adds nothing within slates and only rescales scores across users. That explains the lack of gain.
- Bayesian methods help sparse users mainly through (a) the correlational or exposure term in constrained PMF and (b) better calibrated uncertainty. In synthetic data, shown items are probably sampled at random or independently of taste. If so, the exposure term carries no signal, which is consistent with the shown-item centroid not helping. Check whether exposure is random in the generator before investing more here.
- The useful output of a Bayesian model here is the posterior variance (section 4), not a better point estimate. Gains on sparse users in the literature are about 1% RMSE, which is small.

### Gaps
- I found no paper reporting within-slate AUC or NDCG gains from Bayesian shrinkage, split by user activity. All the per-frequency numbers above are RMSE on explicit ratings.
- I could not extract BPMF-vs-PMF per-frequency numbers from the ICML 2008 PDF.

## 2. Meta-learning for cold-start users (MeLU, MAMO, PAML, etc.)

### Takeaway
MeLU and MAMO use MAML-style learning of a global initialisation (MAMO adds memories for personalised initialisation), so that a few gradient steps on a new user's handful of interactions give a personalised model. Reported gains are modest. On a CTR/AUC task MeLU was the worst of all methods compared, and a 2023 study finds tuned standard models match meta-learners. For a single-domain synthetic dataset where users are already summarised by an 8-dim mean vector, meta-learning is unlikely to beat good features in a GBDT.

### Cited Findings
- MeLU (KDD 2019) uses MAML to estimate user preferences from a few items, plus an evidence-item selection strategy. It reports at least 5.92% lower MAE than two comparison models on two datasets. — [MeLU, arXiv 1908.00413](https://arxiv.org/abs/1908.00413); [RecBole-MetaRec MeLU docs](https://recbole-metarec-doc.readthedocs.io/en/latest/models/melu.html)
- MAMO (KDD 2020) adds a feature-specific memory that gives personalised parameter initialisation and a task-specific memory for fast prediction. The motivation is that MAML's single global initialisation can push some users into local optima. Tested on two datasets in four cold-start scenarios; I did not retrieve the numbers. — [MAMO, arXiv 2007.03183](https://arxiv.org/abs/2007.03183); [code](https://github.com/dongmanqing/Code-for-MAMO)
- PAML (personalised adaptive learning rate per user, α(h_i)), cold users = the 80% with the least data. On ML-1M: nDCG@3 MeLU 0.793 vs AT-PAML 0.788 vs REG-PAML 0.779; nDCG@5 MeLU 0.800 vs AT-PAML 0.806 vs REG-PAML 0.803. On the Taobao CTR task, the best proposed variant reached AUC 0.5882 vs 0.5796 for the best baseline (+0.009). "For AUC, MeLU gets the worst result among all the methods." — [PAML, arXiv 2012.11842](https://ar5iv.labs.arxiv.org/html/2012.11842)
- PAML ML-1M MSE for major vs minor users: REG-PAML 1.194 / 1.236; MeLU 1.413 / 1.506. A personalised learning rate reduces the major/minor gap. — [arXiv 2012.11842](https://ar5iv.labs.arxiv.org/html/2012.11842)
- Buffelli et al. (2023): "when tuned correctly, standard and widely adopted deep learning models perform just as well as newer meta-learning models" on common cold-start benchmarks. A simple modular representation-learning approach performs comparably and is easier to deploy. Meta-learning is called impractical for real systems with large user counts and latency limits. — [Is Meta-Learning the Right Approach for the Cold-Start Problem?, arXiv 2308.08354](https://arxiv.org/pdf/2308.08354)
- Related few-shot evidence: a pre-trained model plus a nearest-centroid stage (Meta-Baseline) outperforms many MAML-type methods. — [Meta-Baseline, arXiv 2003.04390](https://arxiv.org/pdf/2003.04390)
- A 2025 survey lists MeLU as foundational for applying MAML to cold-start. — [Cold-Start Recommendation survey, arXiv 2501.01945](https://arxiv.org/pdf/2501.01945); [Deep Meta-learning in RecSys survey, arXiv 2206.04415](https://arxiv.org/pdf/2206.04415)

### Inferences
- The current user vector (mean of clicked minus a share of skipped) is already a nearest-centroid estimator, which is what Meta-Baseline-style results say is competitive. MAML-style adaptation of an 8-dim vector would amount to learning the step size and shrinkage per user. The per-user MAP fit already approximated that without gain.
- The one transferable idea is PAML's activity-dependent adaptation strength. In GBDT terms: give the model the user's click count and let it learn how much to trust the taste score. See section 4.
- Single domain: meta-learning does not need multiple domains (MeLU and MAMO run on MovieLens alone), so it is applicable. It is just unlikely to be worth the CPU and engineering cost at about 54k users.

### Gaps
- I did not retrieve MAMO's or MetaHIN's numerical results. MetaHIN needs a heterogeneous information network, which synthetic click data lacks.
- I found no meta-learning results reported as AUC split by user activity.

## 3. Item cold-start: borrowing strength from co-occurring items (graphs, LightGCN, label propagation)

### Takeaway
Graph propagation (LightGCN/SGL) and meta-generated embeddings (Meta-Embedding, MWUF) both report gains for tail and cold items. Gains depend on graph normalisation: symmetric GCN normalisation is reported to amplify popularity bias and hurt tail items. For 50k items with 8-dim vectors, one or two hops of degree-aware smoothing over an item-item co-click graph is cheap on a CPU. Apply it only to low-count items, with a blend weight that decays with click count.

### Cited Findings
- LightGCN keeps only neighbourhood aggregation over the user-item graph: e^(k+1)_i = Σ_{u∈N_i} 1/sqrt(|N_i||N_u|) · e^(k)_u. The final embedding is a weighted sum over layers, with no feature transforms or nonlinearities. — [LightGCN, arXiv 2002.02126](https://arxiv.org/pdf/2002.02126)
- SGL (self-supervised graph learning on top of LightGCN) is reported to "significantly improve recommendation accuracy, especially on long-tail items." — [SGL, arXiv 2010.10783](https://arxiv.org/pdf/2010.10783.pdf)
- SelfCF reports +14.4% Recall@50 over LightGCN for cold-start users. — [SelfCF, arXiv 2107.03019](https://arxiv.org/pdf/2107.03019)
- Graph convolutions amplify popularity bias. An inference-time correction for GCN backbones including LightGCN improves tail-item recommendation "without sacrificing the performance of popular items." — [How graph convolutions amplify popularity bias, FCS](https://journal.hep.com.cn/fcs/EN/1159669935163105726)
- Symmetric square-root normalisation is argued to harm long-tail item representations. HetroFair adds a similarity-dependent factor to LightGCN propagation. — [arXiv 2402.03365](https://arxiv.org/pdf/2402.03365)
- Popular and tail items keep a large degree gap during message passing. TSP enriches tail-item neighbourhoods before propagating. — [arXiv 2411.13892](https://arxiv.org/html/2411.13892v1)
- DAPEW (degree-aware propagation weighting) reports Recall@40 gains of 0.24%-25.88% over graph contrastive learning baselines on four datasets. — [DAPEW, KBS 2025](https://scholar.xjtu.edu.cn/en/publications/dapew-towards-robust-collaborative-filtering-with-graph-contrasti/)
- Meta-Embedding (Pan et al.) learns to generate initial ID embeddings for new ads. Average AUC gain over 6 base models vs random init: KDD Cup 2012 +0.73% to +4.61%; Tencent CVR +0.50% to +1.83%; MovieLens-1M +3.36% to +11.15%, across the cold and warm-up phases. — [arXiv 1904.11547](https://ar5iv.labs.arxiv.org/html/1904.11547)
- MWUF (SIGIR 2021) uses meta scaling and shifting networks to warm up cold item embeddings and is reported to adapt faster than MetaEmb. CoMeta reports MWUF does poorly on Taobao Ad. CoMeta adds collaborative information from similar items to meta-embeddings. — [MWUF, arXiv 2105.04790](https://arxiv.org/pdf/2105.04790); [CoMeta, arXiv 2303.07607](https://arxiv.org/pdf/2303.07607); [GME graph meta embeddings, arXiv 2105.08909](https://arxiv.org/pdf/2105.08909)
- UCC (SIGIR 2023) uses only user-item interactions on a GNN backbone. A teacher generates low-uncertainty interactions for cold items, and cold items are pushed toward the warm-item distribution. It reports an average 27.6% improvement on warm and cold items (the metric is not stated in the abstract). — [UCC, arXiv 2308.03470](https://arxiv.org/pdf/2308.03470)

### Inferences
- Concrete CPU recipe (my design; not from a single paper). Build an item-item weight matrix W_ij from co-clicks by the same user, or from "j clicked by users whose vector is close to i". Then set v_i' = normalize(n_i·v_i + λ·Σ_j W̃_ij n_j v_j), where W̃ is row-normalised and weights neighbours by their click count n_j, so that well-estimated neighbours dominate. Equivalently, use a blend weight α_i = n_i/(n_i+κ) and tune κ and λ on the rare-item pair-AUC. It is a sparse matrix product, so seconds on CPU for 50k items.
- Smoothing only helps if items that are co-clicked by the same users are close in true taste space. In a spherical taste generator they are, because users cluster in taste. The gain should show up mainly in the <15-click bucket. Weighting by neighbour count avoids the popularity-amplifying effect of symmetric normalisation.
- Item vectors with few clicks are noisy because they average few clicker vectors. An alternative to graph smoothing is to estimate v_i as the normalised mean of clicker user vectors weighted by those users' reliability (their click count). This is a one-hop user-to-item LightGCN step.
- Add a Beta-binomial smoothed item CTR, (clicks + a)/(shows + a + b) with a and b fitted by empirical Bayes. It is a standard rare-event CTR feature in the spirit of the hierarchical CTR papers above. The trees likely already use raw popularity, but the smoothed version reduces noise at low counts.

### Gaps
- No source directly measures whether graph smoothing improves item vectors with fewer than 15 interactions in an AUC sense. Most results are Recall@K or NDCG@K on the long tail, without per-degree breakdowns in the snippets I saw.
- I did not get UCC's per-metric tables.

## 4. Uncertainty-aware features for the ranker (posterior variance, observation counts)

### Takeaway
Gaussian or Bayesian embeddings that carry variance are well established, and the literature motivates high variance for sparse users. I found no paper that feeds embedding variance into a GBDT. For global ROC AUC, though, this is the most direct lever: the same cosine score means different click probabilities for a 3-click user and a 300-click user. The trees need the counts and a variance estimate to calibrate across users.

### Cited Findings
- Gaussian embeddings for collaborative filtering (Dos Santos et al., SIGIR 2017) represent users and items as distributions. A user with sparse or contradictory data should get a near-zero mean but high variance, rather than a collapsed point estimate. — [HAL paper](https://hal.sorbonne-universite.fr/hal-01582488/document); [review](https://liner.com/review/gaussian-embeddings-for-collaborative-filtering)
- An uncertainty-aware BPR variant replaces the sigmoid with a Normal CDF. The model jointly learns the mean and variance of scores, and the variance acts as per-prediction uncertainty. — [SBBD paper](https://sol.sbc.org.br/index.php/sbbd_estendido/article/download/44161/43924/)
- Bayesian deep ensemble CF (BDECF) adds epistemic uncertainty to user and item embeddings. — [arXiv 2504.10753](https://arxiv.org/html/2504.10753v1)
- MC dropout and Bayesian sampling need several forward passes, which adds latency, and conformal methods often leave rankings unchanged. This motivates cheap closed-form uncertainty. — [Uncertainty-Aware Adaptive Recommendation, arXiv 2605.17788](https://www.alphaxiv.org/abs/2605.17788.md)
- BPMF posteriors for low-count users stay close to the prior, so posterior variance is a direct function of the count. — [arXiv 1407.7840](https://ar5iv.arxiv.org/html/1407.7840)
- PAML's per-user adaptive learning rate improves balance between minor and major users (MSE gap 0.042 for REG-PAML vs 0.093 for MeLU on ML-1M). This supports making model trust depend on user activity. — [arXiv 2012.11842](https://ar5iv.labs.arxiv.org/html/2012.11842)

### Inferences
- Closed-form uncertainty for this spherical setup (derived here, not from a paper). For a user with n clicks of unit vectors x_k, the resultant length R̄ = ||(1/n) Σ x_k|| gives a von Mises-Fisher concentration estimate κ̂ ≈ R̄(d − R̄²)/(1 − R̄²) with d = 8. An approximate variance of the user direction is (1 − R̄²)/(n·R̄²), and an approximate standard error of the score u·v is sqrt((1 − (û·v)²)/(n·κ̂)). Do the same for items, using the clickers' vectors.
- Features to add: n_user_clicks, n_user_shown, R̄_user, κ̂_user, n_item_clicks, n_item_shown, R̄_item, score_se, and interaction terms. Examples: score·n/(n+k) for a few values of k, score/score_se (a z-score), and a lower confidence bound score − z·score_se. GBDTs can learn count-by-score interactions, but explicit products and ratios help when the interaction is multiplicative.
- Add slate-relative features: score minus the slate mean, score rank within the slate, and the gap to the slate's top score. Global AUC mixes slates, and these make low-n users' scores comparable across users. This is an inference; I found no citation for it.
- Since within-slate ranking for one user is invariant to per-user scale, uncertainty features will mostly lift global AUC (calibration across users and items), not within-slate AUC. Within-slate gains for rare items have to come from better item vectors (section 3) or item-specific score uncertainty, which does vary within a slate.

### Gaps
- I found no study quantifying the AUC gain from feeding posterior variance or count features to a GBDT click model.
- I found no dedicated reference for vMF-based uncertainty in recommendation. The formulas above are standard directional statistics applied by me.

## 5. Reported magnitude of improvements for low-activity users and rare items

### Takeaway
Reported gains for sparse segments are mostly small: about 1% RMSE for the sparsest users from constrained or Bayesian PMF, and less than 0.01 AUC for meta-learning on CTR. Item cold-start embedding generation and graph methods report larger relative gains (AUC +0.7% to +4.6% on ads; Recall up to +26%), but on real data with side features or richer graphs.

### Cited Findings
- Constrained BPMF: -0.92% RMSE for users with ≤25 ratings vs -0.01% for the heaviest users. — [arXiv 1407.7840](https://ar5iv.arxiv.org/html/1407.7840)
- PAML: CTR AUC 0.5882 vs 0.5796 baseline; MeLU worst. — [arXiv 2012.11842](https://ar5iv.labs.arxiv.org/html/2012.11842)
- Tuned standard models about equal to meta-learning on cold-start benchmarks. — [arXiv 2308.08354](https://arxiv.org/pdf/2308.08354)
- Meta-Embedding: AUC +0.73% to +4.61% (KDD Cup 2012), +0.50% to +1.83% (Tencent), +3.36% to +11.15% (ML-1M) for cold ads. — [arXiv 1904.11547](https://ar5iv.labs.arxiv.org/html/1904.11547)
- SelfCF: +14.4% Recall@50 over LightGCN for cold-start users. — [arXiv 2107.03019](https://arxiv.org/pdf/2107.03019)
- DAPEW: Recall@40 +0.24% to +25.88%. — [DAPEW](https://scholar.xjtu.edu.cn/en/publications/dapew-towards-robust-collaborative-filtering-with-graph-contrasti/)
- UCC: an average of +27.6% on cold and warm items (metric unspecified). — [arXiv 2308.03470](https://arxiv.org/pdf/2308.03470)

### Inferences
- Realistic expectation for this pipeline: about +0.002 to +0.01 global AUC from uncertainty, count and interaction features, plus a few points of pair-AUC in the <15-click item bucket from graph smoothing. These are guesses by analogy, not measured.
- Part of the gap between active and cold users is irreducible noise: a user with 3 clicks simply has a noisier taste estimate. No method fully closes it. Measure gains as segment AUC on validation before trusting them on the leaderboard.

### Gaps
- No source gives AUC or NDCG for low-activity users in a slate-based, single-click synthetic setting.
- Several paper-level numbers (MAMO, MWUF, UCC tables) were not retrieved.
