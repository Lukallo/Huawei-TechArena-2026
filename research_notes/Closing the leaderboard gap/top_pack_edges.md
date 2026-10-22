# Techniques That Separate the Top from the Pack in Synthetic Latent-Factor MNL CTR Competitions

Scope note: there are no public write-ups of the Huawei Ireland Tech Arena recommendation/CTR tasks (see Q4), so the actionable material comes from (a) the theory of Bayes-optimal scoring/AUC and (b) published winning solutions of grouped-impression CTR/recommendation competitions. Findings are mapped back to the user's exact situation: synthetic data, 10-candidate slates, ≤1 click, 37% no-click, known MNL generator (unit taste vectors on the 8-sphere, click = softmax over β·(u·i) + repeat bonus + per-user no-click outside option), global pooled ROC AUC as the metric, pack bunched 0.824–0.8266.

---

## Q1. Best achievable AUC under a known latent-factor MNL, and how to get closest

### Takeaway
Under a known MNL generator the Bayes-optimal score is the true posterior click probability p; because labels are a noisy (Bernoulli/categorical) draw from p, the optimal AUC is strictly < 1 and is a computable ceiling. The user can measure this ceiling directly on their own twin simulator by scoring with the true p, then spend remaining effort on posterior-variance reduction (Rao-Blackwellization over the taste posterior) and cross-event calibration rather than new model families.

### Cited Findings
- The Bayes error (and hence the achievable floor on error / ceiling on AUC) is non-zero whenever labels are not a deterministic function of the input; it is the lowest possible error for any classifier of a random outcome and gives a lower bound on achievable error — [Wikipedia: Bayes error rate](https://en.wikipedia.org/wiki/Bayes_error_rate); [Supervised Classification overview, arXiv:1710.09230](https://arxiv.org/pdf/1710.09230)
- AUC for a score s equals P(s(X⁻) < s(X⁺)) where X⁺, X⁻ are random draws from the positive and negative classes — [NeurIPS 2014, Clémençon et al.](https://proceedings.nips.cc/paper_files/paper/2014/file/7fe1f8abaad094e0b5cb1b01d712f708-Paper.pdf). This is the operational definition to use when computing the Bayes-optimal AUC by Monte Carlo with true p as the score.
- There is a formal, published treatment of the optimal AUC as a reference point: Ushio, Ishida & Sugiyama, "Bayes-Optimal BER and AUC" propose soft-label estimators of the optimal AUC and BER and give (Theorem 4.1) a mapping F_ν relating the optimal AUC under injected label noise ν to the noiseless optimum: AUC*_ν = 1 − F_ν(1 − AUC*), BER*_ν = F_ν(BER*). This confirms that (i) the optimum is estimable from soft labels / posterior probabilities, and (ii) added label noise strictly lowers the optimal AUC via a known monotone map — [arXiv:2609.02304 (2026 preprint, peer-review status unverified)](https://arxiv.org/abs/2609.02304v1)

### Inferences
- The exact ceiling for this task is directly computable and the user already has the tool to do it (twin.py): simulate many events with the true generator parameters, compute true per-candidate p = softmax(β·(u·i) + repeat)/(with outside option), assign Bernoulli/categorical click labels from those same p, then compute global AUC using true p as the score. That number is the Bayes-optimal global AUC ceiling. The gap between it and 0.824 is the only headroom that exists; if the ceiling is ~0.83–0.84 the pack is already near the wall and the contest is won on calibration + variance, not modelling.
- Two distinct losses separate the user from the ceiling: (a) parameter/estimation error (their recovered β, taste vectors, outside option differ from truth) and (b) irreducible Bernoulli noise (cannot be removed). Decomposing these on the twin (score with true p vs. score with estimated p) tells them how much of the 0.824→ceiling gap is estimation error that modelling can still recover vs. noise that nobody can beat. This is the single highest-value experiment.
- Because the Bayes-optimal score is a posterior probability, the right variance-reduction move is Rao-Blackwellization: predict E[click | data] by integrating the click probability over the full posterior of the user and item taste vectors (which they already represent as a vMF posterior) instead of plugging in a MAP/point estimate. Monte-Carlo averaging softmax click probs over posterior samples of u and i is provably lower-variance than softmax at the posterior mean (Jensen gap), and matches the Bayes-optimal target exactly. Their note that "per-user MAP taste" was a dead end but "Bayesian vMF posterior + item uncertainty" was their biggest win is consistent with this: push the integration further (more posterior samples, integrate item uncertainty jointly with user uncertainty, propagate uncertainty in β).
- Calibration does not change within-event ranking but is decisive for the global pooled metric — see Q-calibration below; this is where the outside-option scale per user feeds directly into global AUC.

### Gaps
- Could not retrieve a closed-form Bayes-optimal AUC specifically for an 8-dim MNL with a sphere prior; none appears to exist in the literature. The Monte-Carlo-on-the-twin route is the only reliable way to get the exact number and is recommended over any formula.

---

## Q1b (calibration sub-question). Calibration for a POOLED (global) AUC — the most task-specific lever

### Takeaway
Global AUC over all candidate items pooled across events is NOT a weighted average of within-event AUCs; it decomposes into within-event (diagonal) and between-event (off-diagonal) terms, and the off-diagonal terms — which depend entirely on cross-event score alignment/calibration — carry most of the weight. Since the user reports within-event ranking is already the bottleneck at ~0.81 while global is 0.824, the remaining pack-gap most likely lives in cross-event calibration, which monotone per-event/per-user recalibration can improve without touching within-event order.

### Cited Findings
- Global AUC decomposes exactly as AUC_global = Σ_i Σ_j w_ij · AUC_ij with w_ij = |P_i||N_j| / (|P||N|), where clusters partition positives P_i and negatives N_j; the weights sum to 1. Diagonal (i=j) terms are within-cluster ranking; off-diagonal (i≠j) terms compare a positive in one cluster against a negative in another — [Decomposing Global AUC into Cluster-Level Contributions, arXiv:2508.07495](https://arxiv.org/html/2508.07495v1)
- A simple weighted average of within-cluster AUCs does NOT recover the global AUC — the cross-cluster pairs are missing from that average. In the paper's case study intra-cluster and inter-cluster totals were 0.120 and 0.651, summing to global 0.771, i.e. the between-cluster part dominated — [arXiv:2508.07495](https://arxiv.org/html/2508.07495v1)
- "Even when each individual cluster performs well internally, the global AUC can be degraded by inconsistent rankings between clusters"; low inter-cluster AUC means "one cluster's positives are consistently scored below another's negatives, suggesting potential score miscalibration or bias" — [arXiv:2508.07495](https://arxiv.org/html/2508.07495v1)
- Practical remedy from the paper: a monotone transformation applied within each cluster leaves AUC_ii unchanged (preserves within-cluster order) but changes cross-cluster comparisons, so it can raise the inter-cluster terms; fit these transformations on held-out data to avoid overfitting, and recompute the decomposition after each change as a sanity check — [arXiv:2508.07495](https://arxiv.org/html/2508.07495v1)

### Inferences
- Treat each event (slate) — or each user — as a cluster. The clicked item is the lone positive; the 9 others (and all 10 in no-click events, which are all negatives) are negatives. With 37% no-click events contributing 10 negatives and 0 positives each, the between-event negative pool is enormous, so the off-diagonal weight w_ij dominates the metric. Conclusion: global AUC is governed far more by "is this clicked item in an easy/high-propensity event scored above a non-clicked item in a hard/low-propensity event?" than by within-event order. That is a pure cross-event calibration question.
- The per-user no-click outside option in the generator is exactly the cross-event scale knob. If the user's model does not reproduce the correct per-user/per-event click-probability scale (how "clickable" this user's whole slate is), between-event pairs will be mis-ordered even with perfect within-event ranking. Actionable: calibrate predicted click probabilities per event/user so the predicted probability of the top item reflects the true propensity-to-click-at-all (1 − P(outside option)). Because the generator is known, the outside-option term can be estimated per user and folded into the score as an event-level offset. This is label-safe (uses only the generator form + each user's own history), not a leak.
- Their observed val→LB pattern (late/low-click-user events score 0.816→0.770 and drag the total) is a between-cluster symptom: low-click users' positives are being scored below high-click users' negatives. A monotone per-user recalibration fit on held-out data is the textbook fix and is low-risk because it cannot hurt within-event AUC.
- Caveat the paper flags directly: a pooled-AUC gain does not guarantee better probabilities; track log-loss/Brier too, and verify any cross-event recalibration on the paired-row validation they already trust rather than the public LB.

### Gaps
- No recommender-specific paper was found that quantifies the within- vs between-event AUC split for slate CTR; the decomposition is general but the user should compute the actual split on their own data to confirm where the headroom is (quick to do; same machinery as Q1 twin experiment).

---

## Q2. What winning grouped-impression CTR/recommendation solutions do for the last 0.002–0.005 of AUC

### Takeaway
Across Criteo, Avazu, Outbrain, and RecSys Challenge 2019, the final margin came from (1) large-scale ensembling of diverse families with bagging, (2) blending/stacking fit ONLY on held-out (validation/OOF) data to avoid rewarding overfit base models, and (3) very heavy feature engineering feeding GBDTs — not from a single exotic model. Deep sequence models repeatedly did NOT win these; trees + FFM/FM + disciplined ensembling did. Pseudo-labeling the test set is a known, legitimate last-mile trick where allowed.

### Cited Findings
- **RecSys Challenge 2019 (Trivago, grouped-impression click/ranking, metric MRR):** winner LogicAI (Warsaw) used traditional feature engineering + tree boosting while many rivals used deep learning; a workshop report states the winning ensemble had over 25,000 hand-engineered features — [RecSys 2019 workshop summary](https://web-ainf.aau.at/pub/jannach/files/Workshop_RecSys_Challenge_2019.pdf); [Winners announced](https://www.globenewswire.com/news-release/2019/10/10/1928207/0/en/recsys-challenge-2019-winners-announced.html)
- **2nd place (Layer 6 AI):** built session context at global and local levels, then trained GBDT and deep-learning re-rankers; finished <0.3% relative MRR behind 1st — [Layer 6 AI RecSys 2019 solution](https://www.cs.toronto.edu/~mvolkovs/recsys2019_challenge.pdf) and [project page](https://www.cs.toronto.edu/~cheng/projects/recsys_challenge_2019/)
- **5th place (TU Dortmund):** GBDT learning-to-rank + Bayesian Personalized Ranking + Doc2Vec embeddings; finished 0.53% below the winner — [RecSys 2019 workshop summary](https://web-ainf.aau.at/pub/jannach/files/Workshop_RecSys_Challenge_2019.pdf). Takeaway: top teams are separated by well under 1% and all converge on GBDT + feature engineering + ensembling.
- **Criteo (2014) and Avazu CTR:** both won by Field-aware Factorization Machines (FFM); the FFM authors state FFM won two Kaggle CTR challenges, and in the second "all top teams use FFM" — [FFM paper, Juan et al.](https://www.csie.ntu.edu.tw/~cjlin/papers/ffm.pdf); [Chih-Jen Lin RecSys talk](https://www.csie.ntu.edu.tw/~cjlin/talks/recsys.pdf)
- **Avazu NTU solution:** an ensemble of 20 models; bagged stage private LogLoss 0.3807 — ensembling many FFM variants was the margin-maker — [kaggle-avazu GitHub README](https://github.com/aelaibi/kaggle-avazu)
- **Outbrain click prediction (metric MAP@12), 19th/≈1000, top 2% — Gabriel Moreira:** best single models were FTRL logistic regression (LB 0.67697) and LibFFM (0.67932); a plain weighted arithmetic average of logits of 3 FFM + 1 FTRL reached 0.68418; a GBDT (XGBoost, 100 trees, ranking objective) blending the top-3 FFM + top-3 FTRL predictions with 15 engineered numeric features (user view counts, user-preference similarity, average CTR by category) reached public 0.68688 / private 0.68716. Key discipline: the blender was trained ONLY on validation-set data, not on training-set predictions, because training-set predictions favor overfitted models and hurt generalization — [KDnuggets: Feature Engineering for Kaggle, Part 3](https://www.kdnuggets.com/2017/07/feature-engineering-help-kaggle-competition-3.html)
- Logit-space averaging (not probability-space) was the best simple blend in the Outbrain solution — [KDnuggets Part 3](https://www.kdnuggets.com/2017/07/feature-engineering-help-kaggle-competition-3.html)
- **General stacking discipline:** out-of-fold (OOF) predictions on fixed folds serve as features for a meta-model; overfitting is an especially big risk in stacking because many correlated predictors are combined — relevant when 0.001 AUC decides placement — [SAS: Why stacked ensembles win](https://blogs.sas.com/content/subconsciousmusings/2017/05/18/stacked-ensemble-models-win-data-science-competitions); [KDnuggets: Ensembles in Kaggle Part 2](https://www.kdnuggets.com/2015/06/ensembles-kaggle-data-science-competition-p2.html)
- **Diversity by data variation:** generating multiple versions of the training data via bagging and CV is a primary, low-risk way to create ensemble diversity (i.e. seed/bagging at scale) — [SAS blog](https://blogs.sas.com/content/subconsciousmusings/2017/05/18/stacked-ensemble-models-win-data-science-competitions)

### Inferences
- The user's blend (LightGBM + transformer + XGBoost + Bayesian posterior) is already diverse; the gain the pack-leaders typically squeeze out is from (a) MORE seeds/bags of the SAME strong models averaged (variance reduction, already partially done with their 4-seed NN and 4-model bag — push to larger N, it is near-monotone and label-safe), and (b) ensuring the blend is fit on OOF/held-out predictions, never on in-sample predictions. Their note that "blend-weight optimization" and "gated/stacked blending" were dead ends and "plain rank average is as good" is consistent with the Outbrain finding that simple averaging on held-out data is hard to beat — so the lever is MORE/DIVERSER base members and more seeds, not a cleverer combiner.
- The repeated lesson that trees + FFM/FM + feature engineering beat deep sequence models in grouped-impression CTR corroborates the user's own ruling-out of SASRec/HistNet; they are correctly invested in GBDT + posterior features. The marginal feature to try, given the winners' pattern, is more interaction features between the user-taste posterior and item vectors (e.g. per-event rank of cosine similarity, gap to the 2nd-best item, event-level dispersion of similarities) fed to the GBDT — the within-event "context" features the Layer 6 and LogicAI teams leaned on.
- Logit-space rather than probability-space averaging is a cheap thing to A/B on their paired validation.

### Gaps
- No competition was found whose published winning margin was itself exactly 0.001–0.005 AUC with a documented "last-mile" recipe; the evidence is that top teams cluster <1% apart and win on ensembling discipline + feature volume. Snapshot ensembling (cyclic-LR checkpoints) and seed-bagging at scale are standard but I found no CTR-specific quantified AUC delta for them — treat as low-risk variance reduction worth a few ten-thousandths, not a documented large jump.

---

## Q3. Transductive / semi-supervised use of the UNLABELED evaluation set

### Takeaway
Using the eval set's features, histories, and item co-occurrence (never its labels) is legitimate and is exactly the transductive setting; two concrete label-safe moves are (a) pseudo-labeling confident test events into training, and (b) fitting embeddings/statistics (co-occurrence, item-popularity, user-history pools) on train+test features combined. Pseudo-labeling is a documented Kaggle-winning trick but can hurt if the pseudo-labels are noisy — risky here given high Bernoulli noise.

### Cited Findings
- Transductive learning = the algorithm knows all item and user contexts that will occur in the test set up front; inductive = no test information at train time — [Situating Recommender Systems, arXiv:2211.06365](https://arxiv.org/pdf/2211.06365). Using test-set FEATURES (not labels) to build embeddings is the transductive regime and is standard, not a leak.
- Pseudo-labeling was introduced by team Wizardry in the Santander Customer Transaction Prediction competition: add test examples the model predicts confidently to the training set; the Kaggle Book warns it does not always help and can hurt if pseudo-labeled data is noisy — [The Kaggle Book, pseudo-labeling section (Packt)](https://packt-plus-non-live.prod.packtpub.com/en-pl/product/the-kaggle-book-9781801817479/chapter/modeling-for-tabular-competitions-9/section/pseudo-labeling-ch09lvl1sec52)
- Using unlabeled test data is the stated purpose of semi-supervised learning; the validation set is used only to check whether the pseudo-labeling settings work — [fast.ai forum: Pseudo Labeling](https://forums.fast.ai/t/pseudo-labeling-in-keras/461)
- Curriculum/confidence-ordered pseudo-labeling with parameter restarts each cycle is competitive with SOTA semi-supervised methods (94.91% CIFAR-10 @4000 labels) — supports confidence-gated, iterative pseudo-labeling over one-shot — [Curriculum Labeling, AAAI 2021, arXiv:2001.06001](https://ojs.aaai.org/index.php/AAAI/article/view/16852)
- Test-time training / adaptation treats each test context as unlabeled data compressed into a per-sequence hidden state, adapting the model at inference without labels — [Test-Time Training Layers in RecSys, arXiv:2411.15186](https://arxiv.org/html/2411.15186v1)

### Inferences
- Label-safe transductive moves for this task, in rough order of expected safety/value:
  1. **Fit the user/item taste posterior on train+eval histories jointly.** The eval set contains each user's history (their past clicks) and the item IDs shown; estimating item taste vectors and user posteriors from the union of train+eval observed clicks/co-occurrence uses only features/observed-history, not the eval labels being predicted. This sharpens the 8-dim item sphere exactly where the model is weakest (the user noted users see only ~78 distinct items and the item vectors are the key signal). This is the standard transductive embedding trick and is not a leak as long as the specific held-out click being scored is excluded.
  2. **Item co-occurrence / popularity statistics computed over the full candidate pool (train+eval exposures).** Exposure counts and co-occurrence are features of the slates, not labels; computing them over eval exposures is label-safe and can improve the item-vector estimates and any popularity prior.
  3. **Pseudo-labeling** confident no-click events (the model is very confident when the outside option dominates) back into taste estimation — but this is the riskiest given 37% no-click and high Bernoulli noise; the Kaggle Book's warning applies. If tried, use confidence gating + fit only on validation to verify, and expect small/zero gain.
- CRITICAL leak boundary: anything that uses the actual click outcome of the eval event being scored is a label leak and likely against rules. Using the eval users' PRIOR history (observed before the scored event) and the eval item exposures/co-occurrence is fine; using the realized click of the row you must predict, or any aggregate that includes it, is not. The user must also confirm competition rules allow training-time access to the eval feature set at all — some contests forbid using the test file during training even for features.

### Gaps
- No source quantifies the AUC gain from transductive embedding refitting specifically for slate CTR; expected effect is positive but small (sharper item vectors), and must be validated on paired rows. Whether the Huawei rules permit touching the eval file at train time is unknown and must be checked by the user.

---

## Q4. Public write-ups of the Huawei Ireland Tech Arena (2024/2025/2026) or similar synthetic-recommendation challenges

### Takeaway
No public winning-solution write-ups, winner names, or technique disclosures exist for the Huawei Ireland Tech Arena recommendation/CTR tasks; only event/press pages were found. There is no competitor intelligence to mine, so the edge must come from the theory and the transferable CTR-competition practices above.

### Cited Findings
- Agorize final-results pages exist for the 2023 ("Tech Arena Ireland") and 2024 ("Ireland Tech Arena – AI for Cloud X", themed server fleet management) events but list no winner names and no technique details — [2023 final results](https://huawei.agorize.com/en/challenges/irchack2023/pages/final-results?lang=en); [2024 final results](https://huawei.agorize.com/en/challenges/irelandrc2024/pages/final-results?lang=en)
- 2023 event: ~130 on-site participants / 35 teams; 2024 event: ~70 on-site participants — [2023 FAQ/results](https://huawei.agorize.com/en/challenges/2023-tech-arena-ireland/pages/faqs?lang=en); [press coverage, iTWire](https://itwire.com/it-people-news/education/huawei-kicks-off-tech-arena-competitions-for-students-in-europe)
- Prizes historically: USD 10,000 cash, Huawei Ireland mentorship, trip to China, internships — [Agorize 2023 challenge listing](https://www.agorize.com/es/challenges/2023-tech-arena-ireland)

### Inferences
- The absence of public solutions means the leaderboard pack is unlikely to be using a secret public technique; the bunching at 0.824–0.8266 is consistent with everyone being near the Bayes-optimal ceiling (Q1). This strengthens the case that the decisive lever is cross-event calibration (Q1b) + variance reduction via more seeds/posterior integration (Q1/Q2), not a new model.

### Gaps
- No winner interviews, GitHub repos, or arXiv papers tied to the Huawei Ireland Tech Arena recommendation task were found for any year. If the user wants competitor intel, the only route is the private competition forum/Discord, not the open web.

---

## Cross-cutting summary for the report writer (ranked, with leak flags)

1. **Measure the Bayes-optimal AUC ceiling on the twin simulator** (score with true p). Label-safe. Tells them how much headroom exists at all. Highest information value. (Q1)
2. **Cross-event / per-user calibration for the pooled metric.** Fit monotone per-user/per-event recalibration (folding in the estimated outside-option scale) on held-out data; cannot hurt within-event AUC, targets the dominant between-event terms of global AUC. Label-safe. Likely the biggest remaining lever given within-event is maxed. (Q1b)
3. **Push posterior integration / Rao-Blackwellization** (more vMF posterior samples, joint user+item+β uncertainty) — matches the Bayes-optimal target and reduces variance. Label-safe. (Q1)
4. **More seeds/bags of existing strong models, averaged; verify blend is fit on OOF/held-out only; try logit-space averaging.** Label-safe, low-risk, standard last-mile gain. (Q2)
5. **Transductive refit of item taste vectors / co-occurrence on train+eval FEATURES** (never the scored label). Label-safe IF rules permit touching the eval file at train time — FLAG: confirm rules. (Q3)
6. **Pseudo-labeling confident eval events** — legitimate but risky under high noise; small expected gain; FLAG: can hurt, validate hard. (Q3)
7. **LEAK — do NOT use:** the realized click of the eval row being scored, or any statistic that includes it. This is a label leak and almost certainly against rules. (Q3)
