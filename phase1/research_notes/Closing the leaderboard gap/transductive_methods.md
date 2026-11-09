# Transductive & Semi-Supervised Methods Using the Unlabeled Eval Set

Scope note: This covers legitimate transductive / semi-supervised techniques that use the **features and structure** of the unlabeled evaluation set (eval users' histories, eval item co-occurrence, eval-item presence) WITHOUT ever using eval click labels. Label-leaking approaches are flagged explicitly in the last section. Context from the assignment: ~54k users, 50k items, 8-dim unit-sphere embeddings, item vectors from SVD + softmax fine-tuning of the user-item click matrix, user vectors from clicked-item history, global ROC AUC metric. The team already folds eval users' past-click histories into the click matrix (so a core transductive step is already in place).

## Q1: Transductive matrix factorization / graph methods that incorporate test users & test items at training time — what concretely helps?

### Takeaway
Plain matrix factorization is *already* transductive: it assumes at train time that test users/items are the same entities seen in training, so including eval users' histories and eval items in the factorized matrix (which the team does) is the canonical, fair transductive step. The incremental wins come from (a) making sure every eval item and eval-user history edge is in the factorized graph, and (b) graph-smoothing / Laplacian-regularized variants that propagate structure from the dense eval histories. There is no evidence of a large additional gain beyond what is already captured once all eval-side interactions are in the matrix.

### Cited Findings
- Matrix factorization is inherently transductive: "at training time, we implicitly assume that all test contexts will be the same as during training"; inductive learning by contrast must handle unseen user-item contexts at test time — [Situating Recommender Systems in Practice (arXiv 2211.06365)](https://arxiv.org/pdf/2211.06365)
- Standard MF user/item embeddings "can only be learned transductively," which is why serving brand-new users is hard; inductive alternatives (e.g., IDCF, ICML 2021) compute query-user embeddings by aggregating "meta latents" from key/support users rather than learning a per-user parameter — [Towards Open-World Recommendation: Inductive Model-based CF (ICML 2021)](https://icml.cc/virtual/2021/spotlight/8800)
- Theory framing: transductive CF can be analyzed as bounding classification error on a *fixed* test set, assuming the test set is drawn from the same observed matrix as training with no overlap in labels — [Rethinking Neural vs. Matrix-Factorization CF (arXiv 2110.12141)](https://arxiv.org/pdf/2110.12141)
- Inductive Relational Matrix Completion splits users into "support users" (transductive MF embeddings) and "query users" (inductive embeddings), and shows the inductive form can match transductive MF's expressive power on query users under mild conditions — [Inductive Relational Matrix Completion (deepai)](https://deepai.org/publication/inductive-relational-matrix-completion)
- A 2008 Netflix-Prize-era paper introduced a transductive MF variant that "uses the ratings of test instances to improve predictions" — note: this used test *ratings* (inputs/history), not held-out test labels — [Investigation of various MF methods (ACM/SZE)](https://papers.sze.hu/research-portal/publications/10.1145/1722149.1722155)
- Fold-in: item embedding = item-side factor × singular values (U = user embeddings, VΣ = item embedding matrix); fold-in lets you update SVD for new/changed interactions without full retrain, used because retraining is "infeasible due to computational cost" when the matrix changes rapidly — [Block-based SVD for recommenders (arXiv 1907.07410)](https://arxiv.org/pdf/1907.07410)
- Graph warm-start methods exist specifically to fold new interactions into graph-based recommenders quickly — [Ultra Fast Warm Start Solution for Graph Recommendations (arXiv 2509.01549)](https://arxiv.org/pdf/2509.01549)
- SVD++ / Surprise handles unknown users/items by zeroing their bias and factor terms; plain SVD "is incapable of modeling [a new user] unless the whole model is retrained" — [Matrix factorization (Wikipedia)](https://en.wikipedia.org/wiki/Matrix_factorization_(recommender_systems)); [Surprise MF docs](https://surprise.readthedocs.io/en/stable/matrix_factorization.html)

### Inferences
- Because the team already injects eval users' histories into the click matrix, the main transductive mechanism (test users/items present at factorization time) is already exploited. The marginal, fair improvement left is to verify completeness: every eval item appears in training (stated as true), and every (eval-user, clicked-item) edge from the last-20 history is included so eval users get well-estimated embeddings rather than cold-start zeros.
- A Laplacian/graph-smoothing regularizer on the item factors (items that co-occur in eval histories pulled closer) is the natural way to let the dense eval-side structure refine item vectors — this connects directly to Q3 and to label propagation (Q2) and does not touch labels.

### Gaps
- No source reports a specific AUC delta for "adding eval items/users to MF" vs not, on a synthetic sphere-embedding CTR task; the gain is expected but unquantified in the literature.

## Q2: Label propagation / self-training / pseudo-labeling for CTR — does it help when the base model is already strong? Gains, pitfalls, confirmation bias.

### Takeaway
Pseudo-labeling (predict eval → add high-confidence rows as labels → retrain) is a well-known Kaggle technique and is NOT label leakage (no true test labels used), but it is empirically unreliable and especially risky when the base model is already strong: it reinforces the model's own errors (confirmation bias), gains saturate quickly, and it frequently leaves scores unchanged or worse. Label propagation / graph-smoothing is the "safer" semi-supervised cousin because it propagates *structure* rather than hard predicted labels.

### Cited Findings
- Pseudo-labeling in Kaggle = add test examples whose predictions you are confident about to the training set; first popularized by team Wizardry in the Santander Customer Transaction Prediction competition; "can help models refine their coefficients with more data, though it doesn't always work," and "whether it helps has to be tested empirically" — [Kaggle Book excerpt (Packt)](https://subscription.packtpub.com/book/data/9781835083208/10/ch10lvl1sec79/pseudo-labeling)
- Risk: adding pseudo-labels "may leave results unchanged or make them worse if the pseudo-labeled data carries noise" — [Kaggle Book excerpt (Packt)](https://subscription.packtpub.com/book/data/9781835083208/10/ch10lvl1sec79/pseudo-labeling)
- Confirmation bias (the central pitfall): "naive pseudo-labeling overfits to incorrect pseudo-labels due to the so-called confirmation bias" — wrong predictions get reinforced during training — [Arazo et al., Pseudo-Labeling and Confirmation Bias (arXiv 1908.02983)](https://arxiv.org/pdf/1908.02983)
- Mitigations that worked in Arazo et al.: (1) **mixup** augmentation (acts like label smoothing, curbs overconfidence), (2) a **minimum number of labeled samples per mini-batch**, (3) use **soft** pseudo-labels (output probabilities) rather than hard one-hot. Error rates: CIFAR-10 (500 labels) 8.80% vs 12.36% (Π-model); CIFAR-100 (10k labels) 32.15% vs 36.08% (MT); SVHN (500 labels) 3.64% vs 4.23% (ICT) — [emergentmind summary of 1908.02983](https://www.emergentmind.com/papers/1908.02983.md)
- Poor calibration drives confirmation bias; BaM-SSL (Loh et al., TMLR 2023) improves uncertainty estimates via Bayesian model averaging, reporting up to 16% test-accuracy gain on CIFAR-100 with 400 labels — [Mitigating Confirmation Bias via Bayesian Model Averaging (TMLR 2023)](https://mlanthology.org/tmlr/2023/loh2023tmlr-mitigating)
- Threshold choice is delicate: very high thresholds "imply excessive trust in the confidence measure," which can be biased with small labeled samples; DNNs are "poorly calibrated" so temperature scaling is advised before thresholding; adaptive/class-specific thresholds (FlexMatch-style, curriculum) outperform a single static threshold — [Self-Training: A Survey (arXiv 2202.12040)](https://arxiv.org/pdf/2202.12040); [Enhancing Self-Training (arXiv 2301.07294)](https://arxiv.org/pdf/2301.07294)
- Graph self-training: A3-GCN uses **ensemble agreement** as the confidence signal and adjusts thresholds per model — a concrete way to reduce single-model overconfidence — [Enhancing Self-Training Methods (arXiv 2301.07294)](https://arxiv.org/pdf/2301.07294)
- Pseudo-Label Selection as a decision problem: early overfitting to "overconfident but wrong" pseudo-labels propagates into the final model; Bayesian pseudo-label selection proposed as fix — [Pseudo Label Selection is a Decision Problem (paperswithcode)](https://www.paperswithcode.com/paper/pseudo-label-selection-is-a-decision-problem)
- Diminishing returns with a strong base: a music reward-model paper found performance **saturates** as the pseudo-labeled set grows (a 64k set matched the full set) — [CMI-RewardBench (arXiv 2603.00610)](https://arxiv.org/pdf/2603.00610)
- Overfitting symptom (val→LB gap): a surgical-video challenge got ~0.33 mAP on hold-out val but 0.11 on the test server after pseudo-labeled training, read by authors as overfitting to the pseudo-labeled data — directly analogous to a val→leaderboard gap — [SurgToolLoc results (arXiv 2305.07152)](https://arxiv.org/pdf/2305.07152)
- Momentum/continuous pseudo-labeling (speech) reduced the overfit-to-own-text failure of standard pseudo-labeling — a smoothing/EMA variant worth noting — [Momentum Pseudo-Labeling (arXiv 2106.08922)](https://arxiv.org/pdf/2106.08922); [Continuous Pseudo-Labeling from the Start (arXiv 2210.08711)](https://arxiv.org/pdf/2210.08711)
- Industrial CTR data point (treat cautiously, see Gaps): "Generative Pseudo-Labeling for Pre-Ranking with LLMs" uses LLM-generated pseudo-labels for *unexposed* items to fight sample-selection bias and reports a 3.07% CTR lift in an A/B test (not a Kaggle/AUC result) — [arXiv 2602.20995](https://arxiv.org/abs/2602.20995)
- A BirdCLEF 2024 write-up reported performance (AUC-ROC metric) rising with pseudo-labels from target domains — one positive competition data point — [Kaggle BirdCLEF context, via search](https://subscription.packtpub.com/book/data/9781835083208/10/ch10lvl1sec79/pseudo-labeling)

### Inferences
- With an already-strong base model on a *global* ROC AUC metric, pseudo-labeling's upside is small and its downside (confirmation bias widening the val→LB gap) is material. If tried, it should be: soft labels, high + calibrated confidence threshold (temperature-scale first), only a modest fraction of eval rows, mixed with real labeled rows each batch, and one iteration — not iterated self-training.
- Label propagation / Laplacian smoothing (propagating structure over the user-item graph, not hard predicted clicks) is lower-risk than hard pseudo-labeling and aligns with Q1/Q3; it fits a global-AUC objective because it refines embeddings rather than injecting potentially-miscalibrated binary targets.
- For AUC specifically, hard pseudo-labels distort the score distribution and can hurt ranking calibration; soft/temperature-sharpened targets are preferable.

### Gaps
- No source gives a clean, isolated AUC delta for pseudo-labeling on a grouped/global-AUC CTR task with a strong base model; the Kaggle consensus is "test it, often neutral-to-negative."
- arXiv 2602.20995 (Feb 2026) is very recent and its number (3.07% CTR, A/B) is industrial, not a controlled AUC benchmark — could not independently corroborate; use only as weak supporting evidence.

## Q3: Using the eval set's own item co-occurrence to refine item embeddings

### Takeaway
Building item-item co-occurrence from eval users' histories (and any eval slates) and using it to refine item vectors is a legitimate, label-free transductive signal — this is exactly the Item2Vec idea (skip-gram on item sets) and it is reported to be competitive with SVD. It directly complements the team's SVD item factors and can be blended as an auxiliary smoothing/co-training signal.

### Cited Findings
- Item2Vec (Barkan & Koenigstein, RecSys 2016) adapts skip-gram with negative sampling (word2vec) to item CF: treats each basket/set of items as a "sentence," discards temporal/spatial ordering so **co-occurrence within a set drives similarity**; "can infer item-item relations even when user information is not available" and is "competitive with SVD" — [Item2Vec (arXiv 1603.04259)](https://arxiv.org/pdf/1603.04259)
- Session/window variant slides a context window over interaction sequences, placing frequently co-occurring items closer in embedding space — [Item2Vec (Shaped AI docs)](https://docs.shaped.ai/docs/v2/model_library/item2vec)
- Recommendation can be framed as information propagating from rated to unrated items over an item/user similarity graph (label-propagation view), addressing sparsity/cold-start — [SIGIR 2011, Wang et al.](https://webarchive.lib.cuhk.edu.hk/20210324164535mp_/http://www.cse.cuhk.edu.hk/~king/PUB/SIGIR2011-SWSM-Wang.pdf)
- Classic label propagation balances fitting known labels against **graph smoothness** (closed-form via graph Laplacian) — the mechanism for pulling co-occurring items' embeddings together — [Label Efficient SSL via Graph Filtering (arXiv 1901.09993)](https://arxiv.org/pdf/1901.09993); [Unified View of Graph-based SSL (CORE)](https://core.ac.uk/works/89657270)

### Inferences
- A concrete, fair recipe: build an item-item co-occurrence/PPMI matrix from ALL histories (train + eval users' last-20 lists), factor it or run Item2Vec/skip-gram, then either (a) concatenate/blend those vectors with the SVD+softmax item vectors, or (b) add a Laplacian regularizer so SVD item factors are smoothed toward high-co-occurrence neighbors. No labels involved → not leakage.
- On an 8-dim sphere with unit-norm taste vectors, co-occurrence captures the same geometry (items clicked together are close on the sphere), so this signal should be well-aligned with the generative model and is a strong candidate for a small, safe gain.

### Gaps
- No source quantifies the AUC gain from adding eval-side co-occurrence to an existing SVD item model specifically; Item2Vec's "competitive with SVD" is a ranking-quality statement, not a delta on top of SVD.

## Q4: Test-time augmentation (TTA) / test-time adaptation for tabular/CTR models

### Takeaway
Fully test-time adaptation (adapting the model using only the unlabeled test distribution, no test labels) is an active area for tabular data (FTAT, AdapTable, TabLog, all 2024-25) and is label-free/fair, but the reported gains are mostly on distribution-shift benchmarks, not grouped-AUC CTR. Classic test-time *augmentation* (perturb inputs, average predictions) has thin but real tabular evidence; the one strong AUC result bundles TTA with a large ensemble so TTA's isolated contribution is unclear.

### Cited Findings
- FTAT (Zhou et al., AAAI 2025): fully test-time adaptation using only test data; argues image-oriented TTA fails on tables due to label+covariate shift, weak augmentation options, and model/task sensitivity; reports gains over prior SOTA on six benchmarks — [Fully Test-time Adaptation for Tabular Data (arXiv 2412.10871)](https://arxiv.org/html/2412.10871v1); [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34466)
- AdapTable (KAIST): source-free TTA to unlabeled target data; explicitly handles **label distribution shift** that other TTA methods overlook — relevant because eval CTR base rate may differ from train — [AdapTable (arXiv 2407.10784)](https://arxiv.org/html/2407.10784v4)
- TabLog (Ren et al., ICML 2024): TTA via logic rules (rule structure fixed across domains, parameters/weights adapt), plus contrastive loss; competitive-or-better on several benchmarks; code public — [TabLog (PMLR v235)](https://proceedings.mlr.press/v235/ren24b.html)
- Test-time **augmentation** on tabular data (Cohen, Dagan et al., IEEE Access 2021): ensemble of 42 models + TTA reached AUC 0.915 on private test vs 0.868 APACHE IV baseline; credited with winning WiDS Datathon 2020 (Kaggle) — but gain is confounded with the large ensemble — [IEEE Access TTA tabular](https://www.bgu.ac.il/en/researcher/noa-dagan/publications/319135149/)
- TTA for tabular anomaly detection: average AUC gains of +0.037 (autoencoder), +0.016 (OC-SVM), +0.023 (LOF) — concrete but for anomaly detection, not CTR — [Boosting Anomaly Detection using Unsupervised Diverse TTA (arXiv 2110.15700)](https://ar5iv.labs.arxiv.org/html/2110.15700)
- Simple tabular TTA recipe: copy rows with small Gaussian noise added, average predictions — [Machine Learning Mastery tutorial](https://machinelearningmastery.com/?p=10637)

### Inferences
- For this task, the most relevant TTA idea is **label-distribution adaptation** (AdapTable): if the eval CTR base rate differs from train, recalibrating predicted-probability shift from the unlabeled eval marginal is a fair, low-risk adjustment that can move AUC's downstream calibration (though pure ranking AUC is threshold-free, so a monotone recalibration leaves AUC unchanged — only matters if it changes relative ordering).
- TTA via input perturbation is weakly supported and awkward for embedding-based CTR (what to perturb on an 8-dim sphere is unclear); probably lower priority than Q1/Q3 methods.

### Gaps
- No source reports TTA/TTA-adaptation gains on a grouped or global-AUC CTR recommendation task; all tabular evidence is classification/anomaly/distribution-shift.
- Pure ranking AUC is invariant to any monotone score transform, so TTA recalibration helps AUC only if it is non-monotone / per-group — not established in sources.

## Q5: Evidence of +0.001–0.005 AUC gains on grouped CTR, and whether these methods are "fair" (not label leakage) in competitions

### Takeaway
The clear, consistent rule: using the unlabeled test set's **features/structure** (histories, co-occurrence, test-item presence, test marginal distribution) is transductive and considered FAIR / not leakage; using the test set's **true labels** in any form is leakage and disqualifying. No source gives a precise "+0.001 to +0.005 AUC" figure for these methods on a grouped CTR task — that specific magnitude is unverified in the literature.

### Cited Findings
- Transductive learning = "seeing the whole graph (including the test set but without the labels of the test set) beforehand" — the canonical definition; this is legitimate — [Benefits and Risks of Transductive Approaches (arXiv 2406.12011)](https://arxiv.org/html/2406.12011v1)
- Kaggle community consensus: retraining on pseudo-labeled test data "is not leakage, since no true test labels are used, though it is a form of transductive learning" — [fast.ai forum thread](https://forums.fast.ai/t/pseudo-labeling-in-keras/461)
- BUT leakage can still occur in transductive setups "while not violating the transductive setting per se" when the split doesn't match the task's assumptions (duplicated/overlapping examples across train/test), which "can still invalidate the intended evaluation" — [Don't Push the Button! Data Leakage Risks (arXiv 2401.13796)](https://arxiv.org/pdf/2401.13796)
- Competition integrity: participants sometimes "intentionally fine-tune their models against the test datasets to inflate results"; test-set overfitting and repeated test evaluations are known abuses (teams disqualified for excessive test evaluations) — distinct from fair transductive use — [transductive/leakage search synthesis, arXiv 2401.13796](https://arxiv.org/pdf/2401.13796)

### Inferences
- **Fair (will use):** including eval items + eval users' histories in the factorized matrix; eval-side item co-occurrence (Item2Vec/PPMI); Laplacian/graph smoothing over the combined user-item graph; label-distribution / marginal adaptation from the unlabeled eval set. All use inputs only.
- **Leaking (will NOT use):** anything that uses the eval click label — e.g., training on eval rows' true labels, choosing thresholds/features by peeking at eval labels, or pseudo-labeling where the "label" is actually derived from leaked ground truth. Hard pseudo-labeling from the model's own predictions is technically fair but is a confirmation-bias risk, not a leakage risk.
- Expected magnitude: given the base model is already strong and the main transductive step (eval histories in the matrix) is already done, realistic additional fair gains are small (sub-0.005 AUC, plausibly sub-0.001); co-occurrence smoothing is the best bet for a safe small gain, pseudo-labeling is the highest-variance (could help a hair or widen the val→LB gap).

### Gaps
- No source provides a measured "+0.001 to +0.005 AUC" for transductive/co-occurrence/pseudo-labeling on a grouped or global-AUC CTR task; this exact magnitude claim cannot be substantiated and should be treated as an untested hypothesis to validate on the team's own local CV/LB.
- No competition-rules source was found that explicitly rules on this specific Huawei TechArena task; the fairness judgment rests on the general transductive-vs-label-leakage distinction above.
