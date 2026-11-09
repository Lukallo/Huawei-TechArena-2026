# Slate-aware and listwise click models, and maximising global ROC AUC in grouped click prediction

Setting recap: each event shows 10 candidates and at most one is clicked. Metric is ROC AUC over all rows pooled, not per event. The current model is LightGBM with per-candidate and within-slate relative features. Diagnostics: an oracle within-slate ranker gives about 0.95, an oracle has-click indicator about 0.90, the event-level has-click AUC is about 0.68, and predictions are slightly underconfident within slates.

## Q1. Multinomial logit / choice models with a no-click option (SlateQ, cascade/DBN/UBM), the P(any) x P(j | click) factorisation, and whether it helps global AUC

### Takeaway
The standard slate choice model is a conditional (multinomial) logit with a "null" item in the denominator. It factorises exactly into P(any click) x softmax share. It does not add information by itself, since the Bayes-optimal score for pooled AUC is still the marginal P(click_j). It helps only when it makes the two factors easier to estimate: a strong event-level outside-option model plus a sharp within-slate softmax. The web-search cascade models (DBN, UBM, DCM) are mostly about position and examination, so they matter little in a position-free setting.

### Cited Findings
- SlateQ (Ie et al., IJCAI 2019) uses a general conditional choice model: user i picks item j from slate A with probability v(x_ij) / Σ_{ℓ∈A} v(x_iℓ). Every slate gets a (k+1)-th null item ⊥, so P(j|A) = v(x_ij) / [v(x_i⊥) + Σ_{ℓ∈A} v(x_iℓ)]. In the conditional logit case v = exp(τ·u(x_ij)) with u typically linear (u = β·x). In the paper's simulations the null item has a fixed utility for all users — [SlateQ arXiv 1905.12767](https://ar5iv.labs.arxiv.org/html/1905.12767); [IJCAI19 version](https://cs.utexas.edu/~sanmit/papers/IJCAI19-Ie.pdf)
- SlateQ's production deployment reuses the existing myopic pCTR or logit scores as choice weights v(s,i). The live system takes them from an "immediate appeal" head of a multi-task DNN. The paper reports no fit or accuracy metrics for the choice model itself. Its robustness test, which trains on conditional logit while simulated users follow a cascade, measures policy return only — [SlateQ arXiv 1905.12767](https://ar5iv.labs.arxiv.org/html/1905.12767)
- The RLlib SlateQ implementation scores each document as exp(β · doc-user affinity), adds a "score_no_click" entry to the softmax, and zeroes Q-values when there is no click — [RLlib slateq_torch_model](https://git.protagon.space/hiro/ray/src/commit/c9a419ac76d66591fcb9c97e93365dd635a2c9cd/rllib/agents/slateq/slateq_torch_model.py)
- Grant & Leslie, "Learning to Rank under Multinomial Logit Choice": the MNL model captures users who "consider the ordered list of items as a whole and make a single choice among all the items and a no-click option". The no-click option gets dummy weights λ0 = 1, α0 = 1 — [arXiv 2009.03207](https://arxiv.org/pdf/2009.03207); [Lancaster PDF](https://www.lancaster.ac.uk/staff/grantj/LTRMNLUCB.pdf)
- Click-model family from web search. The cascade model allows exactly one click: the user scans top-down and stops at the first attractive item. DCM (Guo et al., WSDM 2009) adds position-dependent continuation. UBM (Dupret & Piwowarski, SIGIR 2008) conditions examination on the distance from the last click. DBN (Chapelle & Zhang, WWW 2009) separates attractiveness (before the click) from satisfaction (after the click). CCM ties continuation to the clicked document's attractiveness. Chuklin et al. (2015) is the standard survey. All of these are built on position and examination — [CLAX arXiv 2511.03620](https://arxiv.org/html/2511.03620v1); [arXiv 2112.02006](https://arxiv.org/pdf/2112.02006); [MSR multiple-click model](https://www.microsoft.com/en-us/research/wp-content/uploads/2009/02/Multiple-Click-Model-wsdm09.pdf)

### Inferences
- **The factorisation.** Under MNL with an outside option of utility u0(event), let S = Σ_k exp(u_k). Then:
  - P(click j) = exp(u_j) / (exp(u0) + S)
  - P(any click) = S / (exp(u0) + S) = σ(log S − u0)
  - P(j | click) = exp(u_j) / S

  The event's "has-click" logit is log-sum-exp(u) − u0. The project already uses a slate-level LSE of taste scores, which is the S term. What is missing is a learned u0 from event-level and user-level covariates.
- **Why the factorisation can help a GBDT.** The target is multiplicative: P(any) × share. Trees approximate products of a row-level and an event-level quantity poorly, especially when the event-level quantity depends on aggregates of all 10 rows. Fitting two models and combining them explicitly can therefore help:
  - (a) an event-level model for has-click, using user propensity, context and slate aggregates;
  - (b) a within-slate conditional softmax trained only on clicked events.

  Combine as log p_j = a·log P̂(any) + b·log P̂(j|click) + c. Fit a, b and c on validation to maximise pooled AUC, or with logistic regression on the two log terms. b > 1 sharpens the within-slate share, which matches the "underconfident within slates" diagnostic.
- **What limits the gain.** With an oracle within-slate ranking at about 0.95 and an oracle has-click at about 0.90, both factors matter. The event model at 0.68 AUC is the weaker one, so most of the remaining headroom is in u0 (see Q3).
- **Position-free setting.** Cascade, DBN and UBM add examination and position parameters. With no meaningful order they collapse to "attractiveness × P(event active)", which is the MNL factorisation above. DBN's satisfaction parameter has no analogue when there is at most one click.

### Gaps
- I found no paper that directly compares pooled AUC for pointwise vs MNL-with-outside-option CTR models on slates with at most one click. The claim that it helps through easier estimation is my reasoning, not a reported result.
- SlateQ and Grant & Leslie report policy or regret metrics, not CTR AUC.

## Q2. Context-aware / set-aware rerankers (PRM, DLCM, SetRank, Seq2Slate, Set Transformer, DCIN), what signal they capture, and reported gains

### Takeaway
These models let each item's score depend on the other items in the list, through RNN or self-attention encoders over the candidates' feature vectors. Reported gains are modest offline (about 1–5% relative on MAP or P@5) and larger online when user personalisation vectors are included. Their signal is essentially "this item relative to its competitors", which LightGBM with max-diff, rank and LSE features already approximates. This is consistent with the project's slate transformer roughly matching LightGBM. The extra value in the literature comes from pretrained user embeddings, not from the set encoder.

### Cited Findings
- **PRM** (Pei et al., RecSys 2019, Alibaba):
  - Input per item is the base ranker's feature vector, concatenated with a personalised vector (PV) and a learnable position embedding. The PV is the hidden layer before the sigmoid of a pretrained pointwise click model that uses user history and demographics.
  - A Transformer encoder runs over the list. The output is a softmax over the list, trained with negative log-likelihood of clicks.
  - Yahoo LTR: PRM-BASE MAP 65.60 / P@5 53.29 vs DLCM 64.50 / 52.54.
  - E-commerce data: DLCM MAP 28.19, PRM-BASE 28.85, PRM + pretrained PV 30.15. The PV contributes about +4.5% MAP.
  - Removing the position embedding caused the largest ablation drop (MAP 65.60 → 64.73).
  - Online CTR vs no rerank: DLCM +0.97%, PRM-BASE +1.16%, PRM + PV +2.6%.
  - Source: [PRM arXiv 1904.06813](https://ar5iv.labs.arxiv.org/html/1904.06813)
- **DLCM** (Ai et al., SIGIR 2018): a GRU encodes the feature vectors of the top-ranked documents as a "local ranking context", inspired by pseudo-relevance feedback. It re-ranks with an attention-based listwise loss and can sit on top of any LTR model's features. The paper reports significant gains over LTR baselines — [arXiv 1804.05936](https://arxiv.org/pdf/1804.05936)
- **SetRank** (Pang et al., SIGIR 2020): stacked (induced) multi-head self-attention blocks embed all documents jointly. The model is permutation-invariant, which is the relevant property for position-free slates. It reports significant gains over LTR and neural IR baselines on three benchmarks — [arXiv 1912.05891](https://arxiv.org/abs/1912.05891v2)
- PRM's authors excluded Seq2Slate and GlobalRerank from comparison because their sequential decoders have unacceptable serving latency — [PRM](https://ar5iv.labs.arxiv.org/html/1904.06813)
- **DCIN** (Meituan, 2023) treats the items displayed around a click as context, with position-aware attention plus a fusion module, and is deployed in production — [arXiv 2308.06037](https://arxiv.org/pdf/2308.06037). **UniCon** (2026) defines "context units" as items jointly displayed under the same conditions. It uses intra-context attention for item coupling and inter-context attention across a user's historical display lists — [arXiv 2609.03290](https://arxiv.org/pdf/2609.03290). I saw abstracts only for both.

### Inferences
- The set encoders' main signal is relative attractiveness within the list, which the project's features already encode.
- What the project may not yet use:
  - (i) **Historical slate context.** UniCon and DCIN use what the user saw and skipped in past slates, not only what they clicked. Example features: per-user counts of "shown but not clicked" for this item or category, and the user's past click share vs exposure share.
  - (ii) **A pretrained user propensity embedding as input,** analogous to PRM's PV, which produced the largest reported gain.
- Item-item similarity inside the slate is another possible signal: several near-duplicate candidates split the choice probability, the "red bus / blue bus" problem of MNL's IIA assumption. Cheap features would be the max and mean cosine between candidate j and the other 9, and j's taste score minus that of its nearest neighbour in the slate. I found no source measuring this in CTR, so treat it as an idea.

### Gaps
- None of these papers report pooled ROC AUC. They report MAP, NDCG, P@k or online CTR, all within-list metrics.
- I did not verify SetRank's numeric gains or Seq2Slate's results from full text.

## Q3. Predicting "no-click" events: outside-option utility and user propensity models

### Takeaway
In MNL terms, the probability of no click is governed by the outside-option utility u0. In the literature, u0 is either a constant (SlateQ, Grant & Leslie) or modelled from session and context signals (search-abandonment work). Abandonment studies get their biggest gains from session context and the user's prior abandonment history, not from item features.

### Cited Findings
- SlateQ uses a fixed null-item utility across users in its simulations — [SlateQ](https://ar5iv.labs.arxiv.org/html/1905.12767). Grant & Leslie fix the no-click weights at 1 — [arXiv 2009.03207](https://arxiv.org/pdf/2009.03207)
- Multinomial-logit bandits model K+1 outcomes, including an "outside decision" in which the user selects none of the presented options — [NeurIPS 2021 supplemental (Amani & Thrampoulidis)](https://papers.nips.cc/paper_files/paper/2021/file/16f852a6d01b6065c8ff5cc11caae9c6-Supplemental.pdf)
- Context-aware web search abandonment prediction (SIGIR 2014, MSR): earlier models ignored context, such as earlier abandonments in the same session. A sequential classifier using session context was reported as 22% more accurate than the prior state of the art for classifying abandonment rationale — [MSR](https://www.microsoft.com/en-us/research/publication/context-aware-web-search-abandonment-prediction/)
- Good vs bad abandonment on mobile, using reading time and touch gestures: about 75% accuracy, better than query and session signals alone — [MSR WWW 2016](https://www.microsoft.com/en-us/research/?p=387131). Mouse-cursor RNNs were also tried, on a small sample — [arXiv 2101.09066](https://arxiv.org/pdf/2101.09066)

### Inferences
- **Concrete u0 model.** Build an event-level dataset (one row per event, label = has click) with these features:
  - the user's historical event-click rate, smoothed, e.g. Beta-binomial (clicks + a) / (events + a + b);
  - recency and count of the user's last events, and time since the last click;
  - the streak of consecutive no-click events;
  - time of day and other context;
  - slate aggregates: max, mean, std and LSE of taste scores; max popularity; number of repeat-click candidates.

  Because has-click ≈ σ(LSE(u) − u0), the AUC of the event model is bounded by how well u0 and the slate aggregates are captured. User-level propensity is usually the dominant term.
- **Inject the event model into LightGBM.** Use out-of-fold P̂(any) as a feature, or as an init_score / offset: init_score = logit P̂(any), and let the trees learn the within-slate share. Offsets give trees the multiplicative structure directly.
- Abandonment work suggests some no-click events are "good abandonment" and inherently unpredictable from item features. Expect a ceiling on the event model.

### Gaps
- I found no RecSys paper reporting AUC for "will this impression get any click" with modern CTR features. The 0.68 cannot be benchmarked against the literature.

## Q4. Optimising and calibrating for global (pooled) AUC with grouped predictions

### Takeaway
Pooled AUC is a pair-weighted mix of within-event pairs and cross-event pairs. With 10 rows per event and at most one positive, almost all positive–negative pairs are cross-event. Global AUC is therefore driven mostly by placing each event's positive above other events' negatives, which needs cross-event calibration of P(any) × share. The best documented trick is to combine a calibrated pointwise loss with a within-context listwise term: JRC raised pooled AUC on Taobao from 0.8723 to 0.8765. Direct AUC-surrogate losses (LibAUC) exist but have no evidence on CTR.

### Cited Findings
- **Pair-count decomposition.** Pooled AUC is a weighted average of within-group AUCs and cross-group "xAUC" terms. Each term is weighted by its share of positive–negative pairs, so pooled AUC is not the average of group AUCs — [Pinned AUC arXiv 1903.02088](https://arxiv.org/pdf/1903.02088); [arXiv 2208.01127](https://arxiv.org/pdf/2208.01127); [cluster-level AUC decomposition arXiv 2508.07495](https://arxiv.org/html/2508.07495v1)
- **JRC** (Sheng et al., Alibaba, arXiv 2208.06164; reportedly KDD 2023):
  - The model outputs two logits f[0] and f[1], with p̂ = σ(f[1] − f[0]).
  - Calibration loss: ℓ_calib = −Σ log softmax(f(x))[y].
  - Ranking loss, a softmax over all samples in the same context z (e.g. a session) using the sample's own label: ℓ_rank = −Σ log [exp(f(x)[y]) / Σ_{x_i∈X_z} exp(f(x_i)[y])].
  - Total: ℓ = α·ℓ_calib + (1−α)·ℓ_rank, with (1−α)/α = 0.01 on Avazu and 1.0 on Taobao.
  - Pooled AUC results:

    | Method | Avazu AUC | Taobao AUC |
    |---|---|---|
    | Pointwise BCE | 0.7620 | 0.8723 |
    | RankNet | 0.7639 | 0.8749 |
    | ListNet | 0.7646 | 0.8733 |
    | Combined-Pair | 0.7644 | 0.8740 |
    | JRC | 0.7649 | 0.8765 |

  - JRC LogLoss also improved (Taobao 0.2223 → 0.2189).
  - Industrial GAUC: BCE 0.6642, JRC 0.6705, RankNet 0.6710, but RankNet's LogLoss broke (2.81).
  - Online: CTR +4.4%, RPM +2.4%.
  - Source: [JRC arXiv 2208.06164v2](https://arxiv.org/html/2208.06164v2)
- **RCR** (Bai et al., CIKM 2023, Google): regression-compatible listwise objectives that align a ranking loss with a calibrated sigmoid regression loss. Ranking losses alone are translation-invariant, so adding a constant to the whole list does not change them. RCR reports best or competitive results on regression and ranking metrics, improved Pareto frontiers, and gains for YouTube Search pCTR. It is deployed — [arXiv 2211.01494](https://arxiv.org/pdf/2211.01494); [Google Research](https://research.google/pubs/regression-compatible-listwise-objectives-for-calibrated-ranking-with-binary-relevance/)
- **Scale calibration of deep ranking models** (Yan et al., KDD 2022): calibrated ranking losses that fix translation invariance during training rather than in post-processing. Reports near-optimal ranking and calibration on LTR benchmarks and Google ads data — [Google Research](https://research.google/pubs/scale-calibration-of-deep-ranking-models/)
- **Deep AUC maximization** (Yuan et al., ICCV 2021): a min-max AUC-margin surrogate loss, more robust than the AUC square loss and implemented in LibAUC. Evaluated on medical imaging (first place on CheXpert), not CTR — [ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Yuan_Large-Scale_Robust_Deep_AUC_Maximization_A_New_Surrogate_Loss_and_ICCV_2021_paper.html); [LibAUC](https://pypi.org/project/libauc/1.1.6/)

### Inferences
- **Pair arithmetic (my derivation).** Let E events have a click. Each has 1 positive and 9 negatives. There are N negatives in total, including the 10 rows of each no-click event.
  - Within-event pairs: 9E.
  - Total pairs: E·N.
  - The within-event share is 9/N, which is negligible at scale.

  Pooled AUC is therefore ≈ P(score of a positive in event a > score of a negative in a different event b). This explains the diagnostics. LambdaRank optimises only within-event pairs, which carry almost no weight, so it gave no gain. Perfect within-slate ranking still gets about 0.95 because a sharp share pushes each event's positive above most other events' negatives.
- **Bayes-optimal score.** For pooled AUC it is any monotone transform of the true marginal P(y_j = 1 | x_j, slate, user). Different transforms per event hurt. So:
  - (a) Per-event monotone recalibration, such as within-slate sharpening, must be global and smooth. Fit p' = σ(a·logit p + b·(logit p − LSE_slate logit) + c·logit P̂(any)) by logistic regression on validation.
  - (b) Never normalise to the per-event softmax alone, because that destroys the between-event P(any) signal.
- **JRC-style objective for the project's NN or slate transformer.** BCE plus α-weighted within-event softmax CE using the same logit, with the no-click event contributing an outside-option logit. This is the closest documented match to "pointwise for between-event plus listwise for within-event". It is the one listed method with a pooled-AUC gain over BCE (+0.4 pt on Taobao).
- **For LightGBM:** there is no built-in combined objective, but two options work:
  - (i) a custom objective with gradient = BCE gradient + λ·(softmax_within_event − y) over events with a click. The second term is the MNL gradient, and the outside option can be included by appending a virtual null row with a learned or fixed logit.
  - (ii) Train a LambdaRank or multiclass-softmax model for the share, train BCE for the marginal, and blend in logit space with coefficients fitted for pooled AUC.
- **Pairwise loss on cross-event pairs.** A direct AUC surrogate means sampling positive–negative pairs across events, e.g. LightGBM rank_xendcg/lambdarank with query = random buckets of many events rather than single events. That targets the actually weighted pairs. This is my idea with no CTR evidence. I would expect it to be roughly equivalent to good BCE calibration.

### Gaps
- No source reports pooled-AUC gains specifically from per-group recalibration on single-click slates.
- LibAUC has no published CTR or recommendation benchmark in the sources found.

## Q5. Position-free settings

### Takeaway
When slate order does not matter, cascade, DBN, UBM and DCM examination terms vanish. The appropriate models are permutation-invariant ones: MNL with outside option, SetRank or Set Transformer-style encoders without positional embeddings, and DeepSets-style aggregate features. Signal then comes from attractiveness, competition (including similarity among candidates) and event propensity.

### Cited Findings
- SetRank is explicitly permutation-invariant over document sets of any size, built from induced self-attention blocks — [arXiv 1912.05891](https://arxiv.org/abs/1912.05891v2)
- In PRM the position embedding was the most important ablation component (MAP 65.60 → 64.73 when removed), because the initial list order carries the base ranker's signal. That benefit would not exist in a position-free slate — [PRM](https://ar5iv.labs.arxiv.org/html/1904.06813)
- Grant & Leslie's MNL model treats the list "as a whole" with a single choice among items plus no-click. Its ordering terms are used only for attention or visibility in their setup — [arXiv 2009.03207](https://arxiv.org/pdf/2009.03207)

### Inferences
- With no position, the slate's only effects are through the set: normalisation (LSE, max, rank) and substitution (similarity between candidates). The project covers normalisation. Substitution is the main untested set-level signal, since IIA violation means near-duplicates cannibalise. A nested-logit or similarity-penalised utility would capture it: u_j' = u_j − λ·log Σ_{k in nest(j)} exp(u_k / μ), with nests defined by clustering taste embeddings.
- If the logged slate order is actually random, position should be confirmed as uninformative, e.g. check click rate by displayed index. If it is not random, a position-bias term is a cheap gain.

### Gaps
- I found no sources measuring nested-logit or similarity-aware choice models against MNL in recommendation CTR.
