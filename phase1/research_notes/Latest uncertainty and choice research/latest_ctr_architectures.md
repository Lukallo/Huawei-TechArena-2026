# Latest CTR / Recommendation Architectures (2024–2026) and Transfer to a Small Synthetic MNL Dataset

Context: synthetic data (~54k users, 50k items, 690k slates of 10 candidates, at most one click, history = last 20 clicks). The generator looks like a multinomial logit over unit vectors on an 8-dim sphere, plus a repeat bonus and a no-click option. Current stack: engineered taste features (SVD and softmax-tuned item vectors on S^7, Bayesian posterior-predictive), LightGBM, and a slate transformer. Validation AUC is ~0.831, and gains now arrive in +0.0003 steps. CPU only.

Provenance labels used below. **[paper]** means the authors' own report. **[benchmark]** means an independent or third-party benchmark. **[secondary]** means a blog or aggregator.

## Q1. Recent architectures: key idea and reported gains

### Takeaway
The 2024–2026 headline architectures fall into two groups. The first is industrial scale-up work (HSTU, Wukong, RankMixer/TokenMixer-Large, OneTrans, OneRec), whose gains come from huge data, compute and parameter scaling on GPUs. The second is incremental feature-interaction work (DCNv3, GDCN, FinalMLP), which reports about +0.1–0.2% AUC over DCNv2 and FinalMLP on Criteo/Avazu. Nearly every number below is self-reported. None of these papers is about a setting where the generator is a low-dimensional latent-factor choice model.

### Cited Findings
- **HSTU / Generative Recommenders (Meta, ICML 2024).**
  - Key idea: recast ranking and retrieval as sequential transduction over the user's action stream. HSTU is a modified attention block built for high-cardinality, non-stationary streaming data.
  - Reported gains [paper]: up to +65.8% NDCG over baselines on synthetic and public datasets. It runs 5.3x–15.2x faster than FlashAttention2 Transformers at sequence length 8192. A 1.5T-parameter model gave +12.4% in online A/B tests, and quality follows a power law in training compute across three orders of magnitude.
  - Sources: [arXiv 2402.17152](https://arxiv.org/html/2402.17152v1), [PMLR](https://proceedings.mlr.press/v235/zhai24a.html).
- **Wukong (Meta, ICML 2024).**
  - Key idea: a network built only from stacked factorization-machine blocks, each a FM Block plus a Linear Compression Block. It is motivated by binary exponentiation, so the interaction order grows with depth and width, and it comes with a scaling strategy.
  - Reported gains [paper]: consistent wins over SOTA on six public datasets, and it keeps scaling behaviour on internal data.
  - Sources: [arXiv 2403.02545](https://arxiv.org/pdf/2403.02545), [PMLR](https://proceedings.mlr.press/v235/zhang24ao.html).
- **DCNv3 / SDCNv3 (Huawei Noah's Ark and others, arXiv 2407.13349, 2024).**
  - Key idea: a Deep Cross Network whose interaction order doubles at each layer (exponential growth), alongside a shallow linear-order cross network. There is no DNN.
  - Self-Mask, c ⊙ max(0, LayerNorm(c)), halves the parameter count, and LayerNorm is described as acting as a regulariser.
  - Tri-BCE adds a BCE loss for each sub-network, weighted by max(0, L_sub − L).
  - Table 4 [paper], AUC%:

    | Model | Criteo | Avazu | ML-1M | KDD12 | KKBox |
    |---|---|---|---|---|---|
    | DCNv2 | 81.45 | 79.22 | 90.56 | 80.59 | 85.31 |
    | FinalMLP | 81.45 | 79.35 | 90.52 | 80.78 | 85.10 |
    | DCNv3 | 81.55 | 79.65 | 90.59 | 80.90 | 85.40 |
    | SDCNv3 | 81.62 | 79.70 | 90.74 | 80.98 | 85.57 |

  - The paper claims an average +0.22% AUC over the strongest baseline. Setup: embedding dim 16, Adam lr 1e-3, early stopping with patience 2, and baselines taken from FuxiCTR configs.
  - Source: [arXiv 2407.13349](https://arxiv.org/html/2407.13349v1).
- **GDCN (CIKM 2023).**
  - Key idea: a gated cross network, where an information gate at each order filters interactions, plus Field-level Dimension Optimization, which learns a per-field embedding size from field importance.
  - Reported results: Criteo AUC 0.8161 and logloss 0.4360, from a leaderboard listing. A blog called it the "Criteo champion" at +0.09% over the next model [secondary].
  - Sources: [arXiv 2311.04635](https://arxiv.org/pdf/2311.04635), [mlfrontiers blog](https://mlfrontiers.substack.com/p/the-rise-of-deep-and-cross-networks).
- **FinalMLP (AAAI 2023, Huawei).**
  - Key idea: two plain-MLP streams, each fed different inputs by a feature-selection gate, fused with group-wise bilinear interaction.
  - Reported gains [paper]: +0.12 AUC points over DCNv2 on Avazu, and it ranked #1 on the PapersWithCode and BARS Criteo leaderboards at the time.
  - Sources: [arXiv 2304.00902](https://arxiv.org/pdf/2304.00902), [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25577).
- **RankMixer (ByteDance, 2025) and TokenMixer-Large (2026).**
  - Key idea: replace hand-crafted cross modules with parameter-free multi-head token mixing plus per-token FFNs. This is aimed at GPU efficiency: MFU went from 4.5% to 45%.
  - Reported gains [paper]: a 1B-parameter sparse-MoE version on Douyin gave +0.2% active days and +0.5% app duration. TokenMixer-Large scales to 7B parameters online and 15B offline.
  - Sources: [arXiv 2507.15551](https://arxiv.org/html/2507.15551v2), [arXiv 2602.06563](https://arxiv.org/html/2602.06563v2).
- **OneTrans (ByteDance and NTU, arXiv 2510.26104, 2025).**
  - Key idea: one Transformer handles both feature interaction and behaviour-sequence modelling. A unified tokenizer turns sequential and non-sequential features into tokens. Sequential tokens share parameters, while non-sequential tokens get token-specific ones. It uses causal attention and cross-request KV caching.
  - Reported gains [paper]: +5.68% per-user GMV online. A follow-up, OneTrans-V2 (Sept 2026), unifies retrieve, pre-rank and rank with sparse MoE.
  - Sources: [arXiv 2510.26104](https://arxiv.org/html/2510.26104v3), [alphaxiv 2609.28589](https://www.alphaxiv.org/abs/2609.28589).
- **OneRec (Kuaishou, 2025).**
  - Key idea: a single generative model replaces the retrieve-then-rank cascade, with reward-model selection on top.
  - Reported results [paper]: the pure generative model roughly matched the existing multi-stage system. Reward-model selection added +0.54% and +1.24% stay time on two feeds. It serves about 25% of QPS on the short-video feeds. In local life services it reports +21.01% GMV. Operating cost is 10.6% of the traditional pipeline.
  - Source: [OneRec Technical Report, arXiv 2506.13695](https://arxiv.org/pdf/2506.13695).
- **Mamba-based sequential recommenders.**
  - Mamba4Rec claims to beat RNN and attention baselines in both quality and efficiency [paper] ([arXiv 2403.03900](https://arxiv.org/abs/2403.03900)).
  - SIGMA (bidirectional Mamba plus gating) [paper] reports Yelp HR@10 of 0.0629 against 0.0579 for the best baseline. However, it is below FEARec on Sports HR@10 (0.0735 vs 0.0746), so it does not win on every metric ([arXiv 2408.11451](https://arxiv.org/html/2408.11451v2)).
  - The hybrid MLSA4Rec beats Mamba4Rec on ML-1M HR (0.3263 vs 0.3121) but loses on Amazon-Beauty (0.0768 vs 0.0812) ([arXiv 2407.13135](https://arxiv.org/pdf/2407.13135)).
- **Embedding collapse (Tencent and Tsinghua, ICML 2024).**
  - Finding: when recommenders are scaled up, embeddings collapse into a low-dimensional subspace, and feature-interaction modules make this worse.
  - Fix: multi-embedding, meaning several embedding sets, each with its own interaction layers, rather than larger dimensions.
  - Sources: [arXiv 2310.04400](https://arxiv.org/html/2310.04400v2), [code](https://github.com/thuml/Multi-Embedding).
- **Listwise and slate reranking (2025–2026).**
  - RIA (Meituan) combines pointwise and listwise evaluation, with a listwise module that models dependencies between items in a list. It reports gains in AUC and LogLoss and +1.69% CTR online [paper] ([arXiv 2511.21394](https://arxiv.org/pdf/2511.21394v1.pdf)).
  - UniRank (May 2026) uses bidirectional attention over the whole candidate pool ([arXiv 2605.10527](https://arxiv.org/pdf/2605.10527)).
  - Earlier foundations are Context-Aware LTR with Self-Attention ([arXiv 2005.10084](https://arxiv.org/pdf/2005.10084)) and Slate-Aware Ranking ([arXiv 2302.12427](https://www.arxiv.org/pdf/2302.12427)).

### Inferences
- The industrial generative and scaling models (HSTU, Wukong, RankMixer, OneTrans, OneRec) get their gains from billions of events, long sequences (thousands of actions), many heterogeneous features, and GPU scale. Our data has none of these: 20-length histories, essentially two ID fields, and 6.9M rows. Their core architectural ideas are already present in our slate transformer (attention over a token sequence, mixing tokens with shared parameters).
- The feature-interaction line (DCNv3, GDCN, FinalMLP, Wukong) learns high-order crosses among many sparse fields. Under an MNL over 8-d unit vectors, the true signal is essentially a second-order interaction, the dot product <u, v_i>, plus a repeat term. Our explicit taste features already hand this to LightGBM. High-order crossing is therefore unlikely to add signal. At most it would model residual non-linearity in the feature-to-logit mapping, which GBDT already handles.
- Embedding collapse is the most relevant 2024 finding for our learned vectors, but in reverse: our true latent dimension is 8, so we want a deliberate low-rank structure. The useful lesson is to check the singular-value spectrum of learned embeddings (if it is flat beyond 8, the extra dimensions are fitting noise) and to prefer an ensemble of several independently trained embedding sets ("multi-embedding") over one wider set.

### Gaps
- TIN (Temporal Interest Network), HLLM (ByteDance hierarchical LLM recommender), xLSTM-based recommenders and SASRec/BERT4Rec "2024 updates": my searches did not return primary sources with numbers, so I report no figures for them.
- I could not verify DCNv3 or FinalMLP numbers against independent FuxiCTR/BARS leaderboard runs. The DCNv3 table above is self-reported, though its baselines reuse FuxiCTR configs.

## Q2. Do newer architectures beat well-tuned baselines? What matters on small data?

### Takeaway
The independent benchmarks agree: once baselines are tuned, architecture differences shrink to roughly 0.1–0.3% AUC. Bench-CTR (Dec 2025) reports that progress largely stalled after 2015–2016. For sequential models, loss choice and setup matter more than the architecture: SASRec trained with full softmax cross-entropy matches or beats BERT4Rec.

### Cited Findings
- **BARS / Open Benchmarking for CTR [benchmark].** It re-ran 24 models in more than 7,000 experiments. With enough hyperparameter tuning, many deep models differ less than reported, and "making real progress on the modeling of CTR prediction is indeed a very challenging research task." Sources: [arXiv 2009.05794](https://arxiv.org/html/2009.05794v6), [BARS 2205.09626](https://arxiv.org/pdf/2205.09626), [FuxiCTR](https://github.com/reczoo/FuxiCTR).
- **Bench-CTR (arXiv 2512.01179, Dec 2025) [benchmark].** It covers three public datasets and two synthetic ones, and models from classical statistical methods to LLM-based ones.
  - High-order models generally beat low-order ones, but the size of the advantage varies by metric and dataset.
  - Performance improved sharply from 2015 to 2016 and then progress slowed.
  - LLM-based models reached comparable (not superior) performance using about 2% of the training data.
  - Only the abstract was accessible, so I have no tables. Source: [arXiv 2512.01179](https://arxiv.org/abs/2512.01179v1).
- **Klenitskiy and Vasilev (RecSys 2023).** BERT4Rec's apparent edge over SASRec comes from its full-softmax cross-entropy loss. When both use the same loss, SASRec is better and faster. With sampled softmax, many more than one negative is needed. They recommend SASRec with CE as the baseline. Source: [arXiv 2309.07602](https://arxiv.org/pdf/2309.07602).
- **gSASRec (RecSys 2023, IJCAI 2024 extended abstract).** Negative sampling with BCE makes models overconfident. gBCE with more negatives gives +9.47% NDCG over BERT4Rec on ML-1M with −73% training time, and cuts ECE from 0.966 to 0.01. Source: [arXiv 2308.07192](https://arxiv.org/pdf/2308.07192).
- **Betello et al. (IEEE Access 2025) [benchmark/reproducibility].** With standardised pipelines, SASRec does not consistently beat GRU4Rec, and it pulls clearly ahead only when the parameter count is large. Source: [DOAJ](https://doaj.org/article/120c917bf79e4371be54a588c4b514cf).
- **D'Ercoli et al. (2025).** In a fair reimplementation, BSARec beats SASRec but by less than originally reported. Source: [arXiv 2506.14692](https://arxiv.org/html/2506.14692v1).

### Inferences
- On small, clean data the levers ranked by evidence are: (1) the loss and its match to the generating process (softmax/listwise CE vs BCE), (2) tuning and regularisation, (3) ensembling, and only then (4) architecture.
- For our data the generator is a softmax over 10 candidates plus a no-click option. A model trained with an 11-way softmax CE per slate, with a learned "no-click" logit, is the exact likelihood. This is the analogue of the "SASRec with CE" lesson. If any of our neural components is still trained with per-impression BCE, switching to slate-softmax CE is the highest-expected-value change.
- Bench-CTR's use of synthetic datasets suggests some newer models do not separate from classical ones when the generator is simple. I could not confirm this from the tables.

### Gaps
- No 2024–2026 benchmark I found reports results on a dataset with a known low-rank MNL generator, so how architectures rank in exactly our regime is unknown.
- I did not find an independent replication of HSTU against a tuned SASRec-CE.

## Q3. Which ideas could add signal beyond explicit structural features under a latent-factor MNL generator?

### Takeaway
If the generator really is MNL(<u, v_i> + repeat bonus, no-click), the Bayes-optimal scorer needs only (a) an accurate posterior over u given 20 clicks and the non-clicked candidates, (b) accurate v_i, and (c) the repeat and no-click terms. Architectures help only insofar as they estimate these better. The ideas most likely to give the remaining +0.0003-scale gains are end-to-end MNL likelihood training with tied, regularised low-dimensional embeddings, using the non-clicked candidates as negative evidence, and ensembling. New attention blocks are less likely to help.

### Cited Findings
- Target attention and token-unification models (HSTU, OneTrans) attend from the candidate to the history in one Transformer. This is the general form of "how similar is this candidate to what the user clicked" [paper] ([HSTU](https://arxiv.org/html/2402.17152v1), [OneTrans](https://arxiv.org/html/2510.26104v3)).
- Listwise and slate models (RIA, UniRank, Context-Aware LTR) model dependencies between items in the candidate set and report AUC/LogLoss gains in production [paper] ([RIA](https://arxiv.org/pdf/2511.21394v1.pdf), [UniRank](https://arxiv.org/pdf/2605.10527), [Pobrotyn et al.](https://arxiv.org/pdf/2005.10084)).
- Matching the loss to the generator, via full-softmax CE, beat architecture changes in sequential recommendation [paper] ([Klenitskiy & Vasilev](https://arxiv.org/pdf/2309.07602)).
- Multiple independent embedding sets reduce collapse and improve scaling [paper] ([Guo et al. ICML 2024](https://arxiv.org/html/2310.04400v2)).

### Inferences (applied to our generator; reasoning, not cited results)
1. **Cross-candidate attention: mostly redundant, with one exception.** Under exact MNL, each candidate's logit does not depend on the other candidates (independence of irrelevant alternatives). The only slate-level effect is the shared softmax normaliser plus the no-click option. That matters for global AUC, because a candidate's click probability depends on how strong its competitors are. A slate-softmax output, or explicit features such as the logsumexp of competitor scores and the rank within the slate, captures this. We already have a slate transformer, so marginal gain is likely small unless the generator departs from IIA (e.g. position effects or similarity penalties). That is worth testing cheaply: does adding "max cosine to other candidates" help LightGBM?
2. **Target attention over the 20-click history: can help if the user vector is not a single point.** If users actually have multimodal taste (a mixture of directions on S^7), target attention, i.e. softmax-weighted similarity of the candidate to each history item, beats any single posterior mean. Cheap check: compare a feature of max or log-sum-exp similarity to history items against cosine to the mean taste vector. If the max/LSE version adds lift, there is mixture structure.
3. **End-to-end embedding learning with the exact likelihood.** Train item embeddings v_i (constrained to S^7 by L2-normalisation) and per-user u, or u amortised from history by a small encoder, by maximising the 11-way MNL likelihood. Include a learned temperature (the norm of u), a no-click intercept (possibly per-user), and a repeat-bonus term. This is our "softmax-fine-tuned item vectors" stage. Remaining gains could come from (a) training u jointly with v instead of a fixed SVD posterior, (b) amortised u with dropout over the history, (c) using non-clicked slates as negative evidence about u, which classic CF on clicks ignores, and (d) per-item popularity bias terms.
4. **Feature-interaction nets (DCNv3/GDCN/FinalMLP/Wukong): low expected value.** The signal is a single dot product, which our explicit cosine features already provide.
5. **Generative/sequential pretraining (HSTU, SASRec-CE next-click): small chance of value.** A next-click model can learn order effects, recency and repeats if the generator has any time dynamics. A 2-layer SASRec-CE over 20 clicks, d=8–32, is CPU-feasible and its output logit could serve as a stacking feature. If the generator is static, it should collapse to the same information as the posterior mean.
6. **LLM-enhanced CTR: no expected value.** Items have no text or semantics. Bench-CTR's LLM advantage is data efficiency from world knowledge ([arXiv 2512.01179](https://arxiv.org/abs/2512.01179v1)), and no such knowledge exists for synthetic items.

### Gaps
- None of the cited papers test on a known MNL generator, so items 1–5 are my reasoning, not evidence.
- Whether our generator violates IIA (position, diversity or similarity effects) is an empirical question about our data.

## Q4. Practical training tricks from recent papers, and CPU implementation

### Takeaway
The most transferable tricks are about training discipline, not architecture:
- one-epoch or early-stopped training, or MEDA embedding re-initialisation, against the multi-epoch overfitting that concentrates in embeddings;
- softmax CE or many negatives instead of single-negative BCE;
- LayerNorm or masking as a regulariser in cross/interaction layers;
- auxiliary per-branch losses (Tri-BCE);
- multiple embedding sets, and ensembling.

### Cited Findings
- **Multi-epoch overfitting.** In CTR models, quality drops sharply at the start of the second epoch, and one-epoch training is often best. The overfitting comes mainly from embeddings interacting with the training data, not from the MLP. MEDA re-initialises the embedding layer at each epoch while the MLP keeps training, and reports significant gains over one-epoch training on public datasets and at Kuaishou [paper]. Sources: [arXiv 2305.19531](https://arxiv.org/pdf/2305.19531), [arXiv 2407.01607](https://arxiv.org/html/2407.01607v1).
- **DCNv3 training recipe [paper].** Embedding dim 16, Adam lr 1e-3, batch 4096–10000, early stopping with patience 2. Self-Mask/LayerNorm acts as a regulariser. Tri-BCE adds auxiliary losses on sub-networks. Source: [arXiv 2407.13349](https://arxiv.org/html/2407.13349v1).
- **Loss and negatives.** Use full-softmax CE, or sampled softmax with many negatives. gBCE fixes overconfidence and cuts ECE from 0.966 to 0.01 [paper]. Sources: [arXiv 2309.07602](https://arxiv.org/pdf/2309.07602), [arXiv 2308.07192](https://arxiv.org/pdf/2308.07192).
- **Multi-embedding against collapse [paper].** Source: [arXiv 2310.04400](https://arxiv.org/html/2310.04400v2).
- **Tuning dominates architecture [benchmark].** Source: [BARS](https://arxiv.org/html/2009.05794v6).

### Inferences: concrete CPU plan (14 cores, PyTorch), in priority order
1. **Exact-likelihood MNL net (highest priority).**
   - Data: per slate, a tensor of 10 candidate IDs, the user's 20-click history, and a label in 0..10 (10 = no-click).
   - Score: s_i = τ · <f(history, user), v_i> + b_i + β · repeat_i + side-features MLP(x_i); s_noclick = c_user or a global constant. Train with cross-entropy over the 11 logits.
   - Constraints: v_i = normalize(E_i) with d=8. Maybe try d in {8, 12, 16} with weight decay to check whether an over-parameterised model recovers the 8-d structure better.
   - Encoder f: mean pooling or target attention over history embeddings, plus a user ID embedding with strong L2.
   - Size: 690k slates × 11 logits is tiny. One epoch with batch 1024 takes seconds to minutes on CPU (torch.set_num_threads(14)).
   - Use MEDA-style tricks: train ≤1–3 epochs with early stopping on validation log-likelihood, and try re-initialising the user/item embeddings per epoch.
   - Export the logits and softmax probabilities as LightGBM features.
2. **Multiple embedding sets / seed ensemble.** Train 3–5 such nets with different seeds or dimensions, then average logits or feed all to LightGBM. This follows the multi-embedding finding and the standard benchmark lesson that ensembling beats architecture swaps.
3. **IIA and attention diagnostics as LightGBM features (cheap).**
   - Max and log-sum-exp similarity of the candidate to history items, versus cosine to the mean.
   - Logsumexp of competitor scores in the slate.
   - Max cosine to other candidates.
   - These test target attention and cross-candidate effects without new architectures.
4. **SASRec-CE next-click model (optional).** 2 layers, d=32, history length 20, trained with full softmax over 50k items (feasible on CPU: 50k × 32 output) or sampled softmax with ≥100 negatives. Use its candidate logit as a stacking feature. Worth it only if diagnostics show order or recency effects.
5. **Skip:** HSTU/OneTrans/OneRec/RankMixer/Wukong at scale, DCNv3/GDCN/FinalMLP-style crossing nets, Mamba/xLSTM, and LLM-based CTR. The evidence suggests their gains need scale, rich heterogeneous features, long sequences or semantic content, none of which our data has. Benchmarks show their margins over tuned baselines are ~0.1–0.3% AUC even where they apply.

### Gaps
- I found no paper that quantifies MEDA or one-epoch effects on small datasets with few ID fields. The phenomenon is reported for high-dimensional sparse industrial features, so its size here is unknown and must be tested.
- I found no published CPU-training benchmarks for these models.
