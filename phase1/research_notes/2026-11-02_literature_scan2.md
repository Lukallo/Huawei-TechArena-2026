# Literature scan, round 2: data-efficient, negative-feedback and ensemble factor models (2 Nov 2026)

None of this has been run on our data. Ranked by expected value × feasibility in 36 h; times are estimates. Round 1 topics (EASE/SLIM/RP3beta/graph filters, CDM, ExpoMF, JRC/RCR, simulators) are excluded. "PW" means paywalled (use TCD access).

1. **Group-centred ridge prior for rare items (RLFM / Macau / BPMF hierarchical prior).** Agarwal & Chen, RLFM, KDD'09 (PW, doi 10.1145/1557019.1557029); Simm et al., Macau, arXiv 1509.04610 (code: SMURFF, arXiv 1904.02514, github ExaScience/smurff).
   - Idea: the item factor prior is N(G·x_i, Σ) rather than N(0, λ⁻¹I), so items with few clicks shrink to their side-info mean, not to the origin.
   - Why different: SVD, WALS and signed ALS all shrink a 5-click item towards 0. That is a popularity-like bias, not a taste-like one. Our x_i is the inferred exposure group (one of about 20).
   - Test (about 1 h): in signed ALS, change the item solve to (A_i+λI)v = b_i + λ·μ_{g(i)}, where μ_g is the mean of the group's items' factors, re-estimated each sweep. Try the same for users with the mean of their group mix. Check within-event AUC on items with fewer than 10 clicks, then add it as a GBDT column and blend leg.
2. **Frequency-scaled regularisation and iALS tuning.** Rendle, Krichene, Zhang, Koren, "Revisiting the Performance of iALS", RecSys'22, arXiv 2110.14037; iALS++, arXiv 2110.14044.
   - Idea: λ_u = λ(|I_u| + α₀|I|)^ν, and the same for items with ν ≈ 1. Also init σ*/√d with σ*≈0.1, and α₀ (unobserved weight) tuned jointly with λ on a log grid.
   - Why different: our ALS runs use a flat λ. ν changes how strongly 5-click items are shrunk relative to 50-click items, which changes the within-slate order for rare items.
   - Test (about 30 min): sweep ν ∈ {0, 0.5, 1} × λ* on WALS and signed ALS. Keep the best ν, and also keep the ν=0 and ν=1 variants as separate decorrelated legs.
3. **Posterior variance as a feature (BPMF / Laplace).** Salakhutdinov & Mnih, BPMF, ICML'08 (open: cs.toronto.edu/~rsalakhu/papers/bpmf.pdf); Lim & Teh, VBMF, KDD Cup'07.
   - Idea: ALS already gives Σ_i = (A_i+λI)⁻¹ for free, so s_ui = uᵀΣ_i u + vᵀΣ_u v is the score's posterior variance.
   - Why different: GBDT gets the mean only; mean/√var (z-score) and the variance let it down-weight noisy rare-item taste scores. Data-limited ranking is exactly this regime.
   - Test (about 1 h): add var and z-score for WALS and signed ALS as GBDT columns. Optional: 20-sample Gibbs BPMF via SMURFF, then average the predictive mean.
4. **Personalised low-rank MNL on slates (choice-based MF).** Kallus & Udell, "Revealed Preference at Scale", EC'16, arXiv 1509.05113. See also SHOPPER (Ruiz, Athey, Blei, arXiv 1711.03560) and the conditional-logit choice framing in SlateQ (arXiv 1905.12767).
   - Idea: P(click j | slate S) = e^{u·v_j} / (e^{b_u} + Σ_{k∈S} e^{u·v_k}), fit by nuclear-norm or factored GD. They show recovery from far fewer observations than user-item pairs.
   - Why different: the loss is listwise within the shown slate with an outside option. Skips are relative to the clicked item, so it does not penalise items that were merely shown alongside a better item. Unlike WALS and signed ALS, it is invariant to exposure frequency.
   - Test (about 2 h, PyTorch, d=8-32, init from SVD): within-event Spearman vs the pool. Skip it if our "structural MNL" is already user-factorised; it is new only if that MNL has no free per-user vectors.
5. **BPR or pairwise eALS with impression-sampled negatives.** Ding et al., "Improving Implicit Recommender Systems with View Data", IJCAI'18 (open: ijcai.org/proceedings/2018/464; code github dingjingtao/View_enhanced_ALS); Loni et al., multi-channel BPR, RecSys'16 (PW).
   - Idea: an ordering clicked > shown-skipped > never-shown, with separate margins.
   - Why different: it is a pairwise loss, whereas WALS and signed ALS are pointwise, and published ensembles show loss type is the strongest decorrelator (see 8). The never-shown tier adds information signed ALS ignores.
   - Test (about 1.5 h): BPR with 70% same-slate negatives and 30% random negatives, d=16, then the Spearman check.
6. **Logistic MF on observed cells.** Johnson, "Logistic MF for implicit feedback", NIPS'14 workshop (open: web.stanford.edu/~rezab/nips2014workshop/submits/logmat.pdf; in `implicit` as LogisticMatrixFactorization). Wang et al., "Learning from Negative User Feedback", RecSys'23, arXiv 2308.12256 (adds a −log(1−p) term on disliked items).
   - Idea: a Bernoulli likelihood on clicks and skips only. It is signed ALS with a log-loss instead of a squared loss.
   - Why different: saturation means confident pairs stop dominating the loss.
   - Test (about 45 min, adapt the signed-ALS code with IRLS or Adagrad): we expect Spearman around 0.9 vs signed ALS, so keep it only if blending gains ≥ +0.0001.
7. **Hierarchical Poisson factorisation.** Gopalan, Hofman, Blei, UAI'15, arXiv 1311.1704 (code: pip `hpfrec`, github premgopalan/hgaprec).
   - Idea: gamma priors with user activity and item popularity hyper-priors. Rare items shrink multiplicatively, and the sparse non-negative factors resemble group mixtures, which matches the generator.
   - Test (about 1 h with hpfrec on the clicks matrix, k=20 to match the groups): check the factors against the exposure groups, then run the Spearman check.
8. **What makes MF ensembles decorrelate.**
   - Sources: Jahrer, Töscher, Legenstein, "Combining predictions for accurate recommender systems", KDD'10 (PW); BellKor/BigChaos Netflix reports (open); Rendle et al., "NCF vs MF revisited", arXiv 2005.09683; Lee et al., LLORMA, JMLR'16 (open); snapshot ensembles, Huang et al., arXiv 1704.00109.
   - Consensus: loss and likelihood (pointwise vs pairwise vs listwise, Gaussian vs Poisson vs logistic) and the treatment of negatives decorrelate most. Rank and regularisation strength come next; mixed rank is the idea of Ginart et al., arXiv 1909.11810. Seeds and inits add almost nothing for ALS, because it is near-convex per block, and only a little for SGD.
   - Gains: in the Netflix blends, stacking dozens of MF variants was worth about 1-3% RMSE over the best single model. Most of that came from the first 5-10 diverse models.
   - Test: prioritise 4, 5 and 7 (new losses) over more seeds or ranks. Stack with a GBDT on factor scores plus a log item-count column, since blend weights should depend on count.
9. **Pooling across daily refits (static taste).** Xiong et al., BPTF, SDM'10 (open: cs.cmu.edu/~lxiong/bptf/bptf.html; code there).
   - BPTF's Markov prior on time factors reduces to pooling when taste is static, so the cheap equivalent is a temporal snapshot ensemble.
   - Test (about 1 h): refit signed ALS and WALS at the day-6, day-7 and day-8 cutoffs. Either average the scores, or Procrustes-align V to the final fit and average the factors, as in temporal word embeddings (arXiv 1605.09096). This is low EV: the latest fit already sees all the data, and the gain is only variance reduction from early stopping and noise.

Skip or low: Mult-VAE (arXiv 1802.05814) and DropoutNet (NeurIPS'17, github layer6ai-labs/DropoutNet). Both need co-click density or content features that we lack, the same failure as EASE. Item2vec on co-impressions (arXiv 1603.04259) only recovers the exposure groups, which we already have.
Recommended order: 1 and 2 (same code, about 1.5 h), then 3, then one new loss (4 or 5), then 7. Treat 6 and 9 as fillers.
