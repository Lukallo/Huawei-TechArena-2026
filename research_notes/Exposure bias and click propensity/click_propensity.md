# Event-level "has-click" (abandonment) modelling with heterogeneous per-user click propensity

Context (from assignment, not sourced): synthetic data, 10 candidates per event, at most one click, 37% no-click events. A 3-parameter MNL (temperature, repeat, constant no-click utility) gives has-click AUC 0.60; LightGBM with per-user historical click rates gives 0.68; an oracle has-click indicator would raise global AUC from 0.83 to about 0.90. Median about 8 events per user in train, plus a 2-week warm-up with click timestamps but no impressions. About 54k users, CPU only.

Note on sourcing: several key pages (Train ch. 11 PDF, Train 1999 working paper, the SIGIR 2014 abstract page) could not be read as text (compressed PDF / 504). Formulas below that I could not tie to a fetched source are marked as **Inferences** (standard derivations). Do not cite them as published results.

## Q1. Mixed / random-coefficient / hierarchical models for a per-user outside-option utility, estimable from few events

### Takeaway
The right structure is a nested-logit "incidence x choice" model: P(any click) = sigmoid(a_u + b * LSE_e + c * repeat_e), where LSE_e = log sum_j exp(s_ej / T) is the slate's inclusive value and a_u is a random per-user intercept for the outside option. Estimate a_u by empirical-Bayes shrinkage: beta-binomial for the raw rate, or (better) a Gamma-Poisson "observed / expected" ratio against a global model. This is cheap for 54k users and needs no MCMC.

### Cited Findings
- **Incidence plus choice with an inclusive value.** In the marketing purchase-incidence / brand-choice literature, brand choice is a logit over brand utilities, and category purchase is a second logit driven by the log of summed exponentials (the inclusive value). Kannan and Wright (1991) and Bucklin and Gupta (1992) use this setup. — [arXiv 1205.6439](https://arxiv.org/pdf/1205.6439)
- The inclusive value is interpreted as the expected maximum utility across alternatives, i.e. the attractiveness of the "category". — [Fok & Paap 2003, Erasmus](https://repub.eur.nl/pub/1715/feweco20030508153103.pdf)
- **Caveat on the inclusive value.** On scanner data, Fok & Paap found the inclusive-value approach did worse in and out of sample than alternatives. Its single parameter ties all alternatives' effects to incidence, and the alternatives won once unobserved heterogeneity was allowed. — [Fok & Paap 2003](https://repub.eur.nl/pub/1715)
- **Two-state alternative.** Bucklin & Lattin (1991) split planned from opportunistic purchases (a mixture of two incidence regimes). It fit significantly better than a one-state nested logit. — [IDEAS](https://ideas.repec.org/a/inm/ormksc/v10y1991i1p24-39.html)
- **Mixed logit.** The choice probability is the logit probability integrated over a coefficient density: P_ni = ∫ L_ni(β) f(β|θ) dβ. It is simulated by averaging L_ni over R draws of β. McFadden & Train (2000) show mixed logit can approximate any random-utility model arbitrarily well. — [Train, Discrete Choice Methods with Simulation](https://eml.berkeley.edu/books/choice2.html); [McFadden & Train 2000](https://eml.berkeley.edu/wp/mcfadden1198/mcfadden1198.pdf)
- **Individual-level parameters (Revelt & Train).** First estimate the population distribution g(β|θ) by maximum simulated likelihood on pooled data. Then derive each customer's distribution conditional on their own choices and the population estimate. The authors call this similar in spirit to hierarchical Bayes. — [Train 1999 "Customer-specific taste parameters and mixed logit"](https://eml.berkeley.edu/wp/train0999.pdf); [Train book ch. 11](https://eml.berkeley.edu/books/choice2nd/Ch11_p259-281.pdf); [Revelt & Train](https://eml.berkeley.edu/~train/papers/revelttrain.pdf)
- **Ratios from individual-level parameters.** Computing willingness-to-pay from ratios of individual-level (conditional) parameters, rather than from unconditional population draws, reduces extreme values. — [search summary of Train/Revelt line](https://eml.berkeley.edu/wp/train0999.pdf)
- **Hierarchical Bayes shrinkage.** How much one unit is shrunk depends on the dispersion of betas across units and on how much information that unit has. — [Rossi, useR! 2006 slides](https://user2006.r-project.org/Slides/Rossi.pdf)
- HB "can do a creditable job" of individual estimates even with more parameters than observations per individual (Lenk et al. 1996; Allenby et al. 1998). With sparse data, the priors strongly affect the posteriors. — [Sawtooth HB technical paper](https://events.sawtoothsoftware.com/resources/technical-papers/hierarchical-bayes-estimation)
- bayesm::rhierBinLogit implements an MCMC hierarchical binary logit with normal heterogeneity, which could serve as an off-the-shelf check. — [bayesm docs](https://search.r-project.org/CRAN/refmans/bayesm/html/rhierBinLogit.html)
- **Beta-binomial empirical Bayes (eBay case study).**
  - Model: p_i ~ Beta(α, β) and k_i ~ Bin(n_i, p_i).
  - Posterior mean: (k_i + α)/(n_i + α + β).
  - Fit α and β by maximising Σ_i log B(α + k_i, β + n_i − k_i) − N log B(α, β) numerically.
  - Do not fit the Beta density to a histogram of raw k/n.
  - The case study reports no accuracy numbers. — [eBay Tech, "A Case Study in Empirical Bayes"](https://innovation.ebayinc.com/tech/engineering/a-case-study-in-empirical-bayes)
- An ads paper uses a fixed prior strength (α + β = 1000) with the pooled CTR as prior mean, as a practical, non-fitted choice. — [arXiv 2509.09758](https://arxiv.org/pdf/2509.09758)

### Inferences
These are standard derivations. They are not taken from fetched pages.

**1. Recommended event-level model (random-intercept nested logit).**
- Model: P(click_e) = σ(a_u + b · LSE_e + c · rep_e + d · x_e), with a_u ~ N(μ, τ²).
- In a pure MNL with outside utility v0, P(click) = 1 − 1/(1 + exp(LSE_e − v0)). So b = 1 if the slate scores are on the utility scale. Leaving b free absorbs a mis-scaled temperature.
- Your 3-parameter MNL is exactly this model with τ = 0. Moving AUC from 0.60 towards 0.68 or higher needs the a_u term.

**2. Cheapest EB estimator for a_u: Gamma-Poisson "observed / expected" (O/E) shrinkage.**
- Fit the global model (MNL or the incidence logit with no user term) and compute E_u = Σ_e p̂_e, the expected clicks for user u. Let O_u be the observed clicks.
- Assume O_u ~ Poisson(θ_u E_u) with θ_u ~ Gamma(k, k), mean 1. Then the posterior mean is θ̂_u = (O_u + k)/(E_u + k).
- Fit k by maximising the negative-binomial marginal likelihood Σ_u [log Γ(O_u + k) − log Γ(k) + k log k − (O_u + k) log(E_u + k) + O_u log E_u] by 1-D search.
- Use it as an offset: logit p_e* = logit p̂_e + log θ̂_u. For p near 0.6 you can instead use the exact binary version: one Newton step on a_u with a N(0, τ²) prior (next item).
- This controls for slate quality. The raw per-user click rate does not: it confounds user propensity with the quality of the slates that user happened to receive.

**3. Exact Bernoulli random intercept (Laplace / one Newton step).**
- For user u with events e: a_u = Σ_e (y_e − p_e) / (Σ_e p_e(1 − p_e) + 1/τ²), with p_e evaluated at a_u = 0.
- Estimate τ² by maximising the Laplace-approximated marginal likelihood, or by method of moments: Var(O_u − E_u) − Σ_e p_e(1 − p_e) ≈ τ² · Σ_u (Σ_e p_e(1 − p_e))², summed appropriately.
- Alternatively, fit a GLMM: statsmodels BinomialBayesMixedGLM, or lme4::glmer(y ~ LSE + rep + (1|user), family = binomial). glmer on about 450k events and 54k groups is feasible on CPU in minutes.

**4. Signal ceiling with about 8 events.** With p ≈ 0.63 and n = 8, the binomial sampling SD of a user's rate is about 0.17. Shrinkage weight is n/(n + α + β), so the fitted prior strength tells you directly how much per-user signal exists. If the fitted α + β is far above 8, propensity heterogeneity is small and the ceiling is low.

**5. Mixture variant (Bucklin–Lattin style).** A 2-class latent model, "browsers" with a high outside utility versus "clickers", fitted by EM on (O_u, E_u). It is worth trying if the a_u histogram looks bimodal, which synthetic generators often produce.

### Gaps
- I could not read the text of Train ch. 11, so there is no quantitative statement of how the conditional-mean accuracy scales with the number of choices T.
- I found no paper reporting AUC gains from a random outside-option intercept in a recommender no-click setting.

## Q2. Are per-user temperature and outside utility separately identifiable from few choices?

### Takeaway
In principle yes, but very weakly with about 8 events. The outside utility is identified from incidence (click versus no-click; all 8 events count). Temperature is identified only from which item was clicked (about 5 clicked events) and from how incidence co-varies with slate LSE. Practical advice: estimate a_u per user, and keep temperature global or give it a heavily shrunk per-user deviation.

### Cited Findings
- G-MNL (Fiebig, Keane, Louviere & Wasi 2010, Marketing Science) nests a scale-heterogeneity MNL (per-person temperature) and mixed logit. Across 10 datasets, models with scale heterogeneity beat mixed logit on BIC/CAIC, and scale captures both near-lexicographic and very random choosers. — [Marketing Science](https://pubsonline.informs.org/doi/fpi/10.1287/mksc.1090.0508); [UTS repository](https://opus.lib.uts.edu.au/handle/10453/15785)
- Hensher et al. (2010) found that modelling scale heterogeneity without preference heterogeneity is of limited empirical value, and that ignoring scale matters less than ignoring preference heterogeneity. — [Curtin espace](https://espace.curtin.edu.au/handle/20.500.11937/4120)
- Lenk's discussion notes that the two models share the same choice likelihood and differ only in the heterogeneity distribution, so choosing between them is empirical. — [UPenn copy](https://economics.sas.upenn.edu/sites/default/files/filevault/event_papers/Empirical120420080.pdf)
- No fetched source gives a formal identification proof for few choices per person.

### Inferences
**Information-count argument.**
- For user u, the log-likelihood is Σ_e [ y_e·(s_e,c/T_u − v0_u) − log(exp(−v0_u)·… ) ].
- With an outside option, logit P(click) = LSE_e(T_u) − v0_u.
- v0_u enters additively, so its Fisher information is about Σ p(1 − p) ≈ 8 × 0.23 ≈ 1.9, giving SE ≈ 0.73 logits before shrinkage.
- T_u's information comes from (a) the within-slate rank of clicked items, about 5 events, and (b) the slope of incidence on LSE across the user's slates. Slate LSE varies little within one user, so (b) is weak.
- Expect the posterior SD of 1/T_u to be close to the prior SD. The variance-component estimate for T can still be global and useful.

**Practical estimators.**
- (a) Fit a population G-MNL / mixed logit with random v0 and a lognormal T on pooled data. For each user, take the conditional mean by importance weighting: β̂_u = Σ_r w_r β_r with w_r = Π_e L_e(β_r) / Σ_r' Π_e L_e(β_r'), using R = 200–1000 draws shared across users.
- (b) This is vectorisable in numpy: 54k users × 1000 draws × 8 events is about 4·10^8 operations, which takes seconds to minutes.

**Proxy for temperature.** A "focus" feature, the user's mean rank or mean taste score of clicked items relative to the slate max, is a GBDT-friendly proxy. Shrink it toward the global mean with weight n_clicks/(n_clicks + k).

**Confounding warning.** Because P(click) depends on LSE(T_u), a low-temperature user (sharp taste) shown a poor slate looks like a high-v0 user. Joint estimation is needed to avoid attributing this to propensity. This is the main reason the per-user raw click rate is a biased propensity estimate.

### Gaps
- No source quantifies identifiability of scale versus intercept at T ≈ 8 choices. A simulation on your own generator is the only reliable answer.

## Q3. Query/search abandonment and no-click session prediction: features and reported accuracy

### Takeaway
The IR abandonment literature mostly predicts good versus bad abandonment, i.e. why there was no click, using on-page interaction (cursor, scroll, touch, dwell), which you do not have. Its relevant lesson is that session and history context gives large gains: a context-aware sequential model improved accuracy by 22% over the prior state of the art. Prior abandonment behaviour is itself predictive, which supports user-history and recency features.

### Cited Findings
- Diriye et al. (CIKM 2012) combined a survey with in-situ logs and used query, SERP, interaction (cursor, scroll) and session features to predict abandonment rationale. They found about 1 in 5 abandonments is unrelated to satisfaction. — [Microsoft Research](https://www.microsoft.com/en-us/research/?p=273555)
- Context-Aware Web Search Abandonment Prediction (SIGIR 2014) models the relationship between an abandoned query and prior abandonment instances in the session with a sequential classifier. It reports 22% higher accuracy than the prior rationale classifier. — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/context-aware-web-search-abandonment-prediction/)
- Chuklin & Serdyukov (WWW 2012, Yandex) separate "potential good abandonment" (the SERP answers the query) from bad abandonment using SERP-level features, and propose a Bad Abandonment Rate metric. — [WWW 2012 companion](https://archives.iw3c2.org/www2012/proceedings/companion/p485.pdf)
- Williams et al. (WWW 2016, mobile good abandonment) used reading time and touch gestures, reaching about 75% accuracy, significantly better than query and session signals alone. — [WWW 2016](https://archives.iw3c2.org/www2016/WWW2016-Proceedings/proceedings/p495.pdf); [MSR](https://www.microsoft.com/en-us/research/?p=387131)
- RNNs on mouse-cursor movements can classify good versus bad abandonment without clicks or hand-crafted features, but the user study was small. — [arXiv 2101.09066](https://arxiv.org/pdf/2101.09066)
- A UDel dissertation on session simulation found session and query features have a major effect, but models of session type were only slightly better than random. — [UDSpace](https://udspace.udel.edu/items/24a06cdc-806a-417c-99d4-84b4283d1aa5/full)

### Inferences
None of these sources applies directly, since on-page signals are absent and time of day has no effect. The transferable features, in my expected order of value for synthetic data, are:
1. Shrunk user propensity (O/E residual, Q1).
2. Slate inclusive value LSE and its gap to the user's typical LSE.
3. Whether the previous event(s) of this user were abandoned (streak / sequential state, the SIGIR 2014 lesson).
4. Time since the user's last click or last event (recency), and events-per-day intensity.
5. Repeat exposure: the share of candidates already seen or clicked.
6. Warm-up click count normalised by exposure (Q4).

If the generator has a per-user latent state (a Markov "mood"), the lag-1 abandonment indicator will matter. Test by checking whether P(no-click | previous no-click) differs from P(no-click) after controlling for the user's mean rate.

### Gaps
- I found no published AUC numbers for user-history-only no-click prediction in recommender feeds.

## Q4. Using warm-up click timestamps without impressions to estimate propensity

### Takeaway
Clicks are a thinned impression process, λ_click,u = λ_imp,u · p_u. Click times alone identify only the product. In your data, however, the training window shows each user's impression rate. Assuming stationarity, the warm-up click count divided by the expected warm-up events (train events/day × 14) estimates p_u. Shrink it with Gamma-Poisson empirical Bayes and combine it with the train-window counts as extra pseudo-observations. This can roughly double or triple the per-user evidence.

### Cited Findings
- **Thinning.** Retaining each point of a Poisson(λ) process independently with probability p gives a Poisson(λp) process. — [EPFL OptSim notes on Poisson processes](https://transp-or.epfl.ch/courses/OptSim2026/03-poisson.pdf)
- The ML estimate of a constant Poisson rate is count divided by window length. — [metricgate](https://metricgate.com/calculator/poisson-process-intensity-estimation)
- **Gamma-Poisson heterogeneity in counts (BG/NBD).** Transactions are Poisson(λ) while active, with λ ~ Gamma(r, α) across customers. This is the standard CLV model for rate estimation from timestamps only. — [Fader, Hardie & Lee BG/NBD paper](https://www.brucehardie.com/papers/bgnbd_2004-04-20.pdf); [PyMC-Marketing BG/NBD](https://pymc-marketing.readthedocs.io/en/stable/notebooks/clv/bg_nbd.html); [lifetimes docs](https://lifetimes.readthedocs.io/en/latest/lifetimes.fitters.html)
- The posterior mean of λ for x events in time T under Gamma(r, α) is (r + x)/(α + T). This is standard, but I could not confirm it from the fetched pages; the search tool also offered it from background knowledge.

### Inferences
**Estimator.**
- Let C_u^w be the warm-up clicks in 14 days, and N_u^t, C_u^t the train events and clicks in D_t ≈ 6.5 days.
- Impression rate: λ̂_imp,u = (N_u^t + r0)/(D_t + a0). This is a Gamma-Poisson shrunk rate, with r0 and a0 fitted by NB maximum likelihood across users.
- Expected warm-up events: Ê_u^w = 14 · λ̂_imp,u.
- Combined propensity: p̂_u = (C_u^w + C_u^t + α)/(Ê_u^w + N_u^t + α + β), where α and β are beta-binomial empirical Bayes hyperparameters (Q1).
- Better: use the O/E form. Replace Ê_u^w with Ê_u^w · p̄_slate, the expected clicks given average slate quality, so warm-up evidence is on the same footing as the slate-adjusted train evidence.

**Also usable directly as GBDT features:**
- log(1 + C_u^w)
- C_u^w / max(N_u^t, 1)
- warm-up click rate per day / train event rate per day
- time since the last warm-up click
- burstiness, e.g. the coefficient of variation of inter-click gaps

If the generator draws events at a fixed per-user rate, C_u^w / N_u^t is close to a sufficient statistic for p_u up to noise.

**Identifiability caveat.** If the impression rate is not stationary across warm-up and train (for example, users joining mid-warm-up), the ratio is biased. Check by plotting the train-window click rate against the warm-up clicks per train-event-day. Also check whether the first warm-up click date indicates user "birth" and truncates exposure; if so, use (last day − first click day) as the exposure window instead of 14.

**Users with no warm-up clicks.** A zero count is informative (low p or low λ). The Gamma-Poisson posterior handles it naturally; do not code it as missing.

### Gaps
- I found no paper that specifically estimates CTR from click timestamps with unobserved impressions. The thinning argument plus a stationarity assumption is my own derivation.

## Q5. Injecting an event-level probability into a GBDT, and combining it with the per-candidate model for global AUC

### Takeaway
Use the factorisation P(click on candidate i) = P(any click | event) × P(i | click, event). Fit the has-click model at event level (one row per event) and the within-event choice model on clicked events only (softmax / lambdarank or conditional logit). Then form the product, or feed logit P(any) into the candidate GBDT as a feature or as an init_score offset. Global AUC mixes candidates across events, so the event-level term is the part that a within-event ranker cannot supply. Your oracle experiment (0.83 → 0.90) measures exactly the ceiling of this term.

### Cited Findings
- LightGBM init_score is "the init score of Booster to start from" (the base margin that boosting adds to). It is not stored by save_binary on Datasets. — [LightGBM Dataset docs](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.Dataset.html); [R docs: base prediction lightgbm will boost from (v4.0.0+)](https://rdrr.io/cran/lightgbm/man/lightgbm.html)
- The sklearn API's fit accepts init_score, and predict has a raw_score flag. — [LGBMModel docs](https://lightgbm.readthedocs.io/en/v3.3.2/pythonapi/lightgbm.LGBMModel.html)
- I could not confirm from a primary source that init_score is excluded at prediction time; a forum post reports manual workarounds. — [Numerai forum](https://forum.numer.ai/t/custom-objective-for-lightgbm/4677/12). From the LightGBM design (init_score is a Dataset field, not a model field), predictions should be raw_score + offset added manually. Verify on your version: predict(raw_score=True) + offset, then sigmoid.
- The incidence × choice (nested logit) factorisation is the established structure in marketing. — [arXiv 1205.6439](https://arxiv.org/pdf/1205.6439)

### Inferences
**Why it helps global AUC.**
- Global AUC = P(score of random positive > score of random negative) over all candidate rows.
- Negatives in no-click events (37% of events, so about 41% of negative rows) are separable only by event-level information.
- Within-event models put a softmax-normalised mass of about 1 per event even when no click is likely, which inflates the scores of no-click events.
- Multiplying by P(any) fixes this. The gain is bounded by the oracle gap (+0.07) times roughly (AUC_has-click − 0.5)/0.5. Moving has-click AUC from 0.68 to 0.72 would therefore be worth about +0.015 global, a rough linear guess that needs validation.

**Recommended pipeline, in order of expected benefit.**
1. **Out-of-fold event model.** Event-level LightGBM with features [LSE_e, max score, score gap top1 − top2, repeat share, shrunk O/E propensity log θ̂_u, warm-up p̂_u, lag-1 abandonment, recency, counts n_events, n_clicks]. Use the global MNL logit as init_score so trees learn only the residual heterogeneity. Produce K-fold out-of-fold predictions grouped by user, so the user's own outcome never leaks into their propensity features: compute O_u and E_u leave-one-event-out or from earlier events only.
2. **Within-event choice model.** Train on clicked events only (lambdarank with event groups, or multiclass softmax over 10 slots). Get q_i = softmax-normalised P(i | click).
3. **Combine.** Score_i = P̂(any)_e · q_i. Alternatively, feed logit P̂(any)_e and log q_i as features into a final candidate-level binary GBDT (stacking), or set init_score_i = logit(P̂(any)_e · q_i) and let the final GBDT correct the residual. The product form is the theoretically correct joint for an at-most-one-click event and is often hard to beat. Stacking gives extra capacity for miscalibration. Compare both on validation.
4. **Calibrate P(any).** Use isotonic or Platt calibration on out-of-fold predictions before multiplying. Global AUC is sensitive to cross-event calibration, unlike within-event ranking.

**Avoid target leakage.** Per-user historical click rates computed on the full train window, including the current event, inflate validation AUC and are a likely contributor to the val → LB gap. Use time-ordered or leave-one-out encodings with EB shrinkage.

**CPU cost.** All the above is O(events) or O(users × draws). The GLMM or Newton random intercept and the NB fits take seconds to minutes on 54k users.

### Gaps
- I found no published experiment showing global-AUC gains from multiplying an abandonment model into a per-item CTR model. The +AUC estimate above is my own extrapolation from your oracle result.
- The LightGBM init_score prediction-time behaviour is not confirmed by a primary source here.
