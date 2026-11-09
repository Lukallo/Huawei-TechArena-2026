# Brief for an outside model (ChatGPT / Gemini / Perplexity)

Paste everything below the line. Ask for the answer format at the end.

---

I'm in a click-prediction competition and stuck about 0.0007 AUC below the cut-off. I need fresh, concrete
hypotheses, not general advice.

**Task.** Synthetic data from an unknown in-house generator. Each event is one user shown a slate of 10 items at a
timestamp, with at most one click; about 37% of events have no click. Each event carries the user's last ≤20
clicked items with timestamps; these include "warm-up" clicks from before the training window. Training data:
686,824 events over 8 days (≈6.9M rows, ≈54k users, 50k items, about 5 clicks per item at a 4-day cutoff). Test:
each user's first event at or after the training cutoff (52,939 events, 529,390 rows). The metric is **global ROC AUC
over all rows**, so both the ranking within each slate and the cross-event ordering matter. The organisers hint that
modelling user–item interactions (e.g. matrix factorisation) is the intended route.

**Where we are.** Public AUC 0.83178; the 15th place cut-off is 0.83249; the leader is 0.83467, and one team jumped
+0.0046 in a single day today.

**What works (all in our blend, a greedy rank-average of about 15 model families):**
1. LightGBM on as-of-cutoff features:
   - taste similarities from SVD / softmax-fine-tuned item embeddings projected onto an 8-D unit sphere (user =
     mean of history item vectors);
   - a structural multinomial-logit posterior with a per-user no-click propensity;
   - repeat / recency / popularity rates, and history-repeat features (a candidate already in the user's history
     is clicked 30% of the time vs 5.7% otherwise).
2. MNL "slate nets": a transformer over the 10 candidates plus a no-click option.
3. An **exposure channel**. The slate sampler draws items from about 20 latent item groups with a per-user group
   mix, independent of taste. A user's affinity in that space shifts which item in a slate is clicked. Features
   from an SVD of the impression matrix gave our biggest jump (+0.0014).
4. A **weighted ALS with heavy skip confidences** (impressions without a click as weighted negatives): strong
   (0.8116 standalone vs our 0.8146) and ranks differently from our families (within-slate Spearman 0.906 vs
   ≥ 0.95), +0.0014 in the blend.
5. A **signed observed-only ALS** (clicks +1, skips −0.3 weighted 0.1, no implicit zeros) feeding a GBDT head with
   the exposure block: Spearman 0.85 vs the blend, +0.0004.
6. Our exposure features put inside the weighted-ALS LightGBM: +0.0003.

**Measured facts.**
- The ordering across events is at its ceiling: our blend's event-level has-click AUC (0.674) already beats a
  model that knows each user's true static click propensity (0.669).
- The remaining gap is **within-slate ranking**, and it is data-limited: +0.009 within-slate AUC per doubling of
  clicks per item, and +0.012 per doubling of user history from 10 to 20 clicks.
- Taste is static in time; there are no position, weekday or time-of-day effects; independence from irrelevant
  alternatives holds once exposure is modelled.
- The exposure profile carries zero information about taste.

**Tested and dead.**
- Sequence models: SASRec, GRU, transformers over clicks, raw-ID neural choice nets (they memorise).
- Other learners on the same features: lambdarank / xendcg, DeepFM.
- Item-item and graph-filter models: EASE, RP3beta, item2vec/SGNS, kNN co-occurrence, Mult-DAE (too few
  co-clicks per item).
- Combination tricks: stacking / logistic stacker, per-cohort blend weights, post-hoc calibration of P(any click),
  a separate P(any) × within-share model.
- Data and weighting tricks: time-decayed taste, self-training, eval-volume reweighting, first-event-only
  training, target-population variants.
- Variants of what works: skip-aware fine-tunes from the SVD init (they stay at Spearman 0.97), logistic MF /
  BPR / residualised / IPW variants of the signed ALS (all ≤ it), Bayesian / exposure-group shrinkage priors,
  posterior-variance features, choice-set-confounding IPW (absorbed by the exposure features), context-dependent
  MNL, more seeds / K values / boosting rounds, feature-block ablations, and other public pipelines rebuilt on our
  split (too correlated or too weak).

**What I want from you.** Give **5–8 hypotheses** for a single change worth +0.002 to +0.005 that we haven't done.
Think about:
- what a team could find in one day to jump +0.0046;
- data and label construction (which events and targets to train on, given that the test is each user's first event
  after the cutoff and histories include warm-up clicks);
- how the generator likely works and how to recover its parameters;
- global-AUC mechanics;
- ways to get more information per click.

For each hypothesis:
- (a) the mechanism;
- (b) why it isn't covered by the dead list above;
- (c) a cheap test under 30 minutes, described precisely;
- (d) the expected gain and your confidence.

Rank them. Be specific and skip anything on the dead list.
