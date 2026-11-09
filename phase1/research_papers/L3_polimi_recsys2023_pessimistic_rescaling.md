# Pessimistic Rescaling and Distribution Shift of Boosting Models for Impression-Aware Online Advertising Recommendation (Polimi "Gabibboost", 1st academic / 9th overall, RecSys Challenge 2023, ShareChat)
- **Authors / venue / year:** Paolo Basso, Arturo Benedetti, et al., Maurizio Ferrari Dacrema (Politecnico di Milano); RecSys Challenge 2023 workshop, DOI 10.1145/3626221.3627288; 2023. Companion 9th-place paper: "Lightweight Boosting Models for User Response Prediction Using Adversarial Validation" (RecSys Challenge 2023 workshop; 9th place, score 6.059).
- **URL:** https://re.public.polimi.it/handle/11311/1259711 ; https://core.ac.uk/works/153404698 ; challenge https://recsys.acm.org/recsys23/challenge/
- **Topic lane:** 3 challenge solutions
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Ensemble of CatBoost + LightGBM + HistGradientBoosting + two hybrids on ~79 anonymised features; the differentiator was **post-processing**: a "distribution shift" correction that re-maps predicted probabilities to the expected positive rate of the test period, and a "pessimistic rescaling" that shrinks over-confident predictions in sparse groups.
2. The key insight: when the metric is computed globally over rows from heterogeneous groups (here users with 0 vs 20 prior events), the *cross-group calibration* of scores affects the metric even though within-group ranking is unchanged. A monotone global transform leaves AUC untouched, but a **per-segment** transform does not.
3. Adversarial validation (train a classifier to tell train from test rows) was used to drop features whose distribution shifts across the time cutoff -- a 2-minute diagnostic.

## Relevance to our problem
Our metric is *global* ROC AUC across all candidate rows, pooling cold users (AUC 0.75-0.79) and heavy users (0.85+). Our models are trained with binary logloss on the union, so a cold user's 10 scores are typically compressed toward the base rate, while a heavy user's scores are spread out. The pooled AUC therefore depends on how the two score distributions interleave -- e.g. a heavy user's confident negative at 0.02 vs a cold user's uninformative candidate at 0.09. Per-segment isotonic / Platt recalibration (fit on OOF predictions, separately for prior-event buckets) can realign them and increase global AUC with zero model retraining. This also explains why our Level-2 stackers failed: they re-learned calibration on the same folds and overfit.

## Testable in <=3 h on our features?
**yes.** How: (1) Take our final blended OOF score s and user prior-event bucket b in {0,1,2,3-5,6-20,>20}. (2) Fit per-bucket isotonic regression s -> P(click) on the OOF rows of the last training day (or Platt scaling with 2 params per bucket if isotonic is too wiggly). (3) Apply to eval scores; measure global OOF AUC before/after; also try the variant where the heavy-user bucket is left as-is and only cold buckets are shifted/scaled by (a_b, c_b) found by a 2-parameter grid maximising pooled AUC. 30 min of work, no retraining. (4) Run adversarial validation train-vs-eval on our feature matrix to spot drifting features (e.g. recency features whose range differs post-cutoff).

## Expected effect on global AUC and risk
+0.0001 to +0.0006 on global AUC with essentially no cost -- this is one of the few interventions that targets the *pooled* metric directly rather than per-user ranking. Risk: low; the main failure mode is over-fitting isotonic on small cold buckets -- use at least 20k rows per bucket or fall back to 2-parameter Platt. Must be validated on a time-split holdout, not on the folds used to fit it.
