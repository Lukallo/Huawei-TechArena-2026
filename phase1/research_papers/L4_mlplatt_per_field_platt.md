# MLPlatt: Simple Calibration Framework for Ranking Models
- **Authors / venue / year:** Piotr Bajger, Roman Dusek, Krzysztof Galias, Pawel Mlyniec, Aleksander Wawer, Pawel Zawistowski / arXiv cs.IR preprint / Jan 2026
- **URL:** https://arxiv.org/abs/2601.08345
- **Topic lane:** 4 global-AUC calibration
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Rankers trained with listwise/pairwise losses (our MNL slate nets) output scores that are not on a comparable scale across contexts; MLPlatt maps score s and a context field c (country, device, ... any categorical) to a CTR probability via a Platt-style sigmoid whose parameters depend on c: p = sigmoid(a_c * s + b_c), parameters from a small MLP over the field embedding.
2. Within a field value the map is monotone, so per-context ordering is preserved; across contexts the per-context slope/offset makes scores comparable for pointwise use.
3. Beats Platt, isotonic, and field-aware baselines by >10% on field-ECE on two e-commerce datasets without hurting ranking quality; the method is a few dozen lines.
## Relevance to our problem
Our MNL members produce within-event softmax logits that are only meaningful relative to their slate; before rank-averaging with the pointwise LGBM their scale across events (and across cold vs warm users) is arbitrary. MLPlatt is the minimal fix: per-context (history-length bin) Platt scaling of each member *before* blending, so that cold-user MNL scores are compressed exactly as much as the data say. It is the recipe form of "add a list-level/segment-level logit and slope so listwise outputs are comparable across lists".
## Testable in ≤3 h on our features?
**yes.** How: for each member m in {LGBM, MNL} and each bin c in {0,1-2,3-5,6+}: fit (a_mc, b_mc) by logistic regression of click on the member score, on validation half A. Also fit the variant with an event-level feature (event max score) so that P(any click) can be absorbed: p = sigmoid(a_c s + b_c + d_c * max_event(s)). Convert each member to calibrated probabilities, then blend by probability-average or logit-average (instead of rank-average) and compare global AUC on half B against the current rank blend. ~45 min.
## Expected effect on global AUC and risk
Caveat: this is per-group *calibration of each member*, not per-group blend weights (R174, lost on public). Read on house halves with the event-shuffle noise cost.
+0.0001 to +0.0003 if the MNL's cold-user scale is off; 0 otherwise. Risk: very low (8 parameters per member); the main risk is that logloss-optimal slopes are not AUC-optimal, so also sweep a_c multiplicatively (x0.7..x1.3) against validation AUC.
