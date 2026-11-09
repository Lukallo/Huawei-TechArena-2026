# Fresh-eyes ideas (Sonnet), ranked. Written from first principles, not from the research docs.

## Facts I measured (train.npz, light scripts, no leaks)
- Event click rate 0.629. It depends on time since the user's last click (<0.8h: 0.653; 8-23h: 0.628; >52h: 0.593) and on history length (<5: 0.570; 20: 0.645).
- Within-event row position carries no click signal (0.0625-0.0632 flat across positions 0-9). Events are time-sorted, so position is not a leak.
- Repeat exposure is rare: only 2.6% of rows were shown to the same user before. Shown before and never clicked: 0.059 -> 0.069 -> 0.058 -> 0.053 (flat). Previously clicked item: 0.302. So "negative repeats" are not a lever; click repeats are (you have these).
- 50k items, 107 impressions median per item in train (5th pct 54): per-item stats are noisy; item embeddings are data-limited, not model-limited.

## What I think is going on
You are at the noise floor of a within-slate softmax model. Jumps of +0.003 in 36h by several teams at once almost always mean a single shared structural insight, not a better learner. In a simulator that insight is one of: (a) a generating-process variable you never modelled, (b) a data source you treat as less informative than it is, (c) an evaluation-distribution mismatch. The ideas below are ordered by my belief it is one of those.

## Top 8

1. Use histories as an extra labelled-positive corpus for item and user taste (data source b). Histories hold 11.7M click events from the warm-up and train window versus about 4.3M train clicks, and each history click has a timestamp. Dedupe against train clicks (a history click inside the train window is a train click), keep the warm-up-only ones, and treat them as positives for the taste model (SVD/WALS/MNL) with no negatives needed (implicit-feedback loss, or sampled slates drawn from the same exposure mix). Why >=0.001: item embeddings are data-limited (107 impressions/item median); roughly doubling the click evidence on items attacks exactly that. Cheapest test: refit only the SVD/WALS item factors on (train clicks + warm-up-only history clicks, strictly before val cutoff for each val user) and look at the AUC of the single taste-similarity feature alone on the val set versus today's.

2. Eval-distribution replica as the only validation (c). Build val as each user's first event at or after a simulated cutoff, with all label use before it, so the gap-since-last-click / history-length mix matches the eval file (first events have median 17h after window start, long right tail up to 150h). Then re-tune blend weights and event-level features on it. Why: the event click rate swings 0.59-0.65 over gap and history length, and global AUC rewards getting that between-event ordering right; a model chosen on random train events may under-weight it. Cheapest test: re-score your 10 families and the current blend on this replica; if the family ordering or optimal weights move, you were mis-tuned.

3. Event-level "any click" head, learned jointly and multiplied in (a, global AUC mixing). The softmax gives P(item | click); the event propensity is a separate factor with its own drivers (gap, history length, activity, hour, slate quality). Cheapest test: train a small LGB on event target (any click) with event-level features plus slate max/mean of the base score; final score = event_prob x slate-softmax prob. Compare val AUC on the replica from idea 2. Expected value: the event-rate spread alone is 6 points, enough to move global AUC by about 0.001 if the model has not captured it fully.

4. Slate construction leak: how are the 9 distractors drawn relative to the clicked item (a). In many simulators the clicked item is chosen by user taste, while negatives come from a popularity or group-mix sampler, so the positive is a statistical outlier within its slate on a feature the model never sees (for example item popularity-as-distractor rate, or group inconsistent with the slate's mix). Cheapest test: per item, count how often it appears as a distractor (shown, not clicked) vs how often it is clicked over all events; then check whether, within slates, the clicked item is systematically higher or lower in "distractor-sampling frequency" than the other 9 beyond what taste explains. A 5-minute groupby on r_item and r_click. You can also check whether the eval slates' item-frequency distribution matches the train negatives or the train positives.

5. Time between events as an activity clock (a). Compute per user the inter-event times from train rows (all users' event timestamps are observed, clicked or not) and the gap from the user's last train event to the eval event. Users may have event hazard tied to latent engagement, which also drives click propensity. This differs from click-based recency: it uses all 686k events, not just clicks. Cheapest test: add gap_since_last_train_event, user events/day, and the ratio to clicks/day; look at feature importance in the event head of idea 3.

6. Pairing across the slate: item-item interaction inside the slate (b). MNL already handles the shared denominator, but a simulator can also have a slate-level context effect (diversity penalty, same-group competition, item pairs that cannibalise). Cheapest test: add count of same-group items in slate and mean cosine of the candidate to the other 9; residual-test on the current blend's errors via a tiny LGB on residuals. If it does nothing, drop it quickly.

7. Rank-average is the wrong combiner for global AUC (c). A rank blend inside a family throws away scale, and global AUC cares about cross-event comparability of scores. Blend in logit/probability space after each family is calibrated to the same event-level target on the replica, then optimise weights by global AUC directly (not per-slate). Cheapest test: you have the prediction files; convert each family to a calibrated probability by isotonic on the replica, average in logit, and compare global AUC to the rank blend. This is not generic recalibration: the point is aligning scale across families before blending.

8. Staleness-aware shrinkage for users with long gaps or short histories (c). Users with long gaps are probably in a different regime (higher no-click rate, taste may have drifted since last history click). The model should lean on global item popularity/exposure for them and on taste for active users. Cheapest test: segment the replica by gap quintile and history-length bucket, compute AUC per segment for taste-heavy vs popularity-heavy features, and fit per-segment blend weights (or add the interaction explicitly). If per-segment optimal weights differ meaningfully, wire the segment as a feature interaction.

## Ideas I tested and rejected
- Position in slate (flat).
- Negative repeat exposure (flat; 2.6% of rows).

## Priorities
Run 1 first (largest untouched data), 4 second (5-minute check; huge if the simulator has an asymmetry), then 2+3 together.
