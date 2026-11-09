# Effective and Efficient Training for Sequential Recommendation using Recency Sampling (RSS)
- **Authors / venue / year:** Aleksandr V. Petrov, Craig Macdonald (University of Glasgow); RecSys 2022; 2022
- **URL:** https://arxiv.org/abs/2207.02643
- **Topic lane:** snowball from NVIDIA RecSys22 cropping (forward, level 1 — same RecSys'22; formalises what the NVIDIA cropping and Caser's sliding window do, with an explicit recency weight)
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Training-sample generation matters as much as architecture: next-item-only training yields one sample per user and never uses early positions as targets; sliding windows give n−1 samples but short-term-only inputs; BERT4Rec masking creates train/test mismatch.
2. **RSS**: for each user sequence sample c target positions with probability p(k) ∝ f(k), f(k) = α^(n−k) (α = 0.8 default; 0.6–0.9 all good), the input is everything before the sampled target, and the loss is LambdaRank/BCE over the sampled targets — so many **short-prefix** samples are created and recent positions are still favoured.
3. SASRec trained with RSS reaches BERT4Rec quality in a fraction of the time (up to +60 % NDCG vs vanilla SASRec on some datasets, +16 % vs fully-trained BERT4Rec); works for GRU4Rec and Caser too.
## Relevance to our problem
Our SASRec is "weak" and our MNL slate transformer is trained on the natural distribution of prefixes; both predict exactly one post-cutoff event per user whose prefix is the user's whole 7-day history, a regime where 26 % of rows have ≤2 prior events. RSS is the sequence-model analogue of lane A1: sample the training target position with a recency-tilted law so that early-prefix (cold) events are used as targets far more often than under last-position-only training, while α < 1 keeps late (eval-like) positions dominant. On the GBDT side the same α-law can be applied as a per-event *time* weight.
## Testable in ≤3 h on our features?
**yes.** How: (1) *Slate transformer / SASRec*: change the batch sampler so that for each user, instead of training on all events equally (or last only), c = max(1, ⌈n/4⌉) target slate-events are drawn with p(k) ∝ 0.8^(n−k) over the user's event index k, input = prefix before k; keep the existing MNL loss; retrain one seed (~1.5 h) and re-export the member score. (2) *LightGBM*: add sample weight w = α^(days_to_cutoff) with α ∈ {0.7, 0.85} to one bag (10 min) — this is the "temporal shift" half of RSS and tests simulator drift directly. (3) Re-fit Caruana weights on half A, read half B.
## Expected effect on global AUC and risk
Sequence-member cold-slice +0.003..+0.01 (they are weakest there), blending to global +0.0001..+0.0004; the GBDT time-weight is 0..+0.0003 and only if drift exists. Risk: low — a sampling change cannot leak; main risk is that the slate transformer already trains on all prefixes, in which case only the recency tilt is new and the effect is ~0.
