# Improved Recurrent Neural Networks for Session-based Recommendations
- **Authors / venue / year:** Yong Kiam Tan, Xinxing Xu, Yong Liu (A*STAR); DLRS workshop @ RecSys 2016; 2016
- **URL:** https://arxiv.org/abs/1606.08117
- **Topic lane:** snowball from NVIDIA RecSys22 cropping (backward, level 2 — the origin of "all prefixes as training sequences" that GRU4Rec+/NARM/Transformers4Rec and the NVIDIA RecSys22 cropping inherit)
- **Licence / PDF stored:** link only
## 3-line takeaway
1. **Prefix augmentation**: every session [x1..xn] becomes n−1 training examples ([x1]→x2, [x1,x2]→x3, …), so the model is trained heavily on 1- and 2-click prefixes — the regime where a live session is evaluated; this plus **embedding dropout** (randomly deleting clicks from the input each epoch, i.e. a stochastic shorter/pruned history) gave the bulk of a 12.8 % Recall@20 / 14.8 % MRR@20 gain over GRU4Rec on RecSys Challenge 2015.
2. **Temporal shift**: training on only the most recent fraction of sessions beat training on everything; best protocol = pre-train on all data, then fine-tune on the most recent slice.
3. Generalised distillation with the *future* items of the session as privileged information helped only on the smallest data fractions (low-data regime).
## Relevance to our problem
We have the two mismatches this paper fixes: (a) our train rows under-represent 0–2-click histories relative to eval, and (b) eval is strictly post-cutoff while train spans 7 days of a possibly drifting simulator. Prefix augmentation is the deterministic, exhaustive version of lane A1; embedding dropout is the stochastic version (same as L2Aug's random drop). The recency pre-train→fine-tune split is cheap on GBDT (continue boosting with day-6/7 rows) and on the slate transformer (one extra epoch on day 6–7).
## Testable in ≤3 h on our features?
**yes.** How: (1) *Exhaustive prefix rows for the cold regime only*: for each train user with ≥3 clicks, emit the slate events at which that user had exactly 0, 1 and 2 prior clicks — these rows already exist, so the change is to **up-weight** them (weight 2–3×) in one LightGBM bag instead of duplicating; 20 min, zero leakage risk. (2) *Embedding-dropout rows*: same as the L2Aug recipe (independent keep prob q) — share the code. (3) *Recency fine-tune*: train the bag on days 1–7, then `init_model=` continue 100–200 trees on day 6–7 rows only with lr/3; or train the MNL slate transformer as usual then 1 epoch on day 6–7 only; compare on half B. Each piece ≤1 h.
## Expected effect on global AUC and risk
Up-weighting alone: 0..+0.0003 (it only reshapes the loss, the model already sees these rows). Dropout rows: as L2Aug, +0.0003..+0.0010. Recency fine-tune: 0..+0.0004, and only if the simulator drifts (check 1-h popularity AUC first, as noted in INDEX B8). Risk: low — all are training-protocol changes read on the house halves; the fine-tune can over-fit day 7 (few trees, small lr).
