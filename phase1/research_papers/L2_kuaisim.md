# KuaiSim: A Comprehensive Simulator for Recommender Systems
- **Authors / venue / year:** Kesen Zhao, Shuchang Liu, Qingpeng Cai, Xiangyu Zhao, Ziru Liu, Dong Zheng, Peng Jiang, Kun Gai (CityU HK / Kuaishou) / NeurIPS 2023 Datasets & Benchmarks, arXiv 2309.12645 / 2023
- **URL:** https://arxiv.org/abs/2309.12645
- **Topic lane:** 2 slate/exposure
- **Licence / PDF stored:** link only

## 3-line takeaway
1. A learned (not closed-form) simulator: a user **immediate-response model** (multi-behaviour: click/like/forward…, pretrained on KuaiRand logs, Transformer over history + item), a **leave model** (session termination, probability of leaving rises with consecutive bad slates), and a **retention model** (return next day).
2. Supports request-level (list-wise slate), session-level and cross-session tasks; the immediate response model outputs per-item Bernoulli probabilities conditioned on the whole slate and history — a "learned slate click model" rather than MNL.
3. The leave model is driven by a temperature/boredom signal: repeated low-reward slates increase leave probability — satiation shows up as *fewer events*, not as lower click prob per item.

## Relevance to our problem
If the organiser used a KuaiSim-style learned simulator, then (a) per-item click probs are Bernoulli conditioned on slate context (multiple clicks possible — which we do not observe, so this is less likely than MNL), and (b) the main exposure effect is through *who keeps generating events* (leave/retention), which would make the eval set (each user's FIRST post-cutoff event) biased toward users who were satisfied enough to return. That suggests the gap between a user's last train event and the eval timestamp (return latency) is informative: fast returners are satisfied users whose taste is well matched by their group's slates → higher P(click). For thin users this is one of the only available features.

## Testable in ≤3 h on our features?
**yes.** How: add per-event columns: time since user's previous event (hours, log), number of train events of the user, user's historical no-click streak length at the end of train, and fraction of the user's last 5 events with a click (leave-model proxy). Also the item-side analogue: item's recent CTR trend (last day vs. week). These plug into the LightGBM bag as columns; nothing to retrain elsewhere.

## Expected effect on global AUC and risk
+0.0000 to +0.0002; return-latency features are cheap but may already be partly captured by recency features. Risk: low, but check that the eval-time gap distribution matches train (it does by construction if we build the feature as "gap to previous event" for every train event too).
