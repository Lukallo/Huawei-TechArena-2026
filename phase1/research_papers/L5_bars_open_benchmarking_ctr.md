# Open Benchmarking for Click-Through Rate Prediction (BARS-CTR / FuxiCTR)
- **Authors / venue / year:** Jieming Zhu, Jinyang Liu, Shuai Yang, Qi Zhang, Xiuqiang He (Huawei Noah's Ark Lab) / CIKM 2021 / 2020-2021
- **URL:** https://arxiv.org/abs/2009.05794 ; https://github.com/reczoo/BARS ; https://github.com/reczoo/FuxiCTR
- **Topic lane:** 5 Huawei Noah's Ark / Ireland
- **Licence / PDF stored:** link only
## 3-line takeaway
1. 7,000+ runs / 12,000 GPU-h re-evaluating 24 CTR models: after thorough hyper-parameter search, "many deep models have smaller differences than expected" (typically <0.1 AUC-pt apart).
2. Tuning (embedding dim, L2 on embeddings, batch size, learning-rate decay, early stopping on validation AUC) moves AUC by more than architecture changes do.
3. Huawei's own evaluation protocol is global AUC + logloss with a fixed temporal split, exactly the metric of this competition.
## Relevance to our problem
We are 0.00018 from target. BARS says the reliable lever at this scale is systematic tuning and seed/bag averaging, not a new architecture. Specifically for LightGBM: num_leaves, min_data_in_leaf (critical for cold users), feature_fraction, lambda_l2, and more bags with different seeds; for the neural models: embedding L2 and early-stopping on the first-event-after-cutoff validation.
## Testable in ≤3 h on our features?
**yes.** How: run a 30-trial Optuna sweep on the main LightGBM config with the objective = validation AUC restricted to a mimic of the eval split (each user's FIRST post-cutoff event), sweeping min_data_in_leaf in {50..2000}, num_leaves {31..255}, lambda_l2 {0..50}, feature_fraction {0.5..0.9}, learning_rate with 3000 rounds early-stopped. Then double the number of bag seeds (8 -> 16). Blend with existing weights.
## Expected effect on global AUC and risk
+0.0001 to +0.0003 (bagging more seeds alone typically gives +0.0001 at this scale). Essentially zero risk; cost is only compute.
