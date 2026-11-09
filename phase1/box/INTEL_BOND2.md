# INTEL_BOND2: Huawei TechArena 2026 Phase 1, teams #7–#14

Agent: Bond-2. Written 16:52–17:20 UTC, 2026-11-04.
Committed by Marsellus on Bond-2's behalf, because Bond-2's session has no GitHub access.
Sources are public and professional only. No team's code or predictions for this competition were downloaded or used.

> **Marsellus triage (17:12 UTC):**
> - **Ranked lanes 1–3:** already covered.
> - **Cold-user ranking:**
>   - #1 (short-window / transductive exposure) was closed by R168 (butch 09:31): the exposure sampler is stationary, so the within-event AUC of exposure lift is 0.50.
>   - #2 is running as R184 (tyler).
>   - #3 has its dials checked by tyler.
>   - #4 / #5 are covered by the f24 posterior.
>   - #6 is deferred.

## Executive summary

- **Teams #7–#14 are all untraceable:** TU Dublin, prjkt-avengers, Team Signal, Slopify67, free lunch, What?!, Rererererecommendation and PROMETHEUS. Each looks like an Irish student team, since the event is student-only.
- **The event:** "Competing in the Intelligent Marketplace: Generative Sequential Recommendation Under Constraints" (https://techarena-ireland.hackathon.com/).
  - Phase 1 runs 21 Oct – 4 Nov. The top 15 are announced 9 Nov, and the onsite final is in Dublin on 14–15 Nov.
  - Phase 2 is a simulated-listener agent competition with wall-clock limits.
  - There was no 2025 CTR track. The nearest Huawei precedent is the 2022 ads-CTR task (xAUC = 0.7·GAUC + 0.3·AUC).
- **Public field:** other participants' public repos self-report 0.813–0.828 using GBDT + smoothed rates + CF + a rank blend, the same stack as ours.
  - https://github.com/turab45/techarena-ctr-prediction
  - https://github.com/Engr-Riaz-Ahmad-Butt/techarena-ctr-prediction
  - https://github.com/viktoriiabielhrad1/Huawei_TechArena-CTR-Challenge
  - https://github.com/jancastachova/techarena2026-atu

  These are URLs only and were NOT inspected (rule 2).
- **Second-hand fact:** users with no history click 4.35 % of the time vs 6.34 % overall.

## Per-team findings (all low-confidence identity)

| Team | Finding |
|---|---|
| PROMETHEUS | Only an unrelated Dhaka hackathon team. No CTR footprint. |
| free lunch | Only "No Free Lunch" noise. |
| Team Signal | Only unrelated hackathons. Not on the 2025 UK algotester board. |
| Technological University Dublin | No team, lab or writeup. TU Dublin has never placed in a TechArena Ireland edition. Huawei ties are institutional only. Huawei Ireland Research Centre is hiring recsys researchers, so it probably set the task. |
| prjkt-avengers | Zero footprint (the github.com/prjkt profile is empty). |
| What?! | Untraceable (unrelated CTF teams only). Precedent gathered instead (see the next section). |
| Rererererecommendation | The only exact-string hit is inside our own private repo (via this session's token). |
| Slopify67 | The github, kaggle and HF profiles all return 404. A meme handle. |

## Precedent

- **DIGIX 2020 CTR, rank 1** (https://github.com/digix2020/digix2020_ctr_rank1): LightGBM fusion of a full-feature model, a sliding-window model and a reduced-feature model (0.811–0.813 → 0.814). Used word2vec ID embeddings and graph features.
- **RecSys 2023** (https://arxiv.org/pdf/2310.03778v1.pdf): adversarial validation, trailing-window count encodings, time-aware target encoding.
- **RecSys 2024:**
  - :D (https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning): transformer + LambdaRank GBDTs, with a stage-2 stacker fit on a time holdout (ensemble 0.8802 vs best single 0.8734).
  - FeatureSalad (https://iris.polito.it/retrieve/handle/11583/2993487/754739): slate / user / item normalisations, +0.08 AUC on CatBoost.
  - Overview (https://arxiv.org/pdf/2409.20483): short-window popularity carried the score in news. Removing it took :D from 88.6 to 77.0.
- **RecSys 2021** (NVIDIA, https://github.com/NVIDIA-Merlin/competitions/tree/main/RecSys2021_Challenge): 5 XGB + 3 NN, stage 2 fit on the validation week.

## Cold-user research

### Batch 1: academic

| Method | Source |
|---|---|
| POSO "submergence" (gate by history bucket; +0.2–0.4 pp GAUC on new users) | https://arxiv.org/abs/2108.04690 |
| ALS closed-form fold-in | https://rdrr.io/cran/cmfrec/man/factors_single.html |
| EB Beta-binomial shrinkage | https://rdrr.io/github/dgrtwo/ebbr/f/README.md |
| DropoutNet | https://proceedings.neurips.cc/paper/2017/file/dbd22ba3bd0df8f385bdac3e9f8be207-Paper.pdf |
| Meta-learning: MeLU / Meta-Embedding (need side features; skip) | — |

### Batch 2: session-based / short history

- Maher et al. 2022 (https://arxiv.org/pdf/2010.12540): on sessions with fewer than 5 clicks, VSKNN / SR beat GRU4Rec / NARM / SR-GNN by 25–100 % relative.
- STAN / VSTAN (https://arxiv.org/pdf/1803.09587): exponential time decays, IDF, and neighbours from recent sessions.
- OTTO co-visitation with time weighting.

### Batch 3: challenge writeups

| Writeup | Cold-user technique |
|---|---|
| :D | Slate-normalised count of the article in all impressions in the [−11, −1] min window |
| FeatureSalad | "Endorsement" (recent in-view appearances) |
| RecSys 2023 | Previous-week count encoding beats previous-day and all-history |
| ChAT 2020 (https://ceur-ws.org/Vol-2661/paper2.pdf) | Context-id proxy and CatBoost EB target encoding for no-history users |

### Merged cold-user ranking

1. Short-window, slate-normalised exposure counts, including eval slates. **CLOSED here by R168.**
2. A cold-segment LightGBM on users with history ≤ 2. **= R184.**
3. Time-decayed transition from the last click, with IDF.
4. ALS fold-in for users with n ≤ 2.
5. Explicit thin-user covariates and EB shrinkage with a fitted κ.
6. DropoutNet-style history dropout.

Skip: meta-learning and GNN.
