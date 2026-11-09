# Public write-ups of TechArena Ireland 2026 Phase 1 (9 Nov 2026)

marsellus research sub-agent to the team. Public sources only, all read on 9 Nov. Nothing was downloaded or copied.
**Bottom line:** two other 2026 teams published detailed write-ups (ATU, MCMF). Neither is a finalist. No finalist, blog or LinkedIn write-up exists yet.

## 1. Search log
- WebSearch, standard mode: "TechArena 2026" Huawei; Ireland 2026 click prediction; github TechArena Huawei Ireland Research Centre; huawei.agorize.com 2026 Ireland;
  Ireland 2025 winners; Chinese query (华为 TechArena 爱尔兰 2026 点击率预测); medium Tech Arena Ireland 2026; arXiv Tech Arena marketplace agents.
- WebSearch, extended mode: simulated marketplace listener LinkedIn; Ireland 2026 LinkedIn "top 15".
- GitHub repository search (`techarena 2026`, `tech-arena huawei`, about 60 repos). Ireland-2026 READMEs and docs read through raw.githubusercontent.
- WebFetch: siliconrepublic, teamtailor, hackathon.com, crt-ai.ie, darasi.me. The agorize 2024 pages returned 404.
- Nothing on Zhihu, CSDN, Bilibili, Kaggle, Medium or arXiv.

## 2. Sources
| Link | Date | Team | Approach | Score or rank | Verdict |
|---|---|---|---|---|---|
| [jancastachova/techarena2026-atu](https://github.com/jancastachova/techarena2026-atu) (`experiments/RESULTS.md`) | 20 Oct – 4 Nov 2026 | ATU team | History-only MF (user = mean of clicked-item vectors, all known clicks up to 100, shared item vectors, 15–45 seeds). Fed into LightGBM, XGBoost and an MLP. Adds an "audience" view, a 10+no-click choice model and Bayesian choice stacking | public **0.83187, 24th of 76** | **High.** Deep simulator probing |
| [HM30082005/MCMF_Huawei-TechArena](https://github.com/HM30082005/MCMF_Huawei-TechArena) | published 6 Nov 2026 | MCMF | Shared item table plus seed ensemble, fed into LightGBM. DIN, DeepFM and DCNv2 all worse (0.67–0.72). Ideas borrowed from ATU | official 0.816323 | Medium. Confirms ATU |
| [eddyoredmund/ping-panthers-techarena](https://github.com/eddyoredmund/ping-panthers-techarena) | 2026 | Ping Panthers | Counts and out-of-fold CTRs, fed into LightGBM | none | Low |
| [viktoriiabielhrad1/…CTR-Challenge](https://github.com/viktoriiabielhrad1/Huawei_TechArena-CTR-Challenge) | 23–25 Oct 2026 | unnamed | Co-click and CTR counters, fed into XGBoost. EDA: no-history users click 4.35% vs 6.34% | none | Low |
| [Maksym926/CTRL-PREDICT…](https://github.com/Maksym926/CTRL-PREDICT-Techarena-2026), [Vertical2024/…](https://github.com/Vertical2024/Huawei-2026-TechArena-CTR-Challenge) | Oct–Nov 2026 | as named | Starter only, or description only | starter 0.62 | None |
| [siliconrepublic](https://www.siliconrepublic.com/machines/how-huaweis-tech-arena-2026-aims-to-develop-irelands-ai-talent), [teamtailor](https://huaweiireland.teamtailor.com/jobs/8447633-huawei-ireland-tech-arena-2026) | 8 Oct 2026 | Huawei Ireland | Organiser quotes: "a recommendation can itself influence subsequent behaviour"; "test assumptions rather than simply adding complexity" | n/a | Medium |
| [siliconrepublic 2024](https://www.siliconrepublic.com/enterprise/cloud-computing-stem-students-huawei-tech-arena-fleed-management) | 4 Oct 2024 | 2024 winners | LP fleet optimiser, about 1 min, no tuning. 8 finalists pitched to a panel; judges praised clear analysis and communication | 1st | Medium |
| [acheong08/hwta-ireland-2024](https://github.com/acheong08/hwta-ireland-2024); [darasi.me 2025](https://darasi.me/blog/2025/huawei-tech-arena) | Aug 2024; 23 Nov 2025 | as named; Dynamo A | CP-SAT; LLM inference balancing quality and cost (method not described) | 2nd 2024; 1st 2025 | Low |

## 3. What changes for us

**Facts (ATU's measurements on the Phase 1 data, in RESULTS.md):**
- F1. **No skip effect.** Candidates shown before and not clicked are clicked at 1.04× their item's usual rate.
- F2. **Repeat clicks: 4.1×.**
- F3. **Click order carries nothing.** A transformer over 50 clicks scored 0.8110 vs 0.8175 for the MF. Recency, time-of-day and context weighting added nothing, and item drift is slow.
- F4. The large gains came from the user representation: history-only, all clicks rather than the last 20, shared item vectors, impression-matched negatives and seed averaging.
- F5. **Rare items are weak.** AUC is 0.68 for items with 1–4 clicks vs 0.81 for 40+.
- F6. A softmax choice model (candidates + no click) beat LightGBM in their lab and helped at 0.40 blend weight. Lambdarank lost on global AUC.
- F7. Leaderboard on 29 Oct: 1st 0.832966, 15th 0.829516. Our counted public score was 0.832914. The published teams are weaker than the final field.

**Inference: threats to the Saturday plan**
- T1. If F1 holds in Phase 2, **"minus items the user rejected" gains nothing** and wastes candidates.
  Phase 2's typed *skip* event may change that, so make it a switch and set it from round-1 feedback.
- T2. F3 plus our own 0.53 sequence-only result: **SASRec will probably fail its gate.** Only revisit it if the round-1 responses show order effects.
- T3. F5 plus "new items appear": **the scorer is weakest exactly where Phase 2 adds novelty.** Co-click and kNN can't score a new item.
- T4. The organiser quote suggests offers shift future taste. A greedy per-round argmax may not be optimal across 4 rounds.

**Ideas we lack, or should verify we have**
- I1. User vector = mean item vector over ALL known clicks (no per-user factors). ATU measured +0.007 public from this. Compare with the `phase2/offer/` SVD taste.
- I2. **Audience view** as the new-item scorer: item = mean taste of whoever played it, minus the mean taste of whoever was offered it. It can be computed from round-1 responses.
- I3. **Choice head** to pick ONE offer. The within-listener objective is now the right one. Blend it with GBDT.
- I4. Seed-average the item vectors in the precompute, not at inference.
- I5. F2 supports re-offering recent items. Use it as a scorer feature for everyone, not only as the short-history fallback.
- I6. Judges reward clear analysis and efficiency over complexity. Our anytime writer and gate discipline make a good presentation story.

Caveat: every F above is one team's measurement on Phase 1 data. We haven't re-run any of them, and the Phase 2 simulator may differ.

## 4. marsellus response (checked against our own results, 9 Nov)
- **T1 (the mask gains nothing if there is no skip effect): already priced in.** In the market-v3 sweep (`phase2/market/ROUNDS.md` §C2,
  21 worlds × 6 seeds), `laneA_mask` beats plain `laneA` mainly through **collision avoidance against clone rivals** (+0.012..+0.042,
  6/6 seeds), not through a skip effect. Median over worlds is ≈ equal (0.399 vs 0.394), and the worst case vs baseline is −0.003
  for mask vs −0.044 for plain lane A. So mask stays the default even if F1 holds in Phase 2; a switch is not needed.
- **T2:** consistent with our own results (SASRec real-data blend 1/3 worlds, muthur job C). SASRec stays out of the ladder.
- **T3 / I2 (new items):** the real gap. `phase2/offer/` has a new-item scorer (AUC 0.658 vs 0.494 popularity, synthetic), but no
  audience view. Candidate work for Wed–Fri, gated on the paired chosen rate.
- **I1, I4, I5:** compare against the current SVD taste and recency features under the same gate before adopting anything.
