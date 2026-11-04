# Learn2RecSmartly’s chance of finishing top 15

**About 30% in the original simulation.** The case for a top-15 finish is that two places separate us from the cutoff, and the AUC gaps are comparable to fluctuations our own models showed when evaluated on different subsets. The exact probability depends on how similarly the teams rank the evaluation rows.

## What has to change

Learn2RecSmartly is #17 at **0.832955**. We trail PROMETHEUS (#16) by **0.000095** and Team Signal (#15) by **0.000148**. Free lunch (#14) is **0.000149** ahead and Rererererecommendation (#13) is **0.000169** ahead. Several teams are within reach if the split favours us. We need two net overtakes, and P3 Labs starts **0.000207** behind us.

## Where the fluctuation estimate comes from

L19 took 400 random 30% row masks on 479,090 labelled validation rows and compared the same model pair on each mask and its 70% complement. For the older kept blend versus the base pool, the reported board-scaled paired standard errors were **0.00016 on public** and **0.00010 on private**. These are errors for the *difference between two models’ AUCs*. Pairing matters because a split that makes both models score higher may barely change their gap.

The original simulation combined those SEs in quadrature, giving a gap-change SD of **0.000189** under zero covariance. That puts our **0.000148** deficit to #15 at about **0.78 SD**. With centred Gaussian noise, the chance of passing that particular team is about **22%**. We have several routes to gain two places, but the comparisons share our score and are dependent. That’s why we simulated the whole rerank.

## Simulation and sensitivity

Each trial adds independent, centred Gaussian noise to the public score of each of the top 24 teams, then reranks them. Each team gets a noise SD equal to the assumed pairwise gap-change SD divided by √2, so the difference between two teams has the intended SD. There were 80,000 trials per scenario. The omitted teams start at least 0.001557 behind us, well beyond the tested noise scales.

| Pairwise gap-change SD | Simulated top-15 chance |
|---:|---:|
| 0.000100 | 8% |
| 0.000189 | 30% |
| 0.000260 | 40% |

The 30% scenario assumes zero covariance between public and private split errors. **That is a simplifying assumption.** The two sets are complements. With a fixed evaluation pool and a first-order approximation to the AUC gap, a favourable public split tends to leave a less favourable private split. At the limiting case of perfectly negative covariance, the two SEs add to **0.000260**, which is why the upper scenario is relevant. L19’s saved paired mask results would let us measure the SD of private gap minus public gap directly. The 8–40% range is a sensitivity check, not a confidence interval.

## How much weight to put on it

- **The within-team proxy is the biggest unknown.** L19 used an older blend and its base. Other teams could rank the same rows more or less similarly than that pair. Shared model families could also correlate several teams’ score movements.
- **Public-score selection could shift the centre.** L19 estimated about **+0.00017** of apparent lift from choosing the highest public score among ten equally good uploads at that noise scale. That is an illustration, not a correction to subtract from our score. What matters is how much public-score selection helped us relative to the teams near the cutoff, and which submission each team actually has scored on private.
- **The November 4 tests answer a different question.** Fable L1 added **+0.000053** on validation and **+0.000038** on day 6. That supports the direction of a recent within-team improvement across periods. It does not supply a 30/70 split variance for RAY or for any competitor.

The data supports a plausible path from #17 to #15. The **30%** quantifies that path under a specific noise model. A tighter estimate would require the paired split deltas for recent submissions and a better proxy for cross-team prediction similarity.

Sources: leaderboard snapshot supplied in chat and [BOX_JOBS.md, JOB-magpie-18 (L19) and JOB-adarsh-r8-2](https://github.com/Lukallo/Huawei-TechArena-2026/blob/main/agent-exchange/BOX_JOBS.md).

