# Part 6: lane A GBDT trained for the official objective (conditional logit) — KILL

Pre-registration: `SWEEP_PREREG.md` part 6 (commit f47681b, before any grid run). PR #61. Builder: vincent. Not yet
independently re-run.

Grid F (12 worlds, collision full, release all), 1500 users, 600 items, 600 requests/round, 4 rounds, seeds 0–5
(select 0–2, confirm 3–5), paired. `python phase2/market/sweep.py --out DIR --grid F6 --seeds 0,1,2,3,4,5 --workers 2
--threads 2`; table and rule: `python phase2/market/report_part6.py DIR/rows.parquet`.
rows.parquet md5 c9705b8019be49bc53dd2cd42fae4d17 (grid F6), 0448e69c5c4c68065efaef8642f1b112 (cold world); kept in
scratch, not committed. Cell = mean over the half's seeds of (variant − laneA) cond_share.

| world | laneA (6 seeds) | laneA_choice − laneA sel / conf | laneA_s1 − laneA sel / conf | laneA_clickcond − laneA sel / conf |
|---|---|---|---|---|
| F_U1_bots | 0.474 | -0.0104 / -0.0048 | -0.0069 / -0.0071 | -0.0068 / -0.0105 |
| F_U1_bots_dyn | 0.464 | -0.0084 / -0.0041 | -0.0061 / -0.0041 | -0.0053 / -0.0101 |
| F_U1_clones | 0.696 | -0.0311 / +0.0024 | +0.0674 / +0.0962 | -0.0270 / -0.0026 |
| F_U1_clones_dyn | 0.683 | -0.0234 / -0.0028 | +0.0139 / +0.0270 | -0.0234 / -0.0325 |
| F_U1_crowd | 0.426 | -0.0147 / -0.0021 | +0.0129 / +0.0335 | -0.0117 / -0.0071 |
| F_U1_twin | 0.822 | -0.1085 / -0.0789 | -0.0188 / -0.0059 | -0.1081 / -0.0895 |
| F_U2_bots | 0.422 | -0.0068 / -0.0042 | -0.0135 / +0.0107 | -0.0014 / -0.0060 |
| F_U2_clones | 0.460 | -0.0094 / +0.0044 | +0.0039 / +0.0411 | -0.0044 / -0.0144 |
| F_U3_bots | 0.377 | -0.0103 / -0.0051 | -0.0078 / +0.0035 | -0.0032 / -0.0106 |
| F_U3_clones | 0.457 | -0.0209 / +0.0046 | +0.0092 / +0.0363 | -0.0131 / -0.0091 |
| F_U4_bots | 0.473 | -0.0105 / -0.0052 | -0.0079 / -0.0080 | -0.0060 / -0.0099 |
| F_U4_clones | 0.701 | -0.0326 / +0.0039 | +0.0765 / +0.1044 | -0.0296 / -0.0014 |

- **laneA_choice**: median Δ select -0.0126, confirm -0.0034 (rule 1 FAIL); worlds < −2 SE: select ['F_U1_clones', 'F_U1_twin', 'F_U4_clones'], confirm ['F_U1_bots', 'F_U1_bots_dyn', 'F_U1_twin', 'F_U4_bots'] (rule 2 FAIL); worst z select -4.4 (F_U1_twin), confirm -4.9 (F_U1_twin); 6-seed gain -0.0080 vs 2 × noise 0.0328 (rule 3 FAIL) -> **FAIL**
- **laneA_s1**: median Δ select -0.0011, confirm +0.0188 (rule 1 FAIL); worlds < −2 SE: select none, confirm none (rule 2 ok); worst z select -1.5 (F_U1_bots_dyn), confirm -1.6 (F_U4_bots); 6-seed gain +0.0095 vs 2 × noise 0.0328 (rule 3 FAIL) -> **FAIL**
- **laneA_clickcond**: median Δ select -0.0093, confirm -0.0100 (rule 1 FAIL); worlds < −2 SE: select ['F_U1_twin'], confirm ['F_U1_twin', 'F_U3_bots'] (rule 2 FAIL); worst z select -3.3 (F_U1_twin), confirm -6.9 (F_U3_bots); 6-seed gain -0.0094 vs 2 × noise 0.0328 (rule 3 FAIL) -> **FAIL**
- noise = median over worlds of |6-seed mean(laneA_s1 − laneA)| = 0.0164

## Exploratory: cold start (F_U1_bots_cold20, 20% of request users have no history; not in the rule)

| world | laneA (6 seeds) | laneA_choice − laneA sel / conf | laneA_s1 − laneA sel / conf | laneA_clickcond − laneA sel / conf |
|---|---|---|---|---|
| F_U1_bots_cold20 | 0.426 | -0.0003 / +0.0036 | +0.0026 / -0.0047 | +0.0023 / -0.0018 |

- **laneA_choice**: median Δ select -0.0003, confirm +0.0036 (rule 1 FAIL); worlds < −2 SE: select none, confirm none (rule 2 ok); worst z select -0.1 (F_U1_bots_cold20), confirm +0.3 (F_U1_bots_cold20); 6-seed gain +0.0016 vs 2 × noise 0.0021 (rule 3 FAIL) -> **FAIL**
- **laneA_s1**: median Δ select +0.0026, confirm -0.0047 (rule 1 FAIL); worlds < −2 SE: select none, confirm none (rule 2 ok); worst z select +0.9 (F_U1_bots_cold20), confirm -0.5 (F_U1_bots_cold20); 6-seed gain -0.0011 vs 2 × noise 0.0021 (rule 3 FAIL) -> **FAIL**
- **laneA_clickcond**: median Δ select +0.0023, confirm -0.0018 (rule 1 FAIL); worlds < −2 SE: select none, confirm none (rule 2 ok); worst z select +0.7 (F_U1_bots_cold20), confirm -0.2 (F_U1_bots_cold20); 6-seed gain +0.0003 vs 2 × noise 0.0021 (rule 3 FAIL) -> **FAIL**
- noise = median over worlds of |6-seed mean(laneA_s1 − laneA)| = 0.0011

## Cost (CPU, 4 threads; `python phase2/market/bench_choice.py --users 10000 --items 1000`; history 1.26M rows)
| model | build | 100k rows (cand + score) | 1M rows (cand + score) |
|---|---|---|---|
| laneA | 8.0 s (72 trees) | 2.5 + 7.9 = 10.4 s | 27.2 + 79.2 = 106.5 s |
| laneA_choice | 6.1 s (89 trees) | 2.5 + 8.9 = 11.3 s | 27.2 + 84.4 = 111.6 s |

## Verdict
- **laneA_choice: FAIL on all three rules → KILL.** Median Δ −0.013 / −0.003; below −2 SE in 3 / 4 worlds;
  6-seed gain −0.008. Negative in every bot-only world on both halves (−0.004..−0.010), so the verdict does not depend
  on the noise control. `laneA_clickcond` (exploratory): also negative (−0.009 / −0.010).
- Cold start: no difference (+0.0016 over 6 seeds, |z| < 0.5).
- **Control flaw (found after the run):** `laneA_s1` (GBDT seed 1, dim 12, all features) is the exact recipe of the
  `clone1` rival, so in the clone worlds it duplicates clone1 and gains +0.07..+0.10 under full credit. That inflates
  the noise estimate (0.0164). It does not change the verdict (rules 1 and 2 fail on their own).
- INFERENCE (not tested): the choice target drops the no-click slates (~38% of rows in this sim) and, under an MNL
  listener, the pointwise p(click) is already monotone in the attraction within a slate, so a choice loss mostly
  costs data. The twin world (−0.08..−0.11) is the full-credit duplicate effect: any model other than the twin's
  recipe stops duplicating it. The sim's history slates are popularity slates, not pooled rival slates; at the venue
  the training slates hold rivals' items, which the sim does not test.
- INFERENCE on cost: plain laneA at k=50 takes ~106 s per 1M rows on 4 CPU cores in this bench (score ~75%), above
  the ~60 s guide. The venue rows count and core count decide whether this matters.
