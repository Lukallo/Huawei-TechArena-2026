# Fastest-wins market check (raw output)

Command: `N_THREADS=2 POLARS_MAX_THREADS=2 python venue_breaktests/fastest_market_check.py <market-v3 @ 4350eb9c> 0,1 C_U1_bots_fastest,C_U1_clones_fastest,C_U2_bots_fastest`

First run 9 Nov ~20:10 UTC (terminal only, quoted in ops #4 comment 6750375777); re-run 10 Nov 03:1x UTC for this file, identical numbers (deterministic). 2000 users, 1000 items, 1000 requests, 4 rounds, seeds 0-1. share = our expected share, mean over 4 rounds; collide_r4 = share of our offers colliding with a rival in round 4. baseline = re-offer last click (venue `r1 --fast`), popular_r0 = most-clicked item of the last 2 days for everyone (venue `r0`). Latencies: sweep.py's (baseline 0.1, lane A 2.0, popular 0.1).

```
[offer] GBDT rows 111,010 (train 73,530 / early-stop 37,480), ctr 0.062, features 15 (1s)
/tmp/claude-0/-home-user-Huawei-TechArena-2026/d7ea8dff-f678-50a4-bd26-15c4dcba6b75/scratchpad/la/vmhome/venue_work/venv/lib/python3.13/site-packages/lightgbm/basic.py:2515: UserWarning: Overriding the parameters from Reference Dataset.
  _log_warning("Overriding the parameters from Reference Dataset.")
[gbdt] lgb on cpu: best_iter 50 in 2s
[offer] fit done in 3s; best_iter 50
C_U1_bots_fastest 0 laneA_mask 0.4051
C_U1_bots_fastest 0 baseline 0.4041
C_U1_bots_fastest 0 popular_r0 0.0869
[offer] GBDT rows 106,070 (train 70,990 / early-stop 35,080), ctr 0.063, features 15 (1s)
[gbdt] lgb on cpu: best_iter 56 in 1s
[offer] fit done in 2s; best_iter 56
C_U1_bots_fastest 1 laneA_mask 0.409
C_U1_bots_fastest 1 baseline 0.4038
C_U1_bots_fastest 1 popular_r0 0.0893
[offer] GBDT rows 111,010 (train 73,530 / early-stop 37,480), ctr 0.062, features 15 (1s)
[gbdt] lgb on cpu: best_iter 50 in 1s
[offer] fit done in 2s; best_iter 50
[offer] GBDT rows 111,010 (train 73,530 / early-stop 37,480), ctr 0.062, features 15 (1s)
[gbdt] lgb on cpu: best_iter 25 in 1s
[offer] fit done in 2s; best_iter 25
[offer] GBDT rows 111,010 (train 73,530 / early-stop 37,480), ctr 0.062, features 12 (1s)
[gbdt] lgb on cpu: best_iter 28 in 1s
[offer] fit done in 2s; best_iter 28
C_U1_clones_fastest 0 laneA_mask 0.3295
C_U1_clones_fastest 0 baseline 0.5123
C_U1_clones_fastest 0 popular_r0 0.0953
[offer] GBDT rows 106,070 (train 70,990 / early-stop 35,080), ctr 0.063, features 15 (1s)
[gbdt] lgb on cpu: best_iter 56 in 1s
[offer] fit done in 2s; best_iter 56
[offer] GBDT rows 106,070 (train 70,990 / early-stop 35,080), ctr 0.063, features 15 (1s)
[gbdt] lgb on cpu: best_iter 42 in 1s
[offer] fit done in 2s; best_iter 42
[offer] GBDT rows 106,070 (train 70,990 / early-stop 35,080), ctr 0.063, features 12 (1s)
[gbdt] lgb on cpu: best_iter 10 in 1s
[offer] fit done in 1s; best_iter 10
C_U1_clones_fastest 1 laneA_mask 0.3455
C_U1_clones_fastest 1 baseline 0.6394
C_U1_clones_fastest 1 popular_r0 0.1136
[offer] GBDT rows 111,010 (train 73,530 / early-stop 37,480), ctr 0.062, features 15 (1s)
[gbdt] lgb on cpu: best_iter 50 in 1s
[offer] fit done in 2s; best_iter 50
C_U2_bots_fastest 0 laneA_mask 0.6142
C_U2_bots_fastest 0 baseline 0.6209
C_U2_bots_fastest 0 popular_r0 0.0566
[offer] GBDT rows 106,070 (train 70,990 / early-stop 35,080), ctr 0.063, features 15 (1s)
[gbdt] lgb on cpu: best_iter 56 in 1s
[offer] fit done in 2s; best_iter 56
C_U2_bots_fastest 1 laneA_mask 0.6248
C_U2_bots_fastest 1 baseline 0.6118
C_U2_bots_fastest 1 popular_r0 0.0633
shape: (9, 4)
┌─────────────────────┬────────────┬────────┬────────────┐
│ world               ┆ policy     ┆ share  ┆ collide_r4 │
│ ---                 ┆ ---        ┆ ---    ┆ ---        │
│ str                 ┆ str        ┆ f64    ┆ f64        │
╞═════════════════════╪════════════╪════════╪════════════╡
│ C_U1_bots_fastest   ┆ baseline   ┆ 0.4039 ┆ 0.07       │
│ C_U1_bots_fastest   ┆ laneA_mask ┆ 0.407  ┆ 0.11       │
│ C_U1_bots_fastest   ┆ popular_r0 ┆ 0.0881 ┆ 0.77       │
│ C_U1_clones_fastest ┆ baseline   ┆ 0.5759 ┆ 0.77       │
│ C_U1_clones_fastest ┆ laneA_mask ┆ 0.3375 ┆ 0.56       │
│ C_U1_clones_fastest ┆ popular_r0 ┆ 0.1044 ┆ 0.04       │
│ C_U2_bots_fastest   ┆ baseline   ┆ 0.6163 ┆ 0.04       │
│ C_U2_bots_fastest   ┆ laneA_mask ┆ 0.6195 ┆ 0.08       │
│ C_U2_bots_fastest   ┆ popular_r0 ┆ 0.0599 ┆ 0.61       │
└─────────────────────┴────────────┴────────┴────────────┘
```
