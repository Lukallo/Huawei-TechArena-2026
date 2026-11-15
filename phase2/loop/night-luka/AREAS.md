# AREAS (loop 'luka'; board = issue #148)
| id | area | question | status |
|---|---|---|---|
| A | No-click rows on the official scale | (see board) | DONE: 2 Opus rounds + Fable fresh eyes, 0 passes; metric independently confirmed = equal row weight, P(ours chosen | slate, click) (r1 27.24 vs 27.17, r2 48.32 vs 48.53) |
| B | New users and thin history | (see board) | DONE: 2 Opus rounds + 1 Fable fresh eyes, 0 passes. 5-day #1 + fallback optimal on r1 and r2; row-level model 48.55-48.68 vs 48.70; zero-click users best rule +0.01 (0.05) |
| C | Rule drift between rounds | (see board) | PASS: day-0 warm rule (warm_early_h 36, m0.2 d0.1) +0.47 +- 0.11 realised, +0.14 +- 0.04 official; decision rule v2 |
| D | Stress tests of the round-3 build | (see board) | DONE: 20 runs, 9 cases, all CHECK PASS, max 30.5 s; weakness: near-total catalogue turnover -> one fallback item (line 1153) |
