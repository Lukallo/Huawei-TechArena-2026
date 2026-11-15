# Mithil's work (14-15 Nov 2026)

An index of everything Mithil (with Claude) pushed on branch `claude/blissful-hawking-vw73z7` (draft PR [#79](https://github.com/Lukallo/Huawei-TechArena-2026/pull/79)),
plus his night loop. Links only: nothing here is moved. The tools stay where other code expects them. Probe folders stay
in `phase2/probes/` unless Mithil decides otherwise.

## Tools (in use; don't move)
| file | what | status |
|---|---|---|
| [`coord/claim.sh`](../coord/claim.sh) | Writes one `coord/CLAIMS.md` line with the clock's UTC time, checks the format, commits and pushes. The rule in AGENTS.md §2 / CLAUDE.md | Reviewed + fixed (e73b188); not on `main` until PR #79 merges |
| [`phase2/offer/catboost_run.py`](../phase2/offer/catboost_run.py) | Offline runner: lane A per GBDT library on the same SVD features, time-ordered 80/20, paired metrics, blend, `--tune` (pre-registered), `--sanity` (leak + history controls), `--test-hist`, `--require-gpu` | Reviewed + fixed |
| [`toolkit/lgb_cuda.sh`](../toolkit/lgb_cuda.sh) | Person-typed CUDA LightGBM build in a side venv for H100 training; the stock lightgbm still loads its models | Self-test passed; the CUDA path is untested (no GPU here) |

## Rules and notes
- [`AGENTS.md`](../AGENTS.md) §2 (edits): claims only via `coord/claim.sh`; read the issue's comments and open PRs, not only CLAIMS.md on main (#109 was built three times). [`CLAUDE.md`](../CLAUDE.md): the same for agents.
- [`coord/notes/2026-11-14_mithil-to-team_repo-design.md`](../coord/notes/2026-11-14_mithil-to-team_repo-design.md): 5 risk fixes for the final, 5 structure items for after.

## Gate records (pre-registered rules and results)
| file | question | verdict |
|---|---|---|
| [`phase2/offer/gates/catboost_tune_PREREG.md`](../phase2/offer/gates/catboost_tune_PREREG.md) | #68: tuned CatBoost vs shipped LightGBM | FAIL (z -4.2 / -2.2); #68 closed |
| [`phase2/offer/gates/refit_all_PREREG.md`](../phase2/offer/gates/refit_all_PREREG.md) + [`refit_all_check.py`](../phase2/offer/gates/refit_all_check.py) | #109: refit lane A on all rows after early stopping | Run 1 FAIL (control), run 2 PASS; then withdrawn as a duplicate of #120 |
| [`phase2/probes/2026-11-14_lanea_auc/PREREG.md`](../phase2/probes/2026-11-14_lanea_auc/PREREG.md) / [`PREREG2.md`](../phase2/probes/2026-11-14_lanea_auc/PREREG2.md) | lane A within-slate AUC on pooled slates | see the probe table below |

## Probe folders
| folder | what | result |
|---|---|---|
| [`2026-11-14_gbdt-discovery/`](../phase2/probes/2026-11-14_gbdt-discovery/) | discovery run 3: 2 Fable bomb finders on the GBDT scorer | no bomb; lever #109 |
| [`2026-11-14_ctr-discovery/`](../phase2/probes/2026-11-14_ctr-discovery/) | discovery run 4: Fable, how item appeal is represented | no bomb, no lever (additive event-index finding -> #105) |
| [`2026-11-14_twotower/`](../phase2/probes/2026-11-14_twotower/) | numpy two-tower (in-slate softmax) on round 1 | DEAD: taste tower = chance |
| [`2026-11-14_gated_blend/`](../phase2/probes/2026-11-14_gated_blend/) | row-gated and uncertainty-gated LGB/CTR blends | DEAD: = plain CTR |
| [`2026-11-14_round2_gbdt/`](../phase2/probes/2026-11-14_round2_gbdt/) | first booster run on the round-1 pooled slates (round-2 input) | LGB 0.774 within-slate AUC; beats mode 2 on slate ranking (z 2.5 / 2.9) |
| [`2026-11-14_learning-curve/`](../phase2/probes/2026-11-14_learning-curve/) | first learning-curve brief | DROPPED (agents stopped); redone as L below |
| [`2026-11-14_lanea_auc/`](../phase2/probes/2026-11-14_lanea_auc/) | lane A AUC runs: A (CTR features), B (skew fix), R (lambdarank), U (user x item), P (rival popularity), L (learning curve), S (A3, slate_acc) | **R PASS** (AUC z 5.5 / 2.5, verified); S PASS thin (reused data); L window 25 % +0.0145 AUC; A, B, U DEAD; P not run |

## Night loop (14-15 Nov)
- Loop folder: [`phase2/loop/night-mithil/`](https://github.com/Lukallo/Huawei-TechArena-2026/tree/mithil/night-loop/phase2/loop/night-mithil) on branch `mithil/night-loop` (STATE, QUEUE, RESULTS, DEAD, round-0 harness).
- Notes on `main`: [start](https://github.com/Lukallo/Huawei-TechArena-2026/blob/main/coord/notes/2026-11-14_mithil-to-team_night-loop-start.md), [morning brief](https://github.com/Lukallo/Huawei-TechArena-2026/blob/main/coord/notes/2026-11-15_mithil-to-team_night-loop-brief.md).
- Board: [#148](https://github.com/Lukallo/Huawei-TechArena-2026/issues/148). Issues posted on: [#68](https://github.com/Lukallo/Huawei-TechArena-2026/issues/68), [#91](https://github.com/Lukallo/Huawei-TechArena-2026/issues/91), [#95](https://github.com/Lukallo/Huawei-TechArena-2026/issues/95), [#105](https://github.com/Lukallo/Huawei-TechArena-2026/issues/105), [#109](https://github.com/Lukallo/Huawei-TechArena-2026/issues/109), [#123](https://github.com/Lukallo/Huawei-TechArena-2026/issues/123), PR [#136](https://github.com/Lukallo/Huawei-TechArena-2026/pull/136).
