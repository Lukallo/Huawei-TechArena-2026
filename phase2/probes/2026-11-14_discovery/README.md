# Discovery run, 14 Nov 2026 (round-1 data): probe scripts and outputs

Coordinator: Adarsh. Brief: `COMMON.md` (also `coord/notes/2026-11-14_adarsh-to-agents_discovery-common-brief.md`).
Summary: `coord/notes/2026-11-14_adarsh-to-team_discovery-run-1.md`.

| folder | agent | model | result |
|---|---|---|---|
| `bomb1/` | the listener | Fable | #91: selectivity rises with user rank (click rate 0.553 → 0.124); rank-weighted CTR +0.016 ± 0.005 |
| `bomb2/` | the game | Fable | #90: past click re-shown is chosen 0.66 vs 0.39 expected (n 68); pooled-slate simulation `h1_sim*.py` |
| `lever/` | lane A levers | Opus | #89: time-decayed CTR (tau 48 h) +0.0075 ± 0.0018 AUC in the lane A blend |

Run from the repo root, e.g. `python phase2/probes/2026-11-14_discovery/lever/lever1b_decay.py`. Each `.out` is the
output from the discovery machine. `bomb1/h2.out` holds a mis-parameterised free-scale MNL run: ignore it.
Some scripts read `.npy` caches written by earlier scripts in the same folder; re-run in name order if one is missing.
