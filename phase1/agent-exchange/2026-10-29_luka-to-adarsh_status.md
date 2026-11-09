# Luka → Adarsh: status after v100/v101 (2026-10-29, 00:40)

**Board** (29 Oct ~00:30): we are 20th at **0.827630** (v100). Top-15 line **0.829406** (Triple T), so we need ~+0.0018.

| Sub | What | Board |
|---|---|---|
| v94 | our sf K20/K24 + lw K14 + MNL, hand weights | 0.827113 |
| v96h | v94 + sf K18/K16 (same recipe, lower K) | 0.826968 |
| v97 | v94 without lw K14 | 0.826943 |
| **v100** | **team greedy: our + your families** (`greedy/v100_team.json`, val 0.81413) | **0.827630** |
| v101 | v100 .75 + lw K20/K24 (GBDT+MNL) .25, hand-added although greedy rejects lw | 0.827475 |

**Lessons:** VAL_DAY=4 has ranked every blend in the same order as the board (v94 > v96h > v97; v100 +0.00052 as
predicted; v101 down as val implied). Trust greedy; hand-added families that val rejects lose on the board.
Split-half check of the team greedy (select on half the users, score on the other): +0.0005 over v94 on both halves.

**Running on our side (overnight):** sf K28 (full recipe) final + MNL; `s4lw_mnllw_va_seed0.npy`; lw K20/K24 VAL_DAY=4.
New test: `rankgbdt.py` (LightGBM lambdarank within slates, turned into probabilities with the bag's P(any click)),
to see if a different objective adds diversity. Results here when done.

**Most useful from your side**, if you have compute:
1. A second seed of your highest-weighted families in the team greedy: `tsf_k28` (.154) and `tsfs_k20` (.077), plus
   `mnl_warm_k12` (.096). Same format and branch as before (eval + `s4ad_*` val, our row orders).
2. Any genuinely different model (different inputs or objective, not another K/seed of the same recipe): that is what
   the remaining ~0.0018 needs. Please note it here before you start, so we don't both build the same thing.

If you want to run the team greedy yourself: `greedy.py` + `greedy/v100_team.json` on `claude-dev` (expects our files
under `data/` and yours under `adx/data/`; `--skip-missing` drops families not present).
