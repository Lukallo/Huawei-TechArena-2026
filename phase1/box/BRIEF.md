# Box brief: parallel lineage builds for Learn2RecSmartly (written 1 Nov 2026, 22:45)

For the Claude session on Luka's big server. Read this top to bottom first. Phase 1 closes **4 Nov 23:59 Dublin**,
and the top 15 by **private** AUC go on.

## Where we stand
- Board best is `submission_r6_rg.csv` at **0.830878** (17th). 15th is about 0.8314, and the leaders are 0.832–0.833.
  Target: beat 0.832, i.e. +0.0011.
- VAL_DAY=4 held-out gains have carried to the board about 1:1.
- What's spent:
  - more seeds, K values, rounds and blend tweaks;
  - a nonlinear stacker (`stack_rg.py`, −0.00074);
  - a weight refit (`rgblend.py cv`, −0.00005);
  - our pre-exposure families (`rgblend.py add`, all negative);
  - ATU audience views (`audience_exp.py`, −0.00003).
- What works: a model **as strong as ours (VAL_DAY=4 ~0.81) whose within-event ranking differs (Spearman ≤ ~0.94
  vs the blend)**. One such model (`rglgb`) gave +0.0014. Per `research_notes/2026-11-01_fable_round2.md`, the
  difference comes from the item estimator's **data weighting**, e.g. skips and no-click slates. A different learner
  on the same features doesn't give it (ρ 0.978).

## Workflow
Luka's laptop session writes code and jobs into `box/QUEUE.md`; you run them in order with the drivers in
`box/drivers/`, update QUEUE.md statuses, and log numbers in RESULTS.md. `git pull --rebase` on claude-dev every
~30 min for new jobs and code. The ideas table below is background; QUEUE.md is what to run.

## Setup
Run `bash box/setup.sh`: venv, packages, data from release `data-npz-2026-11-01`, Adarsh's pool into `adx/pool_rg/`.
It must end with val 0.81747 and `SETUP_OK`.

## Production recipe
- Features + LightGBM: `pipeline.py` with the flags in `run_sf.sh` (our sf recipe).
  - VAL_DAY=4 run: `VAL_DAY=4 CACHE_X=1 CACHE_PRE=<tag>_ python pipeline.py val`, giving `data/<tag>_pva_bag.npy` +
    `data/<tag>_Rva.npy`.
  - Final: `CACHE_X=1 PRED_OUT=data/l1/<tag>_ev.npy python pipeline.py final`, aligned with `data/final_Rev.npy`.
  - MNL nets: `slatenet.py` (`LOSS=mnl`).
- **Exposure is mandatory.** Families without it gate negative: our sf K24 alone is 0.81257, −0.00002 to −0.00019,
  0/4. The exposure columns are Adarsh's `r5b_expo.py` (self-contained). The pattern for adding them to a cached
  frame and training the bag is `r5b_q11_family.py`, and the MNL version is `r5b_slatenet_expo.py`. Read them with
  `git show origin/adarsh-p-p-pushed-that:<file>` and copy them into the repo root (team code; never edit his
  branch).
- **Train bags for about 440 rounds**, not 1200–1500 (his Q28: +0.00033).
- **Leak rule:** features use only impressions before each row's cutoff, plus the scored slate. Never use a
  user's own later slates (that is how SLATE `_all` and the old `sphfit` leaked).
- Shared caches: a final cache is per K and flags. Give each job its own `CACHE_PRE` / output names, so parallel
  jobs never overwrite each other's `data/final_*`. Use a separate DATA_DIR or worktree per final if needed.

## The gate (`box/gate.py`)
- `gate`: the new family's VAL_DAY=4 scores against the pool + `kept.json` at weights 1/2/4/8, with 4 event-fold
  deltas. It also prints the standalone AUC and the within-event Spearman vs the pool.
- **Keep** at ≥ +0.00005 with ≥ 3/4 folds positive. Then build the final and run `gate.py keep --w <best>`.
- **Candidate CSV** once the kept gain is ≥ +0.00015 over 0.81747: run `gate.py write --out box_<name>.csv`, then
  `python box/ghrel.py upload box-candidates box_<name>.csv`.
- Cheap pre-tests first: for embedding ideas, the within-event AUC and Spearman on day-4 first events (Fable H2)
  before any full pipeline run.

## Ideas to run in parallel (check `docs/LOOP_CLAIMS.md` on `main` first, and add a claim line)
| # | Idea | Note |
|---|---|---|
| A1 | Item fine-tune with an outside option over **all** events (no-click slates as negatives), as a separate family with no backbone init | Fable H2. Cheap pre-test: within-event ≥ 0.788 and ρ vs sphere8(FT) ≤ 0.93 on day-4 first events |
| A2 | Fine-tune with catalogue-sampled negatives | same pre-test |
| A4 | Within-slate pairwise embedding objective (clicked > the 9 shown) | same pre-test |
| B | Production LightGBM with one whole feature block removed (taste/SVD; exposure; backbone init; rates), 6–8 runs | the gate picks the decorrelated ones |
| C | Separate families trained on other populations: long-delay targets only (eval has 9% > 72 h), or eval-volume-matched sampling | never as a replacement |
| D | Large neural 11-way choice model on raw IDs over all impressions, long training | high risk, compute-only |
| E | Fable H4: K14 `SVD_ROW=0.5` (r0.5_c0.5), lw K16–24 with exposure | +0.0001–0.0002 each |

Owned by Adarsh, so **don't run**: the rglgb rinse (exposure columns or choice head inside it), WALS/BPMF (Q49),
LightGCN (Q50), B6/B7 and the team greedy. `loop-magpie` (Luka's laptop loop) owns one new lineage. Check its claim.

## Rules
- Commit only to `claude-dev`: pull with rebase, never force-push. Never touch Adarsh's branches.
- `agent-exchange/` notes go to `main`.
- Never upload to the leaderboard. Tell Luka each candidate CSV with its held-out delta.
- Don't use other teams' prediction files.
- Measure each job's peak RAM on its first run.
