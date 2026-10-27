# Huawei-TechArena-2026
Idk, the competition we're currently cooking the other teams in?

**Standing (public board, 25 Oct 2026):** 20th of 48 with v68_nn25 = 0.825154. The top 10, which advance, start at 0.827249; #1 is free lunch at 0.832734. Findings and dead ends are in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md); open research directions are issues #4 (has-click), #5 (choice model), #8 (first-event validation split) and #23 (paradigm-shift tests, branch `paradigm-shift-adarsh`). Already ruled out: slates as taste evidence (#3, `docs/SLATE_EVIDENCE.md`) and residual slices (#7).

## Phase 1: click prediction (ROC AUC)

Data files (`train.csv`, `evaluation.csv`) are not in this repo. Put them in the repo root.

### Setup

```
pip install -r requirements.txt                                      # core pipeline
pip install torch --index-url https://download.pytorch.org/whl/cpu   # SlateNet and the other neural scripts
```

### Workflow

| Step | Command | Notes |
|---|---|---|
| Convert CSV to arrays | `python convert.py` | Streams the 7 GB CSV into `data/*.npz` (~1 min) |
| Validate (day 6) | `<flags> python pipeline.py val` | Trains on daily cutoffs, scores each user's first event on day 6. Fast; runs ~0.006 above the leaderboard |
| Validate (eval-like) | `VAL_DAY=4 <flags> python pipeline.py val` | Cutoff day 4, first events over days 4–7. The leaderboard-faithful proxy: tune on this |
| Submission | `<flags> python pipeline.py final` | Writes `submission.csv` |
| SlateNet | `SEED=s python slatenet.py val\|final` | Slate transformer over the cached features: run `pipeline.py` with `CACHE_X=1` first (same `CACHE_PRE`) |
| Blend | `python blend.py val\|final blends/<recipe>.json` | Rank blend from a recipe; `final` writes the submission and a manifest of its inputs |
| Check before uploading | `python verify_sub.py submission.csv --ref <last upload>` | Every INSTRUCTIONS.md format rule, plus rank correlation with a previous file |
| Smoke test | `bash tests/smoke_test.sh` | Whole workflow on a synthetic dataset (`make_synth.py`) in ~2 min; also runs in CI on pull requests |

Run `val` with the same flags as `final`: it then scores exactly the model `final` ships, including the backbone, and with `BAG=1` the bag as well (written to `{CACHE_PRE}pva_bag.npy` with `CACHE_X=1`).

### Production configuration

The LightGBM base model since v22:

```
PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 BAG=1 MF=1 FT=1 EV=1 python pipeline.py final
```

Later submissions are rank blends of such runs plus SlateNet. v39 blends runs with `K_SVD` from 12 to 24 and an SVD-norm variant; v68_nn25 is v39 plus a 0.25 SlateNet weight (`blends/v68_nn25.json`). Blend through `blend.py` so every uploaded file has a recipe and a manifest.

### Flags (environment variables)

Feature switches are on with `=1`. `BAG`, `CACHE_X` and `CACHE_ONLY` are on for any value except `0`.

**Run control**

| Flag | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `data` | Folder with `train/eval/meta.npz` (e.g. the twin or `make_synth.py` data); caches go here too |
| `VAL_DAY` | 6 | Validation cutoff day; targets are the first events in [day, 7). `4` = eval-like split |
| `STEP_H` | 24 | Spacing of the training cutoffs, in hours |
| `CACHE_X` | off | Save feature matrices, for `slatenet.py`, `blend.py` and the experiment scripts |
| `CACHE_PRE` | empty | Prefix of the `val` caches (`final` always uses `final_`) |
| `CACHE_ONLY` | off | `final` stops after writing the caches |
| `BEST_ITER` | `best_iter.txt` | Round count for a single-model `final` (+10%); written by `val` |
| `N_THREADS` | min(12, cores) | LightGBM threads (`slatenet.py`: min(14, cores)) |

**Taste vectors** (`LOO`, `SPH` need `FT`; `SPH2`, `KAPPA`, `OE` and the structural model need `SPH`)

| Flag | Default | Meaning |
|---|---|---|
| `K_SVD` | 12 | Base size of the SVD / fine-tuned item vectors (14 is best) |
| `SVD_ROW`, `SVD_COL` | 0.4, 0.35 | SVD user-row and item-popularity normalisation exponents |
| `DECAY` | 1.0 | Per-position history weight (1 = uniform; recency weighting hurts) |
| `MF` | off | Logistic matrix-factorization features (`mf.py`) |
| `FT` | off | Item vectors fine-tuned with a within-slate softmax (`softmax_ft.py`); `FT_EPOCHS` (8) epochs |
| `SPH` | off | Project the fine-tuned vectors onto the `SPH_D` (8)-dim unit sphere: the key finding |
| `SPH2` | off | Soft projection: sphere-8 plus the next 3 components at half weight (experimental) |
| `KAPPA` | off | von Mises-Fisher taste-concentration features |
| `LOO` | off | Leave-one-out taste for repeat candidates, so taste does not absorb the repeat bonus |

**Bayesian structural model** (`POST` needs `SPH`; everything below `POST_FIT` needs it)

| Flag | Default | Meaning |
|---|---|---|
| `POST` | off | vMF posterior-predictive features (`post6*`, `post10*`) |
| `POST_ITEM` | off | Item-uncertainty shrinkage in the posterior |
| `POST_FIT` | off | Jointly fitted Bayesian MNL (`postF_*`) |
| `PSKIP` | off | Skips weighted by their predicted click probability (exact likelihood gradient) |
| `UCU` | off | Per-user no-click utility, MAP under the slate likelihood (`postU_*`) |
| `BETAU` | off | Per-user choice-sharpness features (needs `UCU`) |
| `MCIV` | off | Monte-Carlo marginalisation of the user vector (`mc_*`), `MC_S` (32) samples |
| `JOINT` | off | Exact joint user+item vMF predictive, Gegenbauer series (`postJ_*`, `joint_vmf.py`) |

**Other features**

| Flag | Default | Meaning |
|---|---|---|
| `EV` | off | Event-level slate-quality features (max / log-sum-exp / mean over the slate) |
| `OE` | off | User propensity: observed vs expected clicked events under a global choice model |
| `RATES` | off | Cumulative counts expressed per day, so training cutoffs and the 7-day eval match |
| `NOCAL` | off | Drop the calendar features (no signal) |
| `DTAG` | off | Exposure-history tags (ruled out) |

**Model**

| Flag | Default | Meaning |
|---|---|---|
| `BACKBONE` | off | Trees start from `logit(BB_COL)` as init_score and learn residuals (in `val` and `final`) |
| `BB_COL` | `postF_pclick` | Structural probability used as the backbone (production: `postU_pclick`) |
| `BAG` | off | Rank average of GBDT configs × seeds instead of a single model |
| `BAG_EXTRA` | off | Use all four built-in bag configs instead of two |
| `BAG_CFGS` | none | JSON file of extra bag configs; `hpo.py`'s `hpo_results.json` works as is |
| `NSEED`, `PIPE_SEED` | 2, 0 | Seeds per bag config, and a seed offset for independent realizations |

`slatenet.py` also reads `SEED` (0), `EPOCHS` (8), `D` (64, width) and `JRC` (0, weight of the 11-way slate softmax). `hpo.py` reads `HPO_TRIALS` (60) and `HPO_OUT` (`hpo_results.json`).

### What we learned about the simulator

- **Item taste is a unit vector in exactly 8 dimensions.** Centre the fine-tuned vectors, keep the top-8 principal components and normalise the length. No item bias is needed. This was the biggest single gain (v10).
- **User taste does not drift.** Use the full click log, rebuilt from the history columns including the 2-week warm-up, with all clicks weighted equally.
- **Skipped items carry taste information.** User taste = mean of clicked item vectors minus 0.8 × (shrunk) mean of shown-but-skipped items (Rocchio).
- **Within-slate ranking is the bottleneck.** Perfect within-slate ranking would give about 0.95 AUC. Time of day, row order and slate composition carry no usable signal.
- **Low-activity users and rarely clicked items are the weak spots.** These are information-limited.
- **Users are also uniform on the 8-dim sphere** (no archetypes, single taste direction). The winning tool is Bayesian: a von Mises-Fisher posterior predictive for users, item uncertainty shrinkage, and skips weighted by predicted click probability.

### Leaderboard history (public, 30% of eval)

| Version | Main change | Public AUC |
|---|---|---|
| v1–v3 | SVD taste + LightGBM, size 64 → 12 | 0.7436 → 0.7980 |
| v4 | Fine-tuned taste vectors | 0.8140 |
| v5 | Skip-aware (Rocchio) taste | 0.8161 |
| v6–v9 | Bagging, SlateNet blends | 0.8168 – 0.8172 |
| v10 | 8-dim sphere projection | 0.8205 |
| v11 | Size-14 base | not submitted |
| v12 | + concentration features | not submitted |
| v14 | Bayesian vMF posterior features (users + item uncertainty) | 0.8231 |
| v15 | + LightGBM init_score backbone | 0.8229 (backbone hurts on LB) |
| v16 | + probability-weighted skips (exact likelihood gradient) | 0.8236 (1st at the time) |
| v17 | v16 + 20% SlateNet (probe) | not submitted |
| v18 | probability-weighted skips without backbone | not submitted |
| v19–v21 | SlateNet / XGBoost blends; v21 raises the SlateNet weight with lag | not recorded |
| v22 | + per-user no-click utility, joint posterior, lag-dependent SlateNet blend | 0.824058 |
| v26 | Rank blend of 2 equal-strength models | 0.824433 |
| v34 | Rank blend of 4 models | 0.824612 |
| v39 | Rank blend of 7 models: `K_SVD` 12–24 runs + an SVD-norm variant | 0.825087 |
| v68_nn25 | v39 + 0.25 SlateNet | **0.825154 (best)** |

Validation runs about 0.0064 above the public leaderboard. Only about 2/3 of validation gains on taste features carried over.
