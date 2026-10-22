# Huawei-TechArena-2026
Idk, the competition we're currently cooking the other teams in?

## Phase 1: click prediction (ROC AUC)

Data files (`train.csv`, `evaluation.csv`) are not in this repo. Put them in the repo root.

### Pipeline

| Step | Command | Notes |
|---|---|---|
| Convert CSV to arrays | `python convert.py` | Streams the 7 GB CSV into `data/*.npz` (~1 min) |
| Validate | `<flags> python pipeline.py val` | Trains on daily cutoffs, scores each user's first event on day 6 |
| Submission | `<flags> python pipeline.py final` | Writes `submission.csv` |
| Neural net (optional) | `python slatenet.py val\|final` | Slate transformer over the cached features (`CACHE_X=1`) |

Best configuration so far (v16; v18 = same without BACKBONE):

```
PSKIP=1 BACKBONE=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 BAG=1 MF=1 FT=1 EV=1 python pipeline.py final
```

### Flags (environment variables)

| Flag | Meaning |
|---|---|
| `K_SVD` | Base size of the SVD / fine-tuned item vectors (14 is best) |
| `MF=1` | Logistic matrix-factorization features (`mf.py`) |
| `FT=1` | Item vectors fine-tuned with a within-slate softmax (`softmax_ft.py`) |
| `SPH=1` | Project the fine-tuned vectors onto the 8-dim unit sphere (key finding below) |
| `SPH2=1` | Soft projection: sphere-8 plus the next 3 components at half weight (experimental) |
| `KAPPA=1` | von Mises-Fisher taste-concentration features |
| `EV=1` | Event-level slate-quality features |
| `BAG=1` | Final model = rank average of 4 LightGBM models |
| `CACHE_X=1`, `CACHE_PRE=` | Cache feature matrices (used by `slatenet.py` and the experiment scripts) |
| `VAL_DAY=4` | Eval-like validation with a 3-day target window |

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
| v16 | + probability-weighted skips (exact likelihood gradient) | **0.8236 (1st)** |
| v17 | v16 + 20% SlateNet (probe) | not submitted |
| v18 | probability-weighted skips without backbone | not submitted |

Validation runs about 0.0064 above the public leaderboard. Only about 2/3 of validation gains on taste features carried over.
