# R84d PLR EPOCHS=2 — box6 run provenance (audit, mia/Marsellus 09:49/09:52)

## Script
- `box/box6_r84d_dena.py`, sha256 `a3ba2ea9d4adb4ace745e59e07fa797a20c0fd0c4d185b5215d8d5f5600101d7`.
- Base: `tools/hattori/r84d_dena.py` @ loop-hattori `3b5ccf0`. **Only diff** (verified with `diff -u`):
  the pool-row map is read from `box5_rg_train_rowid.npy` (md5 `903f9fdb…`, element k = rg train.csv rowid of
  train.npz row k) instead of `pl.scan_csv("train.csv")…`; the keys `rid[va_rowidx]` are identical.
- No other change: model, PLR layer, optimizer, OneCycle, EPOCHS, batch size, loss untouched.

## Exact commands (seeds 4-7 pre-registered fresh; seeds 0-3 diagnostic)
```
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026
for s in 4 5 6 7; do
  FRAMES=box/work/r84d/frames OUT=box/work/r84d_e2 SEED=$s EPOCHS=2 PLR=1 N_THREADS=10 VARIANT=e2plr \
    .venv/bin/python -u box/box6_r84d_dena.py
done
# diagnostic seeds 0-3: identical command, SEED=0..3
```
- `PLR=1` (periodic embedding, K=8, E=8, sigma .3), `EPOCHS=2`, everything else default (D=64, lr 1e-3 OneCycle,
  bs 512, CE loss, no USAMP).
- The run has **no early stopping and no val selection**: OneCycle is fixed over EPOCHS × steps and the saved
  per-seed file is the final-epoch prediction (the per-epoch frame-val AUC is printed only). E2 itself was chosen
  once, outside the run, from the diagnostic frame-val curve — hence the fresh seeds and the d6 decider.

## Frames (val side)
`FRAMES=box/work/r84d/frames`, symlinks named for the glob (`score_<SC>_val_0`, `train_<c>_{day,first}_<SC>`):
| file | md5 |
|---|---|
| rgxg6cv_score_1737676800_val_0.parquet | aee35b2971129eb9135cdadfb01c543e |
| rgxg6cv_train_1737417600_day_1737676800.parquet | fb511d2e0d48146061ef75c98ac9f538 |
| rgxg6cv_train_1737417600_first_1737676800.parquet | 5c7d69313714b130dc8cadbc4b6b6e4b |
| rgxg6cv_train_1737504000_day_1737676800.parquet | dbf734173e59df69816948c938cfded2 |
| rgxg6cv_train_1737504000_first_1737676800.parquet | 0f56798d6e450d85094bd7c45372882a |
| rgxg6cv_train_1737590400_day_1737676800.parquet | b2044ecbb4d5e724eabf9cb5922049c5 |
| rgxg6cv_train_1737590400_first_1737676800.parquet | 65e50c7752b39ce07d9c83f96ec9a7b9 |
| box5_rg_train_rowid.npy | 903f9fdbc6b028f3eddd331bd00feb1e |

## Results (pool va_rowidx order)
| seed | pool val AUC | saved file md5 |
|---|---|---|
| 4 | .81478 | b3f1f7db6020efe07d8cd78cec95e960 |
| 5 | .81480 | cc20735c9bc720bdca2563ae8df1a02b |
| 6 | .81465 | 83f1dca9d353ae5cd4ff2ca0016fe67f |
| 7 | .81468 | 6d49c0f19a4a586e57a5b9b2ee95a802 |
| **fresh bag (4-7)** | **.81495** | **box6_r84d_e2plr_fresh_va.npy 6a1b271f** |
| diagnostic 0-3 bag | .81492 | box6_r84d_e2plr_va.npy 56e2f2c6 |
| all-8 bag (reference) | .81497 | box6_r84d_e2plr_all8_va.npy 034f0c5e |
Reference: `box6_r84s4_va.npy` pool AUC .81370; Spearman(fresh bag, r84s4) .9881.

## Control provenance (mia point 4)
`box6_r84s4` is the 4-seed bag (seeds 0-3) of **`box/osprey_r84.py`, EPOCHS=8, defaults** (`D=64`, AdamW lr 1e-3,
OneCycle max_lr 1e-3, bs 512; see drivers `box4_r84e.sh` / `osprey_r84n.sh`: `EPOCHS=8 N_THREADS=12`).
`box/box6_r84d_dena.py` with `PLR=0 USAMP=0 LOSS=ce` is that same model/optimizer (the DeNA knobs are additive),
so the control arm at `EPOCHS=8` **is** the shipped member's recipe.

## Logs
Committed verbatim in `research_notes/2026-11-04_box6_r84d_e2_logs/` (`r84d_e2plr_s0..7.log`); each ends with
`pool-order val AUC <x> -> box/work/r84d_e2/r84e2plr_val_seed<s>.npy`.
