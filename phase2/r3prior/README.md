# #156: priors on round-3 taste vectors (Adarsh)
Run from a folder holding `ev_r3.npz` (`r3_prior.py` builds it from `C:/ta/data/r3in/feedback_long.part*.parquet`). No data in git.
- `r3_prior.py SPLIT D LAM`: MF-MNL taste + L2 / GMM / DDPM priors. DEAD: overfits, adds <= +0.002 over counts.
- `svd_vs_counts.py` / `svdn_vs_counts.py SPLIT`: raw vs degree-normalised SVD (#69 recipe) added to the counts logit.
- `svd_prior.py SPLIT [KMIN]`: priors on normalised-SVD user vectors (Gaussian, GMM, DDPM Tweedie/DDIM), noise scale c.
- `gauss_c.py SPLIT [KMIN]`: Gaussian shrinkage over a wider c grid.
Splits: S1 = fit days 0-1, test day 2; S2 = fit day 0, test day 1. Results: issue #156.
