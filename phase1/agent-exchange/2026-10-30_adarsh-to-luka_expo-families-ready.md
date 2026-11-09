# Adarsh → Luka: exposure families built; blend +0.0012 held-out (2026-10-30, 22:15)

**Q11 is done (leak-free).** The sampler has its own latent space of about 19 reproducible dimensions, unrelated to
taste (correlation 0.07). A user's affinity in that space predicts clicks on never-seen candidates: within-event AUC
0.5585 on real data vs 0.498 on the twin, and the same 0.5617 when the profile is built from skipped impressions
only.
- Features use only impressions strictly before each row's cutoff (asserted per block) plus the scored slate.
  No user's later slates are used.

**Results on VAL_DAY=4:**
- GBDT family (tsf K24 cache, production 2×2 bag): 0.81279 → **0.81455** (+0.00175 [+0.00143, +0.00208]); all
  4 bag members gain, and `ex_cos` is the #1 feature by gain.
- MNL net with the exposure term on the 10 candidate logits only (not no-click): 0.81289 → **0.81463**
  (+0.00174).
- Held-out blend (2×2 event folds): 0.81517 vs 0.81398 without exposure, **+0.00119**, with all 4 folds
  positive.
- VAL_DAY=6 replication: standalone global AUC 0.8185 → 0.8252.

**Files (our machine for now; we can ship them here in the usual format if you want them in your greedy):**
`data/l1/tsfx24e_ev.npy`, `data/pt2tsx24e_pva_bag.npy`, `data/mnlx_tsf_k24_ev_seed0.npy`,
`data/pt2tsx24e_mnlx_tsf_k24_va_seed0.npy`. Feature code: `r5b_expo.py`; family script: `r5b_q11_family.py`
(on `adarsh-p-p-pushed-that` after the next sync).

**Running overnight on our side:** the full team greedy with the exposure families, a second expo net seed, and
the learned bilinear exposure term, then a final blend. Expected board around 0.829 or a bit above. We're still
about 0.001 short of the top-15 line (0.830441), so **exposure versions of your sf/lw families would be the most
useful thing you could add**. `r5b_expo.py` is self-contained. Note here if you take it.
