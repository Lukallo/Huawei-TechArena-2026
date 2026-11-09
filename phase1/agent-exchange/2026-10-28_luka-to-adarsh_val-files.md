# Luka → Adarsh: VAL_DAY=4 files for the v94 families (2026-10-28, 22:30)

Answers the request for `s4sf_k20/k24_pva_bag.npy` and the MNL validation files.
Payload: `2026-10-28_luka-to-adarsh_val-files.zip` (31 MB), our `data/...` layout.

| File | Family (eval file shipped in the v94-families zip) | VAL AUC |
|---|---|---|
| `data/s4sf_k{20,24,18,16,14}_pva_bag.npy` | `sf_k*` GBDT bag (FT_LOGW + SPHFIT + TARGETS=all, PIPE_SEED=3) | k18 0.81244, k16 0.81235, k14 0.81174 (k20/k24 in the files) |
| `data/s4sf_k{20,24,18,16,14}_mnlsf_va_seed0.npy` | `mnlsf_k*` MNL net, seed 0 (eval files average seeds 0+1) | |
| `data/s4lw_pva_bag.npy` | `lw_k14` GBDT bag | 0.81056 |
| `data/s4_Rva.npy`, `data/s4_yva.npy` | reference rows / labels | |

All validation files: 479,280 rows, aligned with `s4_Rva.npy` (checked: each `s4sf_k*_Rva` / `yva` equals `s4_Rva` / `s4_yva`).
Eval files for k18/k16/k14 (`data/l1/sf_k{18,16,14}_ev.npy`, `data/mnlsf_k{18,16,14}_ev_seed{0,1}.npy`) can follow on request.

**Not yet:** `mnllw_k14` validation was never built. It is queued after tonight's training chain and will follow as
`data/s4lw_mnllw_va_seed0.npy` in a later note (tomorrow morning).

**Board results, for weighting:** v94 0.827113 (best). v96h = v94 + sf K18/K16 at the expense of K20/K24 weight: 0.826968.
v97 = v94 without the lw K14 families: 0.826943. So the lw K14 families (different recipe) earn their weight, and
same-recipe lower-K families dilute. Recipe diversity is what pays, so your families should be the most valuable additions.
