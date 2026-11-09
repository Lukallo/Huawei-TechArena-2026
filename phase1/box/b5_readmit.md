# B5 joint nested re-admission vs pool + kept (2026-11-02 13:01)

Base: pool ['tsfx24g', 'mnlx_lsf_k24_seed0', 'mnlx_tsf_k16_seed0', 'mnlx_tsf_k20_seed0', 'mnlx_warm_k12_seed0', 'tsfxw14g', 'tsfx20g', 'tsfx16g', 'lsfx24g', 'rglgb'] + kept ['mg_l1b', 'k20r5lw6g', 'mg_l14_b0', 'l15_l1xm', 'l15_l14xm', 'rggen', 'rgxe', 'l15_l14hxm']. Candidates: 106 gate_log val files (`box/work/b5/cands.txt`), skipped 20 (`box/work/b5/cands_skipped.tsv`). mg_gate_nested --nested-mode greedy --greedy-max 8 --null, 20 reps, nested 10 reps x 2 outer halves, inner 2 x 2.

## VERDICT: **DEAD** -- selection is not the lever; B6 dead with it

Bars: PASS outer >= +0.00010 and null max <= +0.00003; BAND +0.00004..+0.00010; DEAD < +0.00004.

| metric | mean | SE | folds > 0 | note |
|---|---|---|---|---|
| nested greedy: outer (honest) | +0.00002 | 0.00001 | 10/20 | mean set size 0.55 |
| nested greedy: inner summed (optimistic) | +0.00005 | 0.00001 | 11/20 | nan |
| nested greedy: optimism inner-outer | +0.00002 | 0.00002 | 7/20 | nan |
| null: max_j of null mean (chance best-of-N) | +0.00000 | nan | 0/2 | riaz_e3 |
| null: per-fold max_j null delta | +0.00000 | 0.00000 | 0/40 | nan |
| joint (base + all candidates) vs base | +0.00005 | 0.00001 | 35/40 | nan |
| nested best-pass: outer (honest) | +0.00002 | 0.00001 | 10/20 | 11/20 folds selected |
| best single by (a), optimistic | +0.00006 | 0.00001 | 39/40 | wasabi_tsfx24g_ctl |

## Re-admitted (greedy pick in >= 70% of outer folds): none

Without eval file (need a final build before any CSV): none

Full-val Caruana-48 over base + re-admitted (IN-SAMPLE, a weight list, not the expectation): 0.81837 vs base refit 0.81837; steps/48: tsfx24g 4, mnlx_lsf_k24_seed0 2, mnlx_tsf_k16_seed0 4, mnlx_tsf_k20_seed0 4, mnlx_warm_k12_seed0 1, tsfx16g 3, lsfx24g 1, k20r5lw6g 6, l15_l1xm 1, rggen 2, rgxe 9, l15_l14hxm 11

| candidate | gate | greedy sel | full-val w/48 | joint w/48 | single d | SE | folds > 0 | null d | ev |
|---|---|---|---|---|---|---|---|---|---|
| wasabi_tsfx24g_ctl | PASS house +0.00006 (4/4), fixed-weight w=8 | 10/20 | 0 | 6.38 | +0.00006 | 0.00001 | 39/40 | +0.00000 | MISSING |
| k20r5lw10g | FAIL house +0.00003 (4/4) | 1/20 | 0 | 5.22 | +0.00003 | 0.00000 | 38/40 | +0.00000 | MISSING |
| wasabi_tsfx24g_q30 | FAIL house +0.00002 (4/4) | 0/20 | 0 | 0.35 | +0.00003 | 0.00001 | 37/40 | +0.00000 | MISSING |
| l15_l14xm_dup4 | FAIL house +0.00002 (4/4) | 0/20 | 0 | 2.70 | +0.00002 | 0.00000 | 33/40 | +0.00000 | yes |
| l15_l1m | NESTED single -0.00001 SE 0.00000 (11/40), selP 0/20, joint w 2.1 | 0/20 | 0 | 0.68 | +0.00000 | 0.00000 | 22/40 | +0.00000 | yes |
| l15_l1xpxm | FAIL house +0.00000 (2/4) | 0/20 | 0 | 0.30 | +0.00000 | 0.00000 | 12/40 | +0.00000 | MISSING |
| mg_basin_w | FAIL house +0.00000 (0/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 1/40 | +0.00000 | MISSING |
| k24r5g | FAIL house +0.00001 (3/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 1/40 | +0.00000 | MISSING |
| B_rates | FAIL house +0.00001 (4/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 13/40 | +0.00000 | MISSING |
| mg_l1_k16w0.1l10svd | FAIL house -0.00000 (2/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| mg_l1_k24w0.1l3svd | FAIL house -0.00000 (1/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| riaz_e3 | FAIL house +0.00000 (0/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | yes |
| mg_l1_k16w0.25l3rand | FAIL house -0.00002 (1/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | -0.00001 | MISSING |
| k16r5c35g | FAIL house -0.00000 (2/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| h1di_mf | FAIL house +0.00000 (0/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | yes |
| mg_l1k32 | FAIL house +0.00004 (4/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | yes |
| mg_l1_k48w0.1l10svd | FAIL house -0.00000 (2/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| k24c_d48 | FAIL house -0.00000 (2/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| k16r5g | FAIL house +0.00001 (3/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| k20r5g | FAIL house +0.00000 (3/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| mg_l6k16 | FAIL house -0.00002 (0/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| mg_l14_d | FAIL house -0.00001 (1/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| mg_l6k16mnl | FAIL house -0.00002 (0/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| mg_l2c | FAIL house +0.00000 (0/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | MISSING |
| atu_mf | FAIL house +0.00000 (0/4) | 0/20 | 0 | 0.00 | +0.00000 | 0.00000 | 0/40 | +0.00000 | yes |

Full table: `box/b5_readmit.tsv`.

## Bag candidate (bag48_probit_all, mg_l31_blendbake.py)

not run (verdict DEAD; the bag is built only on PASS, --force-bag overrides)

CANDIDATE ONLY: not for upload by the box, nothing written to box/kept.json; Luka picks the final file.
Leak: val labels only; re-admission selected inside outer train halves and scored on the test halves; eval files are our own day-7 finals; no eval labels.

Runtime 206.5 min.
