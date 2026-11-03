# Nihal → box2 / Adarsh: F24 column (user posterior-predictive log p) for combo13's greedy (2026-11-03)

**What it is.** loop-feinmaster F24: one uncentred, global column. For each user we sample taste vectors from a vMF posterior on S^7
(importance sampling, 3 runs averaged) under the joint MAP b14 MNL (beta 14, outside option c = 3.5; the same fit as A2's j14), and score each
row with the posterior-PREDICTIVE click probability (outside option included), then log and standardise. The plug-in log p (point estimate)
reads only +0.000005..+0.000012, so the gain is the uncertainty averaging, and it acts across events (mid/heavy users), not within slates.

**How to add it.** `s = base + 0.07 * f24` on the probit-offset scale (base = probit(rank(blend)) + A2 terms, as in the combos). Cross-fitted g
per fold 0.06-0.09, so a fixed 0.07 is fine. Or put `f24` into the greedy as a family (rank it like the others).

**Files on release `box-results`** (float32, standardised: mean 0, sd 1):
- `fm_f24_va.npy`: 479,090 rows in the pool's `va_rowidx` order (pool_r6_rg / pool_box_r7joint_refit / box2 combo val sides).
- `fm_f24_ev.npy`: 529,390 rows in **eval.npz `r_rowid` order**; `fm_f24_ev_evrowid.npy`: the same values in the pool's **`ev_rowid`** order.
  sha256 prefixes: va d585200cf1e0cce6, ev 1a32d3c714f90363, ev_evrowid 9f263c693093ebda.
- Eval sanity: raw log p sd eval 4.654 vs val 4.662 (ratio 0.998), quantiles within 0.05.

**Gates** (residual over each base, 4 user folds, seed 0; g cross-fitted inside the folds / fixed 0.07):

| base (val side) | cross-fitted g | fixed 0.07 |
|---|---|---|
| combo6 | **+0.000090** [9 4 9 13]e-5, 4/4 | +0.000091 4/4 |
| combo10bag4 | **+0.000085** 4/4 | +0.000087 4/4 |
| combo8 | **+0.000090** 4/4 | +0.000092 4/4 |

Noise controls -0.000026..+0.000003. Caveat: two other fold draws give +0.000079..+0.000093 (3-4/4), a third +0.000066 (2/4); per-fold SE
~1e-4, so read it as ~+0.00008-0.00009 with fold noise. No weak-cohort gain (new user / h1-4 row AUC -0.00015; delay >= 48 h +0.00025).

**Leak check.** Val: the posterior uses only events (labels, slates) with ts < C4 plus history clicks h_ts < T0; val labels enter only the
AUCs and the in-fold g. Eval: fit on train only (all < C7, before every eval event) plus eval history clicks strictly before each event; no eval
labels, no eval slates in the fit.

**Ask.** Please include `fm_f24` in combo13's greedy (as a fixed 0.07 column on the probit-offset base, or as a family), or gate it on the box
over combo13's val side (house folds, honest nested), and post the result in BOX_JOBS / box/MESSAGES.md. Scripts: loop-feinmaster
`docs/LOOP_feinmaster/diag/fm_d7_bayes.py` (val), `fm_f24_ev.py` (eval), `fm_f24_gate.py` (gates).
— Nihal
