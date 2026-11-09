# Fable round 2 (1 Nov 2026, late): where the next +0.001 can come from

Board 0.830878 (17th); 15th 0.831401; target >= 0.832. Every number below was measured today on this machine with
read-only checks (train.npz, eval.npz, the VAL_DAY=4 caches `data/s4*`, teammate preds `adx/data/l1/s4ad_*`, the
day-4 and day-6 fine-tuned vectors `data/ft_c*.npz`). Scratch scripts: `%TEMP%\fable2\{est_swap,kvol,ftvar,avgvec}.py`.
Nothing in the repo was modified.

**Best bet in two sentences.** The H1 gain came from a lineage whose item geometry was fitted with a *different
weighting of the same clicks and skips* (WALS: every skip, including the 37 % of events with no click, is a weighted
negative), not from a different learner or a different fit of our estimator: all 18 of our day-4 fine-tune variants
(K 12-28, SVD normalisation, epochs, log-weight) align at cosine 0.992-0.997 after Procrustes, averaging them gains
only +0.0007 within-event, and a different learner on the same features (SlateNet MNL) sits at rho 0.978. So the
lever with real upside is a second own-code lineage whose item vectors are fitted on a *different data population*:
the fine-tune with an outside option over **all** events (no-click slates as negatives) and/or catalogue-sampled
negatives, then the production GBDT recipe on those vectors without the backbone (H2 below); the surest smaller gain
is to make the one decorrelated lineage we already have stronger (H1).

---

## 1. Measurements (VAL_DAY=4 unless stated; 47,909 shared events, 479,090 rows)

### 1a. Family strength, correlation and pairwise blend gain (cached preds)

| family | AUC | rho_within vs L_sl24 | best pairwise rank-blend with L_sl24 (gain over the better single) |
|---|---|---|---|
| L_sl24 (Luka SLATE=1 K24 bag) | 0.81293 | 1 | - |
| L_mnlsl24 (MNL net, same features) | 0.81307 | 0.978 | +0.00032 (w 0.5) |
| L_sf24 | 0.81257 | 0.985 | +0.00006 |
| L_lw20 | 0.81186 | 0.967 | +0.00022 |
| A_tsf24 (Adarsh K24) | 0.81275 | 0.967 | +0.00054 |
| A_tsf14 (Adarsh K14) | 0.81194 | 0.945 | **+0.00096** (w 0.4) |
| A_warm14 | 0.81059 | 0.937 | +0.00073 |
| A_mnlw14 / A_bcew14 | 0.8109 / 0.8111 | 0.936 / 0.937 | +0.00093 / +0.00095 |
| L_k14 (Luka K14) | 0.80987 | 0.937 | +0.00054 |
| L_emb (embedding net) | 0.77936 | 0.841 | -0.00011 |

Reading: within our own lineage, a K change (14 vs 24) buys rho 0.945 and almost +0.001 pairwise at -0.001 standalone;
a learner change on the same features buys rho 0.978 and +0.0003. Weak families (0.78) lose. All of this is already in
the team pool, so the pool's marginal gains are now +0.0001 per family.

### 1b. Where decorrelated families disagree (L_sl24 vs A_tsf14, mean squared within-event rank difference)

| cohort | share of rows | msd of in-slate rank | row AUC (L / A14) |
|---|---|---|---|
| u_imp 0 | 6.0 % | 1.40 | 0.745 / 0.742 |
| u_imp 1-9 | 30.4 % | 1.06 | 0.785 / 0.783 |
| u_imp 10-29 | 43.6 % | 0.81 | 0.822 / 0.822 |
| u_imp 30+ | 20 % | 0.70-0.73 | 0.845-0.851 |
| h_len 0 / 1-4 / 20 | 1.2 / 12.3 / 37.1 % | 2.32 / 1.47 / 0.74 | 0.558 / 0.743 / 0.840 |
| item pre-cut clicks <3/day vs 6+/day | 79 % vs 5 % | 0.93 vs 0.73 | 0.805 vs 0.84 |

Disagreement is a *user-evidence* phenomenon (thin histories), not an item-evidence one. Those rows are where both
families are weakest, i.e. the disagreement is mostly noise, which is why the blend gain per unit of decorrelation is
modest and why per-cohort weights add nothing (1d).

### 1c. Taste-score level: estimators vs fits

Raw taste scores (cosine of history-mean user vector with the candidate), within-event AUC and rho_within vs the
production `sph_hist` (0.7906):

| score | within AUC | rho_within vs sph_hist |
|---|---|---|
| `svd_hq_cos` (plain SVD, pipeline column) | 0.766 | 0.761 |
| `ft_hist` (fine-tuned, no sphere) | 0.775 | 0.788 |
| `sph_roc` (sphere + Rocchio) | 0.792 | 0.970 |
| `postU_pclick` (structural posterior) | 0.794 | 0.955 |
| my 6-sweep implicit ALS (K10, two confidence settings) | 0.683-0.704 | 0.47-0.57 |
| my 4-epoch BPR (K10) | 0.54 (under-trained, scored with a mismatched user rule; inconclusive) | 0.05 |

Our 18 day-4 fine-tune variants, sphere8-projected (`ftvar.py`):

| variant | within | rho_within vs K14 | vs K24 |
|---|---|---|---|
| K12 / K14 / K16 / K18 / K20 / K24 / K28 (r0.4 c0.35 e8) | 0.7891 / 0.7905 / 0.7906 / 0.7902 / 0.7902 / 0.7898 / 0.7867 | 0.965 / 1 / 0.988 / 0.980 / 0.978 / 0.969 / 0.946 | 0.946 / 0.969 / 0.970 / 0.976 / 0.979 / 1 / 0.960 |
| K14 r0.5 c0.5 | 0.7903 | 0.964 | 0.951 |
| K14 r0.3 c0.2 | 0.7857 | 0.954 | 0.940 |
| K14 e12 / e16 / e16 lw0.3 | 0.7903 / 0.7897 / 0.7907 | 0.993 / 0.986 / 0.974 | 0.969 / 0.966 / 0.959 |
| K16-K24 lw0.3 | 0.7897-0.7906 | 0.955-0.968 | 0.959-0.967 |
| K14 r0.6 c0.6, K8, K10 | 0.670, 0.702, 0.749 | broken / weak | |

Procrustes alignment between variants: mean cosine **0.992-0.997**. Averaging the aligned vectors (`avgvec.py`):
6 K-fits +0.0003 within, 18 fits **+0.0007** (day 4: 0.7905 -> 0.7912; day 6: 0.8108 -> 0.8118); score-mean and
rank-mean give the same. Our fits are one estimator with one noise realisation; re-fitting it is worth nothing (Q34
agrees).

### 1d. Closed by diagnostic today

- **K optimum does not move with data volume.** Day 4 vs day 6 (`kvol.py`), sphere8-projected FT: K12-K24 within
  0.7891-0.7906 (day 4) and 0.8103-0.8110 (day 6); flat at both. No re-tuning of K for eval volume (Q17's premise for K is dead).
- **Per-cohort blend weights between decorrelated families: dead.** L_sl24 + A_tsf14 (rho 0.945), probit-z blend,
  2-fold by event, 3 repeats: cohort weights by u_imp / h_len / delay vs one global weight: -0.00004 / -0.00002 /
  -0.00003. Don't expect it to work for rglgb either.
- **Estimator-level averaging of our own fits: <= +0.0007 within (about +0.0003 global at best).** Not a lineage.
- **Submission ties:** 527,985 distinct values in 529,390 rows (8 decimals); no AUC lost to ties.
- **Cold items in eval:** 0 eval rows with an item never shown in train; 0.7 % never clicked. Nothing to handle.
- **Eval evidence vs val evidence** (for carry-over reasoning, not a lever): item pre-cutoff clicks median 6 (val d4)
  vs 10 (eval d7), rows with item clicks < 10: 72 % vs 49 %; user impressions median 50 vs 80; u_imp = 0 rows 6.0 %
  vs 2.7 %; history length identical (mean 13.2 vs 13.4, 37 % vs 39 % at 20). Item-side variance reductions should
  carry < 1x to the board; user-side / volume-scaling gains >= 1x (consistent with exposure 1.07x).

---

## 2. Ranked hypotheses (expected board gain x probability)

### H1. Make the decorrelated lineage stronger before adding anything else (EV about +0.0004)
- **Mechanism.** rglgb is the only family at rho 0.906; it is 0.003 below ours standalone and has no exposure term
  (worth +0.0017 standalone for us), no sphere denoising and no choice head yet. The team's own blend-gain model
  (RESULTS Q0, ratio 0.95 on 14 pairs) gives +0.0005 to +0.0008 held-out for raising a rho-0.91 partner from -0.003 to
  -0.001; a choice head added +0.0012 for Russ-YANG online.
- **Evidence.** 1a: at fixed rho, pairwise gain scales with partner strength (A_tsf14 at -0.001 gives +0.00096,
  L_k14 at -0.003 and the same rho gives +0.00054).
- **Cheap test (< 1 h on the frame that exists).** Append `ex_cos` + the 3-4 production exposure columns to the rglgb
  feature frame (same rows), retrain their LightGBM, measure standalone and rho_within vs kl24, then the paired
  held-out greedy. Pass: standalone >= 0.8130 with rho <= 0.93, held-out >= +0.0003 on 4/4 folds. Then the choice head
  on the same frame (MNL over 10 + outside).
- **Gain / probability.** +0.0004 to +0.0008 on the board, P 0.6 for >= +0.0004. Carry about 1x (H1 carried 1:1).
- **Leak status.** Clean (our columns, pre-cutoff impressions + own slate).

### H2. A second own-code lineage: item vectors fitted on a different data population (EV about +0.0003)
- **Mechanism.** Decorrelation at equal strength comes from weighting the data differently, not from re-fitting
  (1c: all our fits align at cos 0.99+; svd vs sphere, which weight data differently, sit at rho 0.76). Our fine-tune
  (`softmax_ft.finetune`) trains only on clicked events (`y_by_ev.max(1) == 1`): the 37 % no-click slates (3.65 M skips
  before day 4 against 247 k clicks) never touch the item vectors. WALS uses all of them, and it decorrelated to 0.906
  at near parity. Two own-code variants that change the population: (i) an 11-way fine-tune with an outside option
  (logit c_u from `postU` or a global constant) over all events, so no-click slates become weighted negatives for the
  item vectors; (ii) the same with catalogue-sampled negatives (eALS / sampled-softmax style, popularity-aware bias).
  Then the production recipe on the new vectors (SPH, Rocchio, posterior, exposure) **without the backbone**, as a
  separate family; not as columns in the existing bag (columns get absorbed: Q14, Q19, H5).
- **Why we miss it.** Every family in the pool, including Luka's sf/sl/lw and the MNL nets, scores the same FT/sphere
  vectors; Q36 tried the outside option only on warm-up pseudo-slates.
- **Cheap test (about 1 h CPU, < 4 GB).** Patch `softmax_ft.finetune` to take the no-click events with an extra
  outside logit; fit at the day-4 cutoff from the same SVD init; sphere8-project; score cos(history mean, candidate) on
  the 30,157 clicked day-4 first events (`kvol.py` does exactly this in 2 min). Pass: within >= 0.788 (K14 reference
  0.7905) **and** rho_within vs sphere8(FT) <= 0.93. If it passes, run the GBDT recipe on it and gate.
- **Gain / probability.** If it lands at rho <= 0.93 and parity: +0.0005 to +0.0010 held-out (1a scale). P 0.35 that it
  clears both bars; P 0.15 that the no-click slates carry *more* taste information than the clicked ones lose (under
  the generator P(no click) falls with max taste match, so they do carry some).
- **Leak status.** Clean.

### H3. Sphere-projected WALS as a hybrid third lineage (EV about +0.0002)
- **Mechanism.** The sphere projection was our biggest single gain (+0.015 within on FT vectors, 1c), and it is a
  denoiser that WALS vectors have not had. Project rglgb's WALS item factors (centre, top-8 PCs, unit norm), apply our
  Rocchio user rule and posterior, and build the GBDT on that. It should sit between the two lineages (rho about 0.93
  to both) at or above WALS strength.
- **Cheap test (10 min, needs the WALS factors from the rg build).** sphere8(WALS) -> cos score on day-4 first
  events: within AUC vs raw-WALS score and vs 0.7905; rho_within vs `sph_roc` and vs the raw WALS score. Pass:
  within >= 0.785, rho vs sph_roc <= 0.93.
- **Gain / probability.** +0.0003 to +0.0006 held-out, P 0.3. Risk: projecting WALS onto 8 dims may collapse it onto
  our vectors (rho > 0.95), which is itself informative (it would say the sphere, not the estimator, fixes the geometry).

### H4. Equal-strength decorrelated families for free: SVD-normalisation and log-weight variants (EV about +0.0002)
- **Evidence.** 1c: K14 r0.5 c0.5 is at full strength (0.7903) with rho 0.964 / 0.951 vs K14 / K24, the same
  decorrelation as a K change that bought +0.001 pairwise; K16-K24 lw0.3 are at 0.955-0.968 vs K14. Combining knobs
  (K20 + r0.5 c0.5 + lw0.3) should stack to rho about 0.94. Avoid r0.3 c0.2 (-0.005) and r0.6 c0.6 (broken).
- **Cheap test.** One `pipeline.py val` run per variant (`SVD_ROW=0.5 SVD_COL=0.35`/`0.5`, `FT_LOGW=0.3`, K16-20), with
  the exposure flags, then the val-only greedy. Pass: +0.0001 held-out on 4/4 folds, as for B6.
- **Gain / probability.** +0.0001 to +0.0002 per family on the board, P 0.6 each; three families about +0.0003.

### H5. Within-H1-lineage diversity: WALS at ranks 6 / 9 / 12 and two confidence settings (EV about +0.0002)
- K diversity inside our lineage was worth +0.001 pairwise (1a). The same should hold for rglgb: rank and confidence
  variants at near-equal strength and rho about 0.95 to each other. Test: two more WALS fits + LightGBM, val-only
  greedy. +0.0002 to +0.0004 held-out, P 0.5. Cheap once the rg frame builder is scripted.

### Not worth building (today's diagnostics)
Per-cohort blend weights, vector averaging across fits, K re-tuning at eval volume, tie-breaking, cold-item handling,
another learner on the same features (rho 0.978), and weak independent lineages (anything under 0.80 standalone loses
weight: L_emb at 0.779 gives -0.0001).

---

## 3. The brief's three questions

**(a) Other strong-but-decorrelated lineages, and how to predict decorrelation.** Predict it from the *data weighting*
of the item-geometry estimator, not from the learner or the fit: same clicks-only softmax population -> cos 0.99+ between
fits, lineage rho 0.95-0.97 (pool exhausted); different population (all skips, no-click slates, catalogue negatives) ->
WALS at 0.906. The 2-minute predictor is the raw taste-score test in `kvol.py`/`ftvar.py`: within AUC >= 0.785 and
rho_within vs sph_roc <= 0.93 on the 30 k clicked day-4 first events. Candidates in order: fine-tune with outside option
on all events (H2), catalogue-sampled negatives (H2 ii), sphere-projected WALS (H3). A different *target* (share vs
has-click decomposition) and a different *training population of events* (first-only, eval-mix) were both already dead
(Q18, r8, r14) and I found no cohort structure in the disagreement that a target change would exploit (1b).

**(b) Unexploited generator facts.** None found that survive the dead list. Checked and consistent with the team's
picture: no cold items in eval, history lengths identical to val, disagreement concentrated in thin-history users
(information-limited, not model-limited). The only generator-side fact I would still act on is the one in H2: no-click
slates are 37 % of events and currently carry nothing into the item geometry.

**(c) Eval vs validation.** No shift to exploit: K is flat at day 4 and day 6; cohort weights do nothing; the carry is
1:1 for structural steps. The evidence-level difference (item clicks median 6 -> 10, u_imp 50 -> 80, cold users 6 % -> 2.7 %)
means item-side variance reductions (H3, H4, vector averaging) will carry below 1x, while a new data population (H2) or
a stronger rglgb (H1) should carry about 1x. Public and private are random row splits of the same events, so nothing
systematic separates them; pick the final file by held-out team score (round 13 rule), and do not chase the public
number for siblings closer than 0.0002.

## 4. Suggested order (3 days)
1. H1 today (exposure columns into the rg frame, then the choice head). 2. H2 (i) test tomorrow morning: a 1-h patch
to `softmax_ft` plus the 2-min score test decides whether to build the family. 3. H3 and H5 as soon as the WALS factors
are on disk (10-min tests). 4. H4 variants in the background whenever the machine is idle. Realistic total if H1, H4
and one of H2/H3 land: +0.0008 to +0.0015 held-out, about the same on the board.
