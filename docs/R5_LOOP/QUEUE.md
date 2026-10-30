# Idea queue

Status is one of OPEN, RUNNING, DONE or DEAD. Ordered by (ceiling × probability) ÷ cost, highest first. Each item
has the idea, why it could be worth ≥ +0.002, a test spec, and a leak check.

## Q0 [DONE 30 Oct: see RESULTS.md Q0. Step 2 infeasible; fallback rank blends `submission_r5_aa_w{15,30,50,60}.csv`; expected about +0.0005 on the board; spawned Q8–Q10] Use ACTOR-ALCHEMIST's public V31 eval predictions: blend + reverse-engineer
Adarsh approved this on 30 Oct. Their predictions may be blended and studied. **Never submit their CSV verbatim**:
every submission must contain our own predictions and differ materially from theirs. Source:
`github.com/ACTOR-ALCHEMIST/tech-arena-phase1` (`assets/reference.csv.gz`, plus the full training source since
30 Oct 00:57). Their eval predictions have Spearman 0.966 with ours.
(a) Get validation predictions for them by running their published pipeline on our VAL_DAY=4 split (or their own
validation construction, mapped to ours) on CPU, so the team greedy can weight them properly.
(b) If (a) is infeasible in about 6 h, choose a blend weight from rank statistics and prepare 2–3 board probes at
different weights.
(c) Reverse-engineer: where do their predictions differ from ours (repeat rows, sparse users, has-click level,
item popularity, history length)? Which modelling choices does that imply that we lack?
Don't put their files in `agent-exchange/`.

## Q1 [RUNNING: round-5b agent] H8 nested / non-MNL no-click option
The real data has a competitor coefficient of −0.18 (SE 0.013) where MNL predicts 0 (`logs_pt2/iia.log`). First run
the twin null, then a direct flexible P(any click) model. See `docs/RESEARCH_ROUND5B.md`.

**Discoverer note (30 Oct, see Q4).** Every twin in `data/twin_*` draws slates from popularity only. The real sampler
is user-structured along three hidden item dimensions. So a twin null for any slate-composition statistic (IIA
competitor coefficient, slate-quality → has-click) is computed on the wrong sampler. The T1 residual (≈ −0.05) should
be re-read against an exposure-aware twin (Q4 step 0) before it is called closed.

## Q2 [RUNNING: round-5b agent] Full-information joint fit (u, v, c_u, β, γ) to convergence, scored standalone

---

### Discoverer round 1 (30 Oct): what the light diagnostics found

These diagnostics shape Q3 to Q7. The scripts are in `docs/R5_LOOP/diag/`. Each one runs in under 3 min and 1.5 GB.

1. **The real slate sampler has a 3-D user-specific exposure latent that the twin and the 8-D pipeline don't
   model.** In the SVD of the user × item click matrix (row^0.4 / col^0.35 normalised, warm-up and train clicks),
   real dims 2–4 are not popularity (R² on log impressions/clicks 0.07, 0.01, 0.22). Each user's **skipped**
   impressions have a mean on those dims that is stable across odd and even events: split-half correlation
   **0.86 / 0.86 / 0.84 on real, 0.04 on the twin**. That mean correlates **0.81 / 0.79 / 0.75** with the user's own
   click coordinate. On taste dims 5–12 the same numbers are 0.09–0.21 and about 0, which is why H5 and G1 ("slates
   are taste-free") were right within the 8-D space and missed this. With k-means (k = 4) on the exposure dims,
   CTR is 0.0855 on rows from the user's main exposure group and 0.0566 on other rows. (`exposure_latent.py`)
2. **The real click data has more reproducible structure than the twin.** In split-half canonical correlations of
   the item subspace (users split in half, items with ≥ 10 clicks in each half), the twin shows 9 dimensions at
   ≥ 0.75 and then a cliff to 0.03–0.06. Real data shows 13 dimensions at ≥ 0.75, then 10 more at 0.37–0.71, and
   noise from about dimension 25. (`canon_splithalf.py`, `K=40`)
3. **The extra dimensions carry choice signal on real data and none on the twin.** A cross-fitted diagonal
   conditional logit on per-dimension products (VAL_DAY=4 first clicked events, 30k events): ft PCs 1–8 score
   0.7928; ft PCs 1–14 score 0.7946 (real) against 0.7990 → 0.7974 (twin). Stacking SVD-24 products onto ft-8
   gives 0.7978 (real, +0.005) against 0.7991 → 0.7991 (twin, 0). Exposure products alone add +0.0009 to +0.0018. The learned weights are about 4.3 on PCs
   1–8 and 1.2–1.9 on PCs 9–14, and on SVD dims 2–4 they are 1.3–2.3 against about 4.5 on the taste dims.
   (`diag_metric_within.py`)
4. **But the production GBDT already holds that information.** Adding the cross-fitted learned-metric score as
   λ·(event-centred score) to `logit(pt2tsf20_pva_lgb)`, with λ fitted on one half and scored on the other: +0.0001
   global, and +0.00005 for the ft-8 control. The exposure-only score adds 0.0000 in every history-length segment,
   including users with 0–5 clicks. The SVD-K and co-show features (`svd_*`, Luka's `cooc_cos`) already carry it.
   (`gbdt_residual_score.py`) **So a new GBDT feature from this fact is dead.** Only Q4, a structural model or new
   family, and a corrected twin remain.
5. **Other checks are closed:** raw-data integrity, has-click structure and simple recombination.
   - Raw data: no history timestamp ≥ the event or ≥ the cutoff, in train or eval. Every train-window history
     click matches a logged train click (no hidden events). No duplicate items in a slate. Eval has 52,939 users
     and one event each, with delay since the cutoff from 0 to 168 h (median 17 h).
   - Has-click: no carry-over from the previous outcome once the leave-two-out user mean is used (all gaps within
     ±0.002). Warm-up click-rate evidence for c_u adds +0.001 event AUC beyond the target event's own history
     features.
   - Recombination: event-level recalibration of Σp, S^a·share, and separate P(any)/share blending of LGB + MNL
     all give ≤ +0.00000 over a plain logit blend.

---

**Rank (ceiling × P ÷ cost), discoverer round 1:** Q5 (≈+0.002 × 0.10 ÷ 0.15 d) > Q7 gate (≈+0.002 × 0.08 ÷ 0.1 d) > Q3 (≈+0.003 × 0.3 ÷ 1.5 d; the most likely real lever, so start it right after the two cheap ones) > Q6 (+0.002 × 0.08 ÷ 0.5 d) > Q4 (+0.002 × 0.1 ÷ 0.75 d; its step 0 twin is also the gate for Q1/Q6/Q7).

## Q5 [OPEN] Repeat-row specialist for the cross-event ranking

**Mechanism.** Repeat candidates are 2.5% of rows, but 12% of positives, with CTR 0.30. The pair-loss
decomposition of tsf20 on validation (1 − AUC = 0.1869):
- non-repeat positives ranked below repeat negatives: **0.0129**
- repeat positives below non-repeat negatives: 0.0020
- repeat vs repeat: 0.0007

Within-repeat AUC is only 0.685, against 0.802 for non-repeats. Repeat negatives sit above most non-repeat
positives. The GBDT models repeats with ~140 features tuned for the 97.5% majority. A specialist fitted only on repeat
rows, with the generator's repeat-specific mechanics, could sharpen P(click | repeat):
- prior click count of the item, its recency rank and age in the visible window
- the leave-one-out taste of the item (γ de-attenuation 0.02 → 0.55 was confirmed)
- c_u and the strength of the other 9 candidates

**Why ≥ +0.002 is plausible (P ≈ 0.1).** The repeat-involving loss is 0.0156 of AUC. Moving within-repeat AUC from
0.685 to about 0.72, with better calibration of repeat negatives against the non-repeat bulk, would recover 10–15%
of it, i.e. +0.0015 to +0.0025. No specialist for this segment has been tried (grep: none; B was a sparse-user
specialist).

**Test spec.**
1. Train rows: `in_hist_cnt > 0` rows from the tsf20 training cache (`data/pt2tsf20_*` features; if `Xtr` isn't
   cached, rebuild with the same env as tsf20).
2. Fit LightGBM on the repeat rows only, with 2-fold by user, logloss. Features: all 141, plus LOO taste of the
   candidate (`r4`/Fable LOO code), the competitor log-sum-exp excluding the candidate, and the count/recency
   interactions.
3. Replace the GBDT prediction on repeat rows with `logit p' = logit p_gbdt + α·(logit p_spec − logit p_gbdt)`, with
   α chosen on one fold.
4. Report global AUC vs tsf20 alone, with a 150-draw paired user bootstrap. Script `r5l_repeat_spec.py`.

**Pass.** ≥ +0.0008 global with CI > 0. Then also test on top of the team blend.

**Leak.** Use only pre-cutoff repeat state (the same features as the GBDT). LOO taste must leave out clicks of that
item **before** the cutoff only, never the target.

**Cost.** 3–4 h. RAM is small: about 12k val repeat rows and about 170k train repeat rows.

## Q7 [OPEN] Heteroscedastic users in the item fit (per-user β_u learned jointly), gated by split-half item reliability

**Mechanism.** β_u heterogeneity is real (round 1: split-half +0.10 vs a +0.007 null), but it entered only as a
GBDT feature on the user's own rows (+0.0000). Item vectors are still fitted as if every user's click were equally
informative. Real item split-half reliability is **lower** than the twin's (c_AB 0.537 vs 0.602), which fits
heteroscedastic users (and the exposure latent) that the twin lacks. T3/T4 (round 5b) say items are data-limited
and that +0.004 global needs about +0.01 item cos. Down-weighting near-random clickers is the one way to add
effective data per item without new data.

**Why ≥ +0.002 is plausible (P ≈ 0.08).** Assume real c_AB recovers half of the 0.065 real-vs-twin gap, and that
item cos-to-truth moves by about as much as c_AB (on the twin, c_AB 0.60 went with a true cos of about 0.78–0.83). Then
cos rises by about +0.008, which T4's mapping (+0.01 cos ≈ +0.004 global) turns into about +0.003 global.

**Test spec.**
1. In `sphere_fit.py`, add a per-user log-temperature t_u (L2 prior 1/σ² with σ = 0.3; `--ucu`-style flag `--bu`)
   so that the utility is `β·exp(t_u)·q_e·v_k`. Fit jointly. Check that it still reports within-event AUC on the
   first events.
2. Gate, non-circular: run `splithalf.py` on item vectors from the `--bu` fit vs the baseline fit (the same user
   split, seed 0). Report c_AB at support ≥ 1/10/50.
3. If c_AB rises by ≥ 0.02 at support ≥ 10, rebuild the tsf20 cache with the new vectors and score the LightGBM
   standalone plus greedy.

**Pass.** c_AB +0.02 **and** cache LightGBM ≥ +0.0008 global. Otherwise DEAD at the gate (cheap stop).

**Leak.** None new. t_u is fitted on pre-cutoff events only.

**Cost.** Gate: 1–2 h. Full: plus one cache rebuild (6.6 GB, alone).

## Q3 [DEAD as specified, 30 Oct discoverer round 2: superseded by the cheap Q14 gate] Independent second lineage (rebuild of ACTOR-ALCHEMIST's representation families) as a blend family

**Discoverer round 2 note.** The premise "about as strong" is false: on our own VAL_DAY=4 events AA's V31 is 0.8089
vs our team 0.8142 (RESULTS Q0). With the calibrated blend model, a partner 0.004 weaker at ρ 0.966 adds about
+0.0004 (`diag/blend_calib.py`: +0.00054 binormal at dA −0.004, the model runs ~15% optimistic on our own pairs). A
1.5-day rebuild that only matches AA is therefore worth ≈ +0.0004. Only build further if Q14's gate shows a family
that is both independent and strong.

**Mechanism.** Our families are all one lineage (SVD → fine-tune → 8-sphere → GBDT/MNL net). Their pairwise rank
correlations on validation are 0.968–0.998. The best greedy additions add +0.0003 to +0.0006 (measured, 30 Oct, vs
tsf20: MNL tsn24 ρ 0.988 → +0.00063; wk12 ρ 0.968 at −0.0046 AUC → +0.0003). ACTOR-ALCHEMIST's public V31 eval
predictions (`assets/reference.csv.gz`, public since 26 Oct) have **Spearman 0.966** with our board submission
`submission_team_greedy_tsn.csv` (ours vs our older 0.826853 submission: 0.998). Rank disagreement is broad (ρ 0.964
on non-repeat rows, 0.95 on sparse users), not tied to one segment (`diag/aa_vs_ours_eval.py`). Their local Jan26
AUC (0.83200, ensemble) is about our day-6 single model (`pt2d6w` 0.83262). So a second lineage that is about as
strong and that much less correlated is the biggest diversity source we know of.

**Why ≥ +0.002 is plausible.** At equal strength, blend gain grows roughly with 1 − ρ. Ours: 1 − ρ ≈ 0.01 gives
≈ +0.0005. At 1 − ρ ≈ 0.034 that scales to about +0.0015 to +0.002, and more if the new lineage gets its own GBDT
features. The timing also fits the 36-h band: the public CSV appeared 26 Oct 15:03, and the jumps came between
28 Oct 22:10 and 30 Oct (see the repo news in the final report; using their CSV directly is a rules question, not
queued).

**Test spec.**
1. Source (read, don't copy; the repo has no licence): `github.com/ACTOR-ALCHEMIST/tech-arena-phase1`,
   `full_project/README.md` and `TRAINING.md` (component map), and `features.py` / `models.py` at the root (V31 MLP).
   Families to rebuild:
   - SGNS item2vec on click histories (8/16-d)
   - implicit ALS on the click matrix (16/32-d)
   - a spectral embedding: top-k eigenvectors of the normalised co-click graph, k about 32–88
   - "exposure-supervised MF": clicked vs shown-not-clicked, with free item bias
2. Head: an 11-way softmax MLP over the 10 candidates plus no-click, with a candidate-shared MLP
   (512 → 256 → 128 on per-candidate features: dot products / cosines of each family, counts, repeat features) and a
   64-d event-context branch (user stats, time). Train as they do: features from a snapshot before the first target
   day, targets = the next 3 days' events.
3. VAL_DAY=4: snapshot at day 1 for targets days 1–3 (or reuse our cutoff machinery). Score our standard val rows
   (`data/pt2tsf20_Rva.npy` order), save `data/r5l_aa_va.npy`, then run `team_greedy.py` with it added.
4. Metric: standalone global AUC; Spearman with `pt2tsf20_pva_lgb`; team greedy held-out folds.

**Pass.** Standalone ≥ 0.808 with ρ ≤ 0.975, **and** team greedy ≥ +0.0008 on held-out folds with all folds > 0.
Then build the eval-cutoff version and submit one blend. Kill early if standalone < 0.80 after the first family.

**Leak / eval-availability.** Everything is pre-cutoff clicks and impressions. Keep the snapshot strictly before
the targets. No eval labels are involved.

**Cost.** About 1–1.5 days of executor time. CPU is fine: their inference ran in 54 s on an M2, and training a
3-layer MLP on about 300k events takes minutes per epoch. Peak RAM: keep the spectral eigensolve at k ≤ 64 on a
50k × 50k sparse matrix (< 2 GB).

## Q6 [DEAD by diagnostic, 30 Oct discoverer round 2: premise falsified, the mechanism moves to Q11/Q12] Learned anisotropic metric beyond 8 dims inside the structural scorers (ARD sphere fit / posterior)

**Discoverer round 2 note (`diag/sphere_pcs.py`).** The extra dims aren't taste. On the production ft k20 vectors
(all-item PCA, as `USE_SPH`), PCs 1–8 have R² ≤ 0.01 from the label-free impression embedding, but PCs 9–19 have
R² 0.50–0.77: they are the sampler's exposure space learned through clicks. The 8-sphere is already taste-pure;
9 taste PCs give 0.7936 within vs 0.7933 for 8. Widening it with equal weights costs −0.016 within (PCs 1–14 0.7769).
So the real data is **8 taste dims (like the twin) + about 10 exposure dims**, and round 1's "13+ dims, weights 1.2–1.9
on PCs 9–14" was the exposure effect. An ARD taste sphere has nothing to find. The exposure part is Q11/Q12.

**Mechanism.** Diagnostics 2 and 3: real choice depends on about 12–14 ft dimensions with unequal scales (about 4.3
on PCs 1–8, 1.2–1.9 on 9–14). Our structural scores hard-truncate at SPH_D=8 and normalise:
- `sph_*`, the vMF `post*` features (`postF`, `postU`, `postJ` and their pclick/pany), the sphere fit
- the MNL nets' sphere inputs

That throws away PCs 9–14 in every model that isn't the raw GBDT. Anisotropy is new: R2's "Ω ≈ I" test was within
the 8-D projection.

**Why ≥ +0.002 is plausible (P ≈ 0.08).** The structural scores are the GBDT's strongest inputs, and the MNL net is
the best blend partner (+0.0006). Within-event, the 14-D diagonal metric is +0.0018 over 8-D on real and −0.0016 on
the twin. Diagnostic 4 reads about 0, so the GBDT already gets this from its 14-D `ft_*` / `svd_*` inputs. What it
can't get is better structural *models*. The route is a **standalone MNL / posterior family** at the higher
dimension, not a feature.

**Test spec.**
1. Run `sphere_fit.py` with `SPH_D=12` (it reads `pipeline.SPH_D`) and a learned per-dim log-scale vector (12
   params, initialised to the diagonal weights from `diag_metric_within.py`). Use a utility of
   `β · Σ_d exp(s_d) q_d v_d` instead of `β · q·v`. Unit-norm projection after each step stays.
2. Rebuild the vMF posterior features at `SPH_D=12` (ARD-scaled inputs) into a cache `pt2ard12`.
3. Score: (a) the structural `postU_pclick` standalone global AUC vs `SPH_D=8`; (b) a standalone MNL net on the cache;
   (c) team greedy.

**Pass.** (a) ≥ +0.002 standalone on the structural score, **and** (c) ≥ +0.0005 greedy. Gate on the Q4 twin: on
that twin the 12-D ARD fit must beat 8-D; on the old twin it should not.

**Leak.** Same as the production pipeline (pre-cutoff only).

**Cost.** One pipeline cache rebuild (about 6.6 GB peak, so it must run alone) plus 2 h of nets. About 0.5 day.

## Q4 [OPEN, step 0 superseded by Q13 (twin v2); step 1 superseded by Q11] Exposure-latent structural family plus an exposure-aware twin

**Discoverer round 2 note.** The spec below assumes 3 exposure dims and a utility term b·s_u·e_i. Round 2 measured
about 10 exposure dims (`diag/sphere_pcs.py`), a hinge-shaped effect (`diag/expo_shape.py`) and **no** effect on P(any)
(`diag/expo_hasclick.py`). Use Q13 for the twin and Q11 for the family.

**Mechanism.** Diagnostic 1: the sampler shows each user items from a user-specific region of a 3-D item space
(about 4 soft groups). The user's click coordinates on those dims follow their exposure (r ≈ 0.8), and the dims carry
within-slate choice weight (diagnostic 3). Our structural models put everything on S⁷: the sphere fit, vMF
posterior, `post*` and MNL nets on sphere features. They treat this as noise, and the twin can't produce it. The
GBDT residual is ≈ 0 (diagnostic 4), so the only routes left are (a) a structural scorer or net that models it
explicitly as a **new family** for the blend and (b) fixing the twin that gates Q1/Q2 and every ceiling in round 5b.

**Why ≥ +0.002 is plausible (low probability, P ≈ 0.1).**
- The simple-model within-event gap between real and twin from the extra dims is about +0.005 (diagnostic 3). That
  is the size a structural model could convert if it isn't fully redundant with the GBDT.
- The round-5b ceilings (true P(any) worth only +0.008; "+0.004 needs +0.01 item cos"; the IIA null) all come from a
  twin without this mechanism. If exposure-segment structure changes those ceilings, it re-opens the has-click
  channel.

**Test spec.**
- **Step 0, twin (2 h).** Add to `twin.py` a user exposure latent s_u ∈ R³ and item loadings e_i ∈ R³, taken from the
  real click-SVD dims 2–4 (`diag/exposure_latent.py` builds `V[:,1:4]` and the user exposure centres `Sx`). Sample
  each slate's non-repeat items with P(i) ∝ w_i · exp(a · s_u·e_i). Fit a by matching the real split-half
  exposure-centre reliability (0.86). Add a utility term b · s_u·e_i, with b fitted by matching the real diagonal
  weight ratio (≈ 0.4 of the taste weight). **Gate:** `canon_splithalf.py` and `exposure_latent.py` on the new twin
  must reproduce the real numbers (≥ 12 dims at ≥ 0.75; exposure split-half ≥ 0.8). Then re-run `r5b_iia.py`
  (T1 null) and `r5b_twin_decomp.py` on it and append to RESULTS.md. Pass for step 0: the twin's has-click ceiling or
  IIA null moves by more than its SE. If not, still keep the twin for gating Q3/Q5/Q6.
- **Step 1, family (4 h).**
  1. In `slatenet.py` (or a copy `r5l_expnet.py`), add per-candidate inputs: e_j (3), the user exposure centre from
     **all** pre-cutoff impressions plus the target slate (3), their products (3), and the 14 ft-PC products with a
     learned per-dim scale (ARD).
  2. Train the standard 8-epoch recipe on the tsf K20 cache (VAL_DAY=4).
  3. Score standalone and in `team_greedy.py`.

**Pass.** The net standalone ≥ 0.8130 **and** team greedy ≥ +0.0006 over the current team pool (held-out folds, all
> 0). Otherwise DEAD.

**Leak / eval-availability.** Exposure centres use impressions only (label-free). Pre-cutoff impressions plus the
eval slate itself are available at eval. Don't use any user's later slates (the transductive leak warning of 29 Oct
applies only to "re-shown later", but keep to pre-cutoff plus the target slate).

**Cost.** 0.5–1 day. RAM < 3 GB (the SVD is k = 12 on the sparse click matrix).

---

### Spawned by Q0 (AA reverse-engineering, 30 Oct). Evidence in RESULTS.md Q0, `data/aa/seg*.txt`, `data/aa/valcoh.txt`

**Rank:** Q8 > Q10 > Q9. AA is 0.005 weaker than our team on validation, so its *mechanisms* matter more than its
CSV. The disagreement is 89% within-event and grows with time since the user's last click. That points at one
clear modelling difference (Q8).

## Q8 [DEAD 30 Oct: hour-decay hurts standalone in every delay cohort (tau=inf best); residual -0.00007 [-0.00022,+0.00006]; see RESULTS.md] Event-clock history profiles: hour-decayed candidate × history similarity across embedding families

**Mechanism.** AA builds every taste feature on an event-relative clock. For each family (co-click counts, ALS,
SGNS, spectral 8–64, fresh MF, sphere fits, consensus) it computes the candidate's cosine with each history click,
then aggregates:
- mean and max;
- last 1, 3 and 5 clicks;
- exponential decays with τ = 6, 24 and 168 h on the click's age at the event;
- repeats decayed with τ = 0.5, 3 and 30 days;
- co-click sums decayed with τ = 12 h, 3 d and 30 d.

(Source: `data/aa/repo/features.py`, `describe()` and `co_features()`; read it, don't copy it.) Our profiles are
mostly positional: `svd_last_cos`, `svd_mean_cos` and `svd_max_cos`, `ft_hist`, `sph_hist`, `tr_*`. The only time
inputs are `in_hist_age_h`, `h_since_last_h` and `hrs_since_cut`.

On eval, within-event agreement with AA falls from 0.942 (last click < 6 h ago) to 0.892 (≥ 168 h). AA ranks
repeats < 24 h old higher (+0.011) and repeats ≥ 7 d old lower (−0.0085). On validation, AA trails us by 0.0053
overall but only **0.0016 on delay ≥ 48 h**, the cohort where the clock matters most. The GBDT can't rebuild an
age-weighted profile from per-row scalars: the weights sit inside the 20-item history sum.

**Why ≥ +0.002 is plausible (P ≈ 0.12).** 17% of validation events are 24 h+ after the cutoff, and the AUC there is
0.787–0.799 against 0.821 at 0–24 h. Closing a third of AA's relative edge on those rows (their gap is 0.004 smaller
there) and adding a small within-event gain on the rest gives about +0.0005 to +0.0015. Ceiling +0.002 if the
decayed profiles also sharpen repeats (12% of positives).

**Test spec.**
1. `r5l_decay_feats.py`. For the ft-14 vectors, the sphere vectors and the SVD-K vectors of the tsf20 cache build:
   - cos(candidate, history_k) weighted by exp(−age_k/τ) for τ ∈ {6, 24, 168} h (normalised by the weight sum);
   - the last-3 mean;
   - each feature's in-slate relative (minus the event mean).
   Also build co-click counts c(candidate, h_k)/√(pop·pop) summed with exp(−age/τ) for τ ∈ {12 h, 3 d, 30 d},
   and repeat decay sums for τ ∈ {0.5, 3, 30} d. That is about 40 columns. Ages are measured from the event
   timestamp, using pre-cutoff history only.
2. Residual LightGBM on `logit(pt2tsf20_pva_lgb)`, ± the new block, 2-fold by user (the `diversity_test.py`
   frame). Use a 150-draw paired user bootstrap. Report by delay cohort (0–24, 24–48, 48+).
3. If it passes, add the block to `pipeline.py` behind `DECAY=1`, rebuild the tsf20 cache (6.6 GB, alone) and run
   team greedy.

**Pass.** Residual ≥ +0.0006 global with CI > 0, **and** delay-48+ ≥ +0.001. Kill if global < +0.0002.

**Leak.** History ages are computed from history timestamps before the event (all are < the cutoff, checked).
Co-click counts come from pre-cutoff clicks only. No target-window data.

**Cost.** 3–4 h (residual test). RAM about 2 GB: 479k validation rows × 40 columns plus the 20-item history tensor.

## Q10 [DEAD 30 Oct: held-out weighted AUC +0.00003 (3 folds, one negative); greedy insensitive to cohort mix; no file] Eval-matched validation weights for greedy selection (delay × history-length cohort weights)

**Mechanism.** AA picks blend weights on a validation AUC reweighted to the eval's label-free cohort distribution
(history length 0/1–4/5–9/10–19/20 × known user; `cohort_diagnostics.json`). Our VAL_DAY=4 rows cover a delay
of 0–72 h, while eval covers 0–168 h (median 17 h; 17% are ≥ 48 h). The cohort AUCs differ a lot (0.815 at 0–24 h,
0.786 at 48 h+), and the families' relative strength changes by cohort (AA is near parity at 48 h+). So the greedy
weights may be tuned for the wrong mix.

**Why ≥ +0.002 is unlikely (P ≈ 0.05; ceiling about +0.0005).** It's cheap and can only re-weight families we
already have. It earns its place by also deciding how much weight long-delay specialists (Q8) get.

**Test spec.**
1. In a copy of `team_greedy.py` (`r5l_greedy_w.py`), give each validation event a weight w = p_eval(cohort) /
   p_val(cohort).
   - Cohorts: delay 0–12/12–24/24–48/48+ h × h_len 0/1–4/5–9/10–19/20.
   - Delay 72–168 h has no validation rows, so map eval ≥ 48 h onto the validation 48 h+ cohort.
   - Weighted AUC: use `roc_auc_score(..., sample_weight=row weights)`.
2. Run Caruana on weighted AUC. Compare the held-out 2-fold *weighted* AUC of weighted vs unweighted selection.
   Report the unweighted number too.
3. Report how the weights move. If no family gains or loses ≥ 3 of 48 picks, mark it DEAD.

**Pass.** Weighted held-out AUC ≥ +0.0002 on both folds. Then build the eval file.

**Leak.** None: the cohort counts are label-free eval statistics.

**Cost.** 1 h, < 2 GB.

## Q9 [OPEN] Full-slate context: mean / max / std of every feature over the 10 candidates as per-candidate inputs

**Mechanism.** AA's head feeds every candidate the slate aggregate (mean, max and std over the 10 candidates of all
323 features, through a 64-d context MLP). It also computes the outside (no-click) logit from that same aggregate.
Our GBDT has slate-relative versions (`_dmax`, `_rk`, `_evlse`, `_evmean`) for only about 20 of 141 columns. AA's
between-event disagreement with us (11% of the rank variance) correlates +0.25 with its own P(any). Its P(any)
ranks h_len 1–4 users lower (−0.012) and new users higher (+0.011), so its slate-level model of P(any) differs from
ours.

**Why ≥ +0.002 is plausible (P ≈ 0.05).** Event-level recalibration of our model has measured ≤ +0.00015 so far
(diag 5). A full-feature aggregate is a richer input than the event summaries tried, but the prior is low. Q1 covers
the outside-option *structure*. This item is about the GBDT *inputs* only.

**Test spec.** `r5l_slate_ctx.py`:
1. On the tsf20 validation cache, add the event mean and std of all 141 columns. Drop constants (per-event
   features). That is about 230 new columns, built as float32 in chunks.
2. Run the residual LightGBM on `logit(pt2tsf20_pva_lgb)`, 2-fold by user, and bootstrap it.
3. Report global, within-event and has-click AUC.

**Pass.** ≥ +0.0006 global with CI > 0. Otherwise DEAD.

**Leak.** None: only same-slate features, which are available at eval.

**Cost.** 2 h. RAM about 1 GB for the 230 × 479k float32 block in the residual model. Training rows: subsample
to 1.5M.

---

### Discoverer round 2 (30 Oct): the exposure effect, measured; AA verdict

Scripts in `docs/R5_LOOP/diag/` (each < 10 min, < 2 GB): `sphere_pcs.py`, `expo_shape.py`, `expo_hasclick.py`,
`expo_drift.py`, `impr_prior.py`, `canon_volume.py`, `blend_calib.py`. Executor context used: `r5b_bilin_stack.py`
(bilinear exposure term e_uᵀA f_i, residual on tsf20: 0.81407 vs base 0.81308, **+0.00099**; +0.00156 [+0.00131,
+0.00189] vs the residual "none" arm, which itself loses 0.00056).

1. **Real data = 8 taste dims + about 10 exposure dims.** Production ft k20 PCs 1–8: R² ≤ 0.01 from the impression
   embedding (label-free, impression SVD k=24). PCs 9–19: R² 0.50–0.77. The 8-sphere is taste-pure. (`sphere_pcs.py`)
2. **The exposure effect is independent of taste, additive in logit and hinge-shaped.** Non-repeat VAL_DAY=4 rows,
   cos(e_u, f_i), e_u = mean factor of the user's pre-cutoff skipped impressions: corr with the taste cos −0.001.
   CTR by exposure decile is 0.0461 0.0466 0.0463 0.0481 0.0492 0.0533 0.0577 0.0624 0.0698 0.0861, i.e. logit flat
   at −3.03 for deciles 1–4, then convex up to −2.36. Within each taste tercile the top-vs-bottom-decile logit lift is
   +0.50 / +0.57 / +0.78. (`expo_shape.py`)
3. **Exposure moves shares, not P(any).** Event has-click AUC from logit Σp(tsf20) 0.6709; adding slate exposure
   stats (mean, max, top-3, LSE) 0.6705 (cross-fitted). Exposure-LSE alone is 0.5263. (`expo_hasclick.py`) So any
   exposure term must enter the within-slate shares only, not the no-click logit.
4. **Exposure state is static.** Day-to-day correlation of per-user exposure means is 0.827 at lag 1 and 0.800 at lag
   6 (factor 2). Recency weighting of e_u is closed. (`expo_drift.py`)
5. **Impressions carry no taste information.** Impression embedding → ft PCs R² ≈ 0 on taste PCs. Shrinking rare
   items towards an impression prior loses −0.05 to −0.22 within. Closed. (`impr_prior.py`)
6. **Data volume barely changes the dimension count.** Split-half canonical corr ≥ 0.75: 12 dims with day-4 clicks,
   13 with all clicks (warm-up clicks dominate, +22% clicks). An "eval-volume K" lever is closed. (`canon_volume.py`)
7. **Ceiling for exposure.** A taste-8 score (within 0.7933) plus an independent exposure score at its standalone
   within 0.5821 gives 0.8006 by the binormal sum (+0.0073 within-event). The GBDT already has part of this (ft PCs
   9–19 are inside `ft_*`; expo residual +0.0009 within), and bilinear adds +0.001 global. The rest is the target
   of Q11/Q12.
8. **AA (Task A).** See the final report; RESULTS Q0 has the executor's full numbers. My independent binormal model
   (`blend_calib.py`, twin truth AUC 0.906 as anchor) predicts +0.00072 for tsn24 at ρ 0.988 (observed +0.00062) and
   gives an equal-strength partner at ρ 0.966 +0.0021, at dA −0.002 +0.0012, at dA −0.004 +0.0005. AA at −0.004 to
   −0.005 is worth ≈ +0.0004 to us, matching the executor's +0.0004 to +0.0007.

## Q11 [RUNNING: round-5b agent, 30 Oct; GBDT family from the tsn24 caches first (a tsf20 cache rebuild needs 6.6 GB), then MNL nets] Share-only, hinge-shaped exposure utility in every production family (GBDT cache, MNL nets, structural posterior)

**Mechanism.** Facts 2 and 3. The generator adds a taste-independent exposure bonus g(e_u, f_i) to the item's
share. It is flat for the bottom 40% of cos(e_u, f_i), then convex (+0.67 logit at the top decile), and it doesn't
change P(any). The executor's bilinear term is linear in e_uᵀA f_i, it was tested only as a residual stack, and the
residual frame itself costs −0.00056. Our MNL nets put every utility into one softmax with the no-click option, so
an exposure input there would also raise P(any), wrongly.

**Why ≥ +0.002 is plausible (P ≈ 0.25).**
- The bilinear residual is already +0.00099 global over tsf20.
- Moving it into the cache (no residual handicap) has measured +0.0005 for comparable blocks (bil vs none +0.00156
  against +0.00099 vs base).
- A hinge or MLP shape fixes the misfit of a linear term on 40% of rows. On the decile curve, a linear-in-cos fit
  is off by about 0.1–0.15 logit in deciles 1–4 and 10.
- The MNL and posterior families get the term for the first time (the MNL net is our best blend partner).
- Fact 7 leaves up to +0.007 within-event of headroom above taste-only.

Together that is +0.0015 to +0.0025 on the team blend. These are the only measured +0.001-class single-model gains
this round.

**Test spec.**
1. `r5l_expo_g.py` (built on `r5b_bilin.py`). Replace e_uᵀA f_i with g = MLP([e_u⊙f_i, cos, |e_u − f_i|]),
   2 × 32 units with a softplus output, inside the 10-way share softmax only. Keep the no-click logit from taste-LSE
   + c_u only. e_u comes from pre-cutoff skipped impressions plus the target slate's own 10 items (label-free,
   eval-available). Use k=24 factors, then k=48.
2. Residual stack vs the bilinear arm, same frame as `r5b_bilin_stack.py`. **Gate:** ≥ +0.0003 over `bil`.
3. Production (whether or not the shape gate passes, given bil +0.001):
   - add `expo_g`, `_dmax`, `_rk` and `_evlse` as columns in `pipeline.py` behind `EXPO=1`, at every cutoff and at
     eval;
   - rebuild the tsf20 cache (alone, 6.6 GB) and score the LightGBM standalone;
   - add g as a share-only input to `slatenet.py` (added to the 10 candidate logits, not to the outside logit);
   - run team greedy on held-out folds.

**Pass.** Cache LightGBM ≥ +0.0010 standalone **and** team greedy ≥ +0.0012 held-out, all folds > 0. Then build
eval families and probe once.

**Leak.** e_u uses impressions only (label-free): pre-cutoff slates plus the target slate. Never use the user's
later slates. f_i is the impression SVD on pre-cutoff impressions; at eval, train impressions are all pre-cutoff.

**Cost.** Gate 2 h; production 0.5 day (one cache rebuild plus nets). Tell Luka. His SLATE `cooc_cos` features are
the nearest overlap, and the families should share one definition.

## Q12 [OPEN] Two-subspace joint fit: re-fit the taste sphere with the exposure term in the choice likelihood

**Mechanism.** The taste sphere (`sphere_fit.py`, vMF `post*`, `sph_*`) is fitted as if every click were taste. Fact
2 says clicks in the user's top-exposure decile are about 1.9× as likely for exposure reasons alone. So 10–20% of
click evidence is exposure-driven noise for taste. It also mis-weights skips: a skipped high-exposure item is stronger
evidence against taste than a skipped off-region item, and the current Rocchio weights every skip equally. Fitting
z_ij = β q_u·v_i + g(e_u, f_i) + b_i with v_i on S⁷ (g from Q11, frozen or joint) removes both biases, in the
data-limited item vectors that T3/T4 say are the main reservoir.

**Why ≥ +0.002 is plausible (P ≈ 0.12).** T4: +0.01 item cos ≈ +0.004 global. Removing a structured noise
component worth ~15% of click variance from about 80 clicks/item is roughly a +0.005–0.01 cos effect by the n-scaling
of T3 (true-U oracle +0.011). The posterior features are the GBDT's strongest inputs, so the gain stacks rather than
being absorbed. This is new: no fit so far has had an exposure term (`r5b_joint.py` and `sphere_fit.py` are
taste + c_u + γ only).

**Test spec.**
1. In a copy `r5l_sphfit_x.py`, add the frozen bilinear/g term from Q11 to the candidate utilities in the share part
   only. Fit at the day-4 cutoff.
2. Non-circular gate: `splithalf.py` c_AB of the new vs old sphere vectors (same user split). Then within-event
   AUC of the taste-only part (g dropped) on VAL_DAY=4 first events, mean-history and Rocchio queries.
3. If c_AB rises by ≥ 0.01 or taste-only within rises by ≥ 0.002: rebuild the `post*`/`sph*` features with
   `SPHFIT_TAG=_x` (one cache rebuild), score standalone, then team greedy.

**Pass.** Gate as in step 3, then cache LightGBM ≥ +0.0008 over tsf20. Otherwise DEAD at the gate.

**Leak.** Same as `sphere_fit.py` (pre-cutoff events only). g uses label-free impressions.

**Cost.** Gate 2–3 h after Q11 step 1; full plus one cache rebuild.

## Q13 [OPEN] Twin v2: 8 taste + about 10 exposure dims, hinge share-only exposure; re-derive the round-5b ceilings

**Mechanism.** Every round-5b ceiling comes from a twin without exposure (T2 user-side "at its limit", T3/T4 item
cos, perfect has-click +0.008, the IIA null): the 0.906 truth, the +0.09 share headroom, "+0.004 needs +0.01 cos".
The real generator has a share-level exposure term of about 0.7 logit range (fact 2) on top of 8-D taste. With it,
the twin can say how much of the remaining gap is the exposure term (measurable from impressions at reliability
about 0.8, fact 4) and how much is taste. That decides whether to spend the last 4 days on Q11/Q12 or elsewhere.

**Why ≥ +0.002 is plausible.** This is a gate, not a gain. It earns its place if the new twin shows a perfect
exposure term worth ≥ +0.005 global over our pipeline, which fact 7 (+0.007 within, simple model) makes likely.

**Test spec.**
1. In `twin.py`, give items f_i = the real impression-SVD factors (k=24, dims 2–24). Draw each non-repeat
   candidate with P ∝ w_i·exp(a·cos(s_u, f_i)), with s_u = the real user exposure means. Add the share-only bonus
   h(cos) = the fitted hinge from `expo_shape.py` to the chosen-item logits, but not to the outside option.
2. **Gates:**
   - `expo_shape.py` reproduces the decile curve within ±0.003 CTR;
   - `sphere_pcs.py` shows about 10 exposure PCs with R² ≥ 0.5;
   - `expo_hasclick.py` shows ≤ +0.001.
3. Re-run `r5b_twin_decomp.py` on it with the truth split into taste-only and taste+exposure. Then run
   `r5b_bilin_stack.py` on the twin, to check that the bilinear recovers what the twin says it should.

**Pass.** Report the numbers. If a perfect exposure term is worth ≥ +0.004 over pipeline+bilinear on the twin, put
Q11's MLP shape and Q12 first. If < +0.001, close the exposure line.

**Leak.** Twin only.

**Cost.** 3 h.

## Q14 [OPEN] Cheap gate for the AA lineage: SGNS item2vec on click sequences, residual-stacked

**Mechanism.** Of AA's families, SGNS is the one furthest from ours: negative-sampled skip-gram on time-ordered click
sequences, no impressions. In AA's iteration path it is the single biggest step (ALS 0.678 → sampled-feedback
low-dim representation 0.804 on Jan26). Spectral co-click already overlaps Luka's `cooc_cos`, and exposure-MF
overlaps our ft/MNL.

**Why ≥ +0.002 is plausible (P ≈ 0.04).** Only if SGNS carries sequence (order) information our order-free
SVD/ft/sphere lack. Q8 (event-clock profiles) tests the time side; this tests the representation side. The
expected value is +0.0003 to +0.0005, and it's kept because the gate is about 1.5 h.

**Test spec.**
1. `r5l_sgns.py`: gensim Word2Vec (sg=1, negative 8, window 5, dim 16, epochs 30; 8 workers) on each user's
   pre-cutoff click sequence (warm-up + logged, time order, cutoff day 4).
2. Per row:
   - cos(candidate, mean history), max, and last-3;
   - each feature's in-slate dmax.
3. Residual LightGBM on logit(tsf20), 2-fold by user, 150-draw paired bootstrap. Also report Spearman(SGNS cos,
   `ft_hist`) on rows.

**Pass.** Residual ≥ +0.0005 with CI > 0. Then dim 8/32 and a cache rebuild. Otherwise close the AA lineage line
for good.

**Leak.** Sequences strictly before the cutoff. Eval: all train-window clicks.

**Cost.** 1.5 h, < 2 GB.

---

**Re-rank of all OPEN items, discoverer round 2** (ceiling × P ÷ cost):
1. **Q11** (+0.002 × 0.25 ÷ 0.6 d; built on the one measured +0.001).
2. **Q13** (gate for Q11/Q12; 3 h; run in parallel with Q11 step 1 if RAM allows).
3. **Q12** (+0.003 × 0.12 ÷ 0.4 d; after Q11 step 1).
4. Q8 (+0.0015 × 0.12 ÷ 0.15 d).
5. Q5 (+0.002 × 0.10 ÷ 0.15 d).
6. Q7 gate (+0.002 × 0.08 ÷ 0.1 d; may interact with Q12, so run its gate on the Q12 fit if both run).
7. Q14 (+0.0004 expected; 1.5 h).
8. Q9 (+0.002 × 0.05 ÷ 0.1 d).
9. Q4 (superseded by Q11 and Q13).

Closed this round by diagnostic: Q3 as specified, Q6, recency-weighted exposure, impression prior on taste, eval-volume
K.
