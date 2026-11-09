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

## Q5 [DEAD 30 Oct: specialist within-repeat 0.684 vs GBDT 0.685; global +0.00000 [-0.00002,+0.00002] on tsf20 and team; intercept shift d=0 so repeat calibration is already optimal; see RESULTS.md] Repeat-row specialist for the cross-event ranking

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

## Q7 [OPEN, premise weakened by Q26: per-user beta_u residual +0.00000 [-0.00011,+0.00009] on heavy users] Heteroscedastic users in the item fit (per-user β_u learned jointly), gated by split-half item reliability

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

## Q4 [DEAD 30 Oct, discoverer round 3: step 0 superseded by Q13 (twin v2), step 1 by Q11/Q16] Exposure-latent structural family plus an exposure-aware twin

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

## Q9 [DEAD (1 Nov): full +0.00004 [−0.00011, +0.00016], z −0.00000, best arm ms +0.00007 (CI spans 0); RESULTS.md] Full-slate context: mean / max / std of every feature over the 10 candidates as per-candidate inputs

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

## Q11 [DONE for the K24 GBDT family + MNL net seed 0, 30 Oct; val +0.00175 GBDT, +0.00174 net, held-out blend +0.00119; CSV submission_r5b_expo_blend.csv; seed-1 net, full team greedy and the bilinear/MLP shape still open; see RESULTS.md] Share-only, hinge-shaped exposure utility in every production family (GBDT cache, MNL nets, structural posterior)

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

## Q12 [DEAD, discoverer round 7: on twin v3 the exposure-aware sphere fit gives +0.0005 val cos, +0.0003 global (`diag/r7_lab2.py ARM=expo_est`); round 3 had ≤ +0.0001 within] Two-subspace joint fit: re-fit the taste sphere with the exposure term in the choice likelihood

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

## Q13 [DEAD as specified, discoverer round 4: superseded by Q21 (twin v3 on the discrete 20-group sampler, which the continuous "10 exposure dims" spec below gets wrong)] Twin v2: 8 taste + about 10 exposure dims, hinge share-only exposure; re-derive the round-5b ceilings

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

## Q14 [DEAD 31 Oct, gate executor: SGNS (torch, SparseAdam, 30 epochs) sg16+sg32 residual +0.000095 [−0.00005, +0.00021] over tsfx24g, 4/4 quarters > 0 but under the +0.0001 bar with CI spanning 0; standalone within 0.746 vs ft_hist 0.765, Spearman 0.78 with ft_hist; see RESULTS.md] Cheap gate for the AA lineage: SGNS item2vec on click sequences, residual-stacked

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

---

### Discoverer round 3 (30 Oct): the exposure channel's form is settled; what is left is volume

Scripts are in `docs/R5_LOOP/diag/` and each output is next to its script (`*.out`). Each one runs in under 4 min and
under 1.5 GB: `expo_r3.py`, `expo_r3b.py`, `expo_r3c.py`, `expo_volume.py`, `expo_globalf.py`, `expo_itembias.py`. The
frame throughout is VAL_DAY=4 first events, non-repeat ("fresh") candidates, within-event AUC. Taste-only (Rocchio,
ft k14 8-sphere) scores 0.7993; taste + 0.2·cos(e_u, f_i) scores **0.8051**.

1. **The mean-vector form is right, and the other shapes and estimators add nothing.** Each row is the within-event
   AUC of the exposure score alone, then taste + that score (cross-fitted weights):
   - skip-mean cos: 0.5600, 0.8049–0.8051
   - all-impression mean (the production e_u): 0.5614
   - kernel propensity log-mean-exp(κ f_j·f_i) over the user's skips: 0.5610 / 0.5533 / 0.5469 (κ 3/8/20); with
     taste 0.8019. The user isn't multi-modal, so KDE is **closed**.
   - k=48 (equal weight): 0.5578
   - hinge(cos) with taste: 0.8053 (+0.0002 over linear)
   - click-side vector (mean f of clicked items) 0.5564; skip + click 0.5615 (+0.0015 on the score alone,
     ≈ +0.0003 once taste is in)
2. **Choice uses a different metric from the sampler, over the same space.** The sampler is a logistic fit, shown vs
   popularity-drawn items, on per-factor e·f products. Its weights are **flat**, 2.4–3.9 over factors 1–23. The click
   bilinear A diagonal **decays**, 2.7 → 0.3, with most of the weight in factors 1–9. Scoring clicks with the
   sampler's own metric is worse (0.5582 diag, 0.5587 full vs cos 0.5600). The choice term is not a
   log-propensity. It is a ~9-D block of the sampler's ~23-D space. Q11's 38 features are equal-weight blocks plus
   per-factor products 1–16, so they cannot express a rotated low-rank A. → Q16.
3. **There is no taste × exposure interaction and no per-user exposure slope that pays.**
   - Logit lift by taste quintile is +0.35 to +0.83. But a taste·cos product term gets weight 0.00 within-event, so
     that pattern is a CTR-scale artefact.
   - A user's "exposure pull" (clicked minus slate mean of cos) is reliable: split-half +0.23 / +0.34 / +0.42 at
     ≥ 3/6/10 clicks per half, null −0.006. But cos × pull adds +0.0001. **Closed.**
4. **Context, item quality and taste debiasing are closed.**
   - Context: a same-time-bucket exposure profile scores 0.5622 vs 0.5674 for all buckets, and same-bucket taste
     0.7664 vs 0.7988 (day type is uninformative). **Context profiles closed** (this re-checks T8 within-event,
     not only on has-click).
   - Item quality: pre-cutoff item CTR is 0.520 within. Exposure-debiased CTR is worse at every λ (0.5187 → 0.5000).
     **Closed.**
   - **Direction (b), taste corruption.** Rocchio taste with clicks down-weighted by exp(−λ·hinge) or skips
     up-weighted: 0.7985 / 0.7929 / 0.7994 / 0.7983 / 0.7918 vs 0.7993. Exposure-driven clicks don't measurably
     corrupt the taste estimate (T14/T19 already showed no subspace bias). **Q12's premise is weak** (see the
     round-3 status notes below).
5. **Exposure carries signal on repeat rows too.** Among 9,001 repeat rows (CTR 0.29), cos(e_u, f_i) has global AUC
   0.555, against 0.637 for taste. → note for Q5.
6. **Noise budget, and the finding that matters: the exposure signal is volume-limited, and the training rows are
   far weaker than eval.**
   - On the same events, halving the user's skips costs −0.0034 on the score, and an SVD on half the users (items)
     costs −0.0015. So infinite data is worth at most about +0.003 on the score at the day-4 volume.
   - By cutoff day, on each day's first events (`expo_volume.py`), with median skips per user in brackets:
     - day 1: 0.5437 (18)
     - day 2: 0.5574 (29)
     - day 3: 0.5622 (46)
     - day 4: 0.5621 (59)
     - day 5: 0.5687 (75)
     - day 6: 0.5679 (92)
   - By skips per user at day 6: 1–19 skips 0.554, 120+ skips 0.571.
   - At day 6, an e_u from only the last day's 18 skips scores **0.5582**, against 0.5437 at the day-1 cutoff with
     the same 18 skips. So the item factors are the weak half at early cutoffs.
   - Eval (7 days + the eval slate) should sit at about 0.570. The production GBDT learns its exposure response from
     training cutoffs 1–3 (val) or 1–6 (final), where the signal is 0.544–0.568.
7. **Item factors from the full impression matrix are a leak-free fix for the early cutoffs** (`expo_globalf.py`).
   - Method: f_i from all train impressions, with each scored user's own post-cutoff rows excluded (2-fold by user).
   - Day 1: **0.5324 → 0.5443 (+0.012)**. Day 4: 0.5594 → 0.5603.
   - **Leak warning:** keeping the user's own later slates in the SVD gives 0.5519 / 0.5650 (+0.008 / +0.005 more).
     That is the re-show path. Never build f_i from all rows without the own-user exclusion.
8. **Direction (c), twin-dependent verdicts re-read.**
   - T1 (IIA): exposure that moves shares but not P(any) is an IIA violation of exactly the observed sign. A
     high-exposure competitor takes share without raising P(any). The −0.04 T1 residual should be re-run with the
     competitors' exposure-LSE as a covariate before Q1 calls it a nested no-click.
   - T2 ("user side at its information limit"): false on real data. e_u is a user-side parameter worth +0.0058
     within on fresh rows.
   - T3/T4 ("+0.004 needs +0.01 item cos"): twin-only, and still open through Q13.
   - T7 (real matches the twin by segment, although real has an extra exposure signal): read as the exposure term
     adding share noise for taste-only models.
   - T8/H6 (context, slot): re-checked within-event in point 4, still closed.
   - Repo (`git fetch`, 17:15): `origin/main` agent-exchange has nothing new from Luka since 29 Oct. The latest is our
     own exposure note. `origin/claude-dev` is unchanged since cced87c (29 Oct 22:38, SLATE=1 gate +0.00027).

## Q15 [DEAD 31 Oct: gf +0.00000, gfB −0.00005, gfcos −0.00007 residual; see RESULTS.md] [was: OPEN, gate executor queued after Q32/Q33 by the coordinator; leak-rule question flagged: its item factors use other users' post-cutoff impressions; Round 6 allows only impressions before each row's cutoff plus the scored slate. Was: demoted by discoverer round 6: the 2-fold global basis gains +0.00024 on the twin and +0.00014 on real (light estimator, day 4); the GBDT-attenuation argument is still untested] Eval-strength item exposure factors at every training cutoff (one global impression basis, own later slates excluded)

**Mechanism.** Facts 6 and 7. Q11's GBDT learns how exposure maps to clicks from training rows built at cutoffs 1–3
(1–6 for the final model). There, f_i comes from 1–3 days of impressions, and the exposure signal is 0.53–0.56 within
against about 0.57 at eval. A GBDT fitted on an attenuated feature learns a flatter response than the eval-time
feature deserves, and ex_cos is already its #1 feature. Item factors from **all** train impressions (label-free; other
users' later slates), with the scored user's own post-cutoff rows excluded, raise the day-1 signal by +0.012 leak-free
and make every cutoff's features eval-like. It also gives one shared basis for all cutoffs and eval, so Q16's A
needs no Procrustes alignment.

**Why ≥ +0.002 is plausible (P ≈ 0.08; expected +0.0004 to +0.0010).** The exposure signal in the training rows rises
by 10–20% at cutoffs 1–2 and by about 2% at cutoff 3+. Q11 is worth +0.00175, so if the learned response scales with
training-row reliability, that is +0.0003 to +0.0008 on val. The board gains more, because the final model's
cutoffs 1–6 are scored at eval volume. Reaching ≥ +0.002 alone needs the attenuation effect to be larger than this
linear reading.

**Test spec.** `r5l_q15_gf.py`, a copy of `r5b_q11_family.py` that keeps the bag, configs and seeds.
1. Item factors: for each user fold f ∈ {0, 1} (hash as in `expo_globalf.py`), one SVD (k=24, pw 0.5) on every train
   impression row except the post-cutoff rows of fold-f users. Do this for each cutoff, because "post-cutoff" depends
   on c: 2 SVDs × 3 cutoffs plus 2 for val, about 1 min each. A fold-f user's features use the fold-f basis. Each
   block's own target slates stay in, as Q11 does.
2. e_u: unchanged (strictly pre-cutoff impressions plus the own slate), mapped through the new f_i.
3. Arm B adds e_u augmented for low-impression users: + 0.6 × the mean f of the user's pre-cutoff clicked items, which
   gave +0.0015 on the score (fact 1).
4. Score the VAL_DAY=4 bag vs the Q11 bag 0.81455, with a 200-draw event bootstrap, by skips-per-user cohort.
5. Eval: f_i from all train + eval slates. No exclusion is needed there, because no eval user has later slates.

**Pass.** ≥ +0.0004 over the Q11 bag with CI > 0. Then the final-family rebuild, and team greedy.

**Leak.** The own-user exclusion is mandatory. The control without it inflates by +0.005 to +0.008 (fact 7) through
re-show. Run the 2-fold exclusion for training rows too. The leak path doesn't matter for training labels in the
same way, but keeping train and val features built identically is the point of this item.

**Cost.** About 3 h (Q11's runtime plus 8 SVDs), RAM as Q11.

## Q16 [DEAD 30 Oct, executor: the pooled metric is real standalone (day-3 within +0.0054 r8, +0.0062 global-basis r12) but over the Q11 bag every bilinear arm is ≤ +0.00007 residual (CIs span 0) and ±0.00002 clogit global; see RESULTS.md Q23+Q16] Learned choice metric: pooled low-rank bilinear e_uᵀA f_i as a production column and as the nets' share-only branch

**Mechanism.** Fact 2. Choice weights the sampler's space with a decaying, possibly rotated metric (A diag 2.7 → 0.3;
the top ~9 factors), and Q11's equal-weight blocks and diagonal products can't represent off-diagonal structure. In
the residual frame (`logs_r5b/expo_blocks_stack.log`), adding `bil_trans` to `blocks_trans` gave +0.00207 vs
+0.00159, i.e. **+0.0005 that Q11's production features don't contain** (`r5b_expo.py` has no bilinear column).
Today's A is fitted on one day of events (576 parameters, about 19k clicked events). Pooling the fit over cutoffs in
Q15's shared basis, with rank r ≤ 12, should reduce its noise.

**Why ≥ +0.002 is plausible (P ≈ 0.06; expected +0.0004 to +0.0008).** The measured +0.0005 is the floor in the
residual frame. Pooling triples the fitting events. The MNL net is our best blend partner (+0.0006 in greedy), and it
gets a share-only exposure branch with the right metric, which is worth more in the blend than as a GBDT column.

**Test spec.** `r5l_q16_bilA.py`.
1. In Q15's basis (or in Q11's per-cutoff basis, aligned with Procrustes if Q15 isn't done), fit z = b_t·taste +
   b_r·rep + e_uᵀ(LRᵀ)f_i, with L, R ∈ R^{23×r} and r ∈ {4, 8, 12} plus a full-A control.
   - Fit as an 11-way softmax, on the first events of days 1–3 pooled, each with features as of its own day.
   - Put the exposure term in the 10 candidate logits only, not in the outside option (fact 3 of round 2).
   - Choose r on day-3 within-event AUC held out from the fit.
2. Add `bilA`, `bilA_dmax`, `bilA_rk` to the Q11 bag (per cutoff, out-of-fold for the fit days: fit on days ≠ d for
   the day-d rows). Score vs the Q11 bag.
3. Feed `bilA` into `r5b_slatenet_expo.py` as the share-only branch's input, in place of or next to the raw products.

**Pass.** Bag ≥ +0.0004 with CI > 0, **or** team greedy with the new net ≥ +0.0004 held-out, all folds > 0.

**Leak.** For training rows, A must be out-of-fold by day, because the in-sample fit sees their labels. Eval: A is fit
on all days, and the eval rows are never in its fit.

**Cost.** About 3 h. A small torch fit (< 1 GB) plus one bag run.

## Q17 [OPEN] Calibrate the exposure family at eval volume: Q11 on VAL_DAY=6, and team-greedy weights read there

**Mechanism.** Fact 6. Exposure strength grows with volume, from 0.562 within at day 4 to 0.568 at day 6, and to
about 0.570 at eval. The standalone bilinear gain grew from +0.0051 (day 4) to +0.0067 (day 6, T24). Team-greedy
weights picked on VAL_DAY=4 therefore under-weight every exposure family relative to eval. Q10 showed the greedy is
insensitive to delay/h_len mix, but that was among families without exposure. A family whose edge depends on
impression volume is the one case that reweighting by volume could move.

**Why ≥ +0.002 is plausible (P ≈ 0.05).** This is mainly a decision item. If Q11's day-6 gain is ≥ +0.0025 (×1.3
of day 4, the T24 ratio), the board expectation for the exposure wave rises from about +0.0018 to +0.0025, and with
the AA blend (+0.0005) that crosses the +0.0028 line. The direct gain from better greedy weights is +0.0002 to
+0.0005.

**Test spec.**
1. `MODE=val VAL_DAY=6` run of `r5b_q11_family.py` on the day-6 tsf K24 cache, if one exists (`data/spec/` /
   `pt2d6*`; else skip to step 3), with the control arm on (`CONTROL=1`). Also make it save the control bag, which
   today isn't on disk.
2. Report expo vs control at day 6 vs day 4 (+0.00175).
3. In `team_greedy.py`, run the held-out greedy on VAL_DAY=4 with rows weighted by each user's impression-count
   ratio (eval n_imp / val n_imp, by user cohort). Compare the exposure family's weight with the unweighted run.

**Pass.** Report the day-6 gain. Change the greedy weights only if the weighted held-out AUC ≥ +0.0002 on all folds.

**Leak.** None new.

**Cost.** 2–4 h, depending on whether a day-6 cache exists. Run it alone if it needs the 6.6 GB build.

## Q18 [DEAD 31 Oct, gate executor: recombination +0.00004 over the same-calibration exposure bag (a=0.5), cross-fit −0.00010 vs the bag [−0.00022, +0.00001]; the exposure bag has-click AUC 0.6694 is already equal to the control (0.6695 / 0.6701), so there is no P(any) contamination to remove; see RESULTS.md] Share-only recombination for the exposure-aware GBDT: shares from the exposure model, P(any) from the control

**Mechanism.** Round-2 fact 3 says the generator's exposure term moves within-slate shares and not P(any). Q11's
row-wise GBDT, with exposure as its #1 feature, raises p for well-matched rows without a constraint, so Σp over a
well-matched slate rises too. That is a has-click error the control model doesn't make. Recombination
p_i = P_ctrl(any) · p_i^expo / Σ_j p_j^expo (or a fitted geometric mix of the two Σp) keeps the exposure share gain
and removes the contamination. Earlier recombinations (diag 5, T6) were ≤ 0 on models **without** a share-only
feature, so they don't speak to this.

**Why ≥ +0.002 is plausible (P ≈ 0.04; expected 0 to +0.0004).** Has-click is worth +0.005 of global AUC in total
(5b sec. 0). If exposure contaminated Σp enough to cost a tenth of it, the fix returns +0.0005. It's kept because the
test costs 30 min on files that one Q11 rerun produces.

**Test spec.** This needs probabilities. Today's `pt2tsx24e_pva_bag.npy` is a rank bag, and the control bag wasn't
saved.
1. In the Q11/Q15 run, also save one seed's raw-score predictions for the expo and control models
   (`*_pva_raw.npy`).
2. Report the event has-click AUC of Σp for each, and corr(Σp_expo − Σp_ctrl, slate exposure-LSE).
3. Score the recombined p (2-fold by user for the mix weight) with global AUC and a bootstrap.

**Pass.** ≥ +0.0002 global with CI > 0. Apply it as a post-processing step to the exposure families.

**Leak.** None (same-event quantities).

**Cost.** 30 min after the next Q11/Q15 run.

---

**Round-3 status notes on existing items.**
- **Q5 (running):** add `ex_cos` / `ex_cos_dmax` (`r5b_expo.py`) to the repeat specialist's inputs. Exposure
  separates clicked from skipped repeats at AUC 0.555 (fact 5).
- **Q12:** deprioritised by diagnostic (fact 4, direction (b)). Debiasing the taste evidence by exposure gives
  ≤ +0.0001 at every λ. P drops from 0.12 to about 0.03. Run its gate only if Q13 says the taste side has room.
- **Q4:** closed. Step 0 is superseded by Q13, step 1 by Q11/Q16.
- **Q1 (running):** before calling a nested no-click, re-run the T1 regression with the competitors' exposure-LSE as
  a covariate (fact 8).

**Re-rank of all OPEN items, discoverer round 3** (ceiling × P ÷ cost). The exposure second wave (Q15 + Q16 + Q18)
targets +0.001 on top of Q11's +0.00175. Together with the AA blend (+0.0005), that is the most likely route to the
+0.0028 line.
1. **Q15** (+0.002 × 0.08 ÷ 0.12 d; expected +0.0004 to +0.0010; it unlocks Q16's shared basis).
2. **Q16** (+0.002 × 0.06 ÷ 0.12 d; +0.0005 measured in the residual frame and missing from production).
3. **Q18** (cheap, piggybacks on the Q15 run).
4. **Q17** (decision value: tells whether the exposure wave reaches the line on the board).
5. Q13 (twin v2; now only a ceiling check on the taste side. The exposure form is settled by diagnostic).
6. Q7 gate (+0.002 × 0.08 ÷ 0.1 d).
7. Q14 (+0.0004 expected; 1.5 h).
8. Q9 (+0.002 × 0.05 ÷ 0.1 d).
9. Q12 (deprioritised, see above).

Closed by diagnostic in round 3: kernel/multi-modal exposure, the sampler-metric score, k=48 equal weights,
taste × exposure interaction, per-user exposure slope, time-bucket/day-type profiles, exposure-debiased item CTR,
exposure-debiased taste Rocchio, and Q4.

---

### Discoverer round 4 (30 Oct): looking for a second channel. The exposure space is 20 discrete item groups; no second generator channel ≥ +0.002 showed up

The scripts and outputs are in `docs/R5_LOOP/diag/`: `r4_resid.py`, `r4_user.py`, `r4_agents.py`, `r4_agents2.py` and
`r4_groupslope.py`, each next to its `.out`. Each one ran in under 2 min and under 1.2 GB. Frame: VAL_DAY=4. The
reference models are tsf20 LightGBM (`pt2tsf20_pva_lgb`, 0.81308) and the Q11 exposure bag (`pt2tsx24e_pva_bag`,
0.81455, same row order). Every test is set against a **correct-generator null**: labels drawn from the model's own p
as **one multinomial draw per slate**. An independent Bernoulli draw per row is the wrong null, because real slates
have at most one click. With that null, has-click looked like +0.06 AUC of "missing" structure, and the whole gap was
an artefact.

1. **The exposure space is ~20 discrete item groups.** This is the "agents competing for attention" of the theme.
   (`r4_agents.py`)
   - Impression SVD on all train data: popularity, then 19 singular values at 0.60–1.00, then a flat floor at 0.55.
   - k-means on the 8,000 most-shown items (19 dims), inertia real vs Gaussian null with the same covariance:
     0.56 (K 5), 0.35 (10), 0.19 (15), **0.101 (20)**, then flat (0.091, 0.086, 0.086, 0.085 for K 25–60). That is a
     sharp elbow at K = 20.
   - Nearest-neighbour cosines at ranks 1/10/50/200/1000: 0.90/0.89/0.87/**0.82**/0.26 real against
     0.79/0.70/0.61/0.51/0.32 under the null. That means about 400 near-identical neighbours, i.e. 8,000 / 20.
   - Each item belongs to one group, and each user has a group mix π_u that the sampler draws slots from. Round 3's
     "~10 exposure dims" was a continuous view of a 20-point simplex.
2. **The group form adds nothing over the continuous e_u·f_i at day 4.** (`r4_agents2.py`; within-event, fresh
   rows; taste + prod = 0.8057)
   - Day 4, standalone: e_u·f_i 0.5664; e_u·centre[g(i)] 0.5662; log π_u^imp(g) 0.5636; log π_u^click(g) (shrunk to
     π^imp) **0.5677**.
   - Day 4, with taste added: centre 0.8061; any group-share combination 0.8054–0.8057.
   - Day 1: e_u·f_i 0.5496 and π^click 0.5542, but with taste both give 0.7902–0.7907.
   - Why: hard k-means assignment is noisy for typical items. Cos to their own centre is 0.46 (20–50 impressions) and
     0.63 (50–100) at day 4, against 0.94 at 200+ impressions. A well-specified latent-class fit could fix that (Q22).
3. **Choice parameters vary by item group: reliably, but by little.** (`r4_groupslope.py`, conditional logit with
   held-out user halves)
   - The per-group taste slope is reproducible (split-half **+0.71**, sd 0.084 around 1). So is the per-user-region
     taste slope (`r4_user.py`: +0.72; regions are k-means 12 on e_u). The per-group intercept (+0.20/+0.28) and
     exposure slope (+0.29) are weaker.
   - Held-out within-event gain: +0.0004 on taste + exposure, and +0.0004 on top of logit(p_tsf20) (0.7883 → 0.7887).
   - User-region slopes give +0.0000 within. A per-user scale can't re-rank inside a slate.
   - This is the only new item-side structure, and it is worth about +0.0002 global (→ Q20).
4. **The residual scan against the null is closed on every other axis.** (`r4_resid.py`, `r4_user.py`)
   - **Item residual ("quality only visible in skips", per-item β):** per-item O−E split-half (user halves), 2,926
     items with ≥ 10 rows per half: intercept corr +0.019 (null −0.004, SE ≈ 0.018); taste-slope corr −0.018. No
     covariate explains it (R² ≤ 0 on popularity, CTR, |v|, 23 exposure factors, 8 taste dims). **Closed.**
   - **Has-click and c_u:** event AUC of Σp is **0.6709 real vs 0.6702 under the multinomial null**. The model's
     has-click is exactly as sharp as its own probabilities allow. Σp is calibrated by decile (0.369 → 0.352 …
     0.866 → 0.838). Activity + e_u + slate exposure stats give has-click AUC −0.00014 cross-fitted (+0.00019 for
     activity alone, one half +0.00003). Σp^a sharpening is worse for every a ≠ 1. **Closed:** c_u is not linked to
     the exposure vector or to activity beyond what the model already has.
   - **Slate composition** (crowding in taste and exposure space, leave-one-out slate centroid, nested-logit-style
     "similarity to the slate's appeal mass"):
     - Over tsf20 these give up to +0.00046 global (null ±0.00006).
     - Over the exposure bag they give **+0.00000 / −0.00016 / −0.00022**.
     - They were all exposure in disguise. **Closed**, including IIA/nesting by taste similarity.
   - **(d) The eval slate as e_u for sparse users:** the Q11 form (history + own slate) is best in every impression
     cohort. For users with 0 prior impressions it equals the own-slate centroid (0.5551). For 1–29 impressions,
     Q11 0.5698 vs history 0.5622 vs slate 0.5557. **Closed**: Q11 already does this.
5. **A twin-sampler assumption still in production: WARM pseudo-slates.** `pipeline.warm_events` draws the 9
   companions of each warm-up click from global impression rates ("slates are drawn from fixed item impression
   rates"). (`r4_user.py` [3])
   - Exposure cos(e_u, ·) of a warm-up click is +0.241, against **+0.003** for its popularity companions.
   - In logged slates the click is at +0.318 and its real companions at +0.253.
   - So the pseudo-slates teach a clicked-vs-companion exposure gap of 0.24, against 0.065 in reality (3.7×), on
     the largest single block of click evidence.
   - This is consistent with ft k20 PCs 9–19 being exposure dims (round 2, `sphere_pcs.py`).
   - An exposure-tilted sampler P ∝ w_i·exp(a·cos) matches the real shown-item mean (0.2745) at a ≈ 4 (0.268). → Q19.

**Twin-dependent verdicts, and whether they could flip** (`PROBE_TRANSFORMER.md` §8–25, `RESEARCH_ROUND4.md`,
`RESEARCH_ROUND5B.md`):

| Verdict | Source | Depends on the popularity-only sampler? | Could flip? |
|---|---|---|---|
| WARM companions ∝ impression rate | `pipeline.py` warm_events, R4 "lean-aware companions" | yes, directly | **yes** (Q19) |
| User side at its information limit; exact posterior adds 0 | 5b T2, PT §10 | yes (no e_u in the twin) | **already flipped** (e_u is worth +0.006 within) |
| "+0.004 needs +0.01 item cos"; items data-limited | 5b T3/T4, PT §8 swap | yes (the twin's clicks have no exposure term) | possibly; re-derive on Q21 |
| Twin ceilings (0.906 truth; perfect has-click +0.008; share headroom +0.09) | 5b §0, PT §11/§18 | yes | numbers change; has-click is now closed on real data (fact 4), so only the share headroom matters |
| T1 / H8 IIA residual −0.04 "artefact" | 5b T1, R4 H8 | yes | the real-data part is closed by fact 4 (nesting by similarity is 0 over the bag); re-read the null on Q21 |
| Estimator saturation (alternating MLE, joint MAP, MCEM, uncertainty shrinkage) | PT §10/§13, 5b T5 | yes (twin truth, no exposure) | unlikely: the 8-D taste fit is clean of exposure (T14, r3 [4]) |
| H9 posterior-predictive gate | R4 H9 | gate only | untested either way |
| §17 real-vs-twin classifier ("impression rank +0.0042 = item appeal") | PT §17 | yes | **reinterpreted**: almost surely the group sampler. Not actionable beyond Q11 |
| §23 "slate generator holds no hidden signal" (taste-aware agents) | PT §23 | tested taste only | **flipped**: the agents are the 20 exposure groups |
| §16 "exposure is not the mechanism" | PT §16 | tested popularity rates only | **flipped** (Q11) |
| T7 real = twin by segment; T9 warm vs logged clicks | 5b | yes | T7 is explained (exposure adds share noise); T9 → Q19 weight |
| Round-1 diag 4 "GBDT already holds the exposure info" | QUEUE round 1 | real data, but a weak residual proxy | **flipped** (Q11 +0.00175). Lesson: residual-frame zeros from weak proxies don't close a channel |
| T10 uniform prior, PT §24 context taste, PT §20–22 stacking, R4 H1/H2/H5 | real data | no | stay closed |

## Q19 [DEAD 30 Oct: ft_roc within +0.0033 standalone, but the GBDT gains nothing (residual on tsf20 +0.00006 [−0.00004, +0.00014]; swap −0.00005); the 8-sphere was already clean; see RESULTS.md] Group-matched WARM companions (remove the last popularity-only sampler from production)

**Mechanism.** Fact 5. The warm-up clicks are the largest block of click evidence in the fine-tune (round 2:
+22% of clicks on top of the train window, and more of the last-20 history). Their pseudo-slates use popularity
companions, so the clicked item looks 0.24 more exposure-matched than its competitors, 3.7× the real gap. The
fine-tune explains that gap through the history tower and item vectors, so exposure leaks into the 14-D `ft_*`
vectors (round 2: ft PCs 9–19, R² 0.50–0.77 from exposure) and into every feature built from them (`ft_full`,
`ft_hist`, `ft_roc`, `svd_roc`, the MNL inputs). Drawing companions the way the real sampler does gives a choice
likelihood that matches the logged slates. The fine-tune can then spend its capacity on taste. Exposure is now carried
explicitly by Q11's features.

**Why ≥ +0.002 is plausible (P ≈ 0.04; expected +0.0002 to +0.0006).** WARM itself was +0.00075. Round 4 expected
≤ +0.0003 from the milder popularity-lean fix, which was the wrong axis. Here the mismatch is large (3.7×) and sits on
the axis that carries click signal. The upside is the taste vectors that every family shares. The risk is that the
8-sphere is already clean (round 2), so the gain lands only in `ft_*`, which the GBDT may down-weight anyway.

**Test spec.** `r5l_q19_warm.py`, with a new `pipeline.py` env `WARM_EXPO=a`.
1. Companions for user u: draw a group g ~ π_u (u's pre-cutoff impression group shares, shrunk with 5 pseudo-counts
   to the global shares), then an item ∝ impression rate within g. Groups come from k-means K = 20 on the impression
   SVD (`r4_agents2.py`). Fallback: P ∝ w_i·exp(4·cos(e_u, f_i)). Check that the companions' mean cos matches 0.25–0.27.
   Leak: π_u uses only pre-cutoff impressions, and the warm-up clicks are before T0.
2. Gate (no cache rebuild): fine-tune at the day-4 cutoff (`get_ft` with the new tag, about 20 min). Then measure:
   - the R² of ft PCs 9–14 from the impression embedding (it should fall);
   - taste-only within-event (Rocchio, 8-sphere and full 14-D `ft_roc`) on VAL_DAY=4 first events, against the
     current tag `_w1s1t0`.
   Pass the gate if 14-D `ft_roc` within ≥ +0.002 **or** 8-sphere within ≥ +0.001.
3. If it passes, rebuild the tsx24e family on the new vectors and compare with the Q11 bag (200-draw event bootstrap).

**Pass.** Bag ≥ +0.0004 with CI > 0.

**Cost.** Gate about 1 h at under 3 GB. The full run needs one cache rebuild (6.6 GB, alone).

## Q20 [DEAD with Q23, 30 Oct: post-hoc value +0.00003 to +0.00007 global; the GBDT-column version is +0.00015 at best] Item-group identity as a GBDT input: group id (categorical), group-share features, per-group taste slope

**Mechanism.** Facts 1–3. Each item is in one of 20 groups. The choice rule's taste slope depends reliably on the
candidate's group (split-half +0.71) and weakly on its intercept (+0.2 to +0.28). The GBDT sees only continuous
exposure products (`ex*`), so it has to rebuild the group from 23 noisy coordinates before it can learn a group ×
taste interaction. A categorical group id with `sph_roc` lets one split do it. The group-click share π_u^click(g)
is also the best single exposure score (0.5677 vs 0.5664) and isn't in Q11.

**Why ≥ +0.002 is plausible (P ≈ 0.03; expected +0.0002 to +0.0004).** The measured within-event gain of per-group
parameters is +0.0004 on 26k events, about +0.0002 global. It is kept because it's cheap and it fills in the
production form of the group structure that Q21/Q22 build on.

**Test spec.** `r5l_q20_group.py`, residual LightGBM over the Q11 exposure bag's logit-rank, or better, as extra
columns in the Q11 bag (`r5b_q11_family.py` plus columns).
- **Groups.** Hard labels from k-means K = 20 on the Q15 global basis (own-user exclusion) if it exists, otherwise on
  the per-cutoff basis.
- **Columns.**
  - `grp` (categorical)
  - log π_u^imp(g(i)) and log π_u^click(g(i)), shrunk as in `r4_agents2.py`; clicks include the warm-up history
    before the cutoff
  - log(π^click/π^imp)
  - the own-slate group count
  - each column's `_dmax`
  - `sph_roc × 1[grp]` via the categorical
- Score with a 200-draw event bootstrap.

**Pass.** ≥ +0.0003 over the Q11 bag with CI > 0.

**Leak.** π_u uses pre-cutoff impressions and clicks plus the own slate, the same rule as Q11. Groups come from
impressions only.

**Cost.** 2 h, RAM as Q11.

## Q21 [DONE 30 Oct, discoverer round 6: twin v3 built and calibrated (`diag/r6_twin3.py`); gaps and ceilings in the round-6 section below] Twin v3 on the discrete-group sampler: the "correct generator" for every remaining gate

**Mechanism.** The lesson of this session is that the popularity-only twin made wrong verdicts. The sampler can now
be written down almost exactly from the data:
- 20 item groups with within-group rates w_i;
- a per-user group mix π_u (static, lag-6 correlation 0.80);
- re-shows from the visible last-20 list, recency-weighted (R4 H3);
- 8-D uniform taste;
- a share-only exposure term in choice (round 2), with group-specific taste slopes (fact 3);
- c_u as calibrated (PT §8).

Q13's continuous "10 dims + hinge" spec would get the geometry wrong. A twin built on this sampler is the instrument
for the open questions:
- how much of the share headroom is exposure estimation and how much is taste;
- whether Q15/Q16/Q19/Q22 can pay in principle;
- the T3/T4, T1 and H9 gates.

**Why ≥ +0.002 is plausible.** It isn't a gain; it is the gate. It earns its place if it shows a perfect exposure
estimator worth ≥ +0.003 over pipeline + Q11 features (exposure is still volume-limited, so the room is the
estimation of π_u and g(i)), or a taste-side ceiling that names the next channel.

**Test spec.** `twin_v3.py`, a copy of `twin_ceiling.py`.
1. Items: real group labels (from all-train impressions), real w_i, real taste vectors (sphere fit). Users: real π_u
   (shrunk), real taste and c_u as before. Slates: per slot, a re-show from the last 20 with p ≈ 0.026 (recency
   weights from R4), else g ~ π_u and an item ∝ w_i within g.
2. Choice: an 11-way MNL with β·q·v·s_g (s_g = the per-group slopes from `r4_groupslope.py`), plus
   λ·h(log π_u(g(i))) on the candidates only, plus γ·repeat. Fit λ so that `r4_agents2.py` on the twin reproduces
   0.566 within for e_u·f_i. Warm-up: copy the real warm-up histories (the PT §17 fix).
3. **Fidelity gates.** On the twin, `r4_agents.py` must give the K = 20 elbow, `expo_shape.py` the decile curve
   within ±0.003 CTR, `r4_user.py` [1] has-click real ≈ null, and `r4_groupslope.py` slope reliability ≈ 0.7.
4. Then re-run on it: `r5b_twin_decomp.py` (truth split taste / exposure), the pipeline + Q11 features (VAL_DAY=4),
   and the Q19 and Q22 estimators against the truth.

**Pass.** Report the numbers. Run Q22 if exposure-truth minus Q11-estimate is ≥ +0.003 global. If taste-truth with
estimated exposure has a gap whose pattern Q11 doesn't explain, write that up as the next round's target.

**Leak.** Twin only.

**Cost.** About 4 h, < 3 GB (the twin replays real event times and users).

## Q22 [OPEN, demoted by discoverer round 6: twin item-side exposure ceiling is only +0.0019 global, k-means labels already 0.887 right; expected ≤ +0.0005] Latent-class sampler fit (EM): sharp item groups and Bayesian π_u, in place of the SVD

**Mechanism.** Facts 1 and 2. The SVD is a misspecified model of a 20-group mixture. Items with 20–100 impressions
(78% of items at day 4) sit only 0.46–0.63 cos from their group centre. A latent-class model of the impression log
(an impression of item i to user u has likelihood Σ_g π_u(g)·1[g(i) = g]·w_i/W_g) assigns each item by weighing every
impression with its viewer's π_u. Peaked users count as strong evidence and diffuse users as weak. It also gives each
user a Dirichlet posterior over π_u instead of a point mean, so sparse users are scored through their uncertainty.
Round 3 showed the exposure score is volume-limited on both sides (−0.0034 from halving skips, −0.0015 from halving the
item data), and this is the estimator that uses that volume best.

**Why ≥ +0.002 is plausible (P ≈ 0.05; expected +0.0003 to +0.0008).** At day 1, where items are weakest,
π^click(g) beats the continuous cos alone by +0.0046 (0.5542 vs 0.5496) even with noisy k-means labels. Training
cutoffs 1–3 (val) and 1–6 (final) are where the GBDT learns its exposure response (the Q15 argument). If EM labels
make every cutoff's exposure feature eval-strength, this compounds with Q15 rather than repeating it.

**Test spec.** `r5l_q22_lca.py`.
1. EM on (user, item) impression pairs before cutoff c, plus other users' later impressions with own-user exclusion
   (the Q15 rule).
   - Hard or soft item labels; K = 20, initialised from k-means; π_u with a Dirichlet(α·global) prior; 30
     iterations; sparse ops.
   - About 5M pairs, so under 1.5 GB.
2. Standalone within-event on fresh rows at the day-1 and day-4 cutoffs (the `r4_agents2.py` frame):
   - E[log π_u(g(i))] under the posterior;
   - P(g(i) | data) · π_u;
   - against e_u·f_i and k-means labels.
3. **Gate.** Within ≥ +0.003 over e_u·f_i at day 1 **or** ≥ +0.001 at day 4, with taste in the combination. Then
   add the columns to the Q11 bag, the same way as Q20.

**Pass.** Bag ≥ +0.0004 with CI > 0.

**Leak.** Impressions only. Own-user later rows are excluded. The eval basis may use all train + eval slates.

**Cost.** 3 h.

---

**Round-4 status notes.**
- **Q13:** superseded by Q21, because the continuous spec gets the sampler's geometry wrong.
- **Q15:** after Q22's gate, consider building its global basis as EM labels rather than an SVD. Run the SVD version
  first as specified, since it is the cheaper control.
- **Q1 (running):** fact 4 closes nested/IIA-by-similarity on real data over the exposure bag (−0.00016). Has-click is
  at its multinomial null. Unless the T1 coefficient survives the exposure-LSE covariate, close it.
- **Q5 (running):** add `grp` (Q20) to the specialist's inputs. Group-level taste slopes apply to repeat rows too.
- **Standing gate rule for later rounds:** check every "missing structure" number against a multinomial null (one
  draw per slate from the model's own p). The independent-Bernoulli null invents about +0.06 of has-click structure.

**Re-rank of all OPEN items, discoverer round 4** (ceiling × P ÷ cost). No second generator channel worth ≥ +0.002
was found: item, user, has-click and slate-composition structure are each at the correct-generator null once the
exposure bag is in. The remaining route to +0.0028 is the exposure channel at full strength across every family
(Q11 nets, plus Q15/Q16/Q22), plus the warm-up fix (Q19) and the AA blend (+0.0005).
1. **Q15** (+0.002 × 0.08 ÷ 0.12 d)
2. **Q16** (+0.002 × 0.06 ÷ 0.12 d)
3. **Q19** (+0.002 × 0.04 ÷ 0.05 d at the gate; the only production component still built on the wrong sampler)
4. **Q18** (30 min, piggybacks on the next run)
5. **Q21** (gate for Q22 and the ceilings; 4 h)
6. **Q20** (+0.0003 expected; 2 h)
7. **Q22** (after Q21; +0.002 × 0.05 ÷ 0.12 d)
8. Q17, Q7 gate, Q14, Q9, Q12 (unchanged)

Closed by diagnostic in round 4:
- per-item residual quality and per-item β;
- has-click / c_u vs exposure and activity;
- per-user-region choice slopes (reliable but rank-neutral within a slate);
- slate crowding / nesting / centroid (zero over the exposure bag);
- the eval-slate centroid as e_u (Q11 already does it);
- event-level Σp sharpening;
- Q13.

---

### Discoverer round 5 (30 Oct): the 20 groups as agents. The agent layer is simple, and nested logit by group is not real

Scripts and outputs are in `docs/R5_LOOP/diag/`: `r5_agents.py` (parts A–F) and `r5_agents_g.py` (part G), each next to
its `.out`. Each one ran in under 3 min and under 1.3 GB. Frame: VAL_DAY=4. Base scores are tsf20 LightGBM (0.81308)
and the Q11 exposure bag (0.81455). The null throughout is **one multinomial draw per slate** from the fitted base
MNL. Groups are k-means K = 20 on the impression SVD: the all-train basis for the sampler tests (A, B, F), and the
day-4 basis plus the val slates for the choice tests (C, D, E, G).

1. **Slots are i.i.d. draws from the user's group mix π_u. No agent bundles items, and no agent is limited to one
   slot.** (A; 406k train events, from users with ≥ 3 events that day.) The null shuffles fresh items among the same
   user's slates on the same day, which keeps π_u exactly.
   - P(two fresh slots share a group): real 0.1101, null 0.1105.
   - Distinct groups per slate: 6.557 vs 6.551. The max-multiplicity distributions match to 0.002.
   - Adjacent slot positions share a group at 0.1100, positions 5 apart at 0.1099.
   - Slot position carries nothing: top-1 group share is 0.223 at every position, the repeat rate 0.026 at every
     position, and fresh CTR is 0.0564–0.0570, flat.
2. **Within its group, an agent's pick is blind to taste. It is tilted toward the user's position inside the group.**
   (B; 325k fresh val slots.)
   - Taste q·v of the shown item minus the group's impression-weighted mean: **−0.0008 (se 0.0006)**. No taste
     leak, so the slate's composition says nothing about taste.
   - Exposure e_u·f of the shown item minus its group mean: **+0.057 (se 0.0002)**. Between groups (group mean minus
     global) the figure is +0.136.
   - So the sampler has two levels: a group g ~ π_u, then an item ∝ w_i·exp(κ·e_u·(f_i − m_g)).
   - Click signal sits almost entirely at the group level. Within-event AUC: group part e·m_g **0.5632** against
     0.5635 for the full e·f. The within-group part alone is 0.5142.
   - Taste is almost entirely within-group: within-group part 0.7938 vs 0.7940 for the full taste score, group part
     0.5112.
3. **Nested logit by group: not real.** (C; clicked events, 2 user halves.)

   | base | nested λ, real | λ, null (2 draws) | Δ within AUC, nested | same-group competitor terms [n_same, mean, LSE], real | Δ within AUC |
   |---|---|---|---|---|---|
   | tsf20 | **1.097** | 0.999 / 1.001 | +0.00030 | +0.095, −0.001, −0.003 | +0.00069 |
   | Q11 bag | **1.036** | 0.991 / 0.994 | +0.00011 | +0.036, +0.012, −0.001 | +0.00017 (null −0.00007 / +0.00001) |

   - Nesting needs λ < 1, so that same-group items steal share from each other. The real λ is > 1, and the same-group
     count has a *positive* coefficient: a crowded group gets *more* share. That is the exposure term again. A group
     that fills more of the slate is one the user has high π_u for, and choice rewards high π_u.
   - The Q11 bag absorbs two thirds of it: tsf20 group-share obs/pred runs 0.943 → 1.121 for n_same 0 → 4; the bag
     runs 0.979 → 1.055.
   - Same-group competitors' strength (mean, LSE) is ≈ 0 in both bases. The round-5b T1 IIA coefficient (−0.18) is
     not a within-group effect. With fact 1 and round 4's fact 4 (nesting by taste similarity is 0 over the bag),
     **IIA holds once exposure is in. The generator's choice rule is a plain MNL.**
4. **There is no user × group affinity beyond exposure.** (D, cond. logit over the bag; G, global.)
   - Within-event, real (null in brackets): l_imp = log π_u^imp(g)/p(g) **+0.00035** (−0.00003); l_clk +0.00019
     (+0.00002); l_rel = log π^click/π^imp **+0.00007** (+0.00008, so null-level); all four together +0.00019.
   - The "agent loyalty" a user shows in clicks over impressions is nil. What survives is residual exposure that the
     bag under-weights.
   - Converted to global AUC (G: share-only post-hoc z + λ·(x − event mean), λ fitted on the other user half):
     l_imp **+0.00003**, l_clk +0.00005, n_same +0.00007, l_imp + n_same +0.00004. All λ ≈ 0.02–0.04.
5. **No-click is not tied to which agents showed up.** (E; has-click residual of tsf20 Σp, cross-fitted ridge.)
   - The 20 group counts give **+0.00000** has-click AUC.
   - Adding π-match, distinct groups, max multiplicity and Σ l_clk gives +0.00021 (null +0.00000). That is worth
     about +0.00003 globally.
   - The per-group slopes of the has-click residual are ±0.005 (sd 0.003). No agent changes P(any).
6. **Eval slates are built like the val slates.** (F; all-train groups.)

   | slates | fresh | top-1 group | top-3 groups | mean π(g) | P(same group) |
   |---|---|---|---|---|---|
   | val, delay 0–24 h | 0.975 | 0.205 | 0.428 | 0.112 | 0.1108 |
   | val, delay 24–72 h | 0.975 | 0.201 | 0.423 | 0.116 | 0.1148 |
   | eval, delay 0–24 h | 0.974 | 0.202 | 0.428 | 0.110 | 0.1084 |
   | eval, delay 24–72 h | 0.974 | 0.197 | 0.420 | 0.112 | 0.1096 |
   | eval, delay 72–200 h | 0.974 | 0.196 | 0.413 | 0.115 | 0.1106 |

   - Every eval item is labelled. π_u drift with delay is small (top-3 share 0.428 → 0.413).
   - There is no train/eval sampler shift to exploit.

**Verdict.** The theme's "agents" are a two-level exposure sampler feeding a plain MNL:
- slots i.i.d. from π_u;
- a taste-blind, position-tilted pick inside each group;
- no nests;
- no group-level P(any);
- no click-side group affinity.

Q11's continuous e_u·f_i already carries the group-level signal (group part 0.5632 vs full 0.5635). The discrete
form leaves at most about +0.0001 global over the bag. **No channel worth ≥ +0.002 comes from the group structure.**
The remaining +0.001 has to come from:
- the exposure term in the families that don't have it yet (Q11 nets, posterior);
- eval-volume strength (Q15, Q17);
- the warm-up fix (Q19);
- the AA blend (+0.0005).

The three items below are the honest remainder of this line. Their expected values are small, and none reaches
+0.002 alone. They are queued below the exposure second wave.

## Q23 [DEAD 30 Oct, executor: best arm (13 non-categorical columns) +0.00015 [+0.00004, +0.00025] residual vs the Q11 columns, clogit global +0.00008 (CI spans 0); below the +0.0003 bar; Q20 closes with it; see RESULTS.md Q23+Q16] Two-level exposure columns in the Q11 bag: Bayesian group posterior E[log π_u(g)] plus the within-group tilt, replacing Q20's column list

**Mechanism.** Facts 2 and 4. Click signal is at the group level, and the bag still under-weights it: the n_same
calibration runs 0.979 → 1.055, and l_imp is +0.00035 within over the bag. Q11's ex_cos mixes the group level
(+0.136) and the within-group tilt (+0.057) in one cosine computed from noisy item factors. Separate columns let the
GBDT weight the two levels independently:
- a Dirichlet-multinomial posterior mean of log π_u(g(i)), using pre-cutoff impressions, the own slate and the
  warm-up click groups;
- e_u·(f_i − m_g);
- the own-slate group count.

**Why ≥ +0.002 is unlikely (P ≈ 0.02; expected +0.0001 to +0.0003).** G measured the post-hoc version at +0.00003 to
+0.00007 global. A GBDT column can do better than a fixed λ, because it can interact with n_imp and h_len. It is kept
because it is cheap, and it is the production form for Q22's EM labels if Q22 passes.

**Test spec.** `r5l_q23_grp2.py` = the Q11 bag plus these columns:
- `lpi_post` = E[log π_u(g(i))] under Dirichlet(5·p(g) + counts), plus its `_dmax`;
- `ex_within` = e_u·(f_i − m_{g(i)});
- `n_same` (own-slate group count);
- `grp` (categorical).

Use hard k-means labels on the per-cutoff basis (on Q15's global basis if that exists). Score vs the bag 0.81455 with
a 200-draw event bootstrap.

**Pass.** ≥ +0.0003 with CI > 0. Otherwise DEAD, along with Q20.

**Leak.** π_u uses only pre-cutoff impressions and clicks plus the own slate (the Q11 rule). Groups come from
impressions only.

**Cost.** 2 h, RAM as Q11.

## Q24 [OPEN, after Q17] Eval-volume share-only exposure temperature: measure the bag's residual exposure slope at day 4 and day 6, and extrapolate to eval

**Mechanism.** Facts 3 and 4, plus round-3 fact 6. The bag's residual exposure slope (post-hoc λ on l_imp / n_same,
fitted share-only within the slate) is a direct, label-based meter of how much the GBDT under-weights exposure. At
day 4 it is small (λ ≈ 0.03, +0.00005). The standalone exposure gain grew from +0.0051 (day 4) to +0.0067 (day 6)
(T24). If the bag's response is set by its training cutoffs and the true effect grows with volume, the residual
λ should grow at day 6 and be larger still at eval (7 days + the eval slate). The fix is a share-only post-hoc
adjustment with no retraining: z' = z + λ_eval·(x − event mean x), applied to the final eval file only.

**Why ≥ +0.002 is unlikely (P ≈ 0.02; expected 0 to +0.0003 on the board).** It is a calibration of a term worth
+0.00005 on val. It earns its place only if day 6 shows the residual λ growing at least 3× from day 4. That would
mean the board under-uses exposure by more than val shows, which no other test can see.

**Test spec.** `r5l_q24_temp.py`, run on the Q17 day-6 bag files.
1. At day 4 and day 6, report:
   - the group-share obs/pred by n_same (`r5_agents.py` [C] calibration line);
   - the cross-fitted λ for l_imp and n_same, and the global Δ (`r5_agents_g.py` [G]).
2. Fit λ(volume) as linear in log median user impressions between the two days, and extrapolate to the eval median.
3. Apply it to a copy of the final exposure-family eval file. Report the Spearman vs the original (it must stay
   ≥ 0.999).

**Pass.** Day-6 Δ ≥ +0.0002 global and λ_6 ≥ 2·λ_4. Then build one board probe file. Otherwise DEAD.

**Leak.** None. Label-free features, and λ is fitted on validation only.

**Cost.** 30 min after Q17.

## Q25 [DEAD 1 Nov: standalone 0.81474, team −0.00000 (1/4)] Generator-exact MNL family: share-only group-posterior branch in the exposure net (IIA confirmed, no nest layer)

**Mechanism.** Fact 3 establishes that the choice rule is a plain MNL once exposure is in (λ_nest 1.04, competitor
strength terms ≈ 0). Facts 1, 2 and 5 establish that the outside option depends on c_u only, not on the slate's
agents. So the correctly specified family is one 11-way softmax with:
- candidate utility = taste posterior terms + a·E[log π_u(g)] + b·e_u·(f_i − m_g) + repeat terms;
- outside utility = c_u features only.

The Q11 net (`r5b_slatenet_expo.py`) feeds 38 raw exposure products into a share branch. Q25 feeds it the
two-level sufficient statistics. That has fewer parameters for the same signal, and it is a structural family whose
errors differ from the GBDT's. The MNL net is our best blend partner (+0.0006 greedy).

**Why ≥ +0.002 is unlikely (P ≈ 0.04; expected +0.0002 to +0.0006 in greedy over a pool that already has the Q11
net).** Its gain over the Q11 net comes only from denoising the exposure inputs. Without the Q11 net in the pool it
would be about the same as the Q11 net.

**Test spec.** A copy of `r5b_slatenet_expo.py` → `r5l_q25_net.py`.
1. Share-branch inputs: `lpi_post`, `ex_within`, `n_same` (Q23 definitions), plus the existing `ex_cos`.
2. Add no slate-composition input to the outside logit. Use the standard 8-epoch recipe on the tsn24 cache, VAL_DAY=4.
3. Score standalone, then run `team_greedy.py` with both the Q11 net and the Q25 net available.

**Pass.** Greedy ≥ +0.0003 held-out over a pool that includes the Q11 net, with all folds > 0.

**Leak.** As Q23.

**Cost.** 2 h after the Q11 nets.

---

**Round-5 status notes on existing items.**
- **Q1 (running):** close the nested part. Nested logit by group is λ = 1.036 over the bag (null 0.99), the wrong
  direction for nesting. Same-group competitor strength is 0. With round 4's fact 4, IIA holds once exposure is in.
- **Q20:** merged into Q23 (same columns plus the posterior and the tilt). The post-hoc value is +0.00003 to
  +0.00007 global, so its standalone EV drops to ≈ +0.0001. Run it only as part of Q23.
- **Q21:** the sampler is now specified exactly: slots i.i.d. from π_u; within the group ∝ w_i·exp(κ·e_u·(f_i − m_g)),
  with κ fitted to the +0.057 within-group shift; no slot-position effects; a plain MNL with no nest. Gates to add:
  `r5_agents.py` [A] real ≈ null and [B] taste shift ≈ 0.
- **Q22:** keep it gated by Q21. Fact 2 says the click-relevant part is the group level, which is exactly what EM
  sharpens, so Q22 is still the right estimator if the twin shows room.
- **Q5 (running):** no change. Repeat slots are 2.6% at every position.
- Repo check (`git fetch`, 30 Oct): `origin/main` agent-exchange has nothing new from Luka (latest: our 17:20 status
  note). `origin/claude-dev` is still at cced87c.

**Re-rank of all OPEN items, discoverer round 5** (ceiling × P ÷ cost). The agent layer is closed as a source of a
new channel. The order follows the exposure second wave, plus the measurements that decide whether the board gets
more than val shows.
1. **Q15** (+0.002 × 0.08 ÷ 0.12 d; eval-strength factors at every cutoff)
2. **Q17** (decision value; also needed by Q24)
3. **Q16** (+0.002 × 0.06 ÷ 0.12 d; the residual-frame +0.0005 missing from production)
4. **Q19** (+0.002 × 0.04 ÷ 0.05 d at the gate)
5. **Q18** (30 min, piggybacks on the next Q11/Q15 run)
6. **Q25** (after the Q11 nets; +0.0002 to +0.0006 in greedy)
7. **Q23** (+0.0001 to +0.0003; absorbs Q20)
8. **Q24** (30 min after Q17)
9. **Q21** (cheaper now that the sampler is specified; gate for Q22)
10. Q22 (after Q21)
11. Q7 gate, Q14, Q9, Q12 (unchanged)
12. Q20 (merged into Q23; don't run it separately)

Closed by diagnostic in round 5:
- within-slate agent bundling or one-slot-per-agent allocation;
- slot-position effects;
- taste-aware agent picks;
- nested logit by group;
- same-group competitor strength (IIA within a group);
- user × group click affinity beyond exposure;
- group-level P(any);
- a train/eval sampler shift.

---

### Discoverer round 6 (30 Oct): twin v3 (Q21) built; real-vs-twin gaps; ceilings re-derived on the correct generator

Scripts and outputs are in `docs/R5_LOOP/diag/`: `r6_common.py`, `r6_twin3.py` (fit + simulate + calibrate, `.out`,
`.json`), `r6_cmp.py` (calibration table, gaps, ceilings; `r6_cal.json`, `r6_gaps.json`, `r6_ceil.json`),
`r6_split.py`, `r6_q15.py`, `r6_shrink.py`. The twin is in `data/twin_v3/` (`twin.npz`, `truth.npz`). Whole population
(all 686,824 train events, 581,168 warm-up clicks), peak 1.2 GB per script, each under 6 min. Twin metrics are
expectations over 6–8 fresh label draws of the val events (**one multinomial draw per slate**).

**The generator, fitted.**
- Sampler: K = 20 groups (k-means on the all-train impression SVD); π_u ~ Dirichlet posterior given the user's real
  group counts, with **α0 = 32** (Dirichlet-multinomial ML); items ∝ w_i·exp(κ·e_u·(f_i − m_g)) within the group;
  re-shows from the twin's own visible last 20 at the real rate by length (0.022–0.026), rank law ρ(1..20) =
  0.14, 0.12, 0.10 … 0.011; no duplicate items in a slate.
- **κ = 2.0.** Most of round 5's "+0.057 within-group tilt" is an SVD artefact (f_i is estimated from the same users'
  impressions): κ = 0 already reproduces +0.046.
- Choice: β 6.89 (taste, 8-sphere), a 0.63 (log π_u(g)/p(g)), b 1.78 (e_u·(f_i − m_g)), γ 0.11 (repeat),
  c_u = 4.05 + 0.64·z_u (z_u by the rank of the user's real has-click rate). Warm-up: one forced-choice pseudo-slate
  from the same sampler per real warm-up click, at real timestamps.
- (β, a, b) were fitted by indirect inference on the round-5 [B] within-event AUCs. (c0, γ, σ) were fitted
  analytically to has-click, repeat CTR and the between-user has-click excess variance.

**Calibration table (real / twin).**

| statistic | real | twin v3 |
|---|---|---|
| [B] within AUC: taste, e·m_g, e·(f − m_g) (fitted) | 0.7940, 0.5632, 0.5142 | 0.7941, 0.5625, 0.5125 |
| [B] exposure shift within / between group | +0.0567 / **+0.1357** | +0.0536 / **+0.1204** |
| group-share split-half, odd/even events (per-group corr across users) | 0.746 | 0.730 |
| same, days 0–3 vs 4–6 (drift check: static π is right) | 0.734 | 0.732 |
| P(two fresh slots share a group) / distinct groups | 0.1109 / 6.66 | 0.1057 / 6.72 |
| has-click | 0.6290 | 0.6289 |
| has-click by h_len 0 / 1–4 / 5–19 / 20 | **0.429** / 0.582 / 0.600 / 0.645 | **0.535** / 0.601 / 0.602 / 0.642 |
| repeat slots / repeat CTR / fresh CTR | 0.0259 / 0.293 / 0.0568 | 0.0259 / 0.296 / 0.0567 |
| CTR by e·f decile (fresh val rows) | 0.044 0.045 0.047 0.050 0.051 0.053 0.057 0.063 0.073 **0.086** | 0.042 0.045 0.049 0.051 0.054 0.057 0.059 0.064 0.070 0.082 |
| IIA competitor coefficient (r5b_iia form, cosine taste) | +0.011 (se 0.014) | +0.038 (0.015) |
| light estimator global / within / has-click (VAL_DAY=4) | 0.8102 / 0.7989 / **0.6698** | 0.8089 / 0.7978 / **0.6583** |

Fidelity misses:
- the twin's π_u is a little too diffuse (between-group shift 0.120 vs 0.136);
- real has-click depends on the user's state (empty history 0.43; the twin's static c_u gives 0.54);
- the real exposure response is convex (a hinge at the top two deciles), where the twin's log π is near-linear.

The old T1 IIA residual (−0.175) disappears with a cosine taste score on real data (+0.011). **IIA is closed.**

**Real-vs-twin gaps** (the same light estimator, cross-fitted, on both worlds). Value = Δwithin × (dGlobal/dWithin)
+ Δhas × (dGlobal/dHas). The conversion factors were measured on the twin by swapping in the true shares (or the true
P(any)) on that segment only. The SE is from a 40-draw real event bootstrap. Negative = real lags the twin (structure we
still miss). Positive = real has structure the twin lacks.

| segment | Δwithin | Δhas | value, global AUC (se) | reading |
|---|---|---|---|---|
| all | +0.0010 | **+0.0115** | +0.0019 (0.0014) | almost all has-click |
| h_len 1–4 / n_imp 0–49 | +0.011 / +0.006 | +0.033 / +0.023 | **+0.0017 / +0.0035** | has-click state of light users. The real estimator's 3 outside features already get it (real has-click 0.670 = production tsf20's 0.671) |
| delay 48 h+ | +0.014 | +0.034 | +0.0015 (0.0004) | same population (light users) |
| repeat rows | +0.010 | | +0.0037 (0.0005) | repeat recency: `reprec` pays on real, and the twin's γ has no recency |
| item pop q1 / q2 / q4 / q5 | −0.042 / −0.014 / +0.018 / +0.031 | | −0.011 / −0.003 / +0.005 / +0.009 (net ≈ 0) | **an item appeal ∝ popularity** that the twin lacks; it redistributes ranking, so it isn't additive |
| item groups g0, g2, g1 / g4, g14, g12 | +0.038, +0.024, +0.021 / −0.031, −0.012, −0.009 | | +0.004, +0.003, +0.001 / −0.005, −0.0015, −0.0009 (net +0.0008) | group-level intercepts and slopes (round 4: Q20/Q23 territory, post-hoc +0.0001) |
| **h_len 20** | **−0.0026** | −0.0036 | **−0.0013 (0.0009)** | heavy users: real lags the twin → Q26 |
| **n_imp 50–199 / 200–599** | **−0.0028 / −0.0019** | +0.005 / −0.004 | **−0.0014 (0.0013) / −0.0002** | same direction → Q26 |
| h_len 5–19, delay 0–48 h, fresh rows | within ±0.002 | | within ±0.0008 | no gap |

So the only "real lags the twin" signal of about 0.001 is **heavy users** (1.5 SE on each of two overlapping cuts). Every
segment where real beats the twin is structure that a light estimator *already* captures on real data (user state
for has-click, repeat recency, item popularity). That is twin fidelity, not a production gap.

**Ceilings on twin v3** (global AUC, light estimator = 0.8089; oracle p = **0.9260**, the old twin's 0.906 plus the
exposure term).

| arm (cross-fitted, refit) | global | Δ |
|---|---|---|
| item vectors at cos 0.80 / **0.833 (as estimated)** / 0.843 / 0.853 / 0.87 / 0.90 / 0.95 | 0.7975 / 0.8100 / 0.8138 / 0.8176 / 0.8241 / 0.8355 / 0.8544 | **+0.0038 per +0.01 cos** (T3/T4's rule holds on the correct generator) |
| true item vectors (Rocchio users) | 0.8727 | +0.064 |
| true user taste, estimated items / both true | 0.8639 / 0.9201 | +0.055 / +0.111 |
| **all exposure true** (π_u, e_u, f, groups) | 0.8165 | **+0.0072** |
| user side only (true π_u, mapped to the estimated groups) | 0.8124 | +0.0031 |
| item side only (true groups + f; π̂_u, ê_u from the impressions) | 0.8112 | +0.0019 |
| true group part (π_u, e·m_g) / true within-group part | 0.8136 / 0.8119 | +0.0044 / +0.0026 |
| true c_u in the outside option | 0.8121 | +0.0031 |
| reachable exposure fixes: Q15 2-fold global basis | twin 0.80948 / real 0.81033 | **+0.00024 / +0.00014** |
| reachable: π̂ shrinkage α 5 → 32 / 64 / posterior E[log π] | twin +0.00013 / +0.00014 / +0.00009; real +0.0000 | nil |

Readings:
1. **The headroom is in taste estimation.** It is 0.11 of the 0.117 gap to the oracle, and about half each on items
   and users. Exposure has +0.007 of headroom, and +0.003 is has-click (c_u). Q21's pass rule ("run Q22 if
   exposure-truth minus estimate ≥ +0.003") is met on paper, but the reachable part is tiny. The user side
   (+0.0031) is count-limited, and no shrinkage form recovers it. The item side (+0.0019) is the whole ceiling for
   Q15/Q22, and the Q15 rule takes +0.0002 of it on both worlds. The twin predicts the real gain (+0.00024 vs
   +0.00014), which validates it as a gate. **Q22 and Q15 are demoted.**
2. **+0.004 global needs +0.01 item cos** (re-derived: +0.0038). 5b T3 found perfect users lift items only
   +0.011 cos. The item side stays data-limited, and better item estimators remain the one large reservoir, at about
   +0.0004 global per +0.001 cos.
3. **No missing channel ≥ +0.002.** The only gap where real lags the generator is heavy users, about −0.0013
   (Q26). Everything else is structure the twin lacks and the estimators already have.

## Q26 [DEAD 30 Oct, executor: on real day 4 every heavy-user arm (2-means, beta_u, last-10, dispersion, skip taste, per-user MNL) is inside ±0.0001 global as a residual on the Q11 bag; best +0.00003 [-0.00006,+0.00012]; see RESULTS.md] Heavy-user taste structure: why real lags the correct twin at h_len 20 / n_imp 50–599

**Mechanism.** Round-6 gaps. At h_len 20 the real within-event AUC is 0.8283 against the twin's 0.8309 (−0.0026,
worth −0.0013 ± 0.0009 global). At n_imp 50–199 it is −0.0028 within (−0.0014 ± 0.0013). The twin's taste is one
static unit vector with a common β. Real heavy users have more clicks than the twin needs to pin that vector down, yet
are predicted worse. Candidates:
- (i) per-user β_u heterogeneity (Q7's premise: round-1 split-half +0.10);
- (ii) multi-modal taste (2–3 interest centroids, which a mean vector blurs);
- (iii) slow taste drift. Q8 makes (iii) unlikely: hour decay is monotone worse.

**Why ≥ +0.002 is unlikely (P ≈ 0.04; expected +0.0003 to +0.0010).** The gap is −0.0013 at 1.5 SE, and an
estimator rarely recovers the full gap. It is the only real-below-twin segment the twin v3 found.

**Test spec.** `r6_q26.py`, light, using `r6_cmp.py`'s estimator and both worlds (twin = the null for the same
estimator).
1. Restrict to h_len 20 and n_imp ≥ 50 val events.
2. Add, one at a time:
   - (a) a 2-centroid taste score: k-means k = 2 on the user's pre-C4 clicked V̂, max and soft-max cosine;
   - (b) a per-user taste slope: cross-fitted β_u from the user's own pre-C4 slates (one-parameter conditional logit
     per user, shrunk to 1);
   - (c) the last-10-clicks taste minus the all-clicks taste.
3. Report Δwithin on real minus Δwithin on twin (the twin's Δ is what the noise of a richer estimator buys under a
   single-centroid truth).

**Pass (gate).** Real − twin Δwithin ≥ +0.002 on the heavy segment for any arm. Then put that column into the Q11 bag
(200-draw event bootstrap, ≥ +0.0003 with CI > 0).

**Leak.** Pre-C4 clicks and slates only.

**Cost.** Gate 45 min, < 1.5 GB.

## Q27 [OPEN, low] Twin v3.1 fidelity: state-dependent c_u, item appeal, repeat recency, sharper π_u, hinge exposure

**Mechanism.** The round-6 calibration misses, each of which the real light estimator exploits and the twin lacks:
- has-click by visible history length (0.43 at h_len 0, against the twin's 0.54);
- an item appeal ∝ popularity (the pop-quintile redistribution ±0.04 within);
- repeat recency (`reprec`);
- π_u concentration (between-group shift 0.120 vs 0.136; use a Dirichlet mixture over α);
- the convex top of the exposure response.

They matter only if the twin is used as a gate again. None is a production lever. Real has-click and repeats are
already at production level, and the real estimator's has-click AUC equals tsf20's.

**Test spec.** Add c_u = c0 + σz_u + δ·1[h_len = 0] + ρ·log(1 + h_len), an item intercept θ·log w_i, γ(rank),
an α mixture and a hinge on log π to `r6_twin3.py`, fitted by the same moment / indirect-inference loop. Then re-run
`r6_cmp.py`. Pass if every row of the round-6 calibration table is within 2 SE and the all-segment gap is within
±0.0005.

**Cost.** 1 h, < 1.5 GB.

---

**Round-6 status notes.**
- **Q21:** DONE (above).
- **Q22:** demoted. The item-side exposure ceiling is +0.0019 global in total, and k-means labels already match the
  true group for 88.7% of impressions. Run it only if Q15's GBDT-attenuation effect turns out larger than the light
  estimator shows.
- **Q15:** demoted. The light estimator gains +0.0002 (twin) and +0.0001 (real) at day 4. Its remaining case is the
  GBDT learning a flatter response from attenuated early-cutoff features, which a light MNL fit on day-4 rows can't
  show.
- **Q19 (running):** the twin supports its premise. The forced-choice warm-up on the correct sampler gives the warm-up
  clicks the same exposure lean as logged clicks.
- **Q23 / Q20:** the π̂ shrinkage level makes no difference (α 5 vs 32 vs E[log π]). Use any of them.
- **Q7:** Q26 is its cheaper gate on the one segment where real lags the generator. Run Q26 first.

**Re-rank of all OPEN items, discoverer round 6.** The correct generator says that what's left is taste estimation
(items +0.0038 per +0.01 cos) and the exposure family at eval volume. No new structural channel ≥ +0.002 exists.
1. **Q17** (decision value: the exposure wave at eval volume)
2. **Q16** (+0.0005 measured in the residual frame and missing from production)
3. **Q19** (running)
4. **Q18** (piggybacks on the next run)
5. **Q26** (+0.0003 to +0.0010; the only real-below-twin segment)
6. **Q25**, **Q23**, **Q24** (unchanged)
7. **Q15** (demoted), Q7 (after Q26), Q14, Q9, Q12
8. Q22 (demoted), Q27 (twin fidelity; only if the twin gates something again)

Closed by diagnostic in round 6:
- the IIA/T1 residual (+0.011 with cosine taste);
- the π̂ shrinkage form;
- the user-side exposure estimator form (count-limited);
- the Q15/Q22 ceiling at day 4 (item side +0.0019 total);
- round 5's within-group tilt (κ = 2, mostly an SVD artefact).

### Discoverer round 7 (30 Oct): twin v3 as an item-estimator lab

Scripts are in `docs/R5_LOOP/diag/`: `r7_common.py` (twin/real loading, the evaluator), `r7_prep.py` (`WORLD=twin|real`),
`r7_fit.py` (production fine-tune on the twin, plus a torch port of `sphere_fit.py` with candidate switches), `r7_lab1.py`
(references and baseline), `r7_lab2.py` (`ARM=<name>`, one arm per run, launched only when ≥ 4 GB is free) and
`r7_real_ref.py`. Each lab run appends one line to `r7_lab.jsonl`. Evaluator: r6_cmp's light estimator (twin only,
cross-fitted, mean over 6 label draws, SE ≈ 0.00035) with the taste column swapped for a Rocchio cos on the candidate
vectors. Cos to truth is Procrustes-aligned and reported over all items and weighted by val-candidate frequency.

**Finding: round 6's ceilings used an estimator stand-in that's far worse than the real recipe.** Round 6 scored the
twin with truth plus isotropic noise at cos 0.833 (global 0.8100). The actual production recipe, run end to end on
the twin, has almost the same all-item cos (0.834) but is much better on the items that matter (val-weighted cos
0.875, because frequently shown items are estimated well), and it scores **global 0.8271**. So the twin with its own
recipe is about **0.016 global easier than real** (real recipe 0.8117). β = 6.89 was calibrated against the noisy
stand-in, so the twin's taste signal is too strong. Step sizes still transfer: twin vs real, warm-up +0.0006 vs
+0.0007, sphere fit +0.0008 vs +0.0008. Re-derive the round-6 ceiling table with the real recipe before using its
absolute numbers. The "+0.0038 global per +0.01 cos" rule is for isotropic noise. Along the recipe's own path
(SVD → ft → sph) the slope is about +0.0045 global per +0.01 **val-weighted** cos.

**Lab table (twin v3, VAL_DAY=4).** Δ is against the production baseline. "+t·pop" is the same estimator with a
taste × log(item impressions) column added, which is what a GBDT gets for free.

| method | cos all / val-weighted | twin global (+t·pop) | Δ val cos | Δ global (+t·pop) |
|---|---|---|---|---|
| truth V | 1 / 1 | 0.87325 | | |
| truth + isotropic noise, cos 0.833 (round 6's stand-in) | 0.833 / 0.833 | 0.80996 | | |
| SVD k14 init, projected | 0.8274 / 0.8690 | 0.82443 (0.82521) | −0.0063 | −0.0027 |
| ft (no warm), projected | 0.8306 / 0.8720 | 0.82567 (0.82643) | −0.0033 | −0.0014 |
| ft warm 0.5, projected | 0.8319 / 0.8734 | 0.82625 (0.82701) | −0.0019 | −0.0008 |
| **BASELINE: ft warm + sphere fit (prod)** | **0.8342 / 0.8753** | **0.82709 (0.82785)** | 0 | 0 |
| sph + exposure term (estimated a·lpi + b·win) | 0.8347 / 0.8758 | 0.82734 (0.82810) | +0.0005 | +0.0003 (+0.0003) |
| ft 4-seed aligned average, projected (seed-to-seed cos 0.9974) | 0.8326 / 0.8740 | 0.82650 | −0.0013 | −0.0006 |
| ft 4-seed average + sph | 0.8352 / 0.8762 | 0.82744 (0.82820) | +0.0009 | +0.0004 (+0.0004) |
| base × shrink imp/(imp+20) | same cos | 0.82780 (0.82782) | 0 | +0.0007 (**+0.0000**) |
| base × shrink clk/(clk+2) | same cos | 0.82791 (0.82795) | 0 | +0.0008 (**+0.0001**) |
| **ORACLE: sph given the TRUE users** | 0.8470 / 0.8870 | 0.83421 (0.83495) | **+0.0117** | **+0.0071** |

Real references (the same evaluator on real data): ft no warm 0.81019, ft warm 0.81093, sphfit prod 0.81173.

**Verdict: no realisable item estimator reaches the +0.003 val-cos gate.** The coordinator's rule therefore stops the
lab before expo_true, cu, prior and real confirmation. No Q item was added. Exhausted on the twin, with numbers:
- **Exposure-aware likelihood:** +0.0005 cos, +0.0003 global (Q12's premise; Q12 → DEAD).
- **Averaging:** fine-tune seeds agree at cos 0.9974, so optimisation noise is about 0. A 4-seed average + sph gives
  +0.0009 cos and +0.0004 global. That costs 4× the fine-tune time at every cutoff, and production's multi-K family blend
  already averages more than this.
- **Posterior shrinkage of candidate vectors by item count:** +0.0008 global in the light MNL, but **+0.0001** once
  taste × popularity is in the model. The GBDT already has that interaction, so it's absorbed.
- **The whole item side given PERFECT users is only +0.0117 val cos / +0.0071 global (twin, which is easier than real).**
  Every user-side route to better items (Laplace/IS alternating MLE, two-sided weighting, warm-up/no-click reweighting,
  c_u) is bounded by this oracle and recovers a fraction of it. T5 already showed the un-regularised version going
  negative. Reaching +0.01 cos would take ~85% of the perfect-user oracle, which isn't plausible.
- The recipe's whole fitting chain (SVD → ft → warm → sph) is worth only +0.0063 val cos over the plain SVD init. The
  items are data-limited at ~80 impressions each, as T3/T4 said, and that now holds on the correct generator with the
  real recipe.

Not run (stopped by the gate): expo_true, cu, prior (flat/count), sph seeds, β fixed, ft epochs, K_SVD 20, 14-d averaging,
lr, warm_w 1, signed SVD, SVD/sph mix. Each is one `ARM=<name>` call to `r7_lab2.py` if wanted. Nothing above makes it
likely that any of them gets near +0.003.

**Implication for the 0.832–0.833 cluster:** if those teams have better taste estimation, it isn't a better item
estimator of this model class on these data. Look for information we don't use (Q26 heavy users, the exposure family at
eval volume, Q17) rather than an item-fit improvement.

---

### Discoverer round 8 (30 Oct): signal lost between the features and the final scores. The GBDT bag is over-boosted

Scripts and outputs are in `docs/R5_LOOP/diag/`: `r8_shift.py`, `r8_wt.py`, `r8_rounds.py`, `r8_rounds2.py` and
`r8_blend.py`, each next to its `.out`. Each one ran in under 5 min and under 1.3 GB. Frame: VAL_DAY=4, the `pt2tsn24`
cache (the Q11 control features), backbone init = logit(postU_pclick) as in production. The light GBDT tests use a
30% user subsample (941,690 training rows, `min_data_in_leaf` scaled by 0.3), and every arm runs on the same rows.

1. **The production bag runs about 10× past its optimum** (`r8_rounds2.py`). These are the two `fit_bag` configs, with
   the val AUC recorded every round and no early stopping:

   | config (production rounds) | best round | AUC at best | 200 | 500 | 1000 | production n |
   |---|---|---|---|---|---|---|
   | 31 leaves, lr 0.03 (1500) | **132** | **0.81271** | 0.81266 | 0.81237 | 0.81183 | **0.81129 (−0.00142)** |
   | 63 leaves, lr 0.02 (1200) | **154** | **0.81260** | 0.81258 | 0.81221 | 0.81165 | **0.81141 (−0.00119)** |

   The full data confirms the direction:
   - the production single model (`pipeline.py val`, 127 leaves, early-stopped) stops at **121–141 rounds** in every
     tsf log (`logs_pt2/val_tsf_k*.log`);
   - each 1500/1200-round bag member scores 0.81256–0.81271 (ctrl, `logs_r5b/q11_val.log`), against 0.81292 for the
     early-stopped single model on the same cache;
   - the tsf20 4-model bag (0.81302) is *below* its own early-stopped single model (0.81308).

   The bag's averaging only recovers what the over-boosting loses. `BAG_CFGS` was never re-tuned after
   `BACKBONE=1` made the trees fit a small residual (no doc mentions it). The final bag ships n × 1.1 on 2.1× the rows.
   `r8_rounds.py` measures the optimum at ×1.42 per doubling of the data (93 → 132 rounds), so the final members are
   over-boosted by about the same factor as at validation.
2. **The training rows are unlike the target rows, but matching them hurts** (`r8_shift.py`, `r8_wt.py`).
   - `TARGETS=all` makes 60% of training rows non-first in-session events. Adversarial AUC train vs target:
     `h_since_last_h` 0.75 (0.81 vs the last cutoff), `h_span_h` 0.73 (30% of eval rows outside the train
     p0.5–p99.5), `h_n_1d` 0.71, `u_imp` 0.68.
   - Target h_len averages 13.2–13.4, against 15–17.6 for training rows. Median u_imp is 11–12 against 20–30. Eval
     shifts from its training rows in the same way that val does from its own.
   - Re-weighting the training rows toward the target mix, against uniform (100-draw event bootstrap):

     | weighting | Δ AUC [95% CI] |
     |---|---|
     | non-first rows × 0.5 | +0.00002 [−0.00010, +0.00012] |
     | non-first rows × 0.2 | −0.00018 [−0.00031, −0.00004] |
     | first events only | −0.00029 [−0.00047, −0.00008] |
     | importance weights (h_len × delay × since-last cells) | −0.00040 [−0.00060, −0.00019] |

   - Data volume dominates: a 15% → 30% user subsample adds +0.0004 (0.81232 → 0.81271). **Closed: cohort- or
     late-cutoff weighting of the GBDT** (angles 1 and 4). The +0.0137 board offset is volume (PT §13: the twin
     reproduces the day-4 → day-6 step), and it can't be steered by weighting.
3. **The final blend's combiner** (`r8_blend.py`). The pool is `r5b_blend_small.py`'s 7 families, on 2×2 held-out event
   folds.

   | combiner | Δ vs rank Caruana (0.81517) | per fold |
   |---|---|---|
   | probit-rank with the same weights / probit Caruana | +0.00001 / +0.00002 | all > 0, tiny |
   | **logistic stack on probit ranks (signed weights)** | **+0.00013** | +0.00016 / +0.00010 / +0.00005 / +0.00022 |
   | LightGBM stacker plus event context (cross-model LSE spread, h_len, delay, u_imp) | −0.00098 | all < 0 |
   | blend shares × the best has-click model's P(any) (mnlx, has-click 0.6727 vs 0.6698–0.6712) | −0.00150 | all < 0 |

   Context stacking and share × P(any) recombination stay closed (PT §20 confirmed on the exposure pool). The one
   thing Caruana can't do is put a negative weight on a family.
4. **Raw CSVs.**
   - Timestamps are whole minutes (every value ≡ 0 mod 60). There is no sub-second or sub-minute information.
   - Within a minute, the file order of events is unrelated to has-click (AUC 0.49998 over 686k events) and to user
     activity (corr −0.003).
   - The click rate by row position inside the slate is flat (0.0625–0.0632).
   - IDs are hashes. **Closed.**
5. **Has-click for eval users** (angle 3) was not re-run. Round 4 fact 4 already measured activity + e_u + slate
   exposure at −0.00014 cross-fitted, with Σp at the multinomial null, and delay is a GBDT input (`hrs_since_cut`).
   Here the best has-click model is the MNL exposure net (0.6727). The share × P(any) recombination above (−0.0015)
   says that its edge doesn't transfer.

## Q28 [DONE 31 Oct: n* ≈ 440, held-out +0.00033 on the exposure bag (tsfx24g); in the board-0.829024 blend; see RESULTS.md] Re-tune the GBDT bag's round count under the backbone: early-stopped members, rounds scaled ×1.4 for final

**Mechanism.** Fact 1. Every GBDT family (tsf K14–K28, tsfx24e, warm) is a bag of members boosted about 10× past
the val optimum, because the `BACKBONE=1` init leaves a small residual that saturates in about 130–230 rounds. On the
subsample, the over-boosting costs −0.0012 to −0.0014 per member. On full data, the members lose about −0.0003 against
the early-stopped single model, and the bag's averaging roughly cancels that. A bag of members at their optimum keeps
the averaging gain on top of an un-degraded member. The same holds at eval, where n × 1.1 is applied to 2.1× the data
and the measured optimum scales by ×1.42.

**Honest gain.** Per GBDT family on val: +0.0002 to +0.0005. The early-stopped single is already +0.0001 above the
tsf20 bag, and bagging 4 un-degraded members usually adds +0.0001 to +0.0003. Blend: GBDT families hold about 40–60% of
the greedy weight, so about **+0.0001 to +0.0003 board**. The board could gain more than val if the final members are
over-boosted further (the ×1.1 vs ×1.42 scaling). P(≥ +0.0002 on the blend) ≈ 0.4. It's cheap and it applies to every
family at once.

**Test spec.** `r5l_q28_rounds.py`, a copy of `r5b_q11_family.py` (expo features on, same 2 configs × 2 seeds).
1. In val mode, train each member to its production n with `valid_sets=[Xte]` and `record_evaluation`. Saving the
   curve doesn't change the model.
2. Choose n*_cfg on event fold A of VAL_DAY=4 (the curve averaged over the 2 seeds). Score the bag of members truncated
   at n* (`num_iteration=n*`) on fold B, and swap the folds. Compare with the production bag 0.81455, with a 200-draw
   event bootstrap. Also report arms at 2·n* and 3·n*: a flat plateau is the safe choice for the final.
3. Optional arm: lr 0.01 with n*/3 rounds equivalent, or 4 seeds instead of 2, since cheap members allow wider bags.
4. If it passes: final mode with n = round(n* × 1.42) (the measured data-doubling factor; the final has 2.1× the
   rows). Write `data/l1/tsfx24e_es_ev.npy`, re-run the light blend (`r5b_blend_small.py` with the new family), and
   compare the held-out blend against the current one.
5. If the tsfx24e result holds, rebuild the tsf_k20/k24 final bags the same way (`fit_bag` with `num_iteration`).
   Those are val/final pipeline reruns without a cache rebuild, where the final X caches exist.

**Pass.** Bag ≥ +0.0002 over 0.81455 with CI > 0 on the cross-fitted n*, **and** the held-out blend ≥ +0.0001 on all
folds.

**Leak.** None. n* is chosen on one event fold and scored on the other. The final round count comes from val only.

**Cost.** Val about 35 min (the members are now about 10× cheaper to evaluate, but the curve run trains to n once).
Final about 15 min at n*. RAM as Q11 (5 GB final, so run it alone).

## Q29 [DEAD 31 Oct: −0.00004 vs Caruana held-out; see RESULTS.md] Signed-weight logistic stack on probit ranks in place of the rank Caruana blend

**Mechanism.** Fact 3. Caruana can only add families with positive integer counts. A logistic stack on probit ranks
can give a family a negative weight. For example, tsfx24e − λ·tsf_k20 cancels the shared, non-exposure part of the
error. On 2×2 held-out event folds it gains +0.00013 (all 4 folds > 0, range +0.00005 to +0.00022). It is the only
combiner of the six tested that beats the rank blend.

**Honest gain.** +0.0001 board (P ≈ 0.6 that it is > 0 on the board; no chance of ≥ +0.0005). It costs 20 min and can
stack with Q28.

**Test spec.** `r5l_q29_stack.py`.
1. Use the current blend pool, plus any Q28 family. L2-regularised logistic regression on the probit ranks, with C
   chosen from {0.01, 0.1, 1} on inner folds. Use 2×2 held-out event folds, as in `r8_blend.py`.
2. Print the full-val coefficients. Reject the stack if any |coef| exceeds 3× the largest Caruana-equivalent weight
   (an extrapolation risk on eval, where the volume shifts every family).
3. Eval file: Spearman vs `submission_r5b_expo_blend.csv` must be ≥ 0.998.

**Pass.** Held-out ≥ +0.0001 on all 4 folds. Then write `submission_r5l_q29.csv` as a probe candidate. Don't probe it
alone: put it behind the Q28 file.

**Leak.** None. The weights come from val only.

**Cost.** 20 min, < 1 GB.

## Q30 [OPEN, low] More training events per cutoff: TARGETS window to the end of the split (features as of c), not c + 1 day

**Mechanism.** Fact 2. The GBDT is data-hungry on *new events*: +0.0004 per doubling of users, −0.0003 when the
non-first rows are dropped. But re-snapshotting the same events at half-day cutoffs gave 0 (PT §18, `STEP_H=12`).
`TARGETS=all` only adds events in [c, c + 1 day). Events in [c + 1 day, end) appear at cutoff c only as the user's
first event. With `TARGET_END=split` (every event in [c, end) at cutoff c, features as of c plus its own history),
cutoff 1 at val gets days 1–3. That is roughly 1.6× the rows, and the extra rows are longer-delay rows, which the eval
has more of (delay p90 70 h vs 23–40 h in training).

**Honest gain.** 0 to +0.0003 per family (P ≈ 0.2). The rows are new (event, cutoff) pairs, not new events, so they
sit between the "new users" (+0.0004) and the "re-snapshot" (0) cases. It needs a cache rebuild, so run it only after
Q28 (and on Q28's round counts, since more rows move the optimum).

**Test spec.** In `pipeline.py` `train_events`, add `TARGET_END=split`: `w = (e_ts >= c) & (e_ts < end)`. Rebuild the
tsn24 val cache (6.6 GB, run it alone). Then run the Q11 bag at Q28's n* × (rows ratio)^0.5, and compare with the
Q28 bag (200-draw event bootstrap, by delay cohort).

**Pass.** ≥ +0.0002 with CI > 0, and no loss in delay 0–24 h.

**Leak.** As `TARGETS=all`. Every row's features are as of its cutoff plus its own pre-event history, and its label
is its own click.

**Cost.** One cache rebuild (about 1 h, 6.6 GB) plus one bag (35 min).

---

**Re-rank of the OPEN items, discoverer round 8.**
1. **Q28** (rounds; +0.0001 to +0.0003 on the blend; cheap, applies to every family; the only "systematic loss"
   found)
2. **Q29** (signed stack, +0.0001, 20 min)
3. Q17, Q16, Q18, Q25 (unchanged; Q18 can piggyback on the Q28 run, which saves raw scores)
4. **Q30** (after Q28)
5. The rest as in round 6.

Closed by diagnostic in round 8:
- train → target importance weighting and first-event-only training;
- a context-aware LightGBM stacker on the exposure pool;
- share × P(any) recombination with the best has-click net;
- probit vs rank averaging;
- raw-file order, sub-minute timing and slate position.

Honest sum: Q28 + Q29 is about +0.0002 to +0.0004 on the board. That doesn't close the 0.0012 gap alone. With the
exposure wave (≈ 0.8289–0.8292) and the AA w30 blend (+0.0004 to +0.0007), it gets within about 0.0003 of the 0.830441
line.

### Discoverer round 9 (30 Oct): engineering audit of the production pipeline (Q28-type losses)

Scripts and outputs are in `docs/R5_LOOP/diag/` (`r9_*.py` next to `.out`). Each ran in under 10 min and under 1.5 GB.

1. **The exposure families' eval files were built on the K28 final cache, while their val files and blend weights
   are K24** (`r9_cachek.py`, `r9_kblend.py`). `run_mnl_tsf.sh` rebuilds the shared `data/final_*` cache for every K
   it runs. The last one was K28 (29 Oct 14:12; `logs_pt2/cache_tsn_k28.log`). `r5b_q11_family.py`,
   `r5b_slatenet_expo.py` and `r5b_bilx_family.py` all read `data/final_*` in final mode and call it "the tsn24 final
   cache".
   - Proof: `sph_full` recomputed for 20,000 eval rows from `sphfit_c{CUT}_k28_prod.npy` matches the cached column to
     1.7e-6. From the K24 fit it is off by up to 1.18 (corr 0.9975).
   - `tsfx24e_ev` has Spearman 0.9938 with `tsf_k28_ev` and 0.9905 with `tsf_k24_ev`. `mnlx_tsf_k24_ev_seed0`: 0.9929
     with the K28 nets, 0.9895 with the K24 nets. The plain `mnl_tsf_k*` nets are clean: each is closest to its own K.
   - Cost on val (VAL_DAY=4): K28 vs K24 is −0.00083 for the GBDT bag (0.81192 vs 0.81275) and −0.0007 for the MNL
     nets. A surrogate puts both exposure families on K28 (a probit-rank shift by the matching non-exposure family's
     K28 − K24 difference). It moves the `submission_r5b_expo_blend.csv` blend at its fixed weights (tsfx24e 19,
     mnlx 15 of 48) by **−0.00041 [−0.00068, −0.00021]**. The surrogate adds noise, so it overstates the loss
     somewhat. **Honest loss on the board: −0.0002 to −0.0004.** It could be smaller if K28 catches up with K24 at eval
     volume, which nothing has measured.
   - **The Q28 executor's `r5b_bilx_family.py MODE=final` reads the same K28 cache.** Rebuild the cache before that
     final run, or its result is mismatched in the same way. → Q31.
2. **GBDT hyperparameters other than the round count are at their optimum** (`r9_hp.py`, r8 frame: 30% users,
   pt2tsn24, backbone init, val AUC at each curve's best round). Base (config A) 0.81271 at 132 rounds. Seed 2 of base
   gives 0.81255, so single-arm noise is ±0.00015. Leaves 7 / 15 / 127: 0.81259 / 0.81269 / 0.81236. min_data
   3000 / 200: 0.81266 / 0.81268. feature_fraction 0.2 / 0.7: 0.81249 / 0.81258. lambda_l2 100 / 0: 0.81269 /
   0.81258. lr 0.01: 0.81267 at 449 rounds. extra_trees 0.81257, path_smooth 50 0.81269. **Init scale:**
   init = s · logit(postU_pclick) gives 0.81254 / 0.81265 / 0.81271 / 0.81250 for s = 0.6 / 0.8 / 1.0 / 1.2, so the
   backbone is passed at the right scale. Nothing beats base; the round count (Q28) is the only stale setting.
   Closed.
3. **Train/eval feature parity is clean** (`r9_clicklog.py`, `r9_parity.py`).
   - The pre-cutoff click log is equally complete at every cutoff. Every click in [T0, CUT) is a train click row;
     histories add only the warm-up clicks before T0, which go back 14 days. There are 0 history-only clicks in the
     last day before any cutoff, day 7 included.
   - No eval or val event has a history click at or after its own cutoff.
   - All 141 cached columns: first events with delay < 24 h, 10% of users. The eval jump off the cutoff 4–6 block
     trend matches val's jump off blocks 1–3 within 0.17 IQR for every column. NaN rates are 0 everywhere. No code
     path differs at eval.
4. **The MNL nets are trained right.**
   - Every `nn_val_mnl_*` curve (OneCycle, 8 epochs) is flat within ±0.00005 from epoch 5 to 8, and the last epoch is
     within 0.0001 of the best one. Neither over- nor under-trained.
   - The 16-epoch run (`nn_val_mnl_big_k24`) falls from 0.81279 to 0.81179: more passes over the same rows overfit.
   - Final mode keeps 8 epochs on 2.1× the rows: the same number of passes per row, so the ×1.1 question doesn't
     apply to the nets.
5. **The sphere fit at eval** (`logs_pt2/sphfit_prod_k24_d7.log`) stops after 9 epochs on random-15% dev, like days
   1–6 (10–11 epochs). Its 15% dev hold-out drops data from the vectors, but every sphere-fit variant sits at the data
   ceiling (PT2 closed list). No action.
6. **A RATES normalisation slip, harmless** (`r9_feat.py`). `u_exp_clicks` sums expected clicks over logged events,
   which start at T0, but is divided by d_log: days since the first warm-up click, which is 14 + d. So the column
   scales as d / (14 + d) across cutoffs: block medians 0.066 → 0.236 at val → 0.336 at eval. `h_pop_mean` is
   log1p of raw cumulative log counts and also drifts with the cutoff. On the r9 frame, 2-seed means: base 0.81264,
   exact `u_exp_clicks × d_log / d_tr` 0.81259, `h_pop_mean − log(d_log)` 0.81271 (seed 1 only, 0.00000 vs its seed),
   all drifting columns divided by their per-cutoff median 0.81264. The trees already absorb the drift. **Closed; no
   fix.**

Honest sum, round 9: one real engineering loss beyond Q28, the K-cache mismatch (Q31, +0.0002 to +0.0004 board).
Everything else audited (hyperparameters, init scale, feature parity, click-log completeness, net epochs, final-mode
epochs, sphere fit at eval, RATES drift) is at its optimum or under +0.0001. With the Q28 and Q29 estimates, the
engineering track totals about +0.0004 to +0.0008 board.

**Re-rank of the OPEN items, discoverer round 9:** 1. **Q31** (before Q28's final run, which shares the cache) →
2. Q28 → 3. Q29 → 4. as in round 8.

## Q31 [DONE 31 Oct: K24 cache verified 1.9e-06, final_meta.txt guard; see RESULTS.md] Rebuild the K24 final cache and re-run the exposure families' final mode

**Mechanism.** Fact 1 above. The val side is K24, but the eval side of `tsfx24e` and `mnlx_tsf_k24` (and of Q28's
`tsfx24q`/`tsfx24b`, if they are built now) is K28. The blend weights were chosen for K24 models.

**Honest gain.** +0.0002 to +0.0004 on the board for the current exposure blend. The same fix also keeps Q28's
families honest. P(≥ +0.0002) ≈ 0.6.

**Fix spec.**
1. Rebuild the cache, alone (6.6 GB): `env $PROD K_SVD=24 CACHE_X=1 CACHE_ONLY=1 DATA_DIR=$PWD/data python
   pipeline.py final`, with `$PROD` as in `run_mnl_tsf.sh`. Check `cmp data/final_Rev.npy data/final_Rev_backup.npy`
   (the rows must not change). Then run `docs/R5_LOOP/diag/r9_cachek.py`: K24 must match to < 1e-5.
2. Re-run `MODE=final python r5b_q11_family.py` → `data/l1/tsfx24e_ev.npy`. Then run
   `LOSS=mnl SEED=0 TAG=mnlx_tsf_k24 DATA_DIR=data python r5b_slatenet_expo.py final`. Both read
   `data/r5b_expo_final_*`, which doesn't depend on K and stays valid. Then run Q28's final
   (`r5b_bilx_family.py MODE=final`) on the same cache.
3. Re-run `r5b_blend_small.py` (or the full `r5b_team_greedy.py`). The val weights don't change. Check that the eval
   Spearman of `tsfx24e_ev` with `tsf_k24_ev` is now above its Spearman with `tsf_k28_ev`.
4. Guard against a repeat: in `pipeline.py` CACHE_X final mode, also write `data/final_meta.txt` with `K_SVD`, and the
   flag string. Each final-mode r5b/r5l script should assert that it matches the K of its val cache.

**Pass.** The diagnostic checks in step 1 and step 3. No new AUC gate is needed: the fix only makes eval match what
val already measured.

**Leak.** None.

**Cost.** Cache about 1 h at 6.6 GB, alone. GBDT final about 45 min. Net final about 35 min at 4.5 GB.

---

### Discoverer round 10 (31 Oct): real vs twin v3 on time, state and feedback. One new generator fact: the sampler reacts to clicks

Scripts and outputs are in `docs/R5_LOOP/diag/` (`r10_*.py` next to `.out`). Each ran through `r6_ramgate.sh`, under 6 min and
1.4 GB. Twin v3 replays the real users and timestamps, so a twin number is the null for the same events and the same
code: twin v3 has no time, no state, no fatigue and a static π_u.

1. **The sampler reacts to clicks** (`r10_adapt.py`, D7). After a click on an item of group g, the next slate's
   fresh share of g, minus the user's leave-event-out share of g:

   | gap to next event | real, clicked group | real, skipped-item group (control) | twin, clicked group | twin, skipped |
   |---|---|---|---|---|
   | < 15 min | **+0.0123** ± 0.0008 | −0.0013 | −0.0022 | −0.0022 |
   | 15 min – 2 h | **+0.0117** ± 0.0004 | −0.0023 | −0.0034 | −0.0035 |
   | 2 – 12 h | **+0.0082** ± 0.0003 | −0.0046 | −0.0049 | −0.0053 |
   | 12 – 48 h | **+0.0043** ± 0.0004 | −0.0096 | −0.0091 | −0.0102 |
   | 48 h + | +0.0011 ± 0.0015 | −0.0171 | −0.0184 | −0.0176 |

   The negative baseline is the leave-one-out bias. It is the same in both worlds and for the skipped control.
   - Net of it, a click raises the next slate's share of the clicked group by **+0.0145**. That is about 13% of an
     average group share (0.11).
   - The boost holds at +0.013 to +0.019 out to 48 h and beyond.
   - The skipped item's group gets only +0.001.

   Round 6's static-π check (split-half days 0–3 vs 4–6, 0.734 vs 0.732) could not see this. A click moves the share a
   little, and the user's long-run mix barely changes.

   **So the real π_u(t) is dynamic and click-driven**: agents that win attention get more slots. Q11's e_u weights
   every pre-cutoff impression equally and ignores which groups were clicked when. This is the first sampler property
   since round 5 that production gets wrong (→ Q32, Q33, Q37).

   Two follow-up diagnostics are written but were still queued behind Track A's RAM reservation at writing time:
   - `r10_react.py` R1/R2: is the reaction item-to-item inside the group, and does it accumulate over the last 5 clicks?
   - `r10_recent.py` P1: recency-weighted e_u, real vs twin.

   Their numbers are added below if they land.
2. **Closed: real matches twin within noise.**
   - **Item appeal drift.** The item CTR residual autocorrelation is flat in lag. For lags 1–5, real is +0.161 / +0.169 /
     +0.154 / +0.160 / +0.157 and the twin +0.158 / +0.163 / +0.160 / +0.169 / +0.142 (`r10_itemdrift.py`).
   - **Item supply.** Per-item daily count dispersion is 0.997 (Poisson). The CTR elasticity to the item's same-day share
     is +0.008, against a permutation null sd of 0.018 (`r10_supply.py`). The −0.17 in `r10_drift.py` F5b came from 217
     large items, so it was noise.
   - **Item age.** No item is born inside the window (`r10_drift.py` F6).
   - **Group × day CTR.** Real χ² is 162 on 114 df, against the twin's 104. But the residual isn't persistent (lag-1 corr
     −0.04), so the previous day can't predict it.
   - **Has-click state** (`r10_gen.py` D2). has_t minus the LOO rate, given has_{t−1}, matches the twin at every gap
     within 1–2 SE (e.g. 2–12 h: −0.053 vs −0.053).
   - **Delay** (D5). Val has-click by delay:

     | delay | 0–6 h | 6–12 h | 12–24 h | 24–48 h | 48–72 h |
     |---|---|---|---|---|---|
     | real | 0.620 | 0.631 | 0.628 | 0.638 | 0.627 |
     | twin | 0.640 | 0.623 | 0.632 | 0.619 | 0.625 |

     Real rises slightly with delay (about 2.5 SE at the ends). `hrs_since_cut` already carries this (see the
     per-cohort recalibration below).
   - **Slate composition and has-click** (D6). By distinct groups, real is 0.663 / 0.635 / 0.621 / 0.607 and the twin
     0.669 / 0.636 / 0.621 / 0.607.
3. **Small real-vs-twin differences that don't pay over the bag** (`r10_resid.py`). This is the clogit gate over
   `tsfx24g`: 30,154 clicked val events, cross-fitted by user, bag global 0.81489.
   - **Skip fatigue.** A never-clicked item re-shown to the same user has CTR 0.0586 at 1–6 h after the last showing and
     0.0528 at 72 h and later on real. The twin is flat. After a second re-showing the CTR is 0.044 real vs 0.056 twin.
     But this touches only 0.6% of val rows. Indicator, log-hours and count columns give dWithin −0.00004 and dGlobal
     ±0.00000. Closed (confirms the earlier DTAG verdict).
   - **Repeat × exposure.** Real repeat CTR by lpi quintile runs 0.208 → 0.359, against the twin's 0.230 → 0.368, so real
     is steeper at the bottom. `rep × g_lpi` gives dWithin −0.00021 [−0.00037, −0.00003] and dGlobal −0.00014. The bag
     already has it. Closed.
   - **Group-conditional taste** (the user's taste from clicks in the candidate's group, shrunk to the global taste).
     Standalone within is 0.7708, worse than the global taste's 0.7807. Over the bag: dWithin +0.00001, dGlobal −0.00001.
     Taste is one global vector, not per agent. Closed.
   - **Per-cohort recalibration of the bag** (re-check of PT §18's "+0.00015"). The affine form is
     logit p' = α_c + a_c·logit(bag):

     | cohorts | affine | intercepts only |
     |---|---|---|
     | h_len × delay | **−0.00033** [−0.00042, −0.00023] | −0.00013 |
     | u_imp × delay | −0.00022 | −0.00004 |
     | delay only | −0.00005 | −0.00003 |
     | h_len only | −0.00004 | −0.00001 |

     The exposure bag is calibrated across cohorts. Closed.

**Old verdicts re-checked against the lowered bar** (items that measured ≥ +0.0001 but were killed at +0.0003):
- Q23 nocat (+0.00015) is already in QUEUE_A A3.
- Luka's SLATE=1 (+0.00027) is A4.
- Q15 (+0.00014 on the light estimator) is re-ranked up below.
- The round-7 lab items stopped at its +0.003 cos gate measured +0.0003 to +0.0004 global on the twin. They are
  re-flagged as Q34–Q36.
- PT §18 recalibration is now negative (above).
- Q19 (+0.00006), Q8 (+0.00004), Q16 (≤ +0.00007) and round 5 D/G (≤ +0.00007) stay dead.

## Q32 [DEAD 31 Oct: profiles −0.00001 to −0.00007 residual; joint +0.00010, CI spans 0; see RESULTS.md] Click-reactive exposure profile: estimate the current group mix π_u(t) from recency- and click-weighted impressions, not the flat all-impressions mean

**Mechanism.** Fact 1 of round 10.
- The sampler gives the clicked group about +0.0145 more of the next slate (13% relative), and the boost lasts beyond
  48 h. So the target slate is drawn from a π_u(t) tilted toward the user's recently clicked groups.
- Round 2's share-only fit suggests the choice rule's exposure term is a·log π_u(t). If so, the Q11 profile e_u is a
  blurred estimate of the quantity that enters utility: it puts equal weight on every pre-cutoff impression, plus the
  own slate.
- The error is biggest for users whose recent clicks moved their mix. Those are the active users, with the most rows.
- The own slate is the freshest sample of π_u(t), yet Q11 gives it only 10 of n_imp + 10 weight.

**Why ≥ +0.0005 is plausible (P ≈ 0.15; expected +0.0001 to +0.0005).**
- For: the exposure channel is worth +0.00175 with the static estimator, and `ex_cos` is the bag's #1 feature. A
  13%-per-click drift that the estimator ignores is a first-order misspecification of that feature, not a new weak
  channel.
- Against: round 5's l_clk (π^click shrunk to π^imp) was only +0.00005 global, and the impressions already partly
  reflect past clicks.

**Light evidence (discoverer, added after `r10_recent.out` landed; read before gating).** P1 within on fresh rows for h = ∞/30/10/3 slates: real 0.5588/0.5590/0.5592/0.5586, twin 0.5591/0.5593/0.5592/0.5571. Real prefers recency no more than the static-π twin does, so the recency-weighted profile has no real-only signal. P2 over the bag: cos_h3 dWithin +0.00030 [+0.00010, +0.00051] but dGlobal −0.00001; every dcos arm dGlobal −0.00005 to −0.00007 (CI < 0); grp_recent5 ±0. Reading: the sampler reaction is real, but the flat Q11 profile already estimates the π that drives clicks. Expect the recency arms to fail; the click-boosted e_u^c arm and Q33 are the untested parts. Original note:
- `r10_recent.py` P1: within-event AUC of cos(e_h, f_i) for slate-recency half-lives h = ∞ / 30 / 10 / 3 slates, real
  against twin. The twin's π is static, so it should prefer h = ∞.
- P2: the clogit gate over `tsfx24g` for cos(e_h, f), cos(e_h, f) − cos(e_∞, f), and the recent-5-slate group share.
- If P1 on real prefers a finite h and the twin doesn't, the mechanism is confirmed.

**Gate spec (GATE EXECUTOR, residual over the exposure bag, VAL_DAY=4).** `r6b_q32.py`.
1. Use the Q11 basis at c4 (`r5l_q23_common.expo_state`, the production e_u definition).
   - Recency profile: e_u^(h) = Σ_k w_k f(slate k) / Σ_k w_k over pre-C4 slates, with w_k = exp(−k/h) and k the recency
     rank (0 = newest). Add the own slate at weight 1. Use h ∈ {3, 10, 30}.
   - Click-boosted variant: e_u^c = e_u + λ·(mean f of the user's last 5 pre-C4 clicked items), λ ∈ {0.1, 0.3}.
2. Columns for each h:
   - cos(e^(h), f_i);
   - the dot over blocks 1–8 and over 9–23, each with its `_dmax`;
   - cos(e^(h), f_i) − ex_cos;
   - log(n_recent5(g) + 0.5) − log(n_all(g) + 0.5) for the candidate's group.
3. Gate 1, GBDT residual (the Q23 harness, `r5l_q23_resid.py`):
   - all rows, init logit(`pt2tsx24g_pva_bag`);
   - inputs: the tsn24 cache + Q11's 38 columns + the arm;
   - 2-fold by user, 2 seeds, 300 rounds, 150-draw paired user bootstrap;
   - compare against the same frame with no arm.

   Gate 2: the clogit in `r10_recent.py` P2.

**Pass.** Residual ≥ +0.0001 with CI > 0, and the clogit dGlobal is not negative.

**Heavy build spec (BLENDER).**
1. Add the winning arm's columns to `r5b_expo.exposure_feats` behind `EXPO_REC=h`. Each row's slate recency ranks come
   from its own pre-cutoff slates (strictly < c), so every training cutoff gets its own profile.
2. Write `data/r5b_expo{rec}_spec_tr/va.npy` and `_final_tr/ev.npy`.
3. Run `r5b_q28_family.py` (n* ≈ 440 at val, × 1.4 at final) on the tsn24 cache plus the new columns, as family
   `tsfx24r`. Assert `K_SVD=24` in `data/final_meta.txt` before the final run.
4. Run `r5b_team_greedy.py`.

That is about 35 min val + 45 min final, at 5 GB. If the bag passes, also feed the same columns to the MNL exposure
branch (`r5b_slatenet_expo.py`, seed 0).

**Leak.** Inputs are only the row's own slates before its cutoff, the row's own (scored) slate, and pre-cutoff clicks.
Recency ranks use slate timestamps strictly < c. At eval: all train slates (all before 27 Jan) plus the eval slate. No
later slate of any user enters.

**Cost.** Gate 45 min at < 2 GB. Build as above.

## Q33 [DEAD 31 Oct: +0.00006 [−0.00007, +0.00014]; see RESULTS.md] Choice-side counterpart of the click reaction: recent-click group and item-to-item exposure columns

**Mechanism.** Suppose the reaction is an agent re-targeting the user after a click. The slots it adds may then be
drawn near the clicked item in exposure space (item-to-item), not just from the same group. Those slots would carry a
different click rate from the base π_u slots.

Candidate-level columns:
- `rc_n5`: the number of the user's last 5 pre-C4 clicks in the candidate's group;
- `rc_last`: whether the last click was in the same group;
- `rc_dec`: a group count decayed by click recency, exp(−k/5);
- `rc_fcos`: the max cos, in the impression basis, between the candidate and the last 5 clicked items; `rc_fcos1` is
  the same for the last click only.

The bag has taste-space history similarity (`svd_last_cos`, `sph_hist`), but nothing in the exposure basis keyed to
click recency.

**Why ≥ +0.0005 is plausible (P ≈ 0.08; expected 0 to +0.0003).** Fact 1 establishes the sampler side; whether choice
also responds is open. `r10_react.py` answers three questions:
- R1: are next-slate items closer to the clicked item than to a skipped one, real vs twin?
- R2: how big is the boost at 0 / 1 / 2 / 3+ of the last 5 clicks?
- R3: the clogit gate for the five columns.

R1 and R2 together say whether the reaction is item-level and cumulative.

**Gate spec.** Run `docs/R5_LOOP/diag/r10_react.py` (light, < 2 GB) if its `.out` doesn't have R3 yet. Then run the same
GBDT residual harness as Q32, with the 5 columns plus `_dmax`.

**Pass.** Residual ≥ +0.0001 with CI > 0.

**Heavy build spec.** As Q32; one `EXPO_REC` switch can carry both column sets. The clicks are pre-cutoff history clicks
(`h_ts < c`), and the basis is the per-cutoff Q11 basis.

**Leak.** Pre-cutoff clicks and impressions only.

**Cost.** Gate 30 min.

## Q34 [DEAD 1 Nov: cheap K14 4-seed avg column +0.00004 [−0.00004, +0.00012], +0.00002 net of control; see RESULTS] Seed-averaged taste vectors as extra GBDT columns (re-flag of round 7: 4-seed ft average + sph = +0.0009 val cos, +0.0004 twin global)

**Mechanism.**
- Round 7 measured fine-tune seed-to-seed cos at 0.9974.
- A 4-seed aligned average + sphere fit gave +0.0009 val-weighted cos and +0.0004 global on twin v3 (light estimator,
  +t·pop). Round 7 stopped it at its +0.003 cos gate, not for lack of a gain.
- Production's multi-K families average across K, not across seeds at one K. So the variance part of the item error is
  still in every family's taste columns, and taste columns are the GBDT's #2–#5 features.

**Why ≥ +0.0005 is plausible (P ≈ 0.1; expected +0.0001 to +0.0004).**
- For: +0.0004 twin global for the light estimator. Round 7 found that step sizes transfer from twin to real about 1:1
  (warm-up +0.0006 vs +0.0007, sphere fit +0.0008 vs +0.0008).
- Against: the team blend already averages families, which recovers part of it.

**Gate spec.** `r6b_q34.py`.
1. At the day-4 cutoff, run the production fine-tune (`pipeline.get_ft`, K24, tag `_w0.5s1t0`) for seeds 1–3 (seed 0
   exists).
2. Align each to seed 0 by orthogonal Procrustes on items, weighted by impressions.
3. Average, project, and run `sphere_fit.py` (production recipe) once on the average. `r7_lab2.py ARM=ftavg14` has the
   K14 version.
4. Columns: `sph_roc`, `sph_full`, `sph_hist` and `ft_roc` from the averaged vectors, each with `_dmax`, as residual
   columns over the bag (Q32 harness).

**Pass.** Residual ≥ +0.0001 with CI > 0.

**Heavy build spec.**
1. Build the averaged vectors at every training cutoff (days 1–3 for val; days 1–6 + 7 for final). That is 3 extra
   fine-tunes per cutoff (about 20 min each) plus one sphere fit each.
2. Rebuild the tsn24 cache with `FT_SEEDS=4` (6.6 GB, alone).
3. Run `r5b_q28_family.py` → family `tsfx24s`, then the team greedy.

The fine-tunes total about 8–10 h. Run them overnight in a nohup driver.

**Leak.** None new: the same pre-cutoff training data at each cutoff, just more seeds.

**Cost.** Gate 1.5 h (3 fine-tunes) at < 3 GB. Build overnight.

## Q35 [OPEN] Exposure-aware sphere fit as a residual taste column (re-flag of Q12: +0.0005 val cos, +0.0003 twin global)

**Mechanism.**
- The sphere fit's choice likelihood has no exposure term. So the item vectors absorb part of the click excess on
  high-π groups as taste.
- Round 7's `ARM=expo_est` (the estimated a·lpi + b·win in the likelihood) gave +0.0005 cos and +0.0003 global on the
  twin. Q12 was killed at the +0.0003 bar, which it just touched.
- With Q32's dynamic π_u(t), the right exposure offset in that likelihood is the per-event one, not the per-user mean.
  Round 7 never tried that variant.

**Why ≥ +0.0005 is plausible (P ≈ 0.07; expected +0.0001 to +0.0003).**

**Gate spec.**
1. Port `r7_lab2.py ARM=expo_est` to real data at the day-4 cutoff (the `r7_real_ref.py` frame). Use the offset
   a·E[log π_u(g)] + b·e_u·(f_i − m_g) per training event, with (a, b) fixed from round 6 at (0.63, 1.78).
2. Variant: a per-event offset from Q32's e_u^(h).
3. Columns: `sph_roc`, `sph_full` and `sph_hist` from the new vectors, as residuals over the bag.

**Pass.** Residual ≥ +0.0001 with CI > 0.

**Heavy build spec.**
1. Run the sphere fit with the offset at every cutoff (one fit per cutoff, about 10 min).
2. Rebuild the cache and run `r5b_q28_family.py` → `tsfx24p`.
3. Run the team greedy.

**Leak.** The offset uses each training event's own pre-cutoff state plus its own slate.

**Cost.** Gate 1 h at < 3 GB.

## Q36 [DEAD 1 Nov: twin −0.0004 global; real w1+outside column +0.00003 [−0.00006, +0.00011]; see RESULTS] Warm-up pseudo-slates with an outside option at weight 1 (re-flag of 5b T9)

**Mechanism.**
- 5b T9: real warm-up clicks are as informative as logged clicks (N = 3: 0.7489 vs 0.7529).
- The fine-tune still treats them as forced-choice pseudo-slates at WARM_W = 0.5. But the generator's warm-up clicks
  came from real slates that had a no-click option.
- Q19 fixed the companions and found nothing over the bag. The weight and outside-option half was never tested: round
  7's `warm1_sph` arm wasn't run.

**Why ≥ +0.0005 is plausible (P ≈ 0.04; expected 0 to +0.0002).** WARM itself was worth +0.0007, and the weight change
is a fraction of that.

**Gate spec.**
1. Run `r7_lab2.py ARM=warm1_sph` on the twin first (5 min).
2. Then run it on real: `get_ft` with `WARM_W=1` and an outside logit set to the user's c_u prior, estimated without
   pre-T0 data.
3. Columns as in Q34, as a residual over the bag.

**Pass.** Residual ≥ +0.0001 with CI > 0.

**Heavy build spec.** As Q34, but with one fine-tune per cutoff instead of three.

**Leak.** None: warm-up clicks are before T0.

**Cost.** Gate 45 min.

## Q37 [OPEN, low] Twin v3.2: click-reactive π_u(t) in the twin sampler

**Mechanism.** Fact 1. Twin v3 draws every slate from a static π_u. So it can't gate Q32 or Q33, and it can't tell
whether the exposure utility uses π_u(t) or the mean π_u.

**Spec.**
1. In `r6_twin3.py` `draw_groups`, draw slates event by event inside `simulate` from
   π_u(t) ∝ π_u · exp(η·Σ_{recent clicks} 1[g]·decay).
2. Fit η and the decay to the D7 table.
3. Fit both choice forms (a·log π_u vs a·log π_u(t)) by indirect inference on the real Q32 P1 numbers.

**Pass.** The twin reproduces the D7 table within 2 SE. This is a gate tool, not a production lever.

**Cost.** 1.5 h at < 1.5 GB.

---

**Re-rank of the OPEN items, discoverer round 10** (Q9 and Q14 are RUNNING with the gate executor):
1. **Q32**: the one new generator fact; a first-order error in the #1 feature; cheap gate.
2. **Q33**: the same mechanism on the choice side; can share Q32's gate run.
3. **Q15**: re-ranked up. It measured +0.00014 on the real light estimator, which passes the lowered +0.0001 bar on paper,
   and its GBDT gate was never run.
4. **Q34**: +0.0004 measured on the twin; expensive build.
5. **Q17**, then **Q24**: eval-volume calibration (also QUEUE_A A6).
6. **Q35**, **Q25**.
7. **Q30**, **Q36**, **Q37**.
8. Q22, Q27, Q7 (unchanged, low).

Top 3 for the gate executor: **Q32**, **Q33** (run together), **Q15**.

Closed by diagnostic in round 10:
- item appeal drift;
- item supply / saturation;
- item age;
- group × day drift as a predictor;
- has-click state;
- has-click by delay beyond `hrs_since_cut`;
- slate composition and has-click;
- skip fatigue (DTAG);
- repeat × exposure;
- group-conditional (per-agent) taste;
- per-cohort recalibration of the bag (PT §18).

---

### Discoverer round 11 (31 Oct 22:10): family audit (→ QUEUE_A B1, B2) and three more generator angles

Script `diag/r11_drift.py`, output `diag/r11_drift.out`. Ran through `r6_ramgate.sh`: 2.5 GB peak, 5 min. The residual
frames are r10_resid's: the global-AUC logistic over logit(tsfx24g), and the clogit within-event gate, both
cross-fitted 2-fold by user with a user bootstrap.

1. **Family audit.** The greedy now takes only exposure families plus Luka. Two pool lineages still lack exposure and
   have caches on disk: the warm GBDT bag and the warm BCE net. Both are in QUEUE_A as **B1** (central +0.00008) and
   **B2** (+0.00004). Everything else is covered by A2–A5, or it's a duplicate of the tsf lineage. The nets' epoch
   count is already at n* (flat over epochs 6–8), so the nets have no Q28-style loss.
2. **Slot position: already closed** (round 4: CTR, group share and repeat rate are flat across the 10 positions; the
   row order carries nothing).
3. **No-click propensity drift over days: closed (Q39).** Real matches twin v3's static c_u. Real L1 −0.00735 ±
   0.00019 vs twin −0.00724; L6 −0.00679 ± 0.00046 vs −0.00743. Over the bag, recent-window has-click rates (24 h,
   72 h), the last event's has-click and a day trend are each within ±0.00001 global; together −0.00001.
4. **Eval delay × exposure: closed (Q40).** Every Q11 base exposure column × log1p(hrs_since_cut) is ≤ +0.00010
   within, CI spanning 0, and ±0.00001 global. All 9 together: within +0.00022 [−0.00001, +0.00050], global −0.00001.
   The bag's exposure response doesn't decay with delay. The click reaction after the cutoff is invisible from inside
   the slate, or the bag already reads it through the own-slate term in e_u.
5. **Still untested: per-user heterogeneity in the exposure slope** (Q38). Every model, and the twin, uses one global
   exposure coefficient a. Q7/Q26 tested per-user taste β_u (dead), never a_u. That is the open angle.

## Q38 [DEAD at step 0, 31 Oct, discoverer round 11: split-half slope corr real − twin +0.025 (ex_cos, SE 0.023) and −0.015 (ex1_17), pass needs ≥ +0.10; no gate written; see RESULTS.md] Per-user exposure slope a_u: do some users follow the sampler more than others?

**Mechanism.** In twin v3 the choice is z = β·U·V + a·log(π_u(g)/p(g)) + b·e_u·(f_i − m_g) + γ·rep, with one a and
one b for everybody. If real users differ in how much they follow the exposure channel (agents that push vs users
who pick by taste), the bag's single learned response under-weights it for some users and over-weights it for
others. It's untested: Q7 and Q26 are about taste, and Q32/Q33 about the profile, not the slope.

**Step 0, the generator test (light, < 1.5 GB, about 10 min).** For users with ≥ 8 clicked pre-C4 events, fit a
per-user clogit slope on the exposure score `ex_cos` (and `ex1_17`) over the bag-free model z = θ_u·x, separately on
pre-C4 days 0–1 and days 2–3. Compute the split-half correlation of θ_u. Run the same code on twin v3 (`twin.npz`
C/y, exposure columns from the same `r5b_expo.exposure_feats`), where the true a is constant: that correlation is the
noise null. **Pass:** real split-half corr minus twin ≥ +0.10, with a 2-SE bootstrap margin over users.
**Step 1, the gate** (only if step 0 passes): column x = â_u × (ex_cos − slate mean), where â_u is the shrunk pre-C4
slope (empirical-Bayes toward the global mean, prior strength from the step-0 split-half variance). Add a second
column for ex1_17. Clogit + global gate over tsfx24g, as in `r11_drift.py` part C. **Pass:** residual ≥ +0.0001
global with CI > 0, or ≥ +0.0003 within with CI > 0.
**Heavy build if it passes.** Add â_u (two columns plus the products) to the `r6_q28_family.py` feature step, computed
per training cutoff from events before that cutoff only. Rebuild tsfx24g as `tsfx24ag` (no cache rebuild: the columns
are computed in the family script like Q23's). Val gate 3.5 GB, final 4.5 GB, about 1 h. Then add the same columns to
the exposure branch input of `r6_slatenet_expo.py` (EXPO files via `r6_expo_dump.py`) for mnlx_warm_k14.
**Expected.** The twin can't bound it, because the twin has no a_u. If the split-half excess is about 0.2 (the scale
of taste β_u reliability in round 6), simulated gains for a similar slope heterogeneity are +0.0002 to +0.0006 global.
P(pass step 0) about 0.3.
**Leak.** â_u uses pre-cutoff events and their labels only, plus the scored slate for the slate-mean centring. Val
labels are only the outcome, cross-fitted by user.

## Q39 [DEAD by diagnostic, discoverer round 11: real = twin at every day lag; drift columns ±0.00001 over the bag] Per-user no-click propensity drift over days
See the round-11 section, item 3 (`diag/r11_drift.out` parts A, B).

## Q40 [DEAD by diagnostic, discoverer round 11: exposure × log delay ≤ +0.00001 global, within CI spans 0] Eval delay × exposure interaction
See the round-11 section, item 4 (`diag/r11_drift.out` part C).

**Re-rank of the OPEN items, discoverer round 11.** Track A first: **B1** (warm GBDT + exposure + Q28, no rebuild,
central +0.00008), then **B2**. For the gate executor:
1. ~~Q38~~ (dead at step 0, see its header);
2. **Q15** (leak rule pending);
3. **Q9**, **Q25** (scripts ready);
4. **Q34**, **Q35**;
5. Q17/Q24, Q30, Q36, Q37, Q22, Q27, Q7.

Closed in round 11: no-click drift over days, delay × exposure, the nets' epoch count. Slot position was already
closed in round 4.

## Q41 [DEAD by diagnostic, discoverer round 12: every recalibration −0.00022 to −0.00208; see RESULTS.md round 12] Post-hoc cross-event recalibration of the blend (isotonic P(any) on S_e, event-level GBDT P(any), share temperature, row-level calibrator)

## Q42 [CLOSED, discoverer round 12: board SE of a step about 0.00012; r6_b at −1.2 SE, exposure at +0.8 SE; eval-mix-weighted val delta = plain] Why r6_b carried 0.48×
**Consequence for Track A:** judge additions by the 4-fold held-out value at 1:1, not at half. A +0.0002 file is worth
uploading only together with others; a single reading below +0.0003 says nothing.

## Q43 [DEAD by diagnostic, discoverer round 12: has-click flat in delay, P(any) calibrated, the within-AUC fall is light-user selection] Eval delay > 72 h (9.4% of eval) handling

## Q44 [DEAD by diagnostic, discoverer round 12: three trend columns, within AUC 0.500, residual −0.00002 [−0.00006, +0.00003]; eval-file territory for two of them] Time-varying item appeal visible in the target slates

## Q45 [DEAD at step 0, 1 Nov: 3 lineages (raw-sequence MNL net 0.585, kNN/co-occurrence GBDT 0.629, Mult-DAE 0.677) all far below 0.810; held-out team gain +0.00000, 0/4; see RESULTS] (was: discoverer round 12, the one arithmetic route left) Independent lineage at near-parity: the only blend move that could reach +0.0017
**Mechanism / evidence.** The pool is one lineage (global Spearman ≥ 0.98 for every pair: tsfx24g, mnlx k24, mnlx w14,
tsf_k24; RESULTS round 12). The calibrated blend-gain model (`r5l_aa_theory.py`, accuracy 0.95 on 14 pairs) gives, for
a partner at eval Spearman ≈ 0.966: about +0.0006 if it is 0.0018 below us standalone (AA), and about **+0.0020** if
it is at parity (AA table, row "parity"). Recalibration, has-click, delay and item trend are now closed (Q41–Q44),
and within-family residuals keep landing at ≤ +0.0001. So the remaining lever with the right size is a second model
that is about as good and about as different as AA.
**Build spec (one lineage, no shared features).**
- Neural slate-choice model on raw inputs only: user history items and times, the user's full pre-cutoff impression
  list (exposure, attention-pooled), and the 10 slate items.
- Learned item embeddings, trained from scratch with a different seed basis than ft/sph.
- 11-way MNL with an outside option. Targets: every event at cutoffs C1…C6, features as of each cutoff.
- Do not feed the GBDT cache columns or the ft/sph vectors.
- AA's design is the template: event-clock decays, co-click profiles. Q14's SGNS is a starting embedding but not the
  model.
**Gate.**
- Step 0 (cheap, about 1 h): VAL_DAY=4, one seed, standalone global ≥ 0.810 **and** within-event Spearman vs tsfx24g
  ≤ 0.95.
- Step 1: paired held-out team greedy (`r6_team_greedy.py NEW=`), ≥ +0.0004, 4/4 folds.
- The theory model predicts the step-1 value from the step-0 pair (standalone gap, within-class r). Run it first and
  drop the lineage if it predicts < +0.0004.
**Expected board.** +0.0004 to +0.002, depending on standalone strength. P(step 0 passes) is low, about 0.2: HistNet,
SASRec and SlateNet without features all fell short before. Stay light on the existing pool while Track A runs.
Train on GPU or CPU under `r6_ramgate.sh`, peak about 3 GB.
**Leak.** Pre-cutoff impressions and labels plus the scored slate only, as in `r5b_expo.py`.

## Gate executor hand-off (1 Nov ~03:00): Q25 / H4 / H5 queued in nohup drivers behind Track A

All three run in `logs_r6b/` drivers, chained Q25 → H4 → H5. Each Track B job waits for `run_b`, Track A's
reservation, and free RAM. Read the logs and log the verdicts in RESULTS.md when they finish.
- **Q25 (Fable H3), RUNNING:** `q25_driver1.sh` → `q25_net2_s0.log`, then `q25_greedy.log`
  (`VALONLY=1 NEW=mnlq25`). The crash was in the invocation only: `DATA_DIR=data/spec` has no meta.npz. Fixed to
  `DATA_DIR=data CACHE_PRE=spec/pt2tsn24_`, which is the night_driver3 form. The val file is copied to
  `data/pt2tsn24_mnlq25_tsf_k24_va_seed0.npy`; `pt2tsn24_Rva` equals `ovn_Rva` (checked). **Pass:** held-out
  ≥ +0.00005 with ≥ 3/4 folds positive → QUEUE_A `B4`. Final build: the same env with `final`, `DATA_DIR=data`, the
  K24 `final_meta` guard (`FINAL_K=24`), and `EXPO=data/r6b_q25_expo_`. That needs `r6b_q25_expo_final_{tr,ev}.npy`
  first (`r6b_q25_dump.py` final mode; check that it exists). Peak RAM about 6.5 GB, like the mnlx K24 final.
- **H4 (Fable H4), QUEUED:** `h4_driver1.sh` builds the VAL_DAY=2 K14 tsf cache in `data/vd2k14` (hardlinked
  inputs; single LightGBM; `HEADROOM=0.6`, peak 5.5; it waits until no python process holds ≥ 5 GB). Then
  `r6b_h4_delay.py` → `h4_delay.log`: delay-cohort α_c (reference 0–24 h) on z = probit(rank(LGB)),
  cluster-robust SE by event, plus the cross-fitted global ΔAUC. **Rule:** |α| > 3 SE for 72–96 / 96–120 →
  QUEUE_A `B5`. Apply it as z_ev += α_c/θ1 to eval rows by `hrs_since_cut` cohort, with z = probit(rank(blend)).
  **Caveat:** VAL_DAY=2 trains only on delays < 24 h, so it extrapolates more than final does (trained to 144 h). A
  non-zero α here is an upper bound on the eval risk, not a calibrated correction. Cross-check the 48–72 h cohort on
  VAL_DAY=4 before applying anything.
- **H5 (Fable H5), QUEUED:** `h5_driver1.sh` runs `r6b_h5_iscale.py` (sphere_fit copy with a per-item log scale,
  penalty iscale·Σls²/n) at VAL_DAY=4 K14, prod recipe, iscale 0 (control) / 3 / 10 / 30 / 1 → `h5_i*.log`. The
  "H5 iscale" line has within with and without scales. **Pass:** within − control ≥ +0.0010 → a K14/K24 sphfit
  rebuild spec (then pipeline SPHFIT_TAG). It writes only `data/h5/`.

## Q46 [CLOSED by diagnostic, discoverer round 13: probit-z blend +0.00001 (4/4), 144 Caruana steps +0.00000; see RESULTS round 13] Blend-space change of the kw pool (no new family)
Probit-of-rank averaging instead of rank averaging, and finer Caruana weights (`docs/R5_LOOP/diag/r13_blend.py`,
paired held-out folds as `r6_team_greedy.py`). Probit-z is a free +0.00001 rider for the next combined greedy.
Nothing more.

**Discoverer round 13: no new idea ≥ +0.0005 survived a cheap check.** The largest gap left in the pool is
Luka's lineage without exposure (QUEUE_A **B6**, proxy +0.00015 → about +0.0002 to +0.0003 real). Every other
exposure gap proxies at ≤ +0.00003 (B7 and the dead rows in the QUEUE_A round-13 table). Among the open items, only
H1 (running) still has a ≥ +0.0005 case.

**Re-rank, round 13.** Track A: **B6** (Luka sf K24 with exposure; code port + driver spec ready), then B7. Gate
executor: H1 gates first, then H5/Q36/Q34 as running. Q35, Q37, Q22, Q27 and Q7 stay low.

## Gate executor (1 Nov ~10:25): H5 / Q36 / Q34 all DEAD at the residual gate (probit-rank base)
- H5 per-item scales (λ 30): light −0.00003 to +0.00000, GBDT −0.00008 / −0.00001. No B6 spec written.
- Q36: twin warm1_sph −0.0004 global; real w1 + outside option +0.00003 [−0.00006, +0.00011] (+0.00001 net of the matched control).
- Q34 (cheap, existing K14 seeds): +0.00004 [−0.00004, +0.00012] (+0.00002 net). The overnight heavy build is not justified.
Scripts: `r6b_h5_gate.py`, `r6b_q3436_sph.py`, `r6b_q3436_gate.py`; drivers `logs_r6b/{h5g,q36,q3436}_driver1.sh`.

## Q47 [CLOSED by pricing, discoverer round 15: AA ≤ +0.0001, ATU ≤ +0.0001; see RESULTS round 15] Third public lineage (AA V31 rebuild, or the ATU repo) into the r6_rg pool
- **Mechanism.** Same as H1: a lineage on different estimators decorrelates the blend.
- **Evidence.** Binormal blend-gain model (`diag/r15_binorm.py`) calibrated on the H1 step: predicted +0.00147, actual
  +0.00137 (ratio 0.93). Val within-class r ≈ 1 − 1.23·(1 − eval Spearman) (rglgb: eval 0.9574 → val 0.9477).
  - AA V31 eval vs r6_rg: global 0.9717 / within 0.938 → val r ≈ 0.965, at 0.8089 → **+0.0000 to +0.0001**.
  - ATU (`jancastachova/techarena2026-atu`, public 0.82575, pushed 1 Nov; history-only MF + audience/cosine views +
    LGB/XGB/choice MLP; supports cutoff 4): eval vs r6_rg 0.9802 / within 0.950 → val r ≈ 0.976 → **≈ +0.0000**.
    Its residual over r6_rg correlates 0.07 with rglgb's and 0.35 with AA's.
  - `Engr-Riaz-Ahmad-Butt/techarena-ctr-prediction`: official 0.8166. Too weak.
- **Frontier (the bar for any new lineage).** Gain ≥ +0.0005 over r6_rg needs standalone 0.8115 at val r ≤ 0.955, 0.810 at
  r ≤ 0.95, 0.809 at r ≤ 0.945 (eval Spearman vs `r6_rg_ev` ≤ about 0.963 / 0.959 / 0.955). Screen every candidate's eval
  file against `data/r6_rg_ev.npy` before building its val side.
- **Gate / build.** None. Reopen only if a public file shows eval Spearman ≤ 0.963 vs r6_rg at board ≥ 0.826.

## Q48 [DEAD by diagnostic, discoverer round 15: best segment −0.00006 to +0.00001; logistic stack −0.00024] Per-segment blend weight between kl24 pool and rglgb
- Held-out 4-fold (2 reps × event halves, `diag/r15_segblend.py`): global rank-blend w 0.30–0.35 → 0.81741. Per-segment w by
  h_len +(−0.00002), u_imp −0.00001, delay −0.00006, h_span +0.00001, sph_kappa −0.00006; 2-column logistic on probit ranks
  +0.00001; logistic with segment × rglgb interactions −0.00024. One global weight is right.

## Q49 [OPEN] Factor-diverse sibling of rglgb: the same LightGBM on BPMF (or reseeded / rank-16 WALS) factors
- **Mechanism.** The H1 diversity comes from the factor stage (WALS vs our sphere/vMF), not from the learner: our GBDT vs
  MNL nets sit at within ≥ 0.977, rglgb at 0.906. Part of that gap is factor-estimation noise. A sibling whose factors are
  estimated differently but as strongly (Russ-YANG `bpmf.py` at τ 0.01: 0.8091 vs WALS 0.8079 on their 01-26) errs
  partly independently of both rglgb and us.
- **Expected gain.** If the sibling is 0.811 standalone and val r ≤ 0.95 vs r6_rg (needs its corr with rglgb ≤ ~0.97),
  +0.0003 to +0.0006 (binormal table). P ≈ 0.25. If BPMF just tracks WALS (r ≥ 0.98 with rglgb), +0.0001.
- **Gate (cheap first).** Fit BPMF at the VAL cutoff (1737676800) only, score the raw factor dot on val rows; within-event
  Spearman vs the WALS dot from `data/rg/repo/data/feat/din_wals_1737676800.npz`. Pass: ≤ 0.95. Then one LightGBM bag
  (`train_lgb.py` with the BPMF factors substituted), `r6_team_greedy.py VALONLY=1 NEW=rgbp` over the r6_rg pool; pass
  ≥ +0.0005 held-out, 4/4.
- **Build.** Same 3 frame days as `rg_driver3.sh`; final at 27 Jan. RAM about as the rg build (executor lane, through
  `r6_ramgate.sh`). Running Russ-YANG's `bpmf.py` is our own rebuild of public code, as H1 was.

## Q50 [OPEN, low] LightGCN-style propagation of the WALS factors over the user–item click/skip graph as an rglgb column set
- **Mechanism.** Starts from strong estimates (WALS), adds 1–2 hops of neighbour smoothing (item ← its clickers' users ←
  their items), which changes the errors on thin items (≈16 clicks each) without retraining from scratch (the failure
  mode of Q45's three lineages).
- **Gate.** Residual over probit(rank(`r6_rg_va`)) with the propagated user·item score (α 0.5 self + 0.5 hop), cross-fitted
  logistic; pass ≥ +0.0003. Under 1.5 GB if done on the val cutoff only.
- **Expected gain.** +0.0001 to +0.0003 as a column; a full sibling only if it passes. P ≈ 0.15.
