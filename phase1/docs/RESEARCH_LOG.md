# TechArena 2026 — Research Log & Findings

Living record of what we've tried, what works, and what's been ruled out. Updated as work proceeds.
Phase 1 = click prediction (global ROC AUC). Best submission: **v68_nn25 = 0.825154** (public LB, 25 Oct: 20th of 48;
top 10 starts at 0.827249, #1 is 0.832734). The board has moved well past the 0.824–0.827 pack this log was written
against, so treat the "information wall" verdicts below (§9) as conclusions for our model class, not for the data;
issues #4, #5 and #23 test the assumptions behind them (#3, slates as evidence, and #7, residual slices, found nothing).

---

## 1. The data-generating model (reverse-engineered)

The data is **synthetic** (confirmed by FAQ). No open-source simulator matches it; it is a custom
latent-factor **multinomial-logit choice model**:

- **User and item taste vectors are unit vectors, uniform on an 8-dimensional sphere.** (Ranking peaks
  sharply at d=8; principal-component excess kurtosis ≈ −0.55 = −6/(d+2) for a uniform sphere. No item bias.)
- **Click of candidate j in an event:** `P(j) ∝ exp(β·uᵀv_j + γ·repeat_j)`, with a **no-click outside option**
  `P(none) ∝ exp(c_u)`. Fitted: β≈4.7, γ(repeat)≈0.3, per-user no-click utility c_u ~ N(2.8, 0.6²).
- **Repeat bonus is real** (not just taste): at matched leave-one-out taste, a previously-clicked candidate
  is clicked ~1.5–1.8× more. CTR rises with prior-click count (1×:0.27, 2×:0.42, 3+×:0.57).
- **User taste does not drift.** Uniform weighting of history beats any recency weighting; recency *hurts*.
- **No sequence structure.** Order of clicks carries no signal (see SASRec/RNN below).
- **Slates are 100% unique**, weakly related to user taste, 2-week warm-up before training.
- `twin.py` re-simulates the whole dataset from this model — used to measure estimation error vs ground truth.

## 2. What works (the winning pipeline)

Run: `PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 BAG=1 MF=1 FT=1 EV=1 python pipeline.py final`

| Component | Why it helps | LB impact |
|---|---|---|
| 8-dim **sphere** taste projection | matches the generator geometry (the single biggest insight) | 0.798→0.8205 (v10) |
| **Fine-tuned** item vectors (within-slate softmax) | better than SVD alone | +big (v4) |
| **Skip-aware (Rocchio)** user taste | shown-but-skipped items carry negative taste info | 0.816 (v5) |
| **Bayesian vMF posterior** taste + item-uncertainty shrinkage | beats point estimates, esp. rare items | 0.823 (v14) |
| **Probability-weighted skips** (exact MNL gradient) | proper likelihood update | 0.8236 (v16) |
| **Per-user no-click utility** (UCU, MAP under slate likelihood) | sharper has-click prediction | small |
| **LightGBM** over all taste/popularity/repeat features + within-event ranks | the workhorse | — |
| **SlateNet** (feature transformer) blended, weight rising with lag | small diversity gain, esp. late events | +0.0003 (v17) |
| **Bagging** diverse GBDT configs + seeds | variance reduction | +~0.0001 |

Key number: structural model alone ≈ 0.827 within-event; LightGBM stack ≈ 0.832 (day-6 val) / 0.810 (eval-like).

## 3. What does NOT help (ruled out, with paired CIs)

- **Sequence models — SASRec: 0.53 (random); RNN/GRU same family; first-order Markov already a weak feature.**
  The click is the taste-best of a *fixed slate*, not a sequence continuation. (Confirms order carries no signal.)
- **Item2Vec / PPMI item vectors:** 0.63 within-event vs our 0.81; blend hurts.
- **End-to-end joint MLE** of the generator: 0.821, below our staged estimate.
- **HistNet** (candidate↔history attention): ties, no blend gain.
- **XGBoost / CatBoost-style diversity:** XGBoost ≈ LightGBM, negligible blend gain.
- **Exposure/propensity debiasing (ExpoMF, IPS):** conditional logit on the shown slate is already unbiased.
- **Repeat-form variants** (count vs indicator vs decay): all tie.
- **Explaining-away** (discount clicked items by predicted prob): no gain.
- **Item time-dynamics, session dynamics, event-level (6h-cutoff) training, graph smoothing,
  per-user MAP taste, pseudo-labeling, blend-weight optimisation, data-tag features, calendar features.**
- **Misspecification scan** over many unseen quantities: found no unmodeled signal.
- **Slates as label-free taste evidence (issue #3, REFRAME A2/A7): RULED OUT, do not retry.** Co-shown items are no closer
  in sphere-8 than random pairs; a user's shown pool is not centred on their taste (its apparent alignment is the user's own
  clicks); pool/slate centroid as a taste observation hurts at every weight; eval slates add nothing. Co-show item vectors
  gave at most +0.0005 global in the GBDT (single seed, unconfirmed). Full numbers: `docs/SLATE_EVIDENCE.md`.

## 4. Validation methodology

- **Day-6 split:** train on cutoffs day1–5, validate on each user's first event on day 6. Fast; runs ~0.006 above LB.
- **Eval-like split (`VAL_DAY=4`):** cutoff day 4, validate on first events over days 4–7. Reproduces the
  real LB gaps (e.g. v16−v14 = +0.0006 both). **This is the leaderboard-faithful proxy — tune on it.**
- Judge every change by a **paired bootstrap** on the same rows (differences are ±0.0003-noisy).
- **Do not over-tune the public LB** (FAQ: final ranking is the held-back full eval set).

## 5. Why others are ahead (honest analysis)

~0.0025 gap to #1 (public 30%). Best estimate: ~half is public-set noise + max-of-many-submissions luck;
~half is execution-quality edges (cleaner factorisation, sharper has-click, more ensembling); small chance of
one modest unfound mechanism (~0.001–0.002). The big insight (sphere) we have — the pack all share it.

## 6. Phase 2 (the real decider)

Webinar (slides 5, 6 and 8 in `docs/webinar/`, detail in `docs/PHASE2_PREP.md` §0): Phase 2 is a **simulated marketplace, agents competing for user choice over 4 rounds**, models updated
between rounds. Our reverse-engineered generator (`twin.py`, the choice model) is a ready offline simulator to
train/test a competing agent — a genuine head start.

## 7. Research reports (full detail in `/reports`)

1. Spherical taste click model research — simulators, sphere estimators, cold start, slate models
2. Exposure bias and click propensity — debiasing, per-user propensity, competition tricks
3. Latest uncertainty and choice research — Bayesian recsys, neural choice models, 2024–26 CTR architectures
4. Repeat consumption and vMF inference — repeat models, joint Bayesian inference
5. Closing the leaderboard gap — top-pack edges, transductive/pseudo-labeling methods

## 8. Open questions / next

- Overfitting vs eval diversity: is heavier regularisation / dropping memorising count features worth a little? (testing)
- Rao-Blackwell posterior sampling for sharper probabilities (theory says small, untested).
- Phase 2 agent design on the offline simulator.

## 9. External AI consultation round (Gemini, ChatGPT, Perplexity, Claude; 2 rounds each)

All ideas tested rigorously on the eval-like split with paired bootstrap. **None improved the stack.**

| Idea (source) | Result |
|---|---|
| Per-user choice temperature β_u (Perplexity R1) | Split-half signal **REAL** (+0.10 vs +0.007 null), but **+0.00002 in LightGBM** — GBDT already captures it |
| Full-slate joint posterior scoring / MC-u marginalization (Gemini+ChatGPT+Perplexity R1) | **+0.00127 on the structural score** (confirmed, CI positive), but **+0.00002 carry-over into LightGBM** |
| Per-user c_u posterior (ChatGPT R1) | Implemented (UCU); ~0 beyond existing |
| Warm-up no-click Poisson evidence for c_u (Gemini/Claude R1) | Not fully built; c_u family already ~0, deprioritised |
| Slate-as-observation of taste (Perplexity R2 + Gemini R2, 2-model) | Slate **weakly user-conditioned** (align 0.075 vs 0 null, membership AUC 0.516, α=0.185) but **below both models' actionability thresholds** (0.15 / 0.52) |
| Elliptical taste metric (Perplexity R2) | Ω ≈ identity → **8-D sphere is correctly isotropic**, no geometric gain (clean confirmation) |
| Cross-event pairwise-AUC residual head (ChatGPT R2) | **−0.00088 (worse)** — confirms BCE ≥ ranking loss here (Trivago precedent) |

**Conclusion:** Two independent confirmations that *real latent structure* (β_u heterogeneity; shared-u convexity) exists but **does not convert to metric gain through our GBDT stack** — the trees have already extracted the available has-click / cross-event information. We are at the information wall for this model class. The remaining public-LB gap to the leaders is best explained by public-set noise + max-of-many-submissions + small execution edges, not a missing mechanism (8 model-consultations found none that survives validation).

### Fable R2 (the 8th consultation) — most productive, still +0.0000

- **Slate-as-observation DEFINITIVELY DEAD:** G1 non-repeat slate-taste correlation = -0.0001 (= null). Earlier 0.075 was entirely injected repeat items.
- **Real mis-specification found (first concrete bug):** repeat candidates' taste inflated +0.072 (u fit on the item's own clicks); fitting repeat-bonus gamma with full taste = 0.018, with leave-one-out taste = 0.545 (Fable predicted 0.5-1.0). Repeats ~20% of positives.
- **LOO-taste fix carry-over: +0.00005 (neutral).** The GBDT's explicit repeat features already corrected the structural mis-attribution.

### Round 3 (factorization-only) — the NON-CIRCULAR gate, 2026-10-22 overnight

Four models (Gemini, Perplexity, ChatGPT, Fable) converged on ONE factorization lever worth testing and all
asked for the same non-circular reliability gate first. We ran the gate AND the lever. **Result: factorization
is exhausted — now proven, not assumed.**

- **Split-half item-vector reliability** (`splithalf.py`): split users in half, estimate V from each half with
  our exact deployed estimator, Procrustes-align. Real-data item c_AB = 0.537 (support>=1) -> 0.632 (>=50).
  Twin c_AB = 0.602 -> 0.671, and the twin ORACLE gives true cos-to-truth ~0.775-0.789. So (a) the earlier
  circular "cos 0.91" was wrong — true item cos-to-truth is only ~0.78; (b) real data is LESS reproducible
  than the twin (0.537 < 0.602) — vectors are noisier than assumed, our twin is slightly optimistic.
- **Could that lower reproducibility be recoverable? No.** Every refit made AUC worse, including on the twin
  where the 11-way MNL is the exact generator:
  - ChatGPT anchored within-click refinement (`refine.py`): within 0.812 -> 0.76, beta exploded to ~25. NEG.
  - Marginal 11-way MLE, integrate-out-u, warm (Gemini+Fable, `mcem.py`): drifts to 0.764, beta inflates to
    6.6; NLL falls while AUC falls. NEG. From scratch: converges ~0.76, below deployed. NEG.
  - **Clincher — marginal MLE on the TWIN: cos-to-truth 0.764, LOWER than our staged pipeline reaches on HALF
    the data (0.775-0.789).** The theoretically-correct estimator loses to our staged SVD->fine-tune->project,
    because at ~28 obs/item gradient-fitting the exact likelihood overfits (beta inflation) while the staged
    pipeline's truncated-SVD + conditional-FT + hard-8D-projection regularizes far better.
- temp_grid tau flat 0.7-2.0 (0.8240-0.8242, dead); top-8 re-confirmed optimal; skip-weight best +0.0003 (noise).

**Round-3 conclusion:** Fable's predicted +0.001-0.002 from a better factorization does NOT materialize; the
lever is negative in practice. The staged estimator is at the practical information limit for this data. Also
audited the 0.832 val / 0.824 LB / 0.810 eval-like gap: NOT a leak (cutoff discipline verified clean in
softmax_ft.py:62, pipeline.py:164/223/134; `final` refits on all 7 days) — it is target-window
representativeness (day-6's 1-day window over-selects active users; eval-like under-trains on 4 days).

### FINAL VERDICT (8 consultations, ~12 distinct new ideas, all tested on eval-like with paired bootstrap)

Every idea converts to +0.0000 (or negative) through the LightGBM stack, including two that identified REAL latent structure (beta_u heterogeneity, shared-u convexity) and one that found a REAL bug (gamma attenuation). The GBDT (~135 features) has already extracted the metric-relevant signal from all of them. **We are at the information wall for this model class.** The public-LB gap to leaders (~0.003) is public-set noise (Hanley-McNeil single-model SE ~0.0026) + max-of-many-submissions + small ensembling/execution edges — not a findable mechanism. Highest-EV actions: (1) lock the best ROBUST model for the private 70% (do NOT over-tune the public 30%); (2) variance-reduction ensemble (more seeds) = the only reliable small gain; (3) Phase 2, where the reverse-engineered simulator is a real edge.

## 10. Blend-portfolio phase (2026-10-23/25) — climbing for top-10

Goal clarified: advancement = TOP-10 public board. We were 12th at 0.825087; needed only +0.0003-0.0005.
Diverse-model rank-blending works on the real LB (variance reduction across equal-strength models):
v22 0.824058 (1) -> v26 0.824433 (2) -> v34 0.824612 (4) -> v39 0.825087 (7, K12-24 + SVD-norm variant)
-> v68_nn25 0.825154 (v39 + 0.25x SlateNet NN) = BEST.
Rules learned: (a) blend ONLY equal-strength models — weaker ones dilute (XGBoost 0.9896-corr, K10/K28 extreme,
SVD-norm-strong, DeepFM all HURT despite diversity); (b) near-duplicates (DECAY, deep-FT, 4-config-bag; corr
0.99+) add ~nothing; (c) the NN helps only at low weight (0.25 optimal, >0.3 decays).
DeepFM/DCN (deepfm.py): the standard CTR base model we lacked. Warm-started embeddings + history-mean user
vector + cross-net + dropout -> still OVERFITS at epoch 1 (taste-only 0.794 < GBDT 0.795) on this sparse data;
most diverse component built (0.968 vs v39) but too weak, triple blends (v80/v81) < v68_nn25. Deep models do
not beat structural+GBDT here (generator is linear). HPO (hpo.py) found a GBDT config +0.00067 on the
eval-faithful (taste-only) metric — a real down-payment to fold in. Remaining legitimate levers: HPO rebuild,
feature-engineering expansion, proper stacking (the cumulative DS craft that separates 0.825 from 0.828).

## 11. Review corrections (27 Oct 2026)

A code review of the §9–§10 scripts and the slate study re-checked the headline numbers. Each item below was verified by
re-reading the code and, where possible, by a known-truth simulation or a run on `make_synth.py` data. The original
text above is left as written; read it with these corrections.

| Claim | Correction | Status |
|---|---|---|
| MC-u marginalisation: **+0.00127 structural** (§9) | `mc_iv.py`'s baseline was plug-in u = mu, not the per-candidate vMF marginal the pipeline ships (`postF`/`postU`). On synthetic data the per-candidate marginal is +0.0023 over plug-in, and Monte-Carlo sampling is −0.003 *below* it. The ≈0 carry-over into LightGBM is what that predicts; "shared-u convexity is real structure" is not established. | `mc_iv.py` now prints the per-candidate arm and compares against it: re-run on real data |
| γ = 0.018 full-taste vs **0.545 LOO**: "real mis-specification" (§9, Fable R2) | The LOO estimate is biased upward (errors-in-variables: repeat items were chosen for high true taste, LOO taste is a noisy estimate of it). Simulated with `fable_test.py`'s procedure: true γ = 0 gives LOO 0.38–0.41; true γ = 0.3 gives full 0.09 / LOO 0.59. The true γ lies between the two estimates; the §1 "repeat bonus 1.5–1.8×" rests on the same LOO matching. `loo_plus_gamma` hard-codes 0.545 (a GBDT input only). | Open: estimate γ where it is known (twin) |
| "True item cos-to-truth is only **~0.78**" (§9, Round 3) | 0.775–0.789 is the twin oracle for vectors fitted on **half** the users. c_AB ≈ cos_A · cos_B (0.775 × 0.772 = 0.598 vs 0.602 measured), which extrapolates to ≈ 0.86–0.87 for full-data vectors on the twin (≈ 0.84 real), in line with the "deployed cos ~0.84" in `iterate.py`. `splithalf.py`'s SVD weights and "support" also count duplicated history entries (≈ 6M click rows per half vs 1.0M unique clicks), so "support ≥ 50" is ≈ 4 clicks. The ordering marginal MLE < staged pipeline still holds. | Corrected reading |
| HPO: **+0.00067** "a real down-payment" (§10) | The best of 60 configs scored on the same validation rows it is reported on: with a paired-difference SD of ~0.0002–0.0003, the expected maximum of 60 null draws is +0.0005–0.0007. The baseline is also pinned at 400 rounds while candidates get up to 2000. | `hpo.py` now selects on half the events and reports the held-out gain: re-run before folding the config in |
| DeepFM "overfits at epoch 1" (§10) | In val mode `deepfm.py` warm-started its item embeddings from the latest `ft_c*` file, i.e. vectors fine-tuned on every clicked event before day 7, including the day 4–7 validation targets. Val AUCs were inflated and the epoch-1 peak is confounded. The "too weak to blend" verdict was decided on the leaderboard (final mode is clean) and stands. | Fixed: val mode loads its own cutoff's vectors |
| Anchored refinement **NEG** (§9, `refine.py`) | The anchor weights use duplicated history counts (≈ 10× the true clicks), and the logged grid rises monotonically (within 0.7595 → 0.7721 for λ 0.3 → 10, β still 22.9 at λ = 10): the optimum was never bracketed. | Inconclusive rather than negative |
| Slates "not centred on taste", "alignment comes only from the user's own clicks" (§3, `docs/SLATE_EVIDENCE.md` check 2a) | Compared with slates that ignore taste (`make_synth.py`, popularity-sampled), the same script gives own − random +0.004 (real +0.073), own slate vs taste +0.002 (real +0.046), and pool-without-clicks −0.081 (real −0.051). Real slates *are* user-dependent beyond the selection effect, most likely through re-shown items (consistent with Fable R2's "0.075 was injected repeat items"). The same-user slate dot (+0.0009 vs +0.0001) was judged against the ±0.035 spread of one pair; its standard error is ≈ 0.00008. | Verdict stands (nothing usable on top of the GBDT); the stated reason does not |

Smaller fixes in the same review: `build_click_log` floored timestamps relative to the first click rather than to absolute
minutes, which could move a click a few seconds after a cutoff to before it (no effect on whole-minute data); MCIV drew
off-sphere samples for users with no taste evidence. Both are fixed; features are unchanged except `mc_*` for those users.
