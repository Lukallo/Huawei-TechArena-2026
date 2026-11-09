# PANEL (magpie, 2 Nov 2026 ~19:30): what would other disciplines do on day 1, and have we done it?

Board: `box2_r7joint_a2.csv` 0.832010 (team best), 15th 0.832491 (gap +0.00048 = ~4 public SEs), Latent Space 0.834673.
Read-only (INSTRUCTIONS, README, BIGSTEP rounds 1-3, RESULTS, SCOUT, SCOUT_TEAMS; on claude-dev box/RESULTS, box/QUEUE,
research_notes/2026-11-02_*; Adarsh's R5 RESULTS Q-list; RESEARCH_LOG §3; ROUND5B T1-T28; Fable R1/R3/R4). No compute.

Luka's question: "What would the other competitors know, and find obvious, that we don't?" Answered by discipline:
for each, the 3-5 moves a practitioner makes BY DEFAULT on this data, then the status against our record.
Status words: **DONE** (in production or measured positive and kept), **DEAD** (measured, with the number), **NOT TRIED**.
Pointers: R5 = Adarsh's `docs/R5_LOOP/RESULTS.md`, 5B = `docs/RESEARCH_ROUND5B.md` (T1-T28), RL = `docs/RESEARCH_LOG.md`,
F3/F4 = `research_notes/2026-11-02_fable_round{3,4}.md`, BOX = `box/RESULTS.md`, b3 = `research_notes/2026-11-02_box3_resmine.md`,
b4 = `research_notes/2026-11-02_box4_{bombhunt1,mixexpo}.md`, BS = `docs/LOOP_magpie/BIGSTEP.md`, Q = `docs/LOOP_magpie/QUEUE.md`.

**Verdict first.** Every discipline's day-1 playbook lands on something we have measured. The four items where a
specialist would still push (consideration/attention weighting of skips, the full structural likelihood with the
exposure term, heterogeneous attention slopes, selection on the eval item mix) are exactly B8-B11, already in Q. The
panel adds three NOT TRIED moves (B12-B14 below); honest expectation for all three together is +0.0001..+0.0004, none
at +0.003. The one thing competitors visibly do that we do not (board forensics, box/QUEUE J18): ship ONE calibrated
model (log loss 0.187) instead of a rank blend (0.865). That is AUC-neutral by itself (calibrated-logit blending
-0.00010, J18 single all-blocks model 0.81678 < pool 0.81747) and says the leaders' single model is ~+0.004 val
stronger than ours, not that they blend better.

---

## 1. Ad-tech / industrial CTR engineering

| default move | technique | status |
|---|---|---|
| Smoothed CTR target encodings at as-of time: user, item, user x item-cluster, item x user-cluster | Bayesian-smoothed CTR, pseudo-count | **DONE**: starter log-odds CTR (pseudo-count 50), RATES/OE/UCU per-user rates, `i_ctr`/`itb_ctr`; user x exposure-group click share = G5/G6 (J20 KEPT-replacing +0.00012; b3 batches 7-12); item x user-segment CTR = G7 **DEAD** (+0.00004, b3 b10); per-user CTR per taste/exposure code **DEAD** (0 over G6, b3 b11) |
| Count features at every granularity and window (1h/6h/24h/7d) | leak-free rolling counts | **DONE/DEAD**: `u_imp`, `u_clk`, `i_imp`, `i_clk`, `ui_imp`, `h_n_1d`, `tr_sum5` in production; 36 raw count columns as a residual over the kept blend **-0.00011..-0.00026** (b3 b1); windowed item CTR at +-3/12/24 h = own repeat clicks, other users noise (b3 b4); hour-decay **DEAD** at every lag (R5 Q8) |
| Time-since features | recency gaps | **DONE**: `hrs_since_cut`, `h_since_last_h`, `u_since_last_imp_h`, `in_hist_age_h`, skips-since-last-click (R4 §H2) |
| Hashed crosses into FM / FFM / DeepFM / DCN | field-aware FM, feature hashing | **DEAD** for DeepFM/DCN (RL §10: overfits epoch 1, 0.794 < GBDT; blend hurts); dnet raw IDs 0.540 (BOX D); **NOT TRIED**: FFM / GBDT-leaf-index + LR. Low: a learned stacker over the same frame adds <= +0.00005 (L24), another learner on the frame rho 0.978 (J19) |
| Frequency capping / fatigue: shows of this item to this user, impressions since last click | fatigue counters | **DONE**: `ui_imp`, re-show CTR by gap (F3 1e, < +0.0001 global), skips since last click (R4) |
| GBDT with logloss, early stopping on a time split, seed bag, HPO | standard | **DONE** (hpo.py, BAG, Q28 rounds x1.42 for final volume); learner swaps (CatBoost, linear_tree, XGB) **DEAD** (J19, rho 0.953-0.954) |
| One calibrated single model instead of a rank blend | logit averaging | **DEAD** for AUC: calibrated-logit blend -0.00010 (J18 note); J18 all-blocks single model 0.81678 PASS +0.00010 as an addition, not a replacement |

## 2. Discrete-choice econometrics / marketing science

| default move | technique | status |
|---|---|---|
| Conditional logit on the shown slate with an outside option | MNL + no-click utility | **DONE**: exact 11-way MNL (PSKIP exact gradient, UCU per-user c_u, A2 joint MAP KEPT +0.00023 board) |
| Test IIA; try nested logit (nest = click vs no-click; nest = item group) | Hausman-McFadden, NL | **DEAD**: competitor coefficient -0.175 real vs -0.144 twin, residual z 2.2 (5B T1, R5 Q25); similarity crowding LR 17.8 = +0.0002 within (b4 b2); nested no-click H8 closed |
| Mixed logit / latent class: heterogeneous taste and scale | random coefficients, beta_u, LC | **DONE/DEAD**: free user vectors ARE the random coefficients; users uniform on S^7, no classes (5B T10; prototypes -0.0023, b3 b6 #2); per-user scale beta_u real split-half but **+0.00002** as a feature (RL §9) |
| State dependence: inertia / variety seeking / repeat | lagged-choice terms | **DONE**: repeat bonus gamma ~0.5 (LOO), `in_hist_*`; repeat-form variants tie (RL §3); static replay CTR 0.29 at every gap (F3 1e); re-clicks beyond the 20-window 0.03 % (b4 b2) |
| Endogenous choice set / sampling of alternatives: add log P(i in slate | u) as a control term | McFadden 1978 correction, control function | **DONE**: `ex_cos` is exactly that term (F4 1b); bilinear metric e_u'Af_i +0.0051 standalone but **<= +0.00007** over the bag (R5 Q16/Q23) |
| Consideration set / two-stage attention (Manski; Goeree 2008): only typical items are examined | consideration-set logit | **DONE by implication**: typicality enters utility as a hinge and is **share-only** (not has-click: 5B T20, R5 Q11), so unconsidered items do not leave the denominator; smooth logistic link, no threshold (b3 b7 C). The information-weight version of skips is **B8 (CODED, Q)**; per-user attention slope **B11 (OPEN, Q)** |
| Full structural MLE of the DGP (U, V, beta, c_u, gamma, exposure) | joint MAP | **DEAD** as end-to-end MLE (0.821, RL §3; MCEM 5B T5); A2 (taste + c, no exposure) KEPT; the correctly specified joint = **B9 (OPEN, Q, needs Nihal's OK)** |
| Item fixed effects / market-share inversion | b_i, Berry | **DEAD**: b_i is poison at 11 clicks/item (F4 1a); per-item scale/appeal r <= 0.02 count-controlled (b3 b5, R5 H5) |

## 3. Learning-to-rank / information retrieval

| default move | technique | status |
|---|---|---|
| Listwise loss with the event as the query | softmax CE, LambdaMART, xendcg | **DEAD**: xendcg -0.00093, lambdarank +0.00004 vs binary logloss (R5 r14); 11-way MNL heads (slatenet JRC, mnlx_*) **DONE** and in the pool |
| Query-level feature normalisation (z-score / rank within the slate, gap to max) | per-query normalisation | **DONE**: EV block (max/lse/mean), within-event centred forms, rank/gap columns everywhere (G5, L25 within-event products **DEAD** +0.00000) |
| Position bias / click models (PBM, cascade, DBN) | examination hypothesis by position | **DEAD / n.a.**: no position in the data; clicked row position uniform 0.0993-0.1005, within-minute rank 0.5005 (F3 1d, b3 b6 #1) |
| Set-aware re-ranker over the slate (DLCM / SetRank / PRM) | slate transformer | **DONE/DEAD**: SlateNet (transformer over the 10 rows) in the pool; raw-ID dnet 0.540; IIA holds, so there is no item-item context to learn (b4 b2) |
| IDF / rarity weighting of history items in the user profile; BM25-style | term weighting | **DEAD**: reliability-weighted Rocchio -0.0004..-0.0059 (b3 b6 #3); BM25 click-only iALS 0.73 (L3); exact IS posterior = plug-in (5B T2: user side at its Bayes limit) |
| Rank fusion of many rankers | RRF / Caruana | **DONE** (Caruana-48 probit, bagged over 16 halves, L31/L33) |
| Counterfactual LTR with IPS on exposure | unbiased LTR | **DEAD**: IPW cell weights -0.0064 within, rho 0.895 (F4 V3) |

## 4. Bayesian and probabilistic ML

| default move | technique | status |
|---|---|---|
| Posterior predictive for sparse users and items; shrink toward the prior | vMF posterior, item shrinkage, MC marginalisation | **DONE**: POST/POST_ITEM/POST_FIT/JOINT (Gegenbauer exact), MCIV; user side at the exact-Bayes limit (5B T2) |
| Hierarchical / empirical-Bayes priors from side information (group means, exposure neighbourhood) | RLFM, Macau, EB | **DEAD**: users/items uniform on S^7, no shrinkage target (5B T10); EB toward exposure neighbours null, user R^2 -0.14 (F4 1c); group-centred ridge = same test |
| Full Bayesian MF (Gibbs BPMF) and posterior-variance features | BPMF, Laplace variance | **DEAD**: L7 chains collapse; Laplace var/z columns -0.00005..-0.00038 (b3 b2) |
| Bayesian model averaging over K / hyper-parameters | BMA | **DONE** as the K12-K24 blend; seed noise ~0 (R5 Q34) |
| Correct generative model fitted jointly (all terms) | joint MAP / VI | **B9 (OPEN)**; eps accidental-click mixture **DEAD** (FB3.2); free item radius **DEAD** (FB3.3) |
| Beta-Binomial per-user has-click rate; c_u prior | conjugate shrinkage | **DONE**: Beta(6.92, 4.10) MoM, shrunk rates in OE/UCU; event P(any) at the static-c_u ceiling (F3 1b) |

## 5. Causal inference / off-policy evaluation / exposure bias

| default move | technique | status |
|---|---|---|
| IPS-weight training by 1/P(shown) | IPS / SNIPS | **DEAD**: -0.0064 within in the factor fit (F4 V3); in the GBDT the eval population is the same sampler, so weights only add variance (RL §3 "ExpoMF/IPS: conditional logit already unbiased") |
| Model exposure explicitly as a confounder / mediator and condition on it | ExpoMF, deconfounded rec, control term | **DONE**: exposure SVD block (+0.00175 family, 5B T25; +0.0067 in the l15 head); it is an attention channel, not a taste prior (F4 1c) |
| Observed-cells-only estimation (no implicit zeros) | missing-not-at-random | **DONE**: L1/L14 signed observed-only ALS (KEPT via l15_l14xm +0.00035); implicit-zero WALS = rglgb (pool) |
| Negatives sampled from the exposure distribution | exposure-aware negatives | **DONE**: within-slate softmax FT; catalogue-uniform negatives rho 0.971 (BOX A2) |
| Selection into eval (first event after the cutoff) | Heckman / reweighting | **DEAD**: adversarial reweighting toward eval -0.00040 (adv_val.py, R5 r8/r14); has-click flat in delay and gap (b4 b1 #3, R5 Q43); 72h+ cohort scaling +0.00003 |
| Heterogeneous response to exposure (CATE by user) | per-user slope | **B11 (OPEN)**; group version G5/G6 **DONE** |
| Attention-weighted (not propensity-weighted) negatives | information weights | **B8 (CODED)** |
| Evaluate on the deployment mix, not the logged mix | target-population weighting | user cohorts **DEAD** (R5 Q10, R12); eval ITEM mix never used in the gate/refit = **B10 (OPEN)** |

## 6. Simulation and synthetic-data design (RecSim / RecoGym / KuaiSim / Virtual-Taobao artefacts)

| default move | technique | status |
|---|---|---|
| Recover the latent dimension, link and temperature exactly | kurtosis / CCA of split halves, MLE of beta | **DONE**: D = 8, unit sphere, MNL beta ~4.7, c_u ~ N(2.8, 0.6^2) (README, 5B T11/T12) |
| Check for the standard sim dynamics: interest drift after clicks, boredom/satiation, session budgets | drift tests, satiation counters | **DEAD**: no drift in taste or propensity (PROBE §; b4 b1 #2/#4), G4 group satiation -0.00002 (b3 b7), rebound after skip is exposure intensity (R4 §H2) |
| Recover the candidate sampler (mixture over user groups, popularity^alpha, without replacement) | impression-matrix factorisation, LDA, spectral | **DONE**: ~19-dim exposure space, static, taste-blind (5B T13-T19); discrete mixture **DEAD** (LDA 0.5459 / spectral 0.5605 < SVD 0.5696, b4 mixexpo); popularity = factor 0 dropped |
| Use the slate itself as evidence about the user (sampler conditions on the user) | own-slate fold-in | **DONE** (exposure SVD includes every scored slate, 5B T16/T21/T23 +0.0002..+0.0004); slates carry no TASTE (SLATE_EVIDENCE, R^2 -0.14) |
| Check noise channels: epsilon random clicks, per-item quality scalar, per-user scale | mixture link, item bias | **DEAD**: FB3.2, FB3.3, b3 b5, RL §9 |
| Check history construction (last-20 truncation, warm-up from the same process, hidden post-cutoff clicks) | log reconstruction | **DONE**: full click log rebuilt incl. warm-up (58 % of positives); every history entry >= T0 is a logged click (b4 b1 #1); warm clicks as informative as logged (5B T9) |
| Check format artefacts (ids in creation order, rounding, file order, seeds) | leak hunt | **DEAD**: ids/order/minute all label-free (F3 1d, R4 H6, wasabi audit) |
| Fit the sampler by ITS likelihood (log-bilinear / Poisson softmax over the catalogue) rather than a sqrt-normalised SVD of counts | Poisson MF of impressions | **NOT TRIED** -> **B12**. `r5b_expo` = svds of row/col^0.5-normalised counts; Q16 fitted a metric A on that basis; LDA/spectral are mixtures. A log-linear rate model with explicit user-volume and popularity offsets is the maximum-likelihood estimator of the sampler most sims actually use |

## 7. Industrial recommender systems incl. generative recommendation / semantic IDs (the host lab's focus)

| default move | technique | status |
|---|---|---|
| Two-tower / sampled-softmax embeddings with in-batch negatives | contrastive retrieval | **DONE by proxy**: within-slate softmax FT is the exposure-sampled version; random-init nets never learn here (0.54-0.59, BOX A-grid, Q45) |
| Sequential transformer over the click history (SASRec / HSTU / TIGER) | next-item modelling | **DEAD**: SASRec 0.53, SignalRank 0.515, dnet 0.540; taste static and 8-D, nothing sequential to learn (RL §3, PROBE) |
| Semantic IDs: quantise item vectors, target-encode at each code level | RQ-VAE / hierarchical k-means codes | **DONE/DEAD**: G6 = exposure K10/20/40/80 + taste K32/128/512 click shares (b3 b9-b11); B20 dead (covered); code-level item CTR +0..+0.00002 |
| Target attention over history w.r.t. the candidate (DIN) | attention pooling | **DEAD**: HistNet ties (RL §3); per-history-item cos columns <= +0.0002 within (b4 P4); Riaz DIN chain FAIL (J6) |
| Multi-task (click + any-click), event aggregates | MTL heads | **DONE**: 11-way MNL heads + GBDT EV block; dedicated P(any) model saturated (5B T6, B2 STOP) |
| Explicit negative-feedback modelling (skips) | signed objectives | **DONE**: Rocchio skips -0.8, PSKIP, signed ALS |
| Frequency-scaled regularisation and alpha_0 tuning in ALS (Rendle 2022 "iALS revisited") | lambda ~ (n + alpha_0)^nu | **NOT TRIED** on L1/L14 (flat LAM 3; LAM >= 10 collapses) -> **B14** (small) |
| Distillation of the ensemble into one model | KD | n.a. for Phase 1 AUC; self-training from the full model +0.00020 light-model, absorbed (R5 r14) |

## 8. Music / content recommendation

| default move | technique | status |
|---|---|---|
| Repeat consumption as a first-class signal (re-listen) | repeat bonus, recency of the repeat | **DONE**: gamma ~0.5, `in_hist_cnt/rank/age`, repeat-row specialist **DEAD** (R5 Q5); repeat CTR flat in gap |
| Per-user familiarity vs discovery trait (does THIS user re-click?) | user-level repeat propensity | **NOT TRIED** as a column -> **B13**. Production has pair-level `ui_imp`/`in_hist_*` and slate-level `n_rep`/`n_seen` (b3 b1), not the user's own pre-cutoff re-click rate or its interaction with the candidate being a repeat |
| Taste as a mixture of a few genres; mainstreamness | multi-taste, popularity lean | **DEAD**: single direction on S^7 (T10, taste_exp*), popularity lean F19 dead, popularity-decile profile +0.00002 over G6 (b3 b11) |
| Context (time of day, weekday) changes taste | contextual profiles | **DEAD**: every context-weighted profile loses (b4 b1 #4), NOCAL |
| Session structure (inter-click gaps, bursts) | session features | **DEAD**: wasabi session carry-over, T8/F15 gaps, h_since_last_h in production |

## 9. Competitive data science (Kaggle CTR / RecSys Challenge playbook)

| default move | technique | status |
|---|---|---|
| Adversarial validation; neutralise or reweight shift features | adv AUC, importance weights | **DONE/DEAD**: adv_val.py (eval-mix weights -0.00040, R5 r8/r14); per-feature adv AUC table r8_shift.py (`h_since_last_h` 0.75, `h_span_h` 0.73); delay > 72 h scaling +0.00003 (Q43); F14 dead |
| Time-aware OOF target encoding | as-of-cutoff folds | **DONE** by construction (daily cutoffs, labels < c); OOF cleaner training vectors **DEAD** -0.00021 (B1: the head needs training noise = eval noise) |
| Trust nested CV, not the public LB; winner's-curse-aware pick | nested gate, paired SE | **DONE**: L19/L30 pick rule, L33 optimism audit, B5 nested re-admission running |
| Seeds, bags, rank averaging, Caruana | ensembling | **DONE**; same-recipe re-seed = +0.00006 noise floor; whole-stack re-seed bag B7 (idle only) |
| Pseudo-labelling / self-training on test rows | semi-supervised | **DEAD** +0.00012 absorbed (R5 r14); transductive slates already in production (T21/T23) |
| Learner diversity (XGB/Cat/NN on the same frame) | blend diversity | **DEAD** (J19, rho 0.953; RL §3) |
| Leak hunt in ids, order, timestamps, duplicates | magic features | **DEAD** (F3 1d, R4 H6, Q44 eval item counts) |
| Rebuild public top solutions on your split as blend legs | lineage import | **DONE**: Russ-YANG (rglgb/rgxe/rggen KEPT), ATU/Riaz/H1di DEAD (J6), YASASHWI/Shushanta blocked (J15/J16) |
| Validate on the metric's exact row population (eval item mix) | weighted CV | **B10 (OPEN)** |
| GBDT leaf indices -> LR; FFM on hashed crosses | Facebook GBDT+LR | **NOT TRIED**, low (L24 stacker +0.00004; not shortlisted) |

## 10. Time series / survival analysis

| default move | technique | status |
|---|---|---|
| Inter-event hazard; time-to-return as a user trait | survival / gap features | **DEAD**: has-click flat in delay and gap (b4 b1 #3, T8); warm-up rate +0.00002 (R5 r14) |
| Recency decay of taste; change points | exponential decay, Kalman | **DEAD** at every lag (R5 Q8; F3 1c newest vs oldest inside noise); no drift (PROBE) |
| Self-exciting repeats (Hawkes) | excitation kernel | **DONE/DEAD**: repeat CTR flat at 0.29 in gap = static replay (F3 1e) |
| Seasonality by hour / weekday | calendar | **DEAD** (NOCAL; event rate 1:2:3:4 by bucket but has-click flat) |
| Item popularity trend / burst | trending | **DEAD**: day-level ratios 1.00..0.84 non-monotone (b4 b1 #2), hour-scale burst null (b3 b4) |
| Length-biased sampling of the eval event | inspection paradox | **DONE**: eval delay quantiles measured (F3 1d), delay-matched targets +0.00000 (BOX C) |

---

## Ranked shortlist of the NOT TRIED moves (honest numbers; none clears +0.0003 with P > 0.3)

Constants: T0 = 1737331200, C4 = 1737676800, C7 = 1737936000. Pool rows = 479,090 (47,909 VAL_DAY=4 first events,
30,145 clicked). Residual harness = `box/box3_resmine.py` shallow arm (7 leaves, min 2000, 250/500 rounds) over the
calibrated kept blend incl. J20 (`box2_l15_l14hgxm_va.npy`), 4 event folds. Leak rule everywhere: labels and
impressions with time < the row's cutoff + the row's own slate; eval slates only as label-free impressions (production).

### B12 (rank 1; simulator / Bayesian): the exposure sampler fitted by its own likelihood
- **Mechanism.** The exposure channel is the stack's largest (+0.00175 family, +0.0067 in the l15 head) and every
  family reads it through ONE estimator: `r5b_expo.exposure_feats` = truncated SVD (k 24) of the row/col^0.5-normalised
  impression count matrix, factor 0 dropped, cos(e_u, f_i). That is a Gaussian approximation to Poisson-sparse counts
  (~5-20 impressions per (user, item) cell group; most cells 0/1). The sampler most simulators use is a softmax /
  log-linear rate: n_ui ~ Poisson(exp(a_u + b_i + e_u.f_i)). Its MLE separates user volume (a_u) and popularity (b_i)
  exactly instead of by sqrt-normalisation and factor dropping, and weights a rare item's impressions correctly. Q16's
  bilinear metric and Q23's groups re-used the SVD basis; LDA/spectral (b4 mixexpo) are mixtures and lost. Nobody has
  fitted the log-linear model. Twin ceiling Q22 (+0.0019 "reached") is for the twin's OWN sampler form, not real data.
- **Pre-test (< 30 min on any box; script `mg_b12_expomle.py`, torch CPU).** M = impressions with e_ts < C4 + each
  pool event's own slate (exactly r5b_expo's matrix, before normalisation). Fit K = 24 (and 16) Poisson MF with a_u, b_i
  offsets by full-likelihood Adam (the per-user normaliser sum_i exp(b_i + e_u.f_i) is one 54k x 50k x 24 matmul per
  epoch; ~30 epochs), L2 1e-3, init from the SVD basis. Columns: `exm_cos` = cos(e_u, f_i), `exm_dot`, `exm_rate` =
  b_i + e_u.f_i, within-event rank/gap, |e_u|, log n_imp. Harness `box/box4_mixexpo.py` (same rows; `ex_cos` baseline
  **0.5696** within on clicked events) then the residual harness with the 7 columns. **PASS: within >= 0.5796 alone
  (+0.010 over the SVD) AND residual >= +0.00010 (4/4) -> swap `ex_*` for `exm_*` in one K24 family (box/family.py) and
  as EXPO_EXTRA in the l15_l14hg head, gate replacing. PARK: residual +0.00005..+0.00010 (rider for any rebuild).
  DEAD: within < +0.003 over the SVD or residual < +0.00005.**
- **Expected** +0.0000..+0.0004 global; P(PASS) 0.25. **Leak:** identical inputs to r5b_expo (impressions < c + own
  slate; final < C7 + all eval slates as impressions, label-free). Clean, inside the team rule as written.

### B13 (rank 2; music rec / ad-tech): per-user re-click propensity and its interaction with a repeat candidate
- **Mechanism.** Events with an in-history candidate are 23 % of val events with has-click 0.716/0.789 vs 0.602; repeat
  rows have CTR 0.299 vs 0.057. Production carries the PAIR (`ui_imp`, `in_hist_cnt/rank/age`) and the SLATE (`n_rep`,
  `n_seen`) but not the USER's own tendency to re-click: shrunk re-click CTR over the user's pre-cutoff rows where the
  candidate was in their history, and the label-free history duplicate fraction (76 % of histories hold a repeat; works
  for eval-only users). A per-user gamma_u is the first thing a music-rec practitioner estimates; our repeat work
  (RL §3 repeat forms, R5 Q5 specialist, b4 P6) never made it a user trait. Trees could build it from `u_clk`,
  `h_len`, distinct-history-items and `in_hist_cnt`, but b3 b1 shows weak 4-way interactions do not survive the residual.
- **Pre-test (10 min, `mg_b13_urep.py`, data/train.npz + eval.npz).** As-of-C4 per user: `u_rep_shown`, `u_rep_clk`,
  `u_rep_ctr` = (clk + 5 x 0.299)/(shown + 5), `u_fresh_ctr` likewise, `u_rep_lift` = logit difference,
  `h_dup_frac` = 1 - distinct/len of the row's own history; interactions `u_rep_ctr x [in_hist_cnt > 0]`,
  `u_rep_lift x n_rep`, `h_dup_frac x [in_hist_cnt > 0]`. Residual harness (shallow). **PASS: >= +0.00010 (4/4) ->
  EXPO_EXTRA columns (box3_g5_extra layout) into the l15_l14hg head and the J18 single model, replacement gate
  >= +0.00010 (4/4). DEAD: < +0.00005.**
- **Expected** +0.0000..+0.0002; P 0.2. **Leak:** rows with e_ts < c, own history only. Clean.

### B14 (rank 3; industrial recsys, closes a door): frequency-scaled regularisation in the signed-ALS item fit
- **Mechanism.** Rendle et al. 2022 ("iALS revisited"): lambda_i = lambda (n_i + alpha_0)^nu with nu ~ 1 changes how a
  5-click item is shrunk relative to a 50-click one, which is exactly the within-slate order of rare items (2.4 % of
  val candidates have <= 3 clicks, 25 % have <= 7). L1/L14 use a flat LAM 3 (LAM >= 10 collapses the signed fit);
  Fable R4 varied loss and weights, not the regulariser's count dependence.
- **Pre-test (10 min on any K24 box; `WSNC`-style hook in mg_l14_sph.py as box4's SKAGG).** b0 config (K24 SPH8 end,
  ANC 0.3, WSNC 0.1, WS 0.1, LAM 3, svd init, day-4 cutoff); control must reproduce b0's raw line (cosf AUC 0.79263 /
  within 0.7925 / rho blend 0.8981). Arms nu in {0.5, 1} x alpha_0 in {1, 5}, LAM rescaled so the mean lambda stays 3,
  users and items separately. Raw cosf on the pool rows: within on the 30,145 clicked events, paired event bootstrap vs
  control, Spearman vs b0. **PASS: within >= +0.0030 (the R3 1c size needed to reach the GBDT) -> l15_l14hg head on the
  new columns, replacement gate >= +0.00010 (4/4). PARK: +0.0010..+0.0030. DEAD: < +0.0010.**
- **Expected** within +0.000..+0.002; P(PASS) 0.15; global if it passes +0.0001. **Leak:** cells with e_ts < c. Clean.

### Considered by the panel and NOT shortlisted (so nobody re-opens them)
FFM / GBDT-leaf LR (L24, DeepFM, J19 say <= +0.00005); IDF-weighted history profiles (b3 b6 #3, T2); consideration-set
exact form (share-only T20 rules it out); nested logit by item group (b4 b2 crowding); IPS anywhere (F4 V3); Hawkes /
survival / drift / seasonality (b4 b1, Q8, PROBE); semantic-ID codes (G6, B20); sequence transformers (SASRec, dnet);
two-tower from random init (A-grid); history-dropout augmentation (new users already 6 % of events; cohorts dead);
adversarial reweighting (adv_val -0.0004); P(any) x share recomposition (B2 STOP, Q41); single calibrated model as the
final file (AUC-neutral; J18 is the single-model line and is in the combo). Already queued and endorsed by the panel as
the specialist readings: **B8** (attention-weighted skips), **B9** (full structural joint MAP), **B10** (eval item-mix
weighted selection), **B11** (per-user attention slope).

## Bottom line for Luka
Nothing a practitioner from any of the ten fields would do on day 1 is missing from the record; the specialist
second-day moves are B8-B11 (queued) plus B12-B14 (above, small). The leaders' visible difference is a single
calibrated model ~+0.004 val stronger than our single model, consistent with F3 §1 (components we already hold, found
by a cleaner single pipeline) and not with a missing mechanism. Main line stays: combined candidate (a2 + J18 + J20 +
G6) + L19/L30 pick protocol; B12 is the one pre-test here worth a box slot before the freeze.
