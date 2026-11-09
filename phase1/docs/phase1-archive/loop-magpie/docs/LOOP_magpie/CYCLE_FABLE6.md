# CYCLE FABLE6 (magpie fresh-eyes, 2026-11-04): where is the f24 posterior's "estimator gap" NOT? 3 ranked changes, 12 arms screened

Scope: user-taste posterior predictive `tools/loop/mg_r101_f24pp.py` (read fully, not modified). Reference = the swap that
carries tonight, `r101_f24_b14_bua0.3_jbua0.15_va.npy` (BUA 0.3 in IS + predictive, JBUA 0.15 inside the joint MAP).
Stand-in harness exactly as `r148_grid.py`: base = probit(rank combo9_va) + 0.02 R102; candidate swaps in for f24 at `base + g c`,
g in 0.06..0.12 picked on event folds {0,1}, confirmed on {2,3}. **Reference confirmed: plain f24 is -0.0000907 (confirm) /
-0.0000843 (select) below the reference** (as stated in the brief). Reproduction of the reference inside my re-implementation:
max |diff| = 0.0 (same rng order), so every arm below is a paired comparison (identical vMF draws), noise floor ~ +-0.000005.
Scripts: `work_c5/fable6_diag.py`, `fable6_pos.py`, `fable6_post.py` (arms, env ARMS), `fable6_gw.py`, `fable6_jointb.py`;
columns `work_c5/fable6_<arm>_va.npy`; joint cache `work_c5/fable6_joint_ib1.npz`. All runs < 3 min, < 2 GB.

Dead list honoured (not re-proposed): R101 tempering, R109 item posterior, R110 user intercepts, R123 warm weight, R137 K,
W_ANY, R148 per-sample beta, R149 item sharpness by impressions, R150 c_u, R155 age weights, drift / cold priors.

## 0. Four facts measured this cycle (all on the laptop stand-in)

1. **The BUA gain is non-linear and lives inside the softmax, not in the column's scale.** Channel split of beta_u = 14 exp(0.3 z_u):
   beta_u in the predictive only = -0.0000108 vs ref (i.e. +0.00008 over plain f24); in the IS posterior only = -0.0000421
   (+0.00005 over plain). Both channels contribute, roughly additively. But the post-hoc imitation "within-slate spread of plain
   f24 x exp(a z_u)" (`m_e + exp(a z)(c - m_e)`) is **-0.00008 for a = 0.15..0.45** and "f24 x exp(a z_u)" is -0.00006..-0.00008.
   So BUA is not "weight f24 more for well-known users"; it is the tail re-shaping of log p inside the 11-way softmax (lower
   beta compresses the tail items' log p toward the top for low-evidence users). Corollary: do not expect per-user g_u on f24 or
   the base to pay (base within part x exp(+-0.05 z_u): -0.00005 / -0.00022). On top of the ref, `gw0.15` is +0.000012 (4/4,
   small): the predictive could take a little more sharpness-by-evidence than 0.3, consistent with BUA 0.45 having been tried.
2. **The joint MAP's ball projection is a per-user sharpness estimate that only moves heavy users.** |U_MAP| < 0.999 for
   4.4 % of users: 41 % of the 4,313 no-event users (norm 0 -> random direction) and **69 % of the 242 users with nev >= 60
   (mean |U| 0.63, p10 0.32)**; everyone in nev 1..25 sits on the sphere (share < 1 %). V is on the sphere for 99.5 % of items.
   Reading: for heavy users the single-direction model fails (their clicks point in several directions and the fit shrinks the
   norm instead), i.e. direct evidence for a multi-vector user, but the affected share of val events is 0.4 % (nev >= 25: 4.4 %).
   Arm `unorm` (beta_u *= |U_MAP|): -0.000006 (noise). Spectrum: the unit U and V are isotropic in R^8 (all 8 singular-value
   shares 0.122..0.129, mean resultant 0.03-0.04): the 8 dimensions are fully used, no dead directions, no anisotropy to exploit
   in the IS proposal.
3. **Item intercepts are the largest mis-specification of the b14 MNL, and the posterior does not care.** In-sample mean event
   log-lik on the 393k pre-cut events: null (no-click share 0.37, uniform item) -2.11, joint MAP b14/JBUA **-2.013**, and with item
   intercepts b_i fitted given (U, V) (ridge lam 1, 100 FISTA steps, 10 s): **-1.580** (lam 0.1: -1.383; sd(b) 0.55 / 0.91, median
   b -1.4 / -3.1: items are over-predicted against c = 3.5 and the taste directions encode almost no popularity, corr(b, log1p
   nimp) -0.46). Yet in the blend: b in posterior + predictive +0.000010 confirm (folds -3 3 6 -4, unstable; lam 0.1: +0.000019,
   folds -4 8 9 -6), b in the posterior only +0.000005 (noise). The base already carries item CTR; cleaner taste inference from
   "you clicked the popular item is less informative" is worth nothing measurable at fixed (U, V). The joint refit WITH b is
   section 1 (result below).
4. **No position effect in the slates** (CTR by within-slate row position 0.0622..0.0636 pre-cut, flat post-cut and in the pool
   order; items are not sorted inside the slate): a per-position intercept in the MNL is dead on arrival; the set-MNL is right.
   Where the f24 gain comes from (row AUC inside evidence buckets, base vs base + 0.09 ref): nev 0: +0.3e-4, 1-2: +1.2e-4,
   3-5: +0.8e-4, 6-11: +2.8e-4, 12-24: +1.0e-4, 25-59: +5.2e-4, 60+: +4.2e-4; nwarm 15+: +2.6e-4 vs nwarm 1-4: +0.3e-4.
   The column pays where the user is well known; cold users (nwarm 0, 1.8 % of events, base AUC 0.659) get nothing from it.

## 1. Rank 1: joint MAP refit WITH item intercepts (U, V, b), b kept in the posterior (and predictive) -- screened

- **Mechanism.** Fact 3: the b14 MNL has no item intercept, so V's directions (isotropic on the sphere, unable to encode
  popularity) and the users' U absorb a 0.4-nat/event mis-specification; the twin-oracle says item-side estimator error is as
  large as user-side, and this is the one item-side error that is systematic, not sampling noise (wolf's Procrustes V-average
  attacks the sampling part; this is orthogonal). A click on a popular item should move u less; a skip of an unpopular item
  should move u less. At fixed (U, V) the intercepts do nothing (fact 3), the question is whether the refit changes U, V.
- **Code (new env in mg_r101_f24pp.py).** `ITEMB=<lam>` (0 = off): (i) in the joint MAP add `b` (NI,) with a convex FISTA b-step
  after each (U, V) outer (`bstep`: grad = sum over showings (y - p) - lam b, step 1/(0.25 nimp + lam), 60 iters, ~5 s), probs use
  `z + b[Ce]`; cache suffix `_ib<lam>`; (ii) `IBPOST=1` adds `b[Ce]` to `zz` in the IS likelihood (and the Laplace kappa / c_hat
  paths), `IBPRED=1` adds `b[ti]` in the predictive. Reference implementation: `work_c5/fable6_jointb.py` (functions `step_b`,
  `bstep`, `evll`). Runtime on the laptop: 4 outers = 4 x (14 + 14 + 5) s ~ 2.3 min + 10 s per column.
- **Stand-in result (LAM 1, OUTER 4, the tool's step sizes): NEGATIVE, and the refit is not an ascent of the event
  likelihood.** In-sample event ll: b-step alone -1.5786, then outers -1.5711, -1.5855, -1.6273, -1.7394 (worse each outer;
  sd(b) 0.55 -> 0.81, median b -1.42 -> -1.74, mean |V - V0| 0.056 -> 0.366). Columns: `jb1` (b everywhere) -0.0001254 confirm
  (folds -11 -14 -9 -16, standalone 0.7668 vs 0.7829), `jbp1` (posterior only) -0.0001299, `jb1_nob` (new U, V, b dropped)
  -0.0001371. Reading: the joint objective is events + the un-normalised warm-up term (577k warm-up clicks vs 393k events,
  which is also why the b14 MAP's event ll is near null: U is set by the warm-up); once b lowers the item logits the event
  gradients shrink and the U step drifts to the warm-up directions, degrading the events' fit.
- **Addendum (damped check, `LSCALE=3`, step sizes / 3, OUTER 3):** the event-ll trajectory is identical to three decimals
  (-1.5711, -1.5854, -1.6271), so this is NOT a step-size divergence: the alternating scheme converges, and what it converges to
  trades event likelihood for the un-normalised warm-up term. Columns after 3 outers: `jb1` -0.0000841, `jbp1` -0.0000882,
  `jb1_nob` -0.0000883 (all 4 folds negative; less negative than the 4-outer run only because the drift is shorter). Kill
  confirmed for the laptop form; the only remaining route is the warm-up-aware objective in the kill rule below.
- **Kill rule (for the box, if anyone re-tries).** The refit must be run as a monotone ascent of the FULL objective (events +
  warm-up, printed every outer) with b inside the warm-up pseudo-likelihood too (a warm-up click on item j contributes
  beta u.v_j + b_j - log E_slate[...], else b has no warm-up gradient and the two terms fight); kill if the event ll does not
  improve on -1.58 (the fixed-(U,V) b-step) or confirm < +0.00002 with folds not 3/4. If `jb` pays but `jb_nob` does not, the
  gain is the predictive's popularity term duplicating the base: send to the residual-after-base check first. As it stands
  this is **a box job with a proper optimiser, not a laptop swap**; the fixed-(U,V) version (10 s) is already flat.

## 2. Rank 2: two-direction user for heavy users (mixture-of-two vMF in the IS posterior) -- NOT screened, bounded

- **Mechanism.** Fact 2: the fit shrinks |U| for 69 % of nev >= 60 users, the signature of multi-modal taste under a
  single-vector model; the f24 gain is largest exactly in nev >= 25 (+5e-4 inside the bucket, fact 4). A 2-vector user
  z_k = beta_u log(0.5 e^{u1.v_k} + 0.5 e^{u2.v_k}) (soft-max of two directions) lets the posterior put mass on both interests.
- **Code.** `MIX2=<nmin>`: for users with nev >= nmin (25 -> 4.4 % of users; 60 -> 0.4 %), run the IS with pairs (u1, u2):
  proposal u1 ~ vMF(mu, kap), u2 ~ vMF(mu2, kap2) with mu2 = unit residual click sum after projecting out mu (from the user's
  pre-cut clicked + warm-up item vectors), kap2 = Laplace at mu2; likelihood with the 2-direction logit above; predictive the
  same. Everyone else unchanged (column identical outside the heavy set -> the paired diff is clean). ~2x the IS cost on <= 4.4 %
  of users: +5 s.
- **Prior / bound.** The heavy set is 4.4 % of val events; even a +0.002 standalone gain inside it is ~+0.00001 global on the
  blend. Worth one run only because it is cheap and the eval cut (later) has more heavy users. **Kill:** confirm < +0.00001
  or the heavy-bucket AUC of the column does not rise by >= 0.003 (standalone inside nev >= 25) -> stop; do not try nmin < 25.

## 3. Rank 3: more sharpness-by-evidence in the predictive than the posterior (split BUA) -- half screened

- **Mechanism.** Fact 1: on top of the ref, `gw0.15` (extra within-slate spread x exp(0.15 z_u) on the ref column) is +0.000012
  with 4/4 folds; the predictive channel alone recovers ~90 % of BUA. So the predictive may want beta_u = 14 exp(a_pred z_u)
  with a_pred > 0.3 while the posterior keeps 0.3 (BUA 0.45 in both was tried; both channels at once over-shrinks the posterior).
- **Code.** `BUAP=<a>` (default = BUA): beta used in `predictive()`'s `zz` (line 155) = `B exp(BUAP z)`, posterior unchanged
  (one extra Bu vector). 10 s per value; grid BUAP in {0.4, 0.5, 0.6} with BUA 0.3, JBUA 0.15.
- **Kill.** best confirm < +0.00001 or folds < 3/4 -> the 0.3 / 0.15 pair is the basin; stop the BUA family for good.

## 4. Screened and dead this cycle (paired vs the reference; select {0,1} / confirm {2,3})

| arm | what | select | confirm | folds (e-5) | verdict |
|---|---|---|---|---|---|
| predonly | beta_u in predictive only | +0.0000062 | -0.0000108 | 2 -1 -1 -2 | channel split (fact 1) |
| postonly | beta_u in IS posterior only | -0.0000421 | -0.0000421 | -2 -6 -1 -7 | channel split (fact 1) |
| unorm | beta_u *= \|U_MAP\| | +0.0000009 | -0.0000058 | 3 -3 -1 0 | dead (0.4 % of users differ) |
| vem1 | one EM sweep: V step vs posterior-mean users (length = resultant), U step, re-IS | -0.0000053 | -0.0000138 | -1 -1 -3 0 | dead; posterior resultant median 0.968, p10 0.813: the E-step barely differs from the MAP |
| eps0.05/0.1/0.2 | eps-contaminated click lik. in posterior + predictive | -0.00019..-0.00024 | -0.00014..-0.00018 | all < 0 | dead: the predictive's eps(1-p0)/10 floor kills the tail (corr 0.75) |
| epsp0.05/0.1/0.2 | same, posterior only | -0.000002..-0.000004 | -0.000009..-0.000010 | -1 1 0 -2 | dead: clicks are not "noisy" in the MNL sense |
| zia0.3 | zero-inflated attention (soft W_ANY) | +0.0000097 | +0.0000051 | 0 2 2 -1 | noise, same as W_ANY |
| bcons0.15 / 0.3 / 0.15p | beta_u *= exp(a z_consistency), z = in-sample log p_MAP(clicked) residualised on evidence (R2 0.055) | -0.000025 / -0.000047 / -0.000029 | +0.000004 / -0.000010 / +0.000002 | mixed | dead: click consistency carries nothing beyond nobs |
| bres0.15 / 0.3 | beta_pred *= exp(a z(log posterior resultant)) | +0.000004 / +0.000006 | -0.000002 / -0.000003 | 0 0 0 0 | dead: resultant is a function of nobs (corr 0.67, column corr 0.9998) |
| itemb1 / itembp1 / itemb0.1 | item intercepts at fixed (U, V): both / posterior only / lam 0.1 | -0.000004 / +0.000009 / +0.000017 | +0.000010 / +0.000005 / +0.000019 | -3 3 6 -4 / 0 2 2 -1 / -4 8 9 -6 | flat / unstable (fact 3) |
| jb1 / jbp1 / jb1_nob | joint refit (U, V, b) with item intercepts, tool step sizes, 4 outers: b everywhere / posterior only / b dropped | -0.000126 / -0.000118 / -0.000114 | -0.000125 / -0.000130 / -0.000137 | all -8..-16 | dead as run (event ll fell each outer; section 1) |
| gw0.15 on ref | extra within spread x exp(0.15 z_u) | +0.0000128 | +0.0000124 | 1 2 1 2 | small, consistent (-> rank 3) |
| gw on plain f24, f24 x exp(a z), gb+-0.3, base within x exp(a z) | post-hoc scalings | -0.00005..-0.00008 | -0.00008..-0.0007 | all < 0 | dead (fact 1) |

## 5. What this says about the estimator gap (for the board)

- The user-side posterior is saturated in the single-vector, fixed-(U,V) model: 10 model-side arms (robust likelihood,
  attention mixture, four per-user sharpness evidences, EM sweep, norm) are all within +-0.00001 of the ref or negative.
  BUA/JBUA is the only lever in that family and its mechanism is the softmax tail re-shaping, not confidence weighting.
- The one large mis-specification found (item intercepts, 0.43 nat/event in-sample) is invisible to the blend at fixed (U, V)
  because the base owns item CTR, and the quick joint refit with b is a dead end on the laptop (the alternating fit is not an
  ascent of the event likelihood once b is present; -0.00013). The b14 MAP's own event ll (-2.012) is barely above the null
  (-2.108): U is set by the warm-up pseudo-likelihood, and the events mostly fine-tune. That is the structural reason every
  event-side posterior tweak is flat: ~70 % of the click evidence is warm-up clicks without slates (578k warm-up keys vs ~247k
  pre-cut event clicks), and no re-weighting of
  it pays (R123). The user-side estimator gap is therefore an information limit (warm-up clicks have no competitors recorded),
  not an inference limit; closing it needs a different model of the warm-up click (what was the slate?), which is unavailable.
- Remaining item-side levers are the ones others hold (wolf's Procrustes V-average; the ft_c*_k{10..28} fits in data/ with
  their own item bias `b` are d = 10..28 models with intercepts already fitted jointly: a cheaper rank-1 variant is to use
  `ft_*_k10` (V, b) as the (V, b) of a d = 10 posterior directly, with a U step only, 30 s; the posterior code only needs D = 10
  and `b[Ce]` in `zz`).

## 6. Recommendation for the next cycle (ranked, with the numbers above)

1. Rank 3 is the only laptop-size candidate with a positive paired signal (+0.000012, 4/4) and a 10-s cost: run `BUAP` in
   {0.4, 0.5, 0.6}; swap into the base only if confirm >= +0.00002 (bar) with 3/4 folds.
2. Rank 2 (two-direction heavy users) is a bounded +0.00001-class idea: one run, kill on the heavy-bucket standalone test.
3. Rank 1 (item intercepts in the joint) is a real mis-specification but needs a proper optimiser and the warm-up term fixed;
   do not spend box time on it before the fixed-(V, b) `ft_*_k10` short-cut above (30 s) shows a positive paired sign.
4. Stop the user-side posterior family otherwise: 10 arms within noise this cycle plus 11 dead R-numbers before it.
