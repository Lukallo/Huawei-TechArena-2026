# CYCLE 7 / Fable (magpie-fresh-eyes, 3 Nov 2026): light-history users (h_len 0-4), what is left after the dead list

Read-only cycle (no Python, no git writes). Inputs: `2026-11-03_magpie_error_audit.md`, CYCLE2/2B (cohort program + twin H0),
CYCLE4_ORACLE, CYCLE5_FABLE/CYCLE5_TOURNEY (C5/C6 dead lines), J40_REAUDIT, PANEL, `work_c5/stage_real.py`,
`tools/loop/mg_c5_tourney.py`, `mg_c4_oracle.py::taste_feats`, `mg_c4_twin3.py:60-73` (twin truth U), `pipeline.py:296-330`
(production Rocchio), `origin/claude-dev:sphfit.py::user`, `r5b_expo.py:50-54`, `mc_iv.py` + RESEARCH_LOG §176, box/RESULTS
(J28 line 334-338), LOOP_CLAIMS DEAD lines on origin/main, `audit_queue_draft.md` (J28/J29), `mg_c2_pretest.py` (light-cohort
residual harness). Board combo8 0.832342; 15th 0.832601; val = board - 0.0134.

## 0. What the record already fixes about this cohort (so the hypotheses below do not re-fight it)
- **Size and reach.** h_len 0-4 = 13.5 % of rows, 13.1 % of pairs, 15.3 % of the loss (audit). Eval share of h_len <= 4 is
  0.1346 vs val 0.1345 (CYCLE2B H0c): light-user gains carry x1.0, not F2's x0.46 (that was h_len 0 only).
- **The excess is estimator variance with the same information, not a missing column.** Our own light pipeline on the twin
  reproduces the real light/rare loss ratios within 0.05 (CYCLE2B H0: h_len 0 1.29 vs 1.34, h 1-4 1.11 vs 1.16). Per-cohort
  offsets, segment mixes, G6u (J28: "u-prior shares correlate 0.99 with global-prior ones; light users stay Bayes-limited"),
  2-hop group borrowing, skip-share and popularity profiles (CYCLE2 H1-H3), reliability-weighted Rocchio (b3 b6 #3), MAP users
  (B4), exact IS posterior (T2), sALS user factor in the query (C6 H3), per-bucket averaging weights (C6) are all dead.
- **Within-event, a light user's query IS its 1-4 item vectors.** Twin: Rocchio from TRUE V gives user cos 0.664 for 1-5-click
  users vs 0.6055 from sphfit (gap 0.058, 3.4x the 21+ gap of 0.017), so the within-event light-user loss is item error on the
  specific history items plus the finite-click limit (0.664 even with perfect items). The C5 average moved user cos 1-5 by
  +0.0016 and 21+ by +0.0015: item-side wins pass through to light users at the SAME rate, not preferentially.
- **Between-event (99.998 % of pairs) the light-user loss is c_u.** h_len 0 positives lose to h 10-20 negatives at 0.649; the
  twin ratio 0.81 is with the TRUE c_u. MCIV's shared-u posterior predictive (+0.0013 structural) carried ~0 into LightGBM
  and the per-candidate marginal (postF/postU) is in production (RESEARCH_LOG §176). UCU/RATES/h_since_last_h/h_span_h carry
  the activity evidence. Nothing cohort-specific is left on this side; I do not propose anything between-event.
- **The twin cannot test user-side combination rules.** Its truth U is literally `mean clicked - 0.8 * ns/(ns+50) * mean
  skipped` over true V (`mg_c4_twin3.py:70`), i.e. production's constants; any user-side knob measured there returns
  production's values by construction. User-side tests below are real-data-only (stage harness), item-side tests may use both.

What is genuinely untouched: the three CONSTANTS of the user query (skip weight 0.8, skip pseudo-count 50, click weight 1),
which were tuned globally where skips cannot matter (heavy users: ns >> 50 and the mean of 300 skipped unit vectors is nearly
the population mean) and never on the cohort where they decide the direction; and the stage harness itself, which has never
been bucketed by click count, so no estimator change has ever been priced for light users on real data.

## 1. H1 (rank 1): cohort-calibrated skip term in the user query (the 0.8 / 50 constants)
**Mechanism.** Production (`pipeline.py:310,327`, `sphfit.py::user`, `mg_c4_oracle::taste_feats` in spirit) forms
`u = mean(clicked V) - a * ns/(ns+k) * mean(skipped V)` with a = 0.8 (alpha is refitted inside sphfit, but the GBDT columns
ft_roc/svd_roc/ft_roc_loo use the fixed 0.8) and k = 50 fixed everywhere. For a heavy user ns/(ns+50) ~ 0.9 and the skip
mean is a near-constant direction: the term barely changes within-event order, which is why the global tuning saw "skip-weight
best +0.0003 (noise)" (RESEARCH_LOG line 140). For a light user with 1-4 clicks and 9-30 skips the term's relative weight is
0.15-0.37 x a and the skip mean is the ONLY second piece of evidence about direction: k alone sets how much of it is used.
Two readings of Bayes disagree on k, which is why it is an empirical question: the per-event likelihood factorises, so the
click:skip evidence ratio should not depend on ns at all (k -> 0 at the right a); but the skip mean of ns weakly anti-aligned
unit vectors is a noisy estimate whose James-Stein factor is ns/(ns+k) with k = noise/signal^2 of a single skip, unknown and
never fitted on the cohort. Users with 0 clicks and > 0 skips (h_len 0 with impressions, 1.2 % of rows, within 0.567) get
their whole direction from this term. The stage harness currently ignores skips altogether (`stage()` uses `user_sum(Lu, Li, V)`),
so the C5 stage numbers are click-only and every light-user line in them is a lower bound on what production's query does.

**Cheap test (real data, `work_c5/stage_real.py` arrays; ~1 min per grid point after the load; `work_c5/real_sals16.npy`
and `data/sphfit_c1737676800_k{14,24}_lw.npy` exist).**
```python
nc = np.bincount(Lu, minlength=NU)[:, None]; ns = np.bincount(Su, minlength=NU)[:, None]
BK = [(0, 0), (1, 1), (2, 4), (5, 9), (10, 10**9)]          # n_clk buckets; also report ns buckets (0, 1-30, 31-200, 200+)
def stage_b(n, V, a=0.0, k=50, Vs=None):
    V = unit(np.asarray(V, float)); Vs = V if Vs is None else unit(np.asarray(Vs, float))
    U = user_sum(Lu, Li, V) / np.maximum(nc, 1) - a * (ns / (ns + k)) * user_sum(Su, Si, Vs) / np.maximum(ns, 1)
    U = unit(U); S = np.einsum('nd,nkd->nk', U[eu[VE]], V[C[VE]]); yv = Y[VE]; sp_ = S[yv][:, None]
    w = (((S < sp_) & ~yv).sum(1) + 0.5 * ((S == sp_) & ~yv).sum(1)) / 9
    ncv = nc[eu[VE], 0]
    print(n, f'all {w.mean():.5f}', ' '.join(f'c{lo}-{hi}:{w[(ncv >= lo) & (ncv <= hi)].mean():.4f}/{((ncv >= lo) & (ncv <= hi)).sum()}' for lo, hi in BK))
    return w                                                  # keep per-event w for paired deltas + 4-fold sign test
Vavg = avg(np.load('data/sphfit_c1737676800_k24_lw.npy'), np.load('work_c5/real_sals16.npy'), 0.65)   # the J46 vectors
w0 = stage_b('clicks only', Vavg)
for a in (0.4, 0.8, 1.2, 1.6):
    for k in (0, 5, 20, 50, 200): stage_b(f'a{a} k{k}', Vavg, a, k)
```
Report per bucket: within, n events, paired delta vs clicks-only with event-bootstrap SE and the 4 fold signs (folds = `VE % 4`).
Riders in the same loop: (i) the n_clk = 0 bucket (currently U = 0 -> all ties -> 0.5; with skips it gets a direction: this is
the only lever anyone has for the h_len-0 cohort); (ii) the 2-D cell n_clk <= 4 x ns > 30 (few-click/many-skip low-c_u users)
vs n_clk <= 4 x ns <= 30 (new users), which is where k = 0 vs k = 50 differ most; (iii) `Vs` = the aligned sALS member alone
for the skip term (sALS fits skips as negatives; if its skip direction is better, the member average should be asymmetric in
this one place); (iv) read the fitted alpha from the sphfit logs (`logs_sf_k24_final.txt`, "alpha" in the epoch line) and
compare with the scorer's 0.8: if the fit converges to, say, 0.3 or 1.3, the GBDT's ft_roc columns are mis-set exactly where
they matter.

**Expected.** Heavy buckets +-0.0005 (null by mechanism). n_clk 1-4 (~3,000 events, SE ~0.0016): +0.000..+0.008 at the best
(a, k); n_clk 0 with skips: 0.50 -> 0.52-0.56. Whole stage +0.000..+0.0010 (the light share is 13 %). Through the GBDT the
honest number is +0.0000..+0.0001 global: trees already see `ft_skip` and `h_len` separately and can re-weight, so the carry
is via the J26 MNL nets' user input and the sphfit fit, not the GBDT columns. P(light within >= +0.003, 4/4) 0.3;
P(production replacement >= +0.0001) 0.1. The light-row GLOBAL AUC must be printed as well (CYCLE2 pattern: within up,
between-event scale down); a within gain that costs light-row global is dead.

**Build path if it wins.** (1) `sphfit.py::user` gets `SF_SKIP_K` (k) and `SF_ALPHA_LIGHT` (multiplier on alpha for
`ncl <= 4`), default = current; (2) `pipeline.py` lines 310/320/327: `ROC_A`, `ROC_K` env knobs replacing the literal 0.8 / 50
(ft_roc, ft_roc_loo, svd_roc; `taste_inflation` follows); (3) the J26 nets' user input where it is Rocchio-form (check
`box/box*_j26*.py`). Route: one K24 family + same-recipe control (`box/drivers/fam2.sh`), replacement gate >= +0.00010 (4/4),
then the J18 frame. Leak unchanged (skips from rows with e_ts < c).

## 2. H2 (rank 2): where inside the light cohort is the loss? Then a query-side centroid blend for RARE history items only
**Diagnostic first (free, same loop).** Split the n_clk 1-4 events by the smallest click count of the user's history items
(`min n_item[h]`): {<= 5, 6-10, 11-30, 31+}. If the light-user within loss is flat across these cells, the loss is the
finite-click limit and the item program cannot help light users beyond its global pass-through; close the cohort for good. If
the (n_clk <= 4, min n_item <= 5) cell is far below the others, the loss is compounding (rare query item x light user) and
the fix below is targeted.

**Mechanism of the fix.** For a 1-2-click user u IS v_h. When h is rare, sphfit's v_h is "mostly prior and skips" (audit): its
3-5 clicked events enter through the clickers' leave-one-out queries, its ~25 skips dominate the MLE. The click-only one-hop
estimate c_h = unit sum over h's clickers of their Rocchio U (over their OTHER clicks) has a different error structure
(aggregate of 20-click users vs a skip-dominated MLE), so the C5 mechanism (average members with different error
structure) applies to the query item. Distinct from J29 (candidate-side `cc_cos` as a GBDT column, died "within-cohort up,
global down") and from CYCLE2 H1 (2-hop in exposure-GROUP space). Overlap risk: J40d (EASE/RP3beta, box5) is the item-item
form of the same information, and Q14 SGNS died ("co-click order adds nothing"), so the prior is weak; averaging rather than
replacing is the only reason to run it.

**Cheap test (stage, ~1 min).**
```python
U0 = unit(user_sum(Lu, Li, Vavg))                                    # Rocchio of every user, click-only
Csum = user_sum(Li, Lu, U0); nh = n_item[:, None]                    # sum of clickers' U per item
# per VE user: for each history item h, LOO centroid c_h = (Csum[h] - U0[u]) / (n_h - 1), then
#   v~_h = unit(w_h * V[h] + (1 - w_h) * unit(c_h)),  w_h = n_h / (n_h + kap),  kap in {3, 10, 30}  (kap = 0 reproduces V)
# u = sum_h v~_h  (+ the H1 skip term at its best (a, k)); bucket by (n_clk, min n_h)
```
Expected: only the (n_clk <= 4, min n_h <= 5) cell moves (<= 1 % of events): cell within +0.00..+0.02, whole stage <= +0.0002.
P(cell >= +0.01 with 4/4) 0.15. Build path on a win: the LOO aggregation at `pipeline.py:300` (`Qt`) as a variant column
`ft_roc_cc` and the same blend inside `sphfit.py::user`; K24 family route as H1; gate on GLOBAL (the J29 risk is the
between-event scale), not on within.

## 3. H3 (rank 3, low P): base-rate weight should rise with user uncertainty (posterior-predictive tilt)
**Mechanism.** Under the fitted MNL, P(c | slate, data) for a user with posterior vMF(mu, kappa_u) is
proportional to exp(b_c) E_u[exp(beta u.v_c)], and E_u[...] is a shrunk taste term (POST's A(kappa|S|) does this). The item
base rate (`ft_b`, `i_ctr`) is NOT shrunk, so for a 1-click user the right within-slate score leans more on the base rate
relative to taste than for a 20-click user. The joint posterior model has no b_i (b_i was poison in the fit, F4 1a), so the
tilt exists only if the GBDT builds the `h_len x i_ctr` interaction itself (a 2-way split: likely, which is why P is low).
Distinct from F19 popularity lean (a user TASTE for popular items) and from Q10/Q48 (cohort weights on the blend).

**Cheap test (stage, 1 min).** `ictr = logit((clk_i + 50 * p0) / (imp_i + 50))` from pre-C4 clicks and impressions
(`np.bincount(C[pre].ravel())`); score `S + lam * ictr[C[VE]]` for lam in {0, 0.05, 0.1, 0.2, 0.4}, best lam per n_clk bucket.
A real interaction shows as lam*(n_clk 1) >> lam*(n_clk 10+). Real-data check of absorption: `tools/loop/mg_c2_pretest.py`
(laptop, 4 min, light-cohort within and light-row global already printed) with the column `ictr * A(beta |S_u|)^-1`-style
tilt, i.e. `ictr * [h_len <= 4]`. Expected: stage light bucket +0.000..+0.005, residual over combo9 +0.0000..+0.00005; P(pass)
0.05-0.1. Build path: a column in the J18 frame and the J26 nets' item input; EXPO_EXTRA layout.

## 4. Pricing and the one harness change that outlives this cycle
- Within-event gains on 13 % of events move global AUC only through the share scale: C5's +0.0015 stage became +0.0016 global
  on the LIGHT recipe and is priced at +0.0000..+0.0004 over combo9. A +0.005 light-bucket within gain is therefore
  ~+0.0006 stage-equivalent, ~+0.0000..+0.0001 over combo9. None of H1-H3 is a +0.0003 item; H1 is the only one with a
  realistic shot at the stage bar (+0.0010 overall) and only if the n_clk 0 and 1 buckets move a lot.
- **Harness change (free, do it regardless):** `stage()` in `work_c5/stage_real.py` should print the per-bucket line above for
  every entrant from now on, with the skip term at production's (0.8, 50) as the default query, so that J46/J47-type item
  changes are priced for light users on real data. Twin read-off worth 1 minute: `mg_c4_oracle.py` arm (a) true-V and the
  baseline bucketed by twin `n_clk` gives the item-error share of the light-user WITHIN gap (the user-cos numbers in §0 say it
  is small; the AUC version is the one the coordinator can price).

## 5. Considered and dropped (with the reason, so nobody re-opens them)
- Exposure-side confidence for light-IMPRESSION users (shrink the exposure term by n_imp): within-event null by construction
  (a per-user scalar on cos(e_u, f_i) does not reorder a slate); between-event the trees already hold `ex_unorm` and `ex_nimp`
  (`r5b_expo.py:53-54`), and per-event flattening is dead (B2 lambda* 1.0, Q41).
- Slate "option value" for uncertain users (P(any) convex in the taste spread): this is MCIV sample-u; +0.0013 structural
  against plug-in but ~0 into LightGBM, and the per-candidate marginal is shipped (RESEARCH_LOG §176).
- Tenure / meaning drift of h_len across training cutoffs (h_len 3 at day 1 vs day 7): `h_since_last_h` (adv AUC 0.75) and
  `h_span_h` separate the two; frame weighting is dead (first-only -0.00029, eval-mix -0.00040).
- Cohort-conditional item CTR (items light users click): mechanism-free under the DGP (users uniform on S^7, c_u independent
  of taste); G7 item x user-segment CTR +0.00004 (b3 b10).
- Asymmetric query/candidate members (u from member A, candidates from B): does not reduce the dominant e_h.v_c query-noise
  term; the symmetric average does. Co-click smoothing of the query (SGNS/EASE forms): Q14 dead, J40d running.
- Separate weights for clicked-slate vs no-click-slate skips: PSKIP (exact gradient, each skip weighted by its predicted
  click probability) is in production. Duplicate-click weighting: W6 dead. Per-user temperature: Q7/SF_BU dead at the stage
  gate. Hour decay / recency of the few clicks: Q8 dead, no drift (PROBE).
- Any K / dimension / member-weight choice by bucket: C6 per-bucket weights dead; K cuts a twin artifact (CYCLE4).
