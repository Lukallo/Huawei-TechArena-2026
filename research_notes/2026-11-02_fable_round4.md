# Fable round 4 (2 Nov 2026, 11:00-13:00): why the L1 basin decorrelates, whether anything else does, and what buys data

Board at writing: box_r7joint_refit 0.831780 (15th was 0.831467), from pool + l15_l14xm + Adarsh's rgxe/rggen.
Everything below was measured today on the laptop, read-only, at the VAL_DAY=4 cutoff (C4 = 1737676800) on the
r6_rg pool rows (479,090 rows, 47,909 first events, 30,145 clicked): scripts `%TEMP%\fable4\pretest.py` (V0-V4,
6 threads, 3 min per fit, < 3 GB) and `%TEMP%\fable4\eb_shrink.py` (1.5 min). Scores saved as `%TEMP%\fable4\sc_*.npy`
in pool row order. Nothing in the repo was modified; no git writes.

Calibration: my L1 reference (K16, SVD init, clicks +1 w1, skips -0.3 w0.1, LAM 3, 20 sweeps, raw cos, no fold-in)
reproduces the box's `L1 raw` line exactly (AUC 0.77441 / within 0.7806 / rho blend 0.838; box 0.77435 / 0.7806 /
0.8374). The production reference (sphere8 of the K14 e16 lw0.3 fine-tune, Rocchio over pre-cutoff history) gives
within 0.7907 / rho blend 0.918 (round 3: 0.7905).

**Two-sentence verdict.** The L1 basin is not "a different loss" but "the only conditional-on-exposure estimator that
actually reaches its optimum"; every other loss on the same observed cells (logistic with or without biases,
main-effects residual, inverse-propensity weights) is weaker by 0.006-0.055 within and decorrelates only by the noise
it adds, so there is no third factor basin to stack, and choice-set confounding is a non-issue (IPW hurts). The
data-efficiency levers I could test (empirical-Bayes shrinkage of items/users toward their exposure neighbourhood)
are also null, because the exposure profile carries zero information about the taste vector (R^2 -0.14); the
remaining 36 h should go to execution (seed variance of the kept heads, honest final pick, Adarsh joint), not estimators.

---

## 1. Measurements

### 1a. Other losses on the observed cells (Q1), day-4 cutoff, 4,319,768 cells (734,748 positives incl. history, 3,585,020 skips)

| estimator | raw score | AUC | within | rho blend | rho vs L1 cos | rho vs prod8 |
|---|---|---|---|---|---|---|
| V0 L1 reference (signed squared, WS 0.1, A 0.3, LAM 3) | cos | 0.77441 | **0.7806** | 0.838 | 1.000 | 0.815 |
| V0 | dot | 0.75436 | 0.7696 | 0.798 | 0.911 | 0.768 |
| V1a logistic MF + b_u + b_i, full likelihood (w_skip 1), LAM 5, 8 IRLS sweeps from the L1 solution | cos | 0.75842 | 0.7582 | 0.753 | 0.818 | 0.739 |
| V1a | full logit (dot + b_u + b_i) | 0.68060 | 0.7185 | 0.591 | 0.694 | 0.551 |
| V1b logistic, w_skip 0.3, LAM 3 | cos | 0.76171 | 0.7613 | 0.765 | 0.839 | 0.750 |
| V1b | full logit | 0.69923 | 0.7290 | 0.627 | 0.740 | 0.588 |
| V2a squared ALS on y - sigmoid(b_u + b_i), uniform weights | cos | 0.72726 | 0.7266 | 0.638 | 0.659 | 0.624 |
| V2b same residual target, L1 weights | cos | 0.75810 | 0.7577 | 0.762 | 0.767 | 0.755 |
| V3 L1 with IPW cell weights 1/lift^1 (lift = P(i shown to u)/P(i shown), rank-8 SVD of the impression matrix, clipped 0.2-5; quantiles 0.64/0.78/0.89/1.04/1.37) | cos | 0.76680 | 0.7742 | 0.817 | 0.895 | 0.797 |
| V4 L1 with skip weight x c_u/mean(c_u) (shrunk has-click rate, a=5) | cos | 0.77221 | 0.7807 | 0.837 | **0.976** | 0.816 |

The logistic fits converged (logloss 0.456 -> 0.286 on cells, within flat from sweep 2). Reading: (i) every change of
loss or weighting that moves the within-event ranking by more than noise (rho vs L1 < 0.95) makes it worse; (ii) the
per-item intercept is poison at ~11 clicks per item (adding b_i to the dot drops within from 0.758 to 0.719: BIAS=0 +
cos lets popularity be pooled through the low-rank structure instead of estimated per item); (iii) V4 is the "poor
man's logistic" (attention-weighted skips) and is an exact L1 sibling, so the logistic link's extra decorrelation is
its extra noise, not new information. None of V1-V3 clears the L17 bar (head >= ~0.80 at rho <= 0.92 against the
pool, which needs raw cos >= ~0.785; L1 raw 0.7806 -> head 0.7956 -> l15 head 0.8016).

### 1b. Choice-set confounding (Q3): V3 above, plus structure

The production exposure block (`r5b_expo.py`) is a rank-24 SVD of the impression matrix with factor 0 (popularity)
dropped, and `ex_cos` = cos(user exposure profile, item exposure factor): that IS the log P(item in slate | user)
control term of Tomlinson/Ugander/Benson, used as a feature. Re-weighting the taste fit by the propensity instead
(V3) lowers within by 0.0064 and moves the ranking (rho 0.895 vs L1): the conditional estimator with free user
vectors is already consistent under set-dependence, so IPW only adds variance. The confounding bites only the
unconditional click-count SVD (the production init), which is exactly why L1's columns need the exposure block next
to them in the head (l15: 0.7970 without, 0.8016 with): L1 removes exposure from taste, the head puts it back as a
separate channel. Absorbed; do not build.

### 1c. Data efficiency (Q2): empirical-Bayes shrinkage toward the exposure neighbourhood (`eb_shrink.py`)

Clicks per item at day 4 (train + history positives): quantiles 5 / 7 / 11 / 18 / 28 at 10/25/50/75/90 %; only 2.4 %
of val candidates have <= 3. Items: q~ = (n_j q_j + kappa mu_j)/(n_j + kappa), mu_j = similarity-weighted mean of the
20 nearest items in exposure space (mean top-20 cos 0.81). Users: p~ = (m_u p_u + kappa B e_u)/(m_u + kappa), B = ridge
from the 23-dim exposure profile to the L1 user vector on users with >= 20 positives.

| variant | within | events with a <= 3-click candidate | events of users with < 20 positives | rho vs unshrunk |
|---|---|---|---|---|
| L1 cos, kappa 0 | 0.7806 | 0.7713 | 0.7660 | 1.000 |
| L1 items kappa 1 / 3 / 10 / 30 | 0.7806 / 0.7777 / 0.7667 / 0.7441 | 0.7728 / 0.7683 / 0.7543 / 0.7310 | | 0.977 / 0.940 / 0.860 / 0.745 |
| L1 users kappa 3 / 10 / 30 (**R^2 of e_u -> p_u = -0.14**) | 0.7780 / 0.7690 / 0.7471 | | 0.7622 / 0.7489 / 0.7173 | 0.969 / 0.915 / 0.807 |
| prod8 items kappa 1 / 3 / 10 | 0.7907 / 0.7905 / 0.7856 | 0.7856 / 0.7851 / 0.7788 | | 0.996 / 0.986 / 0.943 |
| prod K14 items kappa 3 -> sphere8 | 0.7903 | 0.7849 | | 0.982 |

Null everywhere; the user-side R^2 is negative, i.e. what a user is shown says nothing about the direction of their
taste vector. This settles a question from the literature scan: the exposure block's +0.0018 (family) / +0.0067
(l15 head) is an attention/typicality channel (P(click | shown) is higher for items typical of the user's slates),
not a taste prior. Consequences: (a) no exposure-informed prior for cold items or users exists in this data; (b) the
remaining item-side variance can only be reduced by more clicks (eval has 1.75x day-4's) or by averaging estimators of
the same basin inside one head, not by borrowing strength from impressions.

---

## 2. Answers

**Q1. Why L1 decorrelates where SVD-init fine-tunes don't; what else shares the property.** Both the production
fine-tune (softmax over the shown slate) and L1 are conditional-on-exposure losses. The fine-tune is 8-16 SGD epochs at
lr 0.003 from the click-only normalised SVD and stays in that init's basin (rho 0.97 to its init; A1/A2/A4 grid);
the init is an *unconditional* co-click geometry, which confounds taste with co-exposure (items shown to the same group
look alike). L1's 20 exact ALS sweeps reach the optimum of the conditional loss: items co-shown but not co-clicked are
pushed apart by the explicit -0.3 skips, so the geometry is taste-given-exposure (random-init L1 reaches 0.785 at rho
0.82, so the loss, not the init, sets the basin). Every other conditional loss I tried lands in the *same* information
but with more variance (1a): logistic, residualised, IPW, c_u-weighted. Estimators I did not run and why: tensor
user x item x time (11 clicks per item cannot be split by day; recency is dead, Q8/round 3), co-training on disjoint
halves (two noisy copies of one basin: the L6 bag is dead), skip-matrix-only factorisation (skips are 83 % of the
cells already; dropping clicks removes the only +1 anchor), user-side variants (L13: U~P 0.976, the user estimator
does not set the basin). There is no third basin among factorisations of this data; the three populations (click
co-occurrence, observed cells, impressions) are all in the kept set.

**Q2. More information per click.** Tested and null: EB shrinkage of items or users toward the exposure neighbourhood
(1c). Already done by the team: history clicks in the fit (58 % of positives), no-click slates as skips (L14 b0 split),
TARGETS=all frames, eval histories in the final fit. Not worth running: warm-starting cutoffs (ALS is deterministic
to its fixed point; a warm start reproduces the cold solution), a single time-masked fit (the only extra data would be
the target period's own labels: the leaky rows of round 3), semi-supervised use of eval slates (slates carry no taste
information: R^2 -0.14), multi-task heads (event aggregates and the 11-way MNL head are in; GBDT~MNL rho 0.96). What
remains is variance reduction inside one head of the same basin, which is cheap on the box and is idea 2 below.

**Q3. Choice-set confounding.** Absorbed (1b): the exposure block is the propensity control; the conditional
estimators are consistent; IPW hurts (-0.0064 within, rho 0.895). Nothing to build.

---

## 3. Ranked ideas for the server (honest expected values)

1. **Stop the factor-sibling grid (saves box time).** No logistic / residual / IPW / c_u-weighted lineages, no EB
   priors: all measured below L1 or identical to it (1a, 1c). Anything else fitted on the observed cells will gate at
   +0.0000 against pool + l15_l14xm (L17: zero headroom along L1's direction; new directions found today are all weak).
2. **Variance reduction inside the kept l15_l14 head (+0.00005 to +0.00015, P 0.6).** Mechanism: the only above-noise
   gain came from this head; its own seed noise is of the order of the keep bar (a same-recipe re-seed passes at
   +0.00006). Build: rerun JOB-magpie-22's `l15_l14xm` arm with the L14 b0 columns computed from a 3-fit average
   (K16 / K24 / K32 signed ALS at each cutoff, each projected to sphere-8 and Procrustes-aligned to the K24 one before
   averaging the *columns*, not the vectors; L23 showed vector averages collapse to the anchor, so average the per-fit
   `cosf`/`dotf`/`hmean_cos` columns and keep the per-fit `cosf` as extra columns) and NSEED 12 / MNL_SEEDS 4 in the
   head. Gate against pool + kept with `l15_l14xm` OUT of the base (it replaces it, like the nob0 gate). Cost: 3x the
   L14 column step, 3x the head; 1-2 h at CP=4.
3. **Honest final pick + Adarsh joint, not a new file (+0.0003 to +0.0005 already banked).** L19's rule (pick by honest
   nested val, carry 1.0x) and J8's joint are the realised gains of the day; spend the remaining hours making the joint
   reproducible (rgxe/rggen val + eval files, md5, manifest) and running the L19 paired bootstrap on box_r7joint_refit
   vs the autokeep file, so the last upload is chosen by a written rule.
4. (Low) Logistic MF *tuned* (LAM grid 1-30, w_skip 0.1-1, 16 sweeps) as a column block inside the l15 head rather
   than as a lineage: raw cos 0.761 at rho 0.82-0.84 vs L1 means ~5 % new variance; expected +0.0000 to +0.00005.
   Only if the box is otherwise idle. Script: `pretest.py` function `logistic_mf` (IRLS-ALS, same normal-equation trick
   as `mg_l1_sals.py`; 10 s per sweep at 6 threads) dropped into `mg_l15` as a column builder.

Not worth building (today's numbers): IPW taste fits, residualised ALS, EB priors from exposure, c_u skip weights,
tensor/time factorisations, co-training halves, skip-only factors, anything listed dead in box/RESULTS.md, Adarsh's
RESULTS.md (Q5-Q50, H1-H5) or LOOP_CLAIMS (L2/L3/L6/L8/L9/L11/L12/L13/L20/L23, wasabi W1-W20, feinmaster F4).
