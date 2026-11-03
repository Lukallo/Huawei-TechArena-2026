# Research backlog (Marsellus keeps magpie / osprey / laptop agents busy from this list; top = next)

Rule (Luka, 3 Nov): research runs NON-STOP. When a researcher reports, it gets the next item at once.
Mark items `[running: who]`, `[dead: one-line result]` or `[pass: ...]`. Add new ideas at the right priority.

## Running
- R10 swap combo (box2): every R10 twin swapped into combo10 at once [dead: +0.00002 (2/4) over combo10bag4; R10 closed]
- R16 bootstrap posterior averaging of the taste fit, scoring by the mean over B=16-32 refits [dead: Poisson AND Exp(1) WLB bags x16 are both worse than the single R10 fit (NLL -0.00207 vs -0.00235); the curve flattens at M=8]
- R17 item-uncertainty scoring [dead: flat; the pipeline already integrates item uncertainty via POST_ITEM A8(2*clicks); swapping in skips or CTR-smoothed precision changes nothing]
- L1 literature: sparse MNL-MF estimators [pass: report in; #1 = WLB Exp(1) weights → R16 tips, #2 = full-Bayes HMC → R23, #3 vMF predictive (already in the pipeline), #4 warm-up q_u denominator (= R10), #5 cross-fitting (our frames are already out-of-sample)]
- R19+R20 per-item adaptive mixing / split-half reliability [dead: all arms within ±0.00005 of the J46 global 0.65; three-view avg (sphfit + 2 sALS) -0.0009, under the bar]
- R25 R18 + estimator views [PASS on NLL: post-hoc V = unit(0.65 R18g + 0.0875 align(sALS16) + 0.2625 align(l1PQ)) = R6 NLL 1.72833 vs R18g 1.73109 (-0.00276, both folds), within 0.79790; box/r25_*.py; the twin-trained-mixer variant is weaker/noisy → fast lane + finals]

## Next (in priority order)
- **R45 REAL-DATA POSTERIOR SAMPLING (top priority)** [running: box4 C4 chain+score (mg_r45_score.py, bar +0.0010), pre-staged chains box1 c1-c3, box3 c5-c6, box4 c7 (EVAL=1 copy); magpie offline since 11:43]: R23b CLEAN on one twin: posterior predictive with ESTIMATED params = **+0.0050 global / +0.0050 within over the full sphfit control** (A−C +0.0078; parameter oracle only +0.0004; Laplace = 0, so the posterior is non-Gaussian and needs sampling). Step 1: Langevin on REAL data at C4 → posterior-predictive taste cols → light recipe / R6 harness vs R25. Step 2: if positive, d1-7 in parallel across boxes → PP column files joined like the L1/L14 cols → family + MNL-net twins → combo15.
- **R42 train/fit overlap audit** [done magpie 11:12: no per-frame overlap; only ~10 global posterior constants fitted on val-period labels (slight val optimism, no eval leak); not worth a rebuild]: does any head's training rows sit inside its vectors' fit window (in-sample vectors inflate beta, flip gamma)?
- **R40 SWAP MAP: R25 twins for EVERY combo member that reads the item vectors** [done: map posted 10:57; twins running on box2-5/osprey → combo14; R44: only the MNL nets' R25 gains count]: the swap route is what pays (combo13 = 4 swaps, +0.00011). List each combo10bag4 member's dependence on sphfit/FT vectors (directly, or via G6 / MNL-x caches), assign R25 twins (magpie: mg_l1b / mg_l14 heads; box2: l15 / j18; box3/box4: mnlx nets), and post the table.
- **R38 MARGINAL-ML ITEMS (Bock-Aitkin, IRT)** [parked: died with the laptop; low prior; re-queue only if a box is idle and R45 fails]: estimate v by maximising Σ_u log ∫ Π MNL(u,v) dπ(u) (128 quasi-MC sphere points per user, importance-reweighted), i.e. users integrated out instead of point-fitted (Neyman-Scott bias at ~20 clicks/user); then score users by EAP. Twin cos-to-truth vs sphfit/R10 first, then the R18 mixer on top → R6 harness.
- **R39 scalar attenuation** [dead: held-out beta ~2x attenuated (3.6 vs 6.8) = prediction-optimal; only in-sample fits inflate it → R42]: are the MNL nets' / harness's fitted b, g, c distorted by the noise in û·v̂? On the twin: fitted vs true scalars (magpie saw b 8.15 vs 6.82: over, not under), grid-scale the taste term on val. GBDT heads absorb this, so it's only relevant for the MNL nets.
(Round-3 sweep: BLUP/credibility/Fay-Herriot/Wiener/JS/Massey/Glicko/WLE = ridge or precision shrinkage in disguise (dead); XD deconvolution prior = R33; selection index ≈ R18 linear; triple-goal ≈ calibration; Firth c_u low.)
- **R36 BLOCK-LAPLACE / ANALYTIC PREDICTIVE** [dead on magpie's twin: Laplace predictive 0.83341-0.83367 vs full sphfit 0.83436; R23 itself UNCONFIRMED: box4's control is 0.004 off magpie's, rescoring vs V= on box4's twin pending; NOTE R23's +0.006 was vs a raw-cos control; vs the production-like shrunk score (t_sw / POST_ITEM analogue) it is +0.0014 global / +0.0012 within]: at MAP, draw u ~ N(û, H_u⁻¹), v ~ N(v̂, H_v⁻¹) (8x8 Fisher per user/item), 100 draws, average P; and the analytic exp(μ + s²/2). Twin first (vs R23's Langevin +0.006), then real. A cheap route to posterior-predictive gains for EVERY ensemble member.
- **R46 PP on top of an R25-quality point** [folded into R45: mg_r45_score.py's POINT(R25) vs POINT+PP arm answers it on real data directly]
- **R37 posterior temperature + multi-chain + S^7 sampling + sampled c_u** [running: box1 at C4 after its c1-c3 chains: SEED=1 second chain (multi-chain) and NOISE=0.707 (T=0.5, cold; noise scale = sqrt(T)); scored with mg_r45_score.py vs the single-chain T=1 arm]: from the web sweep (Wenzel 2020, cSG-MCMC, Byrne & Girolami).
(Web sweep 3 Nov: AMP not practical (dense-regime theory); Vulcano EM / nonparametric choice / competition winners → nothing for a correctly specified MNL.)
- **R23b CLEAN posterior-predictive test** [running: magpie on box4]: R23 on the twin gave +0.0061 global over sphfit with TRUE params fixed; arms A (all estimated), B (MAP with true params), C (MAP estimated). If A−C ≥ +0.002 → Langevin posterior sampling on REAL data → posterior-predictive taste columns.
- **R32 repeat-click responsibility** [dead: sALS cells are already deduped; R18 features with repeat weight W: W=1 is optimal (0.703 +0.00018, 0 +0.00155)]: in the item evidence (R10 fit / R18 features / sALS), weight repeat-item clicks by the taste share exp(s)/(exp(s)+e^g·...) so the repeat bonus isn't counted as taste; the repeat set is seeded by warm-ups.
- **R33 empirical-Bayes prior** [dead: item vectors are indistinguishable from uniform on S^7 (eigenvalues, k-means inertia, resultant length all = uniform)]: is the real item-vector distribution non-uniform on S^7? (eigenvalues of E[vv^T], k-means inertia vs matched-noise uniform on 40+-click items). If yes: a vMF-mixture prior for low-count items and/or retrain the R18 mixer on a twin with that prior.
- **R34 lapse / 3PL** [dead: no excess at ranks 8-10 (obs/exp 0.93-0.95); fitted eps 0-0.006 is worse]: excess true clicks at within-slate ranks 8-10 vs the model's own predicted rank histogram; if present, fit eps and re-estimate items with lapse responsibilities.
- **R35 precision-matrix fusion** [dead: -0.0003 over the R25 scalar on the stand-in]: per-item 8x8 Fisher (ALS) + the twin-regressed net residual precision → matrix-weighted average instead of R25's scalar 0.65.
(Curriculum sweep 3 Nov: #1 missing-slate warm-ups = R10 (done); #7 position = dead (flat slot CTR); #5 anisotropic Laplace ~ R17 (weak); #8 spectral MoM low prior.)
- **R30 R25 robustness** [PASS: day 3 R25 -0.00607 vs R18g -0.00214 (gain holds, bigger); shipped weights w.65 s.25 ≈ optimal at both cuts (w.6 ties); SKW adds nothing → keep the R25 recipe as is]
- **R31 improve the sALS views themselves** [dead: (a) pseudo-choices = skip re-weighting only; (b) R18-mixing the views HURTS R25 by +0.001 (kills their diversity)]: R10-style warm-up pseudo-choices and/or the R18 mixer applied to the sALS16 / l1PQ fits before averaging; score R25' on the R6 harness at days 3 and 4
- **R28 more averaging views** [dead: 35 views (sALS/PQ variants, WALS, FT, sphfit K, MF, spectral, PPMI); best = seed-averaged R25 components -0.00011; averaging is saturated → needs an independently strong estimator]
- **R27 R18 v2** [small pass: multi-seed (3 twins) mixer real NLL 1.73058 vs 1.73084; 2nd pass dead; box1 has the _r18msb1 vectors for d1-7]: train the item mixer on the twin with a CHOICE-NLL loss (true users, true b/g/c) instead of cos; richer invariants / small MLP; train over 2-3 twin seeds (avoid twin overfit); optionally 2 refinement passes (re-pool the evidence with the new V). Don't overlap R25 (laptop agent: extra estimator views).
- **R26 USER-SIDE R18 mixer** [dead-ish: twin cos +0.0010, real NLL small, likely absorbed]: the same twin-trained equivariant mixer for USERS: views = Rocchio mean of the clicked items (R18 V), skipped-item means split by event type, warm-up vs in-window click means, the exposure-profile vector; invariants = counts, recency, pairwise cos; target = true u. Apply to real → R6 harness (users are form (a)) → fast lane.
1. **R18 AMORTISED ESTIMATOR TRAINED ON THE TWIN.** [absorbed as a single add: K24 family 0.81609 (+0.0014 alone), +0.00029 vs pool+kept, +0.00000 (3/4) over combo10bag4; SWAP-ALL test pending on box2 (needs box5 K16/K20/J40d + osprey J26 R18 twins)] The twin matches real data (R1), and there the truth is known. Train a
   net that maps an item's raw evidence (clicker user vectors, skipper vectors in clicked / no-click events, counts,
   exposure group, warm-up clickers) to its TRUE vector, with loss = cos to truth or the choice NLL under true users.
   Same for users. Apply the trained net to real evidence → new U/V → R6 harness → item2cols fast lane. Supervised
   denoising beats hand-made MAP if the twin is faithful.
0. **R23 TWIN BAYES CEILING AT OUR DATA VOLUME** [moved to box4 (the laptop chain was killed by the memory reaper at 2500/3000; interim: posterior wide, cos 0.684 still rising vs sphfit 0.757)]: full-posterior MALA/HMC over U, V on the twin with the true b, g, c; posterior-predictive scoring. If it's ≤ +0.002 over sphfit, estimator work is exhausted.
2. **R19 per-item adaptive estimator mixing:** [running: laptop agent, with R20] J46 mixed sphfit / sALS with one global weight 0.65. Fit the weight as a
   function of the item's evidence (clicks, skips, warm-up share), cross-fitted (or learned on the twin).
3. **R20 split-half reliability shrinkage (noise2noise):** split each item's events into 2 halves, fit 2 vectors, and use
   cos(v_a, v_b) as a per-item reliability; shrink toward the exposure-group / popularity prior by that reliability.
4. **R21 spectral / method-of-moments MNL** (Luce spectral ranking, tensor MoM) as a decorrelated item estimator, then
   averaged with sphfit (the averaging axis is the only one that has paid).
5. **R22 exposure-propensity-weighted skips:** [dead: SKW+offset through R18 = -0.0003 over R18g, under the -0.001 bar] skips of items unlikely to be shown carry more information (IPW over the
   sampler mix) in the R10 fit.
6. Whatever L1 (literature) ranks top.

## Dead today (don't re-propose)
R24 kitchen sink: 66 near-miss members added at once = +0.00002 over combo10bag4 (small gains do NOT add up).
R1 twin fidelity, R4 single LGB, R5 dims, R6 user forms, R7 drift, R8 item variants (EM / sharpness / 16-D), R9 delay,
R12 (realistic ceiling ~0.8340), R13 transitions, R14 small deltas, R15 simulator ID / boredom; laptop audits (no leaks,
blend scaling optimal); R10 single-member additions absorbed.
