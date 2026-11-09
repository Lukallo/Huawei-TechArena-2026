# Round 5, angle 3: estimation theory for low-rank MNL with vectors on a sphere (30 Oct 2026)

Where the loss is, from our own twin (`docs/PROBE_TRANSFORMER.md` §8, `twin_swap.py data/twin_b6`): within-event taste AUC
is 0.901 with true U and V, 0.862 with estimated V (items cost 0.039), 0.853 with estimated U (users cost 0.048) and 0.808
with both estimated. Median item cos to truth is 0.872 (0.822 for items with < 15 clicks). So any estimator lever has to
raise these cosines, or use their uncertainty better.

## Candidates from the literature

### A. Nuclear-norm low-rank MNL (Kallus & Udell 2016)
- Source: https://arxiv.org/abs/1509.05113 (read: abstract). Model: per-user MNL with parameters that share a low-rank
  structure. Estimator: nuclear-norm-regularised MLE, with factored gradient descent at fixed rank.
- On this generator: the rank is known (8) and our sphere fit is already a fixed-rank MNL MLE (within-slate softmax
  fine-tune). The nuclear-norm relaxation helps when the rank is unknown or the signal is spread across many weak
  directions. Here the generator has exactly 8 directions. **Expected gain ≈ 0** (inferred). It is also close to the closed
  "end-to-end joint MLE".

### B. James-Stein or empirical-Bayes shrinkage of item directions on the sphere
- Sources (search snippets, not opened): Sengupta & Maitra (1998) show the MLE is admissible and best equivariant for
  jointly estimating several vMF mean directions. Healy & Kim give non-parametric empirical Bayes for directional data and
  note that the prior is only recoverable when κ is large.
- On this generator: item vectors are about **uniform** on S⁷, so there is no common direction to shrink towards.
  Shrinking a direction towards a uniform prior changes only the confidence (κ), not the direction. Our POST_ITEM
  shrinkage and posterior-temperature tests already covered the κ part, and both are closed. **Expected gain ≈ 0** (inferred
  from the admissibility result and the uniform prior).

### C. Posterior-predictive integration of item uncertainty (Lu, Ie & Sha 2020)
- Source: https://arxiv.org/abs/2006.07584 (read: abstract). Closed-form E[softmax] under Gaussian logits. The simplest form
  is an adaptive, per-logit temperature (search summary; mf0 formula not opened).
- On this generator: this is the one Bayes-correct place where item uncertainty should enter, because
  E[softmax(βuᵀv)] ≠ softmax(βuᵀE[v]) and β is about 5–7. It is the same thing as H9 in `docs/RESEARCH_ROUND4.md`
  ("posterior-predictive item vectors", not tested). Our POST_ITEM shrinkage used one reliability function of click count.
  Mean-field instead uses per-(user, candidate) variance: Var(uᵀv) = uᵀΣ_v u, where Σ_v is the item's own posterior
  covariance, for example from the Hessian of the within-slate softmax. That is anisotropic, so it is not covered by "shrink v by A8(n)".
- Cheap test (≤30 min): take Σ_v from the Hessian of the within-slate softmax at the fitted V, a diagonal 8×8 block per
  item. Score with logit/√(1 + π/8 · β²·uᵀΣ_v u) inside the MNL. Look at VAL_DAY=4 within-AUC and global AUC against the
  current posterior score.
- **Expected gain 0 to +0.0004, P ≈ 0.2.** The closed POST_ITEM shrinkage is the isotropic version of this and gave about 0.

### D. Errors-in-variables weighting of history items in the user estimate (our own idea, outside framing)
- No published method was found for weighting a user's Rocchio or vMF taste by the reliability of each item vector.
  The search returned only MF-instability papers, e.g. https://arxiv.org/pdf/2104.05796 (search snippet).
- **Tested here and falsified** (`r5_eiv.py`, VAL_DAY=6 cache, 35 s, < 2 GB). Within-event AUC: baseline 0.81435;
  weights n/(n+2) 0.81429; n/(n+5) 0.81401; n/(n+10) 0.81346; n/(n+20) 0.81289. Down-weighting rarely clicked items throws
  away real taste evidence. Their noise averages out in the mean, and a click on a rare item is still informative. **Closed.**

### E. Spectral / rank-centrality choice estimators
- These are aggregate (non-personalised) ranking estimators. We have no item bias and personalised utilities, so they don't
  apply (inferred). Not opened.

## Bottom line
Outside estimation theory gives no new estimator that should beat a fixed-rank MNL MLE on the sphere with a uniform prior.
The remaining Bayes-correct lever is C (anisotropic predictive integration, which is H9). It is internal and has a low
prior after POST_ITEM gave 0.
