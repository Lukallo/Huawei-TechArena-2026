# Count every re-click, and let it explain away taste

The largest remaining structural gain is probably the repeat term, not more joint vMF machinery. Our measured repeat odds rise almost exactly in proportion to the number of prior clicks: log-odds −1.01 at one prior click, −0.32 at two and +0.28 at three or more. Odds proportional to n predict steps of +0.69 and about +0.56, and we measure **+0.69 and +0.60**. Yet the model still uses a single indicator, γ·1[in last 20], refitted at **γ = 0.322**. The published re-consumption models we reviewed all sum a contribution from each past occurrence, so a count effect is built in rather than added as a separate term ([Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf); [Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)). The raw steps are confounded with taste, so the first job is a non-parametric conditional-logit fit of the count dummies on top of the current Bayesian predictive. Only that fit can tell γ·n, γ·log(1+n), a decayed count and a satiating form apart. The repeat term and the user posterior also have to be fitted together, because they compete for the same clicks. Under the exact MNL gradient, a click on an item that already carried a repeat bonus is weaker evidence of taste. Its weight is (1 − p_i), not 1, and the probability-weighted skip update that took v16 to **0.823582 (1st place)** depends on the same p_k. Our leaderboard results set the ranking. Changes to the Bayesian structure transferred about 86% of their validation gain (v14 0.823090 → v16 0.823582). The LightGBM `init_score` backbone did not transfer (v15 0.822868). Two item-side changes, the exact joint vMF predictive (+0.00015 validation) and counting impressions as item evidence (no gain), show that the item side is close to saturated. That leaves the remaining work in three places: the shape of the repeat term, the explaining-away correction, and the user-side curvature.

## Raw repeat odds track the count, but taste is entangled

The measured CTRs, converted to single-candidate log-odds, show a clear count gradient and a weak time gradient. The table below is computed from our numbers. The last column gives the step predicted if odds are proportional to n, i.e. if the utility is log n.

| Group | CTR | Log-odds | Measured step | Step if odds ∝ n |
|---|---|---|---|---|
| Non-repeat | 0.057 | −2.81 | | |
| n = 1 | 0.267 | −1.01 | | |
| n = 2 | 0.420 | −0.32 | +0.69 | log 2 = +0.69 |
| n ≥ 3 | 0.569 | +0.28 | +0.60 | log(3.5/2) ≈ +0.56 (assuming mean n ≈ 3.5) |
| Last click 0–24h | 0.336 | −0.68 | | |
| 1–3 days | 0.318 | −0.76 | | |
| 3–7 days | 0.303 | −0.83 | | |
| > 7 days | 0.267 | −1.01 | −0.33 vs 0–24h | |

Three things follow. First, **most of the raw repeat lift is taste, not bonus**. The raw gap between non-repeat and n = 1 is 1.8 log-odds, but the fitted indicator is only 0.322, an odds ratio of 1.38. The Bayesian posterior predictive already explains the rest, because each history click pulls the user's vMF mean towards that item. Second, the count gradient is too steep and too regular to be pure taste. Under a static u·v, a second click on the same item adds one more βv to the user's natural parameter, which raises that item's predictive by a diminishing amount. It should not double the odds. Third, the **time effect is mild and could be entirely a count or position artefact**. Older last clicks tend to belong to items with fewer occurrences in the 20-click buffer. The decay must therefore be measured with n held fixed.

The literature gives the menu of forms. Anderson et al.'s copy model makes the probability of re-consuming an item proportional to a sum of recency weights over its past occurrences. The authors explicitly tested and rejected both super-linear (habit) and sub-linear (boredom) interaction between repetitions ([Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)). Their weights decay as a power law in position lag with an exponential cutoff. Three parameters give a likelihood "nearly identical" to fully free weights. **Recency-only models reached 0.88–0.99 of the full model's log-likelihood**, quality-only models 0.41–0.92 ([Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)). Benson et al. multiplied a position-lag weight, an item-quality factor and an elapsed-time factor T(t_i − t_j). Position lag accounted for most of the likelihood, and elapsed time added more than quality did ([Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)). Hawkes-style recommenders add Σ_j φ(t − t_j) with an exponential kernel to a base collaborative-filtering intensity ([Rizoiu et al.](https://arxiv.org/pdf/1708.06401); [SLRC](https://unpaywall.org/10.1145%2F3308558.3313594)). RepeatNet's repeat mode sums attention over every position where the item occurs, so its mass also grows with the count ([RepeatNet](https://ar5iv.labs.arxiv.org/html/1812.02646)). Ex2Vec adds an inverted U, in which interest rises with the first exposures and then declines ([Ex2Vec](https://arxiv.org/pdf/2311.10635)).

Copy and intensity models live in probability space. To put them inside our softmax with an outside option, each form becomes a utility term R(H_u(t), i) added to β⟨u, v_i⟩. H_u(t) is the 20-click buffer before the event, n_i is the item's count in it, Δ_j is the age of occurrence j and pos_j is its buffer position (1 = most recent).

| Form | Utility term R | What it would mean in a generator | Prior plausibility for a hand-written simulator |
|---|---|---|---|
| F1 Count | γ·n_i | "bonus per copy in history" | High: one line of code |
| F2 Log-intensity | log(1 + γ·n_i) or log(1 + γ·Σ_j k(Δ_j)) | Sampling weight exp(βu·v)·(1 + excitation), i.e. the exact MNL form of a Hawkes or copy generator | High. The raw "odds ∝ n" pattern is its large-γ limit |
| F3 Decayed count | γ·Σ_j exp(−Δ_j/τ) | Hawkes or ACT-R recency-weighted frequency | Medium. The mild decay implies τ of days to weeks |
| F4 Indicator + freshness | γ·1[n_i > 0] + δ·f(Δ_last) | "in history" flag plus a recency term | Medium. It is our current model with δ = 0 |
| F5 Position weights | Σ_j w(pos_j), w decreasing | Direct copy of the Anderson model | Low-medium |
| F6 Satiation | γ₁n − γ₂n² | Boredom | Low. The raw data show no downturn up to n ≥ 3 |
| F7 Repeat/explore mixture | P = π·P_rep + (1 − π)·P_MNL | RepeatNet or Benson's novelty model | Low, because it breaks the MNL structure our fit supports |

The ranking of generator plausibility is our judgement. No source describes how synthetic CTR benchmarks implement repeat bonuses.

## Eight tests separate count, decay and indicator generators

Every test below must be run **with the current Bayesian predictive as the base utility**: the exact joint vMF numerator, probability-weighted skips, β = 4.71, item scale 2.25, c = 2.79. Raw CTR tables cannot separate the repeat bonus from taste, because the posterior already gives repeat items most of their lift. With u, v and the predictive held fixed, the MNL log-likelihood is concave in any R that is linear in its parameters. Each test is therefore a small, fast, convex fit over the 690k slates. Kernel parameters such as τ can be profiled on a grid, as Benson et al. did for their time bins ([Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)).

**T1, the non-parametric count curve, is the decisive first test.** Fit U = log E[e^{βu·v}] + Σ_k γ_k·1[n_i = k], with dummies for k = 1…6+ and the outside option at c. The shape of γ_k against k identifies the form:

| Shape of γ_k | Form indicated |
|---|---|
| Flat | Indicator (F4) |
| Linear | Count (F1) |
| Roughly log-linear (γ₂ − γ₁ ≈ log 2 × scale) | Log-intensity (F2) |
| Turns down at high k | Satiation (F6) |

**T2, within-pair fixed effects, removes taste completely.** It relies on the generator's u·v being static, which our fitted model assumes. Restrict to (user, item) pairs shown at several events with different n or Δ. Fit a conditional logit with a pair intercept and the log-sum of the other candidates' utilities as an offset. The n effect is identified only from pairs whose count rose between showings.

**T3, sum against latest, separates decayed count from indicator plus freshness.** Among items with n = 2, regress the repeat log-odds on both the latest age Δ₁ and the older age Δ₂. F3 predicts that Δ₂ matters, F4 that only Δ₁ matters, and F1 that neither does.

**T4, time against position, asks which clock the generator uses.** Buffer position and elapsed time decouple across users with different click rates. Add pos_last and Δ_last bins jointly and compare the change in log-likelihood from each one given the other. A synthetic generator almost certainly uses one clock, so the other should add about zero.

**T5, an IIA test, checks MNL against a mixture.** Under an additive-utility MNL, P(click any repeat) rises in a predictable log-sum way as the slate carries 1, 2 or 3+ repeat candidates, and the no-click share falls with it. Under a repeat/explore mixture, the total repeat mass stays near π whatever the number of repeat candidates.

**T6, the window boundary, separates buffer generators from time generators.** If complete click logs can be rebuilt, check whether items that just left the 20-click buffer keep any bonus. A cliff indicates a buffer-based generator. A smooth tail indicates elapsed-time decay over the whole history.

**T7, odds-ratio constancy, separates utility-space from probability-space bonuses.** Compare repeat odds ratios, not CTR ratios, across deciles of the predictive. An additive utility keeps the odds ratio constant. A probability-space bonus or a mixture shrinks it at high u·v.

**T8, model selection, closes the loop.** Fit F1–F6 as competing MNLs on the same events and compare held-out log-likelihood or BIC. A true generator form usually wins by a clear BIC margin and leaves flat residuals in T1–T3.

The tests also give a free calibration check. Under the uniform prior at β = 4.71, one candidate's expected e^{βu·v} is Γ(4)(β/2)^(−3) I₃(β) ≈ 3.45. With c = 2.79 and no repeat term, that implies a no-click share of **32%**, while the observed share is **37%**. Repeat bonuses add click mass and so widen this gap. The item scale must therefore be absorbing mass that a misspecified repeat term moves. A correctly shaped R should let the jointly refitted c and item scale move in the direction that closes the gap. If they do not, the form is still wrong.

## The repeat bonus explains away part of each history click

This is where the repeat term and the vMF posteriors meet, and it is the most concrete new update equation in this report. For one slate s of user i, with candidates k, outside option 0 and utilities η_sk = β u·v_k + R_sk, the exact gradient of the MNL log-likelihood with respect to u is

**∇_u log p(y_s) = β ( Σ_k y_sk v_k − Σ_k p_sk v_k )**

The second sum runs over **all** candidates, including the clicked one. A click on item j therefore contributes **β(1 − p_sj)v_j**, and every skipped item contributes −β p_sk v_k. A no-click event contributes −β Σ_k p_sk v_k, which pushes the user away from everything shown. The v16 update implements the skip part, and its convergence in one iteration shows that the mean is already at its fixed point. Two refinements follow directly from the formula.

First, **R enters every p_sk**. A skipped repeat item with n = 3 has a high predicted probability, so under the true count form it should repel u more strongly than the indicator form implies. Correcting R therefore changes the skip update for exactly the users whose history overlaps their slates. Under the current indicator, every skipped repeat item gets the same bonus whatever its count.

Second, **history clicks should be discounted by their own predicted probability**. History clicks have no observed slate, so the pipeline treats each one as a conjugate +βv term. That is justified when the unseen slate is roughly isotropic and Z(u) is nearly constant (our derivation). The same isotropy argument applied to the exact gradient leaves the clicked item's own term: the contribution is β(1 − p̂_h)v_h, where p̂_h is the click's expected probability given the repeat state at that time. Our measured CTRs make the size concrete. A novel click has p̂ near 0.06, so its weight is about 0.94. A re-click with two earlier copies has p̂ near 0.42, so its weight is about 0.58. The current pipeline treats a third click on the same item as almost as much taste evidence as a first click. Under the MNL it is much less, because the bonus explains most of it away. This over-concentrates κ_u on repeated items and partly duplicates the bonus. That duplication is the probable reason the fitted γ (0.322) sits so far below the raw lift. The fix is one weight per history click, computed from the current R. It should then be refitted jointly with γ, because the two now trade off cleanly instead of fighting.

The user-side concentration is the other gap the gradient leaves. The natural-parameter rule vMF(b/|b|, |b|) ignores curvature. A tangent-space Laplace step adds it (our derivation, standard Riemannian Laplace but not taken from a cited source). Take b_i = β Σ_s V_sᵀ(y_s − p_s) + β² H_i û + β Σ_hist (1 − p̂_h) E[v_h], where H_i = Σ_s V_sᵀ(diag(p_s) − p_s p_sᵀ)V_s is the exact softmax curvature with the outside option as a zero row of V_s. Set Λ_i = β² H_i. Maximise bᵀu − ½uᵀΛu on |u| = 1 by solving ‖(Λ + λI)⁻¹b‖ = 1 for λ, which takes one 8×8 eigendecomposition and a 1-D root. Then set **μ = (Λ + λI)⁻¹b and κ = λ + tr(PΛP)/7**, with P = I − μμᵀ. When Λ = 0 this reduces to the current rule. Fixed quadratic bounds such as Bohning's are cheaper but understate posterior variance ([Knowles & Minka 2011](https://proceedings.neurips.cc/paper/2011/file/5c936263f3428a40227908d5a3847c0b-Paper.pdf)). We recommend the exact curvature, plus a validation-tuned temper on κ as a hedge against mean-field overconfidence.

The item side has an exactly conjugate route, which is a useful reference even though our measurements say it adds little. Conditional on everything else, an item's vector enters only its own utility. The Holmes–Held construction then turns its slate likelihood into an exact binary logit with offset −C_sj, and Pólya–Gamma augmentation makes it Gaussian-form ([Polson, Scott & Windle 2013](https://arxiv.org/html/1205.0310v3)). The multinomial PG extension works only for such alternative-specific parameters, which is why the shared user vector needs the Laplace route instead ([Bansal et al. 2019](https://arxiv.org/pdf/1904.07688)). Write o_sj = R_sj − C_sj, with C_sj = log(e^c + Σ_{k≠j} e^{η̂_sk}), and ω̄_sj = tanh(ξ_sj/2)/(2ξ_sj), with ξ² = E[ψ²]. The item factor is then b_j = β Σ_s [y_sj − ½ − ω̄_sj o_sj] E[u_i(s)] + β Σ_hist (1 − p̂_h) E[u], and Λ_j = β² Σ_s ω̄_sj S_u. The same Laplace collapse turns it into a vMF. Our measurement that impressions-as-item-evidence gave no gain is consistent with items being near their information limit: about 138 impressions each, and point estimates at cosine 0.91 to truth on the synthetic twin. Alternating VB for factor models converges in under 10 sweeps and does not overfit. Its gain over MAP shrinks at low rank: 0.24% RMSE at rank 5, against 0.94% at rank 30 ([Lim & Teh 2007](https://www.stats.ox.ac.uk/~teh/research/bayesml/kddcup2007.pdf)). At d = 8 we are in the low-rank regime. MCMC over both sides gave larger gains, especially for infrequent users ([Salakhutdinov & Mnih 2008](https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf)). That points the remaining Bayesian budget at **sparse users**, not items.

## Why these changes should move global AUC more than LightGBM did

Global AUC compares rows across events, so it rewards getting the **level** of each candidate's probability right, not just its rank within the slate. Repeat candidates have five times the base CTR (0.30 against 0.057), so they supply a large share of positives. An indicator gives every repeat item the same bonus, which mis-ranks an n = 1 repeat in one event against an n = 3 repeat in another. That cross-event error is exactly what pooled AUC penalises. The explaining-away correction acts on the same axis: it lowers κ_u for users whose history is dominated by re-clicks, which redistributes probability between "some click" and "no click" at the event level. The 86% leaderboard transfer of structural Bayesian changes and the failure of the init_score backbone tell the same story. **Correct likelihood terms generalise; extra learned capacity on the same inputs does not.** One caveat: the trees may already partly learn a count effect if n_i is among their features. That makes F1–F3 features worth adding to LightGBM in any case, and also means the structural gain may transfer less than 86%.

| Rank | Change | Concrete form | Expected Δ validation | Expected Δ leaderboard | Basis |
|---|---|---|---|---|---|
| 1 | Shape the repeat term by T1/T8 | Winner of F1–F3, e.g. log(1 + γn) or γΣe^{−Δ/τ}; refit β, c, item scale jointly | +0.0003 to +0.0012 | +0.0003 to +0.001 | Raw odds ∝ n; copy and Hawkes literature; indicator still in use |
| 2 | Explaining-away weights on history clicks and the clicked candidate | (1 − p̂_h) per history click and (1 − p_sj) on clicked items, with p from the new R | +0.0002 to +0.0008 | +0.0002 to +0.0007 | Exact MNL gradient; same mechanism as the v16 skip win |
| 3 | Repeat features for LightGBM | n_i, Σe^{−Δ/τ}, Δ_last, pos_last, fitted R | +0.0001 to +0.0005 | +0.0001 to +0.0004 | Trees can use the levels directly; cheap |
| 4 | Exact-curvature Laplace κ for users, with temper | κ = λ + tr(PΛP)/7 | +0.0001 to +0.0004 | +0.0001 to +0.0003 | Sparse users carry most Bayesian gain ([BPMF](https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf)) |
| 5 | Keep the joint vMF predictive, refit after 1–2 | Gegenbauer series | +0.00015 (measured) | ≈ +0.0001 | Measured borderline |
| 6 | PG item sweep / full alternating VB | b_j, Λ_j above, 3–5 damped sweeps | ≈ 0 to +0.0002 | ≈ 0 | Impressions-as-evidence measured flat; low-rank VB gains small |
| 7 | Mixture or satiation forms | F6, F7 | ≈ 0 unless T1 or T5 says otherwise | ≈ 0 | Low prior for a simulator |

The ranges are our judgement, scaled from the v14 → v16 gain (+0.0005 leaderboard). None of the cited papers measures global AUC on single-click slates. The two re-consumption papers with full results report likelihood and recall gains, not AUC: 6–10 Recall@50 points from ReCODE's repeat module on music data ([ReCODE](https://arxiv.org/html/2405.16550v1)) and 1–3 points of MRR or Recall from RepeatNet ([RepeatNet](https://ar5iv.labs.arxiv.org/html/1812.02646)). They confirm that the repeat channel is first-order when repeats are common, but they do not size our gain.

## Prioritised experiments

Do not repeat these: the init_score backbone, impressions as item evidence, and more iterations of the probability-weighted skip loop (it has converged).

| # | Experiment | Cost | Go / no-go |
|---|---|---|---|
| 1 | Tabulate the distribution of n_i among test repeat candidates. Then run T1: count dummies k = 1…6+ on top of the v16 predictive, with c refitted | 1–2 hours | Go if γ_k is non-flat (γ₃₊ − γ₁ > 0.2). The shape picks F1, F2 or F6 |
| 2 | Run T3 and T4 (Δ₁ against Δ₂ at n = 2; time against position) and profile τ for F3 on a grid of 1 h to 60 d | 1–2 hours | Keep whichever clock adds held-out log-likelihood. If neither does, drop decay |
| 3 | Fit the T8 winner jointly with β, c and item scale in the full structural model; check that the implied no-click share moves towards 37% | half a day | Validation ≥ +0.0003 over v16 → submit |
| 4 | Add the explaining-away weights (1 − p̂_h) on history clicks and (1 − p_sj) on clicked candidates, using the new R; refit γ jointly | half a day | Validation ≥ +0.0002 on top of #3; the gain should concentrate on users with many re-clicks |
| 5 | Add n_i, Σe^{−Δ/τ}, Δ_last, pos_last and the fitted R as LightGBM features; paired comparison | 1 hour | ≥ +0.0002 paired |
| 6 | Exact-curvature Laplace κ_u with a tempering scalar; report AUC by user-click bucket | 2–3 hours | ≥ +0.0001, concentrated in sparse users; otherwise stop user-side work |
| 7 | Run T2 (within-pair fixed effects), T5 (IIA) and T6 (window cliff) as confirmation | half a day | Only if T1 or T8 is ambiguous, or T5 shows the repeat mass flat in the number of repeat candidates (then try F7) |
| 8 | Refit the joint vMF predictive after #3–#4, and run one PG item sweep as a final check | 2–3 hours | Keep only if ≥ +0.0002; otherwise the item side is closed |

## Conclusion

The repeat bonus and the user posterior are not separate modules. Each history click is shared between them, and the exact MNL gradient says how: the bonus claims a fraction p of the click, and only (1 − p) is evidence of taste. The low fitted γ, the steep raw count gradient and the borderline item-side gains fit one diagnosis: the model is crediting taste with what the generator attributes to repetition. Fixing that is a small set of convex fits and one weight per click, not a new inference engine.

The stopping rule follows from the same logic. If T1 comes back flat and the explaining-away weights add less than +0.0002, the generator's repeat term really is an indicator. Our structural model would then be essentially the generator, and the remaining effort belongs in leaderboard robustness, not further Bayesian refinement.
