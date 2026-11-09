# Repeat consumption / re-click models: parametric forms, discrimination tests, MNL embedding

Context: synthetic CTR data. Each event has 10 candidates, at most one click, and 37% of events have no click. History is the last 20 clicks with timestamps. The suspected generator is an MNL over beta*u.v (unit vectors in 8-D) plus a repeat term plus an outside option. Measured: repeat candidates have CTR 0.30 vs 0.057 for others. Repeat CTR by prior click count n is 0.267 (n=1), 0.420 (n=2), 0.569 (n>=3). By time since the last click it is 0.336 (<24h), 0.318 (1-3d), 0.303 (3-7d), 0.267 (>7d). The current structural model uses gamma*1[in last 20], with gamma ≈ 0.17-0.32.

## Q1. What functional forms do published re-consumption models use?

### Takeaway
Most of the literature uses one of two forms:
- **Additive "copy" form.** Each past occurrence of an item contributes a weight that depends on its recency, measured as a position lag or as elapsed time. The weights are summed, so frequency and recency come out of one formula.
- **Self-exciting (Hawkes) form.** A base CF score is added to a sum over past events of a time-decay kernel.

Recency, measured as position lag, is the strongest single factor. The weights follow a power law with an exponential cutoff in position. Satiation (an inverted U over repetitions) is a secondary refinement.

### Cited findings

**Anderson, Kumar, Tomkins, Vassilvitskii, "The dynamics of repeat consumption" (WWW 2014)**
- **Copy model.** The item consumed t steps ago is re-consumed "with a probability proportional to a function of t" — [Anderson et al. 2014 PDF](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)
- **Multiple past consumptions add linearly.** "the attractiveness of an item due to a series of historical consumptions is well-approximated by a linear combination of contributions from each past consumption, where each contribution depends only on the recency of the consumption." The paper explicitly considered and rejected super-linear (habit) and sub-linear (ennui) interaction — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)
- **Recency-only formula.** P(x_i = e) ∝ Σ_{j<i} 1[x_j = e]·w(i−j).
- **Hybrid formula.** P(x_i = e) = Σ_{j<i} 1[x_j = e]·w(i−j)·s(x_j) / Σ_{j<i} w(i−j)·s(x_j), where w are position-lag recency weights and s are item quality scores. The likelihood is fit only on repeat events, and the weights were learned over the previous 200 positions — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf); restated in [Benson et al. 2016, Eq. 2](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- **Shape of the weights.** The empirical w(t) "drops inverse polynomially in the number of intervening consumptions of other items up to a certain critical point, at which point the decay becomes exponential." That is a power law with exponential cutoff (PLECO), roughly w(x) ∝ (x+β)^(−α)·e^(−x/λ). Three parameters give likelihood "nearly identical" to pointwise weights — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)
- **PLECO fits (Table 3, text-extracted).** BRIGHTKITE 1.8 / 670 / 10; MAPCLICKS 1.42 / 1000 / 10; GPLUS 1.95 / 1250 / 7; WIKICLICKS 1.01 / 2222 / 5; YOUTUBE 1.16 / 2000 / 10. The column headers did not extract cleanly. They are most likely α (tail slope), 1/λ (cutoff scale, in positions) and a small offset. In randomly permuted sequences the weights are no longer power-law-shaped — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)
- **Log-likelihoods (Table 2), normalised so hybrid = 1.0.** Recency-only (uniform s, learned w) scores 0.936 / 0.877 / 0.989 / 0.945 / 0.962 on BRIGHTKITE / GPLUS / MAPCLICKS / WIKICLICKS / YOUTUBE. Quality-only (learned s, uniform w) scores 0.637 / 0.794 / 0.414 / 0.687 / 0.924, and popularity-only scores 0.375-0.636. Recency therefore dominates quality — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)
- **Weights are the same at every exposure level.** Weights estimated from only the first copy event (the second occurrence) are "largely identical" to those from all copy events, so the per-occurrence weight does not depend on prior exposure count — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)

**Benson, Kumar, Tomkins, "Modeling user consumption sequences" (WWW 2016)**
- **Three-stage generator:**
  1. A temporal model of inter-arrival times.
  2. A novelty model of repeat vs novel. This is a logistic regression on the user's repeat proclivity, the number of items consumed so far, whether the last few consumptions were repeats, and the time since the last consumption.
  3. A choice model. A novel item is drawn from a distribution; a repeat item is drawn from the history — [Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- **Time-aware copy model (Eq. 3).** Pr(x_i = e) = Σ_{j<i} 1[x_j=e]·w(i−j)·s(x_j)·T(t_i−t_j) / Σ_{j<i} w(i−j)·s(x_j)·T(t_i−t_j). This is the product of a position-lag factor, a quality factor and an elapsed-time factor. T is piecewise constant on exponentially spaced bins of 30·1.1^k seconds — [Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- **Which factor matters most.** Position-lag weights w "account for most of the likelihood in all datasets". Adding elapsed time T improves likelihood more than adding quality s ("when users consume is more predictive than what they consume") — [Benson et al. 2016, Table 6](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- **Repeat vs novel logistic regression (Table 5).** Accuracy is 0.68-0.96 across 8 datasets, e.g. LASTFM 0.859 and MAPCLICKS 0.677 — [Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- **Personalised weights.** The per-user double Pareto (3 parameters) captures over 75% of the available likelihood gain from fully non-parametric per-user weights, and essentially all of it on BRIGHTKITE. A global w already captures 80% of the possible likelihood on LASTFM — [Benson et al. 2016, Table 7](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- **Boredom is emergent.** "Boredom" (growing gaps before abandonment) and finite item lifetimes emerge from monotonically decreasing w without being planted (Lemma 5.2, Thm 5.4) — [Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)

**Hawkes / self-exciting models**
- **Standard Hawkes form.** λ(t) = μ + Σ_{t_j<t} φ(t−t_j), with the exponential kernel φ(x) = α·e^(−δx) — [Rizoiu et al., Hawkes tutorial](https://arxiv.org/pdf/1708.06401)
- **SLRC (Wang, Zhang, Ma, Liu, Ma, WWW 2019).** SLRC puts the Hawkes process into collaborative filtering. The base intensity is a CF score; the paper's comparison baseline uses BPR, per [Ex2Vec](https://arxiv.org/pdf/2311.10635). The item-specific kernel combines a short-term exponential and a life-time Gaussian, with learned item-specific weights — [SLRC abstract (unpaywall)](https://unpaywall.org/10.1145%2F3308558.3313594); [ReCODE describing SLRC](https://arxiv.org/html/2405.16550v1)
- **SLRC kernel (from memory, not verified).** The exact formula could not be fetched. I recall it as λ_{u,i}(t) = λ0_{u,i} + α_i·Σ_{t_j<t} [π_i·e^(−β_i(t−t_j)) + (1−π_i)·N(t−t_j | μ_i, σ_i)], with λ0 from CF. Treat this as unverified; see Gaps.

**Other repeat-aware recommenders**
- **RepeatNet (Ren et al., AAAI 2019).** A two-mode mixture: P(i) = P(r|S)·P(i|r,S) + P(e|S)·P(i|e,S).
  - The repeat-mode score of an item sums exp(attention score) over every position where that item occurs in the session, normalised over all positions. Items appearing more often therefore get proportionally more mass, an implicit count effect.
  - Explore mode sets f_i = −∞ for items already in the session.
  - Repeat ratios are 20-26% of test sessions (YOOCHOOSE 26.0%, DIGINETICA 20.5%, LASTFM 21.0%) — [RepeatNet](https://ar5iv.labs.arxiv.org/html/1812.02646)
- **Ex2Vec (Sguerra, Tran, Hennequin, RecSys 2023).** Models the mere-exposure inverted U. It uses an ACT-R base-level activation over past exposure times, Σ_j (t − t_j + c)^(−d), a power-law decay in elapsed time.
  - Distance update: d_uv(t) = max(d(u,v) − λ·Σ_{j=1..n} (t − t_j + c)^(−d), 0).
  - Interest: I(t) = α·d_uv(t) + β·d_uv(t)² + γ + bias.
  - Interest rises with the first exposures, peaks, then declines (satiation). In ACT-R, retrieval probability is a sigmoid of (activation − threshold) — [Ex2Vec](https://arxiv.org/pdf/2311.10635)
- **ReCODE (2024).** Score = static CF score + Σ_k Decoder(h_k), where h_k comes from a neural ODE evolved over the item's historical repeat gaps. The paper criticises earlier work's "heuristic assumptions, such as ... an exponential distribution" of gaps — [ReCODE](https://arxiv.org/html/2405.16550v1)

### Inferences
- The canonical published forms, mapped to our setting:
  - **(a) Per-occurrence additive contribution.** Σ_occ w(lag) or Σ_occ k(Δt). Count and recency effects come from the same term, so an item clicked twice has two contributions.
  - **(b) Separable product.** Position-lag weight × elapsed-time weight × quality.
  - **(c) Mixture of a repeat mode and an explore mode** (RepeatNet, Benson's novelty-then-choice).
  - **(d) Non-monotone satiation** (Ex2Vec).
- The published forms are all probability-space (copy or mixture) or intensity-space (Hawkes). In an MNL generator, the natural translations are:
  - Additive utility: γ·Σ_occ k(·).
  - Log-intensity utility: log(1 + γ·Σ_occ k(·)). This is exactly what an "intensity ∝ base·(1 + excitation)" generator would produce.

### Gaps
- Exact SLRC kernel and parameter estimates: I could not get the full text, because the ACM PDF was not fetchable and the THUIR link returned 404.
- ReCANet (Ariannezhad et al., SIGIR 2022) full text was unreachable (connection refused). I only confirmed via [DARE](https://dare.uva.nl/id/5d0a13aa-7de9-4d1f-b78e-da9859f79041) that repeat items (about 1% of the catalogue) account for over 54% of next-basket recall on average. I could not confirm its exact repeat-feature formula, which I believe is built from the sequence of gaps between the item's past purchases.
- No dedicated survey of repeat-aware recommendation turned up in search.

## Q2. Which form would a simple synthetic simulator most likely use, and how can we tell them apart on our data?

### Takeaway
Our raw numbers are close to linear in log-odds per extra prior click: about +0.69 from n=1 to n=2 and about +0.60 from n=2 to n≥3. The time decay is mild: about −0.33 log-odds from <24h to >7d. Both point away from a pure indicator, towards a per-occurrence summed bonus (count-weighted, possibly with slow decay). The decisive tests are within-(user, item) comparisons and nested conditional-logit likelihoods. Within-pair comparisons are possible because the generator's u.v is static, so a pair fixed effect removes the taste confound.

### Cited findings
- In copy models, the effect of n past occurrences is the sum of n recency weights. A count effect is therefore built in and does not need a separate term — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf); [Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- Position lag beat elapsed time as the main driver in real data, but elapsed time added likelihood on top — [Benson et al. 2016, Table 6](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- Repeat mass in RepeatNet is proportional to the number of occurrences of the item in the session, since it sums attention over positions — [RepeatNet](https://ar5iv.labs.arxiv.org/html/1812.02646)
- The inverted U (satiation at high counts) is documented for music re-listening — [Ex2Vec](https://arxiv.org/pdf/2311.10635)

### Inferences

**Our measured numbers in log-odds** (logit of single-candidate CTR, holding others fixed in the MNL):

| Group | CTR | log-odds | Step |
|---|---|---|---|
| Non-repeat | 0.057 | −2.81 | |
| Repeat, overall | 0.30 | −0.85 | |
| n=1 | 0.267 | −1.01 | |
| n=2 | 0.420 | −0.32 | +0.69 (≈ log 2 = 0.693) |
| n≥3 | 0.569 | +0.28 | +0.60 |
| <24h | 0.336 | −0.68 | |
| >7d | 0.267 | −1.01 | −0.33 vs <24h |

These raw steps are confounded. Items clicked often presumably have high u.v, and recent items may also have higher n.

**Candidate generator forms, ranked by prior plausibility for a hand-written simulator.** Notation: n_i is the count of item i in the 20-click buffer; Δ_j is the time since occurrence j; pos_j ∈ {1..20} is the buffer position, 1 = most recent.

| Rank | Form | Utility term | Why plausible | Signature in data |
|---|---|---|---|---|
| 1 | Count in buffer | γ·n_i (maybe capped) | One line of code ("count of item in history") | Log-odds linear in n within pair; no recency effect after controlling for n |
| 2 | Decayed count (Hawkes/ACT-R-like) | γ·Σ_{j: h_j=i} exp(−Δ_j/τ) | Standard "recency-weighted frequency"; one form explains both count and time facts | Within-pair: CTR depends on the ages of all occurrences, not just the latest; τ large (days to weeks) given the mild decay |
| 3 | Log-count / log-intensity | γ·log(1+n_i) or log(1 + a·Σ k) | Arises if the generator multiplies a base probability by (1+excitation) as in Hawkes, or uses a copy mixture | Concave in n: the n=2→3 step is smaller than 1→2 (raw data hint at this: 0.69 then 0.60) |
| 4 | Indicator + recency of last click | γ·1[n_i>0] + δ·f(Δ_last) | "In history" flag plus a freshness term | No count effect within pair; only the most recent occurrence's age matters |
| 5 | Position-in-buffer weights | γ·Σ_j 1[h_j=i]·w(pos_j), w decreasing (PLECO-like per Anderson) | Copies the published copy model directly | Position predicts CTR controlling for Δt; Δt adds nothing once position is in |
| 6 | Satiation / inverted U | γ1·n − γ2·n², or Ex2Vec-style | Realistic "boredom" | CTR falls at high n (n=5+ bucket) |
| 7 | Mixture (repeat mode vs explore mode) | P = π·P_rep + (1−π)·P_explore | RepeatNet / Benson style | Violates MNL IIA patterns (see test T5) |

**Tests (run all with leave-one-out u, or with u estimated excluding the candidate item's own history occurrences):**

- **T1. Non-parametric conditional logit.** Fit an MNL with outside option and utility β·u.v + Σ_k γ_k·1[n_i=k], with k = 1..6+ as dummies. Plot γ_k against k:
  - flat → indicator;
  - linear → count;
  - concave and roughly log-linear → log-count;
  - downturn → satiation.
  Then add recency bins (Δ_last bins) and position bins (pos_last bins) as further dummies. This tells us the shape before choosing a parametric form.
- **T2. Within-(user, item) fixed effects.** Restrict to (user, item) pairs shown as candidates at several events with varying n or Δ. Fit a conditional logit with a pair-specific intercept, which absorbs u.v and any item quality. A conditional (Chamberlain) logit on the binary "clicked given shown" is an approximation, because MNL competition from other candidates varies; include the log-sum of the other candidates' utilities as an offset. Identify the effects as follows:
  - n effect from pairs whose count increases between showings (the same pair seen again after another click);
  - Δ effect from the same pair at the same n but different elapsed times.
  This is the cleanest way to tell count-driven from confounded-by-taste.
- **T3. Sum vs latest.** Among items with n=2, regress CTR on both the latest age Δ_1 and the older age Δ_2:
  - Hawkes/decayed-count predicts Δ_2 matters (older occurrence still contributes e^(−Δ_2/τ));
  - "indicator + recency of last" predicts only Δ_1 matters;
  - pure count predicts neither matters.
- **T4. Time vs position.** Time and buffer position are correlated but not identical, because users differ in click rates. Use a 2-D table of CTR by (pos_last bucket × Δ_last bucket), or include both in the MNL. Compare ΔLL from adding each one given the other. A synthetic generator usually uses one of the two, so the other should add ≈0 log-likelihood.
- **T5. IIA / outside-option test (MNL vs mixture).**
  - Under an additive-utility MNL, a repeat candidate in the slate lowers the CTR of non-repeat candidates and the no-click share proportionally, by the factor 1/(1 + Σ e^U).
  - Under a repeat/explore mixture, the total repeat probability is π regardless of how many repeat candidates appear. Check this by tabulating P(click on any repeat) against the number of repeat candidates in the slate (1, 2, 3+). MNL predicts it rises in a predictable log-sum way.
  - Also check that the no-click rate falls with the number and strength of repeats as MNL predicts.
- **T6. Window boundary.** If complete click logs can be reconstructed across events, check whether items that dropped out of the 20-click buffer (21st+ most recent) keep any bonus:
  - a sharp drop at the boundary → a buffer-based generator (indicator, count or position over the last 20);
  - a smooth decline → elapsed-time decay over all history.
- **T7. Odds-ratio constancy across taste.** Additive utility predicts that the repeat odds ratio, holding the rest of the slate fixed, is constant across u.v deciles. A probability-space bonus, such as P += c or a mixture, predicts a falling odds ratio at high u.v. Our measured CTR ratio of 1.5-1.8x varying with similarity is not by itself diagnostic, because CTR ratios compress at high CTR even under constant odds ratios. Compare odds ratios, not CTR ratios.
- **T8. Model selection.** Fit forms 1-6 as nested or non-nested MNLs on the same events. Compare held-out log-likelihood (or BIC). τ in form 2 and the PLECO parameters in form 5 can be profiled on a grid. A true generator form usually shows a clear BIC gap and the right residual pattern in T1-T3.

**Hypothesis on why the fitted γ is low.** The current γ ≈ 0.17-0.32 sits below what the 1.5-1.8x matched CTR ratio implies under a pure indicator (an odds ratio of roughly e^0.5-e^0.7). The likely causes:
- u is estimated from the same history clicks, so β·u.v absorbs part of the repeat effect (leakage);
- the indicator averages over n, where n=1 items, the majority, have a smaller bonus.
Moving to γ·n or a decayed count, and using a leave-item-out estimate of u, should raise the identified per-occurrence γ. This needs to be checked against data.

### Gaps
- No published source describes how synthetic CTR benchmarks implement repeat bonuses. The ranking of generator forms above is my judgement, not a cited finding.
- Raw CTR-by-n and CTR-by-recency numbers are not yet de-confounded; T1-T3 are required before choosing a form.

## Q3. How to embed the best form into a multinomial logit with an outside option and estimate it

### Takeaway
Write every candidate form as a utility term R(h_u, i, t) added to β·u.v inside a 10-candidate + outside-option softmax, and fit by maximum likelihood. Joint gradient fitting is fine (PyTorch or scipy). Kernel hyper-parameters such as τ, or PLECO's α and cutoff, can be fit by gradient (parameterise log τ) or profiled on a grid, as Benson et al. did for the time bins and the PDP model.

### Cited findings
- Copy/hybrid models are fit by gradient ascent on the log-likelihood of observed choices. The log-likelihood is not concave in general, so alternating updates of w and s are used — [Anderson et al. 2014](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)
- Benson et al. fit w, s and T jointly by likelihood maximisation. They used gradient descent with a grid over the double Pareto breakpoint, because it is sensitive to initialisation — [Benson et al. 2016](https://www.cs.cornell.edu/~arb/papers/sequences-www2016.pdf)
- SLRC-style models add the excitation term to a CF base score; Ex2Vec trains its parameters with a NeuMF-like network — [ReCODE describing SLRC](https://arxiv.org/html/2405.16550v1); [Ex2Vec](https://arxiv.org/pdf/2311.10635)

### Inferences

**Model.** For event e of user u at time t, with candidates i ∈ C_e (|C_e| = 10) and outside option 0:

  U_{e,i} = β·⟨u, v_i⟩ + R_{u,i}(t) + b_i (optional item bias)
  U_{e,0} = c (optionally c_u, user-specific)
  P(i | e) = exp(U_{e,i}) / (exp(c) + Σ_{k∈C_e} exp(U_{e,k})),  P(0 | e) = exp(c) / (same denominator)

**Repeat-term options**, where the history is H_u(t) = last 20 (item, time) pairs before t:
- Indicator: R = γ·1[i ∈ H].
- Count: R = γ·n_i, or the non-parametric Σ_k γ_k·1[n_i=k].
- Decayed count (Hawkes/ACT-R in utility space): R = γ·Σ_{(h_j,t_j)∈H, h_j=i} exp(−(t−t_j)/τ), or the power law (t−t_j+c)^(−d).
- Log-intensity (copy model as utility): R = log(1 + γ·Σ_j 1[h_j=i]·k(t−t_j)). If the generator samples from intensity ∝ exp(β·u.v)·(1 + excitation), this is the exact MNL equivalent.
- Position weights: R = Σ_j 1[h_j=i]·w_{pos_j}, with free w_1..w_20 (20 parameters, easy) or a PLECO parameterisation.

**Estimation.**
1. With u, v fixed (from the vMF/sphere inference elsewhere), the MNL log-likelihood is concave in (γ_k, c, b) when R is linear in parameters. Fit these first.
2. For τ, grid-search log τ from 1h to 60d and pick the maximum profile log-likelihood. Expect large τ given the mild raw decay.
3. To avoid leakage, compute u from history excluding occurrences of candidate i. Alternatively fit u jointly while treating R as a separate term; joint fitting lets the model allocate between taste and repeat.
4. Report the ΔLL per event versus the indicator baseline, and evaluate on the competition metric.

**Mixture alternative.** If T5 rejects MNL, use P(i) = π_u·[R̃_i / Σ_{k∈C∩H} R̃_k] + (1−π_u)·MNL_explore(i) (RepeatNet-style), with π_u a logistic function of user features (Benson's novelty model). Fit it by EM or direct maximum likelihood.

### Gaps
- No source treats repeat consumption specifically inside an MNL with an outside option over a fixed displayed slate. The literature models choice over the full history or catalogue, not over a 10-item displayed slate. The embedding above is a derivation, not a cited method.

## Q4. Reported gains from modelling repeat consumption explicitly

### Takeaway
Explicit repeat modelling gives large likelihood and recall gains when repeats are common:
- recency weights explain most of the repeat-choice likelihood;
- adding repeat-aware components to neural recommenders gives about 1-3 absolute points of MRR/Recall in session data (RepeatNet), and 6-10 points of Recall@50 in music data (ReCODE);
- in grocery, repeat items (about 1% of the catalogue) supply over half of next-basket recall.

### Cited findings
- **Anderson et al. 2014.** Recency-only reaches 0.88-0.99 of the hybrid log-likelihood, whereas popularity-only reaches 0.375-0.636. Quality-only reaches 0.41-0.92 — [Anderson et al. 2014, Table 2](https://www.cs.toronto.edu/~ashton/pubs/repeat-consumption-www2014.pdf)
- **RepeatNet vs the best baseline, absolute points:**
  - YOOCHOOSE: MRR@20 +0.34, Recall@10 +1.06.
  - DIGINETICA: MRR@20 +1.49, Recall@10 +3.24, but Recall@20 −1.91 vs NARM.
  - LASTFM: MRR@20 +1.18, Recall@20 +2.44.
  — [RepeatNet](https://ar5iv.labs.arxiv.org/html/1812.02646)
- **ReCODE, Recall@50 when added to base models:**
  - MMTD: MF 18.68→25.20; GRU4Rec 13.19→23.07; SASRec 18.04→24.86.
  - Nowplaying-RS: MF 18.96→29.28; SASRec 22.74→30.20.
  — [ReCODE](https://arxiv.org/html/2405.16550v1)
- **TSRec vs baselines:** relative improvements of 0.6-5.5% on HR/NDCG on RetailRocket, LastFM and Diginetica — [TSRec](https://arxiv.org/html/2506.08531v1)
- **ReCANet's study.** Across 6 grocery datasets, repeat items average over 54% of recall while being about 1% of items — [ReCANet (DARE record)](https://dare.uva.nl/id/5d0a13aa-7de9-4d1f-b78e-da9859f79041)
- **SLRC.** Reported to be "superior to previous approaches for repeat consumption modeling" on four datasets, and existing CF algorithms gain "significant improvements" when used as its base intensity. I do not have the exact numbers — [SLRC abstract](https://unpaywall.org/10.1145%2F3308558.3313594)

### Inferences
- In our data, repeat candidates have about 5x the CTR of non-repeats (0.30 vs 0.057), so the repeat term is a first-order feature. Refining it from an indicator to a count or decayed count is likely to give measurable gains in log-loss and AUC on events with repeat candidates. The size of the gain depends on how many test candidates are repeats with n≥2; measure the n distribution among test repeat candidates first.

### Gaps
- No numbers for SLRC, ReCANet or Ex2Vec quantitative results (full texts not retrieved or not parsed for tables).
- No published gains specific to synthetic or simulated CTR benchmarks.
