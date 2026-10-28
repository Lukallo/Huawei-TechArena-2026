# Probe transformer: an assumption-light model to find where we fall short (issue #23)

Plan written 26 Oct 2026, revised the same day. Nothing below has been run yet except the measurements in sections 1 and 4.

## 1. Where the gap is (measured, framework-neutral)

On the `VAL_DAY=4` cache (`data/v4_yva.npy`, `data/v4_pva_lgb.npy`, LightGBM, global AUC 0.8099), each side of the
prediction was improved by a controlled amount and global AUC re-measured:

| What improves | Change | Global AUC |
|---|---|---|
| Whether the event has a click | event AUC 0.668 → 0.691 | +0.0014 |
| Whether the event has a click | event AUC 0.668 → 0.775 | +0.0069 |
| Ranking inside the event | within-event AUC 0.811 → 0.820 | +0.0085 |

Global AUC moves about one-for-one with within-event ranking and barely with has-click. The 0.0077 gap to the top tier
is most plausibly better ranking of the 10 candidates, i.e. better knowledge of which item this user picks.

Also re-checked from raw data this session, with code independent of the pipeline: row order carries no signal; a
click happens at the event's timestamp; taste is static (click-to-click similarity with order-free SVD vectors is flat
over 60 clicks); click propensity is static (lag autocorrelation equals a within-user shuffle null at every lag and
gap); exact re-clicks happen only within the last 20 clicks. A first reading of drifting propensity was a 1/N bias
in the residual correlation and is retracted.

## 2. What the repo has already tried, and what each one assumed

None of the repo's neural models is a test of "can a model with no generator story do better":

| Model | What it sees | Why it is not an assumption-free probe |
|---|---|---|
| `sasrec.py` (global 0.53) | Click sequence only | Never sees a slate, a skipped impression or a no-click event. Trained with one uniform random negative per position, so it mostly learns to separate clicked items from random catalogue items, not from the 9 items actually shown. Item embeddings initialised from our sphere vectors. 0.53 says this setup failed, not that sequences carry nothing. |
| `histnet.py` | Fixed sphere-8 cosines between candidate and last 20 clicks, plus engineered features | Inherits the sphere geometry and our item vectors; no per-item parameters by design. |
| `slatenet.py` | The LightGBM feature set plus item embedding, history and slate encoders | Inherits all engineered features; per-row BCE, not a slate likelihood. |
| `joint_mnl.py` (0.821) | Every logged slate, exact MNL likelihood | It *is* our generator story (unit vectors on the 8-sphere, one β, repeat γ, c_u), fitted end to end. |

## 3. Literature (with links)

- **Loss matters more than architecture for sequential recommenders.** SASRec trained with one sampled negative and
  BCE underperforms; with full softmax cross-entropy it beats BERT4Rec and trains faster.
  Klenitskiy & Vasilev, RecSys 2023, [arXiv 2309.07602](https://arxiv.org/pdf/2309.07602).
  Petrov & Macdonald show sampled negatives make SASRec overconfident and fix it with more negatives plus gBCE
  (+41% NDCG@10 over SASRec on Gowalla), RecSys 2023, [arXiv 2308.07192](https://ar5iv.labs.arxiv.org/html/2308.07192),
  [IJCAI 2024 abstract](https://www.ijcai.org/proceedings/2024/939). Here the 10 shown items are natural negatives, so
  an exact 11-way softmax (10 candidates + no click) needs no sampling at all.
- **Transformers can learn the inference procedure itself.** Prior-data fitted networks are trained to predict a
  held-out label from a context set and end up approximating the Bayesian posterior predictive in one forward pass.
  Müller et al., ICLR 2022, [arXiv 2112.10510](https://arxiv.org/pdf/2112.10510). Analogy here: the user's past
  events are the context; the network learns how to turn them into a choice prediction, in place of our hand-built
  vMF posterior with probability-weighted skips.
- **Choice-specific transformers.** Transformer Choice Net handles single, sequential and multi-choice with the
  assortment and past choices as context, and reports uniformly better out-of-sample prediction than MNL, mixed MNL
  and DeepMNL baselines. Wang, Li, Cai & Liu, [arXiv 2310.08716](https://arxiv.org/pdf/2310.08716),
  [INFORMS J. Data Science](https://pubsonline.informs.org/doi/10.1287/ijds.2025.0116). Related:
  [Modeling Choice via Self-Attention, arXiv 2311.07607](https://arxiv.org/pdf/2311.07607).
- **Target-aware history attention and list context.** BST (Alibaba) runs a transformer over the click sequence plus
  the target item, with time-gap positions. Chen et al. 2019, [arXiv 1905.06874](https://arxiv.org/pdf/1905.06874).
  PRM lets the items of one list attend to each other, since their effects are not independent. Pei et al., RecSys 2019,
  [arXiv 1904.06813](https://arxiv.org/pdf/1904.06813).
- **Organisers' own pointers** (webinar, `docs/huawei_opening_webinar.pdf`): SASRec, TIGER, HSTU. HSTU (Zhai et al.,
  ICML 2024) puts actions and items in one token stream; details not re-verified this session.
- **Counter-evidence: dot products are hard to beat.** A tuned dot-product MF beats MLP-based NCF, and learning a dot
  product with an MLP is non-trivial. Rendle, Krichene, Zhang & Anderson 2020,
  [arXiv 2005.09683](https://arxiv.org/abs/2005.09683). If the generator really is a dot product on a sphere, a
  transformer may only tie. The design below therefore scores candidates with a dot product.
- **Competition practice.** Large recsys competitions are usually won by candidate features plus a GBDT ranker
  (e.g. Kaggle OTTO write-ups: [TDS summary](https://towardsdatascience.com/building-a-recommender-system-using-machine-learning-2eefba9a692e),
  [top-7% solution](https://github.com/ajisamudra/kaggle-otto-multi-objective-recsys)). Sequence models win when blended
  ([NVIDIA, Booking.com WSDM 2021](https://developer.nvidia.com/blog/how-to-build-a-winning-deep-learning-powered-recommender-system-part-3/)).
  So the probe is a diagnostic first and a blend component second, not a GBDT replacement.

- **Hybrids: a strong structural model plus a flexible model on what it misses.** Smyl's ES-RNN (exponential
  smoothing with an RNN learning the parts the formulas cannot) won the M4 forecasting competition by a clear margin,
  where pure ML methods did worse than ARIMA/ES. [Uber engineering](https://www.uber.com/blog/m4-forecasting-competition),
  [PyTorch port](https://pypi.org/project/esrnn). The Netflix Prize was won by layering baselines, factor models and
  residual models with temporal effects. [Koren, The BellKor Solution (2009)](https://www.asc.ohio-state.edu/statistics/statgen/joul_aut2009/BellKor.pdf).
- **Known failure of hybrids:** when the flexible part is trained jointly, it can absorb what the structural part
  should explain, and the structural parameters stop being identifiable.
  [Giampiccolo et al., hybrid neural ODEs, npj Syst. Biol. Appl. 2024](https://doaj.org/article/1e0c5cbf09414584a05f1538320be29b);
  [Levine & Stuart, learning model error, arXiv 2107.06658](https://arxiv.org/pdf/2107.06658) (suggests decoupling the
  two). Hybrids also do not beat pure ML on every problem. Mitigation here: freeze the base, learn only an offset.

## 4. Revised design (26 Oct, after the "strong assumptions win" discussion)

A from-scratch transformer has to relearn each user's taste from about 13 events and each item from about 20
clicks. It would lose everywhere from lack of data and could hide a real mechanism, so a "no" from it means little.
The probe therefore sits **on top of** the current model and learns only a correction.

### What already exists, measured

The repo's best model is already a hybrid: LightGBM starts from logit(structural probability) through `init_score`
(`pipeline.py:644-648`) and adds 141 engineered features. On the `VAL_DAY=4` validation rows (within-event = mean
rank of the clicked item among the 10, clicked events only):

| Model | Global AUC | Within-event |
|---|---|---|
| Structural only (`postU_pclick`) | 0.8054 | 0.7942 |
| Structural + LightGBM residual (141 features) | 0.8099 | 0.7985 |

The residual learner adds only +0.0045 global. A second residual learner over **the same information** would find
nothing new. The probe is worth running only because it reads **information the features summarise away**:
- the exact identity of every shown-and-skipped item in every earlier event;
- the full slate history, not aggregates;
- item IDs, so item-specific and item-pair effects can show up.

### Probe architecture

- **Offset:** logit of the frozen LightGBM prediction (the base is not retrained, which avoids the absorption failure).
- **Tokens:** every earlier train event of the user (10 shown items, each marked clicked or skipped, plus a no-click
  marker) and warm-up clicks, each with its time gap to the current event.
- **Query:** the 10 candidates plus a no-click token. Candidates attend to the history tokens and to each other.
- **Output:** a correction added to the offset; loss = exact 11-way softmax cross-entropy per event, no negative
  sampling. Heavy weight decay so the correction stays at zero unless the data insists.
- **Training data:** the cached training cutoffs (`data/v4_Xtr.npy`, 126,723 events with LightGBM-ready features).
  The base LightGBM predictions on those rows must be out-of-fold, or the correction learns the base's overfit.
- **Evaluation:** the same 47,928 validation events, paired bootstrap against LightGBM.

### Detection limits (measured)

Bootstrap SD of a paired within-event AUC difference: **0.0005** on all validation events, 0.0009 on a third, 0.0016
on a tenth. So the probe can detect about +0.001 overall and about +0.003 on a slice of 10%. The gap to the top tier
(0.0077 global, which section 1 says is roughly one-for-one with within-event ranking) is well above both.

### Gates

| Gate | Test | Pass | If it fails |
|---|---|---|---|
| P0 | Out-of-fold base predictions on the training cutoffs | OOF AUC close to validation AUC | Fix before anything else |
| P1 | Sanity: with an all-zero correction the probe reproduces LightGBM exactly | Identical AUC | Bug |
| P2 | Train the correction; paired gain on validation | ≥ +0.001 within, CI above 0 | Raw sequences hold nothing our features miss; the gap is estimation precision. Stop. |
| P3 | Slices: history length, activity, item popularity, repeats, slate spread | One slice ≥ +0.003 | Gain is diffuse; keep as a blend component |
| P4 | Token ablations: drop skipped items / no-click events / time gaps / item IDs | Names the information source | — |
| P5 | Write the found mechanism into the structural model explicitly and re-test | Same gain without the probe | The probe found noise or overfit |

P5 is the point: the probe finds where an assumption is wrong; the fix then goes back into the strong-assumption model.

### Honest prior

Unlikely to work, but cheap and decisive. The engineered features already cover the obvious uses of the history,
and a +0.0045 residual gain says little is left in them. Whatever the outcome, it settles a question the repo has
never tested properly: whether raw sequence information beyond our features carries signal.

## 5. Practical constraints

- **No torch in the venv and no GPU on this machine.** It needs a CPU torch install. The probe is small (offset plus
  a light correction), about 127k training events with up to a few hundred tokens each; time per epoch is unmeasured.
- The data junction and caches are described in `docs/PARADIGM_SHIFT.md`.
- The original from-scratch probe (section 2's critique of `sasrec.py`, 11-way softmax, no sphere init) stays a
  later option if P2 passes and we want to know how much the structural base contributes.

## 6. Replace LightGBM with a neural corrector? (26 Oct discussion)

Option: drop LightGBM and let one neural corrector sit directly on the structural offset, seeing both the 141
features and the raw tokens.

- **Against:** on engineered tabular features, tuned trees still beat neural nets on medium-sized data
  ([Grinsztajn, Oyallon & Varoquaux, NeurIPS 2022, arXiv 2207.08815](https://arxiv.org/pdf/2207.08815)). The repo's
  `slatenet.py` is close to this already (features + item embedding + history and slate transformers) and gave only
  +0.0003 in a blend. It differs in three ways: per-row BCE instead of the slate softmax, history = last 20 clicks
  only (no skipped slates), and no structural offset.
- **For:** a causal sequence model can train on every train event (about 686k), while the feature pipeline
  computes features at fixed cutoffs and trains on about 127k events. More training events for the correction
  step is a lever the GBDT does not have.
- **Decision:** one codebase with a switchable offset. Run A = offset is frozen LightGBM (the diagnostic, gate P2).
  Run B = offset is the structural model, inputs = features + tokens, trained on all events (the replacement
  candidate). Compare B with LightGBM head to head, then blend. Run A first: it is cheaper and says whether the raw
  tokens carry anything at all; if they do not, B has no new information source except the larger training set.

## 7. Twin ceiling test (decided 26 Oct, before any probe work)

Correctors cannot close the gap (LightGBM adds only +0.0045 over the structural model; the gap is 0.0077), so the
question is whether the structural model's **form** is wrong or only our **estimates** are worse. The twin decides it.

- **Logic.** The real generator's Bayes ceiling must exceed the top public score (0.8329) by a margin, because no
  team knows the true vectors. Re-simulate a world that follows our model exactly and score it with the true
  probabilities. If even that world's ceiling sits below 0.833 + (the loss a good estimator suffers), our model
  class cannot explain the board: the form is wrong. If it sits above, the gap can be precision.
- **This uses our assumptions only to be falsified by them** (proof by contradiction, plus twin-vs-real
  discrepancies as posterior predictive checks). A high ceiling is inconclusive about the form.
- **β must be pinned.** β = 4.7 was fitted with noisy vectors and is biased low (errors-in-variables). Simulate a grid
  of β; for each, refit c0 and γ to match the real no-click rate (0.371) and the real repeat-candidate CTR; then pick
  the β at which our pipeline's validation AUC on the twin equals its real value (0.8099 on `VAL_DAY=4`).
- **Same scale as the board.** The ceiling is computed on the twin's re-simulated **eval** events (real eval slates,
  timestamps and first-event-after-cutoff selection), so it compares directly to the public scores.
- **Margin.** Measured in the twin: ceiling minus our pipeline's score on the twin's validation split.
- **Board noise.** The public set is a subset and teams report their best of many submissions; treat the top
  score as roughly 0.831–0.833.
- **Decision.** Ceiling (eval scale, pinned β) clearly below 0.833 + margin → the form is wrong; mine the
  twin-vs-real differences for where. Above → precision; `twin_diag.py`-style swaps (true users or true items only)
  name the bottleneck.

Script: `twin_ceiling.py` (generator + calibration + ceilings, minutes per β). Overnight: `run_twin_overnight.sh`
(our pipeline on each twin, for pinning β and the margin). Results go in section 8.

## 8. Twin results

### Twin construction fixes found by twin-vs-real checks (26 Oct)

Two flaws in the old `twin.py` design would have biased the ceiling; both are fixed in `twin_ceiling.py`:

1. **Re-shown clicks.** In the real data 2.6% of candidates are items the user clicked before (the slate generator
   re-shows past clicks). Re-simulating clicks on the real slates broke that link: only 0.57% of twin candidates were
   repeats, which starves the twin of repeat signal and biases its ceiling *down* (toward a false "form is wrong").
   Fix: where the real slate showed the user's r-th most recent real click, the twin shows the twin user's r-th most
   recent click. Twin repeat share 0.0264 vs real 0.0259.
2. **Per-user no-click utility.** `twin.py` drew c_u at random, unrelated to how often the real user clicks, so click
   rate barely depended on history length. Fix: c_u keeps its N(c0, σ²) distribution but is assigned by rank of the
   user's real (shrunk) click rate, most active user lowest c_u. (A first attempt had the sign reversed and made the
   check worse; caught and fixed.)

### β = 4.7 twin (c0 and γ re-calibrated on the twin's own histories: c0 2.936, γ 0.724)

| Check | Real | Twin |
|---|---|---|
| Has-click rate | 0.6290 | 0.6294 |
| Repeat-candidate CTR | 0.2931 | 0.2961 |
| Share of candidates that are repeats | 0.0259 | 0.0264 |
| Has-click, history length 1–5 / 6–19 / 20 | 0.582 / 0.601 / 0.645 | 0.611 / 0.602 / 0.642 |
| Between-user variance of click rate beyond chance (tests σ = 0.6) | 0.0195 | 0.0201 |
| **Has-click, empty history** | **0.429** | **0.505** |

The empty-history row is the one remaining discrepancy: real users with no clicks yet click less than our model
predicts, even after rank-matching c_u. Logged as a lead, not yet explained.

**Ceiling (true probabilities, expected over label draws):** eval events **0.8684**; `VAL_DAY=4` split 0.8752
(within-event 0.863, has-click 0.738). Even at the repo's β, which is biased low, the ceiling of our model class is far
above the board (0.833). Whether that headroom is reachable depends on how our pipeline scores on the twin: the
overnight run.

The repo's γ (0.3) and the twin's γ (0.72) differ. The twin's γ is whatever reproduces the real repeat CTR given the
twin's true vectors, so it is not an estimate of the real γ; why the two differ is not established.

### β grid, pipeline on each twin (26 Oct; run stopped by Claude Code at β = 9 for low system memory)

| β | γ (calibrated) | c0 | Twin LightGBM val | Twin structural | Ceiling val | Headroom val | Ceiling eval |
|---|---|---|---|---|---|---|---|
| 4.7 | 0.724 | 2.94 | 0.7686 | 0.7660 | 0.8751 | +0.106 | 0.868 |
| 6 | 0.341 | 3.49 | 0.8201 | 0.8191 | 0.9117 | +0.092 | 0.905 |
| 7 | 0.078 | 3.94 | 0.8461 | 0.8448 | 0.9305 | +0.085 | 0.925 |
| 8 | −0.161 | 4.42 | 0.8684 | 0.8664 | 0.9452 | +0.077 | 0.940 |
| real | | | **0.8099** | 0.8054 | | | |

**Pinned β = 5.74** (twin LightGBM val equals the real 0.8099). Headroom on val at that β **+0.095**; eval ceiling
about **0.898** (interpolated). Final-mode runs (headroom on the board's scale) are still to do.

**Reading:** in a world that follows our model at the pinned β, a perfect estimator beats our pipeline by about
0.09. The top teams need about 8% of that to be 0.0077 ahead of us. Our model class *can* explain the board; the
"form is wrong" outcome is ruled out at this level. Estimation precision is a large lever.

Caveat: γ goes negative for β ≥ 8, which makes no sense as a repeat bonus; the high-β twins are less trustworthy.
The pinned β is between 4.7 and 6, where γ is positive.

### Where the precision is lost (`twin_swap.py data/twin_b6`)

| Taste term, within-event AUC | |
|---|---|
| true U + true V | 0.901 |
| true U + estimated V (items cost 0.039) | 0.862 |
| estimated U + true V (users cost 0.048) | 0.853 |
| estimated U + estimated V | 0.808 |

Item vectors: median cos to truth 0.872 (0.822 for items with < 15 clicks, 0.959 for ≥ 40). Users (Rocchio): 0.895.
Both sides cost about the same.

### Single-feature models, real vs twin (`twin_features.py data/twin_b6`, full table in `data/twin_logs/features_b6.txt`)

Overall the twin is slightly easier (LightGBM real − twin = −0.010). Against that offset, **every item-popularity
feature predicts the clicked item in reality and almost nothing in the twin**:

| Feature | Real within | Twin within |
|---|---|---|
| `i_lc_all` (item's clicks) | 0.533 | 0.503 |
| `i_nusers` | 0.533 | 0.503 |
| `i_imp` (times shown) | 0.524 | 0.502 |
| `i_ctr` | 0.527 | 0.510 |
| `ft_b` (fine-tuned item bias) | 0.525 | 0.507 |

`i_imp` is the cleanest: the twin uses the real slates, so impression counts are identical, yet only in reality do
often-shown items get chosen more. **Lead: the real generator has an item appeal term** (an item bias, or a common
direction all users share) that our model lacks. Both the twin and the pipeline's sphere projection **centre** the
item vectors, which removes a shared direction. Consistent with this, LightGBM adds 0.0045 over the structural model
on real data and only 0.0010 on the twin: it is picking up the popularity signal from its features.

The opposite direction: MF features (`mf_dot`, `mf_score`) are much better on the twin (0.639 vs 0.601 within) and
`ft_skip` flips sign. Not yet explained.

### Next

1. Item appeal test: add an item bias (or stop centring) in the structural model on real data; check the real
   within-event gain. Then build a twin *with* item appeal and see whether it closes the popularity rows above.
2. Precision: the twin is now a testbed with ground truth. Improve user and item estimation there (cos to truth,
   AUC), then carry the winners to real data.
3. Overnight: final-mode runs for the headroom on the board's scale (`bash run_twin_overnight.sh`, close other
   programs first; the last run was stopped for low memory).

## 9. Item appeal test (27 Oct): not a missing mechanism

`appeal_test.py data/twin_b6`: conditional logit over the 10 candidates of each clicked `VAL_DAY=4` event,
utility = a·logit(base) + w·z, 2-fold cross-fitted by event, paired bootstrap of the within-event AUC gain.

| Added item term z | Gain over structural, real | Gain over LightGBM, real |
|---|---|---|
| `ft_b` (fine-tuned item bias) | +0.00015 [−0.00013, +0.00047] | +0.00006 [−0.00006, +0.00019] |
| `i_lc_all` (item clicks) | −0.00003 [−0.00017, +0.00011] | −0.00018 [−0.00037, +0.00006] |
| `i_nusers` | +0.00001 [−0.00011, +0.00015] | +0.00001 [−0.00020, +0.00020] |
| `i_imp` (times shown) | −0.00001 [−0.00017, +0.00017] | −0.00008 [−0.00023, +0.00009] |
| `i_ctr` | +0.00021 [−0.00007, +0.00048] | −0.00001 [−0.00014, +0.00014] |
| `mf_bi` | −0.00001 [−0.00018, +0.00017] | +0.00006 [−0.00014, +0.00022] |

Given the structural score, item popularity adds nothing on real data. The popularity signal from section 8 is
already inside the structural score: in reality clicked items are a little more popular than the other candidates
(median prior clicks 20 vs 18), and the structural model knows which items those are. So the section 8 rows are a
**twin fidelity** gap, not a missing term in the choice model.

Effect on the headroom: the twin's clicks fall on rare, poorly estimated items slightly more often (clicked items
with < 15 prior clicks 34.9% vs 33.9% real; < 40: 82.8% vs 77.5%), so the twin somewhat overstates estimation loss.
That is a few percentage points of click mass; it cannot shrink a 0.09 headroom below the 0.0077 gap. The precision
conclusion stands, with this caveat.

## 10. Can a better estimator recover the headroom? (27 Oct, `twin_estimators.py data/twin_b6`)

**Correction to section 8's reading.** The ceiling scores with the *true* vectors, which no estimator can have. The
best achievable score is the Bayesian posterior predictive given the observed data, somewhere below the ceiling. So
"headroom 0.09" shows our model class *can* explain the board; it does not show that 0.09 is reachable.

Likelihood fits on the sphere (true β, γ, c_u; every pre-cutoff event including skips and no-click events; warm-up
clicks as click-only evidence with gradient β·v), compared with the pipeline's estimators, taste-term within-event AUC
on the twin's `VAL_DAY=4` clicked events:

| Estimator (other side fixed) | Within-event | Cos to truth |
|---|---|---|
| True users + true items | 0.901 | 1 |
| Users: Rocchio (pipeline), items = truth | 0.853 | 0.895 |
| Users: exact MNL likelihood, items = truth | 0.851 | 0.890 |
| Items: fine-tuned (pipeline), users = truth | 0.862 | 0.872 |
| Items: exact MNL likelihood, users = truth | **0.871** | **0.895** |
| Both estimated, pipeline start (fine-tuned + Rocchio) | 0.808 | users 0.86, items 0.87 |
| Both estimated, alternating likelihood fits, rounds 1 / 2 / 3 | 0.806 / 0.805 / 0.804 | drifting down |

- **Users are information-limited:** with true items and true parameters the exact likelihood equals Rocchio.
- **Items have recoverable loss only with known users.** The item likelihood fit gains +0.0085 with true users; with
  estimated users, alternating fits lose ground (no priors, so each side overfits the other's errors).
- An early version omitted the warm-up clicks and made the likelihood fits look much worse; fixed before these numbers.

Open: a Bayesian joint fit (priors on both sides, posterior predictive instead of point estimates) is the remaining
candidate for reaching into the headroom; plain alternating MLE is ruled out.

Pinning check from the overnight run: twin at **β = 5.75** gives pipeline val **0.8115** vs real 0.8099.

## 11. Leaderboard-scale result at the pinned β (27 Oct)

The overnight run built a twin at β = 5.75 and ran the bagged backbone pipeline (v22 without the SlateNet blend) in
final mode, scoring it on the twin's eval events with the twin's known labels. Claude Code stopped the job during the
β = 6 final run for low system memory; the β = 6 and 4.7 final runs (interpolation only) are not done.

| β = 5.75 twin (γ 0.411, c0 3.378) | Validation (`VAL_DAY=4`) | Eval events (board scale) |
|---|---|---|
| Our pipeline on the twin | 0.8115 | **0.8213** |
| Our pipeline on real data | 0.8099 | **0.8252** (public board, best submission v68_nn25) |
| Ceiling (true probabilities) | 0.9060 | 0.8994 |
| Headroom (ceiling − ours) | +0.095 | **+0.079** |

- **The twin reproduces our board score:** β was pinned on the validation split only, and the twin's eval-scale score
  (0.8213) lands within 0.004 of our real board score (0.8252, a blend with 25% neural network that this run omits). That is an
  independent posterior predictive check passing.
- Small mismatch: validation → eval gains +0.015 in reality and +0.010 in the twin.
- **Decision (section 7):** headroom 0.079 ≫ gap to #1 (0.0077). Our model class can explain the board; the "form is
  wrong" outcome is ruled out at this resolution.
- **But (section 10):** the ceiling uses true vectors. Users are information-limited and plain likelihood refits do not
  reach into the headroom, so how much of 0.079 is *achievable* is still open.

## 12. Where this leaves the direction

1. The twin is now a validated testbed (calibrated, pinned, reproduces our board score) with ground truth. New
   estimators can be judged there by cosine to truth and AUC, with far less noise than the real validation split.
2. The only remaining candidate found for reaching into the headroom is a **Bayesian joint fit** (priors on users and
   items, posterior predictive instead of point estimates). Plain alternating MLE is ruled out (section 10).
3. Twin fidelity gaps to keep in mind or fix: empty-history users click less in reality (0.43 vs 0.51); real clicks
   concentrate a little more on popular items (section 9); validation → eval step +0.015 real vs +0.010 twin.
4. To finish the interpolation: `BETAS="6 4.7" bash run_twin_overnight.sh` with other programs closed (both previous
   runs were stopped for low system memory).

## 13. Bayesian joint fit and the validation → eval step (27 Oct)

`twin_joint.py data/twin_b6`: alternating MAP on the sphere with von Mises-Fisher priors centred on the pipeline's
starting estimates (strength κ₀), plus item-uncertainty shrinkage. Taste-term within-event AUC on the twin:

| Estimator | Within-event | User cos | Item cos |
|---|---|---|---|
| Pipeline start (fine-tuned items, Rocchio users) | 0.8081 | 0.866 | 0.872 |
| Joint MAP, κ_u0 = κ_v0 = 10 | 0.8080 | 0.864 | 0.871 |
| Joint MAP, κ_u0 = κ_v0 = 30 | 0.8088 | 0.865 | 0.874 |
| Joint MAP, κ_u0 = 10, κ_v0 = 60 | 0.8083 | 0.864 | 0.874 |
| Joint MAP, κ_u0 = 60, κ_v0 = 10 | 0.8088 | 0.866 | 0.872 |
| Item-uncertainty shrinkage k = 5 (k = 2 / 10 / 20: 0.8083 / 0.8084 / 0.8077) | 0.8087 | | |

Priors stop the degradation seen with plain alternating fits, but the best gain is **+0.0007**. Every estimator
family tried (Rocchio, exact likelihood per side, alternating MLE, joint MAP with priors, uncertainty shrinkage)
saturates within 0.001 of the pipeline. **Most of the 0.079 headroom looks unreachable from the data**: it is the gap
between knowing the vectors and estimating them from a few events per user and about 20 clicks per item.

### The validation → eval step does not match (lead)

| | Validation (single LightGBM) | Eval (bagged + backbone) | Step |
|---|---|---|---|
| Twin β = 5.75 | 0.8115 | 0.8213 | +0.0098 |
| Twin β = 6 | 0.8201 | 0.8284 | +0.0083 |
| Real | 0.8099 | 0.8252 (public board, v68_nn25) | **+0.0153** |

Same pipeline, same event selection, same timestamps: reality gains about 0.005 more from validation (cutoff day 4)
to eval (cutoff day 7) than a world following our model. That is the same order as the gap to the top teams (0.0077).
Caveats: the public score is a subset of rows and our best of many submissions (plausibly ±0.002), and v22 includes a
SlateNet blend (about +0.0003) that the twin run omits.

Reading, if it holds: extra data helps reality more than our model world, so reality has structure that becomes
learnable with more data and that our model does not contain. Combined with the estimator results, this points back
at the form of the model after all, but at something that only pays with more data per user or item.

### Next steps this suggests

1. Check the step on a real split without the board: compare real `VAL_DAY=4` and a later real split (e.g. day 6,
   which the repo says runs ~0.006 above the board) against the same splits in the twin. If reality gains more per
   extra day than the twin on the real data too, the lead is confirmed without board noise.
2. If confirmed, find which features gain most from day 4 to day 6 in reality but not in the twin (`twin_features.py`
   on both splits): that names the data-hungry structure.

### Step check on real splits (`run_day6_check.sh`, 27 Oct)

| | `VAL_DAY=4` | `VAL_DAY=6` | Step |
|---|---|---|---|
| Real | 0.8099 | **0.8320** | +0.0221 |
| Twin β = 5.75 | 0.8115 | **0.8319** | +0.0204 |

At day 6 the twin matches reality to 0.0001. The step differs by only +0.0017, so most of the +0.005 seen against
the board is board noise, best-of-many selection and the SlateNet blend. **Lead mostly dissolved.**

The full β grid also finished (orphaned processes kept running after Claude Code stopped the parent job): twin
validation → eval steps are +0.0107 / +0.0098 / +0.0083 at β = 4.7 / 5.75 / 6.

## 14. Summary of the twin programme (27 Oct)

- The twin (our model, calibrated, β pinned at 5.71) reproduces our pipeline on real data at day 4 (0.8115 vs
  0.8099), day 6 (0.8319 vs 0.8320) and the eval events (0.8213 vs 0.8252 on the board).
- In that world the true-vector ceiling is about 0.90 on eval, so our model class can explain the board.
- Every estimator family tried on the twin saturates within 0.001 of our pipeline. Most of the headroom is the
  price of estimating vectors from little data, not something a better method of the kinds tried can recover.
- The part of reality our pipeline sees behaves exactly like the twin. Structure our pipeline cannot see is **not**
  excluded by this: a mechanism no feature captures would leave our score unchanged in both worlds.

What this means for finding the 0.0077:
1. **Real structure our pipeline cannot see** is the main remaining explanation. The tool that can find it is the
   assumption-light probe model from sections 4–6: run it on real data **and** on the pinned twin. A probe that beats
   our pipeline on real data but not on the twin has found real structure our model lacks; one that beats it on both
   has found a better estimator. The twin makes the probe's result interpretable, which it was not before.
2. **A better estimator of a kind not tried** remains possible; the twin (with truth, low noise) is where to look.

Artefacts: twins in `data/twin_b*` (about 0.4 GB each, 9 betas), logs in `data/twin_logs/`.

## 15. The assumption-light probe, real vs twin (27 Oct, `probe.py`)

Model: item embeddings learned from scratch (initialised from a plain truncated SVD of the click matrix, i.e. generic
MF, no sphere, no centring, no fine-tuned vectors); each candidate attends to the user's last 20 clicks and to the
items skipped in the user's previous 3 events; dot-product term + small MLP + item bias; a no-click utility from pooled
history; exact 11-way softmax; dropout 0.3, weight decay 0.01; early stopping on the last training day (day 3–4),
so the validation rows are untouched until the test. Combined with the pipeline's LightGBM on the `VAL_DAY=4` rows,
2-fold cross-fitted by event, paired bootstrap.

| | Probe alone, within / global | LightGBM within / global | LightGBM + probe: within gain | global gain |
|---|---|---|---|---|
| Real, d = 32 | 0.7145 / 0.7166 | 0.7985 / 0.8099 | +0.00003 [−0.00013, +0.00016] | −0.00001 [−0.00006, +0.00003] |
| Real, d = 64 | 0.6995 / 0.6982 | 0.7985 / 0.8099 | −0.00007 [−0.00022, +0.00008] | −0.00003 [−0.00006, −0.00000] |
| Twin β = 5.75, d = 32 | 0.7327 / 0.7321 | 0.8014 / 0.8115 | −0.00016 [−0.00047, +0.00011] | +0.00006 [−0.00004, +0.00015] |

- The first version had no initialisation, regularisation or early stopping and memorised the training events
  (train loss 0.008, validation flat at 0.567; every slate is unique, so free embeddings can identify events). Fixed
  before the numbers above.
- **The probe adds nothing to LightGBM, on real data or on the twin.** No structure in the raw click and skip
  sequences that our features miss was found, and no better estimator.
- Power caveat: the probe alone is about 0.08 below LightGBM within-event, so it can only find structure that is
  strong; a subtle mechanism worth less than about 0.001 would not show up.
- Side note: the probe does relatively worse on real data than on the twin (0.715 vs 0.733, while LightGBM is about
  level), so from-scratch learning finds reality slightly harder than our model world.

### Where the investigation stands

Tested and closed in this branch: user sharpness, link shape, item appeal, drift in taste and click propensity,
estimator families (exact likelihood, alternating MLE, joint MAP with priors, uncertainty shrinkage), a residual
popularity term, and an assumption-light sequence probe. The twin (validated at day 4, day 6 and eval) says our
model class can produce the top scores in principle, but every method tried saturates at our pipeline. Remaining
explanations for the 0.0077 are a structure too subtle for these probes, or an estimation idea of a kind not tried;
neither has a cheap, specific test left from this line of work.

## 16. Item exposure process and look-ahead counts (27 Oct)

`exposure_test.py describe` (train + eval files) and `exposure_test.py test` (`VAL_DAY=4` cache). Logs:
`data/exposure_describe.log`, `data/exposure_test.log`, `data/exposure_test_tilt.log`. Slates as taste evidence stay
closed (`docs/SLATE_EVIDENCE.md`); this section covers exposure rates, their dynamics and popularity only.

### How the generator shows items

- **Fixed per-item rate, heavy-tailed.** All 50,000 items appear in train (49,996 on day 0, 49,996 still on day 6);
  every eval item was shown in train. Impressions per item: median 107, p90 244, p99 554, max 1,739 (var/mean 76).
  The top 10% of items take 27% of impressions. Each slate has 10 distinct items.
- **No time dynamics.** Day-to-day counts per item fit a constant rate exactly: mean χ²(6 df) = 6.0, and 0.1% of items
  exceed p < .001. Hourly counts on day 2: mean χ²(23 df) = 22.9, 0.3% of items exceed p < .001. There are no bursts,
  no ageing, and no items entering or leaving. Train-week vs eval-week counts correlate 0.82, which is what
  constant-rate Poisson noise allows (day k vs k+1 is 0.80).
- **No response to clicks, for other users.** For sampled impressions on days 1–6, compare how often the item is
  shown to *other* users in (t, t+w] vs [t−w, t), clicked vs skipped impressions. The difference in mean
  log((after+1)/(before+1)) is +0.0005 [−0.0044, +0.0060] at 1h, +0.0025 [−0.0033, +0.0083] at 6h,
  −0.0003 [−0.0026, +0.0020] at 24h and +0.0014 [−0.0016, +0.0037] at 48h. Clicked items are shown slightly more
  both before and after the click (8.6 vs 8.2 per 6h), because popular items get more clicks. There is no feedback
  loop.
- **Re-shows to the same user come from the history.** 2.59% of candidates are in the user's last-20 clicks. The
  number of such candidates per slate is Binomial(10, 0.026) (0/1/2: 0.767/0.208/0.023 observed vs
  0.770/0.204/0.024). It hardly depends on history length (0.24–0.26 per slate for 1–20 history items), so roughly
  each slot is filled from the history with probability ≈ 2.6%. A clicked item is in the user's next slate 4.1% of
  the time, vs 0.12% after a skip and 0.03% by chance. Skipped items not in the history are re-shown at the same
  rate before and after (24h: 0.0033 vs 0.0032).
- **No dependence on time bucket, day_type or slot.** Click rate by slot is 0.0625–0.0632. Mean item popularity by
  slot is flat to ±0.001 on a log scale. The item mix by `tb` and by `dt` has χ²/df 1.003 and 0.996, the same as with
  labels permuted (0.999, 1.035).
- **Slates are tilted towards each user's popularity level (new).** Compare against a null of 10 independent draws
  without replacement, with probability proportional to train impressions. The slate's mean log-impressions has sd
  0.242 in real data vs 0.210 under the null. It correlates +0.25 with the same user's next slate (null +0.0005) and
  +0.37 with the mean popularity of the user's history clicks (null +0.0005). This also explains co-showing: popular
  item pairs co-occur 1.005× the independence product in real data vs 0.900× under the null. After removing history
  re-shows, 51 pairs exceed Poisson p < 1e-6, vs 3 in the null. These are small (median 7 co-shows over 7 distinct
  users, expected 0.3–1.5). The click-event rate barely moves with slate popularity (quintiles 0.626–0.643).
  `SLATE_EVIDENCE.md` held popularity fixed when it tested taste geometry, so it did not cover this popularity tilt.

### Do exposure counts predict the click beyond LightGBM?

Features per validation candidate, all label-free, with the row's own impression excluded. Before/after = impressions
of the item in the 1/6/24h before/after the event. "Targets only" = counted over the other validation targets, one
event per user, which is how counts behave in the eval file. Window = all train impressions in [c, T0+7d), the target
events, and train+eval combined (the eval-file analogue). Also: trend (24h vs the preceding 72h), age since first
impression, the item's rank and share inside the slate, and the slate tilt (current-slate mean, the user's
earlier-slates mean, and their interactions with the item's rate). Two increment tests, both 2-fold by user with a
paired bootstrap over users (300 resamples): (a) conditional logit a·logit(p_lgb) + w·z on clicked events; (b)
LightGBM residual boosting from `init_score = logit(p_lgb)` on the 141 features ± the group, measured against the
no-group control (control vs p_lgb: global +0.00000, within −0.00001).

| Group | (a) within gain | (b) global gain vs control | (b) within gain vs control |
|---|---|---|---|
| before 1/6/24h | −0.00007 [−0.00028, +0.00013] | −0.00002 [−0.00011, +0.00006] | −0.00005 [−0.00038, +0.00028] |
| after 1/6/24h, all users | −0.00022 [−0.00047, +0.00002] | +0.00002 [−0.00008, +0.00010] | −0.00007 [−0.00041, +0.00027] |
| after 1/6/24h, targets only | +0.00009 [−0.00015, +0.00035] | −0.00002 [−0.00010, +0.00006] | −0.00002 [−0.00034, +0.00027] |
| window counts (eval-file analogue) | +0.00001 [−0.00024, +0.00028] | −0.00002 [−0.00011, +0.00008] | +0.00017 [−0.00013, +0.00049] |
| trend + age | −0.00010 [−0.00030, +0.00012] | +0.00003 [−0.00007, +0.00010] | −0.00023 [−0.00059, +0.00009] |
| slate rank / share | −0.00023 [−0.00049, +0.00007] | −0.00001 [−0.00011, +0.00007] | −0.00013 [−0.00051, +0.00017] |
| all of the above | −0.00035 [−0.00073, +0.00004] | −0.00008 [−0.00021, +0.00003] | −0.00040 [−0.00074, −0.00003] |
| user slate popularity tilt | +0.00014 [−0.00008, +0.00036] | −0.00002 [−0.00011, +0.00007] | −0.00022 [−0.00055, +0.00015] |

- On its own, every count does what `i_imp` does: within-event AUC 0.512–0.524, against 0.524 for `i_imp`. The
  counts are noisy estimates of one constant rate: log `tot_all` vs `i_imp` correlate 0.993, the window count 0.967,
  the 24h-before count 0.945. The "after" counts have nothing extra to offer, because exposure does not respond to
  clicks.
- **No group adds anything.** Every CI covers 0, except "all of the above" in (b), which overfits slightly
  (−0.0004 within).
- **Eval-file / look-ahead counts do not help.** Note: whether using the eval file at train time is allowed by the
  competition rules is unconfirmed. Given these results, the question does not need settling for exposure features.

### Verdict

Exposure is **not** the missing mechanism. The generator shows items at a fixed heavy-tailed per-item rate, with no
time dynamics and no click feedback. It fills about 2.6% of slots from the user's history, and tilts slates towards
the user's popularity level. Our features already see each of these: `i_imp`/`i_ctr`, the `in_hist_*` features, and
`h_pop_mean`/`pop_vs_hist` (the tilt correlates 0.35 with `h_pop_mean`). None of them, look-ahead included, moves the
validation score. The tilt is the only new fact about the generator, and it carries no click signal beyond the model.

## 17. Real-vs-twin classifier and its power check (27 Oct, `twin_discrim.py`)

A classifier two-sample test ([Lopez-Paz & Oquab 2017, arXiv 1610.06545](https://arxiv.org/abs/1610.06545)): LightGBM
tries to tell real rows from pinned-twin rows (β = 5.75), with and without the click label. Folds by user. The gain
from adding the label measures whether clicks follow different rules in the two worlds. Logs:
`data/twin_logs/discrim_A.txt`, `discrim_B.txt`, `discrim_control_b6_vs_b5.75.txt`.

**A. All 141 pipeline features + our prediction (VAL_DAY=4 rows).** Features alone separate the worlds at AUC 0.999,
so the label cannot add anything. The cause is a twin construction bug: `twin_ceiling.py` makes up the 2-week warm-up
history from popularity-drawn slates. Repeat items in the warm-up are 0.05% in the twin vs 9.7% in reality, and most
of a last-20 history is warm-up (`h_uniq_ratio`, `h_pop_mean` are the top features). The real warm-up is not
special: the share of history clicks repeating an earlier one is about 10% on every day from −7 to +6. A fixed twin
should copy the real warm-up history. Per-feature probes, (f, p, y) vs (f, p): no feature gains more than +0.0001.

**B. 33 raw features the pipeline does not build** (slot, hour, gaps, item age, item and user-item impressions and
clicks before and after, time to next showing, user's next event; `in_hist` dropped as warm-up-dependent; half the
users, 3.4M rows per world). Label gain +0.0003 past-only (0.5718 → 0.5721), +0.0001 with future features. Largest
per-feature probe: within-slate rank of prior impressions, +0.0042; the rest +0.002 or less.

**Power check.** The same test between the β = 6 and β = 5.75 twins, whose LightGBM scores differ by 0.0086 (about our
gap to #1): label gain +0.0001 past-only, +0.0014 with future, best single feature +0.0003. **The test is close to
blind at gap scale**, because single clicks are too noisy. So B's negatives carry little weight. The +0.0042
impression-rank probe is far above the control and is a real twin-vs-reality difference. It is most likely the
twin's missing item-appeal term (true vectors are centred, §9), which our model already covers through popularity
features; §16 finds no exposure feature adds anything beyond the model.

**Verdict.** The twin-based line is retired. Its instruments cannot resolve a gap-sized mechanism, and every model-side
test inside it came back at our level. Next: assumption-free modelling (strong sequence model or raw features into
LightGBM), judged on the real validation split only.

## 18. Has-click lever, other teams' public notes, item-vector diversity (27 Oct)

**Has-click (twin, VAL_DAY=4).** With our within-event shares fixed, only the per-event has-click mass is swapped:

| Has-click mass | Has-click event AUC | Global |
|---|---|---|
| ours (sum of LightGBM p) | 0.661 | 0.8115 |
| true taste, c_u from the prior | 0.714 | 0.8145 |
| true taste, c_u Bayes posterior from past events | 0.731 | 0.8161 |
| truth | 0.760 | 0.8198 |

Most of the has-click headroom runs through taste (slate quality). The c_u part is information-limited: median 5 past
events per validation user. Our `u_noclick_util` correlates 0.598 with true c_u, against 0.580 for the Bayes
posterior with true taste. Closed. On real data, an event-level recalibration of LightGBM (cross-fitted shallow trees
on event summaries and lag) gives +0.00015 [+0.00002, +0.00029] global; calibration by lag is flat.

**Other teams' public material** (subagent search, 27 Oct; links verified by the agent):
- [prjkt-avengers status report](https://github.com/Jeremiah2077/prjkt-avengers-report) (4th, 0.8287, on 26 Oct).
  - About 95% of their gap to a true-item-table oracle is item-vector error.
  - Their best single models score 0.816–0.820, and they gain by stacking diverse item-embedding families.
  - Their 26 Oct board snapshot marks 15th place at 0.8241; this conflicts with our note of 23rd at 0.8252.
- [ACTOR-ALCHEMIST/tech-arena-phase1](https://github.com/ACTOR-ALCHEMIST/tech-arena-phase1): probably the same
  team's inference package (inferred, not confirmed).
  - Local validation Jan24 0.8089, Jan25 0.8226, Jan26 0.8320; ours is 0.8099 at day 4 and 0.8320 at day 6.
  - 323 features: co-click, implicit ALS with fold-in, SGNS, spectral, several sphere fits with a Procrustes
    consensus. A WideSlate network with an 11-way softmax.
  - It trains on all events of a multi-day window after one feature snapshot.
- [ATU](https://github.com/jancastachova/techarena2026-atu) (0.818): all clicks as context in both directions,
  shared item vectors, seed-averaged MF.
- [Orbit](https://github.com/Engr-Riaz-Ahmad-Butt/techarena-ctr-prediction) (0.809): exposure-aware ALS.
- No top-5 team has public code. No published simulator matches the data; it is most likely a custom generator.
- Official sources: Phase One ends 4 Nov, a Selection Phase follows on 5–6 Nov, and the top 15 are announced
  9 Nov. The FAQ and rules sit behind the team login.

**Item-vector diversity** (`diversity_test.py`, VAL_DAY=4). LightGBM residual on logit(p_lgb) with the 141 features
± each family, 2-fold by user:

| Family | Alone, within | Gain, global | Gain, within |
|---|---|---|---|
| consensus of 6 sphere fits (K_SVD 12/14/16, seeds) + disagreement | 0.7923 | +0.00016 [+0.00002, +0.00027] | +0.00014 [−0.00025, +0.00055] |
| implicit ALS d = 16 | 0.7228 | −0.00001 | −0.00001 |
| spectral co-click d = 16 | 0.5394 | +0.00003 | −0.00003 |

The refits agree with the pipeline's sphere at a median cosine of 0.997–1.000. Item-vector error comes from the
finite data, not from fitting noise, so averaging refits of the same data cannot remove it.

**Neural model with more data.** ChoiceNet warm start on the day-6 split: within 0.8072 vs LightGBM 0.8210, a gap
similar to day 4 (0.783 vs 0.7985). Blend gain −0.00000. Closed.

**Open lead.** If the ACTOR package is the 0.8287 team, a model equal to ours on validation scores about +0.0035
higher on the board. That points at how the final training set is built (cutoff spacing, targets per cutoff), not at
the model. Testing half-day cutoffs (`STEP_H=12`) on the day-4 split next.

**Half-day training cutoffs** (`STEP_H=12`, VAL_DAY=4, same flags): 2,455,770 training rows (about double),
validation AUC 0.80983 against 0.80993 with daily cutoffs. More snapshots of the same data add nothing. Training-set
construction is not the lead; log in `data/twin_logs/val_step12.txt`.

## 19. Fine-tuning length and what other teams' code shows (27 Oct)

`ft_epochs_test.py`, VAL_DAY=4, taste term only (Rocchio on the 8-sphere):

| Fine-tune epochs | Within-event AUC | Median cosine to the 8-epoch sphere |
|---|---|---|
| 8 (pipeline default) | 0.7922 | 1.000 |
| 24 | 0.7898 | 0.994 |
| 64 | 0.7797 | 0.962 |

Longer fine-tuning overfits; 8 is right. The other team's "long" 64/128-epoch sphere must use a different recipe,
which their package does not show.

**What the other team's public code shows.** Read for ideas only; their packaged predictions were not used.
- The package rebuilds only the features of their small blend network (5% weight). The main model V30 ships as
  frozen predictions, with no training code.
- Their status report: best single models 0.8159 / 0.8195 on their holdout, full stack 0.8273, board 0.8287. Several
  rented GPUs run many fits in parallel, and a family is rebuilt only for +0.0005.
- Their networks take engineered features, not item IDs. There are no per-item parameters, so they do not memorise.
- The lesson: their edge is stacking many *diverse*, moderately strong model families (+0.008 from stacking), not a
  trick and not one big model. Our blends gained only +0.0015, because every component shares the same features and
  taste vectors.

## 20. Learned blends and a diverse user family (27 Oct; `val_bag.py`, `learned_blend.py`, `freshmf.py`)

Validation (VAL_DAY=4) predictions of each family on the same rows, with probit-rank inputs and 2-fold cross-fitting:

| Model | Val AUC |
|---|---|
| bagged LightGBM, final-mode recipe (BAG + BACKBONE) | 0.80971 |
| SlateNet | 0.81035 |
| ChoiceNet (warm start) | 0.79091 |
| FreshMF (free per-user taste fitted on own slates, SVD history similarity) | 0.58818 (within 0.5743) |

- **Learned linear blend vs the bag:** +0.00077 [+0.00061, +0.00093]. Weights: bag 0.62, SlateNet 0.66,
  ChoiceNet 0.03, FreshMF −0.01.
- **Extra families on top of bag + SlateNet:** −0.00002. ChoiceNet is fairly distinct (rank correlation 0.896) but
  adds nothing.
- **FreshMF overfits by epoch 4:** a median of 5 events per user is too little for free user vectors. The Rocchio
  average works because it fits no free per-user parameters.
- **Bag + SlateNet is already `v68_nn25`.** The board preferred a 25% network weight over 30–50%; validation prefers
  about 50%, so this blend would not beat the board.
- **Context-aware blending** (gating by lag, history length, activity, popularity; tree stackers) is −0.00003 to
  −0.0010 against fixed weights. Bag and SlateNet have rank correlation 0.99, so there is no "which model when"
  structure to learn.

Verdict: no new submission. Fixed-weight blending is the right method for our models, and our families are not
diverse enough for stacking to pay.

## 21. Slow-starter check on the real board (27 Oct; `run_slowstart_subs.sh`)

Models that might gain more from the full data than LightGBM were trained in final mode on all 7 train days and
submitted on their own:

| Submission | Public board | Predicted from validation | vs plain LightGBM `v24_lgb` (0.823576) |
|---|---|---|---|
| ChoiceNet warm start | 0.804001 | 0.80–0.81 | −0.020 |
| ChoiceNet free 16-d | 0.764887 | 0.76–0.78 | −0.059 |
| FreshMF | 0.625919 | ~0.59 | −0.198 |

Every score landed where the day-4 and day-6 validations predicted. Validation does not hide slow starters for these
families, and it ranks models in the same order as the board. Neural and per-user families are closed.

## 22. Stacking diverse families (27 Oct; `familyb_test.py`, `run_configs.sh`)

The other team gains +0.008 by stacking families built on different feature sets. Tested the same mechanism on our
models (VAL_DAY=4, probit-rank logistic stack, 2-fold cross-fitted, gain over bag + SlateNet at 0.81049):

| Family | Alone | Rank corr. with bag | Added to bag + SlateNet |
|---|---|---|---|
| B: no taste features (ALS, spectral, starter co-click, plain counts; trained on validation rows, out of fold) | 0.73475 | 0.725 | +0.00000 [−0.00004, +0.00005] |
| C2: full pipeline without sphere, posterior or skip weighting (MF + FT + EV) | 0.79590 | 0.945 | +0.00002 [−0.00000, +0.00005] |
| C3: full pipeline, sphere + posterior only (no MF/FT/EV) | 0.78097 | 0.890 | −0.00000 |
| C2 + C3 | | | +0.00004 [−0.00000, +0.00008] |

Strong and fairly different families still add nothing. The main model already contains what each of them knows, so
their distinct part is noise. The other team's stacking gain makes up for single models that each lack part of the
signal (their best single model is 0.8195 on their holdout, below our single LightGBM on the board). Ours does not
lack it. The stacking route is closed for our models.

## 23. Slates as a mixture of recommender "agents" (27 Oct; `source_mix_test.py`)

Reading the theme ("multiple agents compete for attention") as several recommender agents filling slots: if one
agent is taste-aware, shown items should have extra mass at high taste cosine even though slate means look random.
Test on 282,368 events of days 4–7 (users with ≥ 5 clicks before day 4; Rocchio taste from data before day 4;
history re-shows excluded):

| Cosine to the user's taste | Shown | Other users' slates (shuffled) | Ratio |
|---|---|---|---|
| > 0.5 | 0.0868 | 0.0852 | 1.019 |
| > 0.7 | 0.0185 | 0.0180 | 1.027 |
| > 0.8 | 0.0050 | 0.0049 | 1.027 |
| best item per slate (mean) | 0.5331 | 0.5332 | — |

The excess at > 0.7 is 0.0005 absolute. Even if a taste-aware agent's items cleared 0.7 half the time, that implies
about 0.1% of slots. So no taste-aware source. The sources visible in the data are history re-shows (about 2.6% of
slots) and a popularity-tilted random draw; our features already cover both (§16). The slate generator holds no
hidden signal.

## 24. Context-dependent taste (27 Oct; `context_taste_test.py`)

Static taste was tested over time order, not over context. Taste from a user's pre-cutoff clicks in the same context
as the VAL_DAY=4 event vs in other contexts, subsampled to equal counts; within-event AUC on clicked events:

| Context | Events | Same-context taste | Other-context taste | Difference |
|---|---|---|---|---|
| time bucket | 21,683 | 0.7643 | 0.7638 | +0.0004 [−0.0030, +0.0036] |
| day type | 21,792 | 0.7692 | 0.7684 | +0.0009 [−0.0024, +0.0043] |

Taste does not depend on time of day or weekday versus weekend. The other team's same-bucket features target an
effect that is not there.

## 25. Eval construction (27 Oct)

- 1,453 eval users (2.7%) never appear in `train.csv`; 80% of them have warm-up-only histories.
- All 363,009 eval-history clicks inside the training window match a training event click, as do the training
  histories. The training file is the complete simulation for that window: eval histories reveal no hidden clicks.
