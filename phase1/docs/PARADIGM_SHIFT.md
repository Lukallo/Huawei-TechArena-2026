# Paradigm shift (issue #23, branch `paradigm-shift-adarsh`)

Living notes. The repo's earlier conclusions are treated as hypotheses to break, not as facts. Where an
earlier test is trusted, the reason is written next to it.

## Why

Public board, 26 Oct 2026 (us = Learn2RecSmartly):

| Tier | Teams | Public AUC |
|---|---|---|
| 1 | free lunch, CSDT, P3 Labs, YLZ, Slopify67 | 0.8320–0.8329 |
| 2 | The Dark Triad … The Clanker Program (12 teams) | 0.8266–0.8300 |
| 3 | HackBots … NextClick AI, **us 23rd at 0.825154** | 0.8233–0.8257 |

Three tiers rather than a smooth spread suggest one or two discrete steps, not polish. Five teams sit within 0.0009 of each
other at the top, which looks like a shared ceiling. Our score has not moved since 25 Oct (it was 20th then).

## Hypothesis 1: users differ in choice sharpness (taste-vector length)

### What the earlier tests could and could not see

- **Items: the sphere is supported.** `cluster_diag.py` measured principal-component kurtosis on the *raw, unnormalised*
  fine-tuned item vectors and got −0.55, the uniform-sphere value (a Gaussian gives 0). `sphere_exp.py` found that forcing
  equal item length beat the estimated lengths. Both are real evidence that item length carries little.
- **Users: never tested.** Every geometry decision was scored with `within_auc` (`taste_exp.py:31`), which ranks the 10
  candidates of one clicked event. A per-user length multiplies all 10 scores by the same number, so it cannot change
  that ranking. The test was blind to user length by construction. `user_geom.py` normalised the user vectors before
  checking uniformity, so it was blind too. A uniform direction does not imply unit length: an isotropic Gaussian, the most
  common simulator default, also has uniform directions.
- **The twin cannot see it either.** `twin.py` builds unit users and one global β, so "near the information limit" holds
  only inside that assumption.
- **The item vectors are learnt without the no-click option.** `pipeline.py:514` fine-tunes on clicked events only, with a
  softmax over the 10 candidates, so the 37% no-click events, where scale information lives, never touch the vectors.
- **Per-user β was proposed but never run.** It appears only in `docs/REFRAME.md` (A3) and two reports.

### Why it would matter for global AUC

User length = a personal β_u. A sharp user's best item should get about 0.9, a diffuse user's about 0.2. One global β
flattens this, and global AUC compares rows across events. Under MNL with an outside option, has-click depends on
β_u × slate quality against c_u, so with one β the per-user no-click fit (UCU) absorbs sharpness wrongly. The repo's own
self-consistency gap (actual 0.8305 vs 0.8268 expected under our probabilities: reality is more deterministic than our
logit) is what heterogeneous sharpness would produce.

### Literature

- Swait & Louviere (1993), *The role of the scale parameter in the estimation and comparison of multinomial logit
  models*, J. Marketing Research 30(3). In MNL the utility scale is inversely related to the error variance, and if the
  scale differs across groups, taste weights are confounded with it. [abstract](https://acnpsearch.tweb-dev.unibo.it/singlejournalindex/5855985),
  [WCTR follow-up stating the confound](https://wctrs-society.com/wp-content/uploads/abstracts/antwerp/Segment%20301%20of%20WCTR98_Antwerp_Vol3.pdf)
- Fiebig, Keane, Louviere & Wasi (2010), *The generalized multinomial logit model: accounting for scale and coefficient
  heterogeneity*, Marketing Science. Scale-heterogeneity models beat mixed logit on BIC/CAIC in all ten datasets they
  tried; much of the apparent taste heterogeneity was a pure scale effect.
  [INFORMS](https://pubsonline.informs.org/doi/fpi/10.1287/mksc.1090.0508), [working paper](https://economics.sas.upenn.edu/sites/default/files/filevault/event_papers/Empirical120420080.pdf)
- Hess & Train, *Correlation and scale in mixed logit models*. G-MNL cannot be read as pure scale heterogeneity when other
  correlation is present, so a positive test needs a matched null. [PDF](https://eml.berkeley.edu/~train/papers/scale.pdf)
- Hensher et al. (2010), *Does scale heterogeneity across individuals matter?* Scale heterogeneity alone can be inferior to
  MNL in some data, so the literature prior is mixed. [Curtin](https://espace.curtin.edu.au/handle/20.500.11937/4120),
  [Sydney](https://ses.library.usyd.edu.au/handle/2123/19338)
- Embedding length and popularity: with dot-product scoring, length carries frequency or popularity; cosine removes it.
  [Google candidate generation](https://developers.google.com/machine-learning/recommendation/overview/candidate-generation),
  [Google similarity measures](https://developers.google.com/machine-learning/clustering/dnn-clustering/supervised-similarity),
  [When does embedding magnitude matter? (arXiv 2602.09229)](https://arxiv.org/pdf/2602.09229)
- Simulator conventions. RecSim scores documents by user·document dot products, with a no-click option, and leaves the
  choice model configurable. [RecSim (arXiv 1909.04847)](https://arxiv.org/abs/1909.04847). Synthetic generators often
  draw latent vectors from Gaussians: [Welfare-optimized recommender systems (arXiv 2206.13845)](https://arxiv.org/pdf/2206.13845),
  [GenRec (arXiv 2407.16594)](https://arxiv.org/html/2407.16594v1), [LAFS (arXiv 2409.14078)](https://arxiv.org/pdf/2409.14078).
  None of these is the Huawei generator; they show that Gaussian-length users are a common default.

Honest read: the literature makes scale heterogeneity plausible and common in real choice data. It says nothing specific
about this generator. The data has to decide.

### Tests (battery 1: `ps_scale_tests.py`)

Run `VAL_DAY=4 K_SVD=14 python ps_scale_tests.py real|null|hetero`. Every pre-cutoff click (warm-up and train) goes to
fold A or B at random, and each event is scored with the other fold's taste, so estimation error is independent across
folds. `null` re-simulates the clicked item on the real slates with one β = 4.7 (our current assumption); `hetero` gives
users Gaussian lengths, √(χ²₈/8), as a power check.

| Test | Question | Heterogeneity predicts |
|---|---|---|
| U1 | Is a user's fitted sharpness stable across folds (partial correlation, controlling click counts)? | real > null, close to hetero |
| U2 | Do sharp users click more often? | > 0 (length raises the log-sum-exp against a fixed no-click) |
| I-scale / I-bias | Same stability test for an item multiplier and an item bias | real > null if items have length or bias |
| L1 | Shape of the link f(cos) inside the softmax | curvature beyond what the null shows |
| U5 | Per-user scale applied to the `VAL_DAY=4` events: within, global and has-click AUC | gains, with CIs |
| U6 | Validation top-1 calibration by pre-cutoff sharpness tercile | gap grows with sharpness |

### Results (26 Oct, `VAL_DAY=4`, cutoff day 4)

**Verdict: per-user sharpness is not the missing mechanism. Closed.**

U1, partial correlation of a user's fitted scale across folds (±2 SE). Seeds are fold/simulation seeds on the same data,
so they show stability rather than independent replication:

| Users (clicked events per fold) | real (seeds 7 / 8 / 9) | null, one β | hetero, Gaussian lengths |
|---|---|---|---|
| ≥ 3 (~10.4k users) | +0.153 / +0.154 / +0.150 (±0.020) | +0.156 / +0.140 / +0.160 | **+0.384** |
| ≥ 6 (~3.4k) | +0.144 / +0.154 / +0.192 (±0.035) | +0.135 / +0.144 / +0.153 | **+0.479** |
| ≥ 10 (~1.1k) | +0.219 / +0.230 / +0.213 (±0.060) | +0.130 / +0.136 / +0.180 | **+0.587** |

- The test has power: Gaussian-length users (length CV ≈ 0.24) push the correlation to 0.38–0.59. The real data sits on
  the one-β null for ordinary users. Only the heaviest ~1.1k users show a small excess (+0.07). That implies a length
  spread of about 0.1 at most, and part of it is likely an artefact (see the caveat below).
- U5, applying an empirical-Bayes per-user scale to the validation events: within +0.00000, global **+0.00001**
  [−0.00001, +0.00003], has-click event AUC 0.6263 → 0.6263, at every prior strength. Nothing to take.
- U6, validation top-1 calibration by pre-cutoff sharpness tercile: gaps −0.008 / −0.006 / −0.009, flat. Heterogeneity
  predicted a gap that grows across terciles.
- U2, sharp users clicking more often: +0.020 (±0.020). Uninformative, because the null keeps the real has-click flag.

**Items (I-scale, I-bias): nothing beyond the null.** Item multiplier, real +0.24 / +0.34 vs null +0.23 / +0.27 (≥4 / ≥8
clicks per fold). Item bias, real +0.40 / +0.51 vs null +0.51 / +0.52. The sphere for items stands.

**Link shape (`ps_link_tests.py`): a small bend, no usable mechanism.**
- Real data: the link is straight for liked candidates and compressed by about 10% for disliked ones (at cos −0.75:
  −3.42 against −4.0 for a straight line). The null is straight. The ±1 knots are noisy (8-dim cosines rarely pass ±0.75).
- The bend is strongest for rare items (bottom click tercile, 13 or fewer pre-cutoff clicks), but it persists on slates
  where every candidate has 10 or more clicks.
- A floor mixture (a share ε of clicks ignores taste) fits ε = **0.006** on real data and 0 on the null. A taste-blind
  click share is ruled out as a material mechanism.

**Caveat found along the way: item vectors are not cross-fitted.** The users are cross-fitted, but the fine-tuned item
vectors (`ft_c…npz`) were learnt from all pre-cutoff clicks, including the events scored here. Rare items' vectors
therefore partly encode the users being scored. That explains why, on real data, the apparent scale is higher for rare
items (link slope 6.1 vs 5.0 for common items; the null is flat at 3.6–3.9), and why the real global scale (5.33) beats
the null (3.77). The artefact pushes *toward* finding user heterogeneity, and the real data still matches the null, so the
user verdict is conservative. Any future test comparing real data to a simulated null needs cross-fitted item vectors too.

**Side observation, not followed up:** with cross-fitted taste, the real data's repeat coefficient is 0.019, against
0.167 in the pipeline. The null gives 0.85, but it is not comparable: its repeat flag comes from real histories, while its
true tastes were built from real clicks. A clean repeat test needs a twin with simulated histories (`twin.py`).
