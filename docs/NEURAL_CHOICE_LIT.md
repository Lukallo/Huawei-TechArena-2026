# Neural choice model: literature and design (issue #23, 27 Oct)

Goal: a model that learns the taste geometry from raw clicks and skips instead of inheriting ours
(8-dim unit sphere, no item bias, one taste direction per user). The twin cannot test that geometry, because the
twin was built from our own estimates (`docs/PROBE_TRANSFORMER.md` §17). Every source below was read beyond the
abstract. What each one means for us is stated next to it.

## 1. Neural discrete choice

- **RUMnet**, Aouad & Désir 2022 ([arXiv 2207.12877](https://arxiv.org/abs/2207.12877)).
  - Utilities are neural networks of product and customer features, averaged over K sampled latent effects.
  - Any random-utility model can be approximated this way.
  - Out of sample, it is the most accurate model on Expedia hotels (400k searches, 39 alternatives). Accuracy: MNL
    0.306, latent-class MNL 0.317, TasteNet 0.413, RUMnet best.
  - On synthetic data, the log-likelihood barely depends on network depth, width or K. Even "highly over-parametrized"
    RUMnets almost recover a well-specified model.
  - Model-free random forests degrade in some regimes.
  - **For us:** a choice-structured network (softmax over the slate, outside option) is safe to over-parametrize. A
    generic classifier is not.
- **L-MNL**, Sifringer, Lurkin & Alahi 2020 ([arXiv 1812.09747](https://arxiv.org/abs/1812.09747)).
  - Splits utility into a knowledge-driven part plus a neural part.
  - It beats MNL and nested logit on several datasets.
  - §5.2.4: putting *identical or strongly correlated variables in both parts* degrades the knowledge-driven
    estimates, because the network soaks up their effect.
  - **For us:** this is the argument against feeding the network our engineered taste features in a *diagnostic* run.
    It would absorb them, and we could not tell whether it learned anything new (see §4).
- **TasteNet-MNL**, Han et al. 2020 ([arXiv 2002.00922](https://arxiv.org/abs/2002.00922)).
  - A network maps person features to taste parameters inside an MNL.
  - It is TasteNet in the RUMnet table above (0.413 vs MNL 0.306 on Expedia).
- **Context effects (IIA violations).**
  - **DeepHalo**, Zhang et al. 2026 ([arXiv 2601.04616](https://arxiv.org/abs/2601.04616)): utilities depend on
    the other alternatives in the set, with the order of interaction under control. Lowest NLL on Hotel, SFOshop and
    SFOwork; "MNL and MLP do not account for context effects".
  - **Transformer Choice Net** ([arXiv 2310.08716](https://arxiv.org/abs/2310.08716)): attention across the
    candidate set.
  - **For us:** one attention layer across the 10 candidates is the cheap way to let the model find slate
    composition effects. The repo's SlateNet already has one. The repo found slate composition carries no signal
    (`docs/SLATE_EVIDENCE.md`), so this is a check, not a bet.
- **LCM4Rec**, Krause & Oosterhuis, RecSys 2025 ([arXiv 2507.20035](https://arxiv.org/abs/2507.20035)).
  - Learns the error distribution of the choice model non-parametrically (kernel CDF), with utility u·v + c_j.
  - Wrongly assumed noise mainly biases preference *recovery*. The KL to true choice probabilities degrades, while
    NLL, nDCG and accuracy often stay competitive.
  - **For us:** with i.i.d. noise of any shape, the *ranking* inside a slate is the ranking of u·v, so a non-Gumbel
    error mostly moves global calibration, not within-event AUC, which is where our gap is. Low priority. Note that
    their utility keeps an item constant c_j.

## 2. Dot product vs learned similarity, embedding geometry

- **Rendle et al. 2020** ([arXiv 2005.09683](https://arxiv.org/abs/2005.09683)).
  - Tuned matrix factorization beats NCF's MLP similarity on the NCF benchmarks.
  - An MLP needs a lot of capacity and data to learn a plain dot product, and the error grows polynomially with
    dimension.
  - **For us:** keep an explicit dot product u·v as the backbone of the score. Add an MLP *beside* it for whatever the
    dot product misses, never instead of it.
- **Popularity as a rank-one direction**, Cheng 2026 ([arXiv 2606.21275](https://arxiv.org/abs/2606.21275)).
  Single author, weak evidence, but the mechanism is general.
  - With a dot-product softmax, the optimal score contains log p(i). After centring, that term becomes a shared
    rank-one popularity direction in the embeddings.
  - Separating log p(i) from the dot product removed 98.6% of that energy.
  - **For us:** this is a plausible reading of our odd PC9 (lower variance, sphere-like shape, correlated −0.15 with
    impressions). Give the model an explicit item bias, so popularity does not leak into the taste dimensions.
- **Embedding scaling in CF** ([arXiv 2509.15709](https://arxiv.org/abs/2509.15709)): larger embedding dimension
  does not help monotonically. **For us:** sweep d ∈ {8, 16, 32} with weight decay instead of picking a large d.

## 3. Networks vs gradient boosting on engineered features

- **Grinsztajn et al. 2022** ([arXiv 2207.08815](https://arxiv.org/abs/2207.08815)): trees beat networks on
  tabular data. Networks are biased towards smooth functions, are hurt by uninformative features, and are
  rotation-invariant where the data is not.
- **On Embeddings for Numerical Features**, Gorishniy et al. 2022
  ([arXiv 2203.05556](https://arxiv.org/abs/2203.05556)): piecewise-linear and periodic embeddings of each scalar
  feature close much of that gap for MLPs.
- **TabM**, Gorishniy et al. ICLR 2025 ([arXiv 2410.24210](https://arxiv.org/abs/2410.24210)).
  - An MLP with BatchEnsemble-style shared weights (k = 32 implicit members, separate adapter on the first layer).
    Best deep model on 46 datasets and competitive with GBDTs.
  - The individual members are "weak and overfitted"; the joint prediction generalizes.
  - Numerical embeddings add more on top.
  - **For us:** if engineered features go into the network, they go through numerical embeddings, and the network is
    an ensemble (TabM heads or several seeds). Expect it to *match* LightGBM on those features, not beat it. The
    repo's SlateNet already did this and blended for +0.0003.
- **RealMLP**, Holzmüller et al. 2024 ([arXiv 2407.04491](https://arxiv.org/abs/2407.04491)): tuned default MLPs
  with robust scaling and numerical embeddings reach GBDT level, and GBDT + MLP ensembles beat either alone.

## 4. Should the network get ALL inputs?

Yes for the submission model, no for the diagnostic. So we train both and compare.

- **For the submission:** use everything — raw IDs, raw sequences, and all 141 engineered features. That is the
  strongest predictor, and we keep it if it adds to LightGBM in a blend.
- **For the question "is our geometry wrong?":** three reasons not to use the engineered features.
  1. L-MNL §5.2.4: the network absorbs any input it shares with the structural part.
  2. Our engineered taste features already encode the 8-dim sphere. A network fed them can score well by copying
     the sphere, and we learn nothing. SlateNet is exactly that run, with +0.0003.
  3. Free item IDs plus unique slates let a network memorise events. `probe.py` v1 reached train loss 0.008 and
     val 0.567. Raw-only runs need dropout, weight decay and early stopping on held-out days.

  So the raw-only branch is the test. The full model is the product.

## 5. Design: `choicenet.py`

Per event: 10 candidates plus a no-click option, trained with the exact 11-way softmax (the generator's own
structure, §1 RUMnet). The utility of candidate j:

    U_j = u·v_j  +  b_j  +  g(u, v_j, raw_j)  +  [h(PLR(engineered_j))]  +  slate-attention term
    U_none = c(user summary, slate summary)

| Block | What | Size |
|---|---|---|
| Item embedding v | Learned, dimension d ∈ {8, 16, 32}, free norm; init random (assumption-free) or SVD (faster) | 50k × d (0.4M–1.6M) |
| Item bias b | Explicit, so popularity does not enter v (§2) | 50k |
| User tower | Attention pooling over clicked items (last 20 + warm-up), skipped items of past events (type embedding), time-gap embedding. Outputs K ∈ {1, 2} taste vectors (K = 2 tests "one taste direction") | 2 layers, width 64–128, ~0.2M |
| g | MLP on [u, v_j, u⊙v_j, raw item and user-item counts], beside the dot product (§2 Rendle) | 2 × 128, ~50k |
| Slate attention | 1 layer across the 10 candidates (§1 context effects) | ~30k |
| h (full model only) | PLR embeddings of the 141 pipeline features → MLP (§3) | ~0.3M |
| Ensembling | 4 seeds, or TabM heads | ×4 |

About 1–2M parameters, mostly the item table. Data:
- about 430k clicked events, 250k no-click events and 580k warm-up clicks (click-only);
- the median item has about 20 clicks, which is why d and weight decay are swept rather than fixed;
- train on events before day 3, early-stop on days 3–4, score on the `VAL_DAY=4` rows against LightGBM's 0.80993.

### Runs and what each answers

| Run | Inputs | Question | Pass mark |
|---|---|---|---|
| R8 | raw only, d = 8, unit norm, K = 1 | Does the network reproduce our sphere model? (calibration) | within-event close to the structural score |
| R-free | raw only, d = 16/32, free norm, item bias, K = 2, slate attention | Is there taste structure beyond our geometry? | beats R8 within-event by > 0.002 |
| E | engineered only (≈ SlateNet) | Reference | — |
| R+E | everything | Submission candidate | adds > +0.0005 global to LightGBM in a blend, CI above 0 |

R-free vs R8 is the experiment. If it fails, our 8-dim geometry is confirmed by a model that was free to differ. If
it wins, the margin says how much of the gap a new geometry explains, and the R-free item vectors can go straight
into the pipeline as new features.

## 6. Results (27 Oct, `choicenet.py`, VAL_DAY=4 rows; logs in `data/cn_logs/`)

LightGBM reference: within-event 0.7985, global 0.8099. "Gain" is LightGBM + ChoiceNet, 2-fold cross-fitted, 95% CI.

| Run | Within | Global | Within gain | Global gain |
|---|---|---|---|---|
| Round 1 (later tokens allowed; heavy memorisation, train loss down to 0.46) | | | | |
| free 32-d, SVD start | 0.7203 | 0.7252 | −0.00001 [−0.00019, +0.00014] | +0.00003 [−0.00002, +0.00007] |
| free 32-d, random start | 0.5732 | 0.5747 | −0.00017 [−0.00036, −0.00000] | −0.00001 |
| 8-d sphere copy (R8) | 0.6560 | 0.6631 | −0.00007 | 0.00000 |
| Round 2 (causal tokens) | | | | |
| warm start from fine-tuned 14-d vectors, prior 10, K = 1 | 0.7832 | 0.7909 | −0.00003 [−0.00034, +0.00025] | +0.00005 [−0.00001, +0.00010] |
| warm start, prior 3, K = 2 | 0.7826 | 0.7907 | +0.00001 [−0.00023, +0.00031] | +0.00004 [−0.00001, +0.00008] |
| free 16-d, SVD start, WD 0.05, dropout 0.4 | 0.7157 | 0.7229 | +0.00006 [−0.00005, +0.00015] | +0.00001 [−0.00001, +0.00003] |

- Learned from scratch, the network reaches 0.72 within-event; the hand-built 8-d estimator reaches about 0.79.
  The data is too thin per item (median about 20 clicks) for free embeddings. Memorisation set in by epoch 2–3 in
  every run.
- Warm-started from our vectors and free to move them, the network ends slightly *below* where it started and adds
  nothing to LightGBM. A second taste vector per user (K = 2), a free item bias and attention across the slate do not
  help.
- Caveat: the warm-start runs early-stop on days 3–4, which the day-4 fine-tuned vectors were trained on, so their
  early-stop scores (0.89) are inflated and the epoch choice is biased early. The validation rows are clean.
- Verdict: a neural choice model, from scratch or warm-started, finds no structure beyond the pipeline. This is
  not the missing step.
