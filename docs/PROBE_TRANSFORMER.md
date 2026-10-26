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
