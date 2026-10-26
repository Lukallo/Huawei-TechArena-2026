# Probe transformer: an assumption-light model to find where we fall short (issue #23)

Plan written 26 Oct 2026. Nothing below has been run yet except the sensitivity check in section 1.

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

## 4. The probe model

**Purpose:** a model whose only assumptions are "the user's past events predict the next choice" and "at most one of
10 candidates or nothing is chosen". Then compare it with the pipeline event by event; any slice where it wins is
where our generator story is missing something.

- **Input per training event:** the user's log before the event, as tokens:
  - every earlier *train* event: its 10 shown items, each marked clicked or skipped, plus a no-click marker;
  - warm-up clicks from the history column (only clicks are visible there);
  - time gap to the current event on every token.
- **Query:** the 10 candidates plus a learned no-click token.
- **Item embeddings:** learned from item IDs, randomly initialised. Not initialised from our sphere vectors, so the
  probe owes nothing to the old pipeline. A run initialised from them is a separate ablation.
- **Scoring:** a dot product between a user state (transformer output) and each candidate, plus a candidate-to-history
  attention term, as in BST.
- **Loss:** exact 11-way softmax cross-entropy per event. No negative sampling.
- **Training data:** every train event before the cutoff. Validation: the `VAL_DAY=4` first events, the same rows and
  the same paired bootstrap as the pipeline.
- **Size:** small (d = 32–64, 2 layers), because there are 50k items and about 1M clicks.

## 5. Gates (cheap first, stop at the first failure)

| Gate | Test | Pass condition | If it fails |
|---|---|---|---|
| G0 | Train on 10% of users | Within-event AUC clearly above item popularity | Bug or setup problem; fix before scaling |
| G1 | Full train, compare within-event AUC with LightGBM on the same rows | Within 0.01 of LightGBM | Embeddings too data-starved; try sphere init as an ablation, then stop |
| G2 | Slice comparison: probe minus LightGBM, by history length, user activity, item popularity, repeat count, slate spread | A slice with a significant probe advantage (paired bootstrap) | No missing mechanism a generic learner can find; the gap is estimation precision |
| G3 | Token ablations: drop skipped impressions / no-click events / time gaps | Shows which information the probe's advantage comes from | — |
| G4 | Blend with LightGBM | Paired gain with CI above 0 | Keep as a diagnostic only |

Both outcomes are informative. A probe that beats us on a slice names the mechanism to look for. A probe that ties
everywhere says the top teams are estimating the same story more precisely, and the effort should go into precision
(more data per user and item, better uncertainty handling), not new mechanisms.

## 6. Practical constraints

- **No torch in the venv and no GPU on this machine.** It needs a CPU torch install (686k training events with ~150 tokens each is feasible on 16 cores at d = 32–64, roughly tens of minutes per epoch,
  unmeasured) or a free GPU notebook.
- The data junction and caches are described in `docs/PARADIGM_SHIFT.md`.
