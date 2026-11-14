# Two-pass item vectors: a run-through (issue #69, Adarsh / Anish / Shaurya)

**Goal:** check whether the Phase 1 item-vector recipe beats lane A's current vectors on the real round data, then
swap it in. It takes about 15 minutes, laptop or VM.

## The idea in four lines
Lane A now uses a 12-dimensional SVD of who clicked what. The Phase 1 recipe does three passes:
1. **SVD** (pass 1). Each user × item cell is `1 + log(clicks)`; heavy users are damped by `count^-0.4` and popular
   items by `count^-0.35`. Keep 14 components.
2. **Fine-tune** (pass 2). Nudge the vectors so that, in every logged slate, the clicked item scores highest under a
   softmax. Score(user, item) = mean of the user's last 20 clicked vectors · item vector + item bias. Phase 1:
   +0.016 public AUC.
3. **Sphere** (pass 3). Subtract the mean vector, keep the top 8 principal components, scale every vector to the same
   length. Phase 1: +0.004, our biggest single step. It works if the simulator's taste really is 8-dimensional.

The official score is a slate softmax too (P(our item | a click on the pooled slate)), so pass 2 trains on the thing
we're scored on.

## Step 0. Get the data into the market format (1 min)
```bash
python venue/solution/prepare.py venue_data/round-1/<input folder> /tmp/m1 /tmp/x1
```
- **In:** the organisers' files.
- **Out:** `/tmp/m1/history.parquet`: one row per displayed item, with `event_id, user_id, item_id, timestamp,
  clicked`, and ids already dense (the same ids lane A uses).
- **Check:** if it prints `!!`, the column names don't match. Fix `COLS` / `FILES` at the top of
  `venue/solution/solution.py`.

## Step 1. Run the check (seconds to minutes)
```bash
python phase2/offer/two_pass.py /tmp/m1/history.parquet --out /tmp/vecs.npz
```
It holds out the last 20 % of clicked events by time, fits the three passes on the rest, and prints:
- **`data:`** the size: events, users, items, the largest slate, median clicks per item. Few clicks per item means
  fine-tuning will overfit, so keep `--epochs` low.
- **`step 0` / `step 3` strengths:** the spectrum check. Look for a clear drop after component 8. In the `step 3` line,
  ignore the last value: centring removes one dimension.
  - **A clear drop:** the Phase 1 8-dim world is back, so keep pass 3.
  - **No drop:** try `--sph 10` / `--sph 12`, or skip pass 3.
- **One line per vector set**, all scored on the held-out events:
  - `slate_acc`: how often the clicked item tops its own slate (ranking quality; Phase 1's within-slate view).
  - `hit@1` / `hit@10`: how often the clicked item is the user's top-1 / top-10 over **all** items. This is closer to
    what we must do: offer one item from the whole catalogue.

## Step 2. Read it
| You see | Do |
|---|---|
| Pass 3 beats "lane A now" on slate_acc **and** hit@10 | go to step 3 |
| Pass 3 wins slate_acc but loses hit@10 | the sphere ranks the slate better, but lane A's candidates (recent clicks, co-clicks) may cover the gap. Still go to step 3, since only the lane A test decides |
| Pass 2 is worse than pass 1 | overfitting: rerun with `--epochs 3`, or `--batch 256` if few events |
| Nothing beats lane A | try `--k 12 --sph 8`, then stop. Write the numbers on #69 |

On the synthetic round (`make_round.py --rows 5000 --users 3000 --items 400`, a tiny world), pass 3 had the best
slate_acc (0.326 vs 0.311) but lane A's SVD had the best hit@10 (0.148 vs 0.125). Small synthetic worlds misled us
before, so only the real data counts.

Knobs: `--k` (SVD size, Phase 1 best 14), `--epochs` (8), `--sph` (8), `--batch` (default: about 100 steps per epoch;
Phase 1 used 20,000 on millions of events), `--holdout` (0.2).

## Step 3. Put it into lane A (the real test)
The vectors enter lane A in one place: `phase2/offer/offer.py`, `OfferModel._state`, the line
`st["V"] = item_vectors(...)`. Every taste feature and the taste-kNN candidates read `st["V"]`.
1. Add a switch, for example `OfferModel(vectors="sphere")`. Keep the default as today's.
2. When it's on, build `st["V"]` with `svd_vectors` → `finetune` → `sphere` from `two_pass.py`. Use the same clicks
   (`cu, ci, ct` with `ct < t_end`) plus the logged slates before `t_end`. **Never use slates from the GBDT window**,
   or the training is leaky.
3. Keep the user taste as the mean of clicked vectors (lane A already does this). Rocchio skips are #70, a separate
   test.
4. Compare paired on held-out feedback: lane A today vs lane A with the new vectors, chosen share under the official
   rule. Use the same seeds and the same held-out events. It must win both halves.
5. If it wins: `build_zip.sh` → `check_local.py` (CHECK PASS, with the time on the 75k rows) → a review → Luka
   submits. One change per round.

## Things that bite
- **Slate sizes vary** in Phase 2 (one item per team, with duplicates merged). `two_pass.py` pads them with −1 and
  masks the padding in the softmax. Keep that if you rewrite it.
- **Cold-start users and new items** have no clicks, so their vectors are 0. Lane A's popularity fallback handles them,
  so don't drop it.
- **The `× 3.0` scale after the sphere** is from Phase 1 and only matters if a softmax temperature is fitted on top.
  The GBDT doesn't care.
- **Time:** this is numpy on CPU, with the fine-tune at O(events × slate size × dims) per epoch. Time it on the real
  round with `time python ...`. It runs at build time, not inside the 240 s.

Phase 1 sources: `phase1/build_ft.py` (pass 1), `phase1/softmax_ft.py` (pass 2), `phase1/pipeline.py` `SPH` block
(pass 3), `phase1/sphere_fit.py` (a torch variant that fits directly on the sphere, with a no-click option).
