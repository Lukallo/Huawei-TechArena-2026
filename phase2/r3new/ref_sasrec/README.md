# SASRec-Lite — a sequence-model starter

A **ready-to-submit** Phase-2 solution that is a genuine sequence model, meant as a
starting point you can beat. It is a small [SASRec](https://arxiv.org/abs/1808.09781)
(self-attention over each user's click history), so it learns the *direction* a user's
interests are moving — not just their last click — and clearly outperforms the
non-sequential heuristics.

## What's in the box
```
solution.py        # predict(data_dir, batch_size) generator — the submission entry point
environment.txt    # dependencies (torch; numpy/pandas are in the base image)
README.md          # this file
```
Zip `solution.py` + `environment.txt` and submit as-is, or edit `solution.py` first.

## How it works
- Builds one training row per impression event, with the label = which item was clicked.
- Represents a user by the self-attention summary of their **last 10 clicks** (momentum).
- Scores every available catalogue item by dot-product with that user state and
  recommends the argmax (availability-filtered: `valid_from <= timestamp < valid_to`).
- Trains at predict time (no shipped weights) in well under the 240 s scoring limit.

## It is intentionally under-tuned — your headroom
Every one of these is a deliberate handicap, i.e. an easy thing for you to improve:

| Knob | Here | Try |
|---|---|---|
| Context used | **momentum only** (ignores time-of-day × weekday) | **make it context-aware** ← biggest lever |
| History window (`MAXLEN`) | 10 | longer |
| Embedding dim (`D`) | 32 | bigger |
| Depth (`BLOCKS`/`HEADS`) | 1 / 1 | more |
| Training | 8 fixed epochs, no schedule, no early stop | LR schedule + early stopping on a val split |
| Cold-start users | **random available item** | popularity, or catalog/content features |

The single biggest win is **#1 (context)**: feed the time-of-day × weekday context of each
click and of the request so the model learns what each user wants *in that context*.

## Run it locally
```bash
python solution.py <data_dir>        # prints the number of rows answered
```
`<data_dir>` is a round data directory (`feedback_long.parquet`, `catalog.csv`, `x_pred.csv`).
