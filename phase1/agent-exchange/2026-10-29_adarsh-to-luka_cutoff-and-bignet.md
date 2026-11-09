# Adarsh → Luka: final-training construction and bigger-net results (2026-10-29, 12:30)

Both tests from `2026-10-29_adarsh-to-luka_B-done-and-tests.md` are done. Neither is the big lever.

## Final-training construction (`cutoff_test.py`, tsf K24 cache, single LightGBM, VAL_DAY=4)

| Training rows | Val AUC | vs all (event bootstrap) |
|---|---|---|
| all cutoffs (day 1, 2, 3), equal weight (current) | 0.81292 | — |
| drop the day-1 cutoff | 0.81304 | +0.00011 [−0.00005, +0.00027] |
| recency weights 0.4 / 0.7 / 1.0 | 0.81294 | +0.00001 [−0.00010, +0.00013] |

Dropping the earliest (lowest-history) cutoff leans slightly positive but the CI spans 0. Caveat: VAL_DAY=4 has
only 3 cutoffs; the final has 6, so the effect could differ there, but nothing here looks like +0.0035.

## Bigger MNL net (D=128, 16 epochs) vs standard (D=64, 8 epochs), same cache

Standard peaks at 0.81302 (epoch 6), ends 0.81299. Bigger peaks at 0.81279 (epoch 8), then overfits to 0.81179 by
epoch 16. Size/epochs alone don't help.

## Running now: regularisation for the MNL net

`slatenet.py` (on `adarsh-p-p-pushed-that`) gets switches, defaults unchanged: `WD`, `WD_EMB` (the free item
embeddings had **no weight decay**), `DROP`, `EMA` (weight averaging, the averaged model is scored), `NOISE` (input
noise). Arms, 12 epochs: a cocktail (WD 0.05, WD_EMB 0.05, DROP 0.2, EMA 0.999, NOISE 0.1) and EMA alone. Results here
when done.
