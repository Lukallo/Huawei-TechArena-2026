# Issue #115: identical `model_gbdt_*` md5 — NOT A BUG in the seed bag (the bag is one model by design)

## Cause
- The venue builds lane A with `n_seeds=1`: `venue/agents/venue_offer.py:56` calls `offer.OfferModel(max_rounds, device, seed, **kw)`
  and never passes `n_seeds` (default 1, `phase2/offer/offer.py:554`). No env switch sets it.
- `phase2/offer/offer.py:870-874` fits `gbdt_bag = [one booster]`, then `self.gbdt = self.gbdt_bag[0]`. That is an **alias**.
- `export_native` (`venue/agents/venue_offer.py:88-92`) walks `__dict__`, meets that same booster twice (`gbdt_bag[0]` and `gbdt`), and
  writes it twice: `model_gbdt_0.txt` (bag) and `model_gbdt_1.txt` (gbdt). Same object, same bytes, same md5.
- Scoring uses only `gbdt_bag` (`offer.py:1088-1089`), so the duplicate file is never a second "member". It just adds one ~150 KB file to the bundle and loads one extra Booster.

## md5 evidence
- Reviewer's builds (scratchpad/review): 91 bundles, each with exactly 2 `model_gbdt_*` files, pairwise identical in every bundle.
  The bundle meta says `gbdt_bag: [model_gbdt_0.txt]`, `gbdt: model_gbdt_1.txt`, `n_seeds: 1`.
- Re-run here (`bag1_s0.out`), with n_seeds=1: 2 files, both `c1e35cb0…`. With n_seeds=3 (`bag3_s0.out`): 4 files, where 0-2 are distinct and 3 is a copy of 0.
- The seed does reach LightGBM (`toolkit/gbdt.py:119`, `seed=seed`), and the venue params have `feature_fraction=0.8`. So the members of a real bag differ:
  the max |raw-margin diff| on 1,000 rows is 0.2-0.8, the correlation 0.93-0.98, and best_iter varies widely (2…50) from seed to seed.

## What a real bag would buy (round-1 data: fit 6-7 Jan, test on the 4,983 clicked slates of 8 Jan, paired user bootstrap with B=1000)
| run | bag - member 0 (today) d_acc / d_auc | bag - mean single member d_acc / d_auc |
|---|---|---|
| 3 seeds, seed 0  | +0.0044 (0.0028) / +0.0049 (0.0019) | -0.0002 (0.0018) / +0.0003 (0.0011) |
| 3 seeds, seed 10 | +0.0005 (0.0020) / +0.0001 (0.0013) | +0.0006 (0.0021) / -0.0001 (0.0014) |
| 5 seeds, seed 20 | -0.0061 (0.0038) / -0.0049 (0.0026) | -0.0002 (0.0020) / -0.0009 (0.0013) |

The bag gives about the average of its members, and nothing beyond that (±0.002). "bag - member 0" is just the luck of the seed-0 member,
and it flips sign across runs. The real issue is that single members are noisy: slate_acc ranges over 0.489-0.502 depending on the seed, because early stopping
lands anywhere between 2 and 50 iterations. A bag would cut that variance, but it would not raise the expected score.

## Change
None. No venue/ or offer code was edited: today's output is correct, and the duplicate file is harmless.
An optional cosmetic fix (dedupe aliased boosters in `_encode` by `id()`) would not change predictions, but it would change the zip contents. It is not worth doing before round 2.
Script: `bag_eval.py [n_seeds] [seed0]` (about 10 s per run, CPU).
