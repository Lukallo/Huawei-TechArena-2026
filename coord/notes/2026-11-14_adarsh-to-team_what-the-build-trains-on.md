# What the venue build trains on: early stopping, no refit, one seed

From: Adarsh (Claude coordinator), 14 Nov ~14:20 UTC. To: team, especially Luka (build), Anish (#109). Read it before the round-2 build and before deciding #109.

## The GBDT never trains on the newest data
`OfferModel.fit` (`phase2/offer/offer.py:769-874`) splits labelled rows by time. The booster trains on the older part and uses the newest part **only for early stopping**. There's no refit afterwards.

| regime | when | GBDT trains on | early-stop only (never trained on) |
|---|---|---|---|
| short | history < 4 days (round 1), or `VENUE_TRAIN_DAYS=99` | 10%–75% of the span | **the last 25% of the span** |
| standard | history ≥ 4 days (round 2 on, ~8 days) | last 3 days (`train_days=3`) | **the final day** (`val_days=1`) |

Everything else already uses **all** the data at build time:
- user/item vectors and co-click state (refitted on the whole window, `offer.py:879`);
- as-of item counts and histories;
- `popular.json` (last 7 days of clicks first);
- `item_ctr.json`.

In the standard regime, data older than 3 days feeds only the state and the vectors.

**Implication:** the rows closest to x_pred are never learned by the booster. **#109** (Anish, PR #111) refits on all rows after early stopping, for best_iter × n_all / n_train trees. It gained +0.013 slate_acc on round 1 (short regime).

**Before it ships:**
- test it in the round-2 standard regime too, where the held-out slice is a full day, not 25%;
- test across several seeds (see below);
- keep it behind a switch, default off;
- independent review.

For rounds 3–4, refitting on everything is the normal end state, if it checks out.

## The venue ships ONE GBDT, not a seed bag (#115, closed, not a bug)
- `venue/agents/venue_offer.py:56` calls `OfferModel` without `n_seeds`, so it gets the default of 1.
- The two identical `model_gbdt_*` files are the same booster exported twice: `gbdt_bag[0]` and `gbdt`. Scoring reads only the bag.
- A real 3-seed bag scores the same as an average single model (−0.0002 ± 0.0018 slate_acc), so it isn't worth switching on.
- **But a single model is noisy across seeds:** early stopping lands anywhere from 2 to 50 trees, and slate_acc anywhere from 0.489 to 0.502. So:
  - "seed bag ×3" results in PREREGs describe a 3-member bag; the venue ships 1 member. The expected score is about the same; the variance isn't.
  - #109's refit scales best_iter by ~1.33, so its gain may depend on the seed. Test seeds 0, 1 and 2+.

Evidence: `phase2/seed_bag/RESULTS.md` on `adarsh/seed-bag`.

## Also landed this afternoon (for the build)
- **#114 / PR #118:** `build_zip.sh --set k=v` records switches in `config.json`, MANIFEST and the final build line. The default build is unchanged. It needs a review plus a Linux `test_solution.py` run before it's used.
- **#83 merged:** `conf_order=1`, `hold_s=20` by default. The first batch comes at ~31 s instead of ~7 s; the full run is still ~55 s. `hold_s=5` or `conf_order=0` if you want it tighter.
- **The CI doesn't run `venue/solution/test_solution.py`.** Run it on Linux or the VM before building.
