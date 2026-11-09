# Lane A: offer scorer + candidate generator (`phase2/offer/`), v2

Implements `phase2/INTERFACE.md`: `candidates(histories, k)`, `score(histories, cand)`, `policy(scores, cand, rival_p)`
(unchanged), plus the v2 extensions `score_types`, `policy(objective=..., reserve_new=...)` and `model.observe(...)`.
Everything below is measured on `make_synth.py` data only (3,000 users, 2,000 items); the generator has no time,
session, position or skip-type effects, so the time / session results say nothing about the real data.

## How to run at the venue

```bash
export N_THREADS=8                                  # 2 on a shared 4-core box
# 0. tests: seconds without data; ~10 s for the GBDT libraries (shows which GPU paths work on this machine)
python phase2/offer/test_offer_v2.py && python toolkit/test_gbdt.py
# 1. fit on the training slates (Phase 1 CSV format; write an adapter if the on-site format differs, INTERFACE.md)
python phase2/offer/serve.py fit --train DATA/train.csv --model offer.pkl --lib auto --device gpu
#    lib auto = catboost-gpu -> xgboost-gpu -> lightgbm-cpu; any failure falls through (see the [gbdt] log lines)
# 2. fresh-process inference: numpy + one GBDT library (requests.jsonl: {"user": u, "history": [[item, ts, resp], ...]})
python phase2/offer/serve.py serve --model offer.pkl --requests requests.jsonl --out offers.csv \
       [--objective accept_rate|play_value|choice_share] [--released released.csv --reserve-new 0.05]
```
* Default features = the v1 set (`extra=()`). `--extra whole,skip` is opt-in: it raised AUC but did not pass the
  seed-bagged chosen-rate gate (section 4). `--n-seeds 3` averages a GBDT seed bag (+0.5 s cold start here).
* Responses in histories: 0 shown-not-chosen, 1 play, 2 replay, 3 skip. Pass the exposures / skips too if you opt in
  to `skip` (the scorer logs a WARNING if every history lacks them).
* Once round responses are released, give them to `--released` (`user,item,ts,response`, dense ids): items the GBDT
  has never seen get scores from the new-item scorer, and 5 of them enter every candidate list.
* The objective switch only matters once the scoring rule is known (SCENARIOS.md H1 / H6 / H7). Default
  (`objective` None) = v1 rule = accept-rate argmax.

## Python API

```python
import sys; sys.path.insert(0, "phase2/offer")
import offer
L = offer.load_phase1(["train.csv"])                 # Phase 1 slate CSVs -> dense int ids (L.item_ids maps back)
m = offer.OfferModel(lib="auto", device="gpu", n_seeds=3).fit(L.rows[0])   # extra=() default; ("whole","skip") opt-in
offer.set_model(m); m.save("offer.pkl")              # OfferModel.load("offer.pkl") later (v1 pickles load too)
cand = offer.candidates(hs, k=50)                    # hs = [[(item, ts, response), ...], ...]
p = offer.score(hs, cand)                            # (n, 50) p(accept) = P(play) + P(replay), -inf on padding
P = offer.score_types(hs, cand)                      # {"play", "skip", "replay"} -> (n, 50)
pick = offer.policy(P, cand, rival_p=None, objective="play_value", w_replay=1.5, w_skip=1.0)
m.observe(users, items, ts, responses)               # released responses -> new-item scorer (+ k_new candidates)
pick = offer.policy(p, cand, reserve_new=0.05)       # 5% of users get their best new item
```

## 1. GBDT library: `--lib cat|xgb|lgb|auto`, `--device gpu|cpu` (`toolkit/gbdt.py`)

`gbdt.fit(..., lib=, device=)` now has a CatBoost path (parameters mapped from the LightGBM-style dict: depth =
log2(num_leaves), l2_leaf_reg = lambda_l2, rsm = feature_fraction on CPU, Bernoulli subsample), a `multiclass` task
for all three libraries, and `lib="auto"`: catboost-gpu -> xgboost-gpu -> lightgbm-cpu (then xgboost-cpu,
catboost-cpu), skipping any library that is not installed. Fixed libraries still fall back GPU -> CPU. An xgboost
wheel without CUDA silently trains on the CPU when asked for `cuda`; `fit` now treats that as a failure (checks
`xgb.build_info()["USE_CUDA"]`) so the chain moves on. Save / load / importance handle CatBoost (`.cbm`).
CatBoost early-stops on Logloss on both CPU and GPU (its AUC metric is CPU-only), so the shipped size does not depend
on the device. `OfferModel(n_seeds=k)` trains a seed bag (GBDT seeds seed..seed+k-1 on the same rows) and averages
the raw margins.
On this box (no GPU): catboost-gpu fails in 0.4 s (CUDA error 35), xgboost-gpu is refused (no CUDA build), lightgbm-cpu
trains. `OfferModel(lib=, device=)` and `test_offer.py --lib --device` pass the choice through.

**CPU comparison at equal rounds** (`bench_libs.py --data synth0 --rounds 1000`, N_THREADS=2 on a shared 4-core box):
the lane A GBDT rows (105,940 train rows, 15 v1 features), lane A parameters (31 leaves, lr 0.05, ff 0.8, plus the
toolkit defaults lambda_l2 10 / bagging 0.8), 1,000 trees each with no early stopping, held-out AUC on the 29,340
eval rows read at several tree counts from the same model. "es@" = the tree count with the best AUC on the
early-stop rows (what early stopping would ship).
| lib | fit 1000 trees | predict 29k rows @1000 | es@ | AUC@es | @50 | @100 | @200 | @300 | @500 | @1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm | 54.8 s | 2.74 s | 50 | 0.7471 | 0.7471 | 0.7465 | 0.7434 | 0.7412 | 0.7373 | 0.7289 |
| xgboost | 265.9 s | 0.55 s | 50 | 0.7477 | 0.7477 | 0.7467 | 0.7444 | 0.7425 | 0.7381 | 0.7286 |
| catboost | **18.5 s** | **0.03 s** | 300 | **0.7477** | 0.7456 | 0.7474 | 0.7477 | 0.7477 | 0.7467 | 0.7446 |

At their early-stopped sizes the three are tied (0.7471-0.7477; the held-out AUC SE is ~0.003). CatBoost is the
fastest to fit and predict on CPU and degrades least past its best size (symmetric trees); this agrees with the H100
smoke test (CatBoost GPU fastest and best). The auto order stands. (A LightGBM caveat found here: with a validation set,
`lgb.train` returns a booster truncated to its best iteration, so "equal rounds" must be run without one.)

## 2. Objective-agnostic scoring (red-team item 1)

`score_types(histories, cand)` returns P(play), P(skip), P(replay) per (user, item):
* `heads="binary"` (default): P(play) = p(click), P(skip) = 1 - p, P(replay) = 0 (Phase 1 mapping: clicked -> play,
  shown-not-clicked -> skip).
* `heads="typed"`: one multiclass GBDT over the response codes present in the training labels (`Rows.etype` when the
  data is typed; otherwise the Phase 1 mapping, and with `replay_mode="history"` a click on an item already in the
  user's history becomes a replay). On seed 0 the typed head (play / replay / skip) gives held-out AUC 0.7543 for
  P(play)+P(replay), equal to the binary head's 0.7543 with whole+skip features (0.7464 vs 0.7467 with the default v1 features): no loss from splitting.

`policy(scores, cand, rival_p, objective=...)` (scores = the dict or a p(accept) array):
| objective | value of offering item j | when |
|---|---|---|
| None | v1: p (1 - rival_w rival_p) | default, backward compatible |
| `accept_rate` | P(play) + P(replay) | score = any positive response to OUR offer (H6 off) |
| `play_value` | P(play) + w_replay P(replay) - w_skip P(skip) (1.5 / 1.0) | typed responses scored with weights (H6) |
| `choice_share` | (1 - q/2) o / (1 + o + R - q o), o = a/(1-a), q = rival_p_j, R = sum_j q_j o_j (or `rival_odds`) | share of the listener's choice among agents + no-choice, ties split (H1, H7) |

Toy example (`test_offer_v2.py`, one user, three candidates, rivals offer 101 with prob 0.9 and 102 with 0.5): each
objective picks a different item.
| item | P(play) | P(replay) | P(skip) | rival_p | accept_rate | play_value | choice_share |
|---|---|---|---|---|---|---|---|
| 101 | 0.50 | 0.00 | 0.30 | 0.9 | **0.500** | 0.200 | 0.228 |
| 102 | 0.20 | 0.25 | 0.05 | 0.5 | 0.450 | **0.525** | 0.226 |
| 103 | 0.44 | 0.00 | 0.06 | 0.0 | 0.440 | 0.380 | **0.254** |

On real candidates (seed 0, typed head, toy rival contesting our first candidate with q = 0.8 and 5% of the others),
the argmax differs between accept_rate and play_value for 17.2% of users, accept_rate vs choice_share 11.7%,
play_value vs choice_share 28.1% (whole+skip features). Without rival_p, choice_share is monotone in p(accept) and equals accept_rate.

## 3. New-item scorer (red-team item 6)

Items the GBDT cannot score (id >= n_items, or no training clicks and impressions) are scored by `NewItemScorer`, a
logistic model on: recent-window (2 days) play count and smoothed play rate, **fold-in affinity** (user taste .
normalised mean taste of the item's recent players), co-play with the user's last 20 clicks (users who played both,
normalised), number of recent players, and a metadata kNN hook (`OfferModel(meta=fn)`, fn(items) -> vectors: cosine
between the candidate and the user's mean history vector; fitted when given at fit time, else added with weight
`meta_w`). Its weights are fitted inside `fit()` leak-free by treating every item of the GBDT rows as new (recent window
= the 2 days before the GBDT window). `observe()` builds the state from released responses; `candidates()` then
appends the top `k_new`=5 new items per user, `score()` returns their probabilities (they compete with old items on
the same scale), and `policy(reserve_new=s)` gives share s of users their best new item (users whose best new item
is closest to their best overall item first). Routing: an item goes to the new-item scorer only if it is new to the
GBDT AND the released responses cover it (shown or played); every other id < n_items is scored by the GBDT (so cold
known items, and every item of a loaded v1 pickle, get GBDT scores); ids >= n_items that no release covers stay -inf
(v1 behaviour). New items the user has played (ids >= n_items in the history) are kept for the new-item scorer's
co-play and are re-offered first among the k_new; `observe([])` / a header-only `--released` file is a no-op.

Test (`test_offer_v2.py --data`, seed 0, measured with the whole+skip model): 100 items played in the last 2 days of train are removed from training
(rows and history entries) and renumbered beyond n_items; the last 2 days of train responses (all items) are passed
to `observe()`.
| | seed 0 |
|---|---|
| held-out slates containing a new item | 44.2% (1,715 new-item rows) |
| AUC within new-item rows: scorer / recent popularity | **0.658** / 0.494 |
| solo chosen rate of the scorer's best new item / most-played new item / random new item | **0.274** / 0.132 / 0.130 |
| ours, no reserve / reserve_new 0.10 (share of new offers 0.050 / 0.100) | 0.565 / 0.557 |
Asserted: finite scores for every new item, probabilities sum to 1, exactly k_new new candidates, reserve share
honoured, best new item > random new item. In this world new items are not better than old ones, so reserving
offers for them costs 0.008 chosen rate at 10%: it is exploration, worth it only if new items get boosted on site.

## 4. Time / skip / whole-history features (red-team item 8), gated

Histories are now rebuilt as-of from the whole click log plus shown-not-clicked impressions (`HistBatch`, up to 256
clicks / 512 negatives; vectorised `from_logs` for training and `from_histories` for serving; tested equal). The v1
features read the last 20 clicks exactly as before (v2 with no extra group reproduces v1: seed 0 AUC 0.7467, solo
0.5887, identical). Five groups, each gated separately against that base with `toolkit/valid.py`:
* `whole`: taste affinity over all clicks, log click count, plays of the candidate over the whole history, co-click
  over the whole history.
* `time`: time since the user last played the candidate (vs the user's newest event), history span, events per day.
* `skip`: user skip rate (negatives / (negatives + clicks since the first negative)), no-click-slate rate (slates =
  distinct negative timestamps), times the candidate was shown-not-chosen, negative-taste affinity.
* `session`: events in the current session (gap < 30 min), candidate played in this session.
* `replay`: user replay share, item replay share.

Pre-registered (ledger `gates/ledger.jsonl`, written before any seed 0/1 result): KEEP a group iff `valid.gate` PASSes
on seed 0 (select / confirm halves by user, P(better) >= 0.85 on both, delta >= 2 x noise; noise = |AUC(base + the
group's columns permuted across training rows) - AUC(base)|, the paired uninformative-column control) AND the full
delta is > 0 on seed 1. Development used seed 2 only (all five failed there; `skip` +0.0017, `whole` +0.0007).

Base held-out AUC 0.7467 (seed 0) / 0.7507 (seed 1). Delta = AUC(base + group) - AUC(base), paired (same seed and
settings); P = P(better) on the select / confirm halves; noise from the shuffled-column control.
| group | seed 0 delta | seed 0 P sel / conf | seed 0 noise | seed 0 gate | seed 1 delta | seed 1 P sel / conf | seed 1 gate | verdict |
|---|---|---|---|---|---|---|---|---|
| whole | **+0.0033** | 0.99 / 0.91 | 0.00004 | PASS | +0.0016 | 0.89 / 0.84 | FAIL | **KEEP** |
| skip | **+0.0061** | 0.99 / 1.00 | 0.0008 | PASS | +0.0017 | 0.49 / 0.96 | FAIL | **KEEP** |
| time | +0.0008 | 0.73 / 0.82 | 0.0006 | FAIL | -0.0015 | 0.07 / 0.03 | FAIL | drop |
| session | +0.0006 | 0.88 / 0.65 | 0.0005 | FAIL | -0.0014 | 0.06 / 0.17 | FAIL | drop |
| replay | +0.0010 | 0.87 / 0.91 | 0.0013 | FAIL | -0.0001 | 0.43 / 0.48 | FAIL | drop |

The combined check was pre-registered before it ran (ship whole + skip together iff the gate PASSes on seed 0 and the
seed 1 delta > 0): **whole + skip: seed 0 +0.0076 (P 1.00 / 1.00, noise 0.0007) PASS; seed 1 +0.0043 (P 0.86 / 0.99,
noise 0.0010) PASS** (it also passes the full gate on seed 1).

**Record-keeping note:** these AUC pre-registrations were written to the ledger before the runs, but they were first
committed together with their results in b874f54f, so git does not prove their order. From now on each
pre-registration is committed and pushed before its run (the policy gate below: prereg commit eda29db6).

**Decision-metric gate (review fix; pre-registered and committed in eda29db6 before running, `gate_policy.py`).**
AUC is not the decision: the policy offers one item per user. Rule: flip the default to whole + skip iff on BOTH
seeds the paired, seed-bagged chosen-rate difference D > 2 x SE_total, SE_total = sqrt(SE_users^2 + Var(member
differences)/3) (between-fit variance included); each arm is a 3-seed GBDT bag (margins averaged).
| | arm A extra=() bag (members) | arm B whole+skip bag (members) | D = B - A | SE_total | z | verdict |
|---|---|---|---|---|---|---|
| seed 0 | 0.5901 (0.5887 / 0.5898 / 0.5906) | 0.5891 (0.5836 / 0.5898 / 0.5914) | -0.0010 | 0.0030 | -0.33 | FAIL |
| seed 1 | 0.5731 (0.5723 / 0.5767 / 0.5665) | 0.5830 (0.5817 / 0.5735 / 0.5848) | +0.0099 | 0.0067 | +1.48 | FAIL |
**So `EXTRA_DEFAULT = ()` (the v1 features); `whole` and `skip` are opt-in flags.** The independent reviewer also
reports (not re-run here) that, fed click-only histories, the whole+skip model scores AUC 0.7452 < v1 0.7467.
Read with care: on seed 1 neither group passes the gate alone (the seed-1 condition was only delta > 0); the skip
gain is plausibly the generator's per-user no-choice utility c_u, which the user's no-click rate estimates, and the
whole-history gain comes from a better taste estimate for heavy users. Neither group is known to carry over to the
venue data; the time / session / replay nulls are expected because the generator has no such effects, and they must
be re-gated on the real (typed) data. Per-group json: `gates/seed{0,1}.json`, `gates/combined_seed{0,1}.json`.

## 5. Fresh-process inference

`serve.py serve` imports numpy + `offer.py` (numpy only at import; scipy and polars are only imported by the fit path)
and unpickles the model, which imports exactly one GBDT library. torch is never imported. The GBDT libraries
themselves pull in scipy / pandas (lightgbm.compat, catboost.core), which we cannot avoid short of uninstalling them.
**Default model (extra=(), after the review fixes)**, lightgbm, same setup: single model total **1.62 s** (import
0.17, load 0.41, read 0.20, candidates 0.31, score 0.53 s; 3,494 users/s after load); 3-seed bag (`--n-seeds 3`)
total **2.07 s** (score 1.12 s; 2,190 users/s). Fit 7.1 s / 10.8 s.

With the opt-in whole + skip features (measured before the default was reverted) — `python -X importtime
phase2/offer/serve.py serve` (fresh process, 2,934 held-out users of seed 0, k = 50, N_THREADS=2, shared 4-core CPU
box, no GPU):
| GBDT lib | import numpy + offer | GBDT lib import (during unpickle) | load | read requests | candidates | score | total wall | users/s after load |
|---|---|---|---|---|---|---|---|---|
| lightgbm | 0.25 s | 0.48 s | 0.36 s | 0.19 s | 0.65 s | 2.31 s | **3.85 s** | 991 |
| xgboost | 0.16 s | 0.31 s | 0.52 s | 0.23 s | 0.48 s | 1.76 s | **3.18 s** | 1,309 |
| catboost | 0.17 s | 0.49 s | 0.47 s | 0.24 s | 0.70 s | 1.65 s | **3.24 s** | 1,249 |
Model pickle 12.6-13.0 MB. Modules loaded: torch never; scipy / pandas (and polars for catboost) only through the GBDT
library's own imports. The whole + skip features cost serving speed: v1 features alone serve ~3,300 users/s
(test_offer, 17.6k users); v2 ~1,000-1,300. A dense co-click lookup table (lazily built, not pickled; catalogues up
to 5,000 items) halved the whole + skip score time with byte-identical offers.

## 6. v2 vs v1 on the pre-registered lane A protocol

**Shipped default after the review: extra=() = the v1 features, so v2 reproduces v1 exactly** (seed 0 / 1: AUC 0.7467
/ 0.7507, solo chosen 0.5887 / 0.5723, single seed). With the 3-seed bag: solo chosen 0.5901 / 0.5731; the member
spread (SD over 3 GBDT seeds) is 0.0010 / 0.0051, so quote **0.590 +- 0.002 (users) +- 0.001 (fits)** on seed 0 and
**0.573 +- 0.002 +- 0.005** on seed 1. Between-fit variance is comparable to or larger than the user-sampling SE.

The table below is the opt-in whole + skip model (columns "v2"), from `test_offer.py --extra whole,skip` (the
protocol below, fed the whole as-of histories; lib auto = lightgbm-cpu here), and with `--lib cat`. v1 = origin/main
lane A re-run on the same files (it reproduces the v1 table exactly).
| | v1 seed 0 | **v2 w+s seed 0** | v2-cat w+s seed 0 | v1 seed 1 | **v2 w+s seed 1** | v2-cat w+s seed 1 |
|---|---|---|---|---|---|---|
| held-out AUC `score()` | 0.7467 | **0.7543** | 0.7570 | 0.7507 | **0.7550** | 0.7540 |
| baselines: aff_mean / popularity / Bayes | 0.7437 / 0.5085 / 0.8535 | | | 0.7447 / 0.5011 / 0.8589 | | |
| within-event AUC (mean per-slate) | 0.7397 | 0.7452 | | 0.7507 | 0.7525 | |
| solo chosen rate: ours | 0.5887 | 0.5836 | 0.5874 | 0.5723 | 0.5817 | 0.5618 |
| solo: aff-argmax / re-offer-last / popular / oracle | 0.569 / 0.403 / 0.136 / 0.802 | | | 0.565 / 0.407 / 0.141 / 0.802 | | |
| paired v2 - v1 features, solo chosen (`paired_policy.py`) | | **-0.0051 +- 0.0025** | | | **+0.0094 +- 0.0025** | |
| 3-market share ours (popular, re-offer-last) | 0.431 | 0.429 | 0.430 | 0.416 | 0.425 | 0.400 |
| fit (370k rows, 2 threads) | 5.1 s | 10.5 s | 13.4 s | 5.4 s | 12.1 s | 19.4 s |
| serve, k = 50 (17.6k users, in-process) | 3,323 users/s | 995 | 962 | 3,810 (README) | 949 | 932 |

Rules A, B, C of the v1 pre-registration still pass on both seeds for v2 (score AUC > popularity + 0.1 and >= aff_mean;
ours > re-offer-last by > 2 SE; our 3-market share > each rival's). **The decision metric does not confirm the AUC
gain**: the single-fit paired solo chosen-rate change is -0.005 (z -2.0, user SE only) on seed 0 and +0.009 (z +3.7)
on seed 1, and the seed-bagged gate above fails on both seeds once between-fit variance is counted. (Correction: an
earlier version said "about 45% of users get a different pick between refits"; that 42.7% / 47.5% compared the two
FEATURE SETS. Same-feature refits with another GBDT seed change 23-32% (seed 0) / 35-42% (seed 1) of picks for the
v1 features and 35-47% with whole + skip; the bag changes 18-23% of picks vs its first member. Per-member chosen rates
move by up to 0.010 (seed 1), and the reviewer measured shifts up to +0.0078 (z 3.3) between same-feature refits.)
The single-offer argmax over 50 candidates is high-variance in the GBDT fit, and the skip group is mostly user-level
(it ranks users against each other, which global AUC rewards and a per-user argmax ignores). Gate scorer changes on
the paired, seed-bagged chosen rate (`gate_policy.py`), not global AUC.

## 7. Taste A/B: I1 / I4 / I5 (all default OFF; gate FAILED locally)

Three ideas from team ATU's public Phase 1 write-up (`github.com/jancastachova/techarena2026-atu`,
`experiments/RESULTS.md`; ideas credited, our own code), each an `OfferModel` switch:
* **I1** `taste="all"`: user taste = normalised mean vector of every known click (up to `LONG` = 256) instead of
  the last 20 (aff_mean, aff_rank, taste-kNN candidates). Note: lane A never had per-user SVD factors: its
  taste was already a mean over the last 20 clicks, so I1 is only "all clicks vs the last 20" (ATU's +0.007).
* **I4** `vec_seeds=3`: our SVD has no seed randomness (svds' `random_state` only flips component signs: the
  item Gram matrix is identical, `test_taste.py`), so plain seed averaging is a no-op and naive coordinate
  averaging scrambles the vectors. The analog we tested: user-bootstrap SVD members, Procrustes-aligned to the
  full-data SVD, averaged (`item_vectors_bag`). A single bootstrap member has mean cos 0.75 to the full SVD (rank 12
  on sparse clicks is unstable), the 3-bag 0.85: it adds noise.
* **I5** `extra=("repeat",)`: **lane A already has a repeat/recency feature for every user**: `in_hist` (count in
  the last 20 clicks) and `clicks_ago` (recency position), and the last clicks lead the candidate list. Only the
  delta was tested: count, clicks-ago, hours-since and share over the whole history (`rep_*`).

Gate (`gate_taste.py`, pre-registered and pushed in b5ba2fa8 before any run; rule = its RULE string): one fit per
seed (GBDT and I4 bootstrap seed), select seeds 0-2 / confirm 3-5; d = per-user world-MNL chosen probability of
the single offer, idea minus control (control = base for I1 / I4; base + the same columns PERMUTED for I5 and any
combination containing it); P = two-level bootstrap (fits x users); noise = A-vs-A |base(0-2) - base(3-5)|.
PASS iff P >= 0.85 on both halves and D >= 2 x noise. combo = ideas with D > 0, or all three if fewer than two.
World: `make_synth.py --seed 7` (3,000 users, 2,000 items; never used before), 4 threads on a shared 4-core box,
46 min total (fits 4-160 s each depending on load).
| idea | control | D (sel / conf) | P sel / conf | noise | SD per-fit D | dAUC (secondary) | verdict |
|---|---|---|---|---|---|---|---|
| I1 all-click taste | base | **+0.0028** (+0.0041 / +0.0015) | 0.97 / 0.79 | 0.0025 | 0.0022 | +0.0036 | FAIL |
| I4 bagged vectors | base | -0.0248 (-0.0252 / -0.0244) | 0.00 / 0.00 | 0.0025 | 0.0027 | -0.0097 | FAIL |
| I5 whole-history repeat | base + shuffled rep_* | -0.0107 (-0.0103 / -0.0111) | 0.00 / 0.00 | 0.0025 | 0.0017 | +0.0001 | FAIL |
| combo = I1+I4+I5 (only I1 had D > 0) | base + shuffled rep_* | -0.0292 (-0.0318 / -0.0266) | 0.00 / 0.00 | 0.0025 | 0.0114 | -0.0071 | FAIL |
Base chosen 0.5888 / 0.5913 (sel / conf), AUC 0.754. Ledger: `gates/ledger.jsonl`; numbers: `gates/taste_synth7.json`.
Declared before the prereg: the design was debugged on the development world (seed 2, scratch ledger, one seed per
half), where I4 was already ~-0.025 (alignment verified exact; I4 registered unchanged). An earlier draft of the
gate (user-only bootstrap, no shuffled control) was replaced before the prereg after a coordinator note; it never
produced a gate number.
Reading (inference, not tested): I1 is the only positive (+0.003, the same order as the A-vs-A noise; AUC +0.004).
I5 is AUC-neutral but costs 0.011 chosen rate: in this generator the repeat bonus applies only to the last 20 clicks,
and whole-history repeat columns plausibly steer the argmax to older clicks that carry no bonus. The adapter worlds'
listener uses the same last-20 rule, so on muthur I5 can only show its value through the real-label AUC.
Next: the bigger seed bag and the real-data worlds on muthur (`RUN_TASTE_ON_MUTHUR.md`, pre-registered as tags
kuairand / movielens / yambda / synth8big). Ship rule there: PASS on synth7 AND on 2 of 3 real worlds: since every
idea FAILED on synth7, **no default flips** whatever muthur shows. A positive real-world I1 result would need a new,
separately registered gate.

## Limitations (v2)

* Synthetic only, and the generator has no typed events, time, session or position effects; the typed head, the
  objectives and the time / session / replay features are tested for correctness, not for value.
* `choice_share` is an approximation (MNL odds from a slate-trained p, rivals' items outside our candidates ignored);
  p is not a calibrated single-offer probability (see v1 limitations). Calibrate on the round-1 responses.
* The new-item scorer is trained by simulating newness on known items; a user's taste in that simulation includes
  the item itself (small optimism). The meta hook is untested on real metadata.
* The opt-in skip features need histories with exposures / skips at serving time (WARNING logged if absent).
* Short training histories (labelled span < train_days + 1 = 4 days; market-v3 crashed here): `fit` switches to a
  user-fold state (rows of user fold f get vectors / co-click from the other fold's clicks; GBDT rows after the first
  10% of the span, early-stop = last 25%), never crashes (SVD guard), logs the regime and stores it in `m.fit_info`.
  `test_short_history.py`, dense world (make_synth `--rate 6`, seed 3), 1 / 2 / 3 days: 173k / 347k / 518k train rows,
  56 / 96 / 94 trees, held-out AUC 0.638 / 0.752 / 0.772. Default-rate world (seed 2): 35k / 68k / 102k rows, 22 / 1 /
  61 trees, AUC 0.504 / 0.538 / 0.568: ~3 clicks per item carry no usable signal, and more trees lower the AUC, so a
  1-tree model there is honest early stopping, not a bug. Training vectors come from half the users.
* Seed bagging stabilises picks only partly (18-23% still differ from a single member); a larger bag was not tested.
* The catboost GPU path was not run here (no GPU); the H100 smoke test ran catboost GPU directly, not through this code.

## Files and tests

| File | What |
|---|---|
| `offer.py` | the model and the interface (v2; v1 pickles still load and score identically) |
| `serve.py` | `fit` (training side) and `serve` (fresh-process inference) |
| `test_offer.py --data DIR [--lib --device --extra]` | the v1 pre-registered protocol (AUC, listener simulation, market, timing) |
| `test_offer_v2.py [--data DIR]` | objectives toy example, policy back-compat, HistBatch consistency, new-item and typed-head tests |
| `gate_features.py` | the feature-group gates (pre-register first: `--prereg`); ledger and results in `gates/` |
| `bench_libs.py` | cat / xgb / lgb at equal rounds |
| `paired_policy.py` | paired listener-simulated chosen rate of two feature sets (single fit, post-hoc) |
| `gate_policy.py` | the seed-bagged paired chosen-rate gate (`--prereg` first, commit, then run) |
| `gate_taste.py` | taste A/B gate I1 / I4 / I5 / combo (section 7; job for muthur: `RUN_TASTE_ON_MUTHUR.md`) |
| `test_taste.py` | unit checks for the taste switches (seconds, no data) |
| `../../toolkit/test_gbdt.py` | all installed GBDT libraries, binary + multiclass, fallback chain, save/load |

Synthetic data: `python make_synth.py --out DIR --users 3000 --items 2000 --seed S` (seed 2 = development only;
seeds 0 and 1 = pre-registered evaluation). `truth.npz` is used only to simulate the listener, never to fit.

## v1 design (still the core of v2)

* **Item vectors**: rank-12 truncated SVD of the binary user x item click matrix (rows x n_u^-0.5, columns x n_i^-0.5),
  normalised. Chosen on an internal split (fit < day 5, raw-affinity AUC on days 5-6): rank 12 / 0.5 / 0.5 gave 0.761
  vs 0.754 (Phase 1 recipe 0.4 / 0.35), 0.739-0.746 at rank 16, 0.722-0.728 at rank 24; true vectors give 0.806 with
  the same user estimator. Tried and dropped: two-step "mean taste of clickers" refinement (worse, 0.66-0.71), MNL
  fine-tuning of the vectors on slates in torch (+0.005 at best, then overfits).
* **User taste**: normalised mean of the vectors of the last 20 clicked items in the history (no per-user state).
* **Candidates** (dedup, in order): last clicks (<= 10, newest first), co-click neighbours of the last 5 clicks
  (<= 10), taste-kNN by dot product over all items, popular filler (cold users get popular items only).
* **Features (15)**: affinity mean / max / last / last-3, affinity rank vs the 500 most clicked items, item-in-history
  count and clicks-ago, history length / unique, co-click sum and normalised, item click share, impression share,
  smoothed CTR, has-vector flag. Optional `use_neg=True` adds shown-not-chosen count and negative-taste affinity
  (+0.002 internal AUC, but slow history building; off by default).
* **Leak-free training**: GBDT rows = slates of the last 3 days of the fit window (last day = early stopping).
  Their vectors and co-click counts are fitted on clicks before that window; click / impression / CTR counts are
  as-of (strictly earlier timestamps). After training, vectors and counts are refitted on the whole window.

# v1 record (2026-11-09, frozen; v2 reproduces it with extra=())

## v1: Pre-registration (written before the final evaluation run)

Protocol: fit on all of `train.csv` (t < cutoff). Held-out = the evaluation events (each user's first event after the
cutoff), labels from `eval_labels.csv`. `truth.npz` (true U, V, c_u, beta, gamma) is used ONLY to simulate the
listener. Primary dataset seed 0; confirmation dataset seed 1 (same settings). Model settings are the defaults above,
frozen. k = 50 candidates.

(a) AUC of `score()` on held-out slates vs: item popularity (fit-window click count), raw affinity `aff_mean`.
    Rule A: score AUC > popularity AUC + 0.1 on both seeds; and score AUC >= aff_mean AUC on both seeds (GBDT adds value).
(b) Listener simulation (generator MNL: z_j = beta u.v_j + gamma 1[j in last 20 clicks], no-choice utility c_u),
    expected chosen probability per user (no sampling noise), mean over held-out users, paired SE over users.
    Policies: `policy()` (ours), aff-argmax (top-1 taste-kNN, no GBDT), popular (top fit-window click count),
    re-offer-last-click (popular if no history), random item, oracle (true-utility argmax over all items, upper bound).
    Rule B (solo, one offer): ours > max(popular, re-offer-last) with paired diff > 2 SE on both seeds.
    Rule C (market of 3: ours, popular, re-offer-last; duplicates split the item's share): our share > each rival's on
    both seeds.
    Reported without a rule: ours vs aff-argmax; ours with rival penalty (rival_p = 1 on the popular and last-click
    items, rival_w = 0.5) in the 3-market.
(c) Timing: users/s for candidates + score + policy, k = 50, 4 CPU threads.

## v1: Results (verified: `test_offer.py` output, 2026-11-09, N_THREADS=2 on a shared 4-core box)

Development and debugging used a separate dataset (seed 2) only: a test-script bug (inverted truth-vector mapping) was
found and fixed there, and k = 20 / 50 / 100 was checked there (100 gave picks identical to 50). Settings were frozen
before seeds 0 and 1 were run once each.

| | seed 0 | seed 1 |
|---|---|---|
| AUC `score()` | **0.7467** | **0.7507** |
| AUC aff_mean (raw taste) | 0.7437 | 0.7447 |
| AUC popularity | 0.5085 | 0.5011 |
| AUC Bayes (true p, reference) | 0.8535 | 0.8589 |
| solo chosen: **ours** | **0.589 +- 0.004** | **0.572 +- 0.004** |
| solo: aff-argmax | 0.569 | 0.565 |
| solo: re-offer-last-click | 0.403 | 0.407 |
| solo: popular | 0.136 | 0.141 |
| solo: random | 0.133 | 0.134 |
| solo: oracle (bound) | 0.802 | 0.802 |
| ours - re-offer-last (paired) | +0.186 +- 0.005 | +0.165 +- 0.005 |
| ours - aff-argmax (paired) | +0.019 +- 0.003 | +0.007 +- 0.003 |
| 3-market share ours / popular / re-offer-last | 0.431 / 0.051 / 0.211 | 0.416 / 0.054 / 0.216 |
| 3-market with rival penalty (w 0.5) | 0.434 | 0.417 |
| oracle in 3-market (bound) | 0.671 | 0.670 |
| oracle item inside our 50 candidates | 0.476 | 0.457 |
| our pick is a past click | 0.72 | 0.51 |
| fit time (370k rows) | 5.8 s | 5.4 s |
| serve (candidates+score+policy, k=50) | 3,650 users/s | 3,810 users/s |

Verdict: rules A, B and C pass on both seeds. GBDT over raw affinity: +0.003 / +0.006 AUC and +0.019 / +0.007 chosen
rate (small but positive both times).

## v1: Limitations

* Synthetic only. The generator has no position, time or popularity effect on choice; real data will differ.
* Gap to the oracle is large (0.58 vs 0.80): it comes from item-vector quality (true vectors give raw-affinity AUC 0.806
  vs 0.761 for ours on the dev split) and the 20-click user estimate. More clicks per item or a better vector fit is
  the main lever; MNL fine-tuning did not help here.
* The scorer is trained on popularity-sampled 10-item slates, then used to rank single offers. Its p(click) is a
  slate-context probability, not a calibrated single-offer acceptance rate; rival-aware policies that need calibrated
  p should recalibrate on Phase 2 responses once released.
* The share of picks that are past clicks swings between seeds (0.88 / 0.72 / 0.51 on seeds 2 / 0 / 1); the GBDT's
  early-stopped size varies (30-76 trees). A bag of seeds (toolkit.gbdt.bag) would stabilise it; not done.
* Inference refits vectors on the whole window while the GBDT saw vectors from an earlier, smaller window (drift).
* `use_neg=True` builds negative histories in pure Python (slow, O(rows) per user); fine for 3k users, not millions.
* Candidate kNN is a dense matrix product over all items (fine to ~1e5 items; use faiss / chunking beyond).
* Rival penalty is evaluated only against known, fixed rivals (popular, last click); real rival_p is an estimate.
* LightGBM slowed to ~180 s when 4 threads competed with another job on the 4-core box; set N_THREADS=2 when sharing.
