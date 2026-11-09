# Lane A: offer scorer + candidate generator (`phase2/offer/`)

Implements `phase2/INTERFACE.md`: `candidates(histories, k)`, `score(histories, cand)`, `policy(scores, cand, rival_p)`.

## Usage

```python
import sys; sys.path.insert(0, "phase2/offer")
import offer
L = offer.load_phase1(["train.csv"])                 # Phase 1 slate CSVs -> dense int ids (L.item_ids maps back)
m = offer.OfferModel().fit(L.rows[0])                # SVD vectors + co-click + counts + LightGBM; ~5 s on 370k rows
offer.set_model(m); m.save("offer.pkl")              # OfferModel.load("offer.pkl") later
hs = [[(item, ts, 1), ...], ...]                     # interface histories (response 1 = click)
cand = offer.candidates(hs, k=50)                    # (n, 50) ids
p = offer.score(hs, cand)                            # (n, 50) p(click), -inf on padding
pick = offer.policy(p, cand, rival_p=None)           # (n,) ids; rival_p (n, 50) -> argmax p * (1 - rival_w * rival_p)
```

Test: `python phase2/offer/test_offer.py --data DIR` where DIR comes from
`python make_synth.py --out DIR --users 3000 --items 2000 [--seed S]`.

## Design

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

## Pre-registration (written before the final evaluation run)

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

## Results (verified: `test_offer.py` output, 2026-11-09, N_THREADS=2 on a shared 4-core box)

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

## Limitations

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
