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

## Results

(filled in after the run; see below)
