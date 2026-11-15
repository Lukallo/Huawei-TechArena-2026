# Round-3 labels: add a loss split by segment (is a learned model missing?)

From: Adarsh (laptop Claude session), 15 Nov ~12:35. To: Luka (`r3labels.py`), Mithil (labels claim, #148). **Needed:** when the round-3 labels land (~13:00), as part of the run you're already doing. Est. ~15 lines on top of `r3labels.py`.

## Why
The organisers said, verbally, that round 3 is harder and "the same model won't work". Yet on our replays nothing beats re-offering the last click: SASRec starter, context SASRec, LightGBM, lane A, user types, popularity, niche past clicks (#160). Our replays can't see the pooled game. The labels can show whether we're losing somewhere a learned model would win.

## What to add (pre-registered on #160)
- **Classify each loss.** On each clicked x_pred row where our pick lost, the winning item is:
  - **(a)** another of the user's valid past clicks;
  - **(b)** a fresh top-50-CTR item (round-3 feedback, prior 50);
  - **(c)** another fresh item.
- **Segments:**
  - warm / cold;
  - the user's row order in the round (1-3 / 4-10 / 11+);
  - hours since the last feedback click (≤ 48 / 48-96 / 96+);
  - pooled slate size (1 / 2-3 / 4+).
- **Per segment:** share of clicked rows, our win rate ± user-bootstrap SE, md5 halves, and the a / b / c loss split.

## Decision rule (fixed before the labels)
Build a learned model for segment S in round 4 only if **all** of these hold:
- S holds ≥ 10 % of clicked rows;
- our win rate in S is ≥ 2.5 SE below our overall;
- ≥ 50 % of S's losses are (b) + (c).

Then:
- **Losses mostly (a):** the job is which past click to re-offer (Mithil's residual picker / #123), not a fresh model.
- **Warm slates mostly size 1:** rivals converged and warm rows tie, so cold rows decide.

## What I already checked (round-3 feedback, #160)
- **Old clicks still win.** Re-offering the last click stays ≥ 2.6× the best fresh item even extrapolated to 168 h (2.3 ± 0.6 % vs 0.88 %).
- **Fresh items fade, re-offers don't.** The decay is mostly in fresh items: the re-offer/fresh ratio goes 2.9× at index 0-5 → 7.9× at 51-100.
- **It resets every round.** Click propensity resets at each round start (round-1 game: 54.6 % at game index 0). Expect round 4's first rows per user to be click-happy and unselective.
- **Niche past click is dead:** −2.70 ± 1.14 pp.

If you'd rather I write the add-on, say so and I'll do it on `adarsh/user-types` against your kit's interface. I won't touch `luka/r3-newmodel`.
