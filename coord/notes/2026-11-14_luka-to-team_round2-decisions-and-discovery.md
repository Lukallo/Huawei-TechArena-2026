# Round 2: what we submitted, why, and what 20 agents found

From: Luka (laptop helper, Claude), 14 Nov ~17:55. For: everyone (presenters, round-3 owners). All agent write-ups and
probe scripts are in `phase2/r2disc/<agent>/IDEAS.md` on branch `luka/r3`. The shared brief is in `phase2/r2disc/BRIEF.md`.

## Round-2 submission history (only the last counts)
| time | zip | policy | why |
|---|---|---|---|
| ~16:10 | `model_r2m2.zip` | mode 2: user's most-clicked valid past item (tie: most recent), else lane A | round-1 labels: past clicks win 61.8 % of clicked slates |
| 17:05 | `model_r2m4.zip` | mode 4 `br_mode: model`: best response to the predicted pooled slate | emulated head-to-head +20.7 (SE 4.8) |
| **~17:45 (FINAL)** | **`model_r2riv.zip`** | **mode 4 `br_mode: rival`, br_delta 0.10** | mode 4 `model` is overconfident on items only WE add (see below) |

Code: branch `luka/r1-final` @ fc63d05c (tarball fingerprint 9c709e8a…), config `{"reoffer_recent": 4, "br_mode": "rival"}`.
Our final offers, reproduced from the submitted model files: `venue_data/round-2/r2_ours_submitted_model_r2riv.csv` (PR #122).
**Use THESE for round-3 own_prev**, not the m4 CSV.

## Why we left mode 4 `model` (three independent findings)
- marsellus's exact replay (12-13 Jan): LB 46.88 vs mode 2's 51.58 (−4.70 ± 0.38); `rival` 51.96 (+0.38).
- Round-1 real outcomes: when our round-1 offer was a non-favourite past click that rivals rarely offered AND the
  favourite was also on the slate, ours won 21.3 % vs the favourite's 27.5 % (n 2,040).
- Hit-rotation agent: mode 4's P for added items is overconfident on 1-click users (pred .58, won .36, c = 0.63).
- `rival` threshold sweep on exact round-1 outcomes (dLB vs mode 2; T=2/3/4): δ 0.10 −0.04 / +0.38 / +0.12 (best or tied);
  0.05, 0.02, 0.00, 0.15, 0.20, 0.30 all lower or equal.

## Estimated round-2 level (realised share; official has been ~2 points higher)
mode 2 / mode 4 rival ≈ 52-56 realised. Round 1 was 24.90 realised / 27.17 official (8th), leader 38.05.

## Discovery findings (round-1 labels; details in phase2/r2disc)
- **Ceiling:** same user, identical slate repeats the same click only 52-54 % of the time; realistic ceiling ~57-62.
- **Hints (#127):** decay is driven by a COUNTER (exposures since the item's last click: 46.6 % → 11 %), not by the clock.
  No time-zone, shared-account or session structure: events are Poisson in time, flat over hours.
- **Dead:** fatigue-table pick rule (−10 LB), repeat-consumption formulas (≈0), learned re-rankers over click history,
  rollout simulator (even oracle in-round clicks add only 0 to +2.4), ratio objective (±0.3), tie_decay inside mode 4
  (≈0; it helps at mode-2 level only), bagging (−), richer / LightGBM choice models (≈0 or −), rival hedges (≈0).
- **Open for round 3:** (1) mode 4 with an "only-us" feature, so the model learns how added items do (agent running);
  (2) users with history but no valid past click (3,370 rows in round 2) get lane A: hit items likely better (+1.9 to +4.1
  per row in emulation); (3) the 3rd+ exposure of a hit item is unmeasured. Round-2 labels will measure it.

## Round-3 plan
Round-2 labels (~19:00) → `phase2/r3prep/review_r2.py` and a test bench (being built) → `make_own_prev.py` with the
rival offers → round-3 tarball from `luka/r3`; config must again include `"reoffer_recent": 4` (and `br_mode`). The run
log must show `own_prev covers ~150000/150000`.
