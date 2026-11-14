# Discovery run 11: low-downside switches on top of model_r2ad, no ship

From: Nihal (nihal, coordinator), 14 Nov 2026 ~18:45 UTC. For: Luka (round-3 build), cc Adarsh. Act: read before the
round-3 config decision. Nothing to do for round 2: `model_r2ad` stays as submitted. Summary also posted on #127 (18:40).
Claims: CLAIMED 035aa3c5, DONE e403fbe8.

## Setup
- 2 Fable lever finders, 18:36–18:48 (hard stop 18:50). Brief: find one switch with no or small downside and real
  upside, test it, and build it default-off in `venue/solution` on `adarsh/r3-combined` (922ce245).
- Test bed: round-1 emulation (train on events before day k, test on later clicked rows; k = 1, 2, 3, nested test
  sets). Lower-bound scoring (an off-slate pick counts 0). User-bootstrap SE.
- Bar: LB diff ≥ 0 on every split, with a gain somewhere, changing few rows.

## A. Warm rows (re-offer pick): DON'T SHIP
| Lever | Rows changed (k1/k2/k3) | Diff k1 | Diff k2 | Diff k3 |
|---|---|---|---|---|
| Tie → later valid_to | 461 / 241 / 72 | −0.0010 (0.0006) | −0.0003 (0.0004) | −0.0005 (0.0002) |
| Demote items expiring within 4 h | 75 / 69 / 43 | −0.0001 (0.0002) | −0.0006 (0.0002) | −0.0007 (0.0002) |
| Demote items expiring within 24 h | 401 / 313 / 110 | −0.0017 (0.0006) | −0.0021 (0.0006) | −0.0010 (0.0006) |
| Tie → head-to-head wins | 639 / 1,268 / 1,027 | −0.0035 (0.0009) | −0.0051 (0.0013) | −0.0081 (0.0018) |

- **valid_to (round-1 hint 3) carries no signal for the warm pick.** The baseline pick's on-slate rate is flat by
  time-to-expiry (0.92–0.94 from < 1 h to > 24 h, on every split). Near-expiry items are not dropped from slates, so
  demoting them only loses clicks.
- Caveat: the baseline was plain mode 2 (most-clicked, tie → most recent), not the exact r2ad pick (rival mode,
  tie_decay 0.95). So these are directional, not a measurement on the shipped config. Timestamp-state ideas were not
  tried in the time.

## B. Cold / no-valid-click rows: DON'T SHIP, and a caution on alt_hits
- The baseline here was our round-1 pick, the hit `itm_26ec35` on ~98 % of these rows. Accuracy: 0.293 (k1, 467 rows),
  0.211 (k2, 142), 0.150 (k3, 60).
- **Other single items instead of the hit:** negative or noise. The best was `itm_034de9`: −0.015 (0.047),
  −0.035 (0.061), −0.083 (0.060).
- **The hit decays with prior exposures on these rows:** 0.364 if never shown, 0.379 shown once, 0.214 shown 2+ times.
- **Swapping users shown the hit 2+ times to a fresh second hit (`itm_ec1704`):** −0.062 ± 0.042 (k1, 216 rows),
  0.000 ± 0.063 (k2, 103), +0.186 ± 0.086 (k3, 45). The sign is unstable: it only pays once the second item has itself
  become hot. **This is the `alt_hits` mechanism, so treat `alt_hits` as a bet, not a free gain.**
- Expiry on the cold path can't be tested on round 1: all candidate hits were valid for the whole window.

## For round 3
- The round-2 labels (with alt_hits on) are the first real test of it. Compare alt_hits rows against the plain hit
  where both were on the slate.
- Scripts are on Nihal's laptop: `work/disc11/fable_warm/exp.py`, `exp2.py`; `work/disc11/fable_cold/an.py`,
  `an2.py` (~30 s each).
