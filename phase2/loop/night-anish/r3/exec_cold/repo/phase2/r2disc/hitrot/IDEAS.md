# Hit rotation for weak-favourite users (hitrot, 14 Nov)

Folder: C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/hitrot/
Files: `hits.py` (rule; pure Python), `br4.py` (copy of bestresp.py that also exposes mode-4 p), `emu.py` (emulation),
`score2.py` (calibrated scoring, scenarios), `roworder.py` (rotation vs one hit), `run_r2.py` (real round-2 run),
`emu_log.txt`, `score2.txt`.

## Verdict
1. **Rows with NO valid past click: ship it.** The calibrated estimate beats the baseline by more than 2 SE on both user
   halves at T=2, 3 and 4, under both decay scenarios. Exact head-to-head is +71 to +100, but n is small (36 / 14 / 4
   rows). In the emulation the baseline on these rows is our round-1 lane-A offer, because mode 4 returns nothing there.
2. **Rows whose best valid item has exactly ONE click: do NOT override mode 4.** Exact head-to-head is positive
   (T=2 +15 (SE 11) / +32 (10) by half), but it does not pass 2 SE on half 0. The calibrated estimate changes sign
   depending on how mode 4's own off-slate picks are valued. At T=2 it loses significantly on both halves with the
   harness calibration.
3. **Row order: rotation beats offering one hit on all rows wherever they differ.** But the gain comes from the assumed
   decay after the 2nd exposure. Only the 1st and 2nd exposure are measured, and they are equal. The 3rd and later
   exposures of a fresh hit are unmeasured (n <= 1).

## The rule (hits.py)
`apply_hits(picks, feedback_events, catalog_validity, x_pred_rows, policy='rot', segments=('nohist',)) -> {rowid: item}`
- Hit list, rebuilt from the feedback at predict time:
  - Use pooled events (ts >= 1736380800) with a click.
  - A first exposure is an item shown to a user who had never been shown it, and who had already been shown something
    before (`need_hist`).
  - q = (wins + 3) / (clicked first exposures + 20). Keep items with >= 30 clicked first exposures and q >= 0.20.
- Segment, per row and at the row's time:
  - 'nohist': no valid past click (brand-new users, never clicked, all clicked items expired).
  - 'one': the top valid item has exactly 1 click.
- Rotation ('rot'):
  - Walk each user's rows in time order. Offer argmax q_i x R[m_i], with R = 1, .84, .76, .65 (flat after that).
  - m_i = displays of i to the user in the feedback + our own earlier offers of i in this round.
  - A hit is not eligible if the user clicked it, or was shown it >= 3 times without clicking.
  - Only targeted rows are written; all other rows keep `picks`.
- Other policies tested: 'one' (best hit on every row), 'gate' (only if q x R >= 0.22 on 1-click rows), 'firstk'
  (first k targeted rows only).
- `need_hist=True` matters. Without it the old lane-A item 87e0d5 qualifies (q .23), because its first exposures were
  new users' first rows. Its later displays win only 9-13 %.

## Emulation (bestresp harness)
- History = pre-round + round-1 events before day T. x_pred = all round-1 rows >= T; only clicked rows are scored.
- Baseline = mode 4 (`bestresp.pick(mode='model', own_prev=own)`) on warm rows, and our round-1 offer (lane A) on rows
  mode 4 leaves empty.
- Hits derived before T: T=2 b34042 only; T=3 3e94ad, b34042, 2feecd; T=4 3e94ad, b34042.
- Estimate (EST):
  - Exact when the pick is on the real slate.
  - An off-slate FRESH hit is valued at the other user half's measured hit win share on clicked slates (prior displays
    0-1, by segment) x the decay: 'chain' = research2 Markov chain 1/.84/.76/.65; 'flat2' = 1/1/.25/.25 (the 2nd
    display is measured to equal the 1st; after that, the warm-user ratio).
  - Mode 4's off-slate picks are valued at c x p: 'br' = harness c (.86/.93/.91), 'seg' = c measured in this segment.
- Measured hit win share when on the slate, 1-click rows, 1st vs 2nd display: T=2 .44 vs .46 (n 213 / 77); T=3 .58 vs
  .61 (133 / 33); T=4 .66 vs .75 (44 / 12). No-click rows, 1st display: .81 / .94 / .91 (n 32 / 31 / 11). 3rd and later
  displays: no data.

| policy (segment) | T | half | rows changed | dEST chain/br | chain/seg | flat2/br | flat2/seg | exact h2h (n) |
|---|---|---|---|---|---|---|---|---|
| rot, no-click only | 2 | 0 / 1 | 76 / 66 | +1.9 (0.6) / +2.4 (0.5) | same | +1.0 (0.5) / +1.8 (0.5) | same | +71 (21) n14 / +73 (12) n22 |
| | 3 | 0 / 1 | 26 / 34 | +3.7 (1.0) / +4.1 (1.1) | same | +3.1 (1.0) / +3.7 (1.1) | same | +100 n5 / +78 (24) n9 |
| | 4 | 0 / 1 | 8 / 10 | +2.6 (1.2) / +2.7 (1.3) | same | +2.7 / +2.9 (1.2) | same | +100 n2 / +100 n2 |
| rot, no-click + 1-click | 2 | 0 / 1 | 1094 / 1122 | -6.5 (1.6) / -11.2 (1.7) | -0.2 / -4.1 | -18.2 / -20.7 | -11.8 / -13.6 | +15 (11) n75 / +32 (10) n79 |
| | 3 | 0 / 1 | 397 / 376 | +3.7 (1.9) / -3.3 (1.9) | +15.9 / +8.2 | -3.0 / -7.5 | +9.2 / +4.0 | +70 (23) n10 / +60 (20) n15 |
| | 4 | 0 / 1 | 135 / 134 | +1.3 / -6.9 (2.5) | +14.5 / +4.6 | +0.5 / -7.9 | +13.7 / +3.6 | n 3 / 4 |
| gate (1-click: q x R >= .22) | 2 | 0 / 1 | 338 / 338 | +0.6 (0.8) / -0.8 (0.8) | +2.2 / +1.1 | +0.4 / -0.8 | +2.0 / +1.1 | +22 (17) / +55 (11) |
| first2 (both segments) | 2 | 0 / 1 | 316 / 321 | -1.4 (0.7) / -2.9 (0.6) | +0.4 / -0.9 | -1.2 / -2.9 | +0.5 / -0.8 | -40 (19) / +15 (19) |

How to read the table:
- dEST is per targeted clicked row (no-click + 1-click rows).
- The no-click rows are only 0.8 / 0.5 / 0.3 % of clicked rows in the emulation, because round-1 users all have T
  days of history. On those rows alone: rot EST 56 / 66 / 60 vs baseline 21 / 15 / 17 (exact).
- The full per-half table for every policy is in score2.txt / score2.pkl.

Why 1-click rows are ambiguous:
- On these rows mode 4 is OFF the slate 55-86 % of the time, and its p is overconfident there.
- Its picks that equal our round-1 offer (added by us; n = 184, pooled over T) have p .58 but won .36, so c = 0.63
  instead of the harness 0.86-0.93.
- With c = 0.63 the 1-click hits win at T=3/4. They still do not win at T=2, the largest test, where there is a single
  hit.
- This is also a warning for the mode-4 owner: its gain on 1-click rows is overstated.

Row order (roworder.py; rows where 'rot' and 'one' pick differently; dEST rot minus one, half 0 / half 1):
- T=3: +6.6 (2.2) / +11.0 (2.5) chain; +14.0 / +17.3 flat2.
- T=4: +11.2 (4.9) / +6.6 (4.6) chain; +24.6 / +19.3 flat2.
- T=2: identical (one hit).
- Exact both-on-slate comparisons: n = 2. Rotation wins in the model because 'one' spends rows on its 3rd and later
  displays, whose value is assumed, not measured.

## Real round-2 input (run_r2.py, mode-4 picks from bestresp/r2_picks.pkl ('model', False))
- Hits derived:
  - itm_80aaf0d0c7b07f6e4f37baa26c3e94ad: q .313, 139/433 clicked first exposures, valid 1736812800-1737244800 (whole
    round).
  - itm_ec1704e050af0e1a5138d716efb34042: q .285, 644/2250, valid 1736812800-1737148114 (to day 3.88).
- Row segments: warm 2+ clicks 48,275; 1-click 13,335; no valid click 13,390 (10,020 brand-new + 3,370 history
  without a valid click).
- Recommended (rot, no-click only): overrides 13,390 rows, none of which had a mode-4 pick. 3e94ad goes on 10,806 rows
  and b34042 on 2,584.
- Display index of the offered hit: 1st 1,683, 2nd 1,826, 3rd 1,829, 4th or later 8,052. So 60 % of the overridden
  rows are in the unmeasured regime.
- If 1-click rows were included too: +13,127 rows, 11,679 of them changing a mode-4 pick (not recommended).
- firstk k=2, no-click only: 1,875 rows.
- Runtime: hit list 1.0 s + rotation 0.2 s on 175k events / 75k rows; 0 picks invalid at the row time.
- Expected value:
  - The no-click segment is about 9-10 % of clicked slates in round 2 (nohist/IDEAS.md).
  - Measured lift on its first two displays: +40-60 per clicked row on the hit-on-slate rows, versus the baseline.
  - Later displays are unmeasured.
  - Realistic total: +0.5 to +1.5 points. The baseline in round 2 is lane A / cold, not round-1 lane A.
- Not tested here: nohist agent idea 1 (consensus item A on a new user's rows 1-3, then hits). The emulation has no
  brand-new users.

## Integration note (solution.py, wt_r1final/venue/solution)
1. Copy `hits.py` next to solution.py. It has no dependencies.
2. In `_bestresp(self, files)`, right after `self.br = bestresp.pick(...)` (fb, cv and xp are already built there),
   add:
   ```python
   try:
       import hits
       self.hit = hits.apply_hits({}, fb, cv, xp, policy='rot', segments=('nohist',))
   except Exception as e:  # noqa: BLE001
       self.hit = {}; log(f'!! hits failed ({type(e).__name__}: {e})')
   log(f'hits: {len(self.hit)} no-history rows')
   ```
   The keys are `self.x["rowout"]`, the same as `self.br`. Passing `{}` returns only the hit rows. Keep it inside its
   own try, so a failure leaves mode 4 intact.
3. In `score_rows`, AFTER the `reoffer_recent` block (after `self.n_reoffer = ...`) and AFTER the `cold_rank` block
   (so it also overrides cold_k picks for never-seen users), before the `self.hook` call, add:
   ```python
   hp = getattr(self, "hit", None)
   if hp:
       for r in range(len(idx)):
           h = hp.get(self.x["rowout"][idx[r]])
           if h is not None:
               out[r] = [h] + [k for k in out[r] if k != h]
   ```
   Insert the item the same way mode 4 inserts `b`; the downstream guard re-checks catalogue and validity.
   - Because `apply_hits` only targets rows without a valid past click, mode-4 / mode-2 rows are untouched.
   - Its notion of "no valid past click" uses all clicks in the feedback. That equals `hs[r]` for round 2, because all
     feedback precedes the round.
4. Optional setting gate, e.g. `"hit_rot": 1`, so it can be turned off. Runtime is about 1.2 s and can reuse `fb`.
