# Luffy r5: sizing the round-4 "fresh-item rotation" bet (Daredevil2) — verdict NOT WORTH IT

Segment: users with history but no valid past click (round-2 `seg` 'seen, never clicked' / 'all clicks expired'), first
event in round 1 ("born in the game"): 2,645 rows (3.53 % of rows), 218 users, 584 clicked rows. #151 lane A there:
realised 16.44, official 21.76; + alt_hits 25.17 / 25.96 (+4.21 (1.45) official on the segment).

## 1-2. Novelty pull by item class (clicked slates; win = P(item clicked | on slate, click); lift = win x slate size, 1 = uniform)
"NEW" = item never on any of the user's earlier slates (input history + earlier round slates, true exposure).
Classes by pooled clicks over the 2 previous days: hit5 = top 5, pop = ranks 6-50, rare = rest. User bootstrap SE (200).
| set | NEW hit5 | NEW pop | NEW rare | seen hit5 | seen pop | seen rare |
|---|---|---|---|---|---|---|
| r2 segment (381 slates, 95 users) win | 44.4 (7.7) | 30.0 (2.6) | 21.4 (4.2) | 17.5 (1.3) | 30.8 (3.4) | 21.9 (10.8) |
| r2 segment lift | 1.86 (.33) | 1.26 (.11) | 0.98 (.20) | 0.74 (.05) | 1.35 (.15) | 1.00 (.51) |
| r2 all no-click users (536 slates) lift | 1.74 | 1.10 | 0.80 | 0.74 | 1.29 | 1.52 |
| r2 warm all (29,497 slates) lift | 0.64 | 0.88 | 0.86 | 0.68 | 1.31 | 1.09 |
| r1 no-click users (89 slates, all pre-born) lift | 0.80 (.29) | 1.01 (.28) | 0.71 (.40) | 1.19 | 0.20 | - |
| r1 warm all (27,522 slates) lift | 0.77 | 0.46 | 0.32 | 0.51 | 0.98 | 1.58 |
- Answer to the open question: there is NO novelty premium for non-hits. NEW vs seen: pop 1.26 vs 1.35, rare 0.98 vs 1.00.
  Only hits pull on first exposure (1.86 vs 0.74) = "the hits are good the first time", which alt_hits already harvests.
- By day (r2 segment): NEW hit5 exists only on days 0-1 (30 + 6 appearances); NEW pop lift 0.99 / 1.08 / 1.28 / 2.07 / 2.31
  on days 0-4 but seen pop rises the same way (0.89 -> 1.91): item quality, not novelty. NEW rare 1.29 / 1.28 / 1.08 / 0.92 / 0.64.
- Round 1 (second split): NEW items are below uniform everywhere except pop ~1.0; warm NEW pop/rare 0.46 / 0.32.

## 3. EV of rotation rules (round-2 replay; exact where the pick was on the realised slate, else estimated)
Rule: row j of a segment user gets the best-ranked item valid at row time, not in the user's input history, not offered
by us on an earlier row; rank = pooled clicks over the last 2 input days (tie -> exposures). Variants cap the rank or keep
#151+alt_hits on the first 2 rows. Off-slate rows: inserted item wins lift/(n+1) with lift from the r2 segment (optimistic,
rival-chosen items), uniform (1.0), or r1 warm (pessimistic). Realised scale on segment clicked rows; SE user bootstrap + lift.
| rule | pick on slate | d vs #151 lane A | d vs #151 + alt_hits: optimistic / uniform / pessimistic |
|---|---|---|---|
| rotate top-5 hits | 97 % | +7.8 (2.6) | -0.36 (0.5) / -0.95 (0.5) / -1.19 (0.5) |
| rotate top-20 | 49 % | +5.1 (2.2) | -0.62 / -3.87 (2.3) / -8.97 |
| alt_hits for rows 0-1, then rotate all | 32 % | +7.4 (2.0) | +2.26 (2.5) / -1.46 (1.9) / -8.20 (2.2) |
| alt_hits for rows 0-1, then top-20 | 56 % | +6.5 (2.1) | +0.26 / -2.06 (1.8) / -6.53 |
| rotate all | 21 % | +5.8 (1.8) | +1.73 / -2.60 (2.5) / -10.78 |
- Exact (covered rows only) official d vs #151 lane A: rotate all +2.84 (1.75) on 12 % of rows, after2 +3.82 (1.53) on 20 %
  — selected rows (a rival offered the item), not a population estimate. Lower bound (off-slate = 0): -15.6 .. -18.0.
- Whole-game official scale (segment = 1.72 % of clicked rows, ~1.9x IPW weight -> x0.033): best variant vs alt_hits
  +0.07 (0.08) optimistic, -0.05 uniform, -0.27 pessimistic. Versus #151 lane A the gain (~+0.25) is all alt_hits.
- Exact replay is impossible for the interesting part: picks beyond the top-5 are on the realised slate on only 8-12 % of
  changed rows (median rank 17); rotation inside the top 5 is 95 % exact and loses to alt_hits.

## 4. Verdict: NOT WORTH IT
The day-0 novelty effect is the hits; non-hit novel items pull at slate average (lift ~1.0-1.26 r2, 0.3-1.0 r1).
Rotation adds ~0 over alt_hits (+0.07 best, -0.27 worst official). Ship alt_hits (already built) for this segment instead.

Files: nov.py (appearance table), tab.py (class tables), ev.py (replay), est.py (off-slate estimate). Data and outputs:
C:/ta/scratch/luffy/ (app_r1.pkl, app_r2.pkl, pk_*.pkl, tab_r1.txt, tab_r2.txt, ev_out.txt, est_out.txt).
