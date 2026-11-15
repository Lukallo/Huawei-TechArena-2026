# Nami r3: rows of known users with NO valid past click, exact replay on round-2 labels

Script replay.py (log_replay.txt, replay_res.csv); check2.py (on-slate check, add-ons over alt_hits).
Rows: 3,370 round-2 x_pred rows (nev 2,070 seen-never-clicked, exp 1,300 all-expired); 764 clicked (2.25 % of 33,934
clicked rows), 221 users -> tiny n, SEs ~2 points on the segment. Halves = md5(user) % 2. Shuffled control = the policy's
picks permuted among same-day segment rows.

## What PR #151 offers these rows
Lane A only: mode 2 has no valid past click, missdecay ranks only valid past clicks, new_user_item only users with no
event. alt_hits is not in the #151 config. Lane A model is not on this machine, so base = r2riv (round-2 lane A output on
the same input; mode 4 touched warm rows only). Lane A gave 2 items: b34042 71 %, 3e94ad 29 % (by day: b34042 until it
expires on day 3.9, then 3e94ad). Base realised on the segment 15.84 (nev 17.74, exp 12.31); best single item per day in
hindsight 27.49. r2ad (submitted) = base + alt_hits swap: byte-identical to my laneA_swap_if_seen1 rule (143 rows).

## Results, dLB vs base on the 764 clicked segment rows (SE); realised scale = x 764/33,934
| policy | changed | dLB (SE) | half0 / half1 | shuffled | realised |
|---|---|---|---|---|---|
| alt_hits = lane-A pair swap if user saw the pick >= 1 (= r2ad) | 143 | +6.81 (2.19) | +5.41 (3.05) / +8.12 (2.67) | +1.70 | +0.153 |
| next unseen top-5 day hit if seen >= 1 | 155 | +6.68 (2.21) | +5.41 / +7.87 | +1.05 | +0.150 |
| best unseen day hit (always) | 360 | +3.40 (2.32) | +1.35 / +5.33 | -2.09 | +0.077 |
| swap if seen >= 2 / >= 4 | 40 / 0 | +0.26 (0.49) / 0 | | | |
| exp: co-click / successor / co x hit | 259-268 | -3.9 .. -4.2 (0.9) | both halves - | | -0.09 |
| consensus count hits (1 d, 5 d = new_user_item rule, all) / most shown to user | 764 | -15.84 (1.7) | | | -0.36 |
Over r2ad (alt_hits on): "seen >= 2 -> next unseen in top-5" +0.26, changed 40, halves +0.54 / 0.00: noise.

## Reading
1. The only gain here is alt_hits, already built (alt_hits_cmd.py). It reproduces Luka's -0.13 +- 0.05 (r3 vs r2ad on these
   rows): +0.153 realised, ~+0.31 on a row-share scale (4.49 % of rows x 6.81). Pooled 3.1 SE, but half 0 alone is
   1.8 SE (fails the 2.5 SE select bar on h0); half 1 3.0 SE; shuffled +1.7 says ~1/4 of it is item mix, not targeting.
2. My emulation hit ideas re-tested exactly: hit2/nexthit = alt_hits (no extra); successor / co-click are clearly
   negative (-4, both halves); round-1 consensus hits (and the new_user_item pick) were on 0 % of these slates in round 2.
3. Clicks in the segment went to 3e94ad 193, b34042 94, then rival items 46987b 85, a6caf9 64 - not knowable at x_pred.
No new lever. Recommendation unchanged: ship alt_hits per alt_hits_cmd.py if it looks clean in the morning.
