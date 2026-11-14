# Area B RESULTS: new users and thin history (loop 'luka')
**PASS: none.  CANDIDATE BOMB: none.**  Status after round 1 (01:5x): r3 new-user rule and missdecay hold on both rounds; no change proposed.

## Round 1 (files: B/prep.py, B/q12.py, B/q3.py; outputs B/r1/q12_r{1,2}.txt, B/r1/q3_r{1,2}.txt)
Frames B/rows_r{1,2}.pkl rebuild the r3 policy exactly: new-user item and missdecay pick agree 100 % with S/r3test2/p_miss.csv.
Exact on clicked rows; SE = user bootstrap. Off-slate counted as a loss and the on-slate share is shown next to it.

Facts that change the questions:
- No known user has 1-3 events: known users have >= 15 events (15/20/35). So "thin history" here means 1-3 past CLICKS.
- Round 2, new users: #1 = 2387e0d5 until it expires (27 h into the round; 2,294 rows), then 0778e6cd (7,726 rows). The brief's "0778e6cd on all 10,020" is not exact.
- First row of a new user (k=0): #1, #2 and #3 each hit 26.8 / 26.8 / 26.6 with all three on 100 % of slates. That is a uniform
  pick among ~3.7 slate items. Later rows lock in on whichever item the user clicked first, so the rise from 27 % to 70 % is lock-in, not something the policy causes.

Q1 segments (r2 new users, 3,899 clicked rows; #1 48.7, on-slate 100 %). In every segment (row index, row day, first-row day,
first-row hour, row hour, span, #1 expiring or not, user halves) the most-clicked item is #1 or ties with it within 1 SE.
The only near-tie is k=0, where efb34042 gets 27.0 vs #1 26.8. 6c3e94ad (new at round start) takes 17-26 % of new-user clicks every day but is never top.
Q2 #2 minus #1 (r2): all -31.6 (2.2); k=0 +0.00 (3.18); k=1 -4.2 (3.9); day 0 -2.9 (3.1); rows where #1 = 2387e0d5 (before it expires)
-1.9 (3.0), both items on 99.3 % of slates; k 9+ -67.6 (3.7). Official-scale (cand3 q, off-slate = 0): all -25.3 (1.24); k=0 -2.73 (1.82);
#1 = 2387e0d5 rows -2.65 (1.83). #2 never beats #1, and "switch to the item that does not expire" does not help (-1.9 / -2.65).
Q3 thin known users (r2, missdecay pick md vs new-user item c1, c1 minus md): 1 click -62.9 (7.5) [md on-slate 100 %, c1 15 %];
2 clicks -52.8 (5.2); 3 clicks -36.3 (3.5). With both items on the slate: -7.4 (n 419). Users with 1-3 clicks whose md item has 1 click: -49.4 (3.1).
md wins in both halves and early and late days, and at k=0 too (-35.8 (2.9)).
Q4 round 1 (r1 input + r1 labels): new users #1 = 2387e0d5 on all 14,040 rows, 41.5 % realised, top in every segment.
#2 de77d82a is on only 9.8 % of slates, so #2 minus #1 is -38.7 (2.0). 0778e6cd (rank 4, 21 vs 25 clicks) is a close second (34-45 % per day).
Thin users: c1 minus md for 1 click -45.6 (5.2), 1-3 clicks -36.2 (2.0), both items on the slate -40.4. Same conclusion as round 2.

Cross-lane note (not area B; for the no-valid-click owner): known users with no valid past click got c1 on-slate 100 % in r1
and it hit 36.3 % (only 102 clicked rows). In r2, c1 was on 0 % of their slates (764 rows), so its effect there is unknown. Lane-A on r2 gets ~15.8 %.
