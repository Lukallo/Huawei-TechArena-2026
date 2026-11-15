# Area B QUEUE
1. [done r1] Q1-Q4 descriptive. Nothing to pre-register: no candidate cleared the probe bar.
2. [done r2] Round-1 "rank-tie" risk for round 3: in r1, #1 and #4 of the consensus ranking were 25 vs 21 clicks (no clear #1). Check how
   stable the r3 consensus #1 is when built from round-2 feedback (expect 0778e6cd, 4,086 clicks, clear lead) and what happens if it expires early in r3.
   This is a robustness check, not a lever.
3. New-user k=0 is a uniform pick among slate items. Check whether slate size or composition for new users can be read from the input
   (it can't: the slate is other teams' offers). Probably dead.
4. Known users with 0 past clicks (but events): which rule covers them; measure c1 vs lane-A pick on r1, where c1 was on the slate.
   Overlaps the no-valid-click lane; only pass numbers to them.
5. (only if the round-3 catalogue drops 0778e6cd) look at the 6c3e94ad vs e346987b near-tie again; whoever runs round 3 can just read the log line 'top previous-round items'.
