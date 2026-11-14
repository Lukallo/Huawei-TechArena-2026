# New users (18.7% of rows) and never-seen items: round-2 rule (pre-registered before the round-1 labels exist)

Facts (round-1 input): 936 of 5,000 x_pred users never appear in feedback (18.7% of rows, even across days); round-1
lane A gave all 14,040 of their rows ONE item (87e0d5, 25/93 in feedback). 521 catalogue items arrive during the round
and none is in feedback. Organiser hints (14 Nov): "count users you've never seen, decide what your model does for
them"; "every catalogue column is there for a reason".

Select (8 Jan held out, fit 6-7 Jan; exploratory): which item-only rule's top-K picks hold up best on 8 Jan:
smoothed CTR with prior a in {20, 100, 300}, a Beta lower bound (10th percentile, prior 20), click count (P0).
Metric: pooled held-out CTR of the top-K items (K = 1, 5, 20), impressions on 8 Jan.

Confirm (round-1 labels, 9-13 Jan, independent): for the rule picked on 8 Jan, its top-K items (computed from 6-8 Jan)
vs the item we actually gave new users (87e0d5): realised share given click on the pooled slates, bootstrap over
events. Also: share given click of late-arrival items (valid_from > window start) vs others, by hours since valid_from.
Ship for new users only if the confirm diff > 2 SE; spread new users over the top-K items (K picked on 8 Jan)
round-robin by user so one bad item can't take all of them. Late items: report only, no change unless their share
given click beats the others by > 2 SE.

## Selection on 8 Jan (run before the labels; held-out CTR of top-K items, global held-out CTR 0.050)
| rule | K1 | K5 | K20 | K50 |
|---|---|---|---|---|
| click count | 0.280 (7/25) | 0.154 | 0.153 | 0.136 |
| CTR a20 | 0.000 (0/15) | 0.151 | 0.119 | 0.137 |
| CTR a100 | 0.263 | 0.154 | 0.155 | 0.124 |
| CTR a300 | 0.263 | 0.184 | 0.152 | 0.128 |
| Beta LCB10 a20 | 0.273 | 0.148 | 0.145 | 0.126 |
All top sets hold up at ~3x the average; differences between rules are noise; K=1 is a coin toss.
**Picked: CTR a300, K=20, round-robin by crc32(user) % K over the top-20 items valid at the row's time.**
Switch `cold_k` in solution.py (0 = off, today's behaviour). Confirm on round-1 labels per the rule above.

## Extra held-out check, 14:20 UTC (exploratory, not the pre-registered confirm)
Same setup as round 1, shifted back a day: lane A trained on 6-7 Jan gives all 14,040 never-seen-user rows ONE item
(77d82a). Held-out 8 Jan CTR: that item 0.263 (5/19 impressions); top-20 CTR a300 set 0.152 (468 impressions); global
0.050. top-20 minus current: -0.115 +- 0.105 (z -1.1). **No evidence that spreading beats the single pick**; both are
3-5x the average. Under full credit, the consensus top item may be the better offer anyway. cold_k stays OFF unless
the labels confirm (> 2 SE).
