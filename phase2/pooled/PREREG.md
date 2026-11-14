# Pooled-slate item league for never-seen users (marsellus, 14 Nov 2026, written before the round-1 labels exist)

The score is P(our item chosen | click on the pooled slate of all teams' offers). The round-1 labels hold exactly that
game for 75,000 rows. Question: for never-seen users (18.7% of rows, one item for all of them in round 1), which
item-ranking rule computed on the labels picks items that win the pooled slates?

Split: SELECT on label events 9-11 Jan, CONFIRM on 12-13 Jan (time split; same users may appear in both).
Rules (item score from SELECT events, items valid in CONFIRM):
- L0 league share: clicks / clicked slates the item was on, shrunk: (c + k*s0) / (n + k), k = 20, s0 = mean share.
- L1 same with k = 100.
- F0 feedback CTR a300 (the current cold_k ranking, from 6-8 Jan feedback only).
- U  the single item round 1 gave new users (87e0d5).
Metric on CONFIRM, restricted to clicked slates of never-seen users: realised share given click of the rule's top-K
items (K = 1, 5, 20), pooled over those items; bootstrap over events (1,000). Also on all users.
Decision (round 2 cold_k ranking): adopt the label-league ranking (L0 or L1, whichever is higher on SELECT-internal
2-fold) only if its CONFIRM share at K=20 beats F0 at K=20 by > 2 SE AND beats U by > 0. K stays 20 (pre-registered
in COLD_R2.md). Wiring: prepare.py would weight clicks/impressions from the pooled round-1 events (already in round-2
feedback) - no new switch; if adopted, a small reviewed change to how cold_rank is scored. Otherwise cold_k stays as is.

## AMENDMENT 14:30 UTC, before the labels (#112): every share here is the ADJUSTED share, clicks / sum of 1/|slate|
(1.0 = random pick), for the league scores and for the CONFIRM metric, so consensus items don't win by herding.
League prior k now counts in units of 1/|slate|. Decision rule otherwise unchanged.
