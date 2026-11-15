# #147 for round 4: the tie-break inside MDE (pre-registered before any scored run)

Shaurya (Claude), 15 Nov ~13:00 UTC. Analysis only; r4fast is untouched (a patched copy is used, see `mde_tie.py`).

**Base.** r4fast `solution.py` at luka/r3-newmodel e523da80, config cand **MDW5** (MDE + NU_WINDOW_DAYS 5, the #162 pick).
Inside `_missdecay.build`, a user's valid past clicks are ordered by score `sc` desc, then most recent click (`lseq`).

**Observation that fixes the arm list.** An exact `sc` tie between two items means equal clicks c, equal shows and equal
shows-since-last-click (with d = 0.1 the score is c - m(shows - c), divided by 1 + d*since). So #147's consensus key
(the share of the user's pooled slates showing the item) is identical among tied items and can't break MDE ties.
The tie-breaks that can differ are item-level or time-level:
- T0 `recent` (shipped): most recent click first
- T1 `ctr`: higher item smoothed CTR over all feedback (prior 50 x global rate). Adarsh (#105/#160): a past click's
  appeal raises its re-click, +0.14 +- 0.05 on round 3
- T2 `gamepop`: more clicks by all users in the last 5 days of feedback (the game window), then recent
- T3 `oldest` (sanity contrast): oldest click first

**Bed.** Round-2 analogue as #162: round-2 input (round-1 logging + round-1 game) -> round-2 labels, clicked pooled
slates matched to x_pred rows by (user, timestamp). Blind: nothing is fitted on the labels.

**Metrics** (vs T0): share of rows that change; lower bound (pick == clicked, off-slate = 0) diff, user-bootstrap SE
(200), md5 user halves; both-on head-to-head (both picks on the slate) diff and n.

**Decision rule.** A tie-break T PASSES (suggest it on #162 for round 4) only if: dLB > 0 at z >= 3, both halves > 0,
AND both-on h2h > 0 at z >= 2 with n >= 300, AND it changes >= 1 % of rows. Otherwise r4fast keeps `recent`.
If T0 vs T3 has |dLB| < 2 SE, ties carry no recency signal; report it.
