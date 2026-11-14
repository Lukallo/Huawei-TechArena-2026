# Results: four untried recommender ideas vs mode 2 (PREREG.md, pushed at 18:04:49 UTC, before the runs)

**Verdict: none of them should replace tie_decay (TD).**
- Only the MNL passes the pre-registered bar vs mode 2, and it's no better than TD (+0.0029 ± 0.0031).
- Its head-to-head on fair rows goes the other way, so its gain looks like an artefact of the emulation, not a
  better pick.
- EB-CTR, dynamic CTR and fatigue all lose to mode 2.

Harness: the team's (Tanmai's `mode3_check` scoring), run separately on each idea branch. The anchors are identical in
every run: mode 2 0.5113 / 0.5223 and TD +0.0054 ± 0.0021, on 12,121 rows. Raw output is in `RESULT_<idea>.txt` on
each branch.

## Ranking (the team's metric: pooled Δ hit vs mode 2, user bootstrap 1,000)
| rank | idea (branch) | Δ vs M2 | Δ vs TD | rule | head-to-head, both on slate |
|---|---|---|---|---|---|
| 1 | MNL choice model (`shaurya/idea-mnl`) | **+0.0083 ± 0.0032 (z 2.6)** | +0.0029 ± 0.0031 (z 0.9) | PASS vs M2, not over TD | **MNL 0.290 vs M2 0.367 (n 990)** |
| — | *TD, the anchor (tie_decay)* | *+0.0054 ± 0.0021* | — | *passed earlier* | *TD 0.377 vs M2 0.301 (n 366)* |
| 2 | dynamic-CTR tie-break (`shaurya/idea-dynctr`) | −0.0047 ± 0.0028 (z −1.7) | −0.0101 ± 0.0031 | FAIL | 0.275 vs 0.329 (n 854) |
| 3 | EB-CTR tie-break (`shaurya/idea-ebctr`) | −0.0060 ± 0.0028 (z −2.2) | −0.0114 ± 0.0032 | FAIL | 0.262 vs 0.327 (n 896) |
| 4 | fatigue tie-break (`shaurya/idea-fatigue`) | −0.0105 ± 0.0014 (z −7.5) | −0.0158 ± 0.0023 | FAIL | 0.636 vs 0.114 (**n 44**) |
| — | control: M2 with random ties | −0.0075 ± 0.0024 | | negative, as it should be | |

Idea 5 (choosing variance by leaderboard standing) is a strategy for the leads, not a pick rule, so the labels can't
score it.

## Reading (written after the results)
- **The emulation rewards "the pick is on the historical pooled slate".** A pick that no rival offered scores 0
  in the replay, whereas in the real round our own offer is always on the slate. The head-to-head on rows where both
  picks were on the slate is the fair comparison. Mode 4 died for the same reason (discovery run 9), and Tanmai's
  note on TD warns about it too.
- **MNL:** where its pick differs from mode 2, the pick is on the slate 97.7 % of the time vs 65.1 % for mode 2. On
  fair rows it **loses** (0.290 vs 0.367). Its weights say what it learned: a positive weight on rejections
  (+0.50) and on the decayed count (+0.65) means items shown a lot recently, i.e. items the rivals are offering. The
  bar passed, but this is an on-slate artefact, not a better choice model. Don't ship it.
- **Fatigue:** the mirror image of the MNL. Items the user rejected recently are on the slate, and items not
  rejected mostly aren't (its differing picks are on the slate 8.5 % vs 94.2 %), so it loses heavily in the
  replay. On the 44 fair rows it wins 0.636 vs 0.114. n = 44 is far too small to act on, but that is the only hint in
  this run that something might be real. A check would need many more fair rows; the round-2 labels would add them.
- **EB and dynamic CTR:** they lose on both measures, consistent with the labels result that item appeal hurts
  (`appeal_alpha` 1: z −48).
- Discovery run 10 (171 rules on top of mode 2 + TD, no survivors) already suggested there isn't much left in
  tie-breaks. This run adds four principled families to that list.

## Recommendation
Keep TD (tie_decay 0.95) as decided. No change from this work. If anyone wants to follow up, the fatigue
head-to-head (n 44) is the only lead, and only with a fair-row metric on more data.
