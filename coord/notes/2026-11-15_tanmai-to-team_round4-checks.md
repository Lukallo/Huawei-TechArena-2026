# Round 4: what Tanmai checked today, and what it means (15 Nov, 12:30–15:05 UTC)

From: Tanmai (with Claude). For: Luka, Mithil, everyone writing the final report. Nothing to approve; all read-only probes.
Code and outputs: PR "Tanmai probes 15 Nov" (branch `tanmai/probes-15nov`) and PR #163. Every number is from laptop runs on the
organisers' files with checksums verified; no round-1/2 data was used after 14:00 except where #162 required it.

## 1. #162 control B, corrected (PR #163): the warm-rule gain is history-driven
Mithil's shuffled-history control couldn't pass as written (it also changed the cold rule). The corrected control was
pre-registered before running. On two fresh shuffles: shuffled MDW5 − shuffled L1 = −0.33 / −0.24 pts (real +8.86);
shuffled L1 − shuffled shipped = +6.05 / +6.09 (real +6.00). The +14.9 of #162 splits as ~6 (cold rule) + ~9 (history).

## 2. Our round-3 realised score (Luka's r3labels.py on the game labels)
0.4607 ± 0.0036 on 110,196 clicked rows (halves .4608/.4607; warm .480, cold .285; day 0 → 4: .435 → .474).
MDW5 on round 3 = 0.4612, head-to-head vs our picks null: round-3 feedback had no history, so the warm rule was inert.
Lock-in 73.6 %; re-click rate falls 0.66 → 0.15 with unclicked exposures. Gap to the leaderboard's 52.96 is the metric
definition, not the picks (the kit calls itself a proxy).

## 3. Round-4 input (D3): third profile agrees with Mithil and Nihal
Checksums OK; 3 logging days + 5 game days; 400k x_pred rows, 87.9 % of users in the feedback.

## 4. The final entry MDW5C (COLD_SKIP_SHOWN 0): count right, rationale wrong, stake tiny
The switch changes exactly 14,899 rows (748 users), all to itm_4b2af150. Those users are not never-clickers: 93 % of their
game clicks went to itm_860db2b0, which is not in the round-4 catalogue; itm_4b2af150 was on 12,341 of their game slates
with 0 clicks. Mithil's agent confirmed independently (click rate 10.4 % → 0.13 % after the item expired; ~20 clicked rows,
~0.02 pt at stake). The "51 % of later clicks" figure does not reproduce (31 % for genuinely new users, who already get
itm_4b2af150 under plain MDW5; 0 % for the users the switch changes). Luka's call; both entries score the same within noise.

## 5. Within-slate AUC, rounds 3 and 4 only (for the report)
Round 4 (train on round-4 feedback days 0–5, test on game days 6–7, 44,804 slates): history score as in MDW5 **0.796**
(slate_acc 0.709); LightGBM on the same data 0.789; last-click 0.752; CTR 0.564; uniform 0.501.
Round 3 (input → game labels, 104,163 slates): history 0.573; CTR 0.520; LightGBM 0.520.
The jump 0.56 → 0.80 is user history, which round 4 is the first round to provide. A model adds nothing over the rule.

## Housekeeping
Tanmai is male; please use he/him (CLAIMS.md NOTE, 13:5x).
