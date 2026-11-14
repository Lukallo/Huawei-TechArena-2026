# Lever finder r1: error-map row 1 (r3 pick has 0 < f_pool <= 0.5). Verdict: artefact, no lever. One trap flagged.
Scripts: build.py (cand_T3.0/4.0.pkl), seg.py (seg_out.txt), rivsw.py (rivsw_out.txt), rule_a.py (rule_a_out.txt).
- S = 947 rows T=3 (7.8% of warm) / 482 T=4. r3 pick on slate 21.9 / 24.1 %, our r1 offer = pick 2.6 / 5.2 %. LB 13.9 (1.5) / 18.3 (2.1).
- Pick when on slate wins 63.8 (4.2) n=207 / 75.9 (4.6) n=116 (warm average on-slate 56 / 58). When our r1 offer forced it: 56 (14) n=25 / 76 (12) n=25.
- 70 / 73 % of S rows have a high-f (>0.7) valid past click (alt), always on slate. h2h both on slate: fav 67.4 vs alt 8.5, d -58.9 (7.3) n=129 T=3; -71.4 (7.0) n=77 T=4.
- Counterfactual-slate yardstick (keep: fav win | fav on slate; switch: alt win | alt on & fav off): 67.4 vs 32.7 T=3, 76.6 vs 30.3 T=4.
- Existing rival switch fires on only 6 / 3 S rows (model p already keeps the fav). Nothing to fix there.
- Rule (a) "switch to alt if click lead <= k" (thr 0.5/0.7 x k 0/1/2 = 6 variants): LB dLB +0.43..+0.89 (SE 0.10-0.23), passes the LB bar
  on both splits, BUT h2h -50..-69 and CF -31..-41 pts per switched row -> real-round cost ~ -1.3 (T=3) / -1.8 (T=4) pts at k<=1.
  Control (same gate, random other past click) also LB-positive +0.03..+0.25 -> any switch off a rarely-on-slate pick gains LB.
=> Row 1's 1.81-pt "loss" is a yardstick artefact; the policy is right in this segment. LB is invalid as a yardstick when the
   baseline pick has low f_pool; use h2h / CF-slate there.
