# RESULT: data-only alt_hits rule vs #152's derivation (round-2 replay; PREREG.md). Written 2026-11-15 08:43 UTC.
- Gate: #152 build (9f94d04, q6b orig.zip md5 1531cc52) + C152 + #152 list -> offers byte-equal to q6b orig_c152.csv (51.36).
- Head (model-free rule, base): [ec17, 80aa] = #152's list exactly -> offers byte-equal, dLB 0.00. The rule reproduces #152
  from the input alone (no model run). With 2 items the order can't matter (swap goes to the first UNSEEN listed hit).
- Tails (paired vs (a), user bootstrap 400; precise.txt; score_round.txt):
  v1 fe-rate  +fd22a,5898,7403: +0.053 (SE 0.030) z 1.78 P>0 0.96 worst -0.006, halves +0.05/+0.06; 432 picks changed, clicked 134: 30 W / 12 L
  v2 rising   +fd22a,c3cc,49df: +0.041 (SE 0.031) z 1.33 P>0 0.91 worst -0.021; 529 changed, 30 W / 16 L
  v3 blanket  +c3cc,0ecd,c87a:  -0.006 (SE 0.004); 66 changed, 0 W / 2 L
  ctrl1 -0.035 (0.013), ctrl2 -0.027 (0.012), ctrl3 -0.003 (0.003): random tails win 0 rows, lose 1-12 (the stale hit still wins ~8 %).
- All gain is one item: fd22a (406 rows, 130 clicked: 30 new wins 23 % vs 11 old wins 8.5 %); 5898 0/1, 49df 0/5.
- Verdict: no lever (bar +0.30 / 2 SE). v1 is a tiny BET: +0.05 +- 0.03, P>0 0.96, worst -0.01; it rests on one item.
  Controls are negative beyond 1 SE (not a clean null) but in the direction that supports v1 (vs ctrl1 v1 is +0.09).
  3 variants tried, best reported. 75,000 / 0 dup / 0 invalid for every file (check.txt).
- Deliverable: derive_hits_r4.py ROUND_INPUT --variant base|v1 (README.md). Recommend base (= #152, safe) or v1 as a bet.
