# r2 yardstick executor: honest CF-slate value (CFV). PREREG.md written before confirm.py.
Estimator: pick on real slate -> 1[click==pick]; off slate -> e_i/(e_i+sum_S e_j), clogit (bestresp 20 feats) fit on round-1 pooled clicks < T (lag 0).
Calibration on our round-1 offers, held-out rows >= T: T=3 pred 22.1 vs real 22.1 (gap -0.0 +- 0.4), T=4 21.8 vs 21.0 (-0.8 +- 0.5);
 deciles within ~3 pts (78/76 top); past-click offers 27.3/27.0, 26.9/26.2. Caveat: "no rival showed it" not identifiable (merged slates);
 proxy never-clicked non-top-20 offers n=84/39: pred 5.2/3.9 vs real 1.2/0.0 (over-values obscure items; irrelevant here, picks are past clicks).
Paired (user-boot SE), T=3 | T=4:                dLB            h2h (n)                 dCFV
 (1) r3 - anchor        +0.76 (0.26) | +0.31 (0.26)   +7.1 (4.0, 706) | +2.4 (4.8, 296)   +0.29 (0.24) | -0.07 (0.25)  pooled +0.12 (0.17)
 (2) r3+tc0.7 - r3      +0.40 (0.12) | +0.68 (0.15)  -12.1 (7.8, 132) | -4.8 (11.4, 62)   -0.33 (0.11) | -0.33 (0.13)  pooled -0.33 (0.09)
 (3) trap - r3          +0.85 (0.16) | +0.74 (0.18)  -53.9 (10.8, 89) | -66.7 (10.3, 42)  -1.03 (0.16) | -1.24 (0.18)  sanity PASS
     random ctl - r3    +0.17 (0.11) | +0.15 (0.15)                                       -1.09 (0.13) | -1.15 (0.15)
Lag-1 sensitivity same signs: (1) +0.26/-0.07, (2) -0.23/-0.23, (3) -0.92/-1.11.
Verdicts: (1) can't tell (CFV +0.12 +- 0.17; LB gain mostly slate presence). (2) artefact, likely a real loss ~-0.3/round: do not ship tie_consensus.
