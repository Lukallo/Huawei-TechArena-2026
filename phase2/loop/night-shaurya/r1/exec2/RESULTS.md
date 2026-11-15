# E2 RESULTS: Q4 (count lifetime) and Q5 (gap growth) vs missdecay. Verdict: both FAIL

Pre-registration: PREREG.md (rules, settings, selection, amendment, chosen settings appended before the confirm run).
Raw output: r2_select.txt, r2_confirm.txt (round-2, via r0/analyst/score_warm.py), out_select.txt, out_confirm.txt
(emulation + my own round-2 scorer, which matches score_warm on every select-split number). The confirm was run once.

## Checks
- Emulation anchor reproduced: most-clicked at T=4 has n 6,065, on-slate 93.06, LB 53.69. missdecay there:
  LB 49.48, dLB -4.20 +- 0.34 vs most-clicked, h2h +26.9 +- 10.9 (n 78). This is the "emulation ranks warm rules
  backwards" effect behind the amendment.
- Round-2 missdecay: d1-3 LB 50.79 (18,521 rows), d4-5 LB 53.88 (10,750 rows, on-slate 99.93 %).

## Per rule (dLB and h2h vs missdecay; user bootstrap 1,000; EV = h2h gain spread over all warm rows)
| rule / split | dLB +- SE | P(dLB>0) | on-slate (md) | differ | h2h n, new vs md, d +- SE | EV live +- SE |
|---|---|---|---|---|---|---|
| Q4 b=0.25, r2 d1-3 (select) | -1.35 +- 0.39 | 0.00 | 96.46 (99.72) | 15.8 % | 2260, 31.2 vs 30.9, +0.4 +- 2.9 | +0.04 +- 0.35 |
| Q4 b=0.25, **r2 d4-5 (confirm)** | **-1.44 +- 0.46** | 0.00 | 97.40 (99.93) | 15.9 % | 1420, 30.4 vs 34.0, **-3.7 +- 3.3** | -0.48 +- 0.44 |
| Q4 control (shuffled), r2 d4-5 | -2.20 +- 0.48 | | 94.86 | 17.5 % | 1332, -0.5 +- 3.3 | -0.07 +- 0.41 |
| Q4 b=0.25, emu T=3 | +0.09 +- 0.11 | 0.80 | | 4.6 % | 37, +0.0 +- 14.4 | |
| Q4 b=0.25, emu T=4 (secondary) | +0.18 +- 0.11 | 0.95 | 82.28 (81.95) | 4.5 % | 5, +40 +- 37 | +0.03 +- 0.02 |
| Q4 control, emu T=4 | -0.08 +- 0.19 | | | | | |
| Q5 a=0.3, r2 d1-3 (select) | +0.22 +- 0.18 | 0.88 | 99.41 (99.72) | 3.3 % | 552, 39.1 vs 27.2, +12.0 +- 5.5 | +0.36 +- 0.17 |
| Q5 a=0.3, **r2 d4-5 (confirm)** | **-0.20 +- 0.23** | 0.19 | 99.60 (99.93) | 3.1 % | 298, 32.6 vs 36.6, **-4.0 +- 8.1** | **-0.11 +- 0.22** (P>0 0.30) |
| Q5 control (shuffled), r2 d4-5 | -0.16 +- 0.16 | | 99.70 | 1.9 % | 179, -2.8 +- 9.5 | -0.05 +- 0.16 |
| Q5 a=0.3, emu T=3 | -0.57 +- 0.16 | 0.00 | | 2.9 % | 160, +3.1 +- 8.1 | +0.04 +- 0.11 |
| Q5 a=0.3, emu T=4 (secondary) | -0.58 +- 0.20 | 0.00 | 80.51 (81.95) | 3.5 % | 125, +8.8 +- 6.7 | +0.18 +- 0.14 |
| Q5 control, emu T=4 | -0.18 +- 0.13 | | | | | |

Pooled round-2 (rows-weighted): Q4 about -1.38; Q5 about +0.07 (select +0.22, confirm -0.20).

## Variants and discount
- Q4: 3 settings (b 0.25 / 0.5 / 1.0); all negative on r2 d1-3 (-1.35, -1.77, -2.62). Q5: 3 here plus L1's 4
  gap-growth probes = 7. With ~90 % discounting, Q5's select gain +0.22 becomes about +0.20, and the confirm is -0.20.

## Verdict
- **Q4 FAIL.** It loses LB on both round-2 splits (about -1.4 at 3 SE), and its h2h is flat-to-negative, so this is
  not just the off-slate tax. The small emulation gain (+0.18 +- 0.11) is in the split the amendment discounts, on 5
  h2h rows. The population re-click hazard is an item-quality signal, the same family as L1's dead H2.
- **Q5 FAIL (also not a BET).** The select-split h2h of +12 did not replicate: on r2 d4-5 it is -4.0 +- 8.1 and live EV
  is -0.11 +- 0.22 (P > 0 = 0.30, worst case q2.5 -0.55). The shuffled control is indistinguishable from the real
  signal (-0.16 vs -0.20 dLB). The days 1-3 h2h was selection noise on ~550 rows.
- Step 3 (solution.py option) was not done: neither rule met PASS or BET with P >= 0.9.
