# Zoro r5 — Q2 result: KEEP warm_m 0.1 (no config change, no patch)
Prereg: PREREG.md (written first). Runs: z1.py -> z1.out (10 variants, warm_early_h 36 ON everywhere = the result), z2.py -> z2.out
(e36 OFF for 3 variants; z2's sanity line says "p_e36" but compares to p_r3: 100 % match). Tables: C:/ta/scratch/zoro/z{1,2}_tables.pkl.
Sanity: my missdecay re-implementation = p_e36 on 100 % of 61,610 warm rows (and = p_r3 with early off). z2 reproduces Strange's pseudo-round
m 0.05 numbers (+0.23 / +0.48 vs his +0.24 / +0.51).

## Official dScore vs shipped (#151 + warm_early_h 36, m 0.1), SE, halves (SE), realised, rows changed
| variant | A real r2 start (75k) | halves | real | rows | B1 cut d2 | B2 cut d3 | C stale |
|---|---|---|---|---|---|---|---|
| m 0.05 | -0.47 (0.08) | -0.30 / -0.65 | -0.65 | 2,495 | +0.04 (0.03) | +0.14 (0.03) | -0.16 (0.03) |
| m 0.075 | -0.13 (0.05) | -0.10 / -0.15 | -0.18 | 1,074 | +0.03 (0.02) | +0.05 (0.02) | -0.03 (0.02) |
| m 0.15 | -0.06 (0.09) | -0.08 / -0.03 | +0.16 | 1,982 | -0.13 (0.03) | -0.20 (0.04) | -0.04 (0.04) |
| older 0.05 / recent 0.1 | +0.01 (0.01) | +0.02 / 0.00 | +0.01 | 9 | -0.01 (0.03) | -0.01 (0.03) | 0.00 |
| older 0.1 / recent 0.2 | -0.31 (0.12) | -0.42 / -0.21 | -0.08 | 3,909 | -0.25 (0.04) | -0.37 (0.05) | -0.12 (0.05) |
| older 0.1 / recent 0.05 | -0.48 (0.08) | -0.30 / -0.65 | -0.65 | 2,505 | +0.04 (0.03) | +0.11 (0.03) | -0.16 (0.03) |
| older 0.2 / recent 0.1 | 0.00 | 0 / 0 | 0 | 0 | -0.11 (0.04) | -0.09 (0.03) | 0.00 |
| age half-life 3 d, m 0.1 | -0.69 (0.09) | -0.62 / -0.75 | -0.89 | 3,564 | 0.00 (0.04) | +0.08 (0.04) | -0.25 (0.05) |
| age half-life 7 d, m 0.1 | -0.41 (0.08) | -0.31 / -0.52 | -0.54 | 2,335 | +0.02 (0.03) | +0.07 (0.03) | -0.18 (0.04) |
| age half-life 3 d, m 0.2 | -0.43 (0.07) | -0.36 / -0.49 | -0.51 | 2,319 | -0.05 (0.03) | -0.01 (0.04) | -0.20 (0.04) |
Variants counted: 10 (z1) + 3 e36-off (z2). None clears the bar (> 2.5 SE on both A halves); the best in A is "older 0.05" at +0.01 (9 rows).

## e36 OFF (z2; vs #151 m 0.1 without e36)
m 0.05: A -0.69 (0.10), B1 +0.23 (0.11), B2 +0.48 (0.11), C -0.69 (0.13). older 0.1 / recent 0.05: A -0.70 (0.10), B1 +0.30 (0.08), B2 +0.45 (0.09),
C -0.69. Age H7: A -0.52, B1 +0.04, B2 +0.10, C -0.71.

## Reading
- Era is the mechanism, age is not. In A almost every miss is a round-1 miss (older-era m changes 0-9 rows). The pseudo-round gain of a low m comes
  only from same-round misses (recent 0.05: +0.30 / +0.45 on 360-380 rows). In A, discounting the previous round's misses loses -0.48 to -0.70.
  Round 3's "recent" misses are round-2 misses = a PREVIOUS round seen from round-3 rows, which is the A situation. So keep a full penalty: m 0.1.
- Age decay loses in A (-0.41 to -0.69) and C, and is about 0 in B: dead.
- Risk band, round 3, keeping 0.1 with e36 on: 0 if round 3 looks like A; at most about -0.14 a round if it looks like the pseudo-rounds
  (with e36 off up to -0.5). Switching to 0.05 instead would cost -0.47 (0.08) if it looks like A.
- Flag, outside Q2: warm_early_h 36 flips sign on the pseudo frames. e36 off vs on: B1 +1.33 (0.14), B2 +1.55 (0.14), C +0.41 (0.13); A -0.14 (0.05)
  (= e36 gains +0.14). Same history, A rows days 0-1.5 like m 0.2 while C rows days 3-4.5 don't, so the m 0.2 gain seems tied to rows just after a
  REAL start (round 3 has one), but there is a -1.3 to -1.5 tail if round 3 behaves like a pseudo-round. Not a reason by itself to drop e36.
## Config: none to change. Keys stay {"warm_rule": "missdecay", "warm_m": 0.1, "warm_d": 0.1} (+ warm_early_h 36 if shipped). No era-split key
exists in the code, and none is needed: no PATCH.diff.
