# RESULTS: E1 (Q1 repeatq, Q2 markov, Q3 borda) vs missdecay. Verdict: all three FAIL
Code `e1.py`, logs `repro.log`, `select.log`, `confirm.log` (this folder). Pre-registration in `PREREG.md`. That
includes a disclosure: the emulation numbers were seen before PREREG was written, but the round-2 numbers were not.

## Yardstick reproduction
- Luka's 50.74 comes from `phase2/r3prep/score_round.py`. It is the share of clicked x_pred rows (x_pred joined to
  the label events on user_id + timestamp, label clicked = 1; 33,934 rows) where the offer equals the clicked item. The
  offers came from replaying solution.py with the round-3 config (commits f299eb6d / b572462c / 07c11c89 on
  luka/r3-build: "mode 2 42.87; + new_user 46.53; + ratio 50.66; + missdecay 50.74").
- I have no lane-A model files, so I rebuilt the config row by row:
  - warm rows: my missdecay;
  - users with no event: prev_round;
  - other known users: the submitted r2ad pick.
  This gives **50.89** (r2ad itself 42.40, an exact match). The +0.15 gap sits in the non-warm rows that I
  approximated.
- **Warm rows** (≥ 1 valid past click): 29,271 of the 33,934 clicked rows (86.26 %). On them, missdecay scores
  **LB 51.92, on-slate 99.80 %** (Luka: on-slate 99.8 %). That is 44.79 of the 50.7 total. By split: days 1–3 50.79
  (18,521 rows), days 4–5 53.88 (10,750 rows).
- Emulation anchor (most-clicked, tie → most recent, T=4): **on-slate 93.06, LB 53.69, exact**.

## dLB vs missdecay (round 2, warm-row scale; overall scale = × 0.8626). User-bootstrap SE, 1,000 reps
| rule (variant) | select d1-3 | confirm d4-5 | pooled | on-slate (pooled) | h2h pooled (n, W/L, mean d) | emu T=3 | emu T=4 |
|---|---|---|---|---|---|---|---|
| Q1v1 repeatq | -11.67 ± 0.62 | -14.29 ± 0.80 | -12.63 ± 0.61 | 85.5 % | 8525, 2049/3397, -15.8 | -5.29 ± 0.59 | -7.65 ± 0.71 |
| **Q1v2 repeatq s20 (selected)** | -10.49 ± 0.57 | -12.52 ± 0.78 | -11.24 ± 0.58 | 87.2 % | 7860, 1896/3181, -16.3 | -3.42 ± 0.54 | -6.04 ± 0.67 |
| Q1 control (q shuffled) | -14.71 ± 0.64 | -15.67 ± 0.80 | -15.06 ± 0.63 | 78.4 % | 7232, 1864/2761, -12.4 | -9.12 | -10.09 |
| Q2v1 markov (+successors) | -16.71 ± 0.60 | -20.62 ± 0.81 | -18.15 ± 0.61 | 66.9 % | 4934, 1216/1851, -12.9 | -5.66 | -6.96 |
| **Q2v2 markov past-only (selected)** | -10.47 ± 0.53 | -12.49 ± 0.73 | -11.21 ± 0.54 | 84.1 % | 6131, 1472/2420, -15.5 | -3.80 ± 0.51 | -5.74 ± 0.65 |
| Q2 control (T rows shuffled) | -48.32 | -51.18 | -49.37 | 4.7 % | 107, 10/51 | -47.40 | -48.29 |
| Q3v1 borda 4 ranks | -4.28 ± 0.45 | -5.94 ± 0.60 | -4.89 ± 0.42 | 97.2 % | 5967, 1381/2340, -16.1 | +0.98 ± 0.35 | +0.81 ± 0.46 |
| **Q3v2 borda 3 ranks, no q (selected)** | -2.33 ± 0.32 | -2.31 ± 0.43 | -2.32 ± 0.30 | 99.86 % | 3244, 710/1396, -21.1 | +1.63 ± 0.17 | +2.13 ± 0.24 |
| Q3 control (q shuffled) | -4.79 ± 0.47 | -4.86 ± 0.58 | -4.81 ± 0.46 | 94.7 % | 4914, 1232/1832, -12.2 | -0.05 | +0.54 |
| (reference) mostclicked | -4.88 ± 0.43 | -4.87 ± 0.60 | -4.88 ± 0.43 | 100 % | 6639, 1291/2730, -21.7 | +3.56 ± 0.28 | +4.20 ± 0.34 |

- Q2v1 non-past picks: 19.8 % of warm rows. They are on the slate only 0.48 % of the time and hit 0.03 %. Offering
  never-clicked successors is almost always a loss.
- Variants tried: 6 (2 per rule) + 3 controls. No discounted gain applies, because every gain is negative.
- Verdicts on the bar (dLB ≥ +0.3 pooled at ≥ 2 SE, positive on both splits):
  - **Q1 FAIL**: -9.7 overall-scale, about 20 SE below.
  - **Q2 FAIL**: -9.7.
  - **Q3 FAIL**: -2.0.
  - All are negative on both round-2 splits, and the head-to-head is negative even on rows where both picks are on the
    slate. That rules out an off-slate artefact.
- Controls: none of them is "within 1 SE of 0" vs missdecay. All are strongly negative, because the rules themselves
  lose. Measured against its own rule instead, q does carry item signal: Q1v1 beats Q1-shuffled by +2.4 (pooled).
  Even so, q × recency throws away most of what the click count c and the miss penalty of missdecay know.
- No PASS, so solution.py was not copied or edited.

## Note for the loop (emulation vs round 2 disagree)
In the emulation, missdecay's on-slate share is only 82 % (most-clicked: 93 %), and most-clicked beats missdecay by
+3.6 / +4.2. On the round-2 labels the order flips: most-clicked trails by -4.9, at 99.8 % on-slate. The emulation's
pooled round-1 slates favour picks close to most-clicked, because the round-1 offers, ours included, were
most-clicked-like. That is why Q3v2 (closer to most-clicked) looks positive in the emulation and negative on round 2.
For any warm rule judged against missdecay, the emulation is a biased secondary split. Weight round 2.
