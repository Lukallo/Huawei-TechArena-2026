# DEAD (seeded 01:41 UTC from coord/CLAIMS.md DEAD lines; other loops' lists below). Don't re-propose unless you have a new angle, and say what it is.

## From coord/CLAIMS.md (DEAD verdicts, newest last)
- New-item scorer "audience view": 
- Taste A/B: all-click taste (I1), aligned seed-averaged SVD (I4), whole-history repeat (I5): 
- #73 cold-start users: 
- #70 Rocchio skip-aware taste: 
- #71 exposure test: 
- #90 re-offer own past click: 
- #100 capped appeal blend: 
- #95 L1 stage 1 choice model: 
- #75 vMF posterior + probability-weighted skips: 
- Lane A LightGBM settings check on top of #120: 
- Mentor hint test: time-of-day tie-break for the re-offer pick (#123): 
- Discovery run 10 (Fable heuristic sweep on top of mode 2 + tie_decay): 
- Discovery run: 'which past click' ranker (train r1 -> blind test r2) + blind structural model: 

## Other loops' dead lists and idea logs (read them; they are current tonight)
- `git show origin/adarsh/night-loop:phase2/loop/night-adarsh/DEAD.md`
- `git show origin/adarsh/night-loop:phase2/loop/night-adarsh/RESULTS.md`
- `git show origin/adarsh/night-loop:phase2/loop/night-adarsh/r2/zoro/repo/toolkit/gpu_smoke/RESULTS.md`
- `git show origin/anish/night-loop:phase2/loop/night-anish/DEAD.md`
- `git show origin/anish/night-loop:phase2/loop/night-anish/RESULTS.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/DEAD.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/RESULTS.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/r0/review151/base/toolkit/gpu_smoke/RESULTS.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/r0/review151/pr/toolkit/gpu_smoke/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/A/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/B/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/C/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/D/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/DEAD.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/E/RESULTS.md`
- `git show origin/luka/r3:phase2/r2disc/bestresp/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/ceiling/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/hitrot/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/model2/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/nohist/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/papers/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/pick/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/ratio/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/research2/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/rivals/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/rollout/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/switch/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/upgrade/IDEAS.md`

## This loop (night-shaurya)
- r0 L1 "due now" / overdue score (time since last click ÷ the user's usual gap; Kapoor et al. 2015): dLB −0.11 ± 0.10 to −2.65 ± 0.36 vs missdecay (round-2 days 1–3), head-to-head below in every setting. Clock adds nothing once the exposure count is fixed (agrees with research2).
- r0 L1 item re-click curve (share of OTHER users who re-click the item): −1.57 ± 0.41 to −3.51 ± 0.50, head-to-head 30.4 vs 31.5 at best. Also weakens Q1's item term.
- r0 L1 "still offered by rivals" (share of the user's last-round events showing the item): −1.68 ± 0.26 to −5.83 ± 0.46, head-to-head ~20 vs 40. The most-shown items are the ones the user keeps ignoring.
- r0 E1 Q1 quality × recency repeat consumption (Benson/Anderson; q Beta-smoothed, f(k) estimated): dLB −11.24 ± 0.58 vs missdecay on round 2 (select −10.49, confirm −12.52), head-to-head 1896/3181. Real q beats shuffled q by +2.4 (item quality has a little signal) but recency × q loses badly to missdecay's counts.
- r0 E1 Q2 first-order Markov next item: −11.21 ± 0.54; never-clicked successors (19.8 % of picks) are on the slate 0.48 % of the time. Dead for warm rows.
- r0 E1 Q3 Borda aggregation (c, missdecay score, recency): −2.32 ± 0.30, head-to-head 710/1396.
- Method (r0 analyst + E1): the emulation (T=3/T=4) ranks warm rules BACKWARDS vs round 2 (missdecay −4.2 there, +4.88 ± 0.44 on round 2): round-1 slates rarely hold picks the field doesn't share. Decide warm rules on round 2.
- r1 B1 row position / first session within the round (first rows → most recent past click): dLB −1.63 ± 0.12 (k≤1) to −3.99 ± 0.24 (k≤3), head-to-head −17 to −23. missdecay's top pick hits 49–52 % at any row position.
- r1 B1 rotation of the user's own top-two past clicks across their 15 rows: best −1.14 ± 0.24 (head-to-head −1.4 ± 2.4); others −1.59 to −3.44. With no in-round feedback the best item on every row maximises the expected score.
- r1 B1 "this round's favourite" via time-decayed click counts (half-life 2/4/8/16 d): −1.67/−0.84/−0.25/−0.09, head-to-head ≤ 0.
- Descriptive (r1 B1, uses labels, not a rule): a user's winner repeats on their next clicked row 59.1 % vs missdecay's pick 50.6 %. That headroom (+10.7 for a once-per-user best-of-top-two) is in-round information we never see; it matches the in-round-state finding of the other loops.
- r1 E2 Q4 boredom / re-click hazard by count ((r_i(c)/g(c))^b, b = 0.25): round-2 confirm (days 4–5) dLB −1.44 ± 0.46, head-to-head −3.7 ± 3.3; select −1.35 ± 0.39.
- r1 E2 Q5 gap growth (a = 0.3): confirm −0.20 ± 0.23, head-to-head −4.0 ± 8.1, P(gain > 0) = 0.30; the shuffled control matched it (−0.16 ± 0.16). L1's select head-to-head +12 was selection noise. Not a bet.
- r1 L2 inertia vs variety-seeking (per-user re-click propensity): −0.11 to −2.12; loyalty-entropy gate: −7.3 to −21.3; "miss only when another favourite won": −2.5 to −3.8.
- r2 E3 Q6 global missdecay warm_m 0.15 (all rows): pre-registered confirm (round-2 days 4–5) +0.10 ± 0.29, FAIL. Its select gain was #152's day-0 effect (0–36 h +0.93 ± 0.24; after +0.28 ± 0.25). vs #152's rule −0.04 ± 0.19: nothing beyond #152.
- r2 Fable per-user choice model (one utility per item, no-click option, ridge prior, fitted on the user's own slates): +0.67 ± 0.33 at best, but the sign flips with the prior mean (−0.27, −0.47). Noise.
- r2 Fable weak warm rows → last round's most-clicked item: −0.11 ± 0.06 (threshold 1.0) to −5.67 ± 0.33 (1.3).
- r2 E4 Q7 calibrated table (Fable): confirm (days 4–5) −1.43 ± 0.52, pooled +0.04 ± 0.36; realised 50.77. All gain in the first 36 h (+2.19 ± 0.42; after −1.10 ± 0.45): the round-clock confound again; vs #152's rule −0.51 ± 0.33. Lesson: on round 2, select on days 1–3 / confirm on 4–5 is confounded with the round clock; use user halves.
