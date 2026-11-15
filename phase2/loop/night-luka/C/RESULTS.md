# Area C results (rule drift between rounds; what to re-tune at 14:00)

## Round 1 (night 15 Nov)
Files: C/hitlib.py (loader, same join as score_round.py), C/r2/stability.py -> C/r2/stability.txt (round 2, 20 configs:
r4dry p_* + sweep_r2 extras; reused, nothing re-run). Diffs are realised pts vs the r3 config (ref = missdecay m0.1 d0.1), SE = user-cluster.

### Q1 selection stability on round 2
Day split (select -> confirm), winner of the select part:
| split | select winner | select diff (SE) | confirm diff (SE) | confirm rank | rule (2SE+halves) would |
|---|---|---|---|---|---|
| d01 -> d234 | miss_m0.2_d0.2 | +1.10 (0.28) | **-0.67 (0.35)** | 13/19 | switch to it -> loses |
| d012 -> d34 | miss_m0.2_d0.1 | +0.77 (0.26) | **-0.32 (0.34)** | 10/19 | switch to it -> loses |
| d234 -> d01 | k6 | +0.12 (0.30) | +0.90 (0.26) | 4/19 | switch to altA -> +0.20 (0.07) |
| d34 -> d012 | m0.1_d0.2 | +0.11 (0.20) | +0.28 (0.16) | 6/19 | switch to altA -> +0.20 (0.07) |
| md5 half h0 -> h1 | k6 | +0.29 (0.34) | +0.66 (0.34) | 1/19 | keep ref |
| h1 -> h0 | k6 | +0.66 (0.34) | +0.29 (0.34) | 1/19 | keep ref |
- Across the 14 near-ref configs (|diff|<1), select-vs-confirm correlation of diffs: **day splits -0.32 / -0.14, user halves +0.56**.
  Including the big ablations (mode2_only, no_new_user, m0) it is 0.79-0.95: ablations transfer, fine-tuning does not.
- Early days favour heavier miss penalty / faster decay (m0.2, d0.2, k4); later days punish them (m0.3_d0.1: +0.78 -> -1.51).
  This is a horizon effect (rows further from the feedback cutoff), not noise: the optimal warm knob depends on days-since-cutoff.
  Round 4 has the same 5-day horizon structure, so a full-round fit is the right target, but the knob is fragile to the day mix.
- User bootstrap of the day-split decision (B=400): rule 2SE+halves switches in ~99-100 % of resamples (altA or a missdecay
  variant always clears 2SE on the select days), and the switch then loses on the confirm days in 63-85 % (mean -0.19 .. -0.43).
  Adding "both early/late sub-splits of the select data positive" cuts the loss to -0.05 .. -0.31, still negative.
- Only altA/altB (+0.15, SE 0.05; d01 +0.20 / d234 +0.12; d012 +0.20 / d34 +0.07) is positive everywhere.

### Q1c noise-only analogue (random 50/50 user split, all days, B=1000; C/r2/userhalf_boot.txt)
| rule (select on A, confirm on B) | switch | P(conf<0 given switch) | E[gain] pts |
|---|---|---|---|
| argmax (no rule) | 100 % | 11 % | **+0.27** |
| 2SE + halves | 71 % | 14 % | +0.07 |
| 2.5SE + halves | 28-32 % | 14-18 % | +0.02 |
| 3SE + halves | 4-5 % | 27-34 % | 0.00 |
| 2SE + halves + gain >= 0.3 | 25 % | 40 % | +0.01 |
- With pure user noise and no drift, the round-2 knobs (k6, m0.2) are real and "just take the argmax" wins. With drift
  across days (Q1a/b) the same argmax loses 0.2-0.4. **Which regime round 3 -> 4 is in depends on drift, not on noise.**

### Horizon view (per-day diff vs ref, round 2, days 0..4)
k6 +1.26 +0.46 +0.34 +0.16 -0.17 | m0.2_d0.1 +1.70 +0.29 +0.03 -0.24 -0.40 | m0.3_d0.1 +1.78 -0.47 -1.44 -1.67 -1.43 |
k4 +1.87 +0.13 -0.17 -0.49 -0.85 | altA +0.13 +0.28 +0.20 +0.15 +0.00. All the "aggressive recency/miss" knobs win day 0 and
decline monotonically with days since cutoff. The full-round winner is set by the day-0 share (day 0 = 25 % of clicked rows).

### Q2 null calibration (sign-flip per user of all candidates' diffs, full round 2, B=2000)
| rule | family false PASS, 13 r4 cands | 19 wide cands | single cand |
|---|---|---|---|
| 2SE + both halves (current) | **17.0 %** | **20.4 %** | 1.5-2.7 % |
| 2.5SE + halves | 4.5 % | 6.1 % | 0.1-0.6 % |
| 3SE + halves | 0.8 % | 1.3 % | <= 0.1 % |
| + both day splits positive | no change (binds only when diff is already > 2SE) | | |
- The current rule falsely passes about 1 in 5 times over the full candidate set. 2.5 SE gives ~5 %, 3 SE ~1 %.
- Real round 2 under every SE threshold up to 3: only altA/altB pass. A minimum-gain floor of 0.2-0.3 would block altA too.
- Caveat: the sign-flip null is exchangeable noise. The random tie-break null (real tie structure) is still queued.

### Q3 round 1 -> round 2 (C/r1/sweep/RESULTS.txt, C/r1/depth.txt)
- Same 20 configs on round-1 input, scored on round-1 labels: ref 35.72 realised.
  - All 18 warm/alt variants: diff **exactly 0.00**.
  - mode2_only_warm and m0: -0.02 (0.05). no_new_user_rule: -4.81 (0.29).
- The cause is not few users: 3771/5000 x_pred users have >= 2 distinct clicked items. The pre-round history has no repeats or
  misses for the ranking to act on. The warm rule changes 366 rows on round 1 against 12.7k (missdecay), 16.7k (k6) and
  18.2k (m0.2_d0.1) on round 2.
- Implication: no knob could be chosen on round 1, and the only cross-round transfer we will ever have is round 2 -> round 3,
  tested tomorrow at 13:00. **k6 / m0.2_d0.1 / alt_hits are pre-registered from round 2**, so their round-3 result is
  out-of-sample confirmation. History deepens again in round 4, so the effect sizes should grow.
- transfer.py (C/r1/) is left unrun: with all r1 diffs at 0 it is degenerate.

### Deliverables
- C/DECISION_RULE.md (v1).
- C/score_round_v2.py, tested on round 2: C/r2/score_v2_test.txt. Only altA PASSes; k6 z 2.0, m0.2_d0.1 fails on d234/d34.

## Round 2 (15 Nov 00:00-)
### (1) Day-0-only aggressive warm rule. PREREG C/r2/PREREG.md, written before scoring; C/r2/day0.txt; summary and patch in C/DAY0_RULE.md
- Family: 18 hybrids (6 configs x X in {12, 24, 36} h). Each uses config C before T0 + X and ref after.
- **PRIMARY (select md5 half 0 -> confirm half 1): PASS.**
  - Selected m0.2_d0.1 at X = 36 h: select +0.47 (0.14), confirm **+0.47 (0.14), z 3.3**. Confirm sub-halves +0.51 / +0.42.
  - Shuffled control (500 permutations): mean +0.20, 97.5 % quantile +0.37, so the hybrid beats it.
- Reverse direction (report only): selected m0.2_d0.2 at X = 36 h, confirm +0.43 (0.15), z 2.9, PASS. Shuffled control mean -0.01, 97.5 % quantile +0.18.
- Full round 2: hybrid m0.2_d0.1 X36 +0.47 (0.10), against the same config all round +0.38 (0.25).
  All 18 hybrids are between +0.21 and +0.50, each with z >= 3.4.
- Mechanism: the round clock, not the user's gap or the slates.
  - At the same 1-2 days since the user's last event: day 0 +13 to +15 per changed row, later +1 to +5.
  - Slate size and on-slate share are flat across days.
  - Click rate falls 0.56 -> 0.40 over the 5 days.
  - Gain per changed row decays smoothly from +25 (0-6 h) to -2 to -4 (day 4).
  - This fits an in-round state or lock-in that resets each round. Caveat: the idea itself came from round-2 per-day data,
    so round 3 is the real test (pre-registered under rule A).
### (2) Additivity check (C/r2/addsweep/RESULTS.txt, C/r2/hyb/score_v2.txt)
- k6 + altA: +0.62 (0.24), against +0.47 + 0.15, so exactly additive. m0.2_d0.1 + altA: +0.53 (0.25), also additive.
- Hybrid X36 + altA (built from CSVs): **+0.62 (0.11), z 5.5**, per day [+1.83 +0.48 +0.20 +0.15 0]. PASSes v2.
### (3) Q2b realistic null (C/r2/null_mix.txt)
- Two independent per-user coin mixtures of (ref, C_j), expected diff 0, B = 1000.
- False PASS: 2SE+halves 25.2 % family (13 candidates) and 2.1 % single; 2.5SE 6.7 % / 0.7 %; 3SE 1.5 % / 0.2 %.
- This confirms the sign-flip calibration (17-20 / 4.5-6 / 0.8-1.3 %). The day-parts check adds nothing under the null.
### Changes
- score_round_v2.py: day parts must be >= 0 (not > 0), so day-0-only rules can pass.
- DECISION_RULE.md is now v2: adds the hybrid to the pre-registered rule-A list and an order of preference.
- New tool: C/r2/make_hybrid.py.

## Round 3 (15 Nov)
### (1) Cliff check (C/r3/cliff.py -> C/r3/cliff.txt)
- p_miss_m0.15_d0.1 was generated with day0/base.zip. That code's ref output is byte-identical to r4dry/p_ref.csv.
- Hybrid diff vs ref, pts (SE), for X = 6/12/18/24/30/36/42/48/60/72 h and the same config all round:

  | config | all rows | confirm half 1 |
  |---|---|---|
  | m0.15 | +0.09, +0.13, +0.18, +0.23, +0.28, +0.28, +0.31, +0.33, +0.38, +0.40; all round +0.44 (0.19) | +0.07 ... +0.28 at X36 ... +0.54 all round |
  | **m0.2** | +0.17, +0.25, +0.36, +0.43, +0.47, **+0.47 (0.10)**, +0.46, +0.49, +0.54, +0.49; all round +0.38 (0.25) | X24-48: +0.43, +0.47, +0.47, +0.50, +0.53 (SE 0.11-0.17) |
  | m0.3 | +0.19, +0.26, +0.38, +0.45, +0.47, +0.44, +0.37, +0.35, +0.26, +0.08; all round -0.47 | peaks at X30 +0.54 (0.17), X36 +0.52 |
  | m0.2_d0.2 | X24-60 between +0.47 and +0.52 | X30 +0.59 |

- **X = 36 h with m0.2 sits on a plateau.**
  - Every X from 30 to 60 h gives +0.46 to +0.54. m0.2's per-window gain is about 0 at 30-42 h (+0.06, -0.18), so moving X inside 30-48 changes almost nothing.
  - The risk direction is X < 24 (gain falls to +0.25 at 12 h) and a heavier m (m0.3 decays beyond 30 h). m0.2 is the robust middle: m0.15 is too weak early, m0.3 too costly late.
### (2) ratio rule and alt_hits by time (report only)
- k6-early hybrid: +0.22 (X12), +0.32 (X24), +0.33 (X36), +0.41 (X48), +0.47 (all round).
  k6 has a day-0 boost (+2.3 per row at 0-6 h) but no late penalty (days 2-4 +0.34, +0.16, -0.17), so restricting it to day 0 gains nothing.
  The warm_early code is missdecay-only, and that is fine.
- altA by window: 0-12 h +0.33 (0.14), 12-24 h -0.10, 24-36 h +0.39, 36-48 h +0.15, 48-72 h +0.20, 72+ h +0.07.
  No day-0 structure: keep it all round.
### (3) Timed 13:00 dry run on round 2 (C/r3/dry/; procedure in DECISION_RULE.md section 6)
- Step 1, make_r4_cfg.py (r4_configs plus additions): 6 s, 18 configs.
- Step 2, sweep.py with day0/base.zip: 391 s at --jobs 1 (about 21 s per config, all 18 ok). About 2.5 min at --jobs 3.
- Step 3, score_round_v2.py: 2-5 s.
- Printed decision: `DECISION: SWITCH to p_hyb36_altA.csv diff +0.62 (SE 0.11) [pre-registered rule A]`. With `--exclude hyb`: p_k6_altA, +0.62 (0.24).
- Real-code hyb36 equals the CSV-built hybrid on all 75000 rows.
- score_round_v2.py changes: DECISION line, --prereg / --z-prereg / --exclude options, pick by highest diff - 2 SE (a highest-diff pick chose k6_altA on a tie).
