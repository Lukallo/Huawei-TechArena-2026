# Round-4 config decision at ~13:00-14:00 (area C, draft v2, night 15 Nov)

Evidence: C/RESULTS.md (round-2 day/user splits, sign-flip null, round-1 sweep). All diffs are realised pts vs the
config we ran in round 3 ("ref"); official-scale is about 0.75x.

## 0. Why round-3 labels are worth more than round-2 labels were
- Round 1 cannot select anything. On round-1 input the warm rule changes 366 of 75000 rows, and all 18 warm/alt variants
  give exactly 0.00 diff (C/r1/sweep/RESULTS.txt). On round 2 it changes 12.7k-18.2k rows.
  The pre-round history has no repeats or misses to rank on. Rule drift r1 -> r2 is therefore not measurable.
- History deepens every round, so the warm-rule knobs act on more rows in round 3 and more again in round 4.
  Effects should grow, and the optimum can move.
- The key asset: **k6 and miss_m0.2_d0.1 were chosen on round 2, so on round-3 labels they are an out-of-sample test**.
  Use that. A fresh winner picked on round 3 alone is much weaker evidence (below).

## 1. Run (13:00, after labels)
1. `python r4_configs.py <R3_INPUT> <p_ref.csv> cfg.json '<round-3 settings json>'` then **add by hand**:
   `"k6_altA"`, `"k6_altB"` (k6 settings + the same alt_hits lists) and `"m0.2_d0.1_altA"`.
   Drop the dead cells (m0.05_*, m0_*, m0.3_d0.1, k12). Keep mode2_only_warm and no_new_user_rule as sanity checks
   (they must stay about -4: if not, something is broken).
2. `python sweep.py <miss_r3.zip> <R3_INPUT> <R3_LABELS> <OUT> cfg.json --jobs 3`
3. `python C:/ta/night-luka/phase2/loop/night-luka/C/score_round_v2.py <R3_INPUT> <R3_LABELS> <OUT>/p_ref.csv <OUT>/p_*.csv`.
   v2 prints z, the halves, the d01|d234 and d012|d34 splits and the per-day vector, and flags PASS under the rule below.

## 2. The rule
Keep the round-3 config unless one of these holds (check A first):

**A. Pre-registered candidates (k6, miss_m0.2_d0.1, alt_hits, and their combinations; plus the day-0 hybrid
   hyb36 = m0.2_d0.1 for rows < T0+36 h, else ref, with and without altA; see C/DAY0_RULE.md).**
Switch if, on round-3 labels:
- diff > **2.0 SE**,
- both md5 user halves > 0,
- all four day parts >= 0, i.e. none negative (d01, d234, d012, d34). A day-0-only rule is exactly 0 on the late parts.

If several pass, take the highest pooled (round-2 + round-3) diff.
Reason: this is a single pre-registered test, not a max over the family. The single-candidate false PASS is 1.5-2.7 % (sign-flip null).

**B. Anything else (a fresh round-3 winner).** Switch only if:
- diff > **2.5 SE** (family false PASS 4-6 % over 13-19 candidates, against 17-20 % at 2 SE),
- both halves > 0 and no day part negative,
- **and** the same knob was not negative on round 2 (C/r2/stability.txt full-round table).
- Prefer 3 SE (about 1 % false PASS) when the gain is < 0.3.

**Minimum gain.** No floor beyond 0.1 realised. A 0.3 floor would have blocked alt_hits (+0.15, SE 0.05, positive on every
split), which is the only knob that held on all splits of round 2. The z-test plus the split checks does the work.
On low-SE structural changes (alt_hits-like: few rows changed, SE <= 0.07) 2 SE is enough even under B.

**Never** switch on a candidate whose per-day vector is strongly positive on day 0 and negative on days 3-4 unless the pooled
diff passes. That shape (k4, m0.2_d0.2, m0.3_d0.1 on round 2) reversed in every day-split test. See the horizon note below.

## 3. How far to trust it (what round 2 says)
- **Across user halves**, knob rankings replicate: the select-vs-confirm correlation over the 14 near-ref configs is +0.56,
  and k6 wins both halves. With pure user noise, "take the argmax" gains +0.27 and is wrong only 11 % of the time.
- **Across days within a round** they do not: the correlation is -0.32 (d01 -> d234) and -0.14 (d012 -> d34).
  - The d01 winner m0.2_d0.2 went from +1.10 (0.28) to -0.67 (0.35).
  - The d012 winner m0.2_d0.1 went from +0.77 (0.26) to -0.32 (0.34).
  - The 2SE rule switched in 99 % of bootstraps and the switch lost 63-85 % of the time.
- Mechanism (horizon): aggressive recency or miss-penalty knobs win day 0 by +1.3 to +1.9 and decay monotonically to
  -0.2 to -1.4 by day 4. Round 4 has the same 5-day layout, so the full-round number is the right target.
  The day splits are a stress test for drift, which is why the rule asks all four parts to be > 0.
- Expected gain of a switch, honestly: about +0.1 to +0.5 realised (+0.1 to +0.35 official), with a real chance of 0.
  Not switching costs at most the same. **When in doubt, keep.**

## 4. Knobs worth sweeping at 13:00 (~10 configs, ~2 min at --jobs 3)
ref; k4, k6, k8; miss m0.1_d0.2, m0.2_d0.1, m0.2_d0.05; altA, altB (recomputed from round 3); k6_altA, k6_altB;
m0.2_d0.1_altA; plus the two sanity ablations. Not worth it (dead on round 2, no reason to move): m <= 0.05, m = 0, m0.3,
k12, tie_decay, nu_window_days.

## 5. v2 additions (area C round 2)
- **k6 + altA is additive on round 2**: +0.62 (0.24), against k6 +0.47 and altA +0.15. m0.2_d0.1 + altA gives +0.53 (0.25).
  This is the best config-only option (no code change).
- **The day-0 hybrid passed its user-split prereg test**: confirm +0.47 (0.14), z 3.3, beats the shuffled control.
  - With altA it gives +0.62 (SE 0.11, z 5.5) and no day is negative.
  - It needs a small code change (C/DAY0_RULE.md). Build it at 13:00 from the sweep CSVs with C/r2/make_hybrid.py.
- Order of preference if several pass on round 3:
  1. hyb36_altA, if a code change is acceptable before 14:00;
  2. otherwise k6_altA;
  3. otherwise altA alone;
  4. otherwise keep.
