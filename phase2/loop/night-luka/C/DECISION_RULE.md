# Round-4 config decision at ~13:00-14:00 (area C, v3, night 15 Nov)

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

## 6. v3: tested 13:00 runbook (dry run on round 2 standing in for round 3; C/r3/dry/, timings in C/r3/dry/timing.txt)
Needs the warm_early_h code (c1597128 / tk_venue_r3b). base zip = the round-3 shipped zip with that code
(dry run used scratchpad/day0/base.zip). R3_REF = our round-3 offers (reproduced, or p_ref from a first quick run).
```
PY=.venv/Scripts/python.exe; C=C:/ta/night-luka/phase2/loop/night-luka/C
$PY $C/make_r4_cfg.py <R3_INPUT> <R3_REF.csv> cfg.json '<round-3 settings json>'          # 6 s, 18 configs incl. hyb36(_altA/B), hyb24, k6_alt*
$PY C:/ta/night-luka/phase2/r3prep/sweep.py <BASE_ZIP> <R3_INPUT> <R3_LABELS> out cfg.json --jobs 3   # 391 s at --jobs 1 (21 s/config); ~2.5 min at 3
$PY $C/score_round_v2.py <R3_INPUT> <R3_LABELS> out/p_ref.csv $(ls out/p_*.csv | grep -v p_ref.csv)   # 2-5 s, prints DECISION
```
- The DECISION line applies: pre-registered names (k6, miss_m0.2_d0.1, altA/B, hyb36 and their combos) at z > 2, others at z > 2.5;
  halves > 0; no day part negative; diff >= 0.1. It picks the pre-registered passer with the highest diff - 2 SE.
  `--exclude hyb` if the warm_early_h code cannot ship.
- Dry-run decision on round 2:
  `DECISION: SWITCH to p_hyb36_altA.csv  diff +0.62 (SE 0.11) [pre-registered rule A]`.
  With `--exclude hyb` it switches to p_k6_altA.csv, +0.62 (SE 0.24).
- **IMPORTANT for round 3:** if round 3 ran ref = r3 config WITH alt_hits, the 'ref' in r4_configs already contains alt_hits,
  and the hyb36 config inherits it. Check the cfg.json printout. The settings json passed to make_r4_cfg.py must be exactly what shipped.
  If round 3 shipped hyb36 itself (tk_venue_r3b), pass that json. ref is then the hybrid, and 'hyb36' duplicates ref (expect diff 0.00).
- Real-code replay of hyb36 on round 2 equals the CSV-built hybrid on all 75000 rows (row order differs, content identical).
- Cliff check: X = 30-60 h with m0.2 is a plateau (+0.46 to +0.54). Don't re-tune X or m on round 3 unless the gap is > 2.5 SE.
- If the round-3 settings already contain warm_early_h, make_r4_cfg.py prints a NOTE and adds 'no_early' (ref without the day-0 rule).
  Then the missdecay grid configs are "hybrid early + that m/d late". Tested with a hybrid ref json: C/r3/dry/cfg_hybref.json.
  A k6 in that set ignores warm_early (the early switch is missdecay-only), so k6 there means "no day-0 rule, k6 all round".
