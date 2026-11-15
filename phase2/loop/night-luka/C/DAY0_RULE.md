# Day-0 warm rule ("early_warm"): result, exact rule, pseudo-patch (area C round 2; solution.py NOT edited)

## Result (round 2; PREREG: C/r2/PREREG.md, run: C/r2/day0.py -> C/r2/day0.txt, scored: C/r2/hyb/score_v2.txt)
- Family: 6 aggressive configs x X in {12, 24, 36} h = 18 hybrids.
  Each hybrid uses config C's pick for rows with t < T0 + X h and the round-3 ref pick otherwise.
- PRIMARY test (select on md5 half 0, confirm on half 1): **PASS**.
  - Selected miss_m0.2_d0.1 at X = 36 h: select +0.47 (0.14), **confirm +0.47 (0.14), z 3.3**.
  - Confirm sub-halves +0.51 / +0.42.
  - Shuffled control (same number of rows switched at random times): mean +0.20, 97.5 % quantile +0.37, so the hybrid beats it.
  - C switched on only for the last 36 h instead: +0.07.
- Reverse direction (report only): select m0.2_d0.2 at X = 36 h +0.57 (0.16), confirm +0.43 (0.15), z 2.9, PASS.
  Shuffled control mean -0.01, 97.5 % quantile +0.18. The same config used all round is -0.05.
- Full round 2:
  - hybrid m0.2_d0.1 X36: **+0.47 (SE 0.10)**, halves +0.47 / +0.47, per day [+1.70 +0.21 0 0 0].
  - The same config all round: +0.38 (0.25), with late days negative.
  - All 18 hybrids are between +0.21 and +0.50, and every one has z >= 3.4.
- Additivity with alt_hits holds:
  - hybrid X36 + altA: **+0.62 (SE 0.11, z 5.5)**, halves +0.59 / +0.66, per day [+1.83 +0.48 +0.20 +0.15 0].
  - k6 + altA all round: +0.62 (0.24). k6 +0.47 and altA +0.15 add exactly (C/r2/addsweep/RESULTS.txt).
  - The hybrid gets the same gain at less than half the SE, and never goes negative by day.
- Caveat: the idea came from looking at round-2 per-day diffs on all users. The user split guards against noise, not against a
  round-2-specific day pattern. Round 3 labels at 13:00 are the real out-of-sample test, so the hybrid is **pre-registered for rule A**.

## Mechanism (C/r2/day0.txt, mechanism section)
- **It is the round clock, not the user's own gap.**
  - Hold the time since the user's last event fixed at 1-2 days: changed rows gain +13 to +15 pts on day 0 against +1 to +5 on later days.
  - Users with a pre-cutoff gap < 1 day: +15 to +19 on day 0, against +1 to -2 on days 2-4.
- **Not the slates.**
  - Day-0 slate size is 3.19, against 3.21-3.40 on later days.
  - On the changed rows, C's pick is on the slate 93-95 % of the time and ref's 100 %, the same on every day.
- **The round-level user state changes.**
  - Click rate by day: 0.56, 0.46, 0.43, 0.42, 0.40.
  - Gain per changed row decays smoothly: k6 +25 (0-6 h), +14, +9, +5, +4, +2, -2 (day 4).
  - m0.2_d0.1: +26, +17, +16, then +3, 0, -3, -4.
  - On day 0, before any in-round clicks have locked the user in, the higher-count item (C) beats the most-recent pick
    (ref == user's last pre-cutoff click on 60-70 % of changed rows).
  - Later in the round, the in-round lock-in (70.7 % of clicked rows repeat an in-round click) favours ref's recency.
  - This fits an in-round state (fatigue or lock-in) that resets at each round start. If so, it should recur in round 4.

## Exact rule (if it passes on round 3)
For warm rows (the user has valid past clicks) with `t < T0 + 36 h` (T0 = min x_pred timestamp), rank with missdecay m = 0.2, d = 0.1.
Otherwise use the round-3 ranking (missdecay m = 0.1, d = 0.1). alt_hits and new_user_item are unchanged.
Settings: `{"warm_early_h": 36, "warm_early_m": 0.2, "warm_early_d": 0.1}` (default warm_early_h 0 = off, so old configs are byte-identical).

## Pseudo-patch to `_r3_rules` (venue/solution/solution.py, around lines 948-1000). For the code owner; NOT applied
```
             m_, d_ = float(self.s.get("warm_m", 0.1)), float(self.s.get("warm_d", 0.1))
+            eh = float(self.s.get("warm_early_h", 0.0) or 0.0)                 # day-0 rule (area C, round-2 labels)
+            em, ed = float(self.s.get("warm_early_m", m_)), float(self.s.get("warm_early_d", d_))
+            t_early = (min(self.x["t"].tolist()) + eh * 3600.0) if eh > 0 else None
 ...
                     for tt, r in R:
+                        mm, dd = (em, ed) if (t_early is not None and tt < t_early) else (m_, d_)
                         while j < len(E) and E[j][0] < tt:
 ...
-                                num = c - m_ * (s_ - c)
-                                sc = ((num / (1.0 + d_ * since.get(ci, 0))) if num > 0 else num, lastc[ci])
+                                num = c - mm * (s_ - c)
+                                sc = ((num / (1.0 + dd * since.get(ci, 0))) if num > 0 else num, lastc[ci])
 ...  (warm_guard branch: same m_/d_ -> mm/dd replacement)
-                                    n0 = c0 - m_ * (s0 - c0)
-                                    sm = (n0 / (1.0 + d_ * since.get(cm, 0))) if n0 > 0 else n0
+                                    n0 = c0 - mm * (s0 - c0)
+                                    sm = (n0 / (1.0 + dd * since.get(cm, 0))) if n0 > 0 else n0
```
- Use the row-time min, not the feedback max: both are within 8 s in rounds 1 and 2.
- The 'ratio' variant (k6 early) would need the same switch on (a, b). Not proposed: the selected winner is missdecay.
- Test before shipping:
  - Replay on round 2 with `warm_early_h=36`. It must reproduce `C/r2/hyb/p_hyb_m02d01_X36.csv` exactly. The hybrid is
    rows < T0 + 36 h from p_miss_m0.2_d0.1 and the rest from p_ref. The rule depends only on events before each row's time,
    so the replay should be byte-identical.
  - With `warm_early_h=0`, output must be byte-identical to the round-3 ref.

## How to test it at 13:00 without code (round-3 labels)
```
python C:/ta/night-luka/phase2/loop/night-luka/C/r2/make_hybrid.py <R3_INPUT> <OUT>/p_miss_m0.2_d0.1.csv <OUT>/p_ref.csv 36 <OUT>/p_hyb36.csv
python C:/ta/night-luka/phase2/loop/night-luka/C/r2/make_hybrid.py <R3_INPUT> <OUT>/p_m0.2_d0.1_altA.csv <OUT>/p_altA.csv 36 <OUT>/p_hyb36_altA.csv
python C:/ta/night-luka/phase2/loop/night-luka/C/score_round_v2.py <R3_INPUT> <R3_LABELS> <OUT>/p_ref.csv <OUT>/p_hyb36.csv <OUT>/p_hyb36_altA.csv ...
```
- Under rule A (pre-registered): PASS = diff > 2 SE, halves > 0, day parts >= 0.
- If it passes, shipping in round 4 needs the patch above (a code change on luka/r3-build). That is the owners' call.
  The fallback without a code change is k6 + altA (round-2 +0.62, SE 0.24; also pre-registered).
