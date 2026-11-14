# Issue #105: index-weighted cold fallback. Results (14 Nov, round-1 input, per PREREG.md)

Script: `phase2/cold_idx/run_cold_idx.py DATA_DIR OUT_DIR` (18 s, B = 400 two-way user x item Poisson bootstrap).

**Cold-like set is empty**: every user's first event is on 6 Jan, so no test-side user is new on any split. As
pre-registered, slate_acc is computed on ALL users' test-side clicked slates with history-free item scores. S4 (users
held out on day 6, i.e. their genuinely first events) is the secondary, closest-to-cold check.

## slate_acc, difference vs arm (a) the shipped popularity fallback (+- two-way SE)
| arm | S1 6->7 (6,879 slates) | S2 6-7->8 (4,983) | S3 80/20 (2,831) | S4 user-holdout d6 (2,718, secondary) |
|---|---|---|---|---|
| a pop7 (shipped) | 0.4180 | 0.4853 | 0.4873 | 0.3830 |
| b cold_k CTR p300 | +0.0157 +- 0.0075 | +0.0289 +- 0.0094 | +0.0380 +- 0.0116 | +0.0118 +- 0.0119 |
| **c idx-pop** | **+0.0090 +- 0.0051** | **+0.0165 +- 0.0066** | **+0.0280 +- 0.0088** | +0.0057 +- 0.0083 |
| d idx-CTR p300 | +0.0205 +- 0.0081 | +0.0431 +- 0.0102 | +0.0500 +- 0.0127 | +0.0138 +- 0.0131 |
| e-pop shuffled idx (control for c) | -0.0040 +- 0.0051 | -0.0029 +- 0.0056 | -0.0059 +- 0.0074 | -0.0048 +- 0.0073 |
| e-ctr shuffled idx (control for d) | +0.0122 +- 0.0082 | +0.0190 +- 0.0098 | +0.0291 +- 0.0127 | +0.0132 +- 0.0121 |
| d - b (index effect on CTR) | +0.0048 +- 0.0062 | +0.0142 +- 0.0075 | +0.0120 +- 0.0103 | +0.0020 +- 0.0096 |
| e-ctr - b (its control) | -0.0035 +- 0.0063 | -0.0098 +- 0.0071 | -0.0088 +- 0.0089 | +0.0015 +- 0.0100 |

c - a over S1-S3: mean +0.0178, SE 0.0040 (4.4 SE), positive on all three; control e-pop - a is within 1 SE of 0 on
every split. d - b over S1-S3: +0.0104 +- 0.0047 (2.2 SE).

## Realised test-side CTR of the OFFERED item (per test event; diff vs a +- two-way SE)
| arm | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| a pop7 (shipped), level | 0.162 (13 items) | 0.261 (12) | 0.199 (12) | 0.024 (12) |
| b cold_k CTR p300 | -0.022 +- 0.023 | -0.110 +- 0.051 | -0.081 +- 0.060 | +0.212 +- 0.064 |
| c idx-pop | +0.006 +- 0.027 | +0.015 +- 0.074 | +0.072 +- 0.079 | +0.198 +- 0.091 |
| d idx-CTR p300 | -0.018 +- 0.023 | -0.102 +- 0.050 | -0.077 +- 0.059 | +0.219 +- 0.064 |
| e-pop shuffled | +0.009 +- 0.054 | -0.012 +- 0.063 | +0.006 +- 0.031 | +0.105 +- 0.127 |
| e-ctr shuffled | -0.025 +- 0.025 | -0.135 +- 0.052 | -0.065 +- 0.059 | +0.185 +- 0.062 |

## Verdict against the pre-registered bar
- **c (index-weighted popularity) PASSES**: +0.018 +- 0.004 slate_acc vs the shipped fallback, positive on S1-S3,
  shuffled control ~0. Its offered item's realised CTR is never lower (+0.006 / +0.015 / +0.072, all within noise).
- d passes slate_acc vs a, but is **flagged** by the offer rule: like cold_k (b) it offers items whose realised CTR
  is lower on S2 by 2.0 SE (-0.102 +- 0.050). Not shipped. Note: arm b's slate_acc gain vs a also comes with a lower
  offer CTR on S1-S3 (spread over 20 items picks some weak ones).

## Caveats (read before switching it on)
1. The bar was met on WARM users' slates scored history-free; no split has a genuinely new user on the test side.
   On S4 (held-out users' first-day events, the closest proxy for never-seen users) c - a is +0.006 +- 0.008:
   same sign, not significant. Plausible mechanism for part of the gain: test-day users are late in their own
   sequences, and index weighting favours clicks by late-sequence users. Real cold users start at index 0.
2. Arm (a) is the popularity fallback. In the shipped default, never-seen users get lane A on an empty history when
   the model loads (COLD_R2: one item for all of them); that arm needs a model per split and was not replicated.
   The switch puts the index-weighted popular item FIRST for never-seen users, i.e. it replaces lane A's cold pick.
3. Offer-CTR SEs are large: arms a and c offer ~12-16 distinct items a day, so this metric is item-level noise.

## Switch written: `cold_idx_weight` (venue/solution/solution.py, default 0 = off)
- On: in the worker, after the events load, `_idx_popularity` weights each event click by sqrt(idx+1) (idx = that
  user's earlier events by time), same recent_days window / tie order as `_set_popularity`, sweep line over the
  catalogue windows. In `score_rows`, never-seen users get that top valid item first (lane A's list after it). Only
  when cold_k is off. Any error: logged, switch off, predict continues. Off: `cold_pop` stays None, nothing else runs.
- Test: `guard_unit` gains a unit check (3 index-0 clicks lose to one index-15 click); new e2e case `cold_idx_on`
  (SOLUTION_COLD_IDX_WEIGHT=1, must log >= 1 never-seen row ranked).
- test_solution.py on Windows (scratch shims only: Git bash instead of WSL bash, a no-op fcntl for build.py's lock, a
  python `zip`, /tmp redirected, PYTHONUTF8=1): 24 cases PASS (guard_unit ... empty_cat, incl. cold and
  cold_idx_on); `parquet_cat` aborts the run for lack of pyarrow, so emit_fail, id_quirks x3 and ms did not run.
- Round 1 input, build_zip --fast + check_local, main's solution.py vs this one off vs on: all three CHECK PASS
  75000/75000, invalid 0, wall 36-39 s. **off == main pick-for-pick (75,000/75,000). on also == main: 0 picks
  change.** The 14,040 never-seen rows already get itm_...87e0d5 from lane A; it is also the top item by raw clicks
  (25) and by index-weighted clicks (78.7 vs 64.1 next). The lever reorders the tail (that is where the slate_acc
  gain lives), but the top-1 offer is unchanged on round 1.

## Bottom line
Real as a ranking effect on warm users' slates (+0.018 +- 0.004 slate_acc, control null), not shown for genuinely new
users (S4 +0.006 +- 0.008), and zero picks change on the round-1 input. Expected value of switching it on: ~0 for
round 1; for later rounds it only matters if the index-weighted top item differs from lane A's cold pick. It would
pay more if cold users were spread over the top-K index-weighted items, but that is the arm-d/b family, whose offered
items' realised CTR came out lower (S2 -2 SE). Not recommended as a priority build.
