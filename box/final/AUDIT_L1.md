# Fable L1 (item-group × time-bucket click lift) over P7: leak / build audit (mia, 4 Nov ~07:00 UTC; report only)

Read: fable2_tbgroup.py @0e8a664 (adarsh-p-p-pushed-that), box/box4_fable2_tbgroup_d6.py (box4's copy + d6 mode),
box/box4_L1_gate.py.

## Construction: CLEAN, and symmetric across va (C4) / ev (C7) / d6 (C6)
- **Item groups:** argmax of a KL-NMF (G = 20) of the user × item impression matrix, built from impressions before the
  cut + the target rows' own slates (:34 / :41). Impressions only, no labels; each side uses its own scored slates.
- **Lift:** shrunk log CTR of (group, time bucket) over the group CTR, from labels strictly before the cut (:33-40).
- **Lookup:** the lift at the target row's (group, e_tb).
  - e_tb = the official `time_bucket` (6-h block of the UTC day, INSTRUCTIONS.md:37), a pure time-of-day field.
  - No user state, no post-cut data, no pool member.
- **d6 mode:** CUT = C6, rows = box5_d6_rows, asserted ≥ C6 (box4_fable2_tbgroup_d6.py:33); otherwise the script verbatim.

## Gate: CLEAN; the gated object = the shipped object
- **Val leg:** ADD g·L1 (raw) to `box2_PROBE_P7_va`, which is exactly P7's final pre-rank score
  (probit(rank(blend)) + R + 0.105 J + OFF). So **P9 = rank(P7_score + 0.4 · L1_raw) is precisely what was gated.**
  This is unlike R157, where the gate and the Caruana swap differed.
  - g per train half; seed-0 halves decisive (stitched 1000-event bootstrap); seeds 1-5 as the refit bag.
- **d6 leg:** box5_d6_base + P7's components + f24 / R102 / W6b refit per d6 half, then ADD g·L1_d6 per half.
  - Out of sample on d6, the same construction as box5's R152 base.
  - P7's non-refit components there use val-fitted g's. Those include the 11 % val∩d6 overlap events (04:54), but
    that's the base, not the tested column, so a negligible effect on the L1 read.
- **g at the grid cap (0.4) in every half:** building at 0.4 means building exactly what passed, and it's the
  conservative side of the optimum (the widened grid's median ≈ 0.8 was reported, not used). Fine.

## Build-time notes (must hold, or the shipped file ≠ the gated one)
1. **Add L1 RAW at 0.4, NOT through build_ratkoV95.py's component path.** That path z-scores each component by its va
   mean / sd and winsorises at the val 0.1 / 99.9 pct (build_ratkoV95.py:33-36). G['L1'] = 0.4 there would add
   0.4 · z(L1), not 0.4 · L1_raw. Either:
   - add `0.4 * L1` to off_va / off_ev directly (no z, no clip); or
   - pass g = 0.4 · sd(L1_va) with WINSOR off for that column.
   Check: rebuild P9_va − P7_va == 0.4 · L1_va to float precision.
2. **One environment for va / ev / d6** (box4's set, built together: L1_va 7fe9af0e / L1_ev 13dee16c / L1_d6 44f60f09).
   NMF group assignments differ across BLAS / sklearn builds (corr 0.83 with Adarsh's zip va), so never mix
   environments.
3. **mia_precheck.py will flag L1's ev-vs-va KS** (box4 reports KS(std) 0.082 > the 0.05 threshold). That's expected
   for this column:
   - L1 is discrete (≤ 80 atoms), the lifts and groups are re-estimated at C7 vs C4, and eval's first events have a
     different time-of-day mix;
   - the within-event shares match (0.919 / 0.915).
   Read it as a known shift of an event-level time-of-day offset, not a construction error. But it IS a shift: the
   val gain assumes the C4 lifts' ranking transfers. The d6 leg (fresh lifts at C6, +0.000038, P 0.991) is the
   evidence that it does.
