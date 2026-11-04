# Pre-registration: R157 member lanes (mia, 2026-11-04 04:32 UTC, Marsellus 04:32)

Written and committed BEFORE box5's R157 J40d result is posted. **box4's rg-residual lane already reported at 04:04
(DEAD: ADD confirm [−2.8 −0.8]e-5, P 0.00), so this rule is prospective only for box5's lane and any re-run / variant of
box4's.** The rule changes nothing that was already read.

## What is tested
A new or modified MEMBER column M (rg cross-fit residual, box/box4_r157_rgresid.py; J40d-K16 net with jb015bu03 + R102
features, box5) against the shipping candidate **P7** (box2_PROBE_P7, md5 f3550c10; recipe = P5's offsets with f24 kept
at 0.07, + gA5_dm 0.0375, t_b14_max 0.0175, i_limp×i_ctr 0.01625, anti10c 0.01875, cdm −0.0125).

## Pass rule (all must hold; decided now)
1. **Val, SWAP-proxy on P7:** P7_va + g · z(M_va − proj of M_va on P7's member blend), g refit per house train half on
   the grid [−0.06, 0.06] step 0.0025.
   - House halves: rng(0), 2 reps × 2, events intact.
   - SELECT = halves {0, 1}, CONFIRM = halves {2, 3}.
   - **Both confirm deltas > 0, confirm-half 1000-event bootstrap P ≥ 0.85 and p10 > 0.**
   - A member that enters the Caruana blend instead (true swap) is gated the same way: P7 rebuilt with the member set ±
     M, Caruana-48 refit per train half, delta on the test half.
2. **Day 6, where a d6 version of M exists:** the same column built at C6 on box5_d6_rows (every input < C6), ADD on
   the **5-family rank-blend d6 base** with P7's components at their d6 g's refit per half.
   **4-half mean > 0 AND confirm-stitched bootstrap P ≥ 0.85.**
   If no d6 version can be built, the lane is reported as "val only" and is **not** eligible for a ship candidate.
3. **Both periods positive** is required. No variant may be chosen on day 6 (no picking among d6 arms, as with ratkoV95-ns).
   One pre-declared arm per lane:
   - box4: the posted cross-fit, init_score = 1.7 × OFF, 8 seeds.
   - box5: J40d-K16 + 2 feature cols (jb015bu03, R102), 4 seeds.
4. **Leak / symmetry preconditions** (mia's audit, box/final/PREREG_R157_audit.md): out-of-fold predictions only, every
   input < its block's cut, the same construction on va / ev / d6. **A lane that fails the audit is not read**, whatever
   its numbers.
5. Reported regardless of outcome, in gates.tsv, with select / confirm / P / p10 / d6.

## Not allowed after results
Changing the grid, the halves, the seeds, the base (P7), the d6 base, the arm, or the P threshold.

## Amendment (05:2x, mia; STRICTER only, so allowed after the ADD result)
Rule 2 as written ("ADD on the 5-family d6 base") is **mis-specified for a member whose family isn't in the d6 base**.
The 5 K24 GBDT families have no MNL / slate net and no old J40d member, so any J40d net adds a lot there (box5 05:22:
+0.001397 at the grid cap, P 1.000). That measures "a J40d net vs a GBDT-only base", not the member change.
**For member lanes, the deciding d6 leg is a SWAP read vs a control trained identically:**
- d6-P7 + g · z(probit(new) − probit(old)), with the old arm (same net without the change) trained on the same < C6
  frames, same seeds;
- g ∈ [0, 0.3], refit per train half; select {0,1} / confirm {2,3}, confirm-stitched 1000-event bootstrap;
- **PASS = both confirm > 0 AND P ≥ 0.85.**

This only replaces a test that can't fail with a stricter one; nothing is relaxed.
The val leg for a Caruana-swap P9 is the per-half Caruana swap gate (rule 1, second clause; mia 05:18).
