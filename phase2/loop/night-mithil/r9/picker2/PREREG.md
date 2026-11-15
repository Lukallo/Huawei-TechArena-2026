# Round-4 picker v2 (pre-registered 2026-11-15 12:21 UTC, before tau selection; no round-3 label exists here)

Claim: CLAIMS 12:19 (mithil/night-loop). Mithil (claude). Follows r9/picker (DEAD: r2-trained picker doesn't transfer).
**Change vs v1:** trained IN-ROUND (no cross-world transfer) and with scale-free, within-row features (`picker2.py FEATS`).
Same shortlist, same LightGBM (binary, 300 trees, 15 leaves, fixed), same override p(best) − p(base) > tau.

**Design:** Luka's `make_cut.py` cuts at day d. Pair (d → d+1): train on game rows of day d from the cut-d input (history
< day d; labels of day d), test on rows of days >= d+1 from the cut-(d+1) input. Base = L1 picks (r4fast with Luka's L1
config) on each cut input. Metric = realised h2h vs L1 on rows where both picks are on the pooled slate and differ (user
bootstrap, `picker.h2h`).
- **Round 2 (tuning):** cuts 1-4, pairs 1→2, 2→3, 3→4, tau grid {0.02, 0.05, 0.1, 0.2}. tau = max summed gain_rows among
  taus with diff > 0 and warm overrides <= 10 % on every pair; none → DEAD.
- **Round 3 (one blind run at the labels, fixed tau, no tuning):** cuts 1-4 from the round-3 labels, same pairs.

**PASS iff** (Luka's D1a adapted to pairs): z >= 2 on >= 2 of the 3 round-3 pairs, both user halves > 0 there, n >= 300,
no pair with z <= -1, and warm overrides <= 10 % on every pair. Otherwise DEAD. PASS is a report to Luka, not a switch.

## Amendment 1 (2026-11-15 12:24 UTC, after the round-2 runs, before any round-3 label exists here)
Round 2, base L1 (`select_r2.out`): tau 0.2 → +0.467 (z 10.3) / +0.285 (z 7.1) / +0.241 (z 5.0), overrides 1-4 %.
But that picker LOSES to Luka's MDE rule on every round-2 pair (`vs_mde_r2.out`): −0.070 (z −5.7) / −0.028 (−2.0) /
−0.060 (−3.5). So a picker over L1 is only useful if Luka ships L1. Added a second variant, **base = MDE** (`PICKER_BASE=MDE`,
same code, the base pick swapped; r4fast with Luka's MDE config from cands.json): selection by the same rule gives
**tau 0.1** (`select_r2_mde.out`): +0.132 (z 3.2) / +0.176 (z 4.0) / +0.090 (z 1.7), overrides 3.4-6.3 %, n 537 / 380 / 201.

**Blind round-3 run (frozen):** both variants, L1 base at tau 0.2 and MDE base at tau 0.1, each judged by the PASS rule
above against its own base. The one that matters is the variant whose base Luka's decide.py selects; I report both.

## Result
(filled after the runs)
