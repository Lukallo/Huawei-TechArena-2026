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

## Result (2026-11-15 14:04 UTC; blind, frozen settings; real round-3 labels GAME.parquet sha256 2b9777cc..., `blind_r3.out`)
| variant | pair 1→2 | pair 2→3 | pair 3→4 | verdict |
|---|---|---|---|---|
| **L1 base, tau 0.2** | +0.237 z 8.4, n 1,418, warm overrides 0.65 % | +0.329 z 14.8, n 1,750, 1.37 % | +0.344 z 12.7, n 1,030, **18.75 %** | **DEAD**: warm overrides > 10 % on pair 3→4 |
| **MDE base, tau 0.1** | **−0.139 z −2.6**, n 238 | +0.241 z 2.4, n 87 | +0.025 z 0.4, n 242 | **DEAD**: a pair at z <= −1, n < 300 on every pair |
| secondary: L1-base picker vs MDE | −0.062 z −5.6 | −0.066 z −7.3 | −0.093 z −8.1 | the L1-base picker loses to MDE |
User halves agree in sign everywhere except MDE base pair 3→4 (−0.010 / +0.050).

**Reading:** the picker learns what missdecay already does. Over L1 it recovers part of MDE's gain (+0.24..+0.34 h2h) but
still loses to MDE itself (−0.06..−0.09, z −5.6..−8.1, all halves negative); on top of MDE it has nothing left to add
(−0.14 / +0.24 / +0.02, n 87-242). Same as round 2. Round 4 keeps MDW5 with no booster from this line of work.
(filled after the runs)
