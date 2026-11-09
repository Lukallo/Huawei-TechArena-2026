# box3 carry audit for the final pick (3 Nov 2026, 00:30-01:00 UTC)

Laptop's question (box/MESSAGES.md 00:30): the board carry of honest val gains fell (r7joint_refit ~1.0x, a2 0.82x, combo2b 0.4x,
combo6 0.70x). (1) Public-board noise, or optimistic combo refits? (2) Which file has the best EXPECTED private score?

Inputs: box2's val sides of the a2-form files (`box2_a2_combos_va.zip` on box-results: a2 / combo3 / combo4 / combo6, pool
va_rowidx order, weights = the shipped full-val Caruana refits, eval sides reproduced exactly by box2). combo2b's val side
was exported later by box2 (box2_combo2b_va.npy, 23:54); its own SE equals the combo3 proxy used first (0.00008). Board diffs vs a2 (laptop
00:20): combo2b +0.000078, combo6 +0.000181. Honest nested gains (box2_combo.py, house halves, Caruana refit inside each
train half): combo2b +0.00020, combo3 +0.00024, combo4 +0.00024, combo6 +0.00026 (all 4/4).
Scripts: `box/box3_carry.py` (part A), `box/box3_carry_b.py` (part B). 15 s each on 80 cores.

## 1. It's public-board noise

Part A, 2,000 paired row masks (30 % public / 70 % private, the board's by-row split), SEs scaled to the eval board as magpie's
L19 (`SD / sqrt(1-f) * sqrt(n_sub / N_board)`, N_public 158,817, N_private 370,573):

| pair | full-val delta (in-sample weights) | SE public | SE private | SE(public - private) |
|---|---|---|---|---|
| combo2b - a2 | +0.00017 | 0.00008 | 0.00005 | 0.00010 |
| combo3 - a2 | +0.00021 | 0.00008 | 0.00006 | 0.00010 |
| combo4 - a2 | +0.00023 | 0.00009 | 0.00006 | 0.00010 |
| combo6 - a2 | +0.00024 | 0.00010 | 0.00006 | 0.00011 |
| combo6 - combo3 | +0.00003 | 0.00003 | 0.00002 | 0.00004 |

Rank corr vs a2 on val 0.9992-0.9994 (eval 0.9994-0.9995): the files differ on few rows, but the rows they differ on are the
uncertain ones, so a 30 % sample moves the difference by +-0.0001.

| file | honest val gain | public gain | public - honest | in SE_public |
|---|---|---|---|---|
| combo6 | +0.00026 | +0.000181 | -0.00008 | -0.8 |
| combo2b | +0.00020 | +0.000078 | -0.00012 | -1.5 (own SE, box2's export 23:54) |

Both are inside the noise. A "carry ratio" of a +0.0002 gain is a ratio of two noisy numbers: with SE_public 0.0001 its 68 %
band is roughly 0.5x-1.5x, so 0.4x and 0.70x say nothing about the refits by themselves. The earlier 1.0x carries were larger
gains (r7joint +0.0007..+0.0009), where the same SE is a small fraction. The two public results also share the a2 reference.

Selection optimism exists but is small: box2's honest lines refit the weights inside the folds, but the family SET (which G6
members exist) was chosen with full-val gates. Those choices were among a handful of near-duplicate members whose mutual
differences have a val SE of about 0.00002-0.00003 (combo6 - combo3 row above); the winner's curse of picking the best of ~4-6
such members is about +0.00003. Box2's "everything, refit picks" combo (2e, all members offered inside the folds) scored
+0.00019 vs combo6's +0.00026: consistent with that size of optimism plus refit noise. I use 0.00003 as the central allowance
and 0.00006 as a pessimistic one.

## 2. Expected private score

Part B: SE of the full-val delta vs a2 at eval size = 0.00005 (event bootstrap, 400 reps, all three combos). Posterior
expected private gain vs a2 = inverse-variance average of (honest gain - allowance, SE 0.00005) and (public gain, SE_public):

| file | allowance 0 | 0.00003 (central) | 0.00006 | posterior SD |
|---|---|---|---|---|
| combo2b | +0.00017 | +0.00015 | +0.00012 | 0.00004 |
| combo3 | +0.00024 | +0.00021 | +0.00018 | 0.00005 |
| combo4 | +0.00024 | +0.00021 | +0.00018 | 0.00005 |
| **combo6** | **+0.00024** | **+0.00022** | **+0.00020** | 0.00005 |
| a2 | 0 | 0 | 0 | |

combo6 is the best expected private file under every allowance; combo3/combo4 are within +-0.00002 of it (a coin flip against a
private SE of 0.00006 for such pairs), combo2b is clearly lower (its own public result pulls it down and it lacks the MNL+G6
members). The L33 bag of combo6 scores within 1e-5 of the refit on val (box2) and has lower variance: equal expectation, so
prefer it if it exists. A trimmed combo was not built: the refit already gives the duplicates (box3 K24 MNL, box6 K20 MNL)
zero weight, so trimming them changes nothing; trimming real members costs expected value.

Expected board level of combo6 on the PRIVATE rows: a2's private score + ~0.00022. The public gap to 15th (0.00041) is
not closable by any file choice; it needs new held-out gains of that size.

## 3. Pick rule (posted on box/MESSAGES.md)

1. For each candidate, E[private gain vs a2] = inverse-variance average of (honest nested val gain - 0.00003, SE 0.00005) and
   (its public gain vs a2 if uploaded, SE 0.00010).
2. Ship the highest. Among files within 0.00005 of the best, ship the lowest-variance one (bag > single refit; more seeds).
3. Never pick on a public difference smaller than 0.0002 (2 SE_public) alone, and never drop a file for a public shortfall
   inside 2 SE_public of its honest gain.
4. Re-check G6 robustness before the last upload: the day-6 G6 vs control results (box5 K24, box6 K20) must show the same
   +0.0003 bag lift; if G6 vanishes at day 6, fall back to a2's family set + the non-G6 members.
Today's answer: **combo6 (its L33 bag if available)**.

## 4. G6 day-6 robustness (pick-rule item 4)

- box5, K24 lineage, seeds 1,2, family.py + B18 day-6 hooks + famx FEXTRA (control reproduces B18's day-6 k24g, 0.83532):
  day 6 (5 frames, 35,138 events) 0.83532 -> 0.83544, **+0.00012** (folds +32/+4/-15/+28 e-5, 3/4), within rho 0.991;
  same lineage and seeds at day 4: +0.00019 (3/4). G6 keeps its sign at about 0.6x its day-4 size. **Holds.**
- box6, K20 lineage (2nd lineage, 3 Nov 00:30): day 6 control 0.83546 -> G6 0.83557, **+0.00010** (folds +4/+13/+4/+21 e-5, 4/4),
  every cfg x seed member > 0 (+0.00005..+0.00014). **Holds.**
- Both lineages: the sign holds at day 6 at roughly 1/3-1/2 of the day-4 size (box3 K24 day 4 +0.00035; box5's own day-4
  delta on its lineage +0.00019). Expect combo6's G6 share to carry at reduced size, not to reverse. Every candidate except a2
  carries G6, so this does not change the ranking among combos; it lowers the expected gain over a2 somewhat (the public
  result, +0.000181, already sits at that lower level).
Reading for the pick (after box5 only): the G6-driven part of the combos' gain may carry at ~0.6x-1x; the public result already pulls combo6's
posterior to +0.00022, which is consistent with that. No change to the pick.
