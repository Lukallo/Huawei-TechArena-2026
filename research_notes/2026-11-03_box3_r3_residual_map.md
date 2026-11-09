# R3 residual map: where combo10 loses vs the twin's intrinsic cohort profile (box3, 3 Nov 07:00-07:20 UTC)

`box/box3_r3.py` = magpie's audit (`tools/loop/mg_error_audit.py` on origin/loop-magpie: build_cohorts + audit, unchanged) on
combo10's val side (box2_combo10_va.npy = combo10bag4's within 1e-5; global 0.81903), + R3's warm-up-only / cold user split.
Half-attributed pair and loss shares, ratio = loss share / pair share (1.0 = average difficulty). Twin ratios = the twin TRUE-p
ceiling's ratios on the same cohort (model-independent; from magpie's twin run, research_notes/2026-11-03_magpie_error_audit.md;
the twin data lives on Luka's laptop). **stake = (ratio - twin ratio) x pair share x (1 - AUC)** = global-AUC gain if that cohort's
loss profile matched the twin's. Stakes within an axis sum to ~0 (a redistribution); the positive part is what an axis holds.
Table: box/work/box3/r3_table.csv; 13 s.

| axis | positive stake | biggest cells (ratio real / twin, stake) |
|---|---|---|
| **user evidence: h_len** | **+0.0085** | h_len 1-4: 1.163 / 0.919, **+0.0053** (12 % of pairs); 5-9: 1.061 / 1.002, +0.0022; 0: 1.343 / 0.807, +0.0010. h_len 10-20: 0.947 / 1.016, -0.0084 |
| user evidence: pre-C4 impressions | +0.0074 | 1-30: 1.087 / 0.972, +0.0043; 0: 1.162 / 0.942, +0.0024. >100: -0.0049 |
| R3 split (real only) | | cold users (no imp, no hist; 0.6 % of pairs) ratio 1.394, in-cohort 0.547; **warm-up only** (5.4 %) 1.136, in-cohort 0.764 |
| **delay since cutoff** | +0.0037 | 24-48 h: 1.043 / 0.977, +0.0022; 48 h+: 1.067 / 0.971, +0.0014 |
| item rarity (pre-C4 clicks) | +0.0034 | 6-10: 1.067 / 1.000, +0.0020; 3-5: 1.131 / 1.018, +0.0010; 1-2: +0.0004 |
| repeat candidates | +0.0022 | repeat rows 0.645 / 0.469 (twin has 3x fewer repeats: unreliable) |
| exposure concentration / top group | ~+0.001 | all within +-0.003 of twin |
| has-click side | +0.0013 | no-click negatives 1.038 / 1.081 (better than twin) |

combo10 vs combo6 in-cohort: +0.0001..+0.0004 everywhere (uniform), +0.0017 on 1-2-click items, +0.0148 on 0-click items (J40d).

## Reading
1. **The user-evidence axis holds most of the excess** (h_len 1-4 alone +0.0053, about 2x the 0.0024 gap to #1), but it is mostly
   NOT reachable: the twin's true-p ceiling knows every user's true taste even with 0 history. magpie C7 (3rd confirmation), J28
   (G6u prior), C2 (2-hop group profiles) all say light users are at their Bayes limit given their clicks. Only a better use of
   their impressions could help, and the impression-taste link is null (Fable R4: exposure->taste R^2 -0.14; osprey p6 skip
   profile within 0.48).
2. **Item rarity** is estimation-limited the same way (J29 / J40d help rare items in-slate but are absorbed; magpie C4 oracle:
   item taste +0.063 with true vectors, unreachable).
3. **Delay is the one axis where real data is worse than the twin's profile without an evidence-scarcity reason**: the twin finds
   long-delay events easier (0.97-0.98), combo10 finds them harder (1.04-1.07). It weighs ~2x more on eval (16.8 % of eval events
   are 48 h+ vs 8.3 % on val). Pre-test over combo10 (resmine harness): delay-only columns (delay, log delay, hours since the last
   click, h_len) -0.00002 / -0.00005 (0/4); delay x (L1 cos, ex_cos, G6 share, their slate gaps, h_len, since-last) interactions
   +0.00002 / -0.00003 (2/4), delay>=24 h rows in-cohort +0.00001 / -0.00010. **Dead.** Most likely a twin-fidelity gap (the twin
   draws long-delay events from static taste); consistent with Q8 / Q40 / J40c.
4. Answer to R3's question: no single segment holds a reachable share of the 0.0024. The structurally large axes (user evidence,
   item rarity) are Bayes-limited given the logged clicks; the one real-vs-twin discrepancy (delay) doesn't respond to the
   information we have. What #1 models that we don't is unlikely to be a segment fix.

## Correction (07:10 UTC, after osprey R9 / R7)
Point 3 above is superseded. osprey R9: the long-delay gap is user-activity SELECTION. Long-delay first events are mostly light users
(1-4 pre-C4 clicks 23.0 % vs 7.7 %; 20+ clicks 12.5 % vs 48.7 %); standardising for activity explains +91 % of the within-slate gap,
and within an activity level the delay groups match (1-4 clicks 0.7378 / 0.7369, 20+ 0.8364 / 0.8340). osprey R7: no taste drift
(only a constant ~6-7 % weaker signal from warm-up clicks). So R3's delay axis is the user-evidence axis seen through delay, not a
separate real-vs-twin gap; the twin's lower delay ratios come from its own simulated activity mix. Net R3 answer: one axis, user
evidence (light users), holds the excess, and it sits at the Bayes limit of the logged clicks.

## combo13 rerun (13:25 UTC)
`COMBO_VA=box/work/combo13/combo13_va.npy R3_OUT=box/work/box3/r3_table_c13.csv python box/box3_r3.py` (log box/logs/box3_r3_c13.log).
The stake map is **unchanged** from combo10 (every |d stake| ≤ 0.00002): user evidence h_len +0.00847 (h_len 1-4 +0.00534), user_pre_imp
+0.00740, delay 24h+ +0.00368, item rarity +0.00337, repeats +0.00218. The R18 swaps moved the WARM side only: within-slate AUC
+0.0003..+0.0006 for users with 1-100 pre-C4 impressions and on 11+-click items (77.8 % of pairs). The thin-evidence side got slightly
WORSE: no-pre-imp users (6.0 % of pairs) within-slate -0.00055, ratio +0.0007; warm-up-only -0.00027; cold -0.0035; items with 1-2
clicks within-slate -0.0031 (0-click -0.037 on 0.05 % of pairs). So combo13 is wrong where it was wrong before: the light-user /
no-impression cohorts (the +0.0085 / +0.0024 stakes), which earlier tests (R3, C7, J28, p7) put at their Bayes limit for features
built from the user's own data.
