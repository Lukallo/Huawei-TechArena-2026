# Below-gate sweep: can small positives stack? (4 Nov 2026)

Question: across ~300 experiments many ideas came back small but positive and were dropped at a gate. If several are
independent of each other and of the current best, do they add up? Base: `box2_PROBE_P5_va.npy` (val 0.81935, rows in pool
`va_rowidx` order, 479,090 rows, 47,909 events). Fable's L1 (`data/fable2_g20tb_va.npy`) is treated as part of the base
in the second set of numbers.

Sources read: `docs/LOOP_CLAIMS.md` (all loops), magpie / feinmaster / wasabi `RESULTS.md`, `docs/R5_LOOP/RESULTS.md`,
`QUEUE.md`, `QUEUE_A.md`, `FABLE_ROUND2.md`, plus (outside the brief, because that is where the P5-era numbers live)
`box/RESULTS.md`, `box/MESSAGES.md`, `box/gates.tsv` on `origin/claude-dev`.

## 0. Headline

1. The fleet is already doing this. B176 = P5 + box3's joint bundle (R146 swap, pt3s2, t_b14_max, GRID A 5-column composite,
   ixn_act) is **+0.000176 over P5, confirmed** on select/confirm halves with 4 harnesses (`box3_B176_va.npy`, box-results-3).
   That bundle is the stacked-small-positives result, and it is real in size. Vincent's independent rebuilds say only the
   pop x taste part survives a change of taste source (see section 3), so expect to keep roughly half to 0.7 of it on the board.
2. **What B176 does not contain and my gate still finds on top of B176** (weights grid-searched on training folds, 4 folds x
   2 seeds): Fable L1 `+7.8e-5` (7/8); L22 seg20 `+2.9e-5`; vincent_agevi `+2.3e-5`; gA2_T3 `+1.55e-5` (7/8, sd 0.9);
   L1b count `+1.6e-5`. Everything else in the bundle's classes goes to <= 0 once B176 is in the base (absorbed).
3. Honest payoff of "stack the independent leftovers" **beyond B176**: L1 alone about +0.00006..+0.00008 (already handed over); the other
   four together maybe +0.00003..+0.00006 after shrinkage. Do not bank more than that.

## 1. Candidate list (positive mean, not kept or not merged)

Method codes: **PH** paired held-out (event/user folds) gate on that day's pool; **LR** logistic/linear residual over a blend;
**SU** stand-in pool (older combo + offsets, not the real base); **SC** select/confirm halves + bootstrap (box harness);
**IS** old in-sample isotonic gate (biased ~ +0.0004, unreliable); **TW** twin only; **BP** board probe.
"Files" = val column available in pool order (data/ or release). "Mine" = my re-gate over P5 (section 2).

### 1a. Current-pool items (P2..P5 era, 3-4 Nov): the ones that matter

| id | source | delta, folds | measured against | method | mechanism class | files | status / mine |
|---|---|---|---|---|---|---|---|
| L1 g20tb | Fable r2 | +0.000078 (4/4); recheck +0.000068/+0.000076 | P5 | LR + grid recheck | item-group x time-bucket CTR (item side, time) | data/fable2_g20tb_{va,ev_poolorder}.npy | handed to team; mine +7.9e-5 7/8 over P5, +7.8e-5 over B176 |
| L1b same-group count | Fable r2 | +0.000103 jointly with L1 (so ~+0.00002 on top) | P5 | LR | slate competition inside L1's groups | built by me: scratchpad `cand/fable_L1b_cnt_va.npy` (val only) | mine +1.6e-5 over B176, 6/8 |
| L22 user-segment x group | Fable r2 | K8 +0.000016 (3/4), K20 +0.000019 (4/4) | P5 | LR | user segment x item group | rebuilt by me (val only) | mine seg20 +2.9e-5 over B176 7/8, seg8 +2.1e-5 |
| #11 warm-up click rate | Fable r2 | +0.000014 (3/4) | P5 | LR | has-click | no | absorbed by F24 |
| #3 trend48 / #10 recency exposure | Fable r2 | +0.000015 (2/4) / +0.000008..9 (2/4) | P5 | LR | item time / exposure | no | dead |
| R146 f24 per-user beta (bu03) | magpie | +0.00009 box1 4/4, +0.00004 box3/box4 | P5 | SC swap | posterior sharpness by evidence | box-results magpie_f24bu0{2,25,3,4} | in B176 (swap, +4.5e-5 mine) |
| R151 jb015bu03 | magpie | +0.000023 over bu03, P 0.944 | stand-in (combo9+R102) | SU | same posterior class | box-results-3 magpie_f24jb015bu03 (+045, jb03bu03) | pending B176 gate; mine swap +6.9e-5 vs bu03 +4.55e-5 (so +2.4e-5 upgrade) |
| R147 WANY0 on BUA | magpie | select +0.000086, not confirmed | SU | SC | has-click weight | no | select-only |
| R138 W_ANY=0 | magpie | +0.000006 (3/4, P 0.74) | SU | PH | has-click | no | sub-bar |
| R142 event-mean h*M | magpie | +0.000031 (4/4) | SU | PH | has-click | no | dead on P5 (-0.00001, box3) |
| R107 time click rate | magpie | +0.000008 (4/4) | f24+R102 SU | PH | has-click | no | below +0.000015 |
| R109 item vMF predictive | magpie | +0.000016..20 (3/4) | b14 swap | PH | item posterior | no | at kill line |
| R114 slate-match offset | magpie | +0.000018 | SU | PH | slate | no | absorbed by R113 (-0.00001) |
| R106 Jensen gap | magpie | +0.000008 (4/4) | SU | PH | has-click | no | noise |
| R98 passers: r84r9192, r87lr, l15_l14c0m, r86 | box6/osprey | +0.00002..+0.00003, 4/4, P 0.93-0.98 | P2 | SC + boot | weak-member event-mean (has-click) | box-results | one signal, carried by r95clogit in P4; mine on P5: -0.4..-1.4e-5 (absorbed) |
| R135 r95 6-seed bag | box5 | +0.000008 (4/4, P 0.82) | P2 | SC | seed noise | box5_r95clogit{6,8} | null at 8 seeds |
| W6b variants (BUA) | wolf | +0.000012 conf, P 0.84 | P5 | SC | posterior | wolf_w6bu03 (loop-wolf) | withdrawn |
| GRID A singles (31 cols) | box1 | conf +0.000016..+0.000052, P 0.86-0.98 | P5 | SC | taste x item/user context | box-results(-2,-3) | 5 in B176 stack; 16 near-misses in GRID F |
| GRID A2 gA2_T3 i_age x h_len [E] | box1 | not in gates.tsv | - | - | item age x history length | box-results-3 | mine +2.4e-5 8/8 over P5, +1.55e-5 7/8 over B176 |
| GRID E singles | box2 | tb14max +0.000025 (P 0.93); tlwmax/tr25max near | P5 | SC | slate max/mean taste (event) | box-results(-2,-3) | tb14max in B176; others mine +1.7..1.9e-5 over P5, <= 0 over B176 |
| ixn_act (taste x #events) | box5 | +0.000024 (P 0.92) | P5 | SC | taste x evidence | box-results | in B176 at g 0.005; vincent: not independent |
| vincent agevi | vincent | +0.000028 (P 0.866) | P5+pt3s2 | SC | item age x evidence | box-results-3 | pending; mine +2.3e-5 over B176 6/8 |
| vincent pt3s2, avg3ctr, ppmi16ctr | vincent | pt3s2 +0.000062 (P 1.0) | P5 | SC | pop / ctr x taste (independent tastes) | box-results-2/-3 | pt3s2 in B176; ctr variants mine +0.0..0.15e-5 over B176 (absorbed) |
| box4 uact x taste | box4 | +0.000020 (4/4, P 0.939) on P6 | P6 | SC | taste x evidence | local | duplicates ixn_act / R146 |
| R101 tau96 f24 | box2 | +0.00003 (4/4) | P2 | PH | has-click delay | box2_r101 | board probes <= 0, dropped |

### 1b. Mid-era items (31 Oct - 3 Nov), measured on r6_rg/A1/A2/combo6-9 pools

| id | delta | vs | method | class | note |
|---|---|---|---|---|---|
| magpie C2b NB + clicker centroids | +0.00008 (4/4) | combo9 | PH, post-hoc selected | item/user neighbour | not queued; no file; likely absorbed (C3 later: max +0.00002) |
| magpie B11 per-user hinge slope | +0.00007 (min -0.00003); per-user part +0.00002 | a2-era | PH | exposure | PARK |
| magpie B15/B16 J18 config pair | +0.00028 single, replacement +0.00001 (3/4) | combo | PH | model variant | PARK |
| magpie C1 A2 block as residual | +0.00002..+0.00004 (3/4) vs control | combo6 | PH | taste x exposure | dead |
| magpie C2 2-hop borrow | +0.00001..+0.00005 (<= 3/4) | combo6 | PH | light-user taste | dead |
| magpie L24 joint head | +0.00004 (7/8) | pool+kept | PH | stacker | below +0.0001 bar |
| J47d / J46 avgsals | +0.00001 (4/4) / +0.00000 | combo10 | PH | taste estimator | absorbed (rho 0.97) |
| J26c K24 (+ rg cols) | +0.00003 (3/4) | kept + j26a | PH | model variant | fail bar |
| feinmaster F9 recency exposure | +0.00004 (4/4) | A1 | PH | exposure | < +0.00005 |
| feinmaster F21 ex_cos in joint MNL, F22 uncentred log p, F23 cohort fits | +0.000031 (4/4), +0.000011 (4/4), +0.00002 (3/4) | A2 | PH | exposure / posterior | below bar; F22 idea became F24 |
| feinmaster FB1.3, FB2.2, F18, F3 | +0.000014 (3/4), +0.000017 (3/4), +0.000018 (4/4), +0.000024 (4/4) | A1 | PH | taste x exposure, cold item | dead |
| wasabi W14 / W15 | +0.00016 / +0.00011 | old pool | LR | exposure over blend | superseded by A1 (kept) |
| wasabi W6 k^0.5 duplicate weighting | +0.00026..+0.00077 (within) | prod | within-event | user context | bar +0.001; free only if a family is rebuilt |
| magpie L1 siblings, L11, L28 GBDT-only | +0.00004..+0.00007 | old pool | PH | L1 basin | absorbed by l15_l14xm (noise floor note: re-seed alone gives +0.00006) |
| box E/B/C items; J10; J43 | +0.00001 | combo9-10 | PH | models | absorbed (feature space saturated at combo10) |

### 1c. Oct 30 - Nov 1 items (R5 loop, old pools, many in-sample)

Q14 SGNS (+0.000095, CI spans 0, P 0.92; **retested over combo9 as J40g: -0.00005/-0.00011, 0/4**), Q32/33 (+0.00010, +0.00006),
Q19 (+0.00003..+0.00006), Q34 (+0.00004, net +0.00002), Q36 (+0.00003, net +0.00001), Q8 repeat sums (+0.00004), Q26 disp
(+0.00003), Q10 (+0.00003), R1 rg seeds (+0.00001, 3/4), B1 (+0.00005 3/4, kept). All were gated over bags from 0.8149 to 0.8174,
with 2-fold or 4-quarter residual LightGBM; none has a val file in P5 row order that I could verify. The ones retested later all came
back dead. I treat the whole group as absorbed: P5 (0.81935) sits +0.0045 above the pools they were measured on.

Not found: any "IS" (old in-sample isotonic) positive that is still alive. Those were all superseded by paired gates.

## 2. Single-candidate gates over P5 and over B176 (mine)

Score = `probit(rank(base)) + w * z(col)`. Weight `w` by grid search on the 3 training folds (25-point grid +-0.0025..0.25, then +-
refinement), scored on the held-out fold. 4 random event folds x 2 fold seeds = 8 deltas. Never logistic regression.
Scripts: scratchpad `bg/{common,screen,extra,joint,fin}.py`; results `bg/screen_P5.json`, `screen_P5_L1.json`.
Check: P5 reproduces 0.81935; every column has 479,090 rows.

Top of the P5 screen (mean delta e-5, folds positive of 8, corr with P5):

| col | over P5 | over P5+L1 | over B176 | class |
|---|---|---|---|---|
| box3_B176_off (bundle offsets as one column) | +10.1 (8/8) | +9.9 | - | bundle |
| fable2_g20tb (L1) | +7.9 (7/8) | - | **+7.8 (7/8)** | item-group x tb |
| vincent_pt3s2c | +6.3 (7/8) | +6.2 | -0.6 | pop x taste |
| vincent_pt3s2 / avg3pop | +5.5 / +4.6 | +5.5 / +4.6 | - | pop x taste |
| gA taste_r25 x i_lclk [W] | +4.7 (6/8, sd 6.4) | +4.4 | -1.0 | pop x taste |
| vincent avg3ctr / ppmi16ctr | +4.0 / +3.7 | +3.9 / +3.8 | +0.15 / +0.03 | ctr x taste |
| magpie f24 jb015bu045 / jb03bu03 / jb015bu03 (as ADD) | +3.1 / +2.7 / +2.4 (8/8) | +3.0 / +2.6 / +2.4 | +0.06 | posterior (corr 0.8 with P5) |
| gA2_T3 i_age x h_len [E] | +2.4 (8/8) | +2.35 | **+1.55 (7/8)** | item age |
| gA taste x u_lev / box5 ixn_act | +2.0..+2.1 (7/8) | +1.9..+2.0 | -0.3..-0.4 | taste x evidence |
| gE tlwmax / tb14max / tr25max | +1.9 / +1.75 / +1.7 | +1.9 / +1.6 / +1.6 | -0.3 / -1.0 / -0.3 | slate taste |
| vincent_agevi | +1.7 (5/8) | +1.7 | **+2.3 (6/8)** | item age x evidence |
| fable_L22 seg20 / seg8 / L1b cnt | (not in P5 screen) | - | **+2.9 / +2.1 / +1.6** | group x user / slate |
| r95, r84*, r87lr, r86, rgxg6c, W6b, R102, f24 | -0.0 .. -1.8 | - | - | already inside P5 (negative = double counting) |

SWAP test for the f24 slot (`P5 - 0.07 f24 + w z`, vs P5): bu025 +4.5, bu02 +4.3, bu03 +4.55, bu04 +4.65, **jb015bu03 +6.9, jb015bu045 +6.7,
jb03bu03 +7.3** (all 8/8, sd 1.8-2.7). So the joint-MAP variant is worth about +2.4e-5 more than bu03, matching magpie's +0.000023.

Reading: over B176 only the item-group/age/L22 family and L1 are left; the taste x context columns are fully absorbed by the bundle.

## 3. Independence (mechanism groups; keep the best-measured one per group)

| group | members | keep | why |
|---|---|---|---|
| A. taste x item pop/ctr/last-click (within-slate) | pt3s2c, pt3s2, avg3pop, gA taste_{r25,sph,b14} x i_lclk, i_ctr, avg3ctr, ppmi16ctr | **pt3s2c** | only family that replicates with independent tastes (vincent); the gA twins are the same signal (box3: dropping pt3s2 leaves the bundle unchanged) |
| B. taste x user evidence | gA x u_lev, u_hc, h_len, hlastclk; box5 ixn_act; box4 uact | ixn_act (g 0.005) at most | same mechanism as R146 per-user beta; vincent: vanishes with independent taste. Shrink x0.5 |
| C. slate-level taste (event) | gE tb14max, tlwmax, tr25max | tb14max | construction-specific (vincent: dead with independent taste) |
| D. posterior sharpness | R146 bu0x, R151 jb*, wolf W6b-BUA | **jb015bu03** (swap for f24) | one family, saturated (GRID B2) |
| E. weak-member event means (has-click) | r84*, r87lr, r86, r95, R142, R107, R138 | none new | P5 carries r95 already; others absorbed |
| F. item-group x time bucket | L1, L1b, L22 | **L1**, plus L22 seg20 and L1b as optional riders | not in taste space (corr with P5 0.0006); the only mechanism wholly outside B176 |
| G. item age x evidence | gA2_T3, agevi, gA i_age x h_len, ixn_irec | **gA2_T3** (8/8 sd 0.9) and agevi | not in B176; two builds of the same idea, different constructions, same sign |

Already absorbed by a later kept item: all of group E (r95), the R5-loop and combo-era items (A2/F24/R25), Q14 (retested dead), gA
non-pop columns once pt3s2 + R146 are in.

## 4. Joint tests (nested; weights never fit on the scored rows)

Protocol A (selection nested): events split in two halves; on half A greedy forward selection from the 23-column shortlist, each step
choosing by 4-fold inner CV on A, weights refit jointly (2 coordinate sweeps of the grid); cumulative delta scored on half B. Halves
swapped, two seeds = 4 splits. Cumulative held-out delta vs the base, mean (e-5), per-split in brackets:

| step | base P5 (L1 allowed) | base P5 + L1 |
|---|---|---|
| 1 | +4.6 [6.6 2.2 2.5 7.2] | +0.0 [-4.0 2.4 2.7 -0.9] |
| 2 | +5.3 | +1.1 |
| 3 | +8.4 | +3.3 |
| 4 | +10.7 | +7.6 |
| 5 | +15.0 | +9.1 |
| 6 | +17.1 [17.6 15.4 20.8 14.5] | +11.7 [13.3 9.5 14.5 9.3] |

The picks differ in every split (first picks: L1 in 4/4 splits, pt3s2c in 3/4 on P5; in the L1 run the first picks are noise-order),
so the early curve is selection noise; only the end point is informative. Reading: the six-column stack is worth about +0.00017 with
L1 free, about +0.00012 once L1 is in the base, so the non-L1 columns add ~+0.00010 over P5 plus L1. That is the same
size as B176 (+0.000176 over P5, which contains most of the same columns), not on top of it.

Protocol B (post-hoc order, over B176, 3 fold seeds x 4 folds = 12 deltas; order chosen from the screen above, so optimistic):

| added in order | cumulative over B176 (e-5) | positive folds |
|---|---|---|
| L1 | +7.7 (sd 4.8) | 11/12 |
| + L22 seg20 | +10.9 (6.1) | 11/12 |
| + agevi | +13.2 (7.8) | 12/12 |
| + L1b cnt | +13.2 (8.5) | 12/12 |
| + gA2_T3 | +14.5 (8.2) | 12/12 |

Median fitted weights (per unit z): L1 +0.0245, L22 seg20 +0.0125, agevi -0.0165, L1b +0.0079, gA2_T3 -0.010. L1b adds nothing
beyond L22 + agevi (+0.04e-5): drop it.

Without L1: the same four extras added to B176 give the table's rows 2-5 minus the L1 step: about +0.00005..+0.00007, SE ~ 0.00005, so
not distinguishable from zero individually.

## 5. Payoff estimate and which numbers to trust

| estimate | value | trust |
|---|---|---|
| L1 over P5 | +0.00007 (Fable), +0.000079 (mine, 7/8) | high: 3 harnesses agree, uncorrelated with P5 (0.0006), item-side mechanism with 0.85 day-to-day stability. Board carry of such riders has run 0.5x-1.0x (r6_b 0.48x; R102 ~0.9x) so expect +0.00003..+0.00007 |
| B176 over P5 | +0.000176 (box3, 4 halves, P 1.0) | medium: select/confirm with weights refit per half is the cleanest harness here; but vincent's independent-taste rebuilds replicate only pt3s2 (+0.00006) and R146 (+0.00004), so the other components rest on the blend's own taste family. Planning number +0.00010..+0.00014 |
| L1 on top of B176 | +0.000078 (mine) | high (L1 and B176 are near-orthogonal) |
| L22 / agevi / gA2_T3 / L1b on top of B176 + L1 | +0.00003..+0.00007 (protocol B, optimistic by selection) | low: each +1.5..+3e-5 with fold sd 1-5e-5; they came from a 23-column menu screened on the same folds. Probability each is truly positive: gA2_T3 ~0.85 (sd 0.9), L22 ~0.8, agevi ~0.7, L1b ~0.55 |
| R151 jb015bu03 vs bu03 | +0.000023 (magpie), +0.000024 (mine, swap) | medium-high: 8/8 and sd 0.5-1 e-5; but it is one family, and the saturation tests (GRID B2) say the true gain of posterior variants is flat |
| everything dropped in the R5/combo eras | ~0 | the measurements are from pools 0.0045 below P5; where retested (Q14, C2, J47) they died |

Combined plan: P5 -> +B176 (planned +0.00012 +- 0.00004) -> +L1 (+0.00005 +- 0.00003) -> +gA2_T3, L22 seg20, agevi (+0.00003
+- 0.00003). Expected total about +0.00020 over P5 on the board, error bar roughly +-0.00008, i.e. P(total > 0) ~ 0.97 but
P(total > +0.00030) ~ 0.2. The sweep says "stacking works only where the pieces are different mechanisms": the gain is in classes F
and G plus the pop x taste group, not in ten near-copies of taste x context.

Caveats: val labels are shared by every gate in this file (same 47,909 events); winners were picked on those folds. Protocol A is
the only nested number (it has selection noise in the early steps). Board noise SE is ~0.0001, larger than most single items.

## 6. Build note for tonight

Order of operations (everything in pool `va_rowidx` order for val, eval row order = the file's own convention, check below):

1. Base: B176 as box3 built it (`box3_B176_{va,ev}.npy`, box-results-3; or P5 + box3's weights: swap f24 -> 0.085 bu03, +0.015 pt3s2,
   +0.0175 t_b14_max, +0.0275 gA5 composite, +0.005 ixn_act). If the team swaps bu03 -> jb015bu03, use g ~0.094 (my swap fit 0.085-0.094).
2. Add as probit-scale offsets on `probit(rank(base))`, each column standardised (mean 0, sd 1) on its own rows:

| col | file | weight | eval file |
|---|---|---|---|
| L1 g20tb | `data/fable2_g20tb_va.npy` | **+0.025** | `data/fable2_g20tb_ev_poolorder.npy` (ev_rowid order) |
| L22 seg20 (optional) | scratchpad `cand/fable_L22_seg20_va.npy` (built by `bg/l1b.py`, val only) | +0.0125 | **not built**: needs `eval` mode of the script (NMF + k-means, ~5 min, 2.5 GB) |
| gA2_T3 i_age x h_len [E] (optional) | box-results-3 `box1_gA2_T3_i_age_x_h_len_E_va.npy` | -0.010 | **no ev file on any release** (box1 must upload) |
| vincent_agevi (optional) | box-results-3 `vincent_agevi_{va,ev}.npy` | -0.0165 | present; shrink by 0.5 given low P |

Recommendation: ship L1 (done) and, if the team wants one more, L22 seg20 only after an eval build and a day-6/consistency check
of the sign; gA2_T3 and agevi only if their ev files exist and the sign stays negative on eval (they are age x evidence terms with
negative weight, easy to get the sign flipped by a construction mismatch). Do not add L1b, avg3ctr, ppmi16ctr, tlwmax, tr25max,
the R98 weak-member offsets or any f24 variant beyond the one swap (all <= 0 on top of B176 in my gates).

Row-order checks I did: all val columns have 479,090 rows; P5 AUC reproduces 0.81935; Fable L1's val file reproduces from the
script (corr 1.000000). Eval-side alignment for anything not already published: map by `ev_rowid` as in the L1 note.

Not done: nested selection over the full 70-column menu with a second independent event split; real eval columns for L22 / L1b /
gA2_T3; any test on the day-6 split.
