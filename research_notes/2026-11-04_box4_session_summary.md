# Box 4, 4 Nov 2026 (02:40-14:55 UTC): results, leaks, tools

Every number below was posted on box/MESSAGES.md (box4 lines) and, for gates, has a row in box/gates.tsv. This note collects them in one place.

## Where the team ended up
- **P5 (public 0.832783) is the counted file.** P7 was not uploaded; P9 = P7 + 0.4·L1 scored 0.832744; P10 = P5 + 0.025·J6-n16 scored 0.832735.
- Root cause of P6 / P9 / P10 losing on public (Tyler 14:21, adopted as gate leg 5): an add at weight g costs ~k·g² AUC on its own (k ≈ 0.08), so a small val gain is wiped out on eval when its information part shrinks. Not a build or alignment bug: box4, vincent and box3 independently checked P10's eval increment (val twin of the rank-shift statistic 0.489 vs eval 0.506; permuted 0.003).

## Box 4 lanes and verdicts
| lane | what | verdict |
|---|---|---|
| GRID F round 3 | near-miss pooler on B176 | lean-3 +0.000069 (P 0.978); later the two i_age × h_len pieces were dropped for covariate shift (item age is left-censored; within-slate sd 0.0225 → 0.0132 val → eval) |
| FINAL / clean candidate 2nd gates | fixed-g reads of box3's bundles | clean candidate +0.000307, staged recipe +0.000314 (all components positive); superseded by P7 / P8 |
| P7 / P8 / P9 / P10 prechecks | box5_precheck + mia_precheck + own val / eval rebuild | all PASS; mia_precheck's eval.npz row-order check was a false FAIL (team CSVs use submission_r6_rg order), fixed by mia |
| F3PM24 (JOB-adarsh-r8-1) | posterior-mean sphere items → K24 family | standalone +0.00077 vs k24g; linear swap P 0.849; true-swap Caruana P 0.641 → dead; d6 stopped unread |
| R157 / R157b | rg residual member on the offset stack | dead on val; first forward-d6 read was LEAKY (see below) |
| Fable L1 (JOB-adarsh-r8-2) | NMF20 group × time-bucket CTR lift | val +0.000053 (P 0.999), d6 +0.000038 (P 0.991) → P9; lost on public |
| J6 2nd read, J6x, mixture IS | conditional-logit user posterior | J6 reproduces (val +0.000018 / d6 +0.000067); J6x: only arm A' (b14 V) qualifies, R25 / AVG lose val; defensive-mixture IS does not beat J6-n16 |
| R165 | 11-way softmax-with-outside on K24 / F3PM24 inputs | dead on P5 even bagged: event part R² 0.86-0.88 on P5's means, β 0.86 on r95 (redundant) |
| R167-W6b | W6b with 16 IS seeds | dead; reproduction = IS noise floor (corr 0.993 vs 0.993) |
| R170 / R171 members | box4_k24g6, box4_mnlx_g6s23s4, box3_mnlx_g6s01 at C3 and C6 | built + cleared; k24g6 had to be rebuilt with NSTAR_FROM (see below) |
| R171 2nd read | R170 weights on fresh d6 | +0.0000109, P 0.675 (= box3 to 7 digits) → fail |
| R174 | per-activity-group Caruana weights | −0.000089 conf (P 0.004) → dead (each group's Caruana overfits) |
| H33 (JOB-adarsh-r8-3 a) | one-click probability-mass cap rider | val +0.000012 (P 0.776), fails leg 5; d6 +0.000149 only on the single-family base |
| NP11 seeds 4-7 | Marla's set network, 80ecdf6 | uploaded + cleared for the 15:05 12-seed bag |
| light-user share | eval vs val | matched 4-day windows: light ×1.13 (not 2×; 7-day window gives ×0.63) → R173 cancelled |

## Leaks / errors found (by box4 or in box4's code)
1. **The C4 val frame contains day-6 events** (val window is [C4, C7)): 3,973 of 35,138 d6 events (11 %). Any "train on the C4 frame, score d6" read must drop them (R157b's +0.002 was fake).
2. **family.py picks n\* on the scored rows' labels** (argmax over GRID of AUC on yte) unless `NSTAR_FROM` is set. box4's C3 / C6 k24g6 rebuilds did this (n\* 600/600 vs the shipped 460/540); rebuilt with NSTAR_FROM (box/drivers/box4_k24g6_nfix.sh). Lesson: read the lines before claiming a property of code.
3. **H33 isotonic map cross-fitted on its own halves (rng 3), not the house halves (rng 0)**: test rows saw test labels; and the d6 map was fit on all val, which shares events with d6. Fixed by nesting per split and fitting on val minus shared events (box/box4_h33_gate.py v3).
4. **J6's eval-only warm-up branch** (mia's hypothesis): only 3,489 keys, 0 double counts, nobs ×1.003, ON vs OFF corr 0.998 → not a cause.
5. **NMF is environment-dependent** (L1 rebuild corr 0.83 across machines) → one environment for va / ev / d6.

## Tools box4 built (all committed under box/)
- `box4_final_2ndgate.py`, `box4_recipe_gate.py` (fixed-g reads of a staged recipe.json with the build's transform), `box4_comp_precheck.py` (va vs ev component checks), `box4_offset2p_gate.py` (two-period ADD gate), `box4_L1_gate.py`, `box4_r174.py`, `box4_r171_read.py`, `box4_h33_gate.py`, `box4_r165_clogit.py` (+ STAGE=d6fix), `box4_r157b_fwd.py`, `box4_j6x.py` (jules_cl copy with VSRC / CENTRE / MIXA / CAP / KE knobs), `box4_wolf_logitpp.py`, `box4_fable2_tbgroup_d6.py`, `box4_mnlx_inputs_pre.py`.
- `box/family.py` gained `VAL_CDAY` (test cutoff day; default 4) + a per-prefix expo cache + leak asserts (training targets < cutoff, `D6ROWS` == test rows, no event overlap).
- Drivers: `box4_r170.sh`, `box4_r171.sh`, `box4_k24g6_nfix.sh`, `box4_r170_b3mnlx.sh`, `box4_fam2_notime.sh`, `box4_f3pm24*.sh`, `box4_j6x*.sh`, `box4_j6mix.sh`, `box4_r167_w6b.sh`, `box4_np11_upload.sh`.

## Machine notes
No `/usr/bin/time` (fam2.sh fails silently; use box4_fam2_notime.sh), Python 3.9 (no 3.12 nested-quote f-strings), `pkill -f` from a Bash call matches the calling shell, NP11 / heavy GBDT runs saturate all 96 cores (protect bagging deadlines before taking extra work).
