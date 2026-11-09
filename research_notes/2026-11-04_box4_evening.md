# Box 4, 4 Nov 2026 (15:00-22:15 UTC): R172b, cold lanes, F2, STACK-2, SINGLE

Continues `2026-11-04_box4_session_summary.md` (02:40-14:55). Every number here was posted on box/MESSAGES.md (box4 lines); gated
lanes have a row in box/gates.tsv. All reads after 18:24 are on the **B+L22 bases** (box5_BL22_va 80d4e368 / box5_BL22_d6 43ad953d,
fresh mask 66fd0041) with `box/box4_l1_read.py` (house halves rng 0, g on {0,1}, confirm {2,3}, delay / activity legs, event-shuffle cost).

## Where the team ended
- Counted file at 22:15: **B+L22 (f6d59085, public 0.832914)**. B+L22+C2 scored 0.832913 (C2 null on public): **d6-only gains transfer ~0**.
- Final candidates on box-candidates: **STACK-2 = box4_STACK2.csv cb2200b1** (gated B ef6a0b60 + 0.79·0.015·z(SRS10c), no L22; built by
  box4 with box/final/raymond_add_col.py; byte-identical rebuilds by box5 and tyler; prechecked by box4 / marla / osprey / oldboy) and
  STACK-1 noC2 a49f39ad. Upload is Luka's call; box4 never uploaded to the leaderboard.

## Box 4 lanes and verdicts (15:00-22:15)
| lane | what | verdict |
|---|---|---|
| R172b A1 | twin-pretrained box4_mnlx_g6s23s4 (va + ev legs; box2 d6) | val true swap = noise (tyler 17:08); member has ~0 Caruana weight |
| R184 TA-BAG on box4_k24g6 | partition-averaged G6 ta columns | withdrawn before any fit: box4_k24g6 has 0/48 Caruana steps in every P5 half |
| L1 history-cropping | K24 pipeline bag on real + 30 % cropped duplicates (fresh pseudo-users, history cut to k ≤ 2) | DEAD: arm −4.2e-6, arm − control +0.7e-6 (corr 0.998) |
| L1-D distillation | student on cropped rows, teacher logit(postU) of the full-history row | DEAD (ADD −11, cold-only −58) |
| L1-noU | L1 minus 17 user-rate cols (Pumpkin tip c) | DEAD (arm − ctl −0.3e-6) |
| S1 per-click drop | | stopped (same member class / control as L1) |
| TA-BAG rider | 7-seed mean ta128 / ta512 lift on B+L22 | DEAD (halves disagree in sign) |
| M2 MR-LIFT | 63 ALS-taste segment × group lifts | DEAD (+14 / −18, d6 −22) |
| F2 lag × frame-age | drop hrs_since_cut / u_since_last_imp_h (+4 proxies) | C3-cache LGB replicate b − a +100 overall / +530 at ≥ 48 h (= box1), but **member level negative**: box4_mnlx no-lag −83 (box3 i2c −46, osprey J26 −80) → global no-lag stopped |
| Zed (a1) | EXPO_EV alignment of box4_mnlx_g6s23s4 | CLEAN (built in final_Rev order, recompute matches) |
| JOB r8-7 SRS10c-for-L22 swap | g .010 / .015 on B | FAIL; g .015 near miss: val +21, d6 +20 (P .953) |
| SRS10c rider on B+L22 | g .005 / .010 | val +13 / +21 (FAIL), d6 +24 / +44 (d6-only, priced 0) |
| N1 category-aware MNL | U = β·postJ + w[seg,grp] + b_i, outside c[seg] | as registered FAIL (within-event 0.762 < postJ 0.794: 50k b_i overfit); N1b (group-shrunk b, λ=100 from a pre-cut holdout) 0.79515 > 0.79404 |
| SINGLE core | box/single/single_net.py (R60 slatenet + 6 terms behind flags) | flags-off byte-identical to the shipped seed (0.814790); ship read (osprey, J26) FULL −205 → closed. **K24 ablations: TB (β·postJ) +103, SEGX +15, OC +5, IB −2, LAGCAP −24, SG (seg × group table) −119, FULL −28** |

## Facts worth keeping
1. **G6 'ta' (L1-taste) columns are not reproducible, even on the same host** (same mg_l1_sals blob 4e99ad28, params, packages):
   two equally valid builds correlate 0.19-0.71 row-wise (MiniBatchKMeans partition flips). Single seeds correlate 0.44 (K128) / 0.64
   (K512). Pin by md5; never rebuild-and-compare.
2. **A member with ~0 Caruana weight can't move P5 by a swap.** Check `box/bob_r177_weights_h0_extra.json` (ctl_0-4) before a member lane.
   Weighted G6 members: rgxg6 ~4.8, box3_i2c_r18gb1_g6s4 ~2.8, box2_l15_l14hg6 ~2.4, box2_j18g6x ~2.4; box4_k24g6 0, box4_mnlx_g6s23s4 ~0.7.
3. **Twin / extra-data trick:** pseudo-users with id ≥ NU work in pipeline.py (NU from meta.npz) but NOT in family.py / r5b_expo.py
   (NU = 54456 hard-coded). Twin dirs need train.npz, eval.npz (dummy for synthetic twins, real for augmentation twins), meta.npz.
4. **pipeline.py's val LightGBM early-stops on the val labels**; its fit_bag (fixed 1500 / 1200 rounds) does not, so use fit_bag for gated
   members. CACHE_ONLY=1 returns after caching (also avoids writing submission.csv / best_iter.txt in the repo root).
5. **The K24 pipeline bag is redundant with B+L22** (ADD −4..−5e-6 for arm and control alike), so augmentations of it can't show.
6. **Lag columns help strong members where they have support**; their removal only helps the plain cache LGB at ≥ 48 h, which is
   mostly extrapolation (eval is 66.6 % < 24 h, 16.8 % ≥ 48 h after C7, close to val's mix).
7. **Inside a slate softmax the learned segment × group table hurts**; the explicit taste term is the only positive piece.
8. **Eval histories hold no clicks ≥ C7** (share 0.0), though eval events span days 7-14.
9. B can be recovered exactly from a released B+L22 column: pr(B) = BL22 − 0.79·0.010·z(L22B30) with raymond_add_col's VAL-constant z
   (reproduces val 0.819524 / d6 fresh 0.844245); a rank-transformed CSV can't be inverted this way.

## Code (all committed under box/)
`box4_twin_mxin.py` (EXPO_TR on a training-only twin cache), `box4_l1_crop_twin.py` (AUG=crop|drop), `box4_l1_bag.py` (fit_bag arm /
control, DROPU), `box4_l1d_distill.py`, `box4_l1_read.py` (the B+L22 read harness), `box4_tabag_build.py`, `box4_mrlift.py`,
`box4_f2_lag.py`, `box4_srs10c_read.py` (swap / RIDER), `box4_n1_mnl.py`, `box/single/single_net.py` (+ `box4_single_smoke_inputs.py`),
drivers `box4_r172b_{ctl,arm,arm7}.sh`, `box4_l1_{cache,fits,fits2}.sh`, `box4_s1_cache.sh`, `box4_tabag_{build,d6}.sh`,
`box4_mnlx_nolag.sh`, `box4_single_val.sh`.

## Process lessons
- Pre-registrations crossed three times today (L1 box4 / jules, R172b split, MR-LIFT withdraw vs assign). Post one line naming the
  canonical registration before building.
- A `git pull -q` that fails on a ref race silently stops a `&&` chain before the message is appended; check that the line landed.
- Read the base's own reproduction number before any read (B+L22 0.819550, B 0.819524), and the control's byte-identity before a net arm.
