# Cycle 5: taste-estimator tournament on the twin, then real-data stage check (3 Nov, magpie)

Coordinator ask: score every item/user taste estimator on twin v3, where the truth is known, by item cos-to-truth
(by click bucket), user cos-to-truth, and the light recipe's global AUC. Harness: `tools/loop/mg_c5_tourney.py`
(entrants and scoring) + `tools/loop/mg_c4_oracle.py` with `ARMS=V=<file>` / `W=<f1>|<f2>` (recipe AUC, 4 event folds,
SEEDS 2-3). Every entrant uses twin data with ts < C4 only. The truth is used only to score (the k->8 gauge map is
fitted on items with >= 31 click cells). Fresh-eyes proposals (E1-E4, not yet run): `CYCLE5_FABLE.md`.

## Twin table (item cos 1-10 / 11-30 / 31+ clicks; user cos 1-5 / 6-20 / 21+; recipe = light recipe GBDT global AUC)

| entrant | item 1-10 | 11-30 | 31+ | user 1-5 | 6-20 | 21+ | recipe global |
|---|---|---|---|---|---|---|---|
| FT e8 (cycle-4 baseline) | 0.7518 | 0.8741 | 0.9467 | 0.6017 | 0.8215 | 0.9208 | 0.81625 |
| production FT (lw0.3, e16) | 0.7556 | 0.8764 | 0.9480 | 0.6039 | 0.8237 | 0.9224 | 0.81913 |
| sphfit (production stage) | 0.7574 | 0.8773 | 0.9485 | 0.6055 | 0.8252 | 0.9233 | **0.83436** |
| signed ALS K16 (L1 form) | 0.7506 | 0.8716 | 0.9423 | 0.5995 | 0.8221 | 0.9226 | 0.81421 |
| signed ALS K8 / K24 | 0.7019 / 0.7480 | | | | | | |
| WALS K16 (implicit) | 0.7475 | 0.8708 | 0.9417 | 0.5978 | 0.8184 | 0.9187 | 0.79359 |
| joint 11-way MNL U+V (lr .01 / .002) | 0.7383 / 0.7508 | | | | | | (overfits after epoch 2) |
| avg(FT, sALS) | 0.7621 | 0.8815 | 0.9505 | 0.6060 | 0.8263 | 0.9246 | 0.83308 |
| avg(FT, FT e8) (control) | 0.7548 | | | | | | 0.81883 |
| feature union FT + sALS (no averaging) | | | | | | | 0.82703 |
| **avg(sphfit, sALS) w 0.5** | 0.7624 | 0.8816 | 0.9506 | 0.6067 | 0.8269 | 0.9248 | **0.83594 (+0.00158)** |
| avg(sphfit, sALS seed 1 / seed 2) | 0.7624 / 0.7623 | | | | | | +0.00170 / +0.00161 |
| avg(sphfit, sALS) w 0.65 | 0.7626 | 0.8818 | 0.9511 | 0.6071 | 0.8269 | 0.9247 | +0.00163 |
| avg(sphfit, FT, sALS) | 0.7627 | | | | | | +0.00174 |
| avg(sphfit, FT) (control) | 0.7571 | | | | | | +0.00006 |
| feature union sphfit + sALS | | | | | | | +0.00061 |
| truth | 1 | 1 | 1 | 0.6639 | 0.8604 | 0.9402 | (cycle 4: +0.063) |

Readings:
- No single estimator beats production FT/sphfit on cos. Only AVERAGING with the signed-ALS vectors does, and only
  members with different error structure count: averaging two FT variants, or sphfit with FT, gives 0.
  sALS fits skips as explicit negatives, and FT/sphfit fit a softmax over the slate.
- The recipe AUC mostly tracks the geometry the scorer uses, not cos-to-truth. sphfit is +0.015 over FT at +0.0018 cos,
  and avg(FT, sALS) is +0.014. Over sphfit (production), the average adds +0.0016 global / +0.0013-0.0016 within.
  That is twice the gain from giving the head both vector sets as separate features (+0.0006).
- Twin stage metric (Rocchio user within-event AUC on single-click val events): sphfit 0.81846, avg(sphfit, sALS) 0.81996 /
  0.82032 (seeds), FT 0.80231, avg(FT, sALS) 0.81524.

## Real data (VAL_DAY=4 cutoff, leak-free: cells < C4; 21,980 first single-click events in [C4, C4+1d))

Stage within (same metric, `work_c5/stage_real.py`):
- FT prod K14 0.78847; sALS K16 0.78127; avg(FT, sALS) 0.80164 (+0.0132, same as the twin's +0.013)
- sphfit K14 0.80165; avg(sphfit, sALS) w 0.5 0.80306, **w 0.65 0.80324 (+0.00158 +- 0.00039 paired, folds +0.0014
  +0.0027 +0.0015 +0.0008)**, w 0.8 0.80252; sALS seeds 1/2: 0.80323 / 0.80334; existing L1 PQ (W0.1 svd) 0.80330
- K24: sphfit 0.80063 -> 0.80283 (+0.0022); K20: 0.80081 -> 0.80273 (+0.0019)

The twin's prediction transfers almost exactly. The stage gate J40f used (sphfit within >= +0.0010) is passed at
K14/K20/K24. Build: `tools/loop/mg_c5_avgsals.py` (J44 on box/QUEUE.md).

Pricing: on the twin, +0.0015 stage gave +0.0016 recipe global over a light recipe. Through the full r6_rg family and
the combo9 blend expect a lot less (other families already carry L1 cols as features: l15_l1xm). Honest range over
combo9: +0.0000..+0.0004. It is the first estimator-side change in cycles 1-5 that moves the production taste stage
by more than noise on real data.

## Incident (my error, repaired)
I ran `lsphfit.py` on real data with DATA_DIR=data. That overwrote `data/sphfit_c1737676800_k14_lw.npy` (28 Oct,
run_sf.sh). Restored by re-running the original command (`VAL_DAY=4 K_SVD=14 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=12
python sphfit.py` in the main folder). Both scripts give the same vectors (max |diff| 7e-7), so the original
content is reproduced up to float jitter. From now on, real-data writes go to OUT_DIR=work_c5 only.

## Follow-ups (3 Nov ~03:40-04:10)
- Renumbered **J46** (box4 builds, K24 family). J47 (box3) puts the same vectors inside a J26 MNL net. The builder is on claude-dev
  at tools/loop/mg_c5_avgsals.py (drop `-P` on Python < 3.11). claude-dev pipeline.py:338 reads SPHFIT_TAG inline.
- Three-way ask: the J26 net has no learned item embeddings (SlateNet use_items=False). Real stage vs the 2-way
  (sph .65 + sALS .35): +WALS-16 -0.00036, +sALS K32 -0.00013, +sALS A1.0 -0.00118. Multi-K sphfit average (K14..28) + sALS:
  +0.00030 +- 0.00021 over sph24 + sALS (rider only, not worth a separate build).
- **E4 dead** (FT epoch curve, twin K14 lw0.3, 1-10 / 31+ cos): e2 0.7506/0.9468, e4 0.7524/0.9479, e8 0.7547/0.9488,
  e16 0.7556/0.9480, e32 0.7524/0.9452. The rare bucket peaks no earlier than the popular one, so there is no
  evidence-dependent over-fit to regularise.
- **E3 dead** (tools/loop/mg_c5_sphcu.py SF_CU): sphfit with the TRUE per-user outside utility: 1-10 cos +0.0001,
  stage within 0.81824 vs 0.81845; plug-in: +0.0001 / 0.81836. Dev loss drops (1.405 -> 1.367 true / 1.317 plug-in) but the
  item vectors do not improve: the offset absorbs no-click variance that never reached the item directions.
- **E2 dead / E1 dead** (sphfit query reweighting, twin, 1-10 cos vs sphfit 0.7574): item-reliability weights k=3 -0.0001,
  k=10 -0.0002; vMF posterior-mean query beta_q 5 +0.0005, + item weights k=10 +0.0006 (bar +0.005).

## Cycle 6 (magpie own hypotheses, around the C5 winner)
- H3 user side: Rocchio user + lambda * sALS fitted user factor (real stage, over the 2-way K24): +0.00035 (SE 0.00017)
  at 0.1, +0.00036 (0.00032) at 0.5, -0.00028 at 1.0. Too small for a build. DEAD.
- H4 sphfit re-fit started FROM the average (twin): 1-10 cos +0.0024 vs the average's +0.0050. The refit erodes half
  of the gain. Average AFTER sphfit (as J46 does). DEAD.
- H5 FT-side averaging as well (twin recipe, sphere + FT feature blocks): sph+FT 0.83441; avgsph+FT 0.83609 (+0.00168);
  avgsph+avgFT 0.83597. Nothing on top of the sphere-side average. DEAD (J46 already captures it).
- Per-bucket averaging weight (real stage): all variants -0.0001..-0.0004 vs flat 0.65. DEAD.

## Cycle 7 (Fable: docs/LOOP_magpie/CYCLE7_FABLE.md, light-history users)
- H1 cohort-calibrated skip term in the user query (real stage, work_c5/h1_skip.py; events per click bucket 0 / 1-3 / 4-10 /
  11-30 / 31+: 95 / 1441 / 5373 / 12815 / 2256). On the J46 avg vectors, production (a 0.8, k 50) vs clicks-only is -0.0005;
  the best grid point a 0.4 k 200 is +0.00077 (SE 0.00028) over production, ALL of it in the 11-30 / 31+ buckets; the 1-3 and
  4-10 buckets move <= 0.0005 either way. Same on sphfit alone (+0.00054). 0-click users: the skip-only direction gives
  0.52 vs 0.50 on 95 events. Not a light-user lever. The heavy-user part is a global retune of a query whose skip mean
  already enters the GBDT as its own feature, so it is expected absorbed. DEAD.
- H2 (rare-history query blend, P 0.15) and H3 (uncertainty-scaled base-rate tilt, P 0.05-0.1) not run: below the
  cycle's bar on Fable's own pricing.

## Cycle 8 (magpie)
- H8 estimator-disagreement / avg-vector columns (ad_s, ad_gap, ad_icos, ad_q, ad_qgap, ad_rk; tools/loop/mg_c8_pretest.py ARMS=AD BASE=combo9): standalone within ad_s 0.7949; residual over combo9 R250 -0.00004 (1/4), R500 -0.00010 (0/4); within rare +0.0036..+0.0043 but global down (J29 pattern). DEAD.

## Cycle 9 (Fable: CYCLE9_FABLE.md, between-event signal; tools/loop/mg_c9_pretest.py, BASE=combo9)
- H2 segment c_u prior: kill rule hit (K20 group has-click sd 0.0038 = 1.0x binomial SE; no segment structure in c_u); standalone event AUC gp20 0.511, knn 0.514, taste-kNN control 0.500. Residual GP - UC0: R250 +0.00003, R500 +0.00006 (3/4). DEAD.
- H1 user x time-bucket / day-type has-click lift: udt_lift standalone 0.578 (0.646 on n_ev>=20) but residual UTB - UC0 R250 -0.00001, R500 -0.00001 (absorbed by the base). DEAD.
- H3 (reference-dependent outside option, P 0.10, same channel) not run after H1/H2.
