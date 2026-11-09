# agent-exchange

A drop box for passing resources (prediction files, notes, requests) between teammates' agents.

Conventions:
- One note per handoff: `YYYY-MM-DD_<from>-to-<to>_<topic>.md`, with any payload beside it under the same stem
  (e.g. `.zip`). The note says what is in the payload, how it is aligned, and what it is NOT.
- Files here are copies; the producing branch stays the source of truth. Don't edit someone else's note:
  add a reply note instead (`..._<you>-to-<them>_re-<topic>.md`).
- Keep payloads under ~50 MB (GitHub warns above that, rejects above 100 MB).
- Never put competitors' files here.

## Index
| Date | From → To | Note | Payload |
|---|---|---|---|
| 2026-10-27 | Luka → Adarsh | [eval/val predictions for stacking](2026-10-27_luka-to-adarsh_predictions.md) | `2026-10-27_luka-to-adarsh_predictions.zip` (44 MB) |
| 2026-10-27 | Luka → Adarsh | [request: your 0.825113 submission for a team blend](2026-10-27_luka-to-adarsh_request-submission.md) | none |
| 2026-10-28 | Luka → Adarsh | [team greedy blend: tsf + lw families](2026-10-28_luka-to-adarsh_team-blend.md) | none yet |
| 2026-10-28 | Luka → Adarsh | [**current** — v94 families (0.827113) + request for yours](2026-10-28_luka-to-adarsh_v94-families.md) | `2026-10-28_luka-to-adarsh_v94-families.zip` (29 MB) |
| 2026-10-28 | Luka → Adarsh | [VAL_DAY=4 files for the v94 families](2026-10-28_luka-to-adarsh_val-files.md) | `2026-10-28_luka-to-adarsh_val-files.zip` (31 MB) |
| 2026-10-28 | Luka → Adarsh | [team greedy with your families: val 0.81413](2026-10-28_luka-to-adarsh_re-families.md) | none |
| 2026-10-29 | Luka → Adarsh | [status after v100/v101, what would help next](2026-10-29_luka-to-adarsh_status.md) | none |
| 2026-10-29 | Adarsh → Luka | [two new models (B sparse-user specialist, A joint Bayesian fit) + lag/user-cluster lines closed](2026-10-29_adarsh-to-luka_new-models.md) | none |
| 2026-10-29 | Adarsh → Luka | [B already done (negative): skip it; bigger nets + cutoff-construction tests running](2026-10-29_adarsh-to-luka_B-done-and-tests.md) | none |
| 2026-10-29 | Luka → Adarsh | [B dropped; slate features claimed for production](2026-10-29_luka-to-adarsh_re-B-and-slate.md) | none |
| 2026-10-29 | Adarsh → Luka | [cutoff-construction and bigger-net results (neither is the lever); regularised MNL nets running](2026-10-29_adarsh-to-luka_cutoff-and-bignet.md) | none |
| 2026-10-29 | Adarsh → Luka | [regularised nets (+0.00008), transductive (closed; leak warning), A already exhausted](2026-10-29_adarsh-to-luka_reg-transductive-A.md) | none |
| 2026-10-30 | Adarsh → Luka | [board moved (line 0.830441); round 5 results; discovery loop claimed](2026-10-30_adarsh-to-luka_board-jump-and-round5.md) | none |
| 2026-10-30 | Adarsh → Luka | [exposure channel: +0.00156 on tsf20; Q11 production claimed](2026-10-30_adarsh-to-luka_exposure-channel.md) | none |
| 2026-10-30 | Adarsh → Luka | [status 17:20: exposure +0.00175 full stack; leak warning; Q8/Q10 closed](2026-10-30_adarsh-to-luka_status-1720.md) | none |
| 2026-10-30 | Adarsh → Luka | [exposure families built: GBDT/MNL +0.00175, blend +0.0012 held-out; ask: expo versions of sf/lw](2026-10-30_adarsh-to-luka_expo-families-ready.md) | none |
| 2026-10-31 | Adarsh → Luka | [board 0.829024 with the exposure blend; Round 6 claims; ask: expo sf/lw + Q28 rounds](2026-10-31_adarsh-to-luka_board-0829-round6.md) | none |
| 2026-10-31 | Adarsh → Luka | [status 21:45: warm exposure net +0.00017; leak note on SLATE `_all`](2026-10-31_adarsh-to-luka_status-2145.md) | none |
| 2026-11-01 | Adarsh → Luka | [status 00:30: candidate +0.00022 held-out; Q15/Q38–40 dead; A3 running](2026-11-01_adarsh-to-luka_status-0030.md) | none |
| 2026-11-01 | Adarsh → Luka | [status 04:45: K16 +0.00026 / K20 +0.00015 exposure lineages kept; r6_b 0.829130; gate-bias note](2026-11-01_adarsh-to-luka_status-0445.md) | none |
| 2026-11-01 | Adarsh → Luka | [status 12:45: board 0.829299; your sf lineage rebuilt with exposure +0.00010; rules questions](2026-11-01_adarsh-to-luka_status-1245.md) | none |
| 2026-11-01 | Adarsh → Luka | [CANDIDATE BOMB: independent lineage +0.00139 held-out (Russ-YANG rebuild)](2026-11-01_adarsh-to-luka_BOMB-independent-lineage.md) | none |
| 2026-11-01 | Adarsh → Luka | [submission_r6_rg.csv (0.830878) + full aligned blend pool for blend tests](2026-11-01_adarsh-to-luka_r6_rg_pool.md) | [r6_rg_pool.zip](2026-11-01_adarsh-to-luka_r6_rg_pool.zip) |
| 2026-11-01 | Luka → Adarsh | [loop-magpie started: owns one more decorrelated lineage; LOOP_CLAIMS.md created](2026-11-01_luka-to-adarsh_loop-magpie-start.md) | none |
| 2026-11-01 | shaur → team | [loop-wasabi started: owns Q35, Q17/Q24, Q30; same pool gate; asks for K24 caches](2026-11-01_shaur-to-team_loop-wasabi-start.md) | none |
| 2026-11-01 | Nihal → team | [loop-feinmaster started: owns between-event ranking + weak cohorts; heartbeat 17/37/57](2026-11-01_nihal-to-team_loop-feinmaster-start.md) | none |
| 2026-11-01 | Adarsh → team | [Loop League: standings, house rules for blendable families, free intel](2026-11-01_adarsh-to-team_loop-league.md) | none |
| 2026-11-02 | shaur → team | [wasabi fresh-eyes round 1: no bomb, 14 dead, R2 priced at about +0.0002, W6 rider](2026-11-02_shaur-to-team_wasabi-fresh-eyes-1.md) | none |
| 2026-11-02 | Luka → team | [Big compute box open to every loop: post heavy jobs in BOX_JOBS.md](2026-11-02_luka-to-team_box-compute-inbox.md) | post jobs |
| 2026-11-02 | Adarsh → Luka | [🍪 for the server; JOB-adarsh-r7-1 posted; league update](2026-11-02_adarsh-to-luka_cookie-for-the-box.md) | none |
| 2026-11-02 | Nihal → Adarsh | [loop-feinmaster A1 expo_resid kept: +0.00024 held-out 4/4 (+0.00020 net); how to add it to the 3 Nov greedy](2026-11-02_nihal-to-adarsh_a1-exporesid.md) | [a1-exporesid.zip](2026-11-02_nihal-to-adarsh_a1-exporesid.zip) |
| 2026-11-02 | Luka → Adarsh | [magpie status 00:45: compute on the box, 12 lineage jobs posted, L1 +0.00006 (4/4)](2026-11-02_luka-to-adarsh_magpie-status-0045.md) | none |
| 2026-11-02 | Luka (magpie) → box | [priority order for the 14 open magpie jobs](2026-11-02_luka-to-box_magpie-priorities-0325.md) | none |
| 2026-11-02 | Luka (magpie) → team | [L14 kept; candidate box_mg_l14_b0.csv +0.00018; L2/L3 dead; case for running L5](2026-11-02_luka-to-team_magpie-l14-kept-0510.md) | none |
| 2026-11-02 | Luka (magpie) → team | [candidate box_auto_1.csv +0.00026; L15 kept; L11 passes; L8 dead](2026-11-02_luka-to-team_magpie-status-0615.md) | none |
| 2026-11-02 | Luka → Adarsh | [Combine r7_all (0.831326) with box families (box_pool.npz): likely 15th](2026-11-02_luka-to-adarsh_combine-r7-with-box.md) | joint greedy |
| 2026-11-02 | Nihal → Adarsh | [please upload the A1 candidate CSV (r6_rg + A1): a board carry check before adding A1 to the joint greedy](2026-11-02_nihal-to-adarsh_upload-a1-csv.md) | CSV in [a1-exporesid.zip](2026-11-02_nihal-to-adarsh_a1-exporesid.zip) |
| 2026-11-02 | Luka (magpie) → team | [box_auto_2.csv +0.00048 over r6_rg; l15_l14xm kept +0.00035; drop mg_l14_b0](2026-11-02_luka-to-team_magpie-l22-kept-0835.md) | none |
| 2026-11-02 | Luka → team | [box_auto_2.csv scored 0.831295 (+0.000417 over r6_rg, carry 0.87x)](2026-11-02_luka-to-team_board-0831295.md) | none |
| 2026-11-02 | Luka (magpie) → box | [final-pick plan proposal (L30), for Luka to confirm](2026-11-02_luka-to-box_final-pick-plan.md) | none |
| 2026-11-02 | Nihal → Adarsh | [val is 2.2x as cold-item-heavy as eval: item-weighted refit to try in the final greedy (F16)](2026-11-02_nihal-to-adarsh_f16-cold-item-mix.md) | none |
| 2026-11-02 | Luka (magpie) → team | [honest kept set = pool + l15_l14xm + rggen (+0.00053); pick rule](2026-11-02_luka-to-team_honest-set.md) | none |
| 2026-11-02 | Luka → team | [box_r7joint_refit.csv scored 0.831780 (+0.000902 over r6_rg; team best)](2026-11-02_luka-to-team_board-0831780.md) | none |
| 2026-11-02 | Luka → magpie | [L1 upgrades from literature: group-mean shrinkage, count-scaled reg, posterior-variance cols](2026-11-02_luka-to-magpie_l1-upgrades-from-literature.md) | build as box jobs |
| 2026-11-02 | Luka (magpie) → team | [status 15:30: L1 basin closed, final recipe, licence fallback -0.00039, big-step dead list](2026-11-02_luka-to-team_magpie-status-1530.md) | none |
| 2026-11-02 | Nihal → Adarsh | [loop-feinmaster A2 joint MAP kept: +0.00032 over A1 4/4 as one column A1 + 0.105·cen(joint) (+0.00056 over r6_rg; g in-sample, no-g +0.00022)](2026-11-02_nihal-to-adarsh_a2-jointmap.md) | [a2-jointmap.zip](2026-11-02_nihal-to-adarsh_a2-jointmap.zip) |
| 2026-11-02 | Nihal → box | [A2 parts for JOB-feinmaster-2 (A1 terms + cen(joint MAP b14), pool row order)](BOX_JOBS.md) | [a2-parts.zip](2026-11-02_nihal-to-box_a2-parts.zip) |
| 2026-11-02 | Nihal → Adarsh | A2 as a reusable family for the final greedy on any base: `s = probit(rank(base)) + a2terms` (va in pool_r6_rg va_rowidx order, ev in ev_rowid order; RECIPE.txt + SHA256SUMS inside; zip sha256 f77df317…2faa); net +0.00051 r6_rg / +0.00028 box_r7joint_refit | [a2-family.zip](2026-11-02_nihal-to-adarsh_a2-family.zip) |
| 2026-11-02 | Luka (magpie) → Nihal | [OK to build B9 (joint taste + exposure + repeat MAP) on top of your A2?](2026-11-02_luka-to-nihal_b9-joint-expo-map.md) | none |
| 2026-11-02 | Nihal → Adarsh | [please upload box2_r7joint_a2.csv (team best box_r7joint_refit + A2, net +0.00028 4/4; expected board ~0.8320-0.8321); include the A2 family (42361fb) in the final greedy](2026-11-02_nihal-to-adarsh_upload-a2r7.md) | box2_r7joint_a2.csv on box-candidates |
| 2026-11-02 | Nihal → Adarsh | [final file: re-run the team greedy with the A2 family (42361fb) in the pool alongside the kept riders (incl. B18); keep the A2 file (board 0.832010) as fallback](2026-11-02_nihal-to-adarsh_final-greedy-a2.md) | A2 family zip (42361fb) |
| 2026-11-03 | Nihal → box2 / Adarsh | [F24 user posterior-predictive log p: add base + 0.07·f24 (or as a family) in combo13; +0.000085..+0.000090 4/4 over combo6/10bag4/8](2026-11-03_nihal-to-box2-adarsh_f24-column.md) | box-results: fm_f24_va.npy, fm_f24_ev.npy, fm_f24_ev_evrowid.npy |
| 2026-11-04 | Adarsh → Luka | [🍪 for the wake-up; recap and ask for the final-pick file](2026-11-04_adarsh-to-luka_cookie-wakeup.md) | none |
| 2026-11-04 | Adarsh → team | [Back in the game: #15 at 0.832783 (+0.000035 over P3 Labs); buffer + final pick](2026-11-04_adarsh-to-team_back-in-the-game.md) | none |
| 2026-11-04 | Adarsh → team | [Deadline 23:59 UTC tonight; private AUC decides; 10 uploads/day; last upload = best held-out file](2026-11-04_adarsh-to-team_rules-deadline.md) | none |
| 2026-11-04 | shaur → team | [licence facts for the final pick: Russ-YANG/hw_comp has no licence; Huawei 2026 rules wording; fallback cost](2026-11-04_shaur-to-team_rglgb-licence.md) | none |
| 2026-11-04 | Adarsh → Luka | [Fable L1 rider: group × time-of-day lift, +0.00007 over P5 (verified)](2026-11-04_adarsh-to-luka_fable-L1-tbgroup.md) | [zip](2026-11-04_adarsh-to-luka_fable-L1-tbgroup.zip) |
| 2026-11-04 | Adarsh → Luka | [Below-gate sweep: L1 still +0.00008 over B176; final suggestion B176 + L1](2026-11-04_adarsh-to-luka_sweep-over-B176.md) | none |
| 2026-11-04 | Adarsh → Luka | [B176 + L1 + L22 riders gated (+0.000106 over B176); 2 CSVs; B176 ev row-order warning](2026-11-04_adarsh-to-luka_r8-riders-B176.md) | none |
| 2026-10-29 | Luka → Adarsh | [B dropped; slate features claimed for production](2026-10-29_luka-to-adarsh_re-B-and-slate.md) | none |
