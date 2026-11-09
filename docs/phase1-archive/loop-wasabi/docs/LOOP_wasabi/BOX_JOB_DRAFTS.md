# loop-wasabi BOX_JOBS drafts (for the coordinator to post to `agent-exchange/BOX_JOBS.md` on `main`)

Written by the blender, 2 Nov. Fill `<COMMIT>` after committing `loop-wasabi`, set the posting time, then append
both entries as they stand. Both scripts were run end to end on the synthetic twin (`make_synth.py --users 1500
--items 1000` → `convert.py`; a fake pool for the alignment step). On the twin, the unset default reproduces the old
cache byte for byte, and TARGET_END=split takes the train rows from 85,490 to 159,510 (×1.87). The two jobs are
independent. If the box runs job 2 in the same tree after job 1, job 2 reuses the day 1–4 fits and adds a same-box
day-4 reference.

Resource figures:
- **Measured** on our machine at day 4: build_ft 1.2 GB working set (2.5 GB commit), 75 s; sphere_fit 1.5 GB (2.9 GB
  commit), 100 s.
- **From Adarsh's runs:** the tsn24 day-4 cache peaks at 6.6 GB and takes about 1 h; the q28 bag needs about 3.5 GB
  and 35 min.
- **Our estimates:** the larger caches scale with train rows.

```
## JOB-wasabi-1 [OPEN] Q30 TARGET_END=split: tsn24 day-4 cache + q28 g-arm bag, arm vs control (+ gate)
- from: loop-wasabi · posted: <YYYY-MM-DD HH:MM>
- code: loop-wasabi@<COMMIT> (`box/wasabi_job1.sh`, `box/wasabi_align.py`, `box/peak.py`; pipeline.py TARGET_END)
- what: at each training cutoff c the tsn24 GBDT trains on every event in [c, end of split) (features as of c +
  the event's own pre-event history, its own label) instead of [c, c + 1 day). Expected ~1.6-1.9x train rows. The
  q28 g-arm (tsfx24g) bag is rebuilt on both caches; the arm runs at fixed rounds n*_ctl x (rows ratio)^0.5.
  Pass: arm - control >= +0.0002 with CI > 0, no loss in delay 0-24 h, and the gate below.
- run (repo root; POOL = the box's copy of Adarsh's pool):
  export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz
  mkdir -p box_out && NT=16 nohup bash box/wasabi_job1.sh > box_out/wasabi_job1.out 2>&1 &
  (steps: ft + sphere fits days 1-4 in parallel -> control and arm caches in parallel -> q28 control -> q28 arm ->
  pool alignment. Every step skips if its output exists, so a rerun resumes.) Then gate both, from the box repo root:
  python box/gate.py gate --name wasabi_tsfx24g_ctl --val box_out/wasabi_job1/va_wasabi_tsfx24g_ctl.npy --val-rows box_out/wasabi_job1/wasabi_Rva.npy
  python box/gate.py gate --name wasabi_tsfx24g_q30 --val box_out/wasabi_job1/va_wasabi_tsfx24g_q30.npy --val-rows box_out/wasabi_job1/wasabi_Rva.npy
  Please run box/gate.py against the r6_rg pool for job 1's arm vs control (both lines above) and post both fold
  lines; the arm's gain over the pool must beat the control's.
- needs: data/{train,eval,meta}.npz + the r6_rg pool npz. No caches: the job builds data/ft_c*_k24_*w0.5s1t0.npz,
  data/sphfit_c*_k24_prod.npy (days 1-4), data/spec/wctl24_* and data/spec/wq30_24_* itself.
- outputs (box_out/wasabi_job1/): va_wasabi_tsfx24g_ctl.npy, va_wasabi_tsfx24g_q30.npy (479,090 rows, pool
  va_rowidx order), wasabi_Rva.npy (= va_rowidx), r6_wctl24_nstar.json, r6_wq30x24_nstar.json, all *.log and
  wasabi_job1.out. Please upload the va files, the jsons and the logs to box-results. The key lines are in align.log:
  the control's Spearman vs the pool's va_tsfx24g (sanity >= 0.99: if it FAILs, the rebuild differs from Adarsh's;
  report it and don't gate), and arm vs control with 200-draw event-bootstrap CI and the delay-cohort split.
- resources: peak RSS per process: ft/sphfit about 1.5-3 GB (x4 in parallel); control cache about 6.6 GB; arm cache
  about 11-13 GB (6.6 GB x the rows ratio), with both caches in parallel, so about 20 GB at once; q28 control
  about 3.5 GB, q28 arm about 6 GB. NT=16 threads per process (2 at once at most). About 3-4 h in all: fits 10 min,
  caches 1-1.5 h, q28 control 35 min, q28 arm 1-1.5 h (more rows, NMAX x1.37).
- not yet: eval files. If the gate passes, the final-mode build (27 Jan cutoff, TARGET_END=split) follows as
  JOB-wasabi-3.
- leak check: every row's features are built by pipeline.build(c, ...) from labels/impressions with r_ts < c and
  click-log entries < c, plus the row's own history (h_ts < its own e_ts); its label is its own click. That is the
  same rule as TARGETS=all; only the event window grows. q28's exposure/Q23 columns use impressions < c plus the
  first target slate only, as before.

## JOB-wasabi-2 [OPEN] Q17: Q11 exposure family vs control at VAL_DAY=6 (day-6 tsn24 cache)
- from: loop-wasabi · posted: <YYYY-MM-DD HH:MM>
- code: loop-wasabi@<COMMIT> (`box/wasabi_job2.sh`; r5b_q11_family.py / r6_q28_family.py VAL_DAY env)
- what: is the exposure family's gain bigger at eval volume? It rebuilds the tsn24 cache at VAL_DAY=6 (training
  cutoffs days 1-5) and runs r5b_q11_family.py with its control arm there. It reports expo vs control at day 6,
  against day 4's +0.00175 (Adarsh). Decision item: no gate. The day-6 bags feed our Q24 follow-up.
- run (repo root): mkdir -p box_out && NT=16 nohup bash box/wasabi_job2.sh > box_out/wasabi_job2.out 2>&1 &
  (ft + sphere fits days 1-6 in parallel, skipping existing ones -> day-6 cache -> q11 day 6. If job 1's
  data/spec/wctl24_* is present, q11 also runs at day 4 on it in parallel, for a same-box reference. Resumable.)
- needs: data/{train,eval,meta}.npz only. Builds data/ft_*, data/sphfit_* (days 1-6), data/spec/pt2d6tsn24_*.
- outputs (box_out/wasabi_job2/): q11_d6.log (key line `expo vs control bag: +x [lo, hi]`), q11_d4.log if run,
  val_d6tsn24.log, all logs, and bags/pt2d6tsx24{e,c}_{pva_bag,Rva,yva}.npy (day-6 val rows, our own row format:
  train-row indices, 10 per event). Please upload the logs and bags/ to box-results.
- resources: ft/sphfit about 1.5-3 GB each (x6 in parallel); day-6 cache about 11-12 GB (about 1.7x day 4's train
  rows); q11 day 6 about 5-7 GB (8 full-round models: 2 configs x 2 seeds x expo/control); q11 day 4 about 3-4 GB.
  NT=16 per process. About 3.5-4 h: fits 15 min, cache 1.5-2 h, q11 day 6 1.5-2 h.
- leak check: same as production TARGETS=all: features as of each training cutoff c (labels and impressions
  < c), plus the row's own history; exposure columns from impressions < c plus the row's own slate; the val
  cutoff is day 6 (c_te = T0 + 6 days), so no val label enters training.
```
