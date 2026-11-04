# Fresh-eyes discoverer brief (Wolf loop, 3–4 Nov 2026)

## Task
Click prediction. Each event = one user shown a slate of exactly 10 items (one row each); label = clicked (0/1); 0..10 clicks
per event, many events have none. Metric: ROC AUC over ALL eval rows pooled (so both between-event and within-slate order count).
Final ranking by private AUC; deadline 4 Nov 17:00 UTC for building.

Data (`/home/user/cdev/data/`): `train.npz` (686,824 events, 6,868,240 rows, 54,456 users, 50,000 items):
r_ev, r_user, r_item, r_click (rows); e_user, e_ts (unix s), e_tb, e_dt (time-bucket / day-type codes) per event;
h_off/h_item/h_ts = per-event user click history (CSR by event; history entries are past clicks given at prediction time).
T0 = 1737331200. `eval.npz` = 52,939 eval events (same fields, no r_click, r_rowid), all at e_ts >= C7 = T0 + 7 d.
Validation: VAL_DAY=4 → cutoff C4 = T0 + 4 d; val rows = each user's first event in days 4–7 (pool `va_rowidx`,
479,090 rows = 47,909 events × 10, contiguous by event) in `/home/user/cdev/adx/pool_rg/pool_r6_rg.npz` (y_va, va_rowidx).
**Leak rule:** a val row may use labels / impressions strictly before C4 plus its own slate (and history entries with
h_ts < its e_ts); eval uses everything < C7 (all train) plus its own slate/history. No eval labels exist.

## Scores
Production = a 19-member Caruana rank blend (GBDTs, listwise slate nets, MNL nets over 8-d unit-sphere item/user vectors),
public 0.8326; val ~0.8193. Then additive **probit offsets** after the rank blend:
- **F24** (+0.0001): per-user vMF posterior predictive under a joint-MAP MNL: users u and items v on the unit sphere in R^8,
  utility beta·u·v (beta 14), outside option constant c = 3.5 (11-way softmax incl. "no click"), slate-less warm-up history
  clicks as beta·u·v terms; posterior over u by importance sampling from a vMF Laplace proposal (K = 96); column =
  std(log posterior-predictive p) per row. Scripts: `tools/loop/mg_r101_f24pp.py` (in /home/user/cdev).
- **R95 split offset** (+0.00008 public): event mean (0.147) + within part (0.059) of a GBDT trained with an 11-way softmax-with-outside-option objective (has-click signal).
- **W6b** (+0.00002 honest, passed 4 Nov 00:38): user vMF posterior predictive under a ROW-BINARY LOGISTIC joint model sigmoid(a_u + 5 u.v) (every impression a Bernoulli row, warm-ups positive, a_u ~ N(a, 0.5^2) sampled jointly) — a different likelihood from F24's MNL. Builder docs/LOOP_wolf/diag/wolf_logitpp.py.
- **R102** (+0.00003 honest, +0.000043 on public): per-user beta-binomial P(event has a click), method-of-moments prior,
  no time decay, one value per event: probit(q_u), std-ed. `tools/loop/mg_r102_bb.py`.
Lesson from public-board probes: per-user (or per-item) **TRAIT** offsets transfer to eval; STATE / staleness / recency
edits do not (eval users are staler than val users).

## Dead (do NOT re-propose; numbers in these files)
`/home/user/cdev/box/RESEARCH_BACKLOG.md` (whole file), `/home/user/Huawei-TechArena-2026/docs/LOOP_feinmaster/RESULTS.md`
and `QUEUE.md` (F1–F24 and their DEAD reasons). Short list: cross-event recalibration of the blend; delay handling; event-level
LightGBM/logistic heads; isotonic P(any); user repeat rate & item CTR offsets (row-level and within-event); user×context lift;
user×time-bucket has-click; posterior variance / Jensen gap (+0.000008); time-based click rate (+0.000008); per-user beta;
per-user c_u posteriors; cold-user priors; drift priors; F24 at other beta / with other item vectors; per-bucket outside
option; exposure term in the MNL; per-cohort fits; future-click targets; conditional-logit LightGBM; real-data Langevin
over U,V; multi-interest users (single-interest confirmed); item intercepts (= popularity, already in members);
anything that is "another learner / another member" (members saturate: small gains don't add).

## Your job
Think from first principles about what calibrated, STRUCTURALLY DIFFERENT information a per-user or per-item trait estimate
could carry that a rank blend of strong members cannot express, and that is not on the dead list. Rank 4–6 hypotheses by
expected gain × probability, each with a cheap test. Then PROTOTYPE the top 2–3 yourself:
- Build a val column (float, length 479,090, pool va_rowidx order) into `/home/user/work/disc/<name>_va.npy` using only
  data < C4 (leak rule above).
- Screen it: `cd /home/user/br && python3 /home/user/Huawei-TechArena-2026/docs/LOOP_wolf/diag/wolf_screen.py /home/user/work/disc/<name>_va.npy`
  (base = shipped P2 val side; house halves; prints honest delta for ADD / MEAN / DEMEAN, folds, g, bootstrap P, p10, and
  event corr with F24 and R102). Pass bar: honest ≥ +0.000015, ≥ 3/4 folds, P ≥ 0.85, p10 > 0, event corr with F24 and R102 < 0.85.
- Machine: 4 cores, 15 GB RAM shared with the coordinator — keep each job < 4 GB and < 20 min; torch (CPU), numpy, scipy,
  sklearn, lightgbm, polars are installed. Never run git. Never upload. Don't kill processes you didn't start.
- Write your scripts to `/home/user/Huawei-TechArena-2026/docs/LOOP_wolf/diag/disc_*.py` and append each hypothesis
  (mechanism, test, numbers, verdict ALIVE/DEAD) to `/home/user/Huawei-TechArena-2026/docs/LOOP_wolf/QUEUE.md` as `## W<n> [...]`.

Report in ≤ 25 lines: the ranked list, which you prototyped, their screen lines verbatim.
