# CYCLE 5 / Fable (magpie-fresh-eyes, 3 Nov 2026): taste-estimator TOURNAMENT on the calibrated twin v3

Read-only cycle (no Python, no git writes). Inputs: CYCLE4_ORACLE.md + `work_c4/*.log`, `tools/loop/mg_c4_oracle.py`,
`mg_c4_twin3*.py`, `softmax_ft.py` / `pipeline.get_ft_log` (Luka's FT_LOGW lineage), `origin/claude-dev:sphfit.py`,
`mg_l14_sph.py`, `mg_l7_bpmf.py`, `mg_l23_qavg.py`, `mg_b9_jointexpo.py`, `origin/loop-feinmaster:fm_a2_joint.py`,
`origin/claude-dev:box/rgw16_frames.py`, J40_REAUDIT.md (dead lists), F4 round-4 note (EB priors), RESEARCH_LOG.md.

## 0. Summary
- The oracle says ~95 % of the twin's loss is taste estimation (true V +0.063, true U +0.060). At fixed data an estimator
  can only gain by (i) weighting observations by their information, (ii) using the right likelihood for the no-click
  events, (iii) evidence-calibrated regularisation. Every dead item on the list is a different prior, a different
  factorisation basin, or a different K; none of them touches (i) or (iii), and (ii) was tried only with a constant or a
  freely fitted c_u. The four new entrants below are exactly (i)-(iii), each a 2-10 line knob in code the team already
  runs (`softmax_ft.finetune_log`, `sphfit.py`), each with a free twin diagnostic that bounds its gain BEFORE any new code.
- E1 user-reliability (vMF posterior-mean) queries in the item fit; E2 item-reliability weights inside the query
  (production's POST_ITEM shrinkage moved into the fit); E3 plug-in per-user outside utility c^_u in the 11-way sphfit
  (oracle arm with the TRUE c_u first = its ceiling); E4 evidence-scaled regularisation of the FT (per-item ridge / step
  scale; the FT_EPOCHS-by-bucket curve is its free upper bound).
- Honest sizes on the 1-10 click bucket: E1 +0.002..+0.006, E2 +0.002..+0.005, E3 0..+0.010 (the oracle arm decides in
  one run), E4 0..+0.02 (the epoch curve decides in 3 minutes). Only E3 and E4 have a realistic shot at the +0.005 bar;
  E1+E2 together maybe. Twin AUC per +0.01 cos averaged over ALL items is about +0.0035 global (V^8 0.832 -> true 1.0 =
  +0.063); the 1-10 bucket carries a minority of the impressions, so +0.005 there alone is ~+0.0003 twin global and
  ~+0.0001..+0.0002 real after the GBDT. Price accordingly: this cycle is about finding out whether the estimator has ANY
  slack left, not about a bomb.
- Rejected as entrants (section 5, with numbers): impression co-training, EB shrinkage toward exposure-group means,
  multi-view users, user-conditional warm-up negatives (Q19), Procrustes averaging of strong members (kept as a
  diagnostic: the residual-correlation matrix predicts its gain analytically).

## 1. Twin facts the tournament must respect
- Data at C4 (`work_c4/twin3`): 686,824 events on the real timeline (has-click 0.630), 793,638 deduped click cells < C4
  over 54,456 users (~14.6 clicks/user incl. 581,168 warm-up clicks), 50,000 items (~16 click cells/item, Zipf-spread).
  Choice: 11-way MNL, beta 6.82, gamma 0.119, c_u = 4.01 + 0.635 z_u, sampler kappa 2.37. True V is 8-D.
- Baseline item cos (FT K14, e8, lstsq 14->8 gauge, items with >= 1 click) 0.8322; Rocchio U^ from V^8 0.8069; Rocchio
  from TRUE V 0.8437 (`work_c4/oracle.log`). So the user side is data-limited even with perfect items.
- **Gauge caveat (favours FT-family members).** The twin's true V is the centred top-8 PCA of the REAL FT K14 vectors
  (`mg_c4_twin3.py:59-60`), so FT-shaped estimators live in the truth's gauge by construction; A2 / L14 / BPMF / WALS
  are not disadvantaged by this only if the alignment is fitted fairly: use a linear lstsq K->8 map for K > 8 members
  and orthogonal Procrustes for K = 8 members, BOTH fitted on the 31+ bucket only (never on the bucket being scored).
- **User-side caveat (favours Rocchio).** The twin's true U is literally a Rocchio of the real clicks (mean clicked V minus
  0.8 x shrunk mean skipped V, `mg_c4_twin3.py:67-73`). Any non-Rocchio user estimator is handicapped on the user axis
  of this twin. Read the user columns as a control for the item axis, not as a verdict on user estimators.
- Items with 0 click cells < C4 (no vector evidence except skips) are excluded from item cos, as in the oracle (`seen`).

## 2. Tournament protocol (shared harness, laptop, < 2 GB)
`tools/loop/mg_c5_tourney.py` (sketch; every entrant is a function or a file returning V (NI x K) and optionally U):
```python
import os, sys, json, numpy as np
sys.path.insert(0, 'tools/loop'); from mg_c4_twin3_common import C4, NU, NI, unit, user_sum
D = 'work_c4/twin3'; T = np.load(f'{D}/train.npz'); TR = np.load(f'{D}/truth.npz'); os.makedirs(f'{D}/c5', exist_ok=True)
eu = T['e_user'].astype(np.int64); ets = T['e_ts']; C = T['r_item'].reshape(-1, 10).astype(np.int64); Y = T['r_click'].reshape(-1, 10).astype(bool)
hoff, hitem, hts = T['h_off'], T['h_item'], T['h_ts']
pre = np.flatnonzero(ets < C4); hu = np.repeat(eu, np.diff(hoff)); okh = hts < C4                    # = mg_c4_oracle.py:31-34
key = np.unique(np.r_[hu[okh], np.repeat(eu[pre], 10)[Y[pre].ravel()]] * NI + np.r_[hitem[okh], C[pre][Y[pre]]])
Lu, Li = key // NI, key % NI; n_item = np.bincount(Li, minlength=NI); n_clk = np.bincount(Lu, minlength=NU)
IB = {'1-10': (n_item >= 1) & (n_item <= 10), '11-30': (n_item > 10) & (n_item <= 30), '31+': n_item > 30}
UB = {'1-3': (n_clk >= 1) & (n_clk <= 3), '4-10': (n_clk > 3) & (n_clk <= 10), '11-30': (n_clk > 10) & (n_clk <= 30), '31+': n_clk > 30}
Vt, Ut = TR['V'], TR['U']
def gauge(X, Xt, fit):                       # K->8: lstsq for K>8, orthogonal Procrustes for K==8; fitted on `fit` rows only
    if X.shape[1] == 8:
        Uu, _, Wt = np.linalg.svd(X[fit].T @ Xt[fit]); return X @ (Uu @ Wt)
    return X @ np.linalg.lstsq(X[fit], Xt[fit], rcond=None)[0]
def score(name, V, U=None):
    V8 = unit(gauge(unit(V), Vt, IB['31+'] & (np.abs(V).sum(1) > 0))); ic = (V8 * Vt).sum(1)
    U8 = unit(user_sum(Lu, Li, V8)) if U is None else unit(gauge(unit(U), Ut, UB['31+'])); uc = (U8 * Ut).sum(1)
    r = {f'i{b}': float(ic[m].mean()) for b, m in IB.items()} | {f'u{b}': float(uc[m].mean()) for b, m in UB.items()}
    np.save(f'{D}/c5/{name}_V8.npy', V8.astype(np.float32)); np.save(f'{D}/c5/{name}_icos.npy', ic.astype(np.float32))
    print(name, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True); return r
```
- **Metrics.** Item cos-to-truth by click bucket (1-10 / 11-30 / 31+; also print the share of val-slate rows per bucket
  so a bucket gain can be priced in AUC); user cos by click count (Rocchio from the member's own V8, or the member's own
  U when it has one). **Paired comparison**: report `icos_A - icos_B` per bucket with a bootstrap SE over items
  (the 1-10 bucket has ~20k items: paired SE ~0.001, so the +0.005 bar is 5 SE).
- **AUC hook.** `mg_c4_oracle.py` gets one generic arm: `C5V=work_c4/twin3/c5/<name>_V8.npy[,...]` ->
  `run(name, taste_feats(np.load(p)), EXPO_EST, CU_EST)`; run as `ARMS=baseline,C5_<name> python -P tools/loop/mg_c4_oracle.py`
  (12 s per arm). Members with their own U: also `taste_feats(V8, U8)` (the oracle's arm-b form).
- **Win bar** (coordinator): >= +0.005 item cos over production FT in the 1-10 bucket; report 11-30 / 31+ and the AUC
  delta alongside so a bucket-only gain is not mistaken for a global one.
- One twin realisation, one cutoff: arms share the data, so differences are paired; the twin-vs-real transfer of any
  estimator gain is unknown until the real-data build (section 3, "build path").

## 3. New entrants (extra tournament members)

### E1. User-reliability (vMF posterior-mean) query in the item fit
- **Mechanism.** `softmax_ft.finetune_log` (production, `softmax_ft.py:295-300`) scores a training example with
  q = (sum of the user's OTHER clicked vectors) / n, unnormalised, SCALE 3 via V's init norm. For a user with one other
  click |q| = |v| (full norm); for a coherent 20-click user |q| ~ r-bar |v| ~ 0.7 |v|. So the LEAST reliable users get the
  HIGHEST effective temperature in the softmax and the largest gradient on the candidate items. The Bayes-consistent
  query is the vMF posterior mean E[u | clicks] = A_8(beta_q |S|) S/|S| with S = sum of unit clicked vectors, A_8 =
  I_4/I_3 (conjugacy: posterior concentration = beta_q |S|). At beta_q ~ 6.8: n = 1 -> |E u| ~ 0.65; n = 20 coherent ->
  ~0.97. Production weights a single-click user ~2x MORE than Bayes relative to a 20-click user. This is the GLS fix for
  errors-in-variables on the user side: the item gradient should weight each event by the precision of its query.
  Not on any dead list: Q7 (per-user beta_u) was never run at the fit level and its J40 form (SF_BU) FITS 54k free
  temperatures; here the weight is a plug-in function of (n_u, r-bar_u), no new parameters. B8 / Rocchio weights were
  about skips and the scoring-time user, not the fit's query.
- **Twin experiment.** (0) Free diagnostic: for the 1-10 bucket, the share of its clicked training events whose user has
  <= 3 other clicks (bounds the reachable gain; if < 5 % of events, expect < +0.003). (1) Arm `qpost`: in `finetune_log`
  replace `q = (Ar @ V - V[excl]) / n` by `S = Ar @ Vu - Vu[excl]` (Vu = unit rows of V), `q = A8(BQ * |S|) * S / |S|`,
  then rescale q by one scalar so that mean |q| over the epoch equals production's mean |q| (keeps the temperature;
  isolates the RELATIVE weighting). BQ in {3, 5, 8}. (2) Arm `qpost_w`: the same shrinkage applied only as an event
  WEIGHT w_e = A8(...) (production q kept), to separate "temperature" from "weight". (3) Control: production FT_LOGW 0.3
  e16 K14 and K24 (`DATA_DIR=work_c4/twin3 K_SVD=14 FT_LOGW=0.3 FT_EPOCHS=16 python -P build_ft.py 4`, ~40 s). Score
  all with `score()`; AUC via the C5V arm. 6 FT runs, ~5 min.
- **Expected.** +0.002..+0.006 item cos in 1-10, ~0 in 31+; users unchanged (Rocchio form). AUC +0.0001..+0.0004 twin.
- **Build path.** Env knob `FT_QPOST=<beta_q>` in `softmax_ft.finetune_log` (Luka's lineage; `get_ft_log` passes it);
  rebuild the K24 ft caches at cutoffs 1-7 with `box/drivers/fam2.sh`, sphfit on top, one K24 family + same-recipe
  control = an extra arm of the J40_REAUDIT rank-2 sphfit-stage bundle; gate as a replacement of the production K24
  family, then the J18 frame. Leak unchanged (clicks < c only).

### E2. Item-reliability weights inside the query (POST_ITEM moved into the fit)
- **Mechanism.** The same query S = sum_h v^_h treats a history item with 2 clicks (cos ~0.6 to truth; split-half c_AB
  0.54 at support 1 vs 0.63 at 50, RESEARCH_LOG round 3) like one with 200. Production already shrinks items by
  evidence at SCORING time (`pipeline.py:368`, `Vi_ = Vu_ * Ai` under POST_ITEM) but the FIT's query does not. Weighted
  query S = sum_h A_h v^_h with A_h = n_h / (n_h + k) (k in {3, 10}; or the posterior-mean norm of a vMF item fit) is
  the posterior mean of u given heteroscedastic item posteriors. Reduces query noise for every event, which is where
  rare items' direction errors come from (their own 3 clicks are observed through ~3 noisy queries).
- **Twin experiment.** In `finetune_log`: `Ar @ (V * A[:, None]) - (V * A[:, None])[excl]`, normaliser `Ar @ A - A[excl]`
  (2 lines; A from `n_item` at the cutoff, recomputed from clicks < c, leak-free). Arms k = 3, 10; combined with E1
  (`qpost` + item weights = the full posterior-mean query). Diagnostic first: the share of query mass carried by
  history items in the 1-10 bucket (if < 10 %, expect < +0.003). 3 FT runs.
- **Expected.** +0.002..+0.005 in 1-10, +0.001..+0.003 in 11-30. Combined with E1 the two are additive to first order.
- **Build path.** Knob `FT_QITEMW=<k>` next to E1's; same bundle route. In `sphfit.py` the equivalent is a row weight in
  `sums()` (`index_add_` of `V[ci_t] * A[ci_t, None]`).

### E3. Plug-in per-user outside utility c^_u in the 11-way item fit (sphfit); TRUE-c_u oracle arm first
- **Mechanism.** For an item with 3 clicks and ~25 skips, most of its evidence is skips, and ~37 % of all events are
  no-click slates where the skip means "lost to the outside option". sphfit (`origin/claude-dev:sphfit.py:95-99`) uses
  a single constant c0 for every user; the twin's c_u has sd 0.635 on the logit scale (real: the same excess has-click
  variance is a calibration target). Under a constant c0, a no-click event of a rarely-clicking user is attributed to
  "all 10 items far from u" (gradient pushes the 10 item vectors away from u too hard), and the reverse for eager users:
  per-user random misattribution = extra variance on exactly the rare items whose evidence is skip-dominated. The fix
  is a plug-in offset c^_u = logit of the user's shrunk has-click rate < c, centred (the oracle's own CU_EST), times one
  fitted scalar; NOT a free per-user parameter (sphere_fit.py's `--ucu` fits 54k offsets under L2 against the same
  slates, the incidental-parameter trap the MCEM note warned about) and NOT c_u as a skip-cell weight in a squared loss
  (F4 1a's "c_u-weighted" ALS, null). On the dead list only as those two forms; the MNL-normaliser form with an oracle
  ceiling has never been measured.
- **Twin experiment.** Port `sphfit.py` to `tools/loop/c5/` (git show; DATA_DIR=work_c4/twin3, VAL_DAY=4, K_SVD=14 then
  24, needs the FT_LOGW cache from E1's control run) and add `SF_CU=none|plugin|true`: `z = cat([z, c0 + s * off[u]])`
  with off = 0 / centred plug-in logit / `PAR['sigma'] * TR['ZU']` (twin only), s a scalar fitted with c0. Run `true`
  FIRST: its 1-10 cos minus `none` is this entrant's ceiling; if < +0.005, stop. Then `plugin`. Also report the fitted
  beta / c0 / alpha (sphfit prints them) and the within-AUC it already reports. 3 sphfit runs, ~10-20 min each (torch).
- **Expected.** Ceiling +0.003..+0.010 in 1-10 (skip-dominated items), near 0 in 31+; plugin recovers ~60-70 % of the
  ceiling (corr(c^_u, c_u) on the twin is what the oracle's CU_EST gives; print it). AUC: the item-side part only, the
  c_u FEATURE is already in the recipe (+0.0026 oracle d).
- **Build path.** `SF_CU=plugin` knob in `sphfit.py` (has-click rate from events < c; at eval, < C7), one more arm of the
  sphfit-stage bundle (control, bu, is, xo, cu). Leak unchanged.

### E4. Evidence-scaled regularisation of the FT (rare items are fitted like popular ones)
- **Mechanism.** `mf.Adam` is a dense Adam over the whole V (per-parameter normalisation, `mf.py:26-38`); the ridge is
  `reg = 1e-4 / B` on touched rows (negligible); every item gets the same lr and the same 16 epochs. An item with 3
  clicks and 25 skips therefore ends at an essentially unregularised conditional-MLE of 14 parameters from ~28 noisy
  observations, while a 300-click item is well inside its data regime. The staged estimator's "regularisation" is the
  SVD init + early stopping, which is NOT evidence-calibrated: the epoch count that is right for popular items over-fits
  the rare ones (and vice versa). Bayes-consistent fix: per-item shrinkage that scales with evidence, e.g. a real ridge
  lambda |v_i|^2 applied every batch (data term grows with n_i, ridge does not) and/or per-row step scale
  s_i = n_i / (n_i + k) in Adam. On the dead list: "FT epochs/K grids" = GLOBAL early stopping; B14 (frequency-scaled
  regularisation, signed ALS) was never run; the FT's reg was never tuned.
- **Twin experiment.** (0) Free upper bound, no new code: `FT_EPOCHS in {2, 4, 8, 16, 32}` at K14 FT_LOGW 0.3 (5 runs x
  ~40 s), item cos per bucket. If the 1-10 bucket peaks at fewer epochs than 31+, the headroom is
  cos_1-10(best epoch) - cos_1-10(e16); if the curves peak together there is no evidence-dependent over-fit and E4 is
  dead in 3 minutes. (1) Arm `ridge`: `gV += (LAM / n_batches) * V` every batch, LAM in {0.03, 0.1, 0.3, 1}. (2) Arm
  `rowlr`: `mf.Adam.step` takes an optional row scale (`p -= a * s[:, None] * m / ...`), s_i = n_i / (n_i + k),
  k in {5, 20}. (3) Rider `nobias`: freeze b (gb = 0): the truth has no item bias, and b_j soaks up rare-item variance
  (F4 1a found b_i "poison" when added to the sphere fit; the production FT still carries it in K dims before projection).
  ~10 FT runs, ~8 min.
- **Expected.** 0..+0.02 in 1-10 (decided by step 0), ~0 in 31+. If the epoch curve shows no bucket split, drop E4.
- **Build path.** Knobs `FT_RIDGE`, `FT_ROWLR_K`, `FT_NOBIAS` in `softmax_ft.finetune_log` / `mf.Adam`; same bundle
  route as E1. Validate on real data by `splithalf.py` c_AB per support bucket (the non-circular analogue of the twin
  bucket cos: a real estimator gain shows as higher c_AB at support 1-10 with 31+ unchanged) before any family build.

### Riders (one line each, inside the E1-E4 runs)
- Repeat term in the FT softmax (`+ gamma * rep` as sphfit has; production FT has none; 2.6 % of slots, repeat CTR 0.29):
  measure, expect < +0.002.
- E1+E2+E4 best arms combined = "posterior-mean FT"; then sphfit on top of it (sphfit starts from the FT cache), so the
  tournament also says whether sphfit erases FT-stage gains (Q19's fate) or compounds them.

## 4. Existing entrants: where the code is and the minimal adapter for `work_c4/twin3`
All adapters assume `DATA_DIR=work_c4/twin3` (train.npz with r_ev/r_user/r_item/r_click/e_user/e_ts/e_tb/e_dt/h_off/
h_item/h_ts, a dummy one-event eval.npz, meta.npz; `pipeline.py:52-60` derives r_ts and h_ev). The cutoff is the real
C4 = 1737676800, so every script's hard-coded C4 matches the twin. Outputs go to `work_c4/twin3/c5/<name>_V.npy`
(NI x K; unseen items zero rows) and `_U.npy` when the member has users; `score()` does the rest.

| entrant | repo script + function | config to reproduce | minimal adapter on the twin | notes |
|---|---|---|---|---|
| production FT + sphere projection | `build_ft.py` -> `pipeline.get_ft` -> `get_ft_log` (`pipeline.py:707-833`) -> `softmax_ft.finetune_log`; projection = centre, top-8 SVD, unit (`sphfit.py:40-43`, `pipeline.py` SPH=1) | `K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16` (production K24; also K14/K16/K20) | `DATA_DIR=work_c4/twin3 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 python -P build_ft.py 4` -> `ft_c1737676800_k24_r0.4_c0.35_e16_lw0.3.npz`; V -> V8 by the 3 lines; score both V (lstsq gauge) and V8 (Procrustes) | the K14 e8 plain FT (`ft_..._e8.npz`, already in work_c4) is the oracle's baseline, not production; keep it as a second reference. 40 s |
| sphfit | `origin/claude-dev:sphfit.py` (whole script; `user()`, `ev_loss()`, `warm_loss()`); box variant `box/box4_sphfit_x.py` (SF_BU / SF_ISCALE / SF_UHALF knobs) | `SF_EPOCHS=40 SF_LR=0.001 SF_WARM_W=0.5`, K24 | `git show origin/claude-dev:sphfit.py > tools/loop/c5/sphfit.py`; needs the FT_LOGW cache above; `DATA_DIR=work_c4/twin3 VAL_DAY=4 K_SVD=24 python -P tools/loop/c5/sphfit.py` -> `sphfit_c1737676800_k24_lw.npy` (NI x 8 unit) | prints within-AUC on first events in [C4, day 7) with its own Rocchio scorer (twin has those events). Add `SF_CU` for E3. 10-20 min, torch |
| signed ALS L1 / L14 | `mg_l14_sph.py` MODE=lib, `fit(cut, evs=None, seed)["Q"]` (`mg_l14_sph.py:190`); L1 = the same file with `SPH=0` (plain K16) | kept b0: `K=24 SPH=8 SPH_MODE=end INIT=svd A=0.3 WS=0.1 ANC=0.3 WSNC=0.1 W0=0 LAM=3 SW=20 HCUT=1`; L1: `SPH=0 K=16 A=0.3 WS=0.1 LAM=3 INIT=svd` | import as `mg_l23_qavg.import_member` does (env above, `MODE=lib`, `DATA_DIR`); `Q = fit(C4)["Q"]` (unit rows on observed items, zero otherwise); the fit also returns the ridge users `P` -> `_U.npy` | lib mode skips POOL; `mg_l1_sals.py` loads POOL unconditionally (`:17`), so use mg_l14 with SPH=0 for L1. ~10 min |
| WALS | Russ-YANG `wals.py::wals(clicks, rows, n_users, n_items, rank, alpha, beta)` inside the hw_comp repo (box1 `data/rg/repo`, NOT in our tree); caller `origin/claude-dev:box/rgw16_frames.py:26-31` | `rank 16, alpha 600, beta 1000` (din_wals cells); also rank 24 | build two polars frames from the twin: `clicks(user, item, ts)` = Lu/Li cells with ts < C4 (history + train clicks), `rows(user, item, ts)` = pre-C4 impressions; call `wals(...)` -> (u, v); save v (NI x 16) and u | box1 only (repo + licence position as rglgb/rgxe); in-tree stand-in = `mg_l14_sph.py W0>0` (weak-zero eALS prior) or L16 (never run). If run on box1, copy `work_c4/twin3/train.npz` there (245 MB) |
| BPMF | `mg_l7_bpmf.py` MODE=lib: `build(cut)` (observed-cell matrix), `als_init(M, rng)`, `nw_sample`, `cond_draw`, `chain(task)` -> `R["Qbar"], R["Pbar"]` (`:327-328`) | L7 job defaults (`K=16 A=0.3 WS=0.1 LAM=3 INIT=svd ALS_SW SWEEPS BURN THIN SIG2`), ridge prior arms collapsed on real data | import with `MODE=lib HCUT=1 DATA_DIR=...`; either call `chain(task)` with the C4 cutoff and a small dummy `evs` and read `Qbar`/`Pbar`, or a 30-line driver: `M = build(C4); P, Q = als_init(M, rng); loop nw_sample/cond_draw; average Q` -> `_V.npy` (NI x 16) + `_U.npy` | Russ-YANG `bpmf.py` (tau 0.01, Q49) is box-only. Chains collapsed on real data (L7); on the twin the question is only whether the posterior MEAN beats the ALS point estimate in the 1-10 bucket. ~20 min |
| joint 11-way MNL, items + users free (A2 form: skips as alternatives, warm-up clicks as pseudo-terms) | `origin/loop-feinmaster:fm_a2_joint.py BETA OUTER va` (Nihal's; reads `{FM_ROOT}/data/train.npz` and `{FM_ROOT}/data/sphfit_c1737676800_k24_lw.npy`, writes the fm_b2_joint U/V caches); our fitter `mg_b9_jointexpo.py ARM=J` (`build(cut)`, `block()`, `theta_block()`); Oct `joint_mnl.py` (free U with a vMF-ish prior LAM_U toward Rocchio) | A2: beta 14, c 3.5, OUTER 2, start V = the C4 sphfit K24 | `mkdir work_c4/fm/data; ln -s ../../twin3/train.npz work_c4/fm/data/; ln -s ../../twin3/sphfit_c1737676800_k24_lw.npy work_c4/fm/data/; FM_ROOT=work_c4/fm python fm_a2_joint.py 14 2 va` -> U (NU x 8), V (NI x 8) caches (names as fm_b2_joint.py writes them; executor checks) | A2's va cutoff IS C4, so no edit. mg_b9 MODE=fit needs POOL + the ex_cos basis (heavier). joint_mnl.py has hard-coded `data/` paths and VAL_DAY=6 default: edit paths + VAL_DAY=4 if its prior variant is wanted. ~5 min |
| Procrustes averages of item vectors | `mg_l23_qavg.py::align(Qm, Qa)` (`:217`), `average(Qal, w, anchor)` (`:229`), `project(Q, obs, ...)` (`:152`); `splithalf.py::procrustes(A, B)` | L23 used l14 + l8 + l12 (weak members, collapsed to the anchor) | 15 lines of numpy on the `_V8.npy` files of the STRONG members (FT-sphere, sphfit, A2, L14 b0): align each to the sphfit anchor over the 31+ items, average with equal / within-AUC weights, renormalise; score | **Diagnostic first**: with the truth known, compute the per-item residuals `r_m = V8_m - Vt` and their pairwise correlation matrix per bucket. The averaging gain is a closed form of that matrix (if all residual correlations are > 0.8 the average cannot beat the best member by more than ~+0.003). This replaces trial and error and tells which member, if any, carries independent error. 1 min |

Also worth a row in the results table: `K14 e8 plain FT` (the oracle baseline, 0.8322), `ft -> pca9` (0.8317, the dead
dimension artifact; include so nobody mistakes a dimension effect for an estimator effect: the cos must NOT move while
AUC does).

## 5. Considered and not entered (why)
- **Co-training items from impressions and clicks with a shared basis / EB shrinkage toward exposure-group means.** On
  the twin the impression basis carries no taste by construction (cos(V^, exposure prediction) 0.211; B1 lam 10 -0.052,
  lam 40 -0.163; B2 users -0.003/-0.013, `oracle_builds.log`), and on REAL data the same holds empirically: taste on
  exposure R^2 -0.14, EB toward exposure neighbours null (F4 1c), users/items uniform on S^7 so no group has a mean to
  shrink to (PANEL row "Hierarchical / EB priors"). A learned per-group prior variance would be learned as ~infinite.
  Mechanism absent on both sides: not an entrant.
- **Multi-view user estimates.** The twin's true U is Rocchio-form (section 1) and even TRUE V gives Rocchio only 0.844;
  the exact-likelihood MAP user with noisy V^ loses (B4: 0.750 vs 0.806) because the sharp likelihood is overconfident
  under errors-in-variables. The user side is data-limited (13 events/user); the only user-side lever with a mechanism
  is E2's item weights applied at scoring time, which production already has (POST_ITEM). Not an entrant; the user
  columns of the tournament are a control.
- **User-conditional negatives for the slate-less warm-up clicks** (`finetune_log` draws 9 negatives from the GLOBAL
  impression distribution; the generator draws from the user's exposure mix): this is Q19 (group-matched companions),
  ft within +0.0033 standalone, 0 after the sphere stage, -0.00005 as a K14 swap (dead by Adarsh). Not re-proposed; the
  tournament's "sphfit on top of the E-arms" rider measures the same washing-out effect for the new entrants.
- **Procrustes averaging of strong members** is already an existing entrant; my addition is the residual-correlation
  diagnostic above (section 4). L6/L23/Q34 (seeds agree at cos 0.997) say estimator-induced noise is small; the shared
  noise is the data's, which averaging cannot remove.
- **Per-item MAP refit with users frozen (closed-form Newton, EB global tau^2)**: too close to L2 (MNL refinement of L1)
  and to sphfit itself; E4 covers the regularisation question inside the production fit instead.
- **Dimension / K / spectral weights**: twin artifact, dead on real data (CYCLE4 section 4). The tournament runs K14 and
  K24 for each member only so the comparison is at production K; no K sweep.

## 6. Run order and budget (laptop, ~2.5 h wall, < 2 GB; nothing for the box until a twin win)
1. Harness `mg_c5_tourney.py` + the `C5V` arm in `mg_c4_oracle.py` (20 min of code). Production FT K24 lw0.3 e16 and
   K14 lw0.3 e16 controls; plain K14 e8; score + AUC. (5 min)
2. **E4 step 0** (epoch curve, 5 runs, 3 min) and **E1/E2 step 0** (the two free shares, 1 min). This already ranks
   E1/E2/E4 by headroom.
3. E1 / E2 / E4 FT arms as ranked (~20 FT runs, 15 min), best combination, score + AUC.
4. sphfit control on the twin (K14, then K24), **E3 `true` arm** (ceiling), then `plugin` if the ceiling >= +0.005;
   sphfit on top of the best E1/E2/E4 FT (the Q19 washing-out check). (~1.5 h, torch)
5. Existing members: L14 b0 (10 min), L1 K16 (5 min), A2 via fm_a2_joint (5 min), BPMF lite chain (20 min), Procrustes
   averages + residual-correlation matrix (1 min); WALS only if box1 is free (copy train.npz, 10 min there).
6. Results table: member x bucket item cos, user cos by bin, twin global/within AUC (+GBDT), paired delta vs production
   FT with SE; verdict per entrant against the +0.005 bar. Any winner goes to the sphfit-stage bundle route of
   J40_REAUDIT rank 2 (K24 family + same-recipe control, replacement gate, then J18), after a `splithalf.py` c_AB-by-
   support check on real data (the non-circular real analogue of the bucket cos).

Caveats: single twin realisation and cutoff; truth gauge favours FT-shaped members (mitigated by the 31+ fit of the
alignment); user truth is Rocchio-form; twin beta 6.8 is ~0.016 AUC "easier" than real (R5 round 7), so any estimator
gain measured here is an upper bound for real data.
