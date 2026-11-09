# loop-feinmaster Track B queue (discoverer writes, executor takes the top OPEN item)

Format: `## F<n> [OPEN|RUNNING|DONE|DEAD: reason] title`, then mechanism, evidence, prototype test, gate spec, build spec, leak note.

## >>> RESTART HERE (cloud checkpoint 2 Nov 11:15 UTC; cloud session "Resume loop-feinmaster 2" archived after this push) <<<
**Interrupted when the container was archived (restart these in the local session):**
1. **fm-bomb-1 (fresh-eyes bomb protocol, iteration 1 of 3) was mid-run.** Restart it as iteration 1 (it did not finish, so
   it doesn't count): brief = BRIEFS.md "FRESH-EYES BOMB", plus the dead list as given at spawn (README dead list + F3-F20 one-liners).
   Its partial work is committed in `docs/LOOP_feinmaster/diag/fm_b1_*`. Hand the restarted agent these numbers so it doesn't redo them:
   - `fm_b1_expo_sphere` (H1, exposure geometry x sphere taste over A1): all at noise. u_hat.v_expo -0.000001 (2/4); expo
     profile(sphere).v_sphfit +0.000014 (3/4); noise -0.000016.
   - `fm_b1_ceiling` (replica ceiling): the oracle global AUC on an S^7 MNL replica is 0.818 at beta 4, 0.860 at beta 5. Plug-in
     estimates are 0.810 with K=13 user clicks, 0.835 with K=30, and 0.742 with M=12 item clicks. **This run was OOM-killed at 13.32 GB
     (exit -9), above the 13 GB cap.** Rerun it with fewer replica events.
   - `fm_b1_bayes_replica` (H2b: exact Bayes posterior predictive vs plug-in on the replica, beta 5) was RUNNING with no result yet.
     Rerun it.
2. **Box job `JOB-feinmaster-1`** (BOX_JOBS.md on main, posted 1dfaea8). Ask: export `pool_box_auto_2.zip` (r6_rg + the 5 kept
   riders, va/ev aligned like pool_r6_rg.npz) to release `box-results`, plus a house gate of A1 exporesid vs pool + kept. When it lands,
   re-gate A1 locally with POOL pointed at the new pool (`fm_d3_common.Gate`, s0 = box blend + A1's two fixed terms).
**Not running, nothing to restart:** F5 (real) DEAD, discoverer rounds 1-5 done (area spent, F17-F20 DEAD), A1 KEPT.

**Local setup (score files and caches are gitignored and were lost with the container):**
- Data: `bash data_parts/rejoin.sh` (sha256-checked) rebuilds `data/{train,eval,meta}.npz`.
- Pool: unzip `agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip` (main) to the path in `tools/loop/fm_gate.py` POOL
  (default `/home/reddy/fm_pool/`; set the env var POOL on another machine).
- A1: `agent-exchange/2026-11-02_nihal-to-adarsh_a1-exporesid.zip` (main) holds `data/fm_exporesid_va.npy`, `_ev.npy`
  (eval.npz order), `data/fm_pool_rva.npy` and the CSV. Unzip it at the repo root.
- Everything else (`data/fm_*` caches, F1/F5 caches, the lsphfit cache) is rebuilt by its driver in `logs_feinmaster/driver*.sh`.
  Done markers were in `logs_feinmaster/done/` (gitignored, so on a fresh machine every driver reruns).
- Hard-coded paths: `/home/reddy/Huawei-TechArena-2026` and `/home/reddy/fm_pool` appear in the drivers, BRIEFS.md and some diag
  scripts. Fix them for the local machine. RAM cap: `tools/loop/fm_ramgate.sh` (13 GB for a 15 GB box). Set it for local RAM.
- Python: numpy, scipy, polars, lightgbm, scikit-learn, torch (torch only for lsphfit/F5).

<!-- fm-discoverer round 1 (1 Nov 23:30). Diagnostics: docs/LOOP_feinmaster/diag/fm_d1_between.py / fm_d1_hasclick.py (+ .out),
     pool-only (data/train.npz not built yet). F1-F3 need data/train.npz: run them once it exists. F4 is closed by diagnostic. -->

## F1 [DONE: PASS via linear centred residual, history increment +0.000066 4/4, combined +0.000190 4/4 -> A1; spec GBDT residual -0.00012 0/4] History items as exposure evidence (cold-user exposure profile)
**Mechanism.** `r5b_expo.py::exposure_feats` builds the user exposure profile e_u from train impressions before the
cutoff plus the event's own slate only. The 1-20 `history_item_ids` are items the user was SHOWN (and clicked), mostly in
the warm-up, and the exposure dims are taste-independent (round 2), so taste selection does not bias their exposure
coordinates. They are never used as exposure evidence today. A new user (u_imp = 0) gets e_u from its 10 own-slate items;
with history it has 11-30 samples. Light users (h 1-4, delay >= 48 h cohorts) gain up to 20 extra impressions each. The
exposure term acts on within-slate shares (the +0.00156 bilinear bomb), which is exactly where the weak cohorts lose
(new users within 0.747 vs 0.805 overall).
**Evidence (numbers).** New users 2,860 val events (6.0%), within 0.7469; h 1-4 5,894 events (12.3%), 0.7449; pool
within-event AUC 0.80516, global 0.81747 (`fm_d1_between.out`). Exposure family vs control on the whole population
+0.00156 (R5 bomb). No cohort number yet: needs train.npz (step 0 below).
**Prototype test (< 2 GB, < 15 min, needs data/train.npz).** `fm_f1_histexpo.py`: cutoff C4; base = train rows with
e_ts < C4 (user, item); targets = pool rows (via `data/fm_pool_rva.npy`). Variant A: add (user, h_item) pairs with
h_ts < C4, taken from each user's FIRST target event only (`first_event_mask`), to the profile sum Pb and nb only.
Variant B: also add them to the SVD matrix M. Compute old and new `ex_cos`, `ex1_17`, `exd1..16`; report (i)
within-event AUC of ex_cos old vs new on all events and in the new-user / h 1-4 / empty cohorts, (ii) residual gate:
probit(rank(blend)) offset + LightGBM (31 leaves, 200 rounds, lr 0.05) on the new-minus-old columns and ex_nimp, 4 folds
by user, deltas vs the plain probit offset, with a noise-column control. Step 0 of the same script prints the cohort
stake table (see F2). RAM: svds of 54,456 x 50,000, ~4M nnz, k = 24: about 1 GB.
**Gate spec.** Prototype: probit(rank) residual, pass >= +0.00005 with >= 3/4 user folds AND new-user cohort within AUC
up by >= 0.003. Then the real gate: rebuild `tsfx24g` with the augmented base (`r5b_q11_family.py` with the history
pairs appended to base_u/base_i) as family `tsfx24gh` through `fm_gate.py tsfx24gh:VA:RVA`.
**Build spec.** Family `tsfx24gh` (and the MNL analog `mnlx_tsf_k16h` if the GBDT passes): final mode base = all train
rows < 27 Jan plus eval history pairs (eval history is entirely before the cutoff because the eval event is each user's
first event after it). `data/fm_tsfx24gh_va.npy`, `data/fm_tsfx24gh_ev.npy`. Peak like the Q11 family (measure).
**Leak note.** History pairs are given at prediction time (eval rows carry them). For val, use only h_ts < C4 and only
the user's first target event's history, so no day-4 label (a day-4 click would appear in the history of a later day-4
event) enters. Labels are never read; impressions only.

## F2 [DONE: stake table in RESULTS; all cohorts open (d1 new user +0.00233, empty +0.00039, h1-4 +0.00560, delay48 +0.00166); F3 runs] Cohort stake table: what any weak-cohort specialist can be worth (decides F3 and the cohort gates)
**Mechanism.** Global AUC is a sum over (pos, neg) pairs. A cohort with 1.2% of rows holds about 2.3% of the pairs, so
even a large within-cohort gain is capped. Compute the cap exactly before anyone builds a specialist.
**Evidence.** Pool pair decomposition (`fm_d1_between.out`): same-event pairs 0.002% of all pairs (AUC 0.805), pos vs
negs in other click events 60.4% (0.821), pos vs negs in no-click events 39.6% (0.812). Oracles on the blend: has-click
+0.0746, within-event +0.1341, both 0.97143. Empty history is 552 events (1.15%), new users 2,860 (6.0%), h 1-4 5,894
(12.3%), delay >= 48 h 3,973 (8.3%).
**Prototype test (< 1 GB, 2 min, needs data/train.npz for u_imp, h_len, delay).** `fm_f2_stake.py`: for each cohort,
(a) share of positives, negatives and pairs; (b) global delta when the within-event oracle is applied to that cohort's
events only; (c) same for the has-click oracle; (d) realistic ceiling = cohort within AUC raised to the overall 0.805
(rank the cohort's rows by a mixture of blend and oracle that hits 0.805), global delta. Also the eval-side cohort
shares (eval.npz: users absent from train, empty history, h 1-4, delay) so the val stake can be re-weighted to eval.
**Gate spec.** None (diagnostic). Decision rule written into the queue: a cohort whose realistic ceiling (d) is below
+0.00010 is closed for specialists; F3 runs only if the empty/new-user ceiling is >= +0.00020.
**Build spec.** None. **Leak note.** Labels used only to compute oracles on val; nothing is fitted.

## F3 [DEAD: best +0.000024 4/4 (new users), fm_gate +0.00006 = +0.00002 net of the blend artefact] Cold-cohort item appeal: item click share among short-history users as a cohort specialist (conditional on F2)
**Mechanism.** With users uniform on the 8-sphere, E[taste . item] is the same for every item, so for an empty-history
user the only item-side differentiation is through the exposure geometry (|f_i| beyond factor 0, the hinge) and item
uncertainty. The pooled estimate of that is the item's click share in events of users with h_len <= 2 and u_imp <= 10
before the cutoff (label-based, pre-cutoff), smoothed toward the item's overall CTR. The production GBDTs see item CTR
over all users, which is dominated by taste matches and may not be the cold-appeal order.
**Evidence.** Empty-history cohort 0.5628 within (552 events); nothing else is known about these users. Stake cap from F2.
**Prototype test (< 1 GB, 5 min, needs data/train.npz).** `fm_f3_coldappeal.py`: per item, clicks and impressions in
pre-C4 events with h_len <= 2 (and separately h_len <= 4), Beta-smoothed to the global CTR with prior strength 50;
score cohort rows by log(appeal); within-event AUC in the empty-history and new-user cohorts vs the blend; residual gate
probit(rank(blend)) + g * z (centered within event) with g fitted on the other user half, restricted to cohort rows,
global delta reported (the gate is global, not cohort AUC).
**Gate spec.** probit(rank) residual on all pool rows (z = 0 outside the cohort), pass >= +0.00005, >= 3/4 user folds.
**Build spec.** If it passes: `data/fm_coldappeal_va.npy` / `_ev.npy` as a family (z = 0 outside the cohort, blend rank
inside), `fm_gate.py coldappeal:VA:RVA:EV`. Final mode: appeal from all train labels < 27 Jan.
**Leak note.** Item appeal uses labels of events strictly before the cutoff only; val cohort rows' own labels never
enter. Eval: labels < 27 Jan.

## F4 [DEAD: diagnostic, fm_d1_between.out / fm_d1_hasclick.out] Pool-level has-click recombination and within/between re-scaling
**Numbers.** (i) Within/between scale of the rank blend: score = event_mean + g * within_centered, g = 1 (the blend
itself) is the optimum: g 0.9 0.81711, 1.0 0.81747, 1.1 0.81736, 1.25 0.81696 (probit version: 0.9 0.81737, 1.1 0.81742).
(ii) Event-level estimators as a cross-fitted probit(rank) residual over the blend: log sum p (MNL mean, has-click AUC
0.67488), log sum p (rglgb, 0.66622), logsumexp of the blend probit (0.67308), MNL-minus-rglgb disagreement, all
-0.00000 held-out (g = 0 always chosen); full-val fine grid best +0.00002 at g = 0.01-0.02 (noise). Cross-fit logistic
on all five event stats raises has-click AUC from 0.67308 to 0.67538 but that order is already inside the blend's rows.
(iii) Two-component greedy (event component from family event aggregates, within component from centered ranks),
2-fold x 3 repeats: -0.00401 (both), -0.00393 (event only), -0.00289 (within only); the implicit row-level coupling of
the rank blend beats any explicit factorisation. (iv) Family event-level disagreement is small: event-mean Spearman
>= 0.887 (rglgb vs the rest), >= 0.93 among the sf/tsf lineage. Consistent with Q41/Q18/Q43. **The between-event side is
spent at the pool level; the only way to move has-click is better row utilities, i.e. within-slate information (F1).**

<!-- fm-discoverer round 2 (1 Nov 23:35, target: h 1-4 and delay >= 48 h). Diagnostics docs/LOOP_feinmaster/diag/fm_d2_{cohscale,delayhc,usertemp,perclick,hcurve}.py (+ .out),
     all on the r6_rg pool + train.npz, peaks 0.41-0.82 GB, 20-113 s each. F1 gated -0.00001 (2/4) and F3 item appeal has within AUC 0.50 in every
     cold cohort, so round 2 probed the remaining estimator-level levers around the blend and the delay channel. Verdict in numbers: F7/F8 are closed;
     F5 is the one build-shaped item left (low prior); F6 is the leak-free harness Nihal asked for (delay beyond 72 h). -->

## F5 [DEAD (real lsphfit vectors): per-k within h1-4 0.7243 vs pop 0.7253 (blend 0.7377); residual -0.000002; fm_gate +0.00003 = -0.00001 net] Cohort-matched sphere fit for k <= 4 (per-k concentration and skip weight, item uncertainty), scored on h 1-4 rows only
**Mechanism.** Every family is fitted on all events, so the per-click weight (beta), the skip weight (alpha = 0.8 in Rocchio), the user
concentration kappa_u(k) and the no-click level c0 are population compromises dominated by k = 20 users. For k <= 4 the posterior predictive
depends sharply on these (one click = one vMF sample; a skip set of 9-18 items carries almost as much as the click). `lsphfit.py` already fits
(beta, alpha, gamma, c0) by an 11-way softmax on pre-cutoff events and `joint_vmf.py` gives the exact E[exp(beta u.v)] under user AND item vMF
uncertainty; restricting the likelihood to events with h_len <= 4 and letting beta_k, alpha_k, kappa_k vary by exact k in {1,2,3,4} is the
cohort-specific estimator nobody has built. Ceiling for the cohort: +0.00560 val / +0.00556 eval-weighted (F2).
**Evidence (numbers).** (i) The cohort is strongly estimator-sensitive to the skip information: blend within AUC for h 1-4 is 0.7231 at
u_imp = 0, 0.7397 at u_imp 1-20, 0.7601 at u_imp 21-60 (`fm_d2_usertemp.out` (2)). (ii) Blend within by exact k: 0.723 / 0.718 / 0.737 / 0.761 /
0.771 for k = 1..5 (n 902 / 1,435 / 1,684 / 1,873 / 1,970); the k = 1 -> 2 step is -0.0041 (event-bootstrap SE 0.0147), identical in all ten
families (`fm_d2_hcurve.out`), so no significant low-k anomaly: the prior is LOW. (iii) Everything cheaper around the blend is zero: per-cohort
within/between scale -0.00000 (h_len) / -0.00003 (u_imp) / +0.00000 (delay); item prior (pre-C4 item CTR, log impressions) with g per h_len
-0.00006 / -0.00005; per-click co-click PMI columns (LightGBM residual on cohort rows) +0.00000, but the PMI itself is uninformative (within
0.506-0.516, co-click matrix 16 clicks per item), so (iii) does not test per-click modelling with real vectors (`fm_d2_cohscale.out` (B),(D);
`fm_d2_perclick.out`). Expected held-out gain: 0 to +0.0001.
**Prototype test (< 3 GB, ~15 min, RAM gate 3 GB, measure).** `fm_f5_k4sph.py`: (1) sphere item vectors at C4 from `lsphfit.py` (pre-C4
events + slate-less history clicks, as B6); (2) refit (beta_k, alpha_k, c0_k) for k = 1..4 on pre-C4 events with h_len = k only (same 11-way
softmax), plus kappa_u = k * kappa1 and item kappa_v from pre-C4 click counts, scoring with `joint_vmf.log_joint`; (3) score val h 1-4 rows,
report within AUC by exact k vs the blend's 0.723/0.718/0.737/0.761 and vs the population-fit sphere score on the same rows; (4) residual gate:
probit(rank(blend)) + g * z, z = within-event-centred specialist score on cohort rows, 0 elsewhere, g on 3 user folds, held-out on the 4th,
reported as global delta on all pool rows; add the same gate restricted to u_imp = 0 (1,640 events) and u_imp 1-20 (3,253 events).
**Gate spec.** probit(rank) residual, pass >= +0.00005 with >= 3/4 user folds AND cohort within AUC up by >= 0.005 at some k; then
`fm_gate.py k4sph:VA:RVA` as a family (z = 0 outside h <= 4, blend rank inside).
**Build spec.** `data/fm_k4sph_va.npy` / `_ev.npy`; final mode: vectors and per-k parameters fitted on all train events < 27 Jan; eval h <= 4
events are 12.2% (h 1-4) of eval and 38.8% of the eval events beyond 72 h, so the item lands on the delay cohort too.
**Leak note.** Vectors and per-k parameters from pre-cutoff events and labels only; val cohort rows' labels never enter the fit; histories used
only with h_ts < C4 (pool val events are each user's first event in days 4-7, so their histories are entirely pre-C4).

## F6 [DONE (fm-executor 18:40): A2 TIME-ROBUST: far-split gain (b) +0.00432 4/4 = 0.87x standard +0.00497; >= 72 h +0.00341±0.00026, no far bin < 0; A1 0.79x; RESULTS "F6 far split for A1 / A2"] Far split (cutoff day 1, delays to 144 h): the leak-free harness for anything that touches delay >= 48 h
**Mechanism.** Eval delays run to 168 h (16.8% of eval events >= 48 h, 9.4% > 72 h), VAL_DAY=4 stops at 72 h. A split with cutoff
C1 = T0 + 1 d and targets = each user's first event >= C1 (train labels only) holds delays to 144 h with the same selection mechanism
(first post-cutoff event per user), so any delay-sensitive candidate can be fitted at C1 and read on 72-144 h vs < 72 h.
**Evidence (numbers, `fm_d2_delayhc.out` Part 2, `fm_d2_usertemp.out` (3)).** 52,359 target events, 4,440 at 72-144 h. The delay effect
is a selection channel on has-click: at fixed h_len the rate RISES with delay (val h 10-19: 0.596 -> 0.666, h 20: 0.652 -> 0.706 from 0-12 h
to 48-72 h; the marginal is flat, Q43), and it continues flat-to-rising beyond 72 h (far split h 1-4: 0.619 / 0.640 / 0.647 / 0.637 at
48-72 / 72-96 / 96-120 / 120-144 h). A logistic on h_len + log delay + u_imp + user rate fitted on < 72 h predicts 0.634 at 72-144 h vs 0.641
actual (delay clipped at 72 h: 0.630; no delay feature: 0.612), so log-delay extrapolates to within 0.01. The pool's EVAL log-sum-exp rises
monotonically at fixed h_len to 168 h (h 1-4: 2.751 / 2.768 / 2.781 / 2.781 at 48-72 / 72-96 / 96-120 / 120-168 h) and the eval within-event
spread falls as on val (1.007 -> 0.692 vs 0.991 -> 0.805), i.e. the current pool extrapolates sanely. Within AUC at fixed h_len is flat in
delay on val (h 1-4: 0.744 / 0.736 / 0.736 / 0.737), so cohort specialists keyed on h_len (F5) carry to long delays without a delay term.
Eval's > 72 h events are h 0: 5.5%, h 1-4: 38.8%, h 5-9: 35.3%, h 10-19: 18.4%, h 20: 2.0%, u_imp = 0: 10.8%.
**Prototype / build spec.** `fm_farsplit.py` writes `data/fm_far_tgt.npy` (target event index into train.npz) and cohort vars at C1 (u_imp,
h_len, delay). A candidate family is fitted at C1 (its own pipeline, cutoff day 1, targets through day 7) and reported as within AUC per delay
bin x h_len bin and has-click calibration of its P(any) at 72-144 h vs < 72 h; pass = no bin loses more than its < 72 h sibling's bootstrap SE.
There is no pool at C1, so this is a robustness gate, not a gain gate; no global delta is claimed.
**Gate spec.** None on its own. **Leak note.** Train labels only; targets are each user's first event at or after C1; features from events
strictly before C1 plus the target's own slate and history (h_ts < C1).

## F7 [DEAD: diagnostic, `fm_d2_delayhc.out`, `fm_d2_cohscale.out` (C)] Has-click from the activity/selection channel (delay x h_len, u_imp, user propensity, history age)
Event-level logistic on top of the blend's log-sum-exp, cross-fit by 4 event folds, added as a probit offset with g on the train folds: h_len
bins +0.00000; h_len + log delay +0.00000; h_len x log delay -0.00002; + u_imp -0.00000; + user pre-C4 has-click rate +0.00000; history-
timestamp age +0.00000; all 17 columns -0.00000; noise control -0.00003. The blend's lse already tracks the cell rates (h 1-4: 2.716 -> 2.767
as the rate goes 0.596 -> 0.612). A user has-click propensity exists and is large (over-dispersion x4.38 for users with >= 30 pre-C4 events,
split-half r 0.625, has-click AUC 0.602 alone) but its residual is +0.00000: rglgb/the GBDTs carry it. Between-event is spent for these cohorts.

## F8 [DEAD: diagnostic, `fm_d2_cohscale.out` (B),(D), `fm_d2_usertemp.out` (1), `fm_d2_perclick.out`] Cohort-wise re-scaling and re-weighting of the blend
Per-cohort within/between scale g_c (probit blend = event mean + g_c * within-centred), 4 event folds: by h_len -0.00000, by u_imp -0.00003, by
delay +0.00000 (every pick g = 1; in-sample h 1-4 curve -0.00009 at 0.9, -0.00004 at 1.1). User choice temperature: within AUC 0.835-0.840
across has-click-rate quintiles, g by quintile -0.00002, g = 1 + a * logit(rate) -0.00008 to -0.00038. Item prior per h_len cohort: item CTR
-0.00006, log impressions -0.00005. Per-click co-click PMI (LightGBM residual on h 1-4 rows) +0.00000, noise +0.00000. Together with Q48 and
F4: the blend's cross-event and cross-cohort coupling is at its optimum; only new row-level information or a cohort-matched model (F5) can move
h 1-4 or delay >= 48 h.

<!-- fm-discoverer round 3 (2 Nov 08:45-09:50, target: NEW within-slate information stacked on A1). Diagnostics docs/LOOP_feinmaster/diag/fm_d3_{common,geom,ctx,geom2,perdim}.py (+ .out),
     all gated as a within-event-centred linear residual OVER A1 (data/fm_exporesid_va.npy): s = A1 + g * cen(z), g by AUC grid on 3 user folds, delta on the 4th
     (one event per user in the pool, so user folds = event folds), noise control -0.000016 (2/4). Peaks 1.60-1.89 GB (fm_peak.py), 120-380 s each, RAM gate 2 GB.
     Verdict in numbers: 38 columns tested; the only direction above noise is the RECENCY-weighted exposure profile (F9, +0.000036, below the +0.00005 bar);
     exposure geometry beyond the cosine (F10), slate composition (F11) and time / trend / repeat / label-split context (F12) are closed. -->

## F9 [DEAD: fm_gate +0.00029 gross includes A1 (+0.00024 same folds); increment over A1 +0.00004 4/4 < +0.00005; no A2] Recency-weighted exposure profile as a third fixed term over A1
**Mechanism.** A1's profile e_u is the flat mean of the item exposure factors over every base impression. If the recommender's exposure state drifts
(its candidate pool for a user moves with its own feedback), the impressions nearest to the target event carry more of the exposure direction the
target slate was drawn from, and the cosine to a recency-weighted profile e_u(tau) = sum w_t f_i / sum w_t, w_t = exp(-age/tau), should order the
slate better than the flat one. Orthogonal to A1's terms: Spearman of cen(rec - flat) vs cen(ex_cos) -0.18 to -0.39.
**Evidence (`fm_d3_geom.out`, `fm_d3_geom2.out`).** Residual over A1, age from C4: tau 24 h +0.000024 (4/4), 48 h +0.000033 (3/4), 96 h **+0.000036**
[8e-5 4e-5 -1e-5 3e-5] (3/4), 168 h +0.000035 (3/4) (base age range is only 96 h on the val split, so the plateau is a mild tilt, not a cut-off).
Age from the TARGET event time (what eval has, delays to 168 h): tau 24/48/96/168 h +0.000023/+0.000029/+0.000033/**+0.000034 all 4/4** (g 0.015).
Mirror: recent-only (age <= 48 h) minus flat +0.000017 (4/4), old-only minus flat -0.000012 (0/4): the sign is recency. **Warning:** the same tilt on
A1's own history-augmented profile B is -0.000008 (2/4) at 48 h and -0.000022 (0/4) at 168 h (warm-up history entries are 2-3 weeks old, so aging
them removes most of A1's +0.000066 history increment); the term must be built on the OLD profile (base impressions only) and stacked beside A1's
two terms, not replace them. By delay bin (g 0.015, in-sample): 0-12 h +0.00002, 12-24 h +0.00008, 24-48 h -0.00004, 48-72 h +0.00010 (3,973 events).
Cohorts (A1 -> A1 + best OOF): h 1-4 0.74905 -> 0.74917, delay48 0.79189 -> 0.79208, new user / empty unchanged. Standalone within AUC of the
recency cosine is below the flat one (0.5695 vs 0.5696; target-time 0.5678), i.e. it is a correction term, not a better feature. Noise -0.000016.
Expected net held-out gain +0.00002 to +0.00003 (below the keep bar; listed because it is the only non-noise direction in 38 columns).
**Prototype test (done; the OOF exists).** `data/fm_d3_geom2_best_va.npy` = A1 + g * cen(cos(f_i, e_u(tau = 96 h from C4)) - ex_cos_old), g per fold
0.015-0.02, pool row order, RVA `data/fm_pool_rva.npy`. Executor: `fm_gate.py d3rec:data/fm_d3_geom2_best_va.npy:data/fm_pool_rva.npy` (10 min, 0.6 GB);
pass only if the gross delta is >= +0.00009 (artefact +0.00004 + bar) with >= 3/4; otherwise mark DEAD and stop. Optional 3-min variant: the
target-time version (tau 96 h, 4/4) by re-running `fm_d3_geom2.py` with the save line pointed at `rec tgt tau 96`.
**Gate spec.** fm_gate of the OOF as above, net of the +0.00004 artefact; then, if kept, `fm_a1_exporesid.py` with a third fixed term
G3 = 0.015 * cen(cos_rec96 - cos_flat) and the full-val Caruana `--csv`.
**Build spec.** In `fm_a1_exporesid.py` add `prof_cos(Fi, base_u, base_i, exp(-age/96h))` on the OLD factors (base + own slates, no extras); age from
the cutoff (C4 val, C7 eval; eval base is all train rows, ages 0-168 h from C7) or from the target event time (val 4/4; eval delays to 168 h, so
ages run to 336 h: tau 96 h clips the oldest to 3%, which is the val-untested part; prefer age-from-cutoff for the first build, it is identical
in form on both splits). Eval: `data/fm_exporesid3_ev.npy`, same mapping checks as A1. Peak ~1.9 GB val, ~2.2 GB eval.
**Leak note.** Label-free: base impressions strictly < cutoff with their event times, the event's own slate, no history timestamps used by the
recency term (history enters only through A1's B term as before); g fixed from the val cross-fit; eval labels never touched.

## F10 [DEAD: diagnostic `fm_d3_geom.out`, `fm_d3_geom2.out`, `fm_d3_perdim.out`] Exposure geometry beyond the cosine (dot product, split cosines, item norm / factor 0 / impression count, slate rank, per-user gain, per-dim weights)
Residual over A1, 4 user folds (noise -0.000016): ex1_17 dot -0.000005; cosine on dims 1-8 -0.000011, dims 9-23 -0.000022; item |f_i[1:]| -0.000013;
item factor 0 -0.000010; item log impressions -0.000008; item log distinct users -0.000009; ex_cos slate rank -0.000004; ex_cos minus slate max
-0.000005; per-user gain cen(ex_cos) x log u_imp -0.000009, x h_len -0.000008, x |e_u| +0.000003 (3/4); time-bucket-specific profile minus flat
-0.000014, same-bucket minus other-bucket -0.000022 (pre-C4 CTR by tb 0.0628-0.0633: no time-of-day effect in the simulator). Per-dim weights
(exd1..23, hinges, signs) need a multi-column estimator: an L2 logistic over A1 scores exd1..23 -0.00038 vs 23 noise columns -0.00016 and hinges
-0.00077 with the A1 probit as a free column, but the same estimator gives the flat ex_cos (AUC-grid g = 0) -0.00019, i.e. the logistic likelihood
and the AUC objective disagree at this scale and no multi-parameter residual is trustworthy here (consistent with F1's GBDT lesson). The pool's
GBDT families already see exd_j and ex_nimp. A1's cosine is the whole of the exposure-geometry signal that a low-variance residual can carry.

## F11 [DEAD: diagnostic `fm_d3_geom.out`, `fm_d3_ctx.out`] Slate composition as evidence (exposure-space and taste-space centrality, coherence, row position)
Own-slate centrality cos(f_i, other 9) in exposure space -0.000008 (rho vs ex_cos +0.72: for new users it IS ex_cos); cos(f_i, base-only profile)
-0.000003; ex_cos x slate coherence +0.000001; centrality x coherence +0.000003 (3/4, inside noise); taste-space slate centrality (pre-C4 click SVD
k = 9, factor 0 dropped) -0.000014 (0/4), on h <= 4 rows -0.000006; row position 0..9 -0.000004. Confirms `docs/SLATE_EVIDENCE.md` and the README
("slate composition carries no usable signal") over A1 as well.

## F12 [DEAD: diagnostic `fm_d3_ctx.out`] Time, trend, repeat and label-split context as within-slate columns
Item x time bucket CTR deviation (pre-C4 labels, Beta 50) +0.000005 (4/4, g negative, inside noise); item x day type: impossible on the val split
(every pre-C4 base row has dt = 0 while 26.9% of val target events have dt = 1), and the marginal tb CTRs are flat, so nothing to build. Item CTR
last 24 h minus overall -0.000026; impression-share trend -0.000009; item age +0.000000; item staleness -0.000017; item age x history age +0.000003
(2/4). Repeat exposure: log1p prior impressions +0.000008 (4/4, g -0.01), prior click flag +0.000013 (3/4, g -0.01 to -0.015: the pool slightly
over-scores already-clicked items, 2.5% of rows), shown-never-clicked -0.000007. Label-split exposure profiles: cos to the clicked-exposure profile
minus ex_cos -0.000020, skipped-exposure -0.000002, clicked-minus-skipped direction -0.000014: the recommender does not steer exposure toward what
the user clicked beyond what the flat profile already holds. Controls: item CTR -0.000016, taste cos(v_i, clicked mean) -0.000011 (the pool
carries it). 1.60 GB, 350 s.

<!-- fm-discoverer round 4 (2 Nov 10:00-10:20, target: a NEW information source, or proof the area is spent; val -> eval mismatches).
     Diagnostics docs/LOOP_feinmaster/diag/fm_d4_{struct,delay,far,evalmix,items,itemblend}.py (+ .out), all over A1 (data/fm_exporesid_va.npy) with
     the fm_d3_common harness (4 user folds, noise -0.000016), peaks 0.34-1.09 GB, 8-360 s each. 46 columns tested; the only one above noise is a
     re-read of the dead F9 recency term under eval cohort weights (F13). Verdict: THE AREA IS SPENT within the claim; A1 is the loop's result, and it
     carries to eval's mix (+0.000171 to +0.000184 eval-weighted vs +0.000193 val; its information source is flat in delay to 144 h on the far split). -->

## F13 [DEAD: coordinator decision 2 Nov (Nihal): +0.00004 over A1 under the standard gate < +0.00005; not built] F9 recency term re-read under the eval cohort mix (+0.000052 4/4 eval-weighted vs +0.000036 val)
**Mechanism.** The recency-weighted exposure profile (F9, `data/fm_d3_geom2_best_va.npy` = A1 + 0.015-0.02 cen(cos_rec96 - ex_cos_old)) gains at
long delays (F9: 48-72 h +0.00010 in-sample, 0-12 h +0.00002). Eval holds 2.03x val's share of delay >= 48 h events and 9.4% beyond 72 h, so the
val gate under-weights exactly the cells where this term acts. Re-weighting val events to the eval cell mix (delay bin x h_len bin x new-user;
39 cells, all present on val; weights 0.81-1.16 for 80% of events, max 2.79) is a leak-free re-reading of the same OOF.
**Evidence (`fm_d4_evalmix.out`).** F9 increment over A1 on the same 4 user folds: unweighted **+0.000036 [8e-5 4e-5 -1e-5 3e-5] (3/4)**; eval
cohort weights **+0.000052 [1.1e-4 3e-5 1e-5 6e-5] (4/4)**; eval cohort x item-evidence weights **+0.000049 [9e-5 0 1e-5 9e-5] (4/4)**. A1 itself:
+0.000193 -> +0.000178 (cohort) / +0.000171 (cohort x item) / +0.000184 (item only), all 4/4, i.e. A1 carries to the eval mix at 0.89-0.95x.
A1 + F9 together vs the blend: +0.000229 -> +0.000230 / +0.000219 (4/4). Caveat: the far split (`fm_d4_far.out`) shows the flat profile does
NOT go stale beyond 72 h (ex_cos old within AUC at C2 by delay 0.564/0.564/0.557/0.563/0.557/0.555 to 120 h; B variant 0.581/0.585/0.576/
0.579/0.588/0.590), so the long-delay gain of the recency term is not a staleness correction and need not grow beyond 72 h. Expected net held-out
gain on eval: +0.00004 to +0.00005, i.e. at the keep bar and far below the +0.00015 a new CSV needs on its own.
**Prototype test.** Done (the OOF exists). Nothing further to compute on val; the loop's gate (`fm_gate.py`, unweighted) already read +0.00004 (F9).
**Gate spec.** None that passes under the loop's rules; this item exists so the coordinator can decide whether an eval-weighted reading counts.
If yes: add G3 = 0.015 cen(cos_rec96 - ex_cos_old) (age from the cutoff) as a third fixed term to `fm_a1_exporesid.py` in the SAME file as A1
(no separate CSV), re-run the eval build + `fm_gate.py --csv`; expected total +0.00024 -> +0.00028 gross on val.
**Build spec.** As F9's build spec (OLD factors, base impressions only, age from the cutoff; peak ~1.9 GB val, ~2.2 GB eval).
**Leak note.** Label-free term; g fixed from the val cross-fit; the eval weights use eval's label-free cell shares only (delay, h_len, u_imp,
pre-cutoff item click counts); no eval labels.

## F14 [DEAD: diagnostic `fm_d4_far.out`, `fm_d4_delay.out`] The eval delay shift (to 168 h) as a val -> eval mismatch for the blend or A1
**Far split (F6 harness realised for A1's information source; cutoffs C1 and C2, targets = each user's first event >= C, delays to 144 / 120 h,
train labels only):** within-event AUC of ex_cos old by delay bin, C1: 0.548/0.547/0.546/0.543/0.537/0.541/0.527 (0-12 ... 120-144 h; 11,674 ...
565 click events); C2: 0.564/0.564/0.557/0.563/0.557/0.555; history-augmented B: C1 0.575/0.578/0.586/0.569/0.574/0.590/0.569, C2 0.581/0.585/
0.576/0.579/0.588/0.590. At fixed u_imp > 0 (the staleness test proper) C2: 0.567/0.566/0.561/0.579/0.559/0.574. Flat within bootstrap noise
(SE 0.01-0.02 in the far bins): the exposure profile built before the cutoff is NOT stale at 72-144 h, so A1 carries to eval's far events.
**Val, delay-dependent gains over A1 (4 user folds):** cen(ex_cos) x zc(log delay) +0.000002 (3/4); x (delay >= 48 h) -0.000020 (0/4); A1 residual
x zc(log delay) -0.000004; x zc(log1p u_imp) -0.000007; x zc(log1p h_len) -0.000004; triple -0.000004. The in-sample optimal g of cen(ex_cos) does
fall with delay (0.045 / 0.030 / 0.015 / 0.005 for 0-12 / 12-24 / 24-48 / 48-72 h; by u_imp 0.005 / 0.020 / 0.030 / 0.040 for 0 / 1-20 / 21-60 /
61+) and A1 - blend within AUC by delay is +0.00047 / +0.00016 / +0.00016 / -0.00027, but the optimum is flat enough that no held-out interaction
reads above noise; ex_cos's own within AUC is flat in delay on val (0.574 / 0.568 / 0.565 / 0.569).
**Eval vs val by delay bin (pool scores mapped through rowid, no labels):** the event mean of probit(blend) at fixed h_len continues val's trend
smoothly to 168 h (h 1-4: val +0.163 ... +0.206 at 0-72 h, eval +0.175 ... +0.258 at 0-144 h; h 20: val -0.099 ... +0.011, eval -0.117 ... +0.126);
within-event sd falls smoothly (val 0.991 -> 0.805; eval 1.007 -> 0.688 at 120-144 h); within-event Spearman rglgb vs the sphere sub-blend falls
smoothly (val 0.913 -> 0.882; eval 0.928 -> 0.865); the A1 residual's within sd is flat (0.0346-0.0373). Nothing breaks beyond 72 h; there is no
delay correction to build. Together with Q43 / F7 / F8: the delay channel is closed on both sides of 72 h.

## F15 [DEAD: diagnostic `fm_d4_struct.out`] Session / activity channel and new-user history timing over A1
**Structure (label-free):** no duplicate items inside any slate (0 / 686,824 train, 0 / 52,939 eval); 1,411 user-minutes with 2-3 events; events per
user-day mean 2.79 (p99 14); inter-event gaps median 3.85 h, 20.8% < 1 h. **Big raw effects, all already in the pool:** pre-C4 has-click rate by
gap since the user's previous event (h 10-19: 0.584 at < 10 min, 0.563 at 10-60 min, 0.608 at 6-24 h, 0.666 at 48-96 h; first train event of the
user 0.641) and by previous-event-clicked (h 1-4: 0.512 vs 0.603; h 20: 0.592 vs 0.672; val u_imp > 0: 0.571 vs 0.662). **Over A1 (event-level
columns, 4 user folds; event-level noise -0.000003):** log gap since the last pre-C4 event -0.000001; log pre-C4 idle -0.000013; previous event
clicked -0.000005 (u_imp > 0: -0.000008); clicked x log gap -0.000003; idle < 1 h -0.000004; log delay -0.000002. **New users (u_imp = 0 with
history, 2,535 events):** history click density -0.000005, age of the last history click +0.000002, history span -0.000002, h_len +0.000002.
**Within-event history recency (taste SVD k = 9 on pre-C4 clicks + warm-up history):** cos to the last-1 / last-3 history clicks minus the all-
history mean +0.000002 / -0.000001 (new users +0.000003 / +0.000006), recency-weighted (tau 7 d) minus flat -0.000003: no taste drift inside the
history either (README: user taste does not drift). rglgb and the GBDT families carry the whole activity channel; F7's conclusion holds over A1.

## F16 [DEAD as a gated item; cross-loop NOTE for the final-file greedy] Item-evidence mismatch val -> eval: val is 2.2x as cold-item-heavy as eval
**Finding (`fm_d4_items.out`, label-free counts + pre-cutoff labels):** all 50,000 items exist from day 0 (49,996 first shown on day 0; no item cold
start), but the ITEM CLICK EVIDENCE at the cutoff differs: rows whose item has < 5 pre-cutoff clicks are **40.9% of val rows (4-day base) vs 19.1% of
eval rows (7-day base)**, flat in delay on both; 0 clicks: 3.2% vs 0.7%; 20+ clicks: 8.1% vs 22.0%; items with 200+ pre-cutoff impressions 15.2% vs
35.8%. Row AUC of the blend by item click bin: 0 clicks 0.751, 1-4 0.797, 5-19 0.828, 20-99 0.842 (A1 +0.0008 / +0.0002 / +0.0002 / +0.0001). So
the val gate (and the full-val Caruana weights of the team file) weight cold-item rows 2.2x what eval holds; eval-weighted (event x item cells) the
blend reads 0.8276 vs 0.8175 unweighted, consistent with the board being above val.
**Over A1 (`fm_d4_itemblend.out`, 4 user folds):** item-evidence-dependent family mix cen(probit rglgb - probit sphere) x cold item (< 5 clicks)
**+0.000021 [6e-5 -5e-5 8e-5 -1e-5] (2/4)**, x zc(log1p item clicks) -0.000001, x warm -0.000001, the plain difference +0.000009 (3/4, the blend is
at its optimum), x zc(log1p u_imp) -0.000015, x zc(log1p h_len) -0.000014; cen(ex_cos) x cold -0.000006, x warm -0.000014, x log clicks -0.000002;
A1 residual x log clicks +0.000002; item prior control -0.000029. In-sample optimal g of cen(ex_cos) by item bin 0.100 / 0.015 / 0.035 / 0.035
(0 / 1-4 / 5-19 / 20+ clicks): the exposure term matters most for never-clicked items, which eval has 0.22x as often. Within-event AUC on events
whose clicked item has 0 / 1-4 / 5-19 / 20+ clicks: blend 0.726 / 0.774 / 0.822 / 0.845, rglgb 0.718 / 0.769 / 0.817 / 0.836, sphere 0.727 / 0.771 /
0.821 / 0.844: rglgb loses most on cold items, the sphere lineage is the better cold-item model, but the held-out item-dependent mix is 2/4.
**Not ours to build:** the team greedy for the final file (Adarsh). Proposal for the coordinator to pass on: re-run the full-val Caruana of the r6_rg
pool (+ exporesid) with row weights = eval share / val share of the item pre-cutoff click bin (0.219 / 0.485 / 1.157 / 2.718 for 0 / 1-4 / 5-19 /
20+; `fm_d4_evalmix.py` has the code) and compare the weight vectors; if the sphere-lineage weights fall and rglgb's rises, the current file is
tuned for a cold-item mix eval does not have. A1 is robust to this (+0.000184 item-weighted, 4/4). **Leak note.** Item click counts strictly before
the cutoff; the weights use eval's label-free item exposure/click-history only.

<!-- fm-discoverer round 5 (2 Nov 10:30-10:55). Job 1: overlap check of A1 against the box_auto_2 riders (mg_l1b, k20r5lw6g, mg_l14_b0,
     l15_l1xm, l15_l14xm): their VAL_DAY=4 scores exist NOWHERE readable without git (grep of the whole working tree, /home/reddy/fm_pool, /home/user/dl,
     every zip in agent-exchange/ and candidates_feinmaster/, and a filesystem-wide name search: zero hits; the newest exchange zip is the r6_rg pool of
     1 Nov). Files needed from the coordinator: one zip like 2026-11-01_adarsh-to-luka_r6_rg_pool.zip for the box pool, i.e. pool_box_auto_2.npz with
     va_<fam> (479,090 rows in ovn_Rva order, same va_rowidx) and ev_<fam> (529,390, same ev_rowid) for the five riders plus pool_box_auto_2.json with
     the integer weights; then the check is `fm_d3_common.Gate` with s0 = probit(rank(box blend)) + 0.03 cen(ex_cos_old) + 0.02 cen(ex_cos_B - old)
     (fm_a1_exporesid.py terms, 4 user folds, noise -0.000016), and fm_gate.py with POOL pointed at the box pool (fm_cohorts.POOL is a constant; one line).
     Job 2: two diagnostics over A1, docs/LOOP_feinmaster/diag/fm_d5_event.py (1.24 GB, 454 s) and fm_d5_within.py (1.30 GB, 345 s), 54 columns, same
     harness as rounds 3-4 (within noise -0.000016, event noise +0.000000). Verdict in numbers: nothing clears +0.00005; best +0.000018 (F18).
     THE AREA IS SPENT within the claim (rounds 1-5: 138 columns / 20 items; A1 is the only pass). -->

## F17 [DEAD: diagnostic `fm_d5_event.out`] Event-level exposure / slate geometry as has-click terms over A1 (the uncentred side rounds 3-4 never tested)
**Mechanism.** Rounds 3-4 gated every exposure and slate column within-centred (cen() removes the event mean by construction) and F7 gated only
activity columns at event level, so "is this slate drawn from the user's usual exposure region / popularity level" was never read as a P(any click)
term. In the DGP the slate is a popularity-tilted random draw at the user's own popularity level plus history re-shows (RESEARCH_ROUND4 H1/H3), so an
unusual slate (far from e_u, off the user's popularity level) or a slate holding a re-shown click could carry has-click information the rank blend
does not translate from its row columns.
**Evidence (`fm_d5_event.out`).** Has-click AUC alone: history items in slate 0.546, slate mean ex_cos 0.531, coherence 0.528, |e_u| 0.524 (h_len 0.532).
Residual over A1 (event-level, 4 user folds, noise +0.000000): slate mean / max / sd ex_cos -0.000003 / -0.000003 / +0.000000; |e_u| -0.000006;
slate factor 0 -0.000003; slate log impressions -0.000002; lean mismatch +0.000001 (3/4), |mismatch| -0.000002; coherence -0.000008; fraction seen
before -0.000001; history items in slate -0.000006. h <= 4 events only: best history-items-in-slate **+0.000003 (3/4)**; delay >= 48 h only: best
slate sd ex_cos +0.000001. All 11 columns in one L2 logistic -0.001834 (noise columns -0.000051: the multi-column estimator overfits, as in F10).
The pool's lse already carries these event statistics. **Gate / build / leak:** none; label-free columns, val labels only through the cross-fit g.

## F18 [DEAD: best +0.000018 4/4 < +0.00005, `fm_d5_within.out`] Taste x fatigue / re-show interactions over A1 (newest re-shown history click is over-scored)
**Mechanism.** Re-shows are drawn from the visible last-20 history, recency-weighted (newest position re-shown at 0.038 per slate vs 0.004 at 15-19),
and in-history rows click at 0.293. The GBDT families hold in_hist_cnt / rank / age, but round 3 found the pool slightly over-scores already-clicked
items (prior click flag +0.000013, g negative). If the over-scoring concentrates on the newest re-show, or scales with the taste score (fatigue on
seen-but-skipped items should grow with the taste match), a one-parameter correction could exceed the flag.
**Evidence (`fm_d5_within.out`, within-centred, noise -0.000016).** in-history x (newest position) **+0.000018 [1e-5 0 2e-5 5e-5] (4/4), g -0.015**;
in-history flag (control) +0.000013 (3/4); in-history x pc +0.000010 (3/4); ex_cos(c) x pc +0.000011 (3/4, g +0.015); log1p prior imps x pc
+0.000007 (3/4); seen-before x pc +0.000006 (3/4); in-history x 1/h_len +0.000006 (4/4); in-history x (h <= 4) -0.000005; x log position -0.000004;
seen-before-not-in-history -0.000007. Rows: in history 2.5%, seen before 1.8%, in-history & h <= 4 0.3%. The direction is real (4/4, same sign in
every fold, g = -0.015 means the pool scores the newest re-shown click about 0.015 sd too high) but worth +0.00002 at most; it needs a multi-flag
estimator to stack with the taste interaction, and F10/F17 show the multi-column residual is not trustworthy at this scale.
**Prototype test.** Done. **Gate spec.** Only if someone wants the number on fm_gate: OOF = A1 - 0.015 cen(in_hist & newest), expected gross
+0.00026 vs A1's +0.00024 on the same folds, i.e. below the keep bar; not recommended. **Build spec.** None. **Leak note.** Label-free (history
given at prediction time, base impressions < C4); val labels only through the cross-fit g.

## F19 [DEAD: diagnostic `fm_d5_within.out`] Per-user popularity lean (H1) and slate-popularity x item-popularity over A1
**Mechanism.** RESEARCH_ROUND4 H1: users have a real popularity lean (slate sampler and click behaviour share a user parameter), measured +0.0000 as
GBDT stack columns. Over A1 as a single within column, eta_u x zc(log w_i) with eta_u = shrunk (K 20) clicked-minus-shown popularity of the user.
**Evidence.** eta_u sd 0.084 over users with a pre-C4 click; eta_u x zc(log w_i) **-0.000006 (1/4)**, on u_imp > 0 -0.000006; slate popularity level x
zc(log w_i) +0.000006 (3/4); zc(log w_i) control -0.000008. Closed over A1 as well. **Leak note.** Pre-C4 labels only for eta_u.

## F20 [DEAD: diagnostic `fm_d5_within.out`] Bradley-Terry within-slate item appeal (has-click-confound-free item estimator), also cohort-matched
**Mechanism.** Item CTR conflates item appeal with the propensity of the users it was shown to and with P(any) of its slates; a Luce/Bradley-Terry fit
on within-slate comparisons only (pre-C4 click events, MM, prior 20) is the clean within-slate appeal. Cold cohorts have no taste information, so a
clean appeal order is the one item-side thing they could use (F3 used cohort CTR, which was anti-ordered at 0.49).
**Evidence.** BT all: 247,219 click events, log a sd 0.090, corr with log item CTR 0.888; within AUC 0.529 all / 0.521 h <= 4 / 0.519 new user /
0.518 empty (item CTR 0.528 / 0.521 / 0.520 / 0.515; A1 0.805 / 0.726 / 0.731 / 0.568). BT on h <= 4 events only: 11,134 click events, log a sd
0.022, within 0.507 (new user 0.493). Residual over A1: BT all **-0.000005 (2/4)**; BT minus log CTR -0.000020; BT(h<=4) on h <= 4 rows +0.000001
(3/4, g -0.005); BT all on h <= 4 rows -0.000013, on new-user rows -0.000001; BT(h<=4) - BT(all) -0.000017; log item CTR control -0.000027.
With users uniform on the sphere there is no item appeal beyond what the MNL item terms already hold. **Leak note.** Pre-C4 labels only.

## FB1.1 [DEAD: item-side exact Bayes predictive vs MAP within +0.0003 +- 0.0007 (beta 5), +0.0005 (beta 8)] Exact posterior predictive for item vectors
- Mechanism: under the S^7 MNL DGP (slates nearly random: cos(u_hat, shown) +0.015 vs clicked +0.379), items are information-limited (train median 107 impressions, 12 clicks incl. warm-up); an exact posterior predictive E_v[softmax] over item uncertainty might beat the point (MAP / sphfit-style) vectors.
- Evidence: `docs/LOOP_feinmaster/diag/fm_b1_item_bayes.py` (replica, users KNOWN = upper bound; per-item random-walk Metropolis on the sphere, 48 chains x 400 steps from the MAP; 6000 items, M=110 impressions = 7 clicks; 40000 paired test slates; bootstrap SE). beta 5: within plug-in 0.7831, Rocchio 0.7861, MAP 0.7891, post-mean dir 0.7884, Bayes 0.7894 (delta vs MAP +0.0003 +- 0.0007; Rocchio -0.0030 +- 0.0006). beta 8: Rocchio 0.8707, MAP 0.8779, post-mean 0.8782, Bayes 0.8784 (delta vs MAP +0.0005 +- 0.0004; Rocchio -0.0073 +- 0.0006). Outputs `fm_b1_item_bayes_5_110.out`, `_8_110.out` (`_5_220.out` still running in `logs_feinmaster/driver_b1x1.sh` when this was written). Bayes' global gain (+0.006 / +0.008) is cross-event calibration of raw dot scores only; on real data cross-event recalibration of the blend is dead (see dead list), so it does not carry.
- Gate spec / build spec: none (dead). Leak note: replica only, no real labels touched.

## FB1.2 [DEAD: user-side exact Bayes vs MAP/post-mean within -0.0003 (K=13), +0.0000 (K=20); SE ~0.003] Exact posterior predictive for user taste
- Mechanism: same as FB1.1 on the user side (grid posterior, items known).
- Evidence: `fm_b1_bayes_replica.out` (coordinator rerun) K=13: plug-in 0.8011, Rocchio 0.8018, MAP 0.8068, post-mean 0.8059, Bayes 0.8065 within; K=20: Rocchio 0.8169, MAP 0.8152, post-mean 0.8199, Bayes 0.8199. Again the global gain of Bayes (+0.007) is calibration only. The team already scores with vMF posterior features, i.e. it already sits at the post-mean level. The grid (16384 points on S^7) is coarse, which is why FB1.1 uses MCMC instead.
- Gate/build: none. Leak note: replica only.

## FB1.3 [DEAD: at noise, best +0.000014 3/4] Exposure geometry x sphere taste (H1, previous run)
- `fm_b1_expo_sphere.out`: u_hat.v_expo -0.000001 (2/4), expo-profile(sphere).v_sphfit +0.000014 (3/4), noise control -0.000016. cos(v_expo, v_sphfit) is only +0.15 (+0.49 for items with >= 100 clicks): exposure is weak item evidence, and the slates are only weakly taste-aware.

## FB1.note Replica calibration (information, not an item)
- Real val within-AUC of u_hat.v is 0.793 at median evidence (user 13 clicks, item 12 clicks before C4), while a beta-5 replica with plug-in on BOTH sides at K=13/M=12 gives 0.7007 (K=30/M=30: 0.7814; `fm_b1_ceiling.out`). So the real data carries more information per click than beta 5. The fitted beta_hat (3.4 -> 4.7, rising with evidence) is attenuated by estimation noise, and the true beta is likely >= 6 (replica oracle 0.889 at beta 6, 0.927 at beta 8).
- On the replica, the gap between point estimates and the exact Bayes predictive is <= 0.0005 within at both beta 5 and beta 8, on both sides. So the gap from the blend (0.8052 within) to the oracle comes from information, not from the estimator. No taste-model change reaches the +0.0010 bar. That leaves new information sources, and every one tried so far (exposure, time, slate, activity) is dead.

## FB2.1 [DEAD: per-user has-click split-half r -0.002..-0.06; z_user over A1 -0.000003 (0/4)] Per-user no-click utility c_u as a trait
- Mechanism tested: if the outside option c_u is a user trait, the per-user has-click rate predicts P(any) of the eval event.
- Evidence (`docs/LOOP_feinmaster/diag/fm_b2_hc.out`): the split-half correlation of user P(any) (days 0-2 vs day 3) is -0.0015 / -0.0081 / -0.0596 for users with >= 3/5/10 events per half. Over-dispersion vs binomial is an excess sd of 0.03 at most. P(any) is also not predictable from taste direction (ridge R2 <= 0 with poly degree 1-3 on u_hat, 18,320 users), and item CTR is not predictable from v (R2 0.0002). Has-click is not Markov after removing the user mean (prev-event diff -0.0007 at 0.5-24 h gaps, -0.009 below 0.5 h). corr(A1 event level, z_user) is +0.005, so A1 does not lean on it. Gate over A1: z_user (global) -0.000003 (0/4), partial-out -0.000003.
- Facts established: c is a global constant. Users and items are uniform on S^7 (sphfit NN-cosine distribution matches uniform; covariance eigenvalues 0.123-0.127). Exposure rates are stationary (daily count r 0.90, all 50k items shown on day 0). The timing profile does not predict taste (user R2 <= 0 from hour/day/rate on 20k users; item R2 <= 0 from the exposure time profile). Post-C4 histories add only +2.4% warm-up clicks (13,917). Every train-window history click matches a labelled row.
- Leak note: pre-C4 labels only.

## FB2.2 [DEAD: exact per-user MAP of u given sphfit V == click mean: within 0.7934 vs 0.7931; over A1 +0.000017 (3/4)] Exact user MAP under the full MNL + outside-option likelihood
- `fm_b2_umap.py` / `.out` (beta 6, c fitted 3.5, concave projected-gradient fit on the unit ball). Given sphfit items, the skips and no-click events add nothing to the click-mean user on real data.

## FB2.3 [DONE (pass, fm-executor 15:27): A1+0.105cen(b14) +0.00032 4/4 over A1 in fm_gate (net +0.00028), box +0.00020 4/4 (net +0.00016) -> QUEUE_A A2; was: +0.000289 4/4 (beta 14), +0.000273 4/4 (beta 9), +0.000220 4/4 (beta 6), +0.000122 4/4 (beta 4); noise -0.000016] Full JOINT MAP of the DGP (users AND items free on S^7) as a new taste family
- Mechanism: sphfit trains V against an amortised Rocchio user (q = click mean - alpha * skips), so it is not the MAP of the generative model. Here both U (54k x 8) and V (50k x 8) are free on the unit ball. The likelihood is the exact 11-way MNL with a constant outside option c, plus the slate-less warm-up clicks as b u.v (exact up to a constant because slates are taste-blind and c is constant, see FB2.1). Blocks alternate concave projected-gradient steps (Nesterov, per-row step 1/L) from the sphfit start, for 2 to 4 outer rounds.
- Evidence (`fm_b2_joint.py`, outputs `fm_b2_joint_{4,6,9,14}.out`, mix `fm_b2_jointmix.out`; peak 1.27 GB, about 3-5 min each): standalone within AUC is 0.7958 / 0.7952 / 0.7932 / 0.7902 at beta 4 / 6 / 9 / 14, vs A1 0.8054. Within Spearman vs A1 is 0.943 / 0.938 / 0.930 / 0.918, so it is diverse: the gate g is about 0.10, three times the usual. The residual over A1 rises with beta and plateaus at about +0.00029, with all folds at +0.00021..+0.00035. The sum of the 4 betas gives +0.000236. (The `multi` lines at -0.05 are a broken IRLS scale on the A1 offset; ignore them.) This is below the +0.0010 bomb bar but is the largest 4/4 residual in this loop after A1.
- Gate spec: `fm_d3_common.Gate.one(cen(u.v))` over A1, then `tools/loop/fm_gate.py` as a pool family (val va_joint, ev_joint). Accept at >= +0.00015 4/4.
- Build spec: (1) refit at the final cutoff C = T0 + 7 days with all train events and the warm-up clicks from train and eval histories, at beta 9 and 14, 2 outer rounds. (2) Use u.v as a pool family (val from the C4 fit, eval from the C fit), and as LightGBM features (u.v, rank within slate, |U|, |V|). (3) Try a vMF prior / early stopping on V: within AUC peaks at outer round 1-2 and degrades after that.
- Leak note: the val fit uses events and clicks with ts < C4 only (pool rows are at or after C4). The eval fit uses everything before C plus the eval histories (clicks strictly before each eval event). No eval labels are used.

## FB3.1 [DEAD: time-split agreement == random-split agreement; later half +0.0022 within on val vs random +/-0.0003] taste drift of items/users
**Mechanism.** If item or user vectors drift in the simulator, a recency-aware joint fit would beat the static one. Untested on the item side.
**Evidence (`fm_b3_struct.py drift`, `fm_b3_drift.out`, peak 1.00 GB, 477 s).** One side held at joint b14. The other side was refitted
(exact MNL, no warm-up) on days 0-1 vs days 2-3 and on random event halves. Mean cos(A,B) for items, time vs random, by click bins:
0.3998/0.4015, 0.6278/0.6332, 0.7953/0.8022, 0.8887/0.8944. For users: 0.3915/0.3933, 0.6120/0.6112, 0.8148/0.8155. Val within for V
fitted on days 2-3 vs days 0-1 is +0.0022 (random halves -0.0003); for U it is +0.0029 (random -0.0024). Any item drift is at most about
0.006 cos per 2 days, too small to reach +0.001 (consistent with F9/F13 at +0.00004). Gate spec: none. Build spec: none.
Leak note: only events with ts < C4, scored on pool rows at or after C4.

## FB3.2 [DEAD: -0.000002 / -0.000005 over A1+joint14] accidental-click mixture likelihood (robust joint MAP)
**Mechanism.** If a fraction eps of clicks were taste-blind, a robust likelihood (1-eps) MNL + eps a/10 would discount outlier clicks
when estimating U and V. The within order for fixed vectors does not change, so any gain must come from better vectors.
**Evidence (`fm_b3_mix10.out`, `fm_b3_mix25.out`, peak 1.20 GB, about 250 s each).** The fit is warm-started from joint b14 with 2
outer blocks. With eps 0.1: within 0.7856 (joint b14 0.7891), +0.000219 4/4 over A1, -0.000002 over A1+joint14, Spearman vs blend 0.903.
With eps 0.25: within 0.7845, -0.000005 over A1+joint14. Noise control -0.000022. Val within-loglik prefers larger eps and smaller beta,
but that reflects plug-in overconfidence from estimation noise, not a mixture DGP: refitting with eps lowers within AUC.
Leak note: same as FB3.1.

## FB3.3 [DEAD: item norm alone -0.000009, free-radius fit -0.000004 over A1+joint14] item temperature / item scale
**Mechanism.** If items had different taste strength (|v| not equal to 1, a multiplicative appeal), a joint MAP with a free radius would
recover it. This differs from the dead additive item appeal (F3/F20).
**Evidence (`fm_b3_rad20.out`, peak 1.07 GB, 278 s).** Radius capped at 3 with prior 0.5*20*(|v|-1)^2. All norms move to about 3
(q05 2.10), which acts as a global beta of about 40. Within 0.7837 (worse than 0.7891), -0.000004 over A1+joint14. The per-item norm
as a column gives -0.000009 (3/4, noise level). No item-scale structure was found. Leak note: same as FB3.1.

## F21 [DEAD: -0.000002 (0/4) over A1+A2; jointly fitted exposure coefficient a = 0.013 per sd, new u.v corr 1.0000 with j14] Exposure term inside the joint MNL utility (fm-discoverer round 6)
**Mechanism.** A1's exposure signal moves into the likelihood. The utility is z = 14 u.v + a x_ui, where x = A1's ex_cos (SVD of impressions < C4, k 24, pw 0.5; user profile = mean item exposure coordinates). The coefficient a is fitted by Newton jointly with U and V. Warm-up clicks get + a x. The hope was that taste net of exposure, or the joint full utility, beats A1 + A2 added afterwards.
**Evidence (`diag/fm_d6_joint.py expo`, `fm_d6_expo.out`; peak 1.91 GB, 378 s; same code path as A2, beta 14, OUTER 2, sphfit start).** a converges to 0.0127 nats per unit-sd x, so exposure carries almost no click information once taste is free. The new u.v has within 0.7891 and corr 1.0000 with j14. Over A1 it gives +0.000290, against j14's +0.000289. Over A1+A2 (s0 = `data/fm_a1joint14_va.npy`): new u.v -0.000002 (0/4); full utility 14 u.v + a x -0.000002 (0/4); replace column cen(new) - cen(j14) +0.000038 (3/4). That last number is inside the numeric-jitter floor: the same column for an identical refit (`fm_d6_base.out`) reads +0.000021 (3/4). Noise controls -0.000022 / -0.000010. The A1-style ex_cos column alone still reads +0.000031 (4/4) over A1+A2, which is below the bar.
**Gate/build spec:** none. **Leak:** impressions, slates and labels with ts < C4, history clicks < T0, own slate for target x; labels only in the gates.

## F22 [DEAD: c by time bucket -0.000002 (0/4), per-user c_u -0.000003 (0/4), MNL log p uncentred +0.000011 (4/4) < +0.00005] Outside option inside the joint likelihood (fitted c, per-cohort / per-user c, MNL probability as score)
**Mechanism.** The constant c = 3.5 is replaced inside the joint fit by c fitted per (time_bucket, day_type), or by c_u per user (Gaussian prior lambda 2). The joint fit's own P(click | slate) is also tried as a global (uncentred) column.
**Evidence (`fm_d6_joint.py cfit` / `cuser 2`, `fm_d6_cfit.out` / `fm_d6_cuser2.out`, peaks 1.26 / 1.28 GB, 210 / 234 s; `fm_d6_cheap.py`, `fm_d6_cheap.out`, 0.64 GB).**
- The first cfit run diverged: a full Newton step from p0 ~ 0 reached c ~ 1e10. It was rerun with steps clamped to +-0.5 and a lambda 1 prior.
- Fitted c is 7.08-7.12, flat across the 4 time buckets (spread 0.04). Days 0-3 are all weekdays, so day_type cells are empty. U is worse: +0.000217 over A1 against +0.000289 for c = 3.5. The fixed lower c acts as a useful regulariser. Over A1+A2 it gives -0.000002 (0/4).
- c_u has sd 0.80 (0.87 for users with 5+ events), mean 4.2. Over A1 +0.000274; over A1+A2 -0.000003 (0/4).
- Cheap columns from the cached b14 fit: uncentred MNL log p +0.000009 / +0.000010 / +0.000011 (4/4) at c 2.5 / 3.5 / 4.5; event P(any) between-only <= +0.000003 (2/4); event max z -0.000004.
**Gate/build spec:** none. **Leak:** as F21.

## F23 [DEAD: best beta 9 on h1-4 +0.000020 (3/4, folds -7e-5..+7e-5); exposure-based U prior -0.000005 / -0.000008] Per-cohort joint fits for new / light users (cohort beta, cohort weight, shrinkage of U toward an exposure prior)
**Mechanism.** (a) Light cohorts use a different joint beta (4 or 9) instead of 14, or get their own A2 weight. (b) A Gaussian prior on U toward the impression-Rocchio direction m_u (mean V over the user's slate items < C4), with strength 14^2 LAM. It matters only where the likelihood curvature is small (light users).
**Evidence (`fm_d6_cheap.out`; `fm_d6_joint.py prior 0.5 / 0.1`, `fm_d6_prior{0.5,0.1}.out`, 1.25-1.28 GB, 186-245 s).**
- (a), over A1+A2:
  - beta 9 instead of 14: on h1-4 +0.000020 (3/4); on light (h<=4 or new) +0.000018 (3/4); on new -0.000002; on empty -0.000004; on delay48 -0.000009.
  - beta 4 on light: +0.000007.
  - extra A2 weight: on h1-4 +0.000009 (2/4); on new -0.000004; on empty +0.000002; on light -0.000001.
- (b) The exposure prior carries no taste. Mean cos(U14, m_u) = 0.061; m_u's own column has within AUC 0.5355 and gives -0.000012 (0/4) over A1+A2. LAM 0.5 destroys U (+0.000004 over A1). LAM 0.1 gives within 0.7821, +0.000169 over A1 and -0.000005 (1/4) over A1+A2.
- New users (u_imp = 0) have no pre-C4 slates, so no exposure prior exists for them.
**Gate/build spec:** none. **Leak:** as F21.

**Round 6 verdict (fm-discoverer, 2 Nov 20:20):**
- Nothing joint-MAP-adjacent reaches +0.00005 over A1+A2. Every refit variant's u.v lands within the jitter floor of j14 (+-0.00004; identical-refit replace +0.000021).
- Exposure is not a click term given taste (a = 0.013). The outside option is flat in time and its MLE level hurts U. Light-cohort beta or prior changes are at noise.
- A2 (constant c = 3.5, beta 14, ball, no prior) is the local optimum of this family.

<!-- fm-discoverer round 7 (3 Nov ~11:05, Fable, `diag/fm_d7_*`, drivers d7a, d7b). Gate: fm_d3_common.Gate.one over s0 = combo6_va (4 user folds, seed 0); noise controls -0.000021 (within) / -0.000007 (global). -->

## F24 [DONE -> A5 (fm-executor 3 Nov): keep PASS over combo6 +0.000090 4/4, combo10bag4 +0.000085 4/4, combo8 +0.000090 4/4 (g fixed 0.07 +0.000091/+0.000087/+0.000092); 4th fold draw 2/4; below CSV bar alone; eval side built data/fm_f24_ev.npy] User posterior-PREDICTIVE click probability (importance-sampled user uncertainty in the joint b14 MNL) as one uncentred global column
**Mechanism.** A2 and every pool family score with point estimates of u. Under the MNL with outside option the calibrated row probability is p_i = E_{u|data}[exp(14 u.v_i) / (sum_j exp(14 u.v_j) + e^c)]. Posterior width differs a lot between users (Laplace kappa 1%-99%: 0.3-284), so the predictive moves rows of different events by different amounts. That is a cross-event (global AUC) correction which neither a within-centred column nor an event-level P(any) carries. The plug-in log p is the F22 control and stays at noise. Per user, the posterior on S^7 (uniform prior; likelihood = the pre-C4 events' exact 11-way MNL + warm-up clicks as 14 u.v; V fixed at the joint b14 MAP) is sampled by self-normalised IS from a vMF at the MAP direction (kappa = 0.7 x tangent Laplace curvature, K = 96; ESS median 57).
**Evidence (`diag/fm_d7_bayes.py`; `fm_d7_bayes.out`, `fm_d7_bayes_K192_s1.out`, `fm_d7_bayes_ks0.5_s2.out`, `fm_d7_bayes_c10.out`; peak 1.32 GB, 252 s).**
- Standalone global AUC: plug-in log p 0.78823, Bayes predictive 0.79096; within-event unchanged (0.7893 / 0.7884).
- Residual over combo6, column std(log p_pred) (uncentred):
  - K96 / kappa 0.7 / seed 0: **+0.000085 [8 3 10 13]e-5 (4/4)**, g 0.07-0.08.
  - K192 / seed 1: +0.000081 (4/4).
  - kappa 0.5 / seed 2: +0.000089 (4/4).
  - Over box2_combo10bag4: +0.000081 [9 3 9 12]e-5 (4/4).
- Controls and decompositions over combo6:
  - Plug-in log p: +0.000012 / +0.000005 / +0.000005 (3/4, 4/4).
  - Bayes - plug-in log p: +0.000027 to +0.000073 (3-4/4).
  - Within-centred predictive: +0.000006 (3/4).
  - Event log P(any) (between only): +0.000003 (2/4).
  - Predictive p (not log): +0.000008.
  - The gain needs the log-probability row column. Its within part and its event part are each at noise alone.
- Item-side uncertainty (F25) adds nothing on top: joint user x item +0.000083 vs user-only +0.000072 in the same K64 run.
**Cohorts (`fm_d7_bayes.out`; cohort AUC / within for combo6 -> +F24 OOF).**
- all 0.81880 / 0.80640 -> 0.81888 / 0.80658.
- new_user 0.75021 / 0.73116 -> 0.74997 / 0.73165.
- empty 0.58075 / 0.56744 -> 0.58060 / 0.57019.
- h1_4 0.75035 / 0.73745 -> 0.75015 / 0.73795.
- delay48 0.79268 / 0.77764 -> 0.79294 / 0.77769.
- The column restricted to a cohort's rows is at or below noise: new_user -0.000005, empty +0.000000, h1_4 -0.000009 (0/4), delay48 -0.000000.
- So the gain is the cross-event placement of mid/heavy-history rows, not the weak cohorts. It sharpens within-slate order in the light cohorts slightly, but costs them a little in-cohort global AUC.
**Gate spec.** OOF = combo6_va + g * std(log p_pred), g fixed 0.07 (fold picks 0.065-0.08). Run `tools/loop/fm_gate.py` / the box pretest as a one-column fixed residual over the current team pick. Average the predictive over 3 seeds (K 96, kappa 0.5-0.7) before the log. Keep at >= +0.00005 (3/4). Expected about +0.00008 (4/4). Same column over combo10bag4: +0.000081.
**Build spec.**
1. Write `fm_d7_bayes.py` ev mode, copying `fm_a2_joint.py ev`:
   - U, V from `data/fm_b2_joint_b14_ev_{U,V}.npy` (C7 fit).
   - Events with e_ts < T0 + 7 d.
   - Warm-up keys: train histories with h_ts < T0, plus eval.npz history clicks strictly before their own eval event, deduped against the train warm-up and labelled train clicks (the A2 recipe).
   - For eval.npz events (users e_user, items r_item grouped by r_ev, eval row order): compute p_pred per row and save `data/fm_d7_bayes_ev.npy` = log p_pred in eval.npz row order.
   - Users with no evidence get the uniform posterior, so their predictive is flat.
2. Final = combo6_ev (probit-offset scale) + 0.07 * (lp_ev - mean) / sd over the eval rows. The eval cutoff has more evidence, so std on eval's own rows keeps the term's scale; sanity: compare the sd with val's.
3. Peak about 1.5 GB, about 5 min per seed; run through the RAM gate.
**Leak note.** Val: U, V and the posterior use only events with e_ts < C4 (their labels and slates) and history clicks with h_ts < T0; val rows (>= C4) are only scored; val labels enter only the gate's g fit (cross-fitted). Eval: train events (all < C7 <= every eval event) and eval history clicks strictly before each eval event; eval slates enter only as the scored candidates; no eval labels.

## F25 [DEAD: item-side predictive +0.000019 (3/4); joint user x item +0.000083 vs user-only +0.000072 (same run); rare-item within -0.000004 / +0.000006 (2/4)] Item posterior-predictive (vMF IS per item, conditional MNL likelihood) for rarely clicked items
**Mechanism.** The same estimator on the item side targets rare items: the posterior of v_i given all its pre-C4 impressions (users at MAP, other slate items at MAP) plus warm-up clicks, then predictive p with the item samples, alone and jointly with F24's user samples.
**Evidence (`diag/fm_d7_item.py`, `fm_d7_item.out`, peak 1.89 GB, 203 s, K 64; item kappa median 84, ESS median 45).**
- Standalone: item-Bayes global 0.78941, joint 0.79209 vs user-only 0.79056.
- Over combo6:
  - item-Bayes log p: +0.000019 (3/4).
  - Joint: +0.000083 (4/4), against user-only +0.000072 in this same run (F24 K96 run +0.000085).
  - Joint - plug-in: +0.000012.
  - cen(item-Bayes - plug-in): -0.000004 (0/4); restricted to items with <= 5 pre-C4 clicks: +0.000006 (2/4).
  - Rare-item cohort (3,053 events with such a row): AUC 0.75151 -> 0.75160, within 0.79839 -> 0.79822.
- Items carry about 100 impressions each (kappa 1% at 21), so their posterior is far narrower than a light user's. The item side is estimation-limited in its point estimate, not in its uncertainty (consistent with FB1.1 and J29).
**Gate/build spec:** none. Use F24 (user side only). **Leak:** as F24.

## F26 [DEAD: id lag-1 cos item -0.0018 +- 0.0016, user -0.0015 +- 0.0016; block centroids at the iid level] Generation-order structure in integer item / user ids
**Mechanism.** If the simulator assigned ids in generation order, neighbouring ids could share taste; that would be a new prior for rare items and new users.
**Evidence (`diag/fm_d7_ids.py`, `fm_d7_ids.out`, label-free, joint b14 vectors).**
- Mean cos at id lags 1/2/10/100 is -0.0018..+0.0014 for items and -0.0030..+0.0008 for users (se 0.0016), against random pairs -0.0000 / -0.0014.
- 1000-id block centroid norms are 0.0306 (items) and 0.0332 (users), against the iid 0.0316.
- The ids are random.
**Gate/build:** none. **Leak:** none (no labels).

**Round 7 verdict:**
- One OPEN item: F24, +0.000085 (4/4) over combo6 and +0.000081 (4/4) over combo10bag4, robust to seed / K / kappa. Below the CSV bar on its own (+0.00015), above the keep bar.
- It is a cross-event calibration effect of user posterior width on mid/heavy users, not a weak-cohort gain.
- The weak cohorts stay information-limited: the item uncertainty is at noise (F25) and the id structure is absent (F26).

## F27 [DEAD: best hc_tb +0.000003 (2/4), early +0.000003 / late +0.000003; act_tb -0.000001, hc_dt -0.000002, hist_tb -0.000002, weekend flag -0.000001] User x time-of-day / weekend HABIT as an event-level column over P5 (fm-discoverer round 8)
**Mechanism.** Global time of day and weekend are flat (train has-click by 6-h block 0.627-0.632, by day 0.626-0.632, weekend days 5-6 0.628 / 0.630), but a per-user habit could exist: higher click propensity when the session falls in the user's usual block or day type.
**Evidence (`diag/fm_d8_habit.py` -> `fm_d8_habit.out`; `fm_d8_weekend.out`; base P5 = `~/fm_p5/box2_PROBE_P5_va.npy`, 0.81935; harness `diag/fm_d8_common.py` = fm_d3_common.Gate.one, 4 user folds seed 0, g cross-fitted, plus early (< 12 h from C4, 38.2 % of rows) / late (>= 12 h) held-out halves on the same oof).**
- Noise controls: global -0.000023 (0/4) / +0.000000, event-level -0.000003, within -0.000003.
- hc_tb (shrunk user has-click in the val event's block minus the user's overall, A 5): +0.000003 (2/4), g -0.005..-0.01 (wrong sign for a habit), early +0.000003 (3/4) / late +0.000003 (2/4).
- act_tb (user's share of events in that block / global share): -0.000001 (0/4). hist_tb (warm-up click share in that block): -0.000002 (0/4).
- hc_dt: -0.000002 (1/4); pre-C4 days 0-3 are all weekday, so this is a user rate artefact. Plain weekend flag: -0.000001 (2/4).
- log1p(delay from C4): +0.000000 (1/4), early +0.000002 / late -0.000005 (Q43 holds on P5).
**Gate/build spec:** none. **Leak:** events < C4 (labels + slates), warm-up clicks h_ts < T0, the val event's own timestamp; val labels only in AUCs / the cross-fitted g.

## F28 [DEAD (diagnostic): P5's own parts are at their time-consistent optimum: NB -0.000002, f24 -0.000002, BAG -0.000002; x delay -0.000001..+0.000004; late-row-fitted g -0.000003..-0.000005] Time-robustness of P5's val-fitted parts (re-weighting by staleness)
**Mechanism.** P9's val offset gain did not carry to the board, and eval events are staler than val (magpie: hours since the user's last event, median 31.5 vs 26.2, share > 48 h 0.36 vs 0.27). If any part of P5 wanted a different weight on stale events, a delay-interacted re-weighting would be a time-robust lever with no new model.
**Evidence (`diag/fm_d8_robust.py` -> `fm_d8_robust.out`).** P5 = probit(rank bag-16) + NB (box3_P5_nonblend_va.npy: A1 terms + 0.105 j14cen + the f24 / r102 / r95 / w6b offsets).
- P5 AUC early 0.83345 / late 0.81019.
- Re-scaling NB / f24 / BAG over P5: -0.000002 each (g about 0 for f24; NB -0.01..-0.035; BAG +0.025..+0.145, which is the same direction as the NB one). Early and late halves -0.000003..-0.000001.
- Delay interactions: NB x delay +0.000004 (3/4), early -0.000000 / late +0.000003; f24 x delay -0.000001; BAG x delay -0.000000.
- g fitted on late rows only, read on all rows: NB -0.000003, f24 -0.000005 (g 0..+0.025), BAG -0.000003.
- Reading: P5's internal weights are at their val optimum in both halves. Nothing in it wants a staleness-dependent weight, so no time-robust re-weighting lever exists inside P5. This also says the P9 carry failure isn't a P5-internal delay effect.
**Gate/build spec:** none. **Leak:** P5 val scores, fm_f24_va and the val event's own timestamp only.

## F29 [DEAD: last_hc -0.000008 (0/4), ewma3 +0.000001 (3/4; early -0.000002 / late +0.000002), gap_last -0.000001 (early +0.000007 / late -0.000007), state x tempo -0.000003..+0.000000; train gap curve flat] Short-term user STATE at the val event (last-event outcome, recent has-click, session tempo)
**Mechanism.** A RecSim-like satisfaction / fatigue state would make the last pre-cutoff events and the inter-event tempo informative about P(any). Each user's first post-cut event is the scored one in both val and eval, so such a state would be time-robust.
**Evidence (`diag/fm_d8_state.py` -> `fm_d8_state.out`).**
- Train diagnostic, events < C4, user-demeaned has-click by gap since the user's previous event: -0.008..+0.005 over bins with n >= 4.6k (only gaps < 1 min, n 819, at +0.022).
- Columns over P5 (event-level): last_hc -0.000008 (0/4); ewma3 (half-life 3 events, shrunk) +0.000001 (3/4); gap_last -0.000001 (1/4) with opposite-sign halves; last_hc / ewma3 x tempo (recency of the last event) +0.000000 / -0.000003.
- Agrees with R143 (no AR excess over a static c_u) and R140. The simulator has no short-term user state.
**Gate/build spec:** none. **Leak:** events < C4 (labels) and the val event's own timestamp.

## F30 [DEAD: slope_within x log events +0.000018 (2/4; early -0.000007 / late +0.000027), slope_all x events +0.000017 (2/4), between-event slopes -0.000006..-0.000001; overlaps J6 per-user beta] Evidence-dependent SCORE SCALE of P5 (slope, not level)
**Mechanism.** The AUC-optimal score is the posterior predictive. A light user's score spread should be compressed and a heavy user's expanded. magpie found no cohort level error and Q48 no per-segment blend weight, but neither tested a continuous slope on the final score, split into its between-event and within-event parts.
**Evidence (`diag/fm_d8_slope.py` -> `fm_d8_slope.out`).** Residual = std((P5 - mean) x std(log1p evidence)) over P5:
- evidence = pre-C4 events: all +0.000017 (2/4, g +0.015..+0.025, so sharper for heavy users, the expected sign); within part +0.000018 (2/4), early -0.000007 (2/4) / late +0.000027 (3/4); between part -0.000006 (0/4).
- evidence = pre-C4 + warm-up clicks: within +0.000009 (3/4), early -0.000015 / late +0.000017; between -0.000003.
- evidence = delay: -0.000001..+0.000001.
- The within-scale direction is real in sign but below the bar, fold-unstable, and fails the early half. It is the crude form of jules' J6 clbu045 (per-user beta conditional-logit posterior: P5 + 0.025 col +0.000021, two-period pass), which the team already has. Don't build it.
**Gate/build spec:** none. **Leak:** P5 val scores, the user's event / click counts before C4, warm-up clicks h_ts < T0, the val event's timestamp.

**Round 8 verdict (fm-discoverer, 4 Nov ~12:00 UTC):**
- No OPEN item, so no joint stack.
- All four families sit at the noise floor over P5: best +0.000018 (2/4), noise controls -0.000023..+0.000000.
- The simulator behaves as stationary on every axis tested here:
  - no per-user time-of-day or weekend habit;
  - no short-term state;
  - no staleness-dependent weight inside P5.
- Under the 0.4-0.8x val-to-board carry, a +0.0001 board gain needs +0.00015-0.00025 honest over P5. From new event or user columns that is not realistic today. The only live family that has passed a two-period read is the model-derived user posterior (F24, J6), which the team already owns.

## FB4.1 [DEAD: best +0.000009 (3/4, early -0.000025 / late +0.000023); horizon offsets <= +0.000000; noise +0.000005] Eval-horizon and event-composition corrections over P5 (fm-bomb-4)
- Mechanism tested: (a) eval runs to 168 h (val <= 72 h); a horizon- or activity-dependent shift of the event level P(any) that the blend cannot see; (b) a non-MNL choice rule, i.e. a within-slate temperature that depends on the event's level (P5 deviation x event log-sum-exp / max / mean / spread, and dev^2).
- Facts (`fm_b4_stats.out`): P5 val 0.81935, within 0.80689, event AUC of P5 log-sum-exp 0.6723. By hours from C4: 0-12 / 12-24 / 24-48 / 48-72 h AUC 0.8335 / 0.8176 / 0.8032 / 0.7931. Mean P5 rises -0.072 -> +0.140, but has-click is flat (0.626 / 0.629 / 0.638 / 0.627). Uncentred offsets do not correct this, so it is composition (light users), not miscalibration.
- Gate.one over P5 (4 user folds, `fm_b4_hz.out`, `fm_b4_temp.out`): dh -0.000003 (0/4), log1p dh +0.000000 (1/4), sqrt dh -0.000002, log1p u_imp -0.000004, log1p h_len -0.000003, dh x (u_imp<30) -0.000003. Temperature: dev*lse -0.000003, dev*max -0.000002, dev^2 +0.000009 (3/4; early half -0.000025, late +0.000023, so not time-robust). Event-noise control -0.000003, row-noise control x dev -0.000000.
- Cohorts: none passes, so none were read. Agrees with team R168h / R169 (no long-horizon failure) and F6/F14.
- Leak: columns are label-free (event time, pre-C4 impressions, own history length, P5 itself). Build: none.

## FB4.2 [DEAD: all repeat / re-show / exposure-count / activity columns <= +0.000000 over P5, noise +0.000005] Slate-sampler re-show policy as hidden structure (fm-bomb-4)
- DGP facts found (`fm_b4_probe.out`, `fm_b4_reshow*.out`, `fm_b4_reshowsel.out`). Histories hide no events: every history click in the train window matches a train click row (363,008/363,008 on eval, 398,460/398,460 on train), and no eval history click is >= C7. The sampler re-shows clicked items at about 0.25 items per slate, flat in log size (0.23 at log 1-2, 0.26 at 11-20, 0.29 at 41+). Re-shown clicked items: 2.6% of rows, CTR 0.29-0.30 (other rows 0.057). Clicked items outside the 20-item own history: 0.07% of rows, CTR 0.28. The re-shown item is chosen by RECENCY and click count, not taste: P(re-shown item newer than another history item) 0.68 (se 0.001), click count 1.22 vs 1.10, u.v (joint b14, fitted < C4) 0.4865 vs 0.5 (se 0.0012; recent clicks are out of sample, so this is not taste). Previously shown but never clicked items have CTR 0.053 (n 68k), the same as fresh items: no invisible-click signal. Under a flat re-show rate, invisible warm-up clicks would cut visible re-shows for users whose first history is full, but those users show 0.27-0.29 vs 0.25-0.26, so that channel has no mass.
- Gate.one over P5, centred and uncentred (`fm_b4_scan.out`): rep -0.000007 / -0.000002, log1p n_clicks -0.000006 / -0.000002, rep x log age -0.000007 / -0.000005, rep x shows since click -0.000006 / -0.000000, skipped re-show -0.000004 / -0.000002, log1p n_shows -0.000002 / -0.000003, log item imps -0.000004 / -0.000002, item CTR -0.000014 / -0.000008, user CTR -0.000002, log gap since last event -0.000002, last click age -0.000003, time bucket -0.000002, day type -0.000001. Noise centred -0.000008, uncentred +0.000005. P5 already prices the repeat channel.
- Caution for anyone reshaping arrays: train.npz / eval.npz rows are NOT event-contiguous (r_ev == repeat(arange, 10) for 1.5% / 13.8% of rows). Group by r_ev and never reshape r_item(-1, 10).
- Leak: features use train events < C4, the own slate and own history (h_ts < event) only (`fm_b4_feat.py`). Train labels are used only for the descriptive sampler statistics. Build: none.

## F31 [DEAD: log p_joint over P5 -0.000002 (0/4); part orthogonal to f24 -0.000003 (0/4), early +0.000002 / late -0.000007; rare-item rows only -0.000008 (1/4)] ITEM-side (joint user x item) posterior predictive as an offset over P5 (fm-discoverer round 8, batch 2)
**Mechanism.** F25 read the item and user predictive only over combo6. This is the first read as an offset over P5, which already holds f24.
**Evidence (`diag/fm_d8_item.py` -> `fm_d8_item.out`; cache `data/fm_d7_item_joint_va.npy` from fm_d7_item.py).**
- corr(log p_joint, f24) 0.9847; the orthogonal part has sd 0.77 against 4.40.
- Over P5: -0.000002 (0/4) for the full column, -0.000003 (0/4) for the part orthogonal to f24.
- Restricted to rows whose item has <= 5 pre-C4 event clicks (49.5% of rows by this event-only count): -0.000008 (1/4), late half -0.000018.
- Item uncertainty adds nothing over f24 inside P5.
**Gate/build:** none. **Leak:** as F25 (events < C4, warm-up clicks < T0).

## F32 [DEAD: (u, beta_u) predictive ADD -0.000003 (2/4); orth to f24 -0.000004; between-only log P(any) -0.000010 (late -0.000020); within-only -0.000002; post-mean log beta_u -0.000003; BUA 0.25 orth +0.000002 (2/4)] Per-user choice sharpness beta_u integrated WITH u inside the outside-option MNL (between + within)
**Mechanism.** J6 (jules) puts a per-user beta in a conditional logit: clicked events only, within-event. Here beta_u also moves P(any), because the outside option is kept. Prior log beta_u ~ N(log 14, 0.45^2), sampled with u; the IS weight is the full likelihood of events < C4. Warm-up clicks stay at a fixed beta 14: as a linear term without a normaliser they are unbounded in beta. A first run without that fix collapsed to ESS 1 and is discarded.
**Evidence (`diag/fm_d8_ubeta.py` via `logs_feinmaster/driver_d8b.sh` (+ `driver_d8c.out` for the seed-0 rerun), 3 runs K 192, peak 1.34 GB, about 25 s each; gate `diag/fm_d8_ubeta_gate.py` -> `fm_d8_ubeta_gate.out`).**
- Posterior mean beta_u median 9.0 (p10 6.3, p90 16.1); ESS p10 about 5 of 192.
- Standalone AUC 0.7899 (f24 0.7911); corr with f24 0.9345; run-to-run corr 0.988.
- All arms are at noise over P5 (numbers in the title).
**Gate/build:** none. **Leak:** events < C4 (labels + slates), warm-up clicks < T0.

## F33 [DEAD: once beta is profiled, the consideration-set MNL loses: best = plain MNL (beta 8, q 1), day-3 held-out NLL gain +0.00000/event] Consideration-set MNL (each slate item examined with prob q, then MNL with outside option over the examined items)
**Mechanism.** A random examination set would change both the within-slate shares (the top item is sometimes missed) and how P(any) saturates. That is a different between-event structure from a temperature change. Not found in the team notes.
**Evidence (`diag/fm_d8_consider.py` -> `fm_d8_consider.out`, `fm_d8_consider_grid1.out`; U, V = joint b14 MAP, unit u; fit on 60k day 0-2 events, held-out NLL on 60k day-3 events).**
- At beta 10, q 0.9 beats q 1 (1.23305 vs 1.23597). That is beta misspecification: at beta 8, q 1 is best (1.21405) and every q < 1 is worse (q 0.95 1.21485, q 0.9 1.21715).
- No val column was built.
**Gate/build:** none. **Leak:** events < C4 only.

## F34 [DEAD: standalone much stronger than f24 (AUC 0.79906 vs 0.79109) but SWAP for f24 in P5 -0.000004 (2/4); ADD -0.000008 (1/4); orth -0.000010] F24-type user posterior predictive at the held-out-NLL optimum (beta 8, c 4.0) instead of (14, 3.5)
**Mechanism.** F33's likelihood grid shows that the unit-sphere MNL with the joint MAP U, V fits much better at beta 8 / c 4.0 than at beta 14: day-3 NLL 1.21405 vs 1.36218. F24's posterior uses beta 14, c 3.5, so a better-calibrated likelihood should give a better predictive.
**Evidence (`fm_d8_ubeta.py` with FM_B 8, FM_C 4.0, BUA 0; `logs_feinmaster/driver_d8e.sh`, 3 runs, peak about 1.3 GB; gate `diag/fm_d8_b8_gate.py` -> `fm_d8_b8_gate.out`).**
- Standalone AUC 0.79864-0.79909 per run (F24 0.79096), within 0.791 vs 0.788; ESS p10 26-76; corr with f24 0.983.
- Over P5:
  - ADD -0.000008 (1/4).
  - Orthogonal part -0.000010.
  - SWAP (base P5 - 0.07 f24): f24 back in +0.000075 (4/4; early +0.000033 3/4 / late +0.000103 4/4); F34 in its place +0.000071 (4/4; early +0.000033 2/4 / late +0.000098); F34 - f24 -0.000004 (2/4).
- The blend already carries the extra standalone strength. Only the posterior averaging (F24's part) is new to P5, and it is already there.
- Side read (time robustness of F24 in P5): f24 is positive in both halves, larger late.
**Gate/build:** none. **Leak:** as F24.

**Round 8 batch 2 verdict (12:30 UTC):**
- Nothing is OPEN, so there is no joint stack.
- The other two candidates were already dead on the team side (no rerun):
  - outside-option posterior: magpie R101 (b) c_u posterior and (c) c grid;
  - predictive variance / entropy: R106 Jensen gap +0.000008, R154 ppsd fails.
- Over P5, model-derived posteriors beyond f24 give nothing: item side, per-user beta with outside option, consideration set, recalibrated (beta, c).

## FB5.1 [DEAD: best top2 x nstrong +0.000019 (3/4; early +0.000030 / late +0.000013), below +0.00005 and inside the selection band of 44 columns (noise -0.000011..+0.000010)] Residual mining of P5 by label-free slate composition (fm-bomb-5)
- Mechanism tested: P5 errs in a systematic way by slate type. Event descriptors: P5 shape inside the slate (softmax entropy, top1-top2 gap, top1 minus mean, sd, number of rows above the global P5 q90), slate exposure / novelty / repeat mix (mean and sd of log item impressions, repeat fraction, sd of log item CTR, corr(P5, log impressions) inside the slate). Each descriptor enters as (i) an event-level offset, (ii) a within-slate temperature cen(P5) x descriptor, (iii) rank-in-slate terms (top1, top2, rank, log rank) alone and x {entropy, gap12, nstrong, repeat fraction}, plus row x mix terms (repeat x repeat fraction, log impressions x novelty mix).
- Gate.one over P5 (4 user folds, cross-fitted g; `diag/fm_b5_resid.py` -> `fm_b5_resid.out`): 44 columns, none >= +0.00005. Event offsets <= +0.000007 (li_mean, 3/4, early -0.000001). Temperatures <= +0.000002 (cen(P5) x entropy is -0.000022 early). Rank terms: top2 x nstrong +0.000019 and log_rank x nstrong +0.000013 are the only ones positive in both halves. They are one family (a "crowded top" shape term) and sit at the edge of the noise band after 44 tries. Noise: cen -0.000004 / +0.000010, event -0.000007 / +0.000009, interaction -0.000011.
- Angles (a) and (b) were not rebuilt because the team has already covered them: (a) slate substitution / IIA = vincent slatesim / slateatt and jules cdm_meansim ("cdm is the whole substitution signal, and it's saturated"; PCL / GPS / sim-to-better are DEAD), and cdm is in P9, which lost on public. (b) item dynamics = R92 (48 cols: momentum, 24 h impressions, age) DEAD on the rg frames (box1 21:29, 3 Nov).
- Verdict: over P5 there is no slate-composition residual left that a single column captures. Cohorts not read (nothing passes). Build: none.
- Leak: columns use only data/fm_b4_feat_va.npz (train events < C4, own slate, own history h_ts < event) and P5 itself; no labels.

---
# PHASE 2 PREP / ORCHESTRATOR LOOP (from 5 Nov ~00:30 UTC; operating prompt docs/LOOP_feinmaster/ORCHESTRATOR.md)

## Assumptions (coordinator, Nihal asleep)
- A1 Phase One closed; no uploads possible. Tonight = Phase 2 prep on Phase One data. Boxes stood down: no box jobs, no box/MESSAGES.md posts; all gating local.
- A2 Base: STACK-2 (box4_STACK2.csv cb2200b1) has NO released val side. The local gate base is its parent **B+L22**: val `~/fm_base/box3_BL22_va_base.npy` (0b5309d3, AUC 0.819550, pool va_rowidx order) and day-6 `~/fm_base/box3_BL22_d6_base.npy` (92290a79, AUC 0.839673, rows `box5_d6_rows.npy` dec258b6, labels `box5_d6_y.npy` == train r_click). STACK-2 = B+L22 + gated J40d/J26 swap + SRS10c@0.015 (~+20e-6); gains over B+L22 that are orthogonal to those two pieces should carry to STACK-2.
- A3 The 0.832955 board entry (fetch 23:35) is not attributed in MESSAGES/BOX_JOBS; not rebuildable here -> keep STACK-2 / B+L22.
- A4 Cycle 1 ideas seeded by the coordinator from Nihal's named directions (residual features on P5/STACK-2 saturated: F27-F34, FB4, FB5 = 3 dead cycles). Discoverer briefs start from cycle 2.
- A5 Memory cap 13 GB for the loop (Nihal 5 Nov), one 6 GB+ job at a time.
- A6 "Time halves" rule = KEEP must be positive on early AND late val halves AND at the second origin (day 6) where a d6 build exists.

## NEEDS APPROVAL
- (none yet)

## Cycle 1 (selected 00:40 UTC, before any result)
- **C1.1 [RUNNING] Two-origin local gate harness** (time-aware validation): `tools/loop/fm_gate2.py` = residual over B+L22 at C4 (4 user folds, cross-fitted g, noise control, early/late halves) AND at the day-6 origin (same, d6 rows). Validation: reproduce a known null (noise) and a known passer (fm_f24 at C4 is in the base already -> use j14/F24-free check) before use. Why: every later gate needs it; val-only gains failed on public 3 times (P6/P9/P10).
- **C1.2 [RUNNING] TE-GBDT: a new model family from time-respecting target encodings** (model diversity + target encoding): LightGBM on Bayesian-smoothed, recency-weighted, strictly-before-cutoff target encodings (user CTR / has-click rate, item CTR by exposure count, user x item-cluster CTR, item CTR within user-activity bucket) + slate-relative versions, trained on per-day frames before the cutoff; scored at C4 (val), C6 (d6) and C7 (eval). Gated as a column over B+L22 at both origins. Why: no TE model exists in the team's member list (all members are sphere/exposure GBDTs, MNL nets, rg/rgxe); expected low Spearman (<= 0.94) and Δ 0.00005-0.0002 if it carries.
