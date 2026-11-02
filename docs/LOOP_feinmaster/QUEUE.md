# loop-feinmaster Track B queue (discoverer writes, executor takes the top OPEN item)

Format: `## F<n> [OPEN|RUNNING|DONE|DEAD: reason] title`, then mechanism, evidence, prototype test, gate spec, build spec, leak note.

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

## F5 [DEAD (numpy proxy; lsphfit needs torch + FT cache): best +0.000006 3/4, fm_gate +0.00004 = artefact, per-k within <= +0.0003 vs pop] Cohort-matched sphere fit for k <= 4 (per-k concentration and skip weight, item uncertainty), scored on h 1-4 rows only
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

## F6 [OPEN] Far split (cutoff day 1, delays to 144 h): the leak-free harness for anything that touches delay >= 48 h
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
