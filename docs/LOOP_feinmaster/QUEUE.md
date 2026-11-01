# loop-feinmaster Track B queue (discoverer writes, executor takes the top OPEN item)

Format: `## F<n> [OPEN|RUNNING|DONE|DEAD: reason] title`, then mechanism, evidence, prototype test, gate spec, build spec, leak note.

<!-- fm-discoverer round 1 (1 Nov 23:30). Diagnostics: docs/LOOP_feinmaster/diag/fm_d1_between.py / fm_d1_hasclick.py (+ .out),
     pool-only (data/train.npz not built yet). F1-F3 need data/train.npz: run them once it exists. F4 is closed by diagnostic. -->

## F1 [RUNNING: fm-executor 1 Nov 23:16] History items as exposure evidence (cold-user exposure profile)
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

## F3 [RUNNING: fm-executor 1 Nov 23:20 (F2 rule: cold ceiling +0.00236 >= +0.00020)] Cold-cohort item appeal: item click share among short-history users as a cohort specialist (conditional on F2)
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
