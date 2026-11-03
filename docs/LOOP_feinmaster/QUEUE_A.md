# loop-feinmaster Track A queue (builds)

Format: `## A<n> [OPEN|RUNNING|KEPT|DROPPED|WAITING] title`, with source F item, build spec, measured peaks, outputs.

## A1 [KEPT] expo_resid: within-event exposure residual over the r6_rg blend (old ex_cos level + history-augmented diff), from F1
**Source.** F1 (RESULTS.md "F1"): cross-fit +0.000190 (4/4), of which the warm-up-history increment +0.000066 (4/4); fm_gate of the
val OOF +0.00025 4/4 (**net ~ +0.00021 after the +0.00004 fixed-weight artefact**, see RESULTS banner).
**Score.** s = probit(rank(pool blend, fixed W0)) + g1 * cen(ex_cos_old) + g2 * cen(ex_cos_B - ex_cos_old), cen = centred within
event, divided by its sd over all target rows; g1 = 0.03, g2 = 0.02 (chosen in every fold; 0.025 once). ex_cos_old =
`r5b_expo.exposure_feats` (base impressions < cutoff + own slate); ex_cos_B = `fm_f1_histexpo.feats_aug(add_to_M=True)`: extra
(user, item) pairs = target-event history entries with h_ts < T0 added to the SVD matrix and to the profile sum/count.
**Val.** `data/fm_f1_joint_va.npy` exists (OOF, pool row order, RVA `data/fm_pool_rva.npy`); for the family, rebuild with the fixed
g1/g2 above (no fit) as `data/fm_exporesid_va.npy`.
**Eval build.** Cutoff C7 = T0 + 7 d: base = all train rows (all < C7), targets = eval.npz rows (52,939 events, one per user, so
first_event_mask is all true), extras = eval history entries with h_ts < T0 (CHECK first that eval history entries in [T0, C7) are
all already base impressions, as on val, else dedup); pool eval blend = rank(sum W0 * rank(ev_<fam>)) mapped from the pool's ev_rowid
order to eval.npz r_rowid order. Write `data/fm_exporesid_ev.npy` (eval.npz order). Peak ~1.4 GB (one svds per variant; measured
1.38 GB on val), < 10 min.
**Gate.** `fm_gate.py exporesid:data/fm_exporesid_va.npy:data/fm_pool_rva.npy:data/fm_exporesid_ev.npy`; report the delta AND the delta minus
+0.00004 (ctrl `gate_ctrlblend.log`). CSV only if the net >= +0.00015 and passed.py passes.
**Leak.** Impressions only (labels never read for features); base < cutoff, own slate, history (given at prediction time) h_ts < T0.
**Built (2 Nov 00:33, fm-builder).** `fm_a1_exporesid.py va|ev`; outputs `data/fm_exporesid_{va,ev}.npy`, `submission_feinmaster_exporesid.csv`. Eval history [T0, C7) 100% base impressions. Peaks val 1.31 GB, eval 1.75 GB, gate 0.58 GB. fm_gate +0.00024 4/4 (net +0.00020). KEPT.

## A2 [KEPT: submission_feinmaster_a1joint14.csv (r6 +0.00056 4/4, net +0.00028 over A1), submission_feinmaster_a1boxjoint14.csv (box +0.00027 4/4, net +0.00016)] joint MAP family: cos(U_u, V_i) of the joint MAP (users AND items on S^7), from FB2.3
**Source.** FB2.3 (RESULTS.md "FB2.3 gated"). fm_gate: one column A1 + 0.105 cen(u.v_b14) +0.00056 4/4 on r6_rg vs A1 alone +0.00024
(**+0.00032 [34 26 33 34]e-5 4/4 over A1, net +0.00028**); on box_auto_2 a1box + 0.0888 cen(b14) +0.00027 vs +0.00007 (+0.00020 4/4, net +0.00016).
As a separate family: b14 +0.00022 / b9 +0.00021 over A1 (r6), +0.00012 / +0.00011 over a1box. Beta 14 gated best; b9 second.
**Val (exists).** `data/fm_joint_b14_va.npy`, `data/fm_joint_b9_va.npy` (pool row order, RVA `data/fm_pool_rva.npy`), combos
`data/fm_a1joint14_va.npy`, `data/fm_a1boxjoint14_va.npy` (`fm_fb23_scores.py`). Val fit = `docs/LOOP_feinmaster/diag/fm_b2_joint.py 14 2`
(and `9 2`): events ts < C4, beta = 14, OUTER = 2, c = 3.5, 150 Nesterov steps per block, start V = sphfit `data/sphfit_c1737676800_k24_lw.npy`.
**Eval build.** Copy fm_b2_joint.py to `fm_a2_joint.py BETA OUTER [va|ev]`; ev mode: cutoff C7 = T0 + 7 d -> all train events (all < C7)
with their slates and clicks in the MNL; warm-up clicks = train histories h_ts < T0 (as now) PLUS eval.npz histories with h_ts strictly
before that eval event's e_ts, keyed (user, item, minute) and deduped against the train warm-up keys AND against labelled train clicks
(r_click = 1 rows; history clicks in [T0, C7) should all be labelled train rows, as on val; check and report the match rate). Start V:
the sphfit cache fitted at the final cutoff if one exists, else the C4 one (state which). Same beta 14 (and 9), OUTER 2. Score =
cos(U_u, V_i) for eval.npz rows in eval.npz row order -> `data/fm_joint_b14_ev.npy` (+ `_b9_ev.npy`); users with no event/click -> 0.
Peak: val fit measured 1.24-1.26 GB, 3-4 min (eval has ~1.75x the events: expect ~2.2 GB, ~6 min); scoring 0.35 GB.
**Combine in the CSV.** Use ONE fixed column in place of A1, not A1 + a joint family (one column gated +0.00010 better):
a1joint14_ev = fm_exporesid_ev + 0.105 * cen(j14_ev) for the r6_rg pool, a1boxjoint14_ev = fm_a1box_ev + 0.0888 * cen(j14_ev) for the
box pool; cen = centred within each eval event (group by r_ev, do not assume 10-row blocks without checking), divided by its sd over all
eval rows (same definition as fm_d3_common.cen). Gate: `fm_gate.py a1joint14:data/fm_a1joint14_va.npy:data/fm_pool_rva.npy:data/fm_a1joint14_ev.npy`
(and POOL/POOL_W box with a1boxjoint14), report delta and delta - 0.00004; CSV only if net over the A1-only file >= +0.00015.
**Leak.** Fits use labels/impressions strictly before the cutoff (C4 val, C7 eval = all train) plus history clicks strictly before each
event (given at prediction time); eval rows' own labels are never read; eval slates do not enter the fit.

## A3 [KEPT 2 Nov 17:02: net +0.00028 4/4 (no-g +0.00023); submission_feinmaster_a2r7.csv; was WAITING JOB-feinmaster-2] A2 over the team best box_r7joint_refit (board 0.831780)
**Heartbeat steps when the box marks JOB-feinmaster-2 DONE** (Nihal 2 Nov 16:25: re-gate locally, CSV if it passes keep, CANDIDATES.txt,
team note if net >= +0.0005):
1. `gh release download box-results -p pool_box_r7joint_refit.zip -D ~/fm_pool_r7` (new empty dir), unzip there; check keys and that
   va_rowidx / ev_rowid equal ~/fm_a2box/{va_rowidx,ev_rowid}.npy (the script asserts it). Read the box's (a)-(d) result lines.
2. `nohup logs_feinmaster/driver_a2r7.sh > logs_feinmaster/driver_a2r7.out 2>&1 &` (regate script `diag/fm_a2_r7regate.py`, then 4 fm_gate runs:
   a2r7 = S+R+0.105J, a1r7 = S+R, a1r7 + j14 as families (no-g), r7blend control).
3. Keep if (a2r7 - r7blend control) >= +0.00005 with >= 3/4 folds (passed.py). Write `submission_feinmaster_a2r7.csv` = rank(fm_a2r7_ev)/(n+1)
   in eval.npz r_rowid order, fmtcheck, CANDIDATES.txt line (in-sample g and no-g numbers both).
4. Team note on main if net >= +0.0005 (agent-exchange md + zip, README row), same format as the A2 note.

## A4 [DONE 23:25: combo4 - a2 +0.00023 4/4, combo6 - a2 +0.00024 4/4 (box honest +0.00024 / +0.00026); keep + CSV bar pass; was WAITING JOB-feinmaster-3] Gate box2_a2_combo4 / combo6 against box2_r7joint_a2 (Nihal 2 Nov 23:20)
**Heartbeat steps when the box answers JOB-feinmaster-3:**
1. If val scores land on box-results: download into a NEW empty dir `~/fm_combo_va/` (gh release download box-results -p <asset> -D ~/fm_combo_va),
   load with allow_pickle=False, check 479,090 rows and finite; name them combo4_va.npy / combo6_va.npy (pool va_rowidx order; if the box gives a
   recipe + component columns instead, build them there first). Then `nohup logs_feinmaster/driver_c46.sh > logs_feinmaster/driver_c46.out 2>&1 &`.
2. Verdict per combo: per-fold (combo cand-vs-base) - (a2r7 cand-vs-base [0.00033 0.00026 0.00033 0.00036], gate_a2r7.log, same folds/base).
   Keep >= +0.00005 with >= 3/4 folds; CSV >= +0.00015; team note >= +0.0005 -> tell Nihal BEFORE posting anything to main.
3. If the box runs the house gate instead, record its folds as given. Record which file scored 0.832088 if answered.
4. RESULTS.md section, commit on loop-feinmaster, report net / folds / verdict.

## A5 [WAITING: posted to box2/Adarsh, main d444da4; files fm_f24_{va,ev,ev_evrowid}.npy on box-results] F24 user predictive log p (fm-executor 3 Nov ~11:30; gated over combo6 / combo10bag4 / combo8; eval side BUILT)
**Column.** zc = std(log mean_k p_k): the user posterior-predictive row probability (vMF IS on S^7 under the joint b14 MNL, c = 3.5, outside
option), averaged over 3 runs (K96/kappa 0.7/s0, K96/0.5/s2, K192/0.7/s1), then log, then standardised over the scored rows. ONE uncentred
global column. **Use g = 0.07** on the probit-offset blend scale (base sd about 1.10): final = base + 0.07 * zc.
**Gate (Gate.one, event folds seed 0 = one event per user, so user folds; g cross-fitted / fixed 0.07):** combo6 +0.000090 / +0.000091 (4/4);
combo10bag4 +0.000085 / +0.000087 (4/4); combo8 +0.000090 / +0.000092 (4/4). Fold seeds 1, 2: +0.000079..+0.000093 (3-4/4). A 4th fold draw:
+0.000064..+0.000066 cross-fitted, 2/4 (folds +1.5e-4 / -3e-5 / +1.9e-4 / -6e-5). Noise controls -0.000026..+0.000003.
Keep PASS; below the CSV bar (+0.00015) on its own: ride it into the next combo / team greedy, do not ship it alone.
**Files.** Val: `data/fm_f24_va.npy` (pool va_rowidx row order, 479,090, already standardised). Eval: `data/fm_f24_ev.npy` (eval.npz row
order, 529,390, standardised over the eval rows) + `data/fm_f24_ev_lp.npy` (raw log mean p).
**Eval build (done, `docs/LOOP_feinmaster/diag/fm_f24_ev.py`, driver_f24b, peak 2.28 GB, 44 s).** U, V = `data/fm_b2_joint_b14_ev_{U,V}.npy` (C7 fit);
posterior likelihood: all train events (< C7) with their exact 11-way MNL + warm-up keys = train histories h_ts < T0 plus eval.npz history clicks
strictly before their own eval event, deduped against the train warm-up and labelled train clicks (the A2 recipe; +3,489 eval keys). Same 3 runs.
Sanity: raw log p sd eval 4.654 vs val 4.662 (ratio 0.998), mean -6.826 vs -6.847, quantiles 1/10/50/90/99% match within 0.05, QQ Spearman 1.0000,
std-column QQ max |diff| 0.007; run-to-run corr 0.994-0.995 (val 0.995-0.996); eval users with U = 0: 294 of 52,939.
**Leak.** Val: posterior from events e_ts < C4 (labels + slates) and history clicks h_ts < T0; val labels only in AUCs / cross-fitted g. Eval: train
events all < C7 <= every eval event; eval history clicks strictly before each eval event (one eval event per user); eval slates only as scored
candidates; no eval labels.
