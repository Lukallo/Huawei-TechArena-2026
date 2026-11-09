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
