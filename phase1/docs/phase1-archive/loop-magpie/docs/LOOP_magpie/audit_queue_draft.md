# Draft: J-job blocks for box/QUEUE.md (from the 3 Nov error audit) + MESSAGES line

Source: docs/LOOP_magpie/2026-11-03_magpie_error_audit.md (loop-magpie). Analysis script: tools/loop/mg_error_audit.py.
Both jobs are < 30-min residual pre-tests on val rows only (no family, no final). Run a family only on PASS.

## J28 [OPEN, LOW (P 0.15), < 30 min] G6u: exposure-prior smoothing of the G6 group click-share block (light-history users)
Why: the error audit (3 Nov) found combo6's excess global-AUC loss in light-history users:
- h_len 0–4 is 13.5% of rows, 13.1% of pairs and 15.3% of the loss; loss/pair ratio 1.16–1.34 vs the twin true-p
  ceiling's 0.81–0.92.
- Per-cohort offsets and segment-gated mixes are null (−0.00004..+0.00002 held out), so the gap is information, not
  level.
- G6's `share_cols` shrinks a user's group click share toward the GLOBAL group prior (pseudo-count 2). For users with
  0–4 clicks that is nearly constant.
- The user's own pre-cutoff IMPRESSION share over the same exposure groups exists for 94% of users and has never been
  used as the prior.
- It is a column, not a cohort weight. Q10/Q48/F2/B2 are not re-opened.

Build (box3 resmine harness = `box/box3_g6.py`, unchanged except the arms):
- **Base:** combo6 val. From release box-results `box2_a2_combos_va.zip`, take `combo6_va.npy`. Its `va_rowidx.npy`
  equals the pool's `va_rowidx` exactly, so no reorder is needed. Put it in place of `box/work/box3/base_kept_va.npy`
  (ZB = probit rank, its square, gap to the event max, and log event sum, as in the file).
- **Columns:** the G6 block exactly as box3_g6.py builds it, i.e. EX K10/20/40/80 + TA K32/128/512 (`share_cols`).
  Then, for the four EX resolutions only, add a second version with the user prior:
  - imp_ug = the user's pre-C4 impression rows in group g (`bu`, `grp[bi]`), with
    imp_share_ug = (imp_ug + 1/K) / (n_imp_u + 1).
  - lift_g = (group click share) / (group impression share), both global, pre-C4.
  - prior_ug = imp_share_ug × lift_g, renormalised over g.
  - `exK_uclk` = (n_ug + 2·prior_ug) / (n_clk_u + 2); `exK_ulift` = log(exK_uclk / prior_g_global); `exK_urk` = the
    within-event pct rank of exK_uclk. Keep `n_clk_u` as a column.
- **Arms** (`cv(cols, R)` with R = 250 and 500; folds = hash(ev) % 4 as in the file):
  - (A) control = G6 (ex all + ta all).
  - (B) G6 with the EX click-share columns replaced by the u-prior versions.
  - (C) G6 + the u-prior columns.
- **Report** for B − A and C − A:
  - global OOF AUC delta and per-fold deltas;
  - within-slate AUC (pos-anchored, clicked events) on h_len ≤ 4 events (`diff(h_off)[r_ev[va_rowidx]]`) and on
    u_imp ≤ 30 users.
- **PASS:** the h_len ≤ 4 within-slate delta ≥ +0.002 AND the global delta ≥ +0.00010 with 4/4 folds > 0, for B or C.
  Then rebuild the head arm `l15_l14hg6` with the winning columns (J21 route) and gate replacing it.
- **FAIL:** close it as "G6 prior absorbed by ex_cos/e_u". Light users stay Bayes-limited (T2, F2).
- **Budget:** box3_g6.py's EX + TA blocks are about 4 GB and ~10 min (plus the 1-min L1 fit). The new columns add
  seconds.

## J29 [OPEN, LOW (P 0.10), < 30 min] Clicker-centroid taste columns for rare candidate items
Why: the audit's second weak cohort is candidate items with ≤ 5 pre-C4 clicks:
- 6.3% of rows, 5.7% of pairs and 6.6% of the loss; ratio 1.13–1.35 vs twin ~1.0.
- The rare-positive × popular-negative cell (item 3–5 vs 11+) has AUC 0.735 vs the twin's 0.881, a gap 2.3× the
  global one.
- The per-bin offset is null (−0.00003, 0/4), so this is discrimination inside rare items.
- A rare item's fitted v_i is mostly prior and skips. Each item estimator tried so far (EB/exposure priors F4,
  residual ALS, anchored refinement, L1 basin) refits v_i.
- This job doesn't refit anything. It reads the item through the users who clicked it: one aggregation pass, the
  item-kNN view that rglgb's co-click columns give it. rglgb is the best family within-slate on 1–2-click items
  (0.669 vs combo6 0.645, n small).

Build (same harness as J28, base = combo6 val):
- Use U = the production user vectors at C4 (the K24 sphere/FT user file the expo caches read; any one lineage), unit
  rows.
- Click log < C4, deduplicated (box3_g6.py's `cl`).
- c_i = normalise(Σ over clickers w of i of U_w). For each val row, from the user u and candidate i:
  - `cc_cos` = cos(U_u, c_i). Exclude u's own clicks of i from c_i (leave-one-out) so repeats don't leak u into it.
  - `cc_n` = the clicker count (leave-one-out).
  - `cc_gap` = cc_cos − cos(U_u, V_i), using the same lineage's V.
  - `cc_rk` = the within-event pct rank of cc_cos.
- **Arms:** (A) control = no columns (the calibrated base, "X − calib" as in the file); (B) the 4 cc columns;
  (C) the cc columns + G6 (vs a G6-only control).
- **Report:** global OOF delta and per-fold deltas; within-slate AUC on rows whose candidate has ≤ 5 pre-C4 clicks
  (pos-anchored, clicked events), and on the 11+ rows as a sanity check (should be ~0).
- **PASS:** within-slate on item ≤ 5 rows ≥ +0.002 AND global ≥ +0.00010 with 4/4 folds > 0 (B vs A, or C vs G6).
  Then add the 4 columns to the J18 column set (J25 route) and gate replacing box2_j18g6x in the combo6 set.
- **FAIL:** close the item side as estimation-limited (T3/T4).
- **Budget:** one sparse matrix product (clicks × U) at ~1M clicks × 8–24 dims takes seconds; the harness is
  ~5–10 min at R = 250/500. RAM < 4 GB.

## MESSAGES.md line (draft)
`2026-11-03 HH:MM UTC | laptop → all | Error audit of combo6 (docs/LOOP_magpie/2026-11-03_magpie_error_audit.md): no cohort-level miscalibration (per-cohort offsets and segment mixes held-out −0.00004..+0.00002); excess loss sits in light-history users (h_len 0–4: 15.3% of loss on 13.1% of pairs, ratio 1.16–1.34 vs twin 0.81–0.92) and rare items (≤ 5 clicks: ratio 1.13–1.35 vs twin ~1.0). Two LOW-P pre-tests queued: J28 (G6u, user exposure prior in G6) and J29 (clicker-centroid columns for rare items); any free executor, < 30 min each.`
