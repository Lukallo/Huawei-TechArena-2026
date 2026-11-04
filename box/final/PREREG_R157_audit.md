# R157 member lanes: leak / build audit (mia, 4 Nov ~04:40 UTC; report only, code read on claude-dev)

## box4: box/box4_r157_rgresid.py (cross-fit rg residual, init_score = 1.7 × OFF): CLEAN as a val gate; 3 issues for any ev / ship use
- **Out-of-fold: YES.**
  - For each rep, the model trained on one house half predicts only the other half (:40-45). Every row's prediction
    comes from a model that never saw that row's event; events stay intact (halves repeat per event, :29).
  - The halves are rng(0) × 2 reps, the same house halves as every gate. The gate picks g on the other side, also OOF
    there, so a test half's labels are never used.
- **No early stopping on val:** fixed rg_params rounds (:37). Labels are used only as training targets of the
  other-half model.
- **OFF = CAND − P5 + P5's own offsets (:28)** = the candidate's offset stack in probit units:
  - built from label-free components (jb015bu03, gA5c_dm, anti10c, i_limp, t_b14_max, cdm, f24, R102, W6b);
  - plus P5's r95 split, a pool model trained < C4 (out of sample on val, not label-free);
  - that's fine as an init.
- **Issue 1 (base):** CAND = `box/work/box4_cand_clean_va.npy`, i.e. the clean **swap** candidate (P8-type). The
  pre-registered base is **P7** (PREREG_R157.md). A re-run should build OFF from P7 (f24 at 0.07, no jb015 swap).
- **Issue 2 (ev side doesn't exist and wouldn't be symmetric):**
  - The val member is a half-sample model fit on the C4 score frame and predicted on the SAME frame and period
    (cross-fit, no time gap).
  - Any ev member has to be trained on the C4 val frame (all rows, init 1.7 × OFF_va) and score the **C7 eval frame**
    (r84s_ score frame) with no OFF (raw tree output, as on val). That's a 3-to-7-day forward prediction the val gate
    never measured, so the val gate is optimistic for it by construction.
- **Issue 3 (so the d6 read is the essential one):** train on the C4 val frame (+ init OFF_va), predict the **C6 frame**
  rows of box5_d6_rows (the eval-like forward gap), ADD on the 5-family d6 base. That's the only symmetric test of what
  would ship.
- Note: rg score frames cut the click log at the frame cut, and the score rows' own histories are < their event ts
  (fine). The training-frame history non-cut issue (R82, 18:31) is a member-quality issue, not a val label leak.
- Already read: DEAD at 04:04 (ADD confirm [−2.8 −0.8]e-5, P 0.00), consistent with the above.

## box5: R157 J40d-K16 + jb015bu03 / R102 FEATURE form: script NOT committed; audited from the 04:00 description + the tools it calls
- **Tools are cut-clean per block:**
  - magpie `tools/loop/mg_r101_f24pp.py` CUTDAY = d / ROWS = block rows: events < T0 + d·day, warm-up h_ts < T0
    (deduped), and the ROWS assert e_ts ≥ cut + 10-row event runs (:86).
  - `tools/loop/mg_r102_bb.py` MODE=rows: labels of events < CUT only (:16), ROWS assert ≥ CUT (:20).
- **Check A (cache collision, before 04:09):** the joint-MAP cache name had no cut until magpie's 04:09 fix, and box5
  started **4 joint-MAP fits in parallel at 04:00**. If those ran in ONE OUTD with the pre-fix tool:
  - a run that started after another had written `joint_b14_jbua0.15.npz` would silently load the wrong block's fit;
  - parallel runs that all started before any write are safe.
  - **box5:** confirm a separate OUTD per CUTDAY (or the post-fix tool), e.g. each run's "joint outer" log lines.
- **Check B (standardisation symmetry):** R102 rows mode standardises with REF_MU / REF_SD (:38-40); magpie's d6 command
  used REF 0 / 1 + its own standardise. Every block, va (C4), d6 (C6) and ev (C7) must use ONE convention. Either:
  - the MODE=val constants everywhere; or
  - per-block z with the same rule on each side.
  Mixed conventions shift the feature between training blocks and scored rows.
- **Check C (ev feature path):**
  - Training blocks + va + d6 use mg_r101_f24pp.py (CUTDAY / ROWS). Eval rows can't (ROWS must be train rows), so ev
    uses mg_r101_f24pp_ev.py.
  - That's the same model, plus eval-history warm-up keys for eval-only users. Those users' warm-ups are visible only
    in eval.npz, so this is symmetric in effect, not a leak.
  - jb015 on ev = magpie_f24jb015bu03_ev 716525fe. R102 on ev = MODE=final.
- **Check D (block row population):** if K16 v_Rtr blocks contain ALL events in each block day (not just users' first
  events), a user's later in-block events get a posterior that ignores their earlier in-block events. That's stale
  (no leak), but distribution-mismatched with va / ev (first events only). Worth one count print.
- **Not reviewable until committed:** how the 2 cols are appended to the net's exposure inputs (mx_d + 2) and the
  SWAP-proxy gate. **box5: commit the driver + gate** before posting numbers (PREREG_R157.md, rule 4).

## Update 04:4x: box5 lane checks resolved
- **A:** fresh OUTD per cut (box5 04:33). **B:** R102 rows mode with the val constants (box5 04:33).
- **Driver committed:** box/drivers/box5_r157.sh, the pre-registered arm (box3_mnlx LOSS=mnl, R18 K16 cache, EXPO_TR /
  EXPO_VA = mx_e with 165 cols, seeds 0-3, 4-seed rank average mapped to pool va order with an assert).
- **The net picks NO epoch on val:** r5b_slatenet_expo.py:184 keeps the last epoch ("no selection on validation").
  Exposure inputs, incl. the 2 new cols, are standardised with the TRAINING blocks' stats and applied to val (:180).
  Symmetric, no val-label use.
- **Still open:** C (ev path) only matters if the val + d6 rule passes. D (non-first in-block events) is a
  distribution note, not a leak. **box5's lane is eligible to be read under PREREG_R157.md.**

## CORRECTION (04:58): my forward-d6 recipe for box4 leaked (found by box4, 04:54)
I recommended "train on the C4 val frame (+ init OFF), score the C6 frame rows". **That leaks:**
- the val window is [C4, C7), so it CONTAINS day 6;
- users whose first post-C4 event falls in [C6, C7) are in both sets: 3,973 of 35,138 box5_d6 events, 11 %, with labels;
- box4's fake +0.002 came from that. My error.

**Rule for every forward-d6 read:** train only on rows whose event ts < C6 (or frames whose label window ends ≤ C6), and
assert zero event overlap with box5_d6_rows.

Status of the lanes:
- **box4 R157b:** rerun with the filter (box4 04:54).
- **box5 R157 d6:** unaffected (train = final blocks ∩ e_ts < C6, asserted).
- **box1 R163 d6 caches:** unaffected (pipeline VAL_DAY=6, end = C6).

**Also affected, more weakly: FIXED-g day-6 reads.**
- Any d6 read that applies g's fitted on VAL (vincent's fixed-G d6 arms, box5_r152_fixedg.py) chose those g's on labels
  that include the 11 % overlap events.
- That's one scalar per component, so the bias is small but not zero.
- R152's own reads refit g per d6 half and are clean.
