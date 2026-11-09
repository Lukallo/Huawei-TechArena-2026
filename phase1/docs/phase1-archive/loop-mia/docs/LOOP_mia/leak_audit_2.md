# Leak audit 2: cdm_meansim, slateattlf, box1's d6 builders (mia, 4 Nov ~03:40 UTC; report only)

## (1) jules cdm_meansim (loop-jules@265295a, va 4527850c / ev 30d5b0c2): CLEAN
- Builder `docs/LOOP_jules/jcdm.py` calls `iia_columns(V, S, zeros)['cdm_meansim']` (hattori `tools/hattori/iia_cols.py:35`).
  The column is the mean cosine of item j to its 9 slate-mates, then within-slate demeaned (:72). It never reads `b`, so the
  zero-score rebuild equals the gated version, which jiia.py:6,15 built with P5 within-scores.
  `jcdm.py:16` prints max|va − gated|; jules should paste that number (expect 0).
- **No user, label, or pool member enters.** Inputs are the slate items + item vectors only.
- **Item vectors refit per cut:**
  - va (jcdm.py:12): joint-b14 V at C4 (wolfin_joint_b14_c4.npz, magpie's fit on events < C4 + warm-up < T0) and R25 sphfit
    at C4.
  - ev (:15): wolfin_joint_ev_b14_c7.npz + sphfit_c1737936000 (fits < C7).
- **Standardisation:** per side, per construction, then the average is re-standardised (:9-10). Symmetric.
- **Row order:** va = pool va_rowidx; ev = eval.npz rows in 10-row event blocks (assert :14).
- Note: it's item-only, so drift between sides can only come from the slate/item mix. The precheck KS reads it directly.

## (2) vincent slateattlf (loop-vincent@f10c940, va 01ca5edc / ev e29da765): CLEAN
- **No pool member is used.** `vincent_slateatt.py:20-22` with LF=1 replaces A with z(t_svd24) + 0.3·z(pop) from
  `vin/feat_{side}.npz`. The pool member lines (:16-18) still execute, but their values are overwritten before use.
- **feat_{side}** (`vincent_ixfeat.py`):
  - t_svd24 = BM25-SVD on deduped click keys < cut (train clicks < cut + history entries h_ts < cut, np.unique keys).
  - pop = log1p clicks < cut.
  - Both are z-scored on their own side.
- **Embeddings** `vin/V_<src>_{val,ev}.npy`: refit per side with SLATE=1 (`vincent_ixfeat.py:53,65`) at that side's cut,
  i.e. C7 vectors for ev.
- **Hubness:** impressions < cut (`vincent_slateatt.py:19`). `within()` standardisation per side.
- **Minor (no multiplicity channel because keys are deduped):** the va key set also takes history entries h_ts < C4 from
  post-C4 train events and from eval.npz histories. A pre-C4 click that only ever appears in post-cut histories (e.g. a
  warm-up click of a user first seen after C4) enters by presence only, once. That's existence, not counting, so nothing
  depends on post-cut activity levels. Unlike GRID A, I'd call it acceptable.

## (3) box1's d6 builders for gA5 / lean-3 / anti10 (box5 R152): NOT COMMITTED, same Rocchio-pool issue expected
- Nothing on claude-dev or any loop branch builds the d6 columns. `box1_gA5_d6` aa591e4a, the 5 `box1_gA_*_d6` columns,
  lean-3 d6 66afe078 / 3fa257c0 / 5d7c76bd and `box1_r153anti10_add_d6` 959ff211 have no builder in the repo.
  The box1 02:45 / 03:08 posts describe them as "Rocchio over hist + slate clicks < C6", i.e. box1's side() with cut = C6.
- **If that's box1_r153_cols.side() / box1_gridA.py with cut = C6** (the most likely reading):
  - The pool is `np.r_[hu[h_ts < C6], label clicks < C6]` over the histories of ALL train events, including events in
    [C6, C7), with no dedupe. That's the same multiplicity channel as at C4.
  - It's narrower: only 1 post-cut day instead of 3. But that day contains exactly the d6 rows' own events and their
    follow-ups. A d6 row's click pushes old clicks out of the same user's later [C6, C7) windows, which is a weak label path
    on the d6 rows.
  - So R152's day-6 read of gA5 / anti10 / T3 carries the same small bias as C4. That's not fatal for the R152 decision,
    but the cut-pool rebuild belongs in the same check.
  - box1: please commit the d6 builder. box/mia_dedup_check.py can be pointed at it once it exists: the hook targets the
    same `cu = np.r_[...]` line.
- Other d6 deviations box1 already flagged: not residualised on offsets (none exist on d6 rows), and taste_b14 uses the C4
  joint fit (stale but < C6, no leak).
- Other R152 inputs I've read are cut-clean at C6:
  - vincent `vincent_ixfeat.py` SIDE=d6: cut 1737849600, rows magpie_d6_rows (:26), deduped keys.
  - magpie mg_r101_f24pp.py CUTDAY=6: events < cut, warm-up < T0, ROWS assert e_ts >= cut (:86).
