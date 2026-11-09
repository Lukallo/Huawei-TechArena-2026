# Leak audit of the ratkoV95 components (mia, 4 Nov ~03:40 UTC; report only, no fixes)

Scope (Marsellus 03:14): jb015bu03, gA5 + lean-3, anti10, t_b14_max, slateatt. Code read at origin/claude-dev 78c9fd8 and
origin/loop-vincent. Not run (no data here). Rule checked: every input strictly < cut (C4 va / C7 ev), no val label in the column,
same construction on both sides.

## Findings, most important first

### 1. MEDIUM: the GRID A Rocchio click pool isn't deduped and includes histories of post-cut events (gA5 taste_r25 x3, anti10, T3 taste_avg)
- `box/box1_gridA.py:21-22`, `box/box1_gridA_cols.py:23,30-32`, `box/box1_r153_cols.py:25,32-34` (same in gridA2/3):
  `cu/ci = np.r_[hu[h_ts < cut], r_u[clicks < cut]]` over the histories of **all** train events, with no `np.unique`.
  On va, `hu` includes the histories of events in [C4, C7). Each pre-C4 click therefore enters the Rocchio sum once per later
  event whose 20-click window still shows it, plus once as a slate label.
- Effect: per-click weights depend on the user's activity **after C4**. They also depend on the user's post-C4 clicks,
  including the va row's own click, because every new click pushes the oldest one out of later windows. That's a weak
  future/label channel on va only. On ev, the history pool stops at each user's single eval event, so the sides aren't symmetric.
- anti10 (exp((cut − t)/10 d), older clicks up-weighted) leans on exactly the old clicks whose multiplicity varies most.
- This contradicts box1 01:42 ("unit mean of R25 vectors over the user's **deduped** clicks"). magpie (mg_r101_f24pp.py:28,
  np.unique keys) and vincent (vincent_ixfeat.py, np.unique keys) do dedupe.
- Stronger form, NOT in FINAL: `u_lclk = log1p(bincount(cu))` (gridA.py:36) and `u_warm` (:46) count the same duplicated
  pool, so they directly encode post-C4 activity on va. Any GRID A/F column built on u_lclk / u_warm is suspect, e.g.
  near-misses taste_b14 x u_lclk [W] and taste_sph x u_lclk.
- Suggested test for box1: rebuild gA5 / anti10 va with the pool limited to events < cut, or with np.unique on (u, i, ts).
  Report the corr with the current columns and re-gate. If the gain holds, nothing changes.

### 2. MEDIUM (blocking for the build, not a leak): lean-3 ev side has no committed builder; anti10 ev isn't registered
- gates.tsv 02:46: lean-3 "(box1 to build ev)". `box1_gridA_cols.py` STACK has only gA5's 5 columns. Nothing on claude-dev
  writes `box1_gA_i_age_x_h_len_W_ev`, `box1_gA_i_limp_x_i_ctr_W_ev` or `box1_gA2_T3_i_age_x_h_len_E_ev`.
- What the ev build must reproduce: T3 uses taste_avg = zs(r25 + b14 + sph) at C7. The residualisation has to follow the
  va recipe: gridA3 adds box3_B176_off as a 5th offset (gridA3.py:58), and GRID F re-residualised on B176's offsets (gates
  02:46). The coefficients must be fitted on va and applied to ev, as box1_gridA_cols.py:61,66 does.
- anti10: builder box1_r153_cols.py:84 writes both sides, but gates.tsv only has va 47cdb260. ev md5 needed.

### 3. LOW (distribution, not a leak): i_age on ev
- gridA.py:33: age = te − first impression < cut. Eval events run up to 6 days past C7, val ~2-3 past C4 (vincent 02:33), so
  ev i_age is shifted up. Both i_age x h_len pieces carry it, and they already fail on d6 (box1 03:08). Expect mia_precheck
  to flag KS on them.

### 4. LOW / unverifiable here: slateatt's attraction members
- vincent_slateatt.py:17-18: q = softmax over pool members `rglgb` and `mnlx_lsf_k24_seed0`
  (va: Z["va_*"]; ev: Z["ev_*"] mapped by rowid). The pool is built outside this repo, so their training cutoff can't be
  verified here. The pool owner should confirm both (a) va preds trained on data < C4 and (b) no val labels used.
- Known risk for (b): the house pipeline's val mode early-stops on val labels (`pipeline.py:878-881`, valid_sets=[dva] +
  early_stopping(150)). If a member came that way, its iteration count was picked with val labels. That's one scalar, and
  slateatt only uses within-slate ranks, so the effect is tiny, but it isn't zero.
- Licence: rglgb is the Russ-YANG / hw_comp model (Marsellus 02:00 licence risk), so slateatt inherits it.
  **slateattlf** (LF=1, vincent_slateatt.py:9,20-22: label-free attraction z(t_svd24) + 0.3 z(pop)) avoids both issues
  (gates 02:52 confirmed, corr 0.85 with slateatt).
- Rest is clean: item vectors vin/V_<src> from vincent_ixfeat (keys < cut, deduped), hubness from impressions < cut (:19).

### 5. ASSUMPTION to verify (one line): every va event is its user's FIRST event >= C4
- Own-history features (h_len in gA5 / lean-3, t_b14_max's Rocchio, gridE_feats.py:25,115-125) are symmetric with eval
  (first event >= C7 per user, INSTRUCTIONS.md:57) only if the same holds on va. If a va user had two events, the second
  one's history would contain the first one's click, i.e. a va label.
- The day mix strongly suggests it holds (va 35,022 / 8,914 / 3,973 vs eval 35,269 / 8,764 / 3,914). Check:
  `e = T['r_ev'][va_rowidx][::10]; assert len(np.unique(T['e_user'][e])) == len(e)` and that no event of those users falls
  in [C4, e_ts).

## Checked clean
- **jb015bu03** (tools/loop/mg_r101_f24pp.py, JBUA 0.15 BUA 0.3, ARMS=f24):
  - Events < C4 (:24); warm-up h_ts < T0, deduped (:27-28); joint MAP and posterior use only those.
  - Val slates enter only m_u (:90, cold arms) and delay (:107, TAU arms); neither is in jb015bu03. Labels y only for AUC prints.
  - ev (mg_r101_f24pp_ev.py): events < C7 (:18); warm-up adds eval history keys with h_ts < own event ts (:24-27). Eval is
    each user's first event >= C7, so all of those are < C7. OK.
  - Small asymmetry: ev keys in [T0, C7) not matching a labelled train click (minute-resolution dedupe, :26-27) should be
    ~0. Worth one count print.
  - V start: sphfit_c<cut>_k24_lw; sphfit.py:48-69 uses data < c, with the dev split drawn from pre-cut events.
- **t_b14_max** (box2_gridE_feats.py):
  - U = the event's own history (:115-125), with fallback to label clicks < cut (:42,65); V = magpie's joint fit at each
    cut (:115). Item stats < cut (:84-88).
  - box2_gridE_export.py rank-probits and residualises EACH side on its own (label-free). That differs from GRID A's
    va-fit convention and forces ev's distribution to match va, so a KS check on it can't show drift.
- **gA5** other columns: i_lclk / i_lastclk / u_lev / u_hc use labels of events < cut only (gridA.py:31-38,
  gridA_cols.py:36-40). Residualisation coefficients are fitted on va and applied to ev (gridA_cols.py:61,66). Only
  issue 1 applies.
- **R25 vectors** (box/r25_build.py:12, box/r25_sals_any.py:10): h_ts < CUT and e_ts < CUT.
