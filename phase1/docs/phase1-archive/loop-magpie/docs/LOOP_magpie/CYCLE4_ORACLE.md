# CYCLE 4 ORACLE (magpie-oracle, 3 Nov 2026): oracle substitution on the calibrated twin v3

**Bottom line.** On the twin, almost the whole gap to the ceiling is taste estimation. Swapping in true item vectors
gives +0.063 global AUC and true user vectors +0.060; both together give +0.103. The full gap from baseline to the true-p
ceiling is +0.109. Next come exposure (+0.0056 global / +0.0070 within), no-click c_u (+0.0026 global, 0 within) and the
repeat bonus (0). Six truth-free builds were tested on the twin. Not one closes the taste gap in a way that carries to
real data. The only part that moves is the dimension count, and the twin's 8-D truth makes that a twin artifact (already
dead on real data). **No box1 run is needed for this cycle's results; nothing is proposed for the box at the +0.0001 bar.**

## 1. Twin
- Generator: Adarsh's twin v3 (`origin/adarsh-p-p-pushed-that:docs/R5_LOOP/diag/r6_twin3.py` + `r6_common.py`). It is
  copied verbatim to `tools/loop/mg_c4_twin3.py` / `mg_c4_twin3_common.py`. Only the output paths changed: it writes
  `work_c4/twin3/` and never touches `data/`.
  - Real timeline and real users. Slates are drawn by the 20-group exposure sampler: π_u is a Dirichlet draw, items are
    tilted by κ·e_u·(f_i − m_g), re-shows follow the real rank law.
  - Choice is an 11-way MNL: z = β U·V + a log(π_u(g)/p(g)) + b E_u·(G_i − m_g) + γ rep, with outside utility
    c_u = c0 + σ z_u.
  - Truth is saved: U, V (8-D), PI/LPI, E, G, lab, mg, ZU, and the params.
- Laptop run: 238 s, peak 1.1 GB. Calibrated params: β 6.82, a 0.56, b 2.02, γ 0.119, c0 4.01, σ 0.635, κ 2.37.
  - The twin matches real on has-click (0.6298 vs 0.6290), repeat CTR (0.2949 vs 0.2931) and repeat slots (0.0260 vs
    0.0259).
  - [B] within AUCs, twin vs real: taste 0.796 / 0.794, group 0.562 / 0.562, within-group 0.515 / 0.516.
- `tools/loop/mg_c4_twin3_fmt.py` writes the twin in pipeline format (`work_c4/twin3/train.npz`, a dummy one-event
  `eval.npz` so real eval histories never enter the twin click log, and `meta.npz`). Histories are the twin's own visible
  last-20 lists; the repeat flags recomputed from them match the simulator 1.000000.
- Item vectors V̂: `PYTHONPATH=. DATA_DIR=work_c4/twin3 K_SVD=14 python -P build_ft.py 4`, 22 s (also run at K 9 / 10 / 24).

## 2. Recipe used: LIGHT, not J26 / K24 + G6
The full K24 exposure family with the G6 path needs the rg4 frame machinery (Russ-YANG repo, polars frames) on twin data.
That is a box-scale port, out of proportion to the question, so I used a faithful light version
(`tools/loop/mg_c4_oracle.py`):
- **Leak-free inputs.** Deduped click cells with ts < C4 (warm-up + train clicks + history clicks); impressions of events
  < C4; the repeat flag from the val event's own history.
- **Val set.** The first event per user in [C4, C4 + 1 d): 35,040 events, 350,400 rows, has-click 0.628. These are the
  H0 / [B] frames.
- **Taste block.** FT K14 V̂ (cos 0.832 to truth after a 14→8 linear gauge map). Û is the vMF mean direction of clicked
  V̂ (Rocchio). Features: s = Û·V̂, s × n/(n+5), skip-direction score, and mean resultant length.
- **Exposure block.** The twin's own impression basis (`basis()`: SVD-24 + k-means 20) with a Dirichlet group-mix
  posterior, giving log π̂_u(g)/p̂(g), Ê_u·(G_i − m_g) and Ê_u·G_i.
- **No-click block.** ĉ_u = shrunk logit of the user's has-click rate < C4, plus log(1 + n events).
- **Stage 1** is a structural MNL with an outside option. Slot utility is linear in the blocks above plus rep; outside
  utility is linear in the ĉ_u block. It is fitted by maximum likelihood.
- **Stage 2** is a shallow LightGBM residual head: init = stage-1 logit, 7 leaves, lr 0.03, 300 rounds, min_data 500,
  L2 10, 2 seeds, over the same features plus history length and click count. Both stages are cross-fitted on 4 event
  folds.
- **Level check.** The baseline scores 0.8162 global. That is on the H0 pipeline-on-twin level (0.779) or above, and close
  to real combo9 (0.819).
- **Substitution rule.** Each arm swaps ONE estimated component for its TRUE twin value. All coefficients are still fitted
  by the same recipe.
  - (b) needs item vectors in the truth's 8-D gauge, so it uses V̂8 = unit(V̂ A), with A the least-squares 14→8 map onto
    the true V. That map is gauge alignment only (112 params, 50k items). Note that this V̂8 arm (gauge8) alone already
    scores +0.017; see section 4.

## 3. Results (twin val, 35,040 events; within = pos-anchored within-slate AUC on clicked events)

| arm | MNL global | MNL within | +GBDT global | +GBDT within | gain global | gain within |
|---|---|---|---|---|---|---|
| baseline (all estimated) | 0.81333 | 0.80392 | **0.81623** | **0.80527** | — | — |
| (a) true item taste V (Û re-estimated from V) | 0.87891 | 0.86829 | 0.87903 | 0.86839 | **+0.06280** | **+0.06311** |
| (b) true user taste U (items V̂8) | 0.87647 | 0.86753 | 0.87651 | 0.86772 | **+0.06028** | **+0.06245** |
| (c) true exposure (LPI, E, G, groups) | 0.81839 | 0.81001 | 0.82180 | 0.81222 | +0.00556 | +0.00695 |
| (d) true no-click c_u | 0.81577 | 0.80394 | 0.81885 | 0.80507 | +0.00261 | −0.00020 |
| (e) true repeat bonus γ (fixed in the MNL) | 0.81333 | 0.80393 | 0.81621 | 0.80524 | −0.00002 | −0.00003 |
| (a+b) true U and V | 0.91892 | 0.91024 | 0.91889 | 0.91060 | **+0.10266** | **+0.10533** |
| all true (sanity check) | 0.92488 | 0.91474 | 0.92474 | 0.91475 | +0.10851 | +0.10947 |
| **true-p ceiling** | | | **0.92489** | **0.91484** | +0.10866 | +0.10957 |

The all-true arm reaches the ceiling to within 0.0002, so the recipe has the right form and the gaps are all estimation.
On the twin, (b) is measured against the baseline; against gauge8 it is +0.044.

**Exposure split** (`work_c4/oracle_c.log`), gain global / within:

| arm | gain global | gain within |
|---|---|---|
| true LPI only | +0.0024 | +0.0032 |
| true E-terms only | +0.0033 | +0.0043 |
| true basis/groups, estimated mix and E | +0.0020 | +0.0025 |

cos(Ê, E) = 0.61; corr(LPI^, LPI) = 0.60. The true E and π use all 7 days of real impressions, while ours use < C4.

## 4. Ranking and truth-free builds tested on the twin (all vs the same baseline, GBDT global / within)

1. **Item taste (+0.063) ≈ user taste (+0.060); together +0.103.** Truth-free attempts:
   - **Fewer dimensions** (the twin truth is 8-D):
     - FT K9: +0.0138 / +0.0141
     - FT K14 → top-9 principal directions: **+0.0149 / +0.0151**
     - K14 → pca10: +0.0121
     - K14 → pca11: +0.0083
     - K10: +0.0110
     - K24: −0.0260
     - K24 → pca10: +0.0088
     - per-direction learned weights: K14 +0.0134, K24 +0.0109. The weights are about +3 on PCs 1-8 and about −2 on the
       others.
     - cos to truth does not change (0.832); what changes is noise dimensions in the user·item dot product.
     - **This does not transfer:** real data has about 13-20 replicable dimensions (RESEARCH_ROUND5B T11). The learned
       diagonal metric added +0.0001 over the production GBDT on real data (R5_LOOP/QUEUE.md diag 4, dead).
   - **Choice-likelihood MAP user taste** (10-way conditional logit on clicked events < C4 + vMF prior, β searched):
     - cos to U is 0.750-0.794, vs 0.806-0.844 for Rocchio.
     - AUC: +0.0001 over K14→pca9 and −0.0002 on K14; with true V, +0.0006 over (a).
     - So the user side is data-limited, not estimator-limited. Even with true V, Rocchio Û reaches only cos 0.844.
   - **Exposure-basis prior for items** (shrink V̂_i toward G_i M with weight λ/(n_i+λ)): −0.052 (λ 10) and −0.163
     (λ 40). For users (Q_u + λ·Ê_u M): −0.003 (λ 1) and −0.013 (λ 3). In this twin the impression basis carries
     almost no taste (cos(V̂, prior) 0.21, cos(Û, prior) 0.25).
   - **Verdict:** under this generator the taste gap is the finite click count per user and per item. No estimator or
     prior we tried moves it except the dimension artifact.
2. **Exposure (+0.0056 / +0.0070).**
   - Production analog (pre-C4 impressions + the target window's first-event slates, as `r7_expo_frames.py` does):
     +0.0004 / 0.0000.
   - All slates of the target day: +0.0007 / +0.0007.
   - 3 more days of slates: +0.0020 / +0.0022.
   - **Not eval-reproducible.** Eval has exactly one event per user (52,939 events, 52,939 users), so the eval window
     provides no slates beyond the first-event slates production already uses. The rest of the gap (true per-user mix
     and E from 7 days of impressions, plus the true basis +0.0020) is more impression data per user, which eval does
     not provide.
3. **No-click c_u (+0.0026 global, 0 within).** This is the finite has-click sample per user.
   Cycle 2b and the UCU columns cover the estimator side.
4. **Repeat bonus γ (0).** The MNL recovers γ (0.134 vs true 0.119) and the GBDT absorbs the rest.

## 5. Proposals
- **Largest gaps (taste a, b): no build proposed.** On the twin, the gap is click-count variance. The one movable piece
  (dimension) is a twin-truth artifact, already dead on real data. The MAP and exposure-prior estimators are null or
  negative.
  - Recommendation: stop taste-*estimator* variants (Rocchio vs likelihood MAP, K sweeps, ARD/diagonal metrics, exposure
    priors) as structural levers.
  - This matches cycle 2b H0 (the cohort excess is estimator variance).
- **Exposure: no build proposed.** The only closable part (more window slates) is not available at eval.
- **If a box slot must be used anyway**, the only spec consistent with this table is an outside-option / c_u member: a
  real c_u posterior that pools has-click evidence from the merged eval-history click timing. Twin ceiling for this
  member: +0.0026 global, 0 within, and the GBDT already has the UCU columns. Pre-test it as
  `python box/pretest.py --name cu_pool --val cu_pool_va.npy --val-rows cu_pool_Rva.npy --base combo9`
  with a pass at +0.0001 (4/4). Expected value is low; I would not queue it ahead of the J40 items.

## 6. Repro (laptop; total < 15 min, < 2 GB)
```
cd C:/Users/luka/magpie
python -P tools/loop/mg_c4_twin3.py            > work_c4/twin3/gen.log      # 4 min
python -P tools/loop/mg_c4_twin3_fmt.py
PYTHONPATH=. DATA_DIR=work_c4/twin3 K_SVD=14 python -P build_ft.py 4         # also K_SVD=9,10,24
python -P tools/loop/mg_c4_oracle.py           > work_c4/oracle.log          # ARMS=baseline,gauge8,a_V,b_U,c_expo,d_cu,e_gamma,ab,all
ARMS=baseline,K9,K10,K24,K24t10,K14t9,B1b_10,K14t11 python -P tools/loop/mg_c4_oracle.py   # work_c4/oracle_k.log
ARMS=baseline,B1_10,B1_40,B1b_8,B1b_10,B2_1,B2_3 ...  (oracle_builds.log); baseline,B3_14,B3_24,K14t9 (oracle_b3.log);
ARMS=baseline,K14t9,B4_9,B4_14,a_V,B4_true (oracle_b4.log); baseline,c_expo,c1_lpi,c2_E,c3_basis (oracle_c.log);
ARMS=baseline,B5_first,B5_1d (oracle_b5b.log); baseline,B5_1d,B5_3d (oracle_b5.log)
```
Note: the default ARMS order now starts with the build arms. Pass ARMS explicitly; the first listed arm is the reference
for the gain columns.

**Caveats**
- One twin realisation and one val day. Arms share data, so the arm differences are paired; the +0.0004 to
  +0.0007 exposure-window rows are near noise.
- Light recipe, not J26 / K24 + G6.
- The twin truth is 8-D, so dimension effects do not transfer.
- The twin's exposure basis is nearly taste-free by construction (G comes from real impressions; the sampler uses E, not
  U), so the exposure-prior builds get a fair test only to the extent that the real exposure space is also taste-poor.
