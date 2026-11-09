# Fable round 4 (BOMB discoverer): running list (4 Nov, started 12:45 UTC, hand-in 19:30 UTC)

Mission: one new decorrelated scoring lineage (a full family, not a rider) that adds to P5 as a blend member.
Gate: family gate of FABLE_BRIEF3 (`(1-w)*rank(P5) + w*rank(col)`, w by grid on the 3 training folds, 4 event folds x 2
seeds, VAL_DAY=4) plus within-event Spearman vs P5.
Scratch: `scratchpad/f4/` (gate `gate.py`, head harness `h*.py`).

## Harness
- Val-mode training rows without a cache rebuild: the eval-mode cache `data/final_Xtr.npy` (6.59 M rows, 141 cols,
  frames d=1..6, TARGETS=all, K24 SPHFIT WARM config) holds every frame's features as of its own cutoff. Frames d=1..3
  restricted to events before day 4 are exactly the VAL_DAY=4 training set (3.16 M rows). Val features: the matching
  `data/pt2tsf24_Xva.npy` (same 141 columns), mapped to pool `va_rowidx` order.

## Tests

| # | Hypothesis | Test | Number | Verdict |
|---|---|---|---|---|
| 0 | P5 residuals by segment (history length, user impressions, item clicks, delay) | isotonic(P5) vs actual rate per bucket | calibrated everywhere (largest gap i_clk 10-30: 0.0737 vs 0.0683 on 3.7k rows); AUC falls with history length (0.58 empty .. 0.846 full) and delay (0.837 <6 h .. 0.793 48-72 h); has-click AUC 0.676 | no level miscalibration; weak spots are evidence-limited, as the fleet found |
| 1 | Harness check: one LightGBM on the 141 cache columns (frames d1-3, backbone postU_pclick, 800 rounds) | family gate vs P5 | standalone 0.81191, within rho 0.935, global rho 0.972; family +0.000000 (0/8, w 0) | harness works; a production-feature head is fully absorbed (expected) |
| 2 | Rates/history block alone (52 cols: no svd/ft/sph/post/mf/oe columns) | same head | 0.6066, within rho 0.09 | taste is the whole model; a new lineage must bring its own taste basin |
| 3 | **New basin: LightGCN** (Q50 direction, never run): user-item click graph (all clicks < c, incl. warm-up), mean of layers 0-2, embeddings trained by the 10-way slate softmax (train events: click vs its 9 skips; warm-up clicks vs 9 impression-rate companions), Adam, own code `lgcn.py` | raw dot / cos on val rows, within-event AUC (clicked events) and within-event Spearman | K32 L2 0.1, 6 ep: **within 0.776 (cos 0.781)** vs sph_full 0.793; **within rho 0.835 vs P5, 0.826 vs sph_full** (sph_full vs P5 0.904). K16 L2 0.01: 0.734 (overfits); L2 1e-4: 0.713; K16 L2 0.1 NL3 and K32 collapse cases 0.53 | LEAD: near-production taste quality from a different basin, much less correlated |
| 3b | LightGCN tuning (val within probe per epoch) | K32/K64 L2 0.1 NL2 16 ep; **K24 L2 0.05 NL3 LR 0.02** | K32 0.782 at ep 8, K64 0.782 at ep 6 (both still slow); **K24 NL3: dot 0.786 by ep 5 (plateau), cos within 0.7891, within rho 0.871 vs P5, 0.842 vs sph_full** | config A = K24 L2 0.05 NL3 LR 0.02, 8 epochs (~10 min per cutoff, 2 threads, 1.4 GB) |
| 4 | **LGH lineage**: LightGBM on the 52 rate/history columns + 11 LightGCN columns (dot, cos, norms, event max-gap and LSE of dot/cos, own-history query cos), LightGCN refit at every frame cutoff d=1,2,3 and at d=4 for val (`lgh.py`, `lgcn.py`) | family gate (grid 0.02 and fine grid 0.005) and rider gate vs P5 | **standalone 0.80132, within rho 0.883, global rho 0.930**; family +0.000000 (0/8, w 0 on both grids); rider +0.000002 (5/8) with **negative** w (-0.01..-0.035) | DEAD: decorrelated but carries nothing P5 lacks; its distinct part is noise |
| 5 | **Context effect in the slate (IIA violation)**: a candidate that is similar in taste space to its 9 competitors gets less share than an MNL predicts (nested-logit / similarity effect) | rider gate, sphfit_k24_prod item vectors at day 4: crowd = mean cos to the other 9 slate items; split into slate mean (coherence), within-event deviation, item centrality | crowd_mean +0.000061 (5/8); **crowd_dev +0.000069 (7/8: +9.5 +2.6 +15.6 +0.3 / +16.6 -2.2 +0.4 +12.9 e-5), w -0.02..-0.03 (negative)**; slate coherence -0.000004 (0/8); centrality -0.000006 (1/8) | LEAD: the signal is purely within-event and negative, as similarity-based share splitting predicts; next: artifact check on the MNL twin |
| 4b | LGH with all 141 production columns + the 11 LightGCN columns | same gates | standalone 0.81240 (vs 0.81191 without LightGCN, +0.0005), within rho 0.938; family 0 (0/8, both grids); rider +0.000001 (4/8, w < 0) | DEAD: LightGCN lifts a single head but P5 already holds that information |
| 5b | Forms of the context effect (rider, day 4, sphfit_k24_prod) | utility-weighted competitor similarity `nl_b` = sum_j sim(i,j) softmax_j(b*z(P5)) (nested-logit form), top-1 similarity, counts above 0.5/0.7 | **nl_b1.0 +0.000102 (6/8: +16.9 +2.7 +24.7 -5.1 / +21.2 -2.1 +4.7 +18.4 e-5), w -0.03..-0.04**; nl_b2.0 +0.000070 (6/8); top1 -0.000002; n>0.5 +0.000013; n>0.7 +0.000001 | the smooth, utility-weighted form is best (share is split with the *strong* similar competitors) |
| 6 | Generator property or estimator artifact? Same recipe on real data and on the pure-MNL twin (twin_v3): Rocchio user from clicks < day 4, candidate cos, conditional logit on clicked first events after day 4 with crowd_dev (per sd) | `twinclg.py` | real b = -0.055 (dNLL 0.00155); **twin with true item vectors b = -0.040** (dNLL 0.00052), twin with estimated items -0.030 | mostly an ARTIFACT of noisy user estimates (posterior-predictive / Jensen effect: if the user is near a crowded region all its items score high and split the share); real is ~35% larger than the twin, so part may be generator. P5's posterior members (f24/W6b) do not fully absorb it |
| 7 | **Two-period check** with leak-fixed item vectors (`sphfit_c{c}_k24_lw` at the cutoff), weights from the base the column rides on (`crowd4.py`) | day 4 over P5; day 6 over `box5_d6_base_va` (351,380 rows) | **day 4: nl_b0.5 +0.000115 (7/8), nl_b1.0 +0.000105 (7/8), crowd_dev +0.000076 (7/8); day 6: nl_b1.0 +0.000037 (8/8: +1.5 +6.1 +6.0 +0.9 / +5.0 +5.0 +2.6 +2.7 e-5), nl_b1.5 +0.000037 (8/8), nl_b0.5 +0.000025 (6/8), crowd_dev +0.000008 (5/8)**; w always negative (-0.015..-0.04) | PASS both legs as a rider (nl_b1.0). Smaller on day 6 (the d6 base differs) |
| 7b | Repo script `fable4_crowd.py` (val / d6 / eval modes) reproduces test 7 | rider over P5 | **+0.000105 (7/8)**, full-val w -0.035, AUC 0.819354 -> 0.819474; column sd 0.1736 (val) / 0.1731 (d6) / 0.1731 (eval) | built |
| 8 | Mechanism: user-uncertainty (posterior-predictive) effect, so it should scale with 1/history | nl_b0.5 x 1/(1+h_len), x 1/sqrt(1+h_len); fixed-w AUC change by history bucket | **x 1/(1+h_len): +0.000139 (7/8: +21.8 +12.7 +21.1 -1.1 / +17.0 +11.6 +1.2 +26.9 e-5)**; x 1/sqrt: +0.000136; by bucket at w -0.03: h_len<5 **+0.00042**, 5-14 +0.00014, 15-20 +0.00006 | CONFIRMED: concentrated in light users, as E_u[softmax] under a noisy user estimate predicts |
| 7c | Stacking with the team riders | `fable4_crowd.py` column over B176, and over B176 + L1 + L22 (`data/r8_b176_riders_va.npy`) | over B176 **+0.000104 (7/8)**; over B176+L1+L22 **+0.000096 (7/8: +16.1 +6.0 +20.5 -8.6 / +17.7 +1.3 +6.4 +17.6 e-5)**, w -0.025..-0.04 | stacks with L1/L22 (orthogonal mechanism) |
| 9 | Second-order posterior-predictive form `pp2`: s2_u (|v_i - vbar|^2 - E_p|v - vbar|^2), s2_u = 1/(k0 + h_len), and nl / (k0 + h_len) | `pp2.py`, days 4 and 6 | day 4: pp2 b0.5 k1 **+0.000152 (7/8)**, nlh b0.5 k1 +0.000134 (8/8); **day 6: pp2 -0.000003 (5/8), nlh +0.000008 (5/8)** | history-scaled forms win on day 4 but vanish on day 6 |
| 9b | Why day 6 differs: population | eval vs val legs | eval: h_len < 5 for **13.5 %** of events, delay p90 70 h; **day-4 val 13.5 %, p90 46 h; day-6 leg 7.3 %, p90 21 h** | the day-6 leg (1-day target window) has half the light users that carry this effect; eval matches the day-4 population. Ship the unscaled nl_b1.0 (passes both legs); the scaled forms are a day-4-only upside |
| 9c | Same, by history bucket at fixed w (rider nl_b1.0) | day 4 / day 6 | day 4: h<5 +22.4 (w -0.02) / +33.0 (w -0.04) e-5, 5-14 +12.2/+16.2, 15-20 +5.9/+3.6; **day 6: h<5 +0.0/-14.5 (25.5k rows, noisy), 5-14 +8.3/+7.2, 15-20 +2.2/-4.0** | the light-user concentration does not replicate on day 6 (small cohort there); the mid-history gain does. Treat the mechanism as partly unexplained |
| 10 | The context effect inside a head (a family, not a rider): 141 production columns + 4 crowding columns (crowd_dev, nl weighted by the head's own postU_pclick and by 14*sph_full, top-1 similarity), frames d1-3, sphfit_lw at each frame cutoff | family gate | standalone 0.81221 (all-column head without them 0.81191), within rho 0.933; family -0.000002 (0/8) | DEAD as a member: a head learns it, but a single head is still absorbed by P5. The value is in the blend-level rider |
| 11 | Does it survive J6 (the conditional-logit user posterior, the fleet's best within-event posterior offset)? | base = z(P5) + 0.025 z(J6 n16) (full-val w), rider `fable4_crowd` | **+0.000120 (7/8: +18.7 +8.0 +24.9 -5.7 / +20.4 +1.6 +8.4 +19.3 e-5)**; corr(crowd, J6) 0.50 | not absorbed by J6; stacks |
| 12 | Item basin for the similarity | nl_b1.0 with sphfit k16_lw, k20_prod, LightGCN config A (test 3), both legs | day 4: k16_lw +0.000118 (7/8), k20_prod +0.000104 (6/8), **LightGCN +0.000116 (7/8)**; day 6: k16_lw +0.000023 (7/8), k20_prod +0.000018 (8/8), LightGCN +0.000010 (7/8) (k24_lw: +0.000105 / +0.000037) | robust to the basin (even a non-sphere LightGCN basin gives it), so it is a slate property, not a quirk of one fit. Keep k24_lw (best day 6) |
| 13 | Is it a disguised within-event temperature? (the column correlates 0.52 with rank(base)) | residualise on within-event P5 deviation (cubic) + within-rank dummies (R2 0.33), gate the residual; and the deviation alone | deviation alone (pure temperature) -0.000001 (0/8, w 0); **residual +0.000117 (6/8)** | NOT a temperature: the similarity structure itself carries it |
| 14 | Other slate context effects on top of P5 + crowd (w -0.035) | max similarity to a better-scored competitor (decoy/dominance), mean similarity to worse competitors, similarity weighted toward weak competitors, top-ranked x crowding | -0.000018 (0/8), -0.000009 (4/8), -0.000004 (4/8), -0.000004 (3/8) | DEAD: the utility-weighted form already holds the effect |
| 15 | Ceiling of the slate-similarity block: cross-fitted residual LightGBM (8 leaves, 300 rounds, init = logistic(z(P5))) on 12 pairwise-similarity features + h_len | 4 event folds | -0.000072 (-17.1 -1.5 +8.2 -18.5 e-5) | uninformative: the residual GBDT recalibrates the global order and loses, as Fable r2 #12 found; the additive rider is the right form |
| 16 | Basin average (z-sum of the k24_lw, k16_lw and LightGCN columns) | both legs | day 4 +0.000119 (7/8); day 6 +0.000024 (8/8) | no better than k24_lw alone (+0.000105 / +0.000037); ship the single column |
| 17 | Crowding in **exposure** space (normalised impression SVD 16, popularity component dropped, same utility weights) | rider over P5, and over P5 + crowd | -0.000007 (0/8); +0.000000 (0/8); corr with the taste column 0.004 | DEAD: the effect lives in taste space only, i.e. in the choice layer, not the sampler |
| 18 | Similarity kernel in the crowd column | relu(cos), sign*cos^2, exp(2 cos), exp(4 cos), both legs | day 4 +0.000077 / +0.000118 / +0.000098 / +0.000074 (all 7/8); day 6 +0.000030 / +0.000030 / +0.000037 (8/8) / +0.000027 | linear cos (+0.000105 / +0.000037) is as good as any; keep it |
| 19 | (17:15, back to the member) Raw LightGCN cosine as a member, no head | family gate vs P5 (grid 0..0.2 step 0.01) | standalone 0.78812, within rho 0.875; family 0 (0/8, w 0) | DEAD |
| 20 | LightGCN-style smoothing of the production items: V1 = a V + (1-a) (item -> clickers -> items) V, flat a or count-dependent a, Rocchio users | within AUC, rider gates | within 0.7926 -> 0.7927..0.7931; rider of the difference -0.000014 (0/8) | DEAD: graph smoothing adds nothing to the sphere fit |

## HANDOFF: C1, slate-crowding rider (nested-logit / posterior-predictive context effect). NOT a new lineage

**No new lineage passed.** Two full families were built and gated (LGH = LightGCN basin + rate block, test 4; the
crowding-feature head, test 10). Both were absorbed (family w = 0 in 8/8 folds). The find that does pass is a
within-slate context effect that no member models: a candidate that is similar in taste space to its *strong* slate
competitors gets less click share than P5 predicts.

- **Column:** `nl_i = sum_{j != i} cos(v_i, v_j) w_j / sum_{j != i} w_j`, where `w_j = exp(z(base)_j)` is the
  competitor's within-slate softmax share under the base. Then demean within the slate. `v` = leak-fixed sphere
  items `data/sphfit_c{cutoff}_k24_lw.npy` at the row's cutoff.
- **Script:** `fable4_crowd.py` (repo root, untracked; numpy/scipy, about 1 min, under 2 GB).
  `python fable4_crowd.py {val|d6|eval} BASE.npy OUT.npy [B=1.0]`. Rows: val = pool `va_rowidx`, d6 =
  `data/r8/d6/box5_d6_rows.npy`, eval = pool `ev_rowid`.
  **It needs the base it rides on** (the weights come from that base), so rebuild it on the final blend before you
  apply it. The weights are rank-based, so any monotone version of the blend gives the same column.
- **Use:** `s = probit(rank(base)) + w * z(col)` with **w < 0**. Fold w: day 4 -0.025..-0.04 (full-val -0.035);
  day 6 -0.015..-0.02. Suggested **w = -0.025**.
- **Gates** (grid w on 3 training folds, 4 event folds x 2 seeds):

| leg / base | mean | folds (e-5) |
|---|---|---|
| day 4 over P5 | **+0.000105** | 7/8: +17.0 +7.2 +21.3 -6.5 / +19.0 +0.3 +7.1 +18.7 |
| day 4 over B176 | +0.000104 | 7/8 |
| day 4 over B176 + L1 + L22 (`r8_b176_riders_va`) | **+0.000096** | 7/8: +16.1 +6.0 +20.5 -8.6 / +17.7 +1.3 +6.4 +17.6 |
| day 4 over P5 + J6 (0.025 z) | +0.000120 | 7/8 |
| **day 6 over box5_d6_base** | **+0.000037** | **8/8**: +1.5 +6.1 +6.0 +0.9 / +5.0 +5.0 +2.6 +2.7 |

- **Robustness:**
  - The same effect appears with the k16_lw, k20 and LightGCN item bases (test 12).
  - It is not a temperature: the within-deviation alone gives 0, and the residualised column still gives +0.000117 (test 13).
  - It is purely within-event: the slate-mean part gives 0 (test 5).
- **Why day 6 is smaller:** the gain is largest for light-history users on day 4 (test 8). The day-6 leg's one-day
  window has half as many light-history users (7.3 % vs 13.5 %). Eval matches the day-4 population: 13.5 %, and a
  delay p90 of 70 h (test 9b).
  - Caveat: on day 6 the light-user bucket itself shows no gain (25k rows, noisy; test 9c).
  - Day-4-only upside: history-scaled forms give +0.00014..+0.00016 on day 4 but about 0 on day 6. Do not ship them.
- **Mechanism (test 6):** a pure-MNL twin with true item vectors and Rocchio users shows the same negative coefficient
  (-0.040 per sd, against -0.055 on real data). So it is mostly the posterior-predictive / Jensen effect of noisy user
  estimates: if the user is near a crowded region, the similar items split the share. P5's posterior members
  (f24, W6b, and J6 added) do not absorb it.
- **Files** (md5 prefix):
  - val over P5: `data/fable4_crowd_P5_va.npy` (60184513)
  - val over B176: `data/fable4_crowd_B176_va.npy` (d1d7bf78)
  - eval with B176 weights, pool `ev_rowid` order: `data/fable4_crowd_B176_ev_poolorder.npy` (02e7c3b7). Its base is
    `data/fable4_B176_ev_poolorder.npy` (5f6dd4ce), the B176 eval remapped from eval.npz order.
  - day-6 leg: `data/fable4_crowd_d6base_d6.npy` (dde00230)
  - script: `fable4_crowd.py` (093ced0c)
  - Column sd 0.173 on val, d6 and eval; eval percentiles 1/50/99 = -0.446 / 0.012 / 0.375 (val -0.448 / 0.012 / 0.377).
- **Leak notes:** item vectors come from the leak-fixed sphere fit at the cutoff (val 24 Jan, d6 26 Jan, eval 27 Jan;
  the script asserts that every target is after its cutoff). The slate is the row's own slate. The weights come from
  the base score only. No labels are used.

### Update 17:20 UTC (after the coordinator's message)
- **Base for the next build is RAY** = 0.6 rank(P5) + 0.4 rank(P9). P9 val/eval are not on this laptop, so the columns
  above are built on P5 (val) and B176 (eval). Before using the rider on RAY, rebuild it on RAY itself:
  `python fable4_crowd.py val RAY_va.npy data/fable4_crowd_RAY_va.npy`, then `... eval RAY_ev_poolorder.npy ...` and
  `... d6 RAY_d6.npy ...` (the d6 base must be in `box5_d6_rows` order). Re-gate it on RAY val: expect about
  +0.0001 if RAY behaves like P5 and B176 (over P5 +0.000105, over B176 +0.000104, over B176+L1+L22 +0.000096).
- **Note (4), the fixed-g d6 bias:** my d6 leg does not use a fixed g. w is grid-fitted on the 3 training folds in
  every one of the 8 folds (`rg6.py` / `crowd4.py`), so the +0.000037 (8/8) is not affected by that bias. The column
  correlates with rank(base) at 0.52 (test 13), so a fixed-g gate tuned for P5 offsets would be the wrong check for it.
- **Member hunt:** every LightGCN form is absorbed: the LGH head (test 4), all columns + LightGCN (4b), the raw basin
  (19) and smoothing (20). I have no uncorrelated member to hand in. The crowd rider is the only deliverable.
