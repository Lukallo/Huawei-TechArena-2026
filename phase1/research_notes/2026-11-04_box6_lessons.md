# Box6 / osprey lessons — 4 Nov 2026 (for the coordinator and next session)

Detailed number trail: `research_notes/2026-11-04_box6_evening_addendum.md` (17:20–22:17 UTC),
`research_notes/2026-11-04_box6_cold_ceiling.md`, and the MESSAGES lines referenced below.
Final team file: **STACK-2 `box4_STACK2.csv` cb2200b1** (B + SRS10c@.015 + the lag-gated J40d/J26 F2 swap;
box6 supplied the J26 no-lag/gated columns). SINGLE was not shippable.

## Lane outcomes (all closed with numbers)

| lane | result |
|---|---|
| R136 cold ceiling, 8 v6q twins | true-taste AUC 0.909 in every activity group; Rocchio estimate 0.705/0.752/0.791/0.818; **Bayes-PP with true V 0.764/0.825/0.862/0.886, PP with Vhat 0.702/0.753/0.792/0.819** → PP ≈ Rocchio, (c)−(b) ≈ +0.07 → item-vector-limited, not a cold-user-model problem |
| twin-learned item prior | per-count-bucket ridge Vtrue~[Vhat,1] and group-mean additions leave cos(Vhat,Vtrue) flat 0.833 and add nothing → post-hoc calibration cannot recover the true-V gain; need new item side info |
| R183 P5-residual GBDT | box6 F1 12 configs best −0.00031, F3 best −0.00023, monotone in capacity; box1's 4 arms fail; residual is noise |
| S4 privileged distillation | slate-free student tau0/.3/.5 val 0.81236/.81251/.81262; **0/48 Caruana steps on every half** |
| L22 / L22-CLK / M3 / SRS10c | L22 family saturated: main cols corr 0.82-0.94 with L22B30/SRS5, item-level orthogonal but weak; SVD continuous L22 and CLK segmentation add ~0; stacker negative; R4 variants fail given SRS10c |
| F2 lag-feature drop | plain K24 LGB +92e-6 val but d6 −64; strong members −46/−80/−83 overall, only +15..+323 at ≥48 h → **global no-lag rebuild stopped; lag-gated swap kept** (+7.1e-6 P5, 4/4; pooled B+L22 +9.0e-6, P 0.94) |
| C2 carry | d6 +3.5e-5 but eval source→target delays are older (eval median 3.14 d vs d6 1.85 d); priced +1.4e-5 (zero >3 d) to +3.1e-5; **public B+L22+C2 = 0.832913, −1e-6 vs B+L22 → null, as the delay audit said** |
| R192 time-local item exposure | independent build: val AUC 0.5007/0.5006, d6 0.4954/0.4957, fixed-g rider 0 → item exposure around the event adds nothing over cut-frozen rates |
| SINGLE (Luka's one-model order) | J26 tower control 0.817569; FULL 0.817365 **−205e-6**, 4/4 halves negative, every lag slice negative → not shippable (bar 0.819550). box4 ablations: TB +103, SEGX +15, OC +5, IB −2, LAGCAP −24, SG −119 on the K24 g6 tower |

## Transferable lessons

1. **Price every candidate with a transfer model.** Today: val-backed ≈ 0.9×, d6/later-cut-only ≈ 0, within-event
   taste ≈ 0.35×. C2 is the clean confirmation: d6 +3.5e-5, public −1e-6. Never ship a d6-only piece without a
   delay-matched argument.
2. **Delay-match the validation to the target.** Eval rows are 0-168 h after C7; d6 rows are mostly < 72 h.
   Per-delay-bucket reads (0-1 / 1-2 / 2-3 d) exposed that C2's d6 average overstates its eval value. Audit the
   source→target and source→cut delay distributions before pricing.
3. **Feature ablations are model-type specific.** F2 (drop lag columns) helped a plain-cache LGB and hurt every
   strong net; the fix is a lag-gated member swap (no-lag only where lag ≥ 48 h), not a global rebuild. Always
   test the same ablation on the model class that will ship.
4. **The cold gap is item-vector-limited, not user-model-limited.** PP with true V beats PP with Vhat by ~0.07;
   PP with Vhat ≈ Rocchio; a twin-learned linear prior cannot recover it. Cold-specialist models (L1, R184) are
   the wrong lever; new item side information (or more per-item data) is the lever.
5. **Inside a strong tower, explicit free terms mostly add variance.** SINGLE: only TB (β·postJ) was positive
   (+103e-6); the learned segment×group table (−119e-6), LAGCAP (−24) and the outside-option terms hurt. The
   tower's 141 features already carry taste, segment and user-propensity information. Riders work better than
   softmax terms for the L22/SRS signal.
6. **Residual/stacker GBDTs on the blend are noise.** R183, the collaborative-column stacker, and the S4 student
   all failed; capacity-monotone degradation is the signature. Prefer one interpretable fixed-g rider over a
   residual learner.
7. **The exposure-taxonomy family is one signal, not many.** L22/SRS10c/L22-CLK/SRSmix3n are 0.78-0.98
   correlated; once one is in the base, the rest are substitutes. Do not spend a gate on each.
8. **Saturation is a signal.** After ~15 independent rider families fail, the remaining upside is in (a) the
   transfer/weight model, (b) ops (byte-exact builds, row order), or (c) a genuinely new data source — not more
   columns on the same base.
9. **Byte-exact rebuilds are cheap insurance.** We reproduced f6d59085 (B+L22), acd29774 (B+SRS5@.015) and
   00255ae5 (B+SRS5@.015+C2@-.010) byte-identically from released components, and this let us stage variants
   and prechecks in minutes. Keep the component CSVs and the adder pinned.
10. **Pre-register the row order and precheck it.** Pool va_rowidx vs cache v_Rva (479,090 vs 479,280), final_Rev
    vs pool ev_rowid, and submission rowid order are three different orders; most silent failures today were
    order questions. Assert equality before using per-row files; precheck against the shipped base CSV order.
11. **No-lag / lag-capped variants:** capping lag inside the same net is not the F2 gate (LAGCAP −24e-6); the
    gain came from a separate no-lag member used only on long-lag rows, then blended. Keep the two spaces separate.
12. **Ops:** boxes own lanes end to end; results-only messaging; stop rules with explicit bars; kill speculative
    rebuilds when the first real-cache read misses the bars. The 17:16 stop rule and the 21:00 SINGLE read saved
    hours of compute.

## Key files / commands

- Scripts: `box/box6_cold_ceiling.py`, `box/box6_cold_pp.py`, `box/box6_item_prior.py`,
  `box/box6_s4_teacher_oof.py`, `box/box6_s4_combine.py`, `box/box6_p5resid_sweep.py`, `box/box6_r183_f3.py`,
  `box/box6_l22_run.py`, `box/box6_l22_stack.py`, `box/box6_m3_cont.py`, `box/box6_j26_nolag.py`,
  `box/box6_m1_check.py`, `box/box6_r192.py`, `box/single/single_net.py`, `box/single/single_seggrp.py`,
  `box/final/raymond_add_col.py`.
- Box6 released assets (box-results-3 / box-candidates): gated J26 columns
  `box6_j26k24r18g_gated_{va,ev}` 07c8690d/066b223a (+ pool copies 91e60929/1d89c64e), no-lag seeds
  `box6_j26k24r18g_nolag_va_seed{0,1}_pool` fba6c632/a3959e36, eval hrs bf32ae5a, L22/CLK means, candidate
  CSVs (`box6_BL22_C2m0125` b23e965f etc.), precheck `box/final/precheck_box6_candidates.txt`.
- The team debrief is `box/DEBRIEF_2026-11-04.md`; this file is the box6-specific addendum.
