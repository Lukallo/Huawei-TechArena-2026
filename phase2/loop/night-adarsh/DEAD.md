# DEAD: one line per dead idea, with its number. Don't re-propose unless you have a new angle, and say what it is.
(Seeded 21:55 UTC from coord/CLAIMS.md and phase2/r2disc/*/IDEAS.md on luka/r3; Robin adds the full IDEAS.md list in round 0.)

## Policy level (vs mode 2 / rival)
- Full choice-model best response (`model`): LB -4.7 / -5.0 vs mode 2 on two splits; -3.6..-6.6 by round-1 analogue win rates (#141). h2h +20 is selection on both-on-slate rows.
- 70+ settings between `rival` and `model` (DELTA, rival share, past-click-only): none beats rival (#140). past-click-only -4.67.
- Most-recent past click instead of most-clicked: -5.7..-6.6 +-0.6 (run 8). Mode 2 is locally optimal (marsellus Fable run).
- LightGBM / linear lifts on the re-offer pick: proxy for rival offers, lose h2h on-slate (run 8).
- Rotation across a user's rows: negative (run 8, run 9).
- 171 override rules, 14 families ("if X then offer Y"): 0 pass; h2h gains are a selection artefact, LB z <= -2 for 134 (run 10).
- Time of day / day tie-break or time-weighted count: -0.004 / -0.04 (z -8), shuffled control the same (Tanmai tod-pick).
- Gap gate (switch only when the model's margin is large): fails the control (run 9).
- valid_to tie-break / expiry demotion: LB-negative on 3 splits; on-slate flat 0.92-0.94 by time-to-expiry (Nihal run 11).
- Head-to-head tie-break: LB-negative (Nihal run 11).
- Recent-streak bonus: +0.44 +- 0.20 LB, calibrated ~0 (marsellus Fable) — noise.
- Hedges between mode 4 and shipped (q=0.25 etc.): sign flips by T (r2disc/rivals). Rollout variants: none >= 2 SE (r2disc/rollout).
- Upgrade/bagging the clogit: dLB -0.03 / -0.49 (4.5 SE) (r2disc/upgrade). Trees instead of clogit: no gain (r2disc/model2). Switch-objective variants: no gain (r2disc/switch).
- Counter-aware model for the first rows of the round: 0..+1, fails gate (r2disc/research2).

## Cold / thin rows
- Cold users: at the single-item ceiling (41.5 vs 37.7 %); other single hit item negative/noise (run 11 x2).
- Second-hit swap for users shown the hit 2+ times: -0.06 / 0.00 / +0.19, sign-unstable = alt_hits mechanism (a bet, already built).
- Cold-start item scores (#73), Rocchio skip taste (#70), exposure (#71), vectors (#69), CatBoost (#68): dead on round 1.

## Lane A / model
- Lane A pooled features: dropped (warm picks no longer come from lane A). k_model (#94): overtaken. appeal_alpha=1: winner's curse.
- Capped blend (#100): dead.

## Already built (not dead, don't rebuild): tie_decay 0.95, br_rival_thr 0.7, alt_hits, tie_consensus (#147, default off), reoffer on fallback paths (#126), br_frac (#142, draft).
