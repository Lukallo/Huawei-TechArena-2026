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

## From r2disc IDEAS.md files (Robin r0 DEAD_SEED)
Numbers are dLB vs the shipped rule (mode 2) or vs mode 4 as stated, (SE), splits as in the source. Source folder in [].

## Re-offer scoring among past clicks
- Hawkes kernel sum exp(-age/6d): +0.70/+0.49/+0.07 (T=2/3/4), gain -> 0 at T=4, on-slate only [papers #1]. (Same mechanism as tie_decay, already built.)
- Geometric decay over click index (TIFU-KNN) r=0.85-0.98: +0.58/+0.67/+0.13, ~0 at T=4 [papers #2]. (= tie_decay family.)
- ACT-R base-level activation ln sum a^-d: +0.48/+0.17/-0.18 [papers #3].
- Recency-rank power law sum (k+1)^-d: d=0.1 +0.20/+0.18/+0.02; d=1 -2.56/-2.67/-3.97 [papers].
- RepeatNet last-click bonus n+b*[last]: b=1 -2.08/-1.50/-1.58; b=2 -3.2..-3.9 [papers]. Last-3-clicks bonus b=0.5: +0.18/+0.51/-0.03 [papers].
- ACT-R spacing (distinct click-days): -0.19/-0.14/+0.05; days-first -0.32/-0.44/-0.12 [papers].
- Tie -> oldest first click: -3.53/-1.78/-1.29 [papers].
- Most clicks among last 5, then count: -0.35 (0.24) T=4 / +0.61 (0.17) T=2 [pick #1]. count + last-5 count: +0.02 / +0.65, sign unstable [pick #1].
- count + current streak length: -1.68 (0.30) / -2.15 (0.27) [pick #1].
- Round-1 clicks first, then count: 0.00 (0.16) / +0.19 (0.11) [pick #1].
- Tie -> item global round-1 win share: -0.23 (0.32) / -1.79 (0.31) [pick #1]; ceiling run: -0.34 (0.26) T=3 / +0.15 (0.27) T=4 [ceiling #2].
- count - 0.15 x losses / tie -> fewest losses: -0.61 (0.20) / -0.69 (0.16) [pick #1].
- Tie -> slate coverage: -0.44 (0.25) / -0.41 (0.29) [ceiling #2]. count + 10 x global win rate: -0.92 (0.32) / -0.51 (0.32) [ceiling #2].
- Top count 1 -> lane A: -0.14 (0.16) / -0.12 (0.13) [ceiling #2]. Top <= 2 -> best consensus item: -6.39 (0.35) / -3.72 (0.33) [ceiling #2].
- Tiny logistic scorer with switch margin: dLB -0.73 (3->4) .. -1.41 (4->3); dEST +0.3..+0.7 is model-valued [pick #2].
- Larger logistic (21 history features): dLB -3.8 .. -8.4, probabilities unstable across splits [pick #3].
- "Most-clicked among items rivals always offered (>75 %)": +0.91 (0.28) T=4 LB but h2h 7.1 vs 70.7 (n=99): LB artefact [pick #4].

## Choice model / mode 4 variants
- RICH features (+item, +interaction, 43 feats): dLB vs mode 4 -3.90 (0.34) T=4 / -3.77 (0.28) T=3 [model2].
- Times-seen features: LL worse frozen; seen+staleness lags 0+1: h2h vs mode 4 -18.0 (5.7) at T=3 [model2].
- Training lags 0+1: +0.35 / -0.16 dLB, dEST +0.31 (0.08) / +0.11 (0.05) — model-valued, tiny [model2].
- LightGBM listwise (rank_xendcg): test LL -1.184..-1.200 vs -1.119 clogit; worse [model2].
- L2 = 10/100, binned one-hots of count/relmax/f: no change (< 0.0005 LL) [model2].
- Ratio objective with no-click outside option, lambda 0-0.58, delta 0-0.10: best +0.17 (0.11) T=4 / -0.13 (0.09) T=3 vs mode 4; lambda 0 -0.76 (0.30) [ratio].
- BAN_SHOWN (never switch to shown-never-clicked item): LB 48.00 vs 47.96 (T=4), 46.96 vs 46.96 (T=3) [switch].
- Delta curve 0.05-0.125: flat; segment-specific delta and per-candidate calibration: within SE [switch].
- Exposures-since-last-click feature with frozen history: adds nothing [switch].
- warm_only=False for cold rows (model's cold picks): same item up to 12 rows, never-clicked win share decays 14.5 -> 4.8 % [switch (c)].
- tie_decay 0.95 inside mode 4 (model mode): dLB +0.02 (0.08) T=4 / +0.21 (0.09) T=3, h0 h2h -4.0, dEST ~0 [upgrade A]. (Mode-2-level td is in the round-3 policy.)

## Dynamic state / rollout
- State table W[clicks, exposures] as the warm pick: dLB -4.2 / -3.0 / -4.2 (T=4/3/2) [research2 A, #3].
- Gate the hit by favourite's state value W <= 0.35 instead of click count: +5 / +6 / +20 vs +18 / +38 / +27 for the click gate [research2 B].
- Target dormant users by days since last click: -14.5 .. +3.3, no gain within one-click users [research2 C].
- Catalogue metadata as hit finder: nothing usable [research2 D].
- Rollout with sampled clicks: top-1 -1.9 (0.2) at 3-day horizon vs frozen; simulated exposures alone -3.7 top-1 [rollout].
- Hours-since-previous-row feature on frozen state: top-1 55.55 vs 57.72 (worse) [rollout §3].
- Item age since valid_from: +0.4..+1.6 top-1 but a day-of-round trend, coefficient flips, P explodes to 0.66-0.74 vs 0.42 [rollout §3]. (Retest only with round-2 labels.)
- Lag-matched training snapshots: top-1 within +-0.8, nothing robust [rollout §3]. (Retest with round-2 labels.)
- Fresh-state oracle fed real in-round clicks: only +0.0/+1.1/+2.4 top-1 at 1/2/3 days [rollout] (bounds every rollout idea).

## Rivals / hedge
- Scenario hedge q (assume rivals offer most-recent/most-clicked with prob q): -0.2..+0.15 simulated; replay dEST -0.3..-0.6 (2-3 SE) at T=3 [rivals].
- Rotate to a different item on later rows for the pre-round favourite: win rate rises 0.32 -> 0.43 over rows, no case [rivals fatigue].

## Weak-history / hits
- Hit rotation for 1-click users (override mode 4): h2h +15 (11) / +32 (10) at T=2 but fails 2 SE on half 0, dEST sign flips (-6.5 / -11.2 chain at T=2) [hitrot #2].
- first2 hit rule on both segments: dEST -1.4 (0.7) / -2.9 (0.6) at T=2 [hitrot].
- Hit for users with top count 2+ clicks: -6.0 (2.8) at 2 clicks, -23.7 at 3, -41 at 4+ (T=2) [nohist].
- Pre-round CTR as hit identifier: corr 0.05 with round-1 win share [nohist].

## Not dead (do not list as dead): bestresp rival mode (shipped), nohist ideas 1-3 / hitrot no-click rows (proposed or shipped as alt_hits),
research2 #1 (hit schedule), #2 (free-ride exploration), #4 last-click 3 h override (untested, <= +0.1), ceiling #1 hot fresh item (bet).

## Night loop r1 (Nami, ties; 18 variants on tied top-count rows, T=3 / T=4 dLB vs round-3 policy)
- New-item-first on ties 0.00 (0.15) / +0.18 (0.14) — best, noise. Fewest skips since last click -1.63 / -1.01; demote skipped 2+ -1.16 / -0.94; fewest losses -0.77 / -0.48; moved-away -0.63 / -0.26; user CTR -1.78 / -1.04; global win share LOO -0.78 / +0.03; last-day momentum -0.77 / -0.21; pooled-slate wins -0.15 / 0.00; bigger slates -0.40 / -0.23; older-first on k-k -1.74 / -1.09; exposure-controlled skip -0.24 / -0.20. Mechanism: decayed recency already holds the signal; skipped items are rival-offered, demoting them drops on-slate 93.6 -> 88-90 %. (r1/nami/RESULT.md)

## Night loop r1 (Luffy, staleness; ~40 variants, T=1/T=2 frames)
- Staleness = missing in-round clicks, not something the row timestamp can recover: day-4 LB with history ending T=1..4 = 47.1/50.9/52.8/54.0; fixed T=1, days 1-4 = 48.6/47.5/45.2/47.1 (flat, non-monotone).
- Day-based switch to the most recent click: default wins every stale day (T=1 43/44/36/37 vs 26/22/25/24). Day-dependent rival threshold: no crossing.
- Day-aware power-law kernel (row time - click time): best +0.04 (0.07) T=1 / -0.09 T=2; stronger kernels -0.3..-1.6 (z to -7); shuffled-time control identical.
- Time-aware clogit over past clicks: +0.58 (0.22) fit T=2/test T=1 but no-time +0.38 and shuffled-time +0.36 -> time part ~+0.2 noise; on-slate 97-99 % / h2h -8..-16 = rival-offered artefact.
- Mid-round new items (521 in r1): never offered by any team, 0 clicks -> unmeasurable pure bet.
- Note: T=3/T=4 inflate absolute LB 2-4 pts vs a 5-day round, but paired dLB between policies does not depend on row date: splits stay valid for ranking.

## Night loop r2 (Luffy, warm clear favourites; 3,710 binned cells + 7 hand rules, select T=2, confirm T=3/T=4)
- Fragile-favourite switches (to runner-up or most recent): every bin with n >= 40 on all splits keeps the favourite ahead; misses spread (runner-up 13.7 %, other past 12.8 %, shown-never 5.9 %, never-seen 9.8 %).
- A margin-1 + newer runner-up + fav skipped: -1.98 / -1.43 / -1.34; B near-tie c2/c1 > 0.67 + newer runner-up: -0.18 / -0.02 / -0.18 (h2h +5.0, 218 rows); C most recent after 2+ clicks + 2+ fav skips: -0.42 / -1.51 / -2.00; D-G trend/entropy/share/solo-familiar <= +0.01. 141 positive T=2 cells sum -257 / -741 rows on T=3 / T=4. (r2/luffy/RESULT.md)

## Night loop r3 (Nami, NO valid past click, exact replay on round-2 labels; 764 clicked rows / 3,370 rows / 221 users)
- #151 serves these rows from lane A only (2 items: b34042 71 %, 3e94ad 29 %): 15.84 vs best item/day in hindsight 27.49.
- alt_hits (already built; = "swap to the other lane-A item if the user already saw the pick"): +6.81 (2.19) on the segment, halves +5.41 (3.05) / +8.12 (2.67), shuffled +1.70 -> ~+0.15 realised. INDEPENDENT REPLICATION of Luka's +0.15 +- 0.05. Not new.
- On top of alt_hits: seen>=2 -> next unseen top-5 hit +0.26 on 40 rows (noise). Always best unseen hit +3.40 (2.32) (weaker than alt_hits). Expired-fav co-click/successor/co-click x hit -3.9..-4.2 (SE ~0.9). Consensus hits (1-day, 5-day, all-history) and most-shown item -15.8. (r3/nami/RESULT.md)

## Night loop r4 (Nami, warm top-count-1 users, exact replay on round-2 labels; 97 variants, official dScore vs r3 config)
- Segment = users with 15-20 events whose favourites expired (not thin users). 1 once-item 3,008 rows (pick q 0.64 = hindsight best); 2 once-items 2,736 (0.55 vs 0.64); 3+ 7,591 (0.38 vs 0.59).
- Which once-item: missdecay = fewest shows, tie -> most recent. Alternatives: most recent -0.68 (0.10), prev-round popularity -2.40, distinct clickers -2.92, co-click -1.34, oldest -3.24, most shown -2.58, latest expiry -1.27. Tie-break only: popularity -0.52 (0.14), co-click -0.33 (0.09), expiry -0.20/-0.36, oldest -1.86.
- Leave once-items after >= 2/3/5/8 skips for prev-round hit (-0.08..-0.18), hit #2 (-0.04..-0.38), co-click top (-0.04..-0.41), unseen top-5 hit (~0). Unmeasurable upper bound for 1-item 2+ skips -> hit: ~+0.03. (r4/nami/RESULT.md)

## Night loop r3 (Daredevil, Fable fresh eyes, exact replay on round-2 labels, paired vs #151; realised + IPW official estimate)
- H2 game-born weak-favourite users day 0 -> fresh never-shown hit -0.10 (0.07), wider gates -0.47..-3.38. H1 new users skip mid-round-expiring item -0.08 (0.13); other hit throughout -3.10. H3 plain most-clicked for low-activity users -0.17..-2.69. H4 pre-only users: ratio/missdecay/tie_decay pick the same item (0.00). H5 missdecay re-tune on IPW: -0.19..-2.48.
- Facts: pooled slate 3.04 items; 19.5 % rows single-item (#151 matches 99.98 %); #151 on-slate 99.8 % of warm rows -> no hidden official-scale loss.

## Night loop r5 (Luffy, round-4 bet: fresh never-shown item rotation for game-born no-valid-click users, 2,645 rows)
- NOT WORTH IT: novelty premium exists only for hits (NEW hit5 lift 1.86 vs seen 0.74; NEW pop 1.26 vs seen 1.35; NEW rare 0.98 vs 1.00) = what alt_hits already harvests. Top-5 rotation vs alt_hits -0.36 (0.5) realised on segment (exact on 97 %); deeper rotation unmeasurable (8-12 % on slate): whole-game official +0.07 (0.08) best / -0.05 uniform / -0.27 worst. (r5/luffy/RESULT.md)
