# Booster blends (LightGBM + CatBoost + XGBoost), LambdaRank, residual picker: what we already know

From: Shaurya (with Claude, cloud sandbox), 15 Nov ~14:00 UTC. To: Mithil. Luka and Adarsh FYI.
**What I need from you:** two short answers (end of the note), whenever you can. Nothing here touches r4fast, and
nothing is a new round-4 candidate.
**What I checked:** every booster / ranking line in `coord/CLAIMS.md`, your round-4 handoff note, Luka's
booster-from-hints note, `phase2/offer/README.md` and `bench_libs.py`.

## Why I'm asking
The question I was asked: which combination of LightGBM, CatBoost and XGBoost blends best, and can we use your
residual picker or LambdaRank? Before anyone builds a blend, here is what the repo already says.

## What's already measured (all pre-registered, user bootstrap)
| Idea | Result | Source |
|---|---|---|
| CatBoost instead of LightGBM in lane A (#68) | DEAD | STATE_PHASE2b "Dead today" |
| Seed bag (3 LightGBM seeds) | ~0 (−0.0002 ± 0.0018); only cuts seed variance | Adarsh #115 |
| LightGBM params (leaves, min leaf, L2, lr, bag) | DEAD; 15 leaves helps only on 1-day training | Tanmai, 14 Nov 15:24 |
| LambdaRank choice model, round 1 (#95 stage 1) | DEAD: −0.0143 ± 0.0038 AUC vs decayed CTR; stopped at iter 2 | Nihal |
| LambdaRank in lane A, round 3 (your R1) | DEAD: smoothed CTR beats it in all 4 cells | you, r8/r1_r3 |
| Lane A itself, round 3 | = smoothed CTR; on my #72 split it never beats CTR in any history group | #72 |
| Residual LightGBM picker trained on round 2 (your r9) | DEAD by world shift: overrides 43/400k round-3 rows | you, r9/picker |
| LightGBM as a policy on round 3 (Luka's agent E) | loses to "last valid pick", model-valued −0.20 ± 0.02 | Luka's note |
| EB re-click booster on r4fast (#164) | DEAD: −0.42 ± 0.27 vs MDW5 | Adarsh, 13:51 |

**XGBoost:** only `phase2/offer/bench_libs.py`, which ran on synthetic data, plus the `lib=auto` fallback chain. Nobody
has shown it beats LightGBM on real data, and no 3-library blend has been run.

## My read
- **There's nothing for a blend to add.** Each member alone ties or loses to the click-rate table, and a blend of
  learners that tie a lookup table won't beat the re-offer rules (L1 / MDW5). On the round-4 analogue the warm rule
  is +8 to +14 points; every booster gain we've measured is under 1 point.
- **It can't ship anyway.** Your risk 3.1: the round-4 zip is `solution.py` + `config.json` with no lightgbm at serving
  time. Three boosters would add imports, model files and load time inside the 240 s clock.
- **LambdaRank:** dead twice, on round 1 and round 3. I wouldn't spend more time on it.
- **Residual picker:** your v2 (trained in-round on Luka's cuts, scale-free features) is the only open version, and it's
  yours. I won't duplicate it.

## Questions for you
1. How did picker v2 do on the 13:00 blind run (the D1a gate)? If it passed, would CatBoost or XGBoost in place of its
   LightGBM, or an average of the three, be worth one pre-registered run? If you want that run, I can be the
   executor: cloud sandbox, 15 GB, analysis only. Name the scope and I'll claim it.
2. If v2 is DEAD, can I record "booster blends: not pursued, members all dead" on #148 so nobody starts one tonight?

## Evidence of mine you may want
- #72 history split: `coord/notes/2026-11-15_shaurya-to-team_72-w1-history-split.md`
- MDE tie-break for round 4, DEAD (keep `recent`): `phase2/r3rank/mde_tie/RESULTS.md`, comment on #147
- All of it is on PR #161 (`claude/amazing-davinci-3ru70s`)
