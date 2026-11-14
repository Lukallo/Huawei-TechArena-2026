# #70 Rocchio skip-aware taste: pre-registration (marsellus, 14 Nov 2026 ~12:25 UTC, before any result)

## Stage 1 screen (this file). Stage 2 (wiring into lane A) only if stage 1 passes.
Lane A's ranker sees clicks only: `vo.fit_model` builds click-only histories and `solution.py history()` serves
click-only histories, so skips never reach it. Stage 1 asks whether skips carry taste on the real data at all.

- Data: round-1 feedback. Fit 6-7 Jan, evaluate held-out 8 Jan clicked slates (time split as #72/#73).
- Item vectors: lane A's own `offer.item_vectors` (dim 12, row/col pow 0.5) on fit-window clicks.
- Users: held-out clicked slates of users with >= 1 fit-window click (warm). Cold-with-skips users reported apart.
- Skips: items displayed to the user in fit-window slates and not clicked (all slates, clicked or not).
- Tastes: q0 = unit(sum of clicked vectors) (lane A's aff_mean taste).
  qR = unit(mean clicked - beta * shrunk mean skipped), shrunk mean = sum / (n_skips + 5), **beta = 0.8** (Phase 1 v5).
  Control C: qR with skip sets shuffled across users (same counts, someone else's skips).
- Metric: within-slate AUC of q . v_item on held-out clicked slates (clicked item vs the other displayed items),
  ties 0.5, items without a vector score 0. Paired difference qR - q0, bootstrap over users (1,000 draws).
- **Pass:** (qR - q0) > 2 SE AND (qR - C) > 2 SE. beta 0.4 and 1.2 reported, not used to decide.
- Fail -> #70 DEAD for round 2. Pass -> stage 2: aff_roc feature + rocchio kNN candidates behind a switch in
  offer.py, skips carried in fit_model / solution histories, paired lane A gate, check_local, independent review.

## Stage 1 result (run 14 Nov ~12:35 UTC, `python phase2/rocchio/screen.py`, output RESULT_stage1.txt)
Warm users (2,927 users, 4,889 held-out clicked slates), within-slate AUC of taste . item vector:
| taste | AUC | vs q0 (paired, user bootstrap) | vs shuffled-skip control C |
|---|---|---|---|
| q0 clicks only (lane A) | 0.5514 | - | |
| qR beta 0.4 | 0.5486 | -0.0028 +- 0.0023 | +0.0075 +- 0.0030 |
| **qR beta 0.8 (decision)** | 0.5410 | **-0.0105 +- 0.0036 (z -2.9)** | -0.0002 +- 0.0024 |
| qR beta 1.2 | 0.5286 | -0.0228 +- 0.0054 | -0.0125 +- 0.0041 |
| C (someone else's skips, 0.8) | 0.5412 | | |

**Verdict: FAIL, #70 DEAD for round 2.** Skip-aware taste is significantly worse than click-only taste, and the user's
own skips are no better than a random user's skips (qR0.8 = C). On this data the displayed-but-not-clicked items
carry no taste signal (consistent with slates not being targeted at the user's taste).
Side fact: click-only taste is weak here (within-slate AUC 0.551; items without a vector tie at 0.5), well below the
item-level smoothed CTR's 0.670 in #73. Item appeal, not user taste, carries most of the within-slate signal on round 1.
