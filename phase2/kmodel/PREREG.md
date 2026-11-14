# #94 k_model 10 / 20 vs 50 on round-1 labels (Nihal / nihal, written 14 Nov 2026 12:55 UTC, before the labels exist)

Why: Luka's helper found that the more lane A candidates the solver considers, the lower the realised quality of the
item it picks (next-day CTR of the pick 0.106 at k_model 10, 0.1005 at 20, 0.081 at the shipped 50, on a replay of
round-1 feedback). That metric ignores personalisation and rivals. The round-1 labels (every team's offer pooled
into one slate, plus the simulated users' picks) measure it in the real game.

## Inputs
- round-1 input dir (x_pred.csv), round-1 labels (long CSV `event_id,user_id,timestamp,itemID,clicked`, or JSONL
  with `displayed_items` / `clicked_item`).
- Our offers on round-1 x_pred under each k_model, all from the **same submitted model_r1.zip**, made by
  `run_k.py`: one fresh process per setting with `SOLUTION_K_MODEL=k` (solution.py applies `SOLUTION_*` after
  config.json). Nothing is rebuilt. Every other setting is as shipped, except `SOLUTION_APPEAL_ALPHA` if #86 picks
  alpha 1 for round 2: then all three are run at that alpha, so k is decided on top of the alpha decision.

## Estimator (the same as phase2/appeal/decide_r2.py, marsellus, so the two decisions read the same way)
- Clicked label events only. Item share s(i) = clicks of i / clicked events with i on the slate (an item counted
  once per slate).
- Policy value V(k) = mean over x_pred rows of s(offered item). Rows whose item never appeared on a clicked slate get
  the k=50 policy's mean share over its covered rows (neutral fill), per bootstrap draw. Coverage reported.
- Bootstrap over clicked events, 1,000 draws, seed 0. Differences are paired (same draws).

## Rule (one decision)
- Candidates k = 10 and k = 20 against k = 50. A candidate is eligible iff **V(k) - V(50) > 2 SE and
  coverage(k) >= 0.5**.
- Ship the eligible candidate with the higher V; if neither is eligible, keep 50.
- No labels in time for the round-2 freeze -> keep 50 (no change).
- Reported only, doesn't decide: distinct offered items and top-item / top-5 share per k (the collapse #86 and #94
  flag), predict wall time per k, V split by cold vs warm rows.

## What happens with the result
- A change is one value, `"k_model"` in SETTINGS (venue/solution/solution.py), or `SOLUTION_K_MODEL` in the build's
  config. It still needs test_solution, build_zip + check_local CHECK PASS and a review (#66 rules), and it should be
  re-checked on the round-2 labels.
