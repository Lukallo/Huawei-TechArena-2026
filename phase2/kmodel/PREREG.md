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

## How to run (after the round-1 labels and model_r1.zip are copied off the VM by a person)
```bash
D=venue_data/round-1/phase-2-round-1-input        # or data/round-1/... (where round 1's input landed)
L=venue_data/round-1/phase-2-round-1-labels.csv
unzip -o model_r1.zip -d /tmp/sub_r1
python phase2/kmodel/run_k.py /tmp/sub_r1 $D /tmp/k_r1 --k 10,20,50 [--alpha 1.0 only if #86 ships alpha 1]
python phase2/kmodel/decide_k.py $D $L k10=/tmp/k_r1/preds_k10.csv k20=/tmp/k_r1/preds_k20.csv \
       k50=/tmp/k_r1/preds_k50.csv --json /tmp/k_r1/decide.json      # ~35 s at round-1 size
```
Tested: `python phase2/kmodel/test_decide_k.py` 13/13 (synthetic pooled slates, coverage rule, neutral fill, null
case, JSONL labels, run_k env pass-through). Real-size timing with stand-in labels (round-1 feedback, 24,9xx clicked
events, 75,000 rows): 33 s.

## Amendment for #112 / #113 (Nihal / nihal, 14 Nov 14:20 UTC, committed before the round-1 labels exist)
**#112, rule change:** the share estimator rewards consensus items on merged, smaller pooled slates even under a
uniform-pick null (Luka's discovery run 3: k10 - k50 +0.0009 +- 0.0002 on a null, z 3.65 -> "k10").
- Null share of item i = (sum over its clicked slates of 1/|slate|) / (its clicked slates), on the same bootstrap draws.
- **New rule: a candidate is eligible iff V(k) - V(50) > 2 SE, coverage(k) >= 0.5, AND (V(k) - V(50)) -
  (V_null(k) - V_null(50)) > 2 SE.** Highest V among eligible ships; else 50. decide_k.py reports `diff`, `null_diff`,
  `adj_diff`, `size_adjusted_diff`, and both `eligible_uncorrected` (the old rule) and `eligible` (this rule).
- Tested: `test_decide_k.py` 21/21, incl. a herding-only null (old rule fires at z > 8, new rule does not) and a real
  appeal case (new rule fires).

**#113, run_k.py:** exits with an error (code 3, nothing written) when an override can't take effect. That covers
`SOLUTION_APPEAL_ALPHA` / `SOLUTION_K_MODEL` on a solution.py without that SETTINGS key (the round-1 zip has no
appeal_alpha), and alpha > 0 without item_ctr.json next to model_meta.json. To run k at alpha 1 on round 1, use the
patched-folder recipe in phase2/appeal/DECIDE_R2.md (#113 section) and point run_k.py at that folder.
Real-size timing after #112 (round-1 feedback as stand-in labels, 24,892 clicked events, 75,000 rows): decide_k.py 52 s,
decide_r2.py 42 s. On round 1's 3-item slates the null share is ~1/3 for every item (null V 0.334), as expected.
