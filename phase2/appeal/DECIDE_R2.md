# Round-2 settings decision from round-1 labels (pre-registered 14 Nov 12:50 UTC, before the labels exist)
> Clock note: the UTC times written in this file were estimates that ran 10-30 min ahead of the real clock. The git commit times are authoritative; each section was committed before the result it describes was run.

Inputs: round-1 labels (long: event_id,user_id,timestamp,itemID,clicked = the pooled slates of all teams and the
simulated users' picks), round-1 input, and our offers on round-1 x_pred under each setting, from the same round-1
model: A (alpha 0, repeat 0 = what we submitted), B (alpha 1), C (repeat 1), D (alpha 1 + repeat 1).
Run: `python phase2/appeal/decide_r2.py INPUT_DIR LABELS.csv predsA.json predsB.json predsC.json predsD.json`.

Estimates (events = clicked label events; bootstrap over events, 1,000 draws):
- item share s(i) = clicks of i / clicked events with i on the slate (pooled over teams, round-1 environment).
- policy value V(P) = mean over rows of s(offered item), rows whose offered item never appeared on a clicked slate
  get the realised mean share of A's items instead (neutral fill); coverage reported.
- repeat check R = realised share given click of "the user's past click" items when on a slate vs all other items.

Rules:
- alpha: ship alpha 1 iff V(B) - V(A) > 2 SE and coverage(B) >= 0.5. Else alpha 0.
- repeat: **handed to #90 (Adarsh, claimed first)**; the R line is reported for him only. Original rule, not used: ship repeat 1 iff R(past click) - R(other) > 2 SE AND V(C) - V(A) > 2 SE (or the D vs B version if alpha
  1 is chosen). Else repeat 0.
- Both pass -> D only if V(D) is the highest. No result in time (labels after 15:40) -> ship A (no change).

## Lane A training regime on 8 days (added 13:15 UTC, before the labels exist)
Round 2's history will span ~8 days, so lane A leaves the "short" regime (user-fold state, used in round 1) for the
"standard" one (train_days 3, state from the earlier days), never run on real data. Check at 15:30:
`labels_to_jsonl.py labels.csv r1lab.jsonl`, concatenate with round-1 feedback.jsonl, then
`eval_regime.py all.jsonl 0,1` (fit on all but the last day, held-out last-day clicked slates, within-slate AUC).
Rule: if standard - short < -2 SE, force the short regime for round 2 (needs a reviewed setting, not yet built);
otherwise keep the default. Also report both against round 1's within-slate AUC (0.653 seed bag).

## Amendment for #112 / #113 (Nihal / nihal, 14 Nov ~14:35 UTC, committed before the round-1 labels exist)
**Why:** on pooled slates, duplicates merge, so a "consensus" item (offered by many teams) sits on smaller slates and
gets a higher share even when the user picks at random. Luka's discovery run 3 showed the rule above firing on a null
(synthetic pooled labels, click moved to a random slate item: V(B)-V(A) +0.0022 +- 0.0005, z 4.2 -> "ship alpha 1").
Part of that gain is real under full credit (herding: a smaller slate really is won more often), but it depends on
rival behaviour, which can shift between rounds. The rule below ships only on appeal beyond that.

- **Null:** uniform pick within each clicked slate. Item i's null share = (sum over its clicked slates of 1/|slate|) /
  (its clicked slates), |slate| = distinct items. This is the exact expectation of make_null_labels.py, computed
  on the same bootstrap draws as the real share, so the difference is paired.
- **Alpha rule (replaces the one above):** ship alpha 1 iff **V(B)-V(A) > 2 SE AND (V(B)-V(A)) - (V_null(B)-V_null(A))
  > 2 SE AND coverage(B) >= 0.5**. Else alpha 0. decide_r2.py prints the null diff, the adjusted diff and the GO line.
- Reported only: the null diff on its own (the herding part).
- Tested: `python phase2/appeal/test_decide_r2.py` 6/6 (null case: raw diff > +0.2 but NO GO; real appeal: GO).

**#113 how to run:** decide_r2.py now reads `rowid,itemID` CSV (dump_preds.py / run_k.py output) as well as JSON, and
needs only A and B (C/D went to #90). The round-1 zip (venue-v2.1) has no `appeal_alpha`, so `SOLUTION_APPEAL_ALPHA=1`
on it does nothing; run_k.py now refuses. For B on round 1, use a patched folder: copy main's
`venue/solution/solution.py` over the unzipped model_r1 folder's, and add `item_ctr.json` from
`python venue/solution/prepare.py ROUND1_INPUT prep/market prep/extras` (its item_ids.json matches the zip's,
7,843 = 7,843; Luka's dry run: at defaults it reproduces model_r1 pick-for-pick, 75,000/75,000; at alpha 1 the log
prints "appeal: item CTR prior for 7843 items, alpha 1.0").
```bash
python phase2/kmodel/run_k.py /tmp/sub_r1 $D /tmp/A --k 50                     # A: as submitted
python phase2/kmodel/run_k.py /tmp/sub_r1_patched $D /tmp/B --k 50 --alpha 1.0 # B: alpha 1
python phase2/appeal/decide_r2.py $D $L /tmp/A/preds_k50.csv /tmp/B/preds_k50.csv
```
