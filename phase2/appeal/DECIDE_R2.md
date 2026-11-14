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

## AMENDMENT 14:30 UTC, before the labels exist (#112, #113)
**#112:** on pooled slates, items many teams offer sit on smaller merged slates, so the raw share s(i) favours consensus
items even when users pick at random (synthetic null in #112: raw alpha-1 gain z 4.2). decide_r2.py now reports both
- raw  V: s(i) = clicks / clicked slates holding i (what the official score sees: appeal + herding), and
- adj  V*: s*(i) = clicks / sum of 1/|slate| over those slates (appeal only; 1.0 = a random pick),
and `--null` re-runs everything with each click moved to a random item of its slate.
**Rules now (replace the V rules above):** a switch ships only if **adj diff > 2 SE** (it is a better item, not just a
herd item) **and raw diff > 0** (the official score doesn't go down), with the `--null` run showing |adj z| < 2. Same for
the cold_k comparison (top-20 vs our item, new users) and #90's past-click line: decide on adj, report raw.
Self-test on synthetic random-pick labels: null adj alpha-1 diff +0.0005 +- 0.0089 (z 0.1); raw -0.0053 (z -2.8).
**#113:** preds are read as rowid,itemID CSV (dump_preds.py / run_k.py) or JSON. Arguments are now `A=... B=...`.
A = round-1 offers (pick-identical rebuild of venue-v2.1, or dump_preds on the submitted zip). B = alpha 1 from the
same round-1 model: unzip the round-1 zip, copy main's `venue/solution/solution.py` and an `item_ctr.json` from
`prepare.py ROUND1_INPUT m e` into it, then `SOLUTION_APPEAL_ALPHA=1.0 python nihal/dump_preds.py DIR ROUND1_INPUT B.csv`
(the log must say `appeal: item CTR prior ... alpha 1.0`). Repeat settings C/D are gone (#90).
Run: `python phase2/appeal/decide_r2.py ROUND1_INPUT LABELS.csv A=A.csv B=B.csv --null`
