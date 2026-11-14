# #95 L1 stage 2: what to run when the round-1 labels land (~15:30 UTC)

PREREG.md must be committed before step 3. One run per pre-registration; don't tune after the result.
Runtime at venue scale (synthetic, 75k pooled events, slate median 14): convert ~20 s, gate ~30 s, < 1 GB RAM.

```bash
cd <repo tree with phase2/pooled_choice>          # Git Bash; python 3.13 with lightgbm, pandas, numpy
R1=data/round-1/phase-2-round-1-input              # round-1 INPUT (6-8 Jan feedback = stats history; x_pred)
OUT=<scratch dir>; mkdir -p $OUT
S=phase2/pooled_choice
```

## 1. History (stats only): today's 3-item round-1 input feedback. Already checked: exit 0, 99,998 events.
```bash
python -B $S/make_pooled.py $R1/feedback.jsonl $OUT/r1_hist.jsonl
```

## 2. Pooled events (the labels). Use whichever form they come in; anything else stops with `!!` and exit 2.
Our offers (optional but wanted: they give the LANEA comparator): `$OUT/r1_ours.csv` = rowid,itemID from
`python nihal/dump_preds.py <unzipped round-1 submission> $R1 $OUT/r1_ours.csv` (origin/nihal/pooled-diag).
```bash
# (a) a labels file: events JSONL (displayed_items, clicked_item) or long CSV (event_id,user_id,timestamp,itemID,clicked)
python -B $S/make_pooled.py <LABELS file> $OUT/r1_pooled.jsonl --ours $OUT/r1_ours.csv --xpred $R1/x_pred.csv
# (b) the round-2 INPUT directory, if its feedback.jsonl carries the round-1 pooled events: cut to round 1's window
python -B $S/make_pooled.py <ROUND2_INPUT_DIR> $OUT/r1_pooled.jsonl --window-from $R1 --ours $OUT/r1_ours.csv --xpred $R1/x_pred.csv
```
Drop `--ours/--xpred` if no preds file exists (LANEA becomes n/a and a pass reads "vs dctr only").
Check the printed summary: slate size well above 3 (pooled), pick share, duplicate share, and "our item on the slate"
>= 90 % of matched events (the converter fails below that).

## 3. The gate (one run)
```bash
python -B $S/eval_choice2.py --pooled $OUT/r1_pooled.jsonl --history $OUT/r1_hist.jsonl \
    --json $OUT/r1_gate.json 2>&1 | tee $S/RESULT_r1.txt
```

## Decision rule (PREREG.md; the script prints `=> PASS` / `=> FAIL` and each condition)
PASS iff (1) BLEND - DCTR >= +0.005 and >= 2 SE_total on the held-out days, (2) > 0 with P(better) >= 0.85 in
both the select and the confirm user halves (toolkit/valid.halves), (3) BLEND - LANEA >= +0.005 and >= 2 SE_total
when LANEA exists, (4) CONTROL - DCTR <= 2 SE_total. Chosen rate = the pick is the item the user chose, on clicked
held-out pooled events; within-slate AUC is secondary and never overrides it.
- PASS: post on #95; ship as a re-ranker of lane A's top-K behind `POOLED_CHOICE` (default off), after the paired
  check, check_local and review; fit with `python -B $S/train_choice.py --pooled ... --history ... --out <dir>`.
- FAIL: post the numbers on #95; no venue change.

## Known limits
- Power: one round (~7.5k clicked held-out events) gives SE ~0.004, so a true gain under ~+0.008 will FAIL.
- No-click events are excluded (offline we can't see how an offer changes the no-click odds).
- Window: the time split needs >= 2 pooled UTC days (round 1's window is 5 days: train 3, test 2).
- If the labels keep one row per TEAM entry, duplicates are kept as `mult` (current-slate multiplicity is never a
  feature: rivals' current offers are unknown when we serve).
