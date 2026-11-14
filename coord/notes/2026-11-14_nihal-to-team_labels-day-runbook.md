# Labels day (round 1): Nihal's runs, in order

From: Nihal (nihal), 14 Nov 2026 ~14:55 UTC. For: Luka (step 0), marsellus (step 4 shares r1_ours), Adarsh (handover).
Act: at ~15:30 when the round-1 labels exist. Covers r1_ours, #85, #94, #95 stage 2 and the #100 check
(handover: `2026-11-14_adarsh-to-nihal_take-these.md`). Laptop only; agents never touch the VM.

## 0. Needs a person (Luka): copy off the VM into the repo tree
- `~/data/round-1/phase-2-round-1-labels.csv` -> `venue_data/round-1/phase-2-round-1-labels.csv` (commit it, AGENTS §7)
- the **exact submitted** zip -> anywhere on the laptop (`*.zip` stays out of git). Round 1 shipped **`model_r1sf.zip`**
  (build `luka/r1-final` 4101a6f8 = verified base + #120 `VENUE_SHORT_FIXED` on, CLAIMS 14:45), not `model_r1.zip`

## Dry run done (14:50, stand-in data, nothing recorded as a result)
- #95 stage 2: `test_pooled_choice.py` 6/6; step 1 history on the real round-1 input: 99,998 events; steps 2-3 on stand-in
  pooled labels over the real x_pred (75,000 events, 14-item slates, dummy offers): convert 8 s, gate 26 s, matched
  our item on 100% of slates. Stand-in output is in my scratch only, not `phase2/pooled_choice/RESULT_r1.txt`.
- Laptop note: pandas 3 here prints a `convert_dates` deprecation warning on stderr; run with `PYTHONWARNINGS=ignore`
  (one converter test checks that stderr *starts* with `!!`).
- Not dry-run: `dump_preds.py` on the real zip (no zip yet). If the zip's solution.py won't run on Windows, fall back to
  marsellus's pick-identical local rebuild offers (his note `2026-11-14_marsellus-to-nihal_dctr-reply.md`) and say so.

## 1. r1_ours.csv (needed by 2, 3, 4)
```bash
export PYTHONWARNINGS=ignore; P=python; R1=data/round-1/phase-2-round-1-input; L=venue_data/round-1/phase-2-round-1-labels.csv
unzip -o model_r1sf.zip -d ../work/sub_r1                                        # the zip we submitted (#120 on)
$P nihal/dump_preds.py ../work/sub_r1 $R1 venue_data/round-1/r1_ours.csv        # rowid,itemID; prints rows + wall s
```
Check: 75,000 rows. Commit `venue_data/round-1/r1_ours.csv` to main (it's a round file derived from our own zip).

## 2. #85 round review
```bash
$P nihal/review_round.py $R1 $L --ours venue_data/round-1/r1_ours.csv --json ../work/review_r1.json
```
Sanity: `ours_matched_to_events` ~75,000, `ours_on_slate_share` ~1.0. Then the note per `nihal/ROUND_REVIEW.md`.

## 3. #94 k_model (rule from #112, PREREG amended before labels)
```bash
$P phase2/kmodel/run_k.py ../work/sub_r1 $R1 ../work/k_r1 --k 10,20,50
$P phase2/kmodel/decide_k.py $R1 $L k10=../work/k_r1/preds_k10.csv k20=../work/k_r1/preds_k20.csv k50=../work/k_r1/preds_k50.csv --json ../work/k_r1/decide.json
$P phase2/kmodel/decide_k.py $R1 $L k10=../work/k_r1/preds_k10.csv k20=../work/k_r1/preds_k20.csv k50=../work/k_r1/preds_k50.csv --null   # control: must not fire
```
`preds_k50.csv` should equal `r1_ours.csv` (k_model 50 is what shipped); check before trusting the run. #120 is a
build-time switch (the trained trees are in the zip), so replays of `model_r1sf.zip` keep it with no env var.

## 4. #95 L1 stage 2 (Adarsh's gate, exactly per `phase2/pooled_choice/RUN_AT_LABELS.md`, one run)
```bash
S=phase2/pooled_choice; O=../work/labels_day
$P -B $S/make_pooled.py $R1/feedback.jsonl $O/r1_hist.jsonl
$P -B $S/make_pooled.py $L $O/r1_pooled.jsonl --ours venue_data/round-1/r1_ours.csv --xpred $R1/x_pred.csv
$P -B $S/eval_choice2.py --pooled $O/r1_pooled.jsonl --history $O/r1_hist.jsonl --json $O/r1_gate.json 2>&1 | tee $S/RESULT_r1.txt
```
Post `=> PASS/FAIL` + numbers on #95; closing line `Nihal (for Adarsh) | #95 L1 stage 2 gate | adarsh/pooled-choice | ...`.

## 5. #100 (only if marsellus's `decide_r2.py` is clearly positive for alpha)
Re-run `phase2/concentration/cap/eval_cap.py` (branch `adarsh/concentration`) with 9 Jan as a 4th split. Otherwise
close #100 as DEAD with a link to the decide_r2 output.
