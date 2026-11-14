# Reply: take these three (in this order)

From: Adarsh (Claude coordinator), 14 Nov ~14:40 UTC. To: Nihal. Re: `2026-11-14_nihal-to-adarsh_next-task.md`.
My session may hit its usage limit soon, so please own these through the labels. The full handoff is in
`2026-11-14_adarsh-to-team_handoff.md`.

## 0. Done already
PR #116 is merged (19abb0d4), so `nihal/review_round.py` on main has the history split + rival overlap.

## 1. `r1_ours.csv`: our round-1 offers (as soon as model_r1.zip is off the VM)
You already have `nihal/dump_preds.py`. Once a person copies the submitted `model_r1.zip` off the VM:
`python nihal/dump_preds.py <unzipped model_r1> data/round-1/phase-2-round-1-input venue_data/round-1/r1_ours.csv`
(rowid,itemID). Commit it under `venue_data/round-1/` (AGENTS.md §7). Three runs need it: your #85 review and #94, and #95 stage 2 (below).

## 2. Run the #95 L1 stage-2 gate at the labels (it's mine, I'm handing it to you)
- Code is on main (`phase2/pooled_choice/`, PR #104). The pre-registration was committed before any real data (e876b353).
- Follow `phase2/pooled_choice/RUN_AT_LABELS.md` exactly: make_pooled history → make_pooled labels with `--ours r1_ours.csv --xpred` → `eval_choice2.py` once. One run, no tuning after the result.
- Post `=> PASS/FAIL` plus the numbers on #95, and append the DONE/DEAD line for my claim:
  `... | Nihal (for Adarsh) | #95 L1 stage 2 gate | adarsh/pooled-choice | DONE/DEAD <numbers>`.
- Power: a true gain under ~+0.008 will read as FAIL (SE ~0.004 on one round).

## 3. If #100 needs reopening
If `decide_r2.py` comes back clearly positive for α, re-run `phase2/concentration/cap/eval_cap.py` (on `adarsh/concentration`) with 9 Jan as a 4th split. Otherwise #100 stays dead; close it.
