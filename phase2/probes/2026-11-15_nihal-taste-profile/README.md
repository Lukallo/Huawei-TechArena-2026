# Taste profile by round + round-4 mode2 vs CONSC (Nihal, 15 Nov)

Analysis only, nothing here shipped. Deck note: `coord/notes/2026-11-15_nihal-to-anish_taste-profile-slide.md`.

Run on a laptop copy with this layout (paths are relative to the folder holding these dirs; each script sets
`ROOT = parents[2]`, so it was run from `work/taste/` or `work/r4/`, one level below that folder):
`User Clicks/phase-2-round-{1,2,3}-labels.csv` (organisers' released labels), `phase-2-round-{1..4}-input/`.
Python: polars + numpy (`.venv`).

| script | output | what |
|---|---|---|
| taste_profile.py | taste_profile.json | per round: clicks, cold/warm, concentration, repeats, drift |
| taste_extra.py | taste_extra.json | click rate by segment, repeat pick given a click, popularity of cold picks |
| tie_check.py | tie_check.txt | 'most-frequent past item wins' with ties removed (the raw 99 % was a tie artefact) |
| rules_eval.py | rules_eval.txt | warm rules on R2 and R3 labels (pre-window history) |
| inwindow_eval.py | inwindow_eval.txt | same rules inside the R3 window (history with repeats = R4 population) |
| blend_eval.py | blend_eval.txt | recency-decayed click counts |
| backtest.py | (stdout) | conditional logit over slates; no gain over mode2 |
| run_local.py + mode2_config.json | - | runs a solution.py folder end to end (r3 ship solution md5 d22c43f5 + this config = mode2) |
| verify.py | verify.txt | solution picks == polars mode2 on every row reached in time |
| compare_consc.py | compare_consc.txt | mode2 vs CONSC (439903fb) picks on R4 input + R3-window head-to-head |
| r4_mode2_build.py | - | unused VM build job for the mode2 zip (not run, not proposed) |
