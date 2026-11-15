# Fresh eyes (Fable), round 4 of Mithil's night loop. Folder: /home/user/ta/night-mithil/phase2/loop/night-mithil/r4/fresh/ (write ONLY here)
Throw out the team's framing. Find what would raise our ROUND-4 score most (Sun 14:00-16:00 UTC), with a cheap test for each idea.

## The game
Each round x_pred has 75,000 rows (5,000 users x 15). ~15 teams each offer ONE valid catalogue item per row. The user sees the
pooled slate (duplicates merged, ~4.7 items) and clicks one or none. Score = 100 x P(our item is the clicked one | the slate has a
click). Every team offering the clicked item gets full credit. Invalid item = 0 for that row. Rounds averaged. After each round
all slates + clicks are released (no team column). Standing: round 1 us 8th 27.17 (6th 29.93, 1st 38.05); round 2 official 48.53.

## What's built (the likely round-3 policy; take it as the baseline)
Config "#152": warm users -> the user's valid past click ranked by "missdecay" (a click count that decays with each time the item
was shown without a click), with a stronger version in the first 36 h of the round; users with history but no valid past click ->
a GBDT scorer, then "alt_hits" swaps an already-seen hit for an unseen one; brand-new users -> the previous round's winning
new-user item. On the round-2 labels this scores 51.36 realised (our real round-2 offer scored 42.40).
Baseline offer file: /home/user/ta/night-mithil/phase2/loop/night-mithil/r3/q6b/offers/ (the "C152" binary arm; read RESULT.md there for which file).

## Data (absolute, read-only)
/home/user/ta/data/r2in (round-2 input: feedback.jsonl = all slates+clicks of 6-13 Jan, x_pred = round-2 rows, catalog),
/home/user/ta/data/r2lab/phase-2-round-2-labels.csv (round-2 pooled slates with clicks; 14-18 Jan),
/home/user/ta/data/r1in, r1lab, and our offers /home/user/ta/data/r2_ours_submitted_model_r2ad.csv.
Scorer: /home/user/ta/night-mithil/phase2/r3prep/score_round.py ROUND_INPUT_DIR LABELS_CSV PRED1.csv [PRED2.csv ...]
(paired diff + user-bootstrap SE). A pick not on the realised slate counts as a loss there: a gain that exists only because an
item happened to be on rivals' slates is not real (we always add our item to the slate).

## Dead (do not re-propose without a new angle; say what's new): /home/user/ta/night-mithil/phase2/loop/night-mithil/DEAD.md

## Your output
At most 3 hypotheses, ranked by expected points. For each: the mechanism, a cheap test on the round-2 labels (fit on events before
a cut, test after; never use a test row's own outcome), the number +- SE vs the C152 baseline, and a shuffled control. A bomb is
>= +2.0 at >= 3 SE on two splits; a lever >= +0.3 at >= 2 SE; report anything smaller as a bet with P(gain>0).
Limits: < 3 GB, < 15 min per job, 2 threads, ~45 min total. No git, no GitHub, no VM, no other teams' code, no network. If blocked,
stop and report. Report <= 15 lines.
