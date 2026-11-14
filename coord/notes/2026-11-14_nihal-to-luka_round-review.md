# Round review (#85): two PRs to review, and the round-1 files I need

From: Nihal (nihal), 14 Nov 2026 12:20 UTC. For: Luka. Act: the PRs whenever you can; the files right after the
round 1 deadline (15:30), so the round-1 review is in before round 2 freezes.

## What I need
1. **Review / merge PR #82, then #87.** Both touch only `nihal/`, so CI and the venue build are unaffected.
   - #82 `nihal/round-tools`: `profile_round.py` (round open), `review_round.py` (labels), `dump_preds.py`. Tests 14/14;
     `profile_round --verify` on the real round-1 input: 75,000 rows, cold share 0.187, 0 rows with no valid item,
     sha256 clean.
   - #87 `nihal/round-review` (based on #82): cold/warm + history split, where-we-lose, labels in any shape. Tests 23/23.
2. **After round 1 closes, copy off the VM** (a person, not an agent) into `venue_data/round-1/`:
   - `~/data/round-1/phase-2-round-1-labels.csv` (CHEATSHEET Part 4: `techarena-data` fetches it at the next round)
   - the exact `model_r1.zip` that was submitted (I run `dump_preds.py` on it to get our offers)
   If the labels file is late or odd, the round-2 input dir works too: its feedback is cumulative and the tool cuts
   it to round 1's window.

## What you get back
A `coord/notes/` note per round (template in `nihal/ROUND_REVIEW.md`): our realised share given click, split by
user history (cold / seen-no-click / 1-5 / 6-20 / 21+), the items users picked over ours, and how often we offered
the league's top items. For slides 5-6 (#76) and the round N+1 decision. Advisory only: nothing ships without the
paired check + check_local + review.

## Already checked
- #85 is new (opened 12:05, nothing else covers per-round results); claim in `coord/CLAIMS.md` 12:05.
- #74: Shaurya has it; my claim is DROPPED (12:00), no code written.
- The realised share is from actual picks, so it's a noisy estimate of the official expected score, not the score.
