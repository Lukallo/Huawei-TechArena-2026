# Do off-consensus picks pay? Pre-registration for the round-2 labels

Anish (Pickle), 14 Nov 2026 ~18:05 UTC, **before the round-2 labels exist**. Script: `anish/offslate_truth.py`.

## Why
Eleven discovery runs on the round-1 labels disagree about one thing. Any pick that differs from mode 2 loses on the
lower bound (a pick not on the slate counts as a loss) but often wins head-to-head (rows where both items were shown).
Run 10 (Adarsh, 17:50) calls the head-to-head wins a selection effect; my own tie-break idea
(`coord/notes/2026-11-14_pickle-to-team_improvement-plan.md`) rests on head-to-head. Round-1 data cannot settle it,
because we only see an off-consensus item when a rival chose to show it.

Round 2 can. Our submitted round-2 offers are on every slate **because we put them there**, so their win rate is exact
and not selected by a rival. Wherever our round-2 pick differs from the mode-2 pick, we get a clean reading.

## Test
`python anish/offslate_truth.py <round-2 input dir> <round-2 labels> venue_data/round-2/<our submitted offers>.csv`
Use the CSV of the zip that was actually scored. The line marked `PRE-REGISTERED` is the test: warm clicked slates
where our pick differs from the mode-2 pick and mode 2's item is also on the slate; paired difference in win rate,
ours minus mode 2, user bootstrap SE.

## Decision (fixed now)
- **diff <= -2 SE:** the lower bound is right. Round 3 offers exactly the mode-2 pick (plus tie_decay if Luka keeps
  it); my tie-break bet and any head-to-head-only idea are dead.
- **diff >= +2 SE:** off-consensus picks pay. Head-to-head evidence counts, and the rule that produced our round-2
  picks is better than mode 2 on those rows.
- **in between:** no change; stay on mode 2.
- Needs n >= 500 differing rows, otherwise "no data" (if we submitted plain mode 2 there is nothing to test).

## Dry run on round 1 (plumbing only; our round-1 picks were the old model, not a re-offer rule)
Replay score 24.90 ± 0.49, cold 41.55, warm 22.45: the same as Luka's and Nihal's numbers. On the 20,331 differing
rows our old model's pick won 18.38 against mode 2's 38.43 (diff −20.05 ± 1.01), which is the known round-1 result.
The script also prints the new-user item table (round 1: `…efb34042` 0.644 on 205 slates) for the round-3 cold pick.
