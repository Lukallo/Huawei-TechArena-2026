# Round review (#85): how to run it, and the note template

After round N's labels are released, a person copies them off the VM (agents never touch the VM) into
`venue_data/round-N/` together with the `model_rN.zip` that was actually submitted (round 1's input landed in
`data/round-1/` instead; point `D` wherever it is). Then, on a laptop:

```bash
N=1
D=venue_data/round-$N/phase-2-round-$N-input          # the round's own input (defines user history)
L=venue_data/round-$N/phase-2-round-$N-labels.csv     # or .jsonl, or the next round's input directory

# 1. what our submission yielded on this round's x_pred (scoring venv; ~240 s budget, prints wall time)
mkdir -p /tmp/sub_r$N && unzip -o model_r$N.zip -d /tmp/sub_r$N
python nihal/dump_preds.py /tmp/sub_r$N $D preds_r$N.csv

# 2. the review (pandas only, ~2 s)
python nihal/review_round.py $D $L --ours preds_r$N.csv --json review_r$N.json
```

If the labels file is missing or in an unexpected shape, the next round's input works too: its feedback is
cumulative, and `review_round.py` cuts it to round N's window from `$D/round_config.json`:
`python nihal/review_round.py $D venue_data/round-$((N+1))/phase-2-round-$((N+1))-input --ours preds_r$N.csv`.

A labels file is cut to `$D/round_config.json`'s window automatically (the round-1 file also held the 99,998 input
history events); the JSON's `labels_window_cut` says how many events were kept. `--no-window-cut` turns it off.

Sanity checks before trusting the numbers:
- `ours_matched_to_events` should be close to `ours_rows` (75,000). If it's far lower, the match key is wrong.
- `ours_on_slate_share` should be ~1.0: every team's offer is pooled into the slate. If not, our item was dropped
  (outside its valid window, or slate truncation), which is worth knowing in itself.
- Realised share is from actual picks: a noisy estimate. The official score is the simulator's expected probability.

---

## Note template: `coord/notes/YYYY-MM-DD_nihal-to-team_round-N-review.md`

```markdown
# Round N review: where we won and lost

From: Nihal (nihal), <date> <time> UTC. For: presenters (slides 5-6) and whoever decides round N+1. Act: before the
round N+1 freeze. Source: review_rN.json from nihal/review_round.py (#85) on <labels file>, preds from model_rN.zip <sha>.

## Headline
- Our realised share given click: **X.XXX** over N,NNN clicked events (on slate in XX.X% of rows).
- Pooled slates: median K items; click rate X.XXX; N,NNN distinct items shown.

## By user history
| History | x_pred rows | Clicked events | Realised share given click |
|---|---|---|---|
| cold (never seen) | | | |
| seen, no clicks | | | |
| 1-5 clicks | | | |
| 6-20 clicks | | | |
| 21+ clicks | | | |

## Where we lose
- Lost N,NNN clicked events where we were on the slate. By history: ...
- Top items picked over ours (times, and how many rows we offered them): ...
- League top-10 items and how often we offered each: ...

## Slates and rivals (#95 L4 / L2)
- Slate shape: entries per slate min/median/max, distinct items per slate, share of slates with cross-team
  duplicates, no-click share (`slates`). Round 1 baseline: 3 items (99.2 %), no duplicates, 75.1 % no click.
- Rival overlap: share of our rows where a rival offered the same item (`rivals.overlap_share`; null if the slates
  collapse duplicates), win rate with vs without overlap.
- What rivals offer most, and how often we offered those items (`rivals.rival_top`).
- Does this round's feedback hold the previous round's pooled events? `profile_round.py D --prev PREV_D` ->
  `prev_window_events` (decides whether #95 L1 can train on them directly or has to convert labels.csv).

## What it suggests (advisory only)
- One candidate change for round N+1, if any. It still needs the paired check on held-out feedback, check_local
  CHECK PASS and a review (#66 rules). A difference under 2 SE is noise.

## Limits
- Realised share from picks, not the simulator's expected probability. Small groups (21+) may be too noisy to call.
```
