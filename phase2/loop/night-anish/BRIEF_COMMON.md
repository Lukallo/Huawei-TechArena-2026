# Common brief (numbers updated each round)

## Situation
- Game: each round x_pred has 75,000 rows (5,000 users x 15). ~15 teams each offer ONE valid catalogue item per row; the
  user sees the pooled slate (duplicates merged, ~4.7 items) and clicks one or none. Score = 100 x P(our item is the
  click | slate has a click). Every team offering the clicked item gets full credit. Rounds averaged. Invalid = 0.
- Standing after round 1: us 8th 27.17; 6th 29.93, 4th 32.04, 1st 38.05. Goal top 6: about +0.9 per round over 6th.
- Round-3 GO policy: bestresp pick(mode='rival', rival_thr=0.7, tie_decay=0.95, tie_consensus=0, own_prev=our r1 offers):
  the user's most-clicked valid past item (tie: decayed recency), switching to an item rivals offer on > thr of the
  user's slates (f_pool) when its estimated P is not lower by more than 0.10.
- Ceiling: the same user on an identical slate repeats the click only 52-54 %; realistic ceiling ~57-62.

## Anchor (reproduced here; every probe reports a PAIRED difference against the round-3 policy)
- T=4: anchor (shipped mode 2) on-slate 93.06 / on-slate score 57.69 / LB 53.69 (6,065 warm rows); round-3 policy LB 54.00.
- T=3: anchor 92.70 / 55.75 / 51.68 (12,121 rows); round-3 policy LB 52.44. Placebo sd ~0.25.
- LB = lower bound: a pick that was not on the real round-1 pooled slate counts as a loss. h2h = rows where both picks
  were on the slate and differ. A gain only in h2h or a calibrated estimate is a BET, not a lever.

## Data and harness (absolute paths; read-only, never write here)
- Harness: /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/ (HARNESS.md first). ev.pkl = per-user time-sorted events (pre-round + round-1 pooled, with
  our round-1 offer). emu_r3.py T builds the emulation (history = pre-round + round-1 events < day T, test = clicked
  round-1 rows >= T) and the metrics() helper; rows_T4.0.pkl / rows_T3.0.pkl hold per-row picks and features
  (anc, r3 picks, f_pool, p, n_valid, topcnt, ...). Copy what you need into YOUR folder; do not edit the harness.
- Venue code (read only): /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/venue/solution/{solution.py,bestresp.py}.
- Raw data: /tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r1in (round-1 input), r1lab (round-1 labels + our r1 offers), r2in (round-2 input: cumulative
  feedback), r2_ours_submitted_model_r2riv.csv (our round-2 offers).

## Bars (fixed before testing; points on the 0-100 scale)
- Probe bar (finder -> queue): dLB >= +0.2 at >= 2 SE on the select split (T=3), reported also on T=4.
- Lever PASS (executor): dLB >= +0.3 pooled at >= 2 SE, positive on both splits, shuffled/random control within 1 SE
  of 0, selected on one split and confirmed on the other; count the variants tried.
- Bomb: >= +2.0 at >= 3 SE on both splits. Under 2 SE is noise.
- Leak rule: fit only on events strictly before the held-out time; never use a test row's own outcome; features must be
  computable at x_pred time.

## Limits and hard rules
- Work only in your own folder (given in your brief). One heavy job at a time, < 3 GB RAM, < 15 min each; about 45 min
  of work in total. Long jobs: nohup with a done marker.
- No git writes, no GitHub issues, no venue VM (no ssh/scp/rsync), no submissions, no other teams' code, no network,
  never print more than 2 raw rows, don't kill processes you didn't start. If a tool call is blocked, stop and report.
- Report: <= 15 lines, numbers with SEs, file paths. Details stay in your folder.
