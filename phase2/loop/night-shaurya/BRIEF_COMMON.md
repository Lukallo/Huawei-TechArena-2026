# BRIEF_COMMON: night loop "shaurya" (read all of it; it is everything you know)

## Situation (playbook §1, numbers updated 15 Nov ~01:45 UTC)
- **Game.** Each round, `x_pred` has 75,000 rows (5,000 users × 15). About 15 teams each offer ONE valid catalogue
  item per row. The user sees the pooled slate (duplicates merged, about 4.7 items) and clicks one item or none.
  - Score = 100 × P(our item is the clicked one | the slate has a click).
  - Every team that offered the clicked item gets full credit. Rounds are averaged.
- **Standing.** Round 1: us 8th, 27.17 (6th 29.93, 1st 38.05). Goal: top 6. Rounds 3 (Sun 10:00) and 4 (14:00) are
  left. Never risk a 0 round.
- **Round-3 config (the yardstick, read-only):** branch `luka/r3-build` (PR #151), `venue/solution/solution.py`
  `_r3_rules`:
  - mode 2 re-offer (reoffer_recent);
  - `warm_rule: "missdecay"`: among the user's past clicks valid at the row time, maximise
    `(c - 0.1*(s - c)) / (1 + 0.1*since)`, ties → most recent click. Here c = the user's clicks on the item, s = the
    user's events that displayed it, since = displays after the item's last click;
  - `new_user_item: "prev_round"`.
  - On the round-2 labels it scores **50.74 realised / 55.19 official-scale** (Luka's numbers). The round-2 offers
    we actually submitted (`model_r2riv`) scored 42.40 (r2ad 42.40).
- **Known.** About 82 % of rows are warm, and the winner is one of the user's past clicks most of the time. The same
  user on an identical slate repeats the same click only 52–54 % of the time; the realistic ceiling is about 57–62.
- **Our area (this loop): warm rows, recommender-literature angle.** Which past click to re-offer, using models
  that aren't built on mode 2's ordering. Other loops hold ties/staleness (Mithil), expired favourites (Anish), new
  users (Luka: done, no headroom), in-round state (Mithil, Luka) and safety (Adarsh, Luka, Mithil). Stay inside
  warm-row pick rules.

## Data (absolute paths, read-only; never commit data; never print more than 2 raw rows)
- `C:/ta/data/r1in/`: round-1 input (`feedback_long.parquet`, `catalog.parquet`, `x_pred.parquet`, …).
- `C:/ta/data/r2in/`: round-2 input. Its feedback is **cumulative**: pre-round + round-1 pooled events. Use it as
  the history, and never concatenate rounds.
- `C:/ta/data/labels/r1_labels.csv`, `r2_labels.csv`: the organisers' label files (event_id, user_id, timestamp,
  itemID, clicked); sha256 checked.
- `C:/ta/data/labels/r2_ours_submitted_model_r2riv.csv` (what we submitted in round 2; r2ad / r2m4 / r2alt are
  variants), and `r1_ours_submitted_model_r1sf.csv`.

## Harnesses (reuse them so numbers stay comparable; the round-3 code base is `C:/ta/night-shaurya`)
- The round-3 rule code: `C:/ta/night-shaurya/venue/solution/solution.py` (`_r3_rules`, `SETTINGS`).
- Emulation: `C:/ta/night-shaurya/phase2/r2disc/bestresp/{emu,score,est,calib}.py`. History = events before day T,
  test = clicked rows on or after T. It reports on-slate share, on-slate score, LB (an off-slate pick counts as a
  loss), head-to-head and a calibrated estimate. Anchor: "most-clicked valid past click, tie → most recent" =
  on-slate 93.06 %, LB 53.69 at T=4.
- Round-2 replay and scoring: `C:/ta/night-shaurya/phase2/r3prep/{score_round,review_r2,sweep}.py`. Luka's
  50.74 / 55.19 come from this family. Find the exact command (git log / notes on `luka/r3-build`) and reproduce
  it before trusting a number.

## Before proposing anything, read these (the literature work already done)
- `git show origin/luka/r3:phase2/r2disc/papers/IDEAS.md` (repeat-consumption literature, all rejected: Hawkes,
  TIFU-KNN decay, ACT-R, Anderson recency power law, pure recency. **Benson et al. boredom/satiation and item
  lifetime were NOT probed.**)
- `git show origin/luka/r3:phase2/r2disc/research2/IDEAS.md` (user-state Markov chain, hit rotation, …).
- `C:/ta/night-shaurya/phase2/loop/night-shaurya/DEAD.md` and every list it points to.

## Bars (playbook §8; points on the 0–100 scale; fixed before any test)
- Metric: the paired difference vs the round-3 config (missdecay) on two splits. **Primary:** the round-2 labels,
  selected on round-2 days 1–3 and confirmed on days 4–5. **Secondary:** the emulation at T=3 / T=4. Report the
  on-slate share, LB, head-to-head and the user-bootstrap SE (1,000).
- **Probe bar** (finder → queue): dLB ≥ +0.2 at ≥ 2 SE on the select split.
- **Lever PASS** (executor):
  - dLB ≥ +0.3 pooled at ≥ 2 SE, positive on both splits;
  - a shuffled or random control within 1 SE of 0;
  - selected on one split, confirmed on the other;
  - count the variants tried, and quote the discounted gain (22 tried → about 80 %).
- **Bomb:** ≥ +2.0 at ≥ 3 SE on both splits, replicated by a second executor.
- **Safety:** LB not negative. A gain only in head-to-head or a calibrated estimate is a **bet**: give EV, SE,
  P(gain > 0) and the worst case.
- Leak rule: fit only on events strictly before the held-out time; never use a test row's own outcome; every feature
  must be computable at `x_pred` time.

## Limits and hard rules
- Work only in your own folder (given in your brief). One heavy job at a time, < 3 GB, < 15 min. About 45 min of
  work in total. Run long jobs as `nohup`-style scripts that write a done marker.
- No git writes, no GitHub (no issues, PRs or comments), no venue VM (no ssh/scp/rsync), no submissions, no other
  teams' code or files.
- No network except public papers with generic queries.
- Don't kill processes you didn't start. If a tool call is blocked, **stop and report it**; don't route around it.
- Windows machine: Python is `python` (pandas, numpy, pyarrow, polars, lightgbm, scipy installed). Paths have no
  spaces.

## Report (to the orchestrator)
At most 15 lines: what you did, numbers with SEs, PASS/FAIL against the bar, and file paths. Details stay in your
folder.

## UPDATE after round 0 (02:05 UTC): read this; it overrides the harness/metric lines above
- **Use the validated scorer:** `import sys; sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst"); import score_warm as sw`.
  - `sw.score(pick)` with `pick(h, ts, valid) -> item or None`; None keeps missdecay's pick.
  - `h.stats`: per item, clicks, displays, displays since the last click, last-click time and event index.
  - `h.events`: the raw history.
  - Returns LB, on-slate, dLB ± SE and head-to-head ± SE for days 1–3 / 4–5 / pooled. It loads in about 10 s, then
    takes about 1 s per call.
  - `sw.total_realised(pick)` gives the whole-round score. It reproduces the round-3 config's **50.74 exactly** (warm
    44.79, new users 5.60, known users without a valid past click 0.36).
- **Decide warm rules on the round-2 labels.** The emulation ranks them BACKWARDS: missdecay is −4.2 vs most-clicked
  there but +4.88 ± 0.44 LB on round 2. Round-1 slates rarely hold picks the field doesn't share. Report the
  emulation, but don't decide on it.
- **Status-quo bias on round 2:** 74.4 % of missdecay's picks equal our submitted round-2 item, which is on every
  labelled slate. Always report the head-to-head on rows where both picks are on the slate.
- **Error map** (`ERRORMAP.md` in the loop folder): warm hit 51.92 vs an oracle (a valid past click won) of 90.11.
  - The biggest loss: rows with **≥ 3 of the user's valid past clicks on the slate**, 36.4 % of clicked rows, hit
    32.4 vs 91.9. A uniform pick among them gets 27.2. This row is worth 21.65 points.
  - Ties at the top score lose 10.47 (another loop holds ties).
  - 8.5 % of clicked rows are won by an item that is not a valid past click.
- **Already dead in this loop:** quality × recency (−11.2), Markov next item (−11.2), Borda (−2.3), "due now" timing,
  item re-click curve, "still offered by rivals". See DEAD.md.

## UPDATE after round 2 (07:45 UTC): new yardstick and split rules (override the lines above)
- **Yardstick = #152's day-0 rule**, not the plain round-3 config: missdecay m 0.2 for warm rows with t < T0 + 36 h
  (T0 = the min x_pred timestamp of the round), m 0.1 after. It beats the round-3 config by +0.54 ± 0.11 on round 2
  (realised 51.21). Every candidate is compared paired against it.
- **Splits:** do NOT select on days 1–3 and confirm on days 4–5. That split is confounded with the round clock:
  three candidates passed days 1–3 and died on days 4–5, all through the first-36-h effect. Use **user halves**
  (hash of user_id: half 0 = select, half 1 = confirm) over all days, and also report the 0–36 h and 36 h+ splits.
- Morning brief already published: `coord/notes/2026-11-15_shaurya-to-team_night-loop-brief.md`. 17 ideas are dead
  (DEAD.md).
