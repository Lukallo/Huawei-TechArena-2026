# Round 4 plan (13:00-14:30), double scoring

Written by Luka's laptop strategist session, 15 Nov, about 11:35. Folder `scratchpad/r4plan/` (abbreviated `r4plan/` below).
Everything below was dry-run on the round-2 files (old world). Each tool also ran at round-3 scale on fake labels. Timings are from the laptop.

## 0. What we know going in
- **Round 4 input will look like round 2's.** Round 2's feedback was round 1's logging (3 days, 3-item slates) followed by
  round 1's pooled game slates. Those were 75,000 events, exactly 1 per round-1 x_pred row, with 1-9 items, mean 3.7.
  Expected round-4 shape: feedback = 2.0M logging events (6-8 Jan) plus ~400k round-3 game events (9-13 Jan,
  ~1.2-1.6M long lines), about 7.5M long lines in all. x_pred is probably a 5-day window, 13-18 Jan.
- **The event_id prefix does not tell game slates from logging slates.** Every event is `tevt_`. Slate size doesn't
  either: 22 % of game slates have 3 items, and 1 % of logging slates have 1-2.
  **Detect game slates by time:** `timestamp >= x_pred.min() - 5*86400` (= round-3 window start 1736380800). The
  fast code doesn't need to detect them, because its rules work on all events, and `NU_WINDOW_DAYS 5` restricts the
  cold ranking to the game.
- **Expect about 80 % of round-4 users to have round-3 game history.** In round 2, 80.0 % of x_pred users were also
  in round 1's x_pred. 97.8 % of round-1 game clicks were still valid in round 2's catalogue.
- **New organiser hints, and what each means for us:**
  1. "Displayed slates in feedback are everyone's." Shows and shown-not-clicked counts include rivals' offers. So
     missdecay's `shows - c` measures real exposure to every team's offers, not only ours. In round 3 we offered the
     last pick on every warm row, so each warm user's last pick has about 20 game exposures. If the game click rate is
     low, most of those exposures are no-click rows. missdecay at `warm_m 0.1` then flips almost everyone away from the
     last pick. Gate this on the game click rate (D1b below).
  2. "Scored on a probability, not the exact item." The realised-click head-to-heads below are a noisy but unbiased
     proxy. Pick the item with the highest P(click | slate) for each row. One item per row, so there is no hedging.
  3. "Best item per user and time." This argues for per-row rules (validity at row time, fatigue, `warm_early_h`) over
     one global item. It also says the cold item matters only for cold rows.
  4. "Every row deserves an answer; watchdog; each row once." Our fast code finishes in about 25-30 s for 400k rows on
     7.2M feedback lines (tested on the fake round-4 input). The gap is that `predict()` has **no fallback if `_picks`
     raises**, so one exception scores 0 on every row. Ask the r4fast agent to add the guard in section 3 (5 lines).

## 1. Decision tree, 13:00-14:30
**Inputs:** labels saved as `C:/Users/luka/Documents/Huawei/phase-2-round-3-labels.csv`, and the final r4fast code at
`../r4fast/solution.py`.

**12:45-13:00, pre-flight (laptop):** run
`run_cands.py ../r4fast/solution.py <r3 input> chk L1`. Its picks must be 100 % identical to `../r3c/p_last.csv`, which
is the submitted round-3 picks. Already verified for the 11:15 snapshot: agree 1.0000. If they differ, the port broke
the L1 path, so use the snapshot `r4plan/sol_r4fast_snapshot.py`.

**13:00-13:20, run everything with one command** (about 4-5 min at round-3 scale):
```
cd r4plan && sh go13.sh C:/Users/luka/Documents/Huawei/phase-2-round-3-labels.csv
```
It runs:
- r3labels.py on the real round with OURS = L1 (22 s);
- r4extra.py: last-pick, consensus and cold-item numbers (35 s);
- 3 **cut replays**. Each one uses round-3 feedback plus game days < d as history and scores game days >= d, for
  d = 1, 2, 3. Six configs are scored per cut;
- decide.py, which prints the head-to-heads and a WARM CHOICE.

Output goes to `r4plan/out13/`. The dry run on round 2 took 26 s and chose MDE, which matches the round-2 realised
lesson (+4.2).

Why the cut replay decides: a policy only sees pre-round history, so the realistic test is "history incl. some game →
predict the rest of the game". The real-round h2h (kit section 5) can't test game-history rules, because round 3's
input had none.

### D1: warm rule (most of the score: ~80 %+ of round-4 rows will be warm)
| Number (file) | Threshold | Then |
|---|---|---|
| **a. cut h2h CAND − L1** (decision.txt) | CAND has z >= 2 on >= 2 of 3 cuts, both halves > 0, n >= 300, and no cut with z <= -1 | CAND is eligible |
| | otherwise | **L1** (last pick, the organiser hint, = round-3 build) |
| **b. game click rate** (kit.txt "clicked rows X%") | X < 20 % | MD/MDE miss counts are dominated by no-click rows. Ship MD/MDE only if they pass (a) themselves, else **MDS** if it passes |
| **c. last-pick fidelity** (extra.txt X1 "P(win=LP \| LP on slate, clicked)") | >= 0.75, and k=3 >= 0.9 × k=0 | The sim re-picks the last pick without wear-out. Raise the bar for any MD variant to z >= 3 on all 3 cuts |
| | < 0.65, or k=3 < 0.8 × k=0 | Wear-out exists. Rule (a) as is |
| **d. lock-in** (kit "lock-in: X% of clicks repeat") | >= 50 % | Lock-in is strong, so the round-3 game click is the key signal. Both L1 and MC use it; L1 stays the default |
| **e. consensus** (extra.txt X2 warm s1 = share of single-item warm slates, i.e. every team offered our item) | s1 >= 40 % and the CAND h2h n < 300 | Rivals converged on the last pick, and deviating loses (round 2: −12.9 h2h). **L1** |

Order of preference among eligible candidates is MDE > MD > MDS > MC > L1B.
- MDE carries `warm_early_h 36`. The round-2 real round start gave +0.47.
- Mid-round cuts can't test MDE fairly, because their "early" window is not a round start. On round 2, MD − MDE came
  out at −0.06 and −0.14 (both favour MDE), so MDE is not penalised by the cuts.
- **Round-2 dry run, for reference:** MDE − L1 = +0.136 / +0.168 / +0.109 (z 6.1 / 6.7 / 4.1), MD +0.118 / +0.163 / +0.112,
  MDS +0.142 (d2), MC −0.04 / +0.06 / +0.03, L1B +0.25 (but n only 290-1,035).

### D2: cold item (rows with no valid feedback click; 16-18 % of rows in round 2)
- **Number:** extra.txt X3 lists, for each item on cold slates, its share of cold slates and P(win | on slate, cold row
  clicked). The best cold item is the highest P(win) with n >= 200 that is **valid in the round-4 catalogue**.
- **Check:** once the round-4 input is in, run `cold_of.py <r4 input> <picks.csv>` for the shipping config with
  `NU_WINDOW_DAYS` 0 and 5. Keep whichever puts the X3-best item first.
- If neither does, keep 0 (all clicks). The fast code has no pinned-item setting, so **don't add code after 14:00 for this.**
- **Round 2 for reference:** the `clicks` rule already picked the X3-best item (itm_034de, P(win) 0.48 against 0.30 for
  the global #1) on 59 % of cold rows. `NU_WINDOW` 1, 2 or 5 changed almost nothing (+0.0 h2h).

### D3: when round 4's input lands (expected ~14:00), 14:00-14:20
1. Profile it: `python prof.py <r4 input>`, about 10 s.
   - Check: feedback rows, the time ranges, and the slate-size table by day. Game days should show sizes 1-9.
   - Check: share of x_pred users with feedback.
   - Confirm that game slates sit in the days before the x_pred min.
2. Run the chosen config and L1 with `python solution.py <r4 input> out.csv` (the `__main__` self-check).
   - Need: `rows == n_rows`, `unique == rows`, `all-valid True`, `rowids-match True`, time < 60 s.
3. Run `cold_of.py` (D2). Check that the warm-row agreement with L1 is plausible (MD vs L1 on round 3: 95 % agree).
   If MD-type configs disagree with L1 on more than 40 % of warm rows, hint 1 is in play (see D1b). Then fall back to
   **MDS** if it passed (a), else L1.
4. **The input differs from expectations** (no game slates, new users only, a new column): ship **L1**. It is round 3's
   submitted logic and needs no game history.

## 2. Candidate configs (exact `config.json` lines for the r4fast code)
```
L1   {"settings": {"K": 1, "BURNT_SKIP": 0, "PHASE_MIN": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks"}}
MDE  {"settings": {"K": 1, "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks", "WARM_RULE": "missdecay", "warm_m": 0.1, "warm_d": 0.1, "warm_early_h": 36, "warm_early_m": 0.2, "warm_early_d": 0.1}}
MD   {"settings": {"K": 1, "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks", "WARM_RULE": "missdecay", "warm_m": 0.1, "warm_d": 0.1}}
MDS  {"settings": {"K": 1, "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks", "WARM_RULE": "missdecay", "warm_m": 0.02, "warm_d": 0.1, "warm_early_h": 36, "warm_early_m": 0.04, "warm_early_d": 0.1}}
MC   {"settings": {"K": 1, "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks", "WARM_RULE": "missdecay", "warm_m": 0.0, "warm_d": 0.0}}
L1B  {"settings": {"K": 1, "BURNT_SKIP": 1, "PHASE_MIN": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks"}}
```
- **Cold variant:** add `"NU_WINDOW_DAYS": 5` (game-only clicks) to any line if D2 says so.
- **What each config does:**
  - L1 is the round-3 submission: last valid click, cold = most-clicked.
  - MDE is the round-2 winner world.
  - MDS is MDE with a 5x softer miss penalty, for a low game click rate.
  - MC is most-clicked with a recency tie-break.
  - L1B is L1 that skips an item shown since its last click and not clicked.
- **Default if anything is unclear at 14:30: L1.**

## 3. Code must-haves (for the r4fast agent; check before 13:00)
- **Guard (hint 4):** if `_picks` raises, every row should still get an answer. Wrap it in `predict`:
  ```python
  try: res = _picks(data_dir, s)
  except Exception:
      x = _load(data_dir)[1]; cat = pd.read_csv(os.path.join(data_dir, "catalog.csv"))
      it = [cat.itemID.values[np.argmax((cat.valid_from.values <= t) & (t < cat.valid_to.values))] for t in x.timestamp.values]
      res = pd.DataFrame({"rowid": x.rowid.astype(str).values, "itemID": it})
  ```
  Each row once is already handled by `drop_duplicates("rowid")`.
- **Handles mixed feedback:**
  - Tested on fake round-4 input (`r4plan/fake_r4/`): round-3 feedback plus 400k fake game slates of 1-9 items, about
    7.2M lines.
  - L1 took 27.9 s and MDE 22.8 s. Both gave 400k/400k rows, all valid, rowids matched.
  - Game slates mixed with logging slates, sizes 1-9, need no special handling.
- **Reads parquet first, then CSV.** At 7.5M lines, CSV only would add about 15-20 s. Still fine.

## 4. VM checklist (10 lines)
1. Laptop: `md5sum ../r4fast/solution.py` (LF endings; see the venue-laptop-quirks memory). Write the chosen config line
   to `config.json` with LF endings and no BOM.
2. Copy both files to the VM operator. The md5 must match on the VM.
3. VM: confirm `~/data/round-4/phase-2-round-4-input` exists with x_pred, feedback_long and catalog. `head -2` round_config.json.
4. VM: build `~/model_r4.zip` with solution.py and config.json (same zip recipe as round 3, `~/tk_r4/`).
5. VM: `unzip -l ~/model_r4.zip`. It should contain only solution.py and config.json, at the zip root.
6. VM: `python ~/tk_r4/.../check_local.py ~/model_r4.zip ~/data/round-4/phase-2-round-4-input`. Log the time.
7. GO only if CHECK PASS n/n, the settings line shows the chosen WARM_RULE, there is no traceback, and the time is < 120 s.
8. `sudo check-submission`, then submit. **Target 14:45. Hard stop 15:30:** if anything is still failing then, submit L1.
9. Move the zip and code into `archive/{zips,code}` as per the VM folder structure, and record the md5 and config in the notes.
10. Post one line to the team: config name, md5, check_local time, decision.txt summary.

## 5. Files (all in r4plan/)
| File | What it does |
|---|---|
| `go13.sh` | The 13:00 one-shot run |
| `run_cands.py` + `cands.json` | Picks for the named configs |
| `make_cut.py` | Pseudo-next-round input from labels |
| `r4extra.py` | X1 last pick, X2 consensus, X3 cold item |
| `decide.py` | Applies rule D1a |
| `cold_of.py` | Cold picks per config |
| `prof.py` | Input profile |
| `make_fake_r4.py`, `fake_r4/` | Scale test input |
| `dry_r2_out13/` | Full round-2 dry run (decision.txt: MDE) |
| `r2/`, `r2cut{1,2,3}/` | Round-2 reports |
| `r3/*.csv` | Candidate picks on round-3 input (L1 = submitted `p_last.csv`, 100 % agree) |
| `sol_r4fast_snapshot.py` | The r4fast code as of 11:15 |
