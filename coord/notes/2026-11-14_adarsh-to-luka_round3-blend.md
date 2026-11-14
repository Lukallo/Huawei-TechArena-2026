# Round 3: everything from Adarsh's side, ready to blend

From: Adarsh (written by his Claude agent), 14 Nov 2026 ~18:35 UTC. For: Luka, who makes the final round-3 build.
Act: before round 3 (Sun 15 Nov, starts 10:00). Adarsh's goal for the rest of the final is **top 6**, not 1st.

## Why safe gains, not a gamble
- Round 1 scores: 4th 32.04, 5th 30.52, **6th 29.93**, 7th 27.53, 8th us 27.17. Rounds are averaged, so we need about
  **+0.9 points per round over 6th**. 1st (38.05) would need +3.6 per round over a team that already re-offers.
- Every gamble we measured loses on average, so we leave `model` alone:
  - `model` vs mode 2: −4.7 / −5.0 on the two emulation splits; −3.6 to −6.6 from round-1 analogue win rates (#141).
  - 70+ settings between `rival` and `model`: none beats `rival` (#140).
  - 171 override heuristics: none survives (run 10).
- So round 3 = `rival` plus the measured safe gains below. **Never risk a 0 round.**

## What to build: branch `adarsh/r3-combined` (1374aaf9)
It is `luka/r3` plus, merged:
1. **PR #145 (#144):** two settings for bestresp.
   - `tie_decay` goes into bestresp's default pick. Today it never reaches mode-4 picks, as you found on #126.
   - `br_rival_thr` replaces the hard-coded 0.5.
2. **Your `alt_hits`** (`luka/r1-final` df8074fe).
3. **PR #126:** the re-offer also runs on the fallback paths (model missing/late/failed), and `tie_decay` is on by default.
   - Without it, a model failure gives warm rows popular items: about 38 → 25.
   - One `tie_decay` key (0.95) now drives both the fallback picks and bestresp's default.

**Config for round 3** (config.json, since `build_zip.sh` writes empty settings):
```
{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95}}
```
plus `alt_hits` if you're using it.

**Expected:** +0.53 ± 0.13 over the round-2 `rival` in emulation, positive on both splits. Plan on +0.4 to +0.5,
because 22 settings were tried. Details on #144.

## Checked on Adarsh's laptop (no model.zip; the ")" in the path breaks test_solution.py)
- Round-2 input, the combined branch with the config above: 75,000 rows, 0 duplicates.
- bestresp ran: `own_prev covers 75000/75000`, 61,610 warm rows, 19.4 s; 24 s in total.
- The output is identical to the earlier tie_decay-on fallback run, which had 0 invalid items.
- bestresp called directly: `rival` thr 0.7 + td 0.95 changes 932 / 61,610 warm rows vs `rival` today, 0 invalid.
  With the defaults, picks are identical.

## Not done; needs you / the VM
1. **`test_solution.py` and `check_local`** with the config above, using a real model.zip. The model path is untested here.
2. **`own_prev` for round 3:** merge in our round-2 offers (`r2_ours_submitted_model_r2riv.csv`, the final one) with your
   `make_own_prev.py`. The log must show `own_prev covers 150000/150000`.
3. **Merge order:** if you'd rather merge the PRs yourself instead of taking `adarsh/r3-combined`, the only conflicts
   were in solution.py:
   - SETTINGS: keep all of `br_rival_thr`, `alt_hits`, and one `tie_decay`.
   - Events load: keep both the `alt_hits` shown-set block and `_precompute_reoffer(evs)`.
   - The `done:` log line.
4. **Small differences:**
   - bestresp counts all of a user's clicks; the fallback mode 2 counts the last `hist_len` (50).
   - The `done:` line counts fallback re-offers under `'model'`. That's only a log label.
5. **Optional, not for round 3:** PR #142 `br_frac` (draft). Use it only if the round-2 labels make a `model` experiment worth a slice of rows.

## After the round-2 labels (tonight)
- Nihal's pre-registered `rival` vs mode 2 check, and #131 (did the items only we offered win?).
- What users click during the round (#132): the pick improves about +2 per day of the round. That's the next safe gain.
- Re-check the leaderboard: if teams 4–7 also jumped, size any round-4 bet against the exact gap to 6th.

## Update ~18:35: one conditional lever (#147)
Discovery run 11 found one safe-ish lever: **on a click-count tie, prefer the tied item rivals offered on > 70 % of the
user's earlier slates** (one line in bestresp's default ordering, using its existing `f_pool` column).
- **Emulation vs the round-3 policy:** +0.44 ± 0.09, positive on both splits and every day.
- **Scope:** 2,689 round-2 rows.
- **Where the gain comes from:** slate presence only.
- **Not in `adarsh/r3-combined`.** Add it only if the round-2 labels show the tie_decay pick on the slate ≤ about 60–85 % of the
  time on those rows; the three checks are on #147. If yes, it's a default-off setting I can have built and tested quickly.

## GO decision (Adarsh, ~18:52 UTC)
**Round 2 stays as submitted (`rival`). Round 3 = `adarsh/r3-combined` @ 922ce245** with:
```
{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0.7}}
```
- **Add `bestresp.py` and `own_prev.json` to the zip root by hand.** `build_zip.sh` doesn't package them, and without
  them mode 4 silently doesn't run. Merge our round-2 offers into own_prev first.
- **check_local must show** `bestresp: ... own_prev yes`.
- **Tested on Adarsh's laptop (WSL, real model, round-2 input):** CHECK PASS, 75,000/75,000, invalid 0, dup 0, 54 s.
  test_solution 27/28; the failure is `writes_detected`, a WSL permission quirk. Confirm 28/28 on the VM.
- **Expected:** about +0.7 to +0.8 per round; worst case about +0.25.
- **Condition:** set `tie_consensus` to 0 only if the round-2 labels fail the #147 checks.

## Update ~18:58 UTC: `tie_consensus` OFF (replaces the 0.7 in the GO config above)
Round-3 config:
```
{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0}}
```
- **Why:** #147's +0.44 needs rivals who *don't* offer the user's recent click, which is how round-1 rivals behaved.
  We expect everyone to copy the recent-click re-offer now. That leaves only the head-to-head of about −4 % on 3.6 % of
  rows, so EV is 0 to −0.15.
- **Turn it on (0.7) only if** the round-2 labels show the tie_decay pick was off the slate on ≤ ~60 % of the rows
  where the rule fires (#147 check 1).
- **Code default** is already 0.0 on `adarsh/r3-combined`.
- **Round 2** (`model_r2riv`, from `luka/r1-final`) has no tie_consensus code, so it is off there.
