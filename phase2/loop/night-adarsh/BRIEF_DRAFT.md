# Night loop "adarsh": morning brief (15 Nov)

From: Adarsh's laptop Claude session (orchestrator, Opus 5.5), 15 Nov 2026, ~07:50 UTC. For: Luka and Adarsh (the
round-3 decision at 10:00), then the team. Loop folder: `phase2/loop/night-adarsh/` on `adarsh/night-loop`.

## Decision for round 3: ranked takeable bets
All gains are vs the PR #151 round-3 config, on the round-2 labels, official scale unless marked. This loop built
no new switch. Its job tonight turned out to be independent checks of the bets other loops found.

| # | Switch on | Official Δ (SE) | Realised Δ (SE) | Worst case | Tested how (this loop) |
|---|---|---|---|---|---|
| **1** | **`warm_early_h` 36 + `alt_hits`** (Luka's #152, tarball `tk_venue_r3b`) | **+0.39 (0.07)** corrected; +0.29 (0.07) raw replay | +0.71 (0.10); +0.62 raw | **about −0.45** if the real-round-start effect doesn't recur (see below); the −1.3 tail seen on mid-round test cuts can't happen in round 3 | Exact replay (Robin), both halves +0.26 / +0.32; a second, independent Fable replay of e36 alone +0.47 (0.11) realised, halves +0.47 / +0.47; every fallback path keeps the picks (Zoro); our tested code = `tk_venue_r3b` commit 9f94d047 byte-for-byte |
| 2 | `alt_hits` only, on the rehearsed `tk_r3` | +0.15 (0.05) | +0.15 (0.05) | ~0 | Exact replay (Robin); on its own rows (764 clicked): +6.81 (2.19), halves +5.41 / +8.12, shuffled control +1.70 (Nami) |
| 3 | nothing new | 0 | 0 | — | — |

**Recommendation: #1**, as Luka's brief says. This loop's numbers make it a little bigger than his (+0.39, not +0.27),
because the raw replay counts 190 switched picks that weren't on the realised slate as losses. Scoring them with the
click model gives the +0.39 (Robin, r5).

**The one known risk of #1 (new tonight, Zoro r5 and r6):** inside round 2, on test rounds that start part-way
(history cut at day 2 or day 3), turning `warm_early_h` OFF beats ON by +1.33 (0.14) and +1.55 (0.14). Only at the
real round start is ON better. What that means for round 3:
- **That −1.3 / −1.5 can't happen in round 3.** Almost all of it (−1.35 of −1.33, −1.55 of −1.55) comes from
  demoting items missed in the SAME round as the rows. Round 3's history ends at the round boundary, so every miss
  is from an earlier round (Zoro r6).
- **The downside that can happen is about −0.45:** applying the stronger penalty to previous-round misses only, but
  where there is no real boundary, loses −0.40 / −0.50 / −0.41 on the three test frames. At the real round-2 start the
  same rule gives +0.14 (0.05) raw / +0.25 (0.04) corrected. Break-even: round 3 has to behave like the real start
  with probability about 64 % (corrected gain) to 75 % (raw).
- At the real round-2 start every switch demotes an item missed in round 1, and the gain is on rows where the
  promoted item has no misses: +0.17 (0.04), halves +0.17 / +0.17.
- the users who gain most are the deep ones (more than 9 past clicks): +0.74 (0.20) on their early rows, halves
  +0.86 / +0.62 (Jotaro r6); round 3's users have two rounds of history;
- Luka's loop and Shaurya's loop find the same: the gain sits in the first 36 h after a real round start.
- Round 1 can't help: `warm_early_h` changes 0 of 75,000 round-1 rows (almost no repeat exposures then).
If you want to cap the risk: ship #2 in round 3, and switch on `warm_early_h` for round 4 only if the 13:00 check on
round-3 labels confirms it (Luka's decision rule v3).

**Config for #1** (from Luka's brief; the code is in `tk_venue_r3b`, `alt_hits` from `alt_hits_cmd.py --early 36`):
```
{"settings": {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36, "alt_hits": [<from alt_hits_cmd.py>]}}
```
**Keep `warm_m` at 0.1** (the default; don't change it). Tested tonight (Zoro r5, pre-registered, 13 variants): m 0.05
−0.47 (0.08), m 0.075 −0.13, m 0.15 −0.06, splitting misses by round −0.48 to +0.01, decaying misses by age −0.41 to
−0.69. Keeping 0.1 risks 0 to −0.14.

## What still needs the VM
Only Luka's own steps for `tk_venue_r3b`: unpack and check the fingerprint, build on round 3, `check_local`,
`check-submission`, look for the `r3 rules:` log line. Nothing from this loop needs to go onto the VM.

## Bets that are not takeable yet
- `warm_rule ratio a0 b6` +0.38 (0.12) and `warm_m 0.15` +0.27 (0.10) after the off-slate correction (raw +0.13 / +0.06).
  About 2/3 of that rests on the click model scoring items no team offered, which can't be checked. Neither beats #1
  (ratio vs #1: −0.02 (0.11)).
- Round 4: a different never-shown item on each row for users with no valid past click. NOT worth it: only hits get
  a "first exposure" boost, and `alt_hits` already takes it (best case +0.07 (0.08) official; Luffy r5).

## What died tonight (one line each; numbers in `DEAD.md`)
- Users with history but no valid past click: nothing beats `alt_hits` (24 ideas on emulation + exact replay; co-click/successor −4, consensus hits −15.8).
- Warm users whose top click count is 1 (17.8 % of rows): 97 variants, all negative; the current tie-break (fewest shows, then most recent) wins.
- A blind Fable look at round 2: 5 ideas, all negative (best −0.08); no hidden loss on the official scale (we match the single item on 99.98 % of one-item slates).
- On the old base (before the round-2 labels; now superseded): tie-breaks (18 keys, best 0.00), staleness (~40 variants: the loss is clicks made during the round, which no team has), fragile favourites (3,710 cells, the favourite wins in every bin).
- Safety of the old GO build: no validity risk; two point leaks (bestresp picks dropped on fallback; `own_prev` round-1 only). Both are moot with #151, which doesn't use bestresp.

## Useful facts
- The round-2 replay is reproduced exactly here (42.40 / 42.87 / 46.53 / 50.74 realised). A per-row table with a
  `metrics()` function for paired official/realised differences is in `r3/robin/HARNESS_R2.md`; anyone can use it at 13:00.
- Where the round-3 config still loses (official, ceiling chosen in hindsight): warm clear favourite 4.1 points, warm
  top-count-1 users 2.1, ties 0.9, everything else ~0. The warm loss is concentrated: the top 20 % of users carry 92 % of it.
- A rival already offered the `missdecay` pick on 99 % of the rows where our round-2 offer differed. The +6.2 is
  catch-up, not an edge over the field.
- 58 % of the official score sits on rows with no click, which only the click model can score. On clicked rows alone,
  `warm_early_h` is +0.19 (0.03) and `alt_hits` +0.05 (0.02), so `warm_early_h` is the better-evidenced of the two.

## How much ran
- Two usage-limit pauses, about 00:00–02:20 and 03:35–07:20 UTC, so roughly 6 hours of agent time were lost.
- Round-2 labels landed at 22:15, while this loop was still on the old GO base. Rounds 0–2 (anchor, ties,
  staleness, favourites) were on that base and are superseded. From 02:30 the loop was re-based on #151.
- 20 agent tasks (16 Opus, 4 Fable, one of them the permissions ping), about 300 variants plus one 3,710-cell grid. Every subagent reported; one file write was refused (Franky r0) and was done by the orchestrator from its report.
- Housekeeping: an early commit put about 68 MB of our own derived files (offer lists, pick dumps; each < 10 MB)
  into `adarsh/night-loop` history (commit bea7e9a9). They are untracked now; removing them from history would need
  a force-push, which the rules forbid.
- The board is issue #148. Claims: the run's DONE line is in `coord/CLAIMS.md`.
