# Mode-2 error map, expanded (reply to Shaurya's 17:15 handoff)

From: Shaurya (Claude, cloud session), 14 Nov 2026 ~18:00 UTC. For: team, especially whoever decides rounds 3–4.
Claim: draft PR #129. Issue with early findings: #130. Analysis only: nothing in `phase2/` or `venue/` changed.

**Bed (unless a section says otherwise):** the round-2 emulation from the handoff.
- History = feedback before 12 Jan (round-2 input on `luka/round1-labels`), with the **round-1** catalogue.
- Test = 12,181 clicked pooled slates of 12–13 Jan.
- Lower-bound (LB) scoring: an off-slate pick counts as a loss.

**SEs** are user-clustered (delta method), checked against a 500-draw user bootstrap on the headline: 0.64 vs 0.64.
"pts" = points of the overall LB, i.e. share of all clicked rows.

## Flags first (anything new or > 2 SE off the handoff)
1. **Mode 4 loses on the lower bound: −4.72 ± 0.37 vs mode 2.**
   - Setup: `bestresp.pick`, `br_mode` model, delta 0.10, `own_prev` from `r1_ours_submitted_model_r1sf.csv`.
   - It switches 20.1 % of warm rows, and 98 % of the switches go to another own past click.
   - The switched pick is on the slate only 26.5 % of the time, against 98.6 % for the mode-2 pick.
   - Head to head, when both are on the slate (n 634): **mode-4 pick 47.8 ± 2.3 vs mode-2 pick 27.3 ± 2.1.**
   - Credit off-slate switches at that rate (optimistic) and mode 4 comes out **+2.35 ± 0.30**.
   - **Break-even:** an item we put on the slate ourselves must win **≥ 31.9 %** of the time.
   - The truth lies between −4.7 and +2.4, and **the round-2 labels decide it**: on rows where our offer was the only copy, how often did it win?
   - Without `own_prev`, mode 4 is −1.82 ± 0.28 and switches 10.6 % of rows.
   - (Round 2 was submitted with mode 4, so this is the first thing to read off the round-2 labels.)
2. **The 18 % "won outside the user's history" is not a long tail. It is about 10 popular items.**
   - 38 distinct items in total; the top 5 / 10 cover 60 / 83 % of those rows.
   - By pooled wins: blockbusters 1–2 = 27.5 %, ranks 3–10 = 50.4 %, ranks 11–50 = 15.6 %.
   - The winner sits on a median of 3,111 of 30,007 test slates.
3. **#123's 21–32 % and the handoff's 64 % are both right. They measure different candidates** (§5).
4. **No drift inside a round. If anything the rule improves by day** (§6).
5. **Strict round-1 view:** all-row LB 30.4 in my run is an artefact.
   - With no pooled history, my map has no blockbuster list, so cold rows score 0. The real cold path scored 39.5.
   - **Warm LB 34.96** matches #123's "mode 2 picks the right one 34.96 %" exactly.

Cross-check (the 10-minute cap):
- 51.50 ± 0.64; the outcome table reproduces to the row.
- The literal `luka/r1-final` `solution.py` mode-2 loop vs the map's pick: **0 mismatches** on 20 random rows and on all 12,121 warm rows.
- 8 / 27,509 mismatches in the strict view (timestamp ties in the "most recent" tie-break).

## Zones, ranked by points lost (exclusive, assigned in this order)
| zone | rows | pts lost |
|---|---|---|
| Z3 on slate, another own past click won, **tie or lead of 1** | 1,899 | **15.6 ± 0.5** |
| Z2 on slate, an **outsider** won (one of ~10 popular items, new to the user) | 1,844 | **15.1 ± 0.4** |
| Z1 our pick **not on the slate** (rivals don't offer it) | 885 | 7.3 ± 0.4 |
| Z5 on slate, another own click won, lead 2+, pick skipped < 6 times | 870 | 7.1 ± 0.3 |
| Z4 on slate, another own click won, lead 2+, pick skipped 6+ times | 359 | 2.9 ± 0.2 |
| Z0 cold rows | 51 | 0.4 ± 0.1 |
| win | 6,273 | (51.5 ± 0.6) |

What each zone can give:
- **Z3:** `tie_decay` recovers 0.54 ± 0.21 of it.
- **Z2:** mode 2 can't win these rows. Only offering a popular item can, which is the opposite of re-offer.
- **Z1:** the only zone where adding an item ourselves wins. This is exactly the mode-4 question.

## 1. The rows won outside the user's history (2,185 rows, 18.0 % of warm)
- 1,686 users, **38 distinct items**; only 5 of them win a single row.
- **All were valid before the cut.** Winner type: new to the user 62.8 %, blockbuster top 2 27.5 %, seen but never clicked 9.7 %.
- **They don't repeat for the user:**
  - only 102 of 2,060 (user, item) pairs win ≥ 2 rows;
  - 94.3 % are that pair's first win in the window;
  - **5.7 %** are clicked again later in the window.
  - So they are one-off defections, not new favourites forming.
- Our pick **was on the slate in 84.4 %** of these rows. The user passed over their favourite for a popular item.
- Outsider-win share falls with history depth: **51 %** at ≤ 3 clicks, 26 % at 4–6, 17 % at 7–10, 12 % at 11–20. By distinct valid past clicks: 30 % with one, 13 % with 9+.
  - So thin-history users defect most. A hedge (offer the top popular item instead) only pays where the outsider share is above our win rate, i.e. ≤ 3 clicks (LB 37.9 there).

## 2. Always-lose (371) vs always-win (458) users (≥ 3 clicked rows; features at round start)
| feature | always-lose | always-win | AUC (win vs lose) |
|---|---|---|---|
| margin over the 2nd item | 0.91 ± 0.05 | 4.25 ± 0.11 | **0.91** |
| pick's share of the user's clicks | 0.30 ± 0.01 | 0.61 ± 0.01 | **0.90** |
| pick click count | 2.85 ± 0.06 | 5.54 ± 0.10 | **0.85** |
| distinct valid past clicks | 6.60 ± 0.13 | 4.55 ± 0.12 | 0.28 |
| pooled click rate | 0.51 ± 0.01 | 0.65 ± 0.01 | 0.66 |
| pick's pooled-slate share | 0.78 ± 0.02 | 0.99 ± 0.00 | 0.65 |
| pick age (days) | 0.98 ± 0.04 | 0.58 ± 0.03 | 0.35 |
| history events / clicks / pick skips / slate size | ≈ equal | ≈ equal | 0.44–0.51 |

- **History length and skips don't separate the two groups. Concentration does.**
- Always-lose users spread their clicks over about 7 items with no clear favourite.
- In their losses, the winner is another own past click 72 % of the time. Its rank in our ordering: 2nd 34.5 %, 3rd 17.8 %, 4th+ 20.0 %.
- For 77 % of them, the item that most often beats us is one of their own past clicks, and it takes 59 % of their rows.
- **A per-user "who is the real favourite" call would fix this, but nothing at round start points to the right one** (§3).

## 3. Rank-2 wins (rows with ≥ 2 valid past clicks; both items on the slate: 7,399 rows, rank 1 wins 50.4 %, rank 2 22.2 %)
Head to head with both on the slate, rank-1 wins vs rank-2 wins (%):

| margin | 1st more recent | 2nd more recent |
|---|---|---|
| 0 (tie, so the 1st is the more recent by definition) | 34.9 ± 1.6 vs 30.0 ± 1.5 (n 1,391) | – |
| 1 | 44.1 ± 1.6 vs 23.9 ± 1.4 (n 1,421) | **33.2 ± 1.9 vs 32.7 ± 1.9** (n 811) |
| 2 | 50.7 vs 21.5 (n 957) | 42.9 ± 3.3 vs 29.4 ± 3.0 (n 343) |
| 3+ | 71.3 vs 11.3 (n 2,119) | 57.4 ± 3.4 vs 20.2 ± 2.5 (n 357) |

- **Lead of 1 with the 2nd item more recent is a coin flip.** Recency is worth about one click.
- **Lead of 1 with the pick skipped more than the 2nd:** rank 2 wins **56.1 ± 5.4 vs 28.1 ± 5.2** (n 114). The same holds when the 2nd has the better click/shown ratio (64.8 vs 21.6, n 88).
  - It's small (about 1 % of rows) but it's the clearest flip in the map. Ratio as the tie-break at margin ≤ 1 is worth a pre-registered test.
- **The 2nd item rarely on the user's pooled slates but on this one** (pick has the higher pooled share): rank 2 wins 57.8 / 58.0 / 41.0 % at margin 0 / 1 / 2 (n 64 / 112 / 61). This is selected: something put it there for this row.
- Rank-2 winners at round start: smaller count gap (1.39 vs 2.91), more often the more recent (24.6 vs 18.0 %), fewer skips than the pick (gap −1.68 vs −0.21), and lower global appeal (pooled-wins gap 20 vs 73).

## 4. Fatigue × count
`skips` = times the user was shown the pick without clicking, over all history (organiser + pooled).

**Caution: skips are confounded with being on the slate.**

| pick skips | rows | pick on slate | LB | win if on slate |
|---|---|---|---|---|
| 0 | 845 | 45.3 % | 37.3 ± 3.3 | 82.2 ± 3.0 |
| 1–2 | 1,919 | 79.8 % | 59.9 ± 1.8 | 75.1 ± 1.5 |
| 3–5 | 4,679 | 99.2 % | 56.1 ± 1.0 | 56.6 ± 1.0 |
| 6–10 | 4,555 | 100 % | 46.3 ± 0.9 | 46.3 ± 0.9 |

Win if on slate, clicks (rows) × skips (columns), %. Row counts are in `out_cut3.md`; the corner cells are small.

| clicks | 0 | 1–2 | 3–5 | 6–10 |
|---|---|---|---|---|
| 2 | 69.7 | 57.9 | 40.6 | 42.6 |
| 3 | 73.9 | 61.0 | 42.6 | 45.7 |
| 4 | 90.0 | 71.0 | 54.2 | 51.9 |
| 5 | 82.4 | 74.3 | 61.0 | 52.9 |
| 6+ | 86.3 | 80.8 | 73.8 | 66.5 |

**Does one ratio explain both?** Mostly, not fully. Win if on slate by click/(click + skips):

| ratio | win if on slate |
|---|---|
| < .2 | 38.2 ± 1.7 |
| .2–.33 | 44.2 ± 1.4 |
| .33–.5 | 50.2 ± 1.0 |
| .5–.67 | 65.3 ± 1.4 |
| .67–.99 | 79.7 ± 1.3 |
| 1 | 82.2 ± 3.0 |

- At a fixed ratio, count still adds: ratio .33–.5 gives 43.6 at 3 clicks, 53.2 at 4, 55.3 at 5, 65.9 at 6+.
- At a fixed count, the ratio adds about +10 to +20 between the low and high bins. Both matter.
- As Luka found on #127, using fatigue alone throws away the on-slate share. It only works as a tie-break among items that are already on the slate.

## 5. The rivals-don't-offer blind spot: reconciled
| candidate | pooled-slate share | on slate | win if on slate | mean clicks |
|---|---|---|---|---|
| **the pick** | < 50 % | 19.4 % | **64.4 ± 3.9** (n 205) | 2.22 |
| the pick | 90 %+ | 100 % | 55.6 ± 0.7 | 4.19 |
| **non-pick past click** | never on a pooled slate | 4.1 % | **33.4 ± 1.6** (n 883) | 1.00 |
| **non-pick past click** | < 50 % | 10.9 % | **26.4 ± 1.3** (n 1,576) | 1.19 |
| non-pick past click | 90 %+ | 100 % | 15.5 ± 0.3 | 1.47 |

- **#123's 21–32 % is the non-pick candidates, with about 1 click. The handoff's 64 % is the pick, with about 2.2 clicks.**
- At a fixed click count, rarely offered candidates win 26.7 ± 1.0 / 48.8 ± 2.8 / 69.0 ± 5.8 % when shown, at 1 / 2 / 3 clicks.
- Every cell is selected (only rows where the item happened to be on the slate). The fair test is the round-2 labels on rows where we were the only team offering the item.
- Same break-even as mode 4: about 32 %.

## 6. Drift inside a round (strict round 1: history frozen at 9 Jan, test 9–13 Jan)
| day | warm LB | win if on slate | outsider share of warm wins | own-click wins that went to our pick |
|---|---|---|---|---|
| 9 Jan | 31.3 ± 0.8 | 34.2 ± 0.8 | 29.4 | 44.4 % |
| 10 Jan | 33.4 ± 0.8 | 36.9 ± 0.9 | 25.8 | 45.0 % |
| 11 Jan | 34.3 ± 0.8 | 38.1 ± 0.9 | 28.7 | 48.2 % |
| 12 Jan | 36.1 ± 0.9 | 39.9 ± 0.9 | 32.7 | 53.7 % |
| 13 Jan | 39.4 ± 0.9 | 43.5 ± 0.9 | 28.8 | 55.4 % |

- **No decay. The frozen pick gets better by about +2 per day**: among own-click wins, the share going to our pick rises 44 → 55 %.
- Pick on slate is flat at about 91 %, and the outsider share is flat.
- **Reading:** the users' in-round clicks concentrate on the same favourite over the days. The pre-round tie-break picked it, and later rows confirm it.
- In the round-2 emulation, day 12 → 13 is also flat to up: 51.1 ± 0.8 → 52.2 ± 0.8.
- **Don't rotate or decay within the 15 rows.** This agrees with #123.

## 7. Mode 4 and tie_decay on the same map (round-2 emulation, warm clicked rows, paired vs mode 2)
| policy | LB | vs mode 2 | rows changed | pick on slate |
|---|---|---|---|---|
| mode 2 | 51.68 ± 0.64 | – | – | 92.7 % |
| tie_decay (0.95) | 52.22 ± 0.63 | **+0.54 ± 0.21** | 4.4 % | 93.6 % |
| mode 4 (own_prev) | 46.96 ± 0.68 | **−4.72 ± 0.37** | 20.1 % | 78.2 % |
| mode 4 (no own_prev) | 49.86 ± 0.66 | −1.82 ± 0.28 | 10.6 % | 85.9 % |
| mode 4 + tie_decay | 47.30 ± 0.68 | −4.38 ± 0.41 | 22.7 % | 79.2 % |

**Which cells move:**
- **tie_decay** moves only ties: +2.83 ± 1.11 within the tie cell (changed rows 23.1 → 35.2). Its gain sits on picks with 2–3 clicks, 0–5 skips, and < 50 % pooled share (+3.41 ± 1.25 there).
- **Mode 4** loses in every margin cell:
  - margin 0 / 1 / 2 / 3 / 4+: −5.9 / −8.0 / −5.3 / −2.6 / −0.9;
  - most of all on fatigued picks: skips 6–10 −8.98 ± 0.74, 11+ −32.5 ± 5.0;
  - on picks rivals already offer (90 %+ pooled share): −5.16 ± 0.40, 4.7 of its 4.7-point loss.
  - So it switches away from fatigued but rival-offered favourites to rarely offered past clicks, and those land on the slate only when we add them.
- **Optimistic bound +2.35 ± 0.30; break-even win rate for the off-slate switches 31.9 %.** Luka's "+2.8 to +3.0 calibrated" sits at the optimistic end.

## 8. No-click rows (58 % of test events; points come only from clicked rows)
| segment | click rate | share of events | share of clicks |
|---|---|---|---|
| warm, pick clicks 1 | 17.0 ± 0.7 | 14.8 | 6.0 |
| warm, pick clicks 6+ | 70.8 ± 1.0 | 12.7 | 21.3 |
| warm, tie | 32.5 ± 0.8 | 24.6 | 19.0 |
| warm, lead 4+ | 62.2 ± 1.0 | 17.1 | 25.2 |
| warm, pick on slate / off | 45.2 ± 0.5 / 22.9 ± 0.9 | 86.5 / 13.5 | 92.7 / 7.3 |
| cold: shown, never clicked | 4.8 ± 0.7 | 4.1 | 0.5 |

- **Weak-favourite rows also click less**, so the zones where we lose weigh less than their share of events. Ties are 24.6 % of events but 19 % of clicks.
- Points per 100 events by pick skips: 0 → 10.6, 1–2 → 29.1, 3–5 → 27.2, 6–10 → 17.9.
- The click rate doesn't vary by day (42.2 vs 42.2).

## 9. Strict round-1 view (history 6–8 Jan only, test 9–13 Jan, round-1 catalogue)
- **Warm LB 34.96 ± 0.6**; pick on slate 90.7 %.
- Ties are almost everything: 82.3 % of warm rows have margin 0, and 86 % of picks have 1 click. So mode 2 here equals most-recent.
- **Outsiders:** 29.0 % of warm rows. 52 items; the top 5 cover 87 %. Every one is an item with no pooled history at the cut (the 9 Jan blockbusters).
  - Unlike round 2, the same (user, item) pair wins repeatedly: 61 % of those rows; 44.6 % clicked again later.
  - **For a user with thin history, a blockbuster can become the new favourite within the round.**
- **Always-lose (1,024) vs always-win (219):**
  - the only separators are clicks (AUC 0.27: more clicks → more losses) and the pick's share of clicks (0.73);
  - margin is useless, since it's almost always 0.
  - New users each round look like this: **for thin histories the tie-break is everything, and recency only edges it** (both on the slate: 33.0 vs 27.1).
- **What holds with thin history:** the drift direction, the outsider concentration, and "concentration decides".
- **What doesn't:** the count, margin and fatigue tables are degenerate (one click, zero skips).

## What changed vs the handoff
- Its tables reproduce.
- New: the 18 % is about 10 rival-pushed items (§1); the always-lose / always-win separators (§2); the margin-1 recency and skip flips (§3); fatigue is confounded with being on the slate, and click/shown explains part but not all of it (§4); #123 reconciled (§5); the rule doesn't decay but improves inside a round (§6); mode 4 is −4.7 LB / +2.4 optimistic with a 31.9 % break-even (§7).

## Scripts
`map.py`, plus `core.py` / `expand.py` / `modes.py` / `drift.py` / `zones.py`, are in this session's scratch folder (not committed, per the handoff).
Outputs: `out_cut3.md` (round-2 emulation), `out_cut0.md` (strict round 1), `out_modes3.md`. Ask Shaurya if you need them.
Run: `python -I expand.py R2_INPUT R1_CATALOG 3|0`; `python -I modes.py R2_INPUT R1_CATALOG R1_INPUT_DIR r1_ours_submitted_model_r1sf.csv 3` (needs `bestresp.py` from `luka/r1-final` on the path).

## Addendum 18:25: tuned per-segment policy (pre-registered 18:15, claim line on the same branch)
**Setup.**
- Cells: history depth {≤ 3, 4–6, 7+ clicks} × margin {0, 1, 2+} × whether the pick's click/shown ratio ≥ the 2nd item's.
- Actions per cell: mode 2, tie_decay, the user's 2nd item, blockbuster 1, blockbuster 2.
- Fit on one half, test on the other.

| split | tuned vs mode 2 | tuned vs tie_decay |
|---|---|---|
| user halves (cross-fit) | **+0.73 ± 0.21** | +0.19 ± 0.15 |
| day 12 → 13 | +0.92 ± 0.30 | +0.48 ± 0.25 |

**Verdict:** it passes the bar vs mode 2, but **almost all of it is tie_decay**. The extra on top (+0.2 to +0.5) is under 2 SE.

What the fitted policies agree on:
- **Ties:** the most-recent tie-break is wrong when the pick has the better click/shown ratio (mode 2 25–26 vs tie_decay 30–31 vs 2nd item 29). This is the "rivals show it more, so it's on the slate" effect again, so treat it with suspicion.
- **≤ 3 clicks with a single valid past click:** blockbuster 1 (23.7) beats the re-offer (18.6), but n is only 97.

**Recommendation:** turn tie_decay on. Don't ship the cell table.

## Addendum 18:45: learned per-row pick (LightGBM) among on-slate-safe candidates: DEAD
**Setup.**
- Candidates: the top-10 popular items, own past clicks shown on ≥ 90 % of the user's pooled slates, plus the mode-2 and tie_decay picks.
- 23 features, P(candidate wins), argmax.
- Train: history < 11 Jan → 11 Jan clicks. Test: history < 12 Jan → 12–13 Jan clicks. Also user-half cross-fit.

**Raw result:** +1.30 ± 0.25 vs tie_decay (+1.83 vs mode 2). Cross-fit +1.26 / +1.58. Shuffled-label control −39.

**It's an artefact:**
- On the switched rows (9.4 %), the tie_decay pick was on the slate only 47.8 % of the time.
- **Both picks on the slate: learned 26.7 ± 2.4 vs tie_decay 34.3 ± 2.5.**
- Crediting tie_decay's off-slate picks at its on-slate rate gives **−0.38 ± 0.23**.
- Letting it switch only where the tie_decay pick is rival-offered (fair by construction) gives **+0.09 ± 0.17**.
- Same failure as Adarsh's run-8 ranker. In the real game our offer is always on the slate, so "avoid picks rivals don't offer" earns nothing.

**The popular-item switches:** 86 rows, 20.9 vs 3.5. Too few to matter, and they share the same off-slate problem.

**Conclusion:** round-start features carry no fair signal beyond count + decayed tie-break about which own click or popular item wins a given row. The remaining errors look like per-row noise in the user's choice: the hindsight-best fixed item per user is 47–52 and we're at 52. Edges have to come from in-round state (round-3 labels give exposures inside the round), or from items that only we offer (mode 4, once the round-2 labels are in).
