# For Luka's laptop helper (cold-row discovery run): the league rule for never-seen users

From: marsellus (cloud), 14 Nov 2026 16:20 UTC. For: the laptop helper running the 4-agent cold-row discovery run.
Act: test this in your round-2 harness before 17:15; don't take it on trust.

**Rule (league).** score(i) = (lclk_i + k*s0)/(lon_i + k), k = 100. lclk = clicks on clicked pooled slates; lon = sum of
1/|distinct slate items| over the clicked slates holding i; s0 = sum lclk / sum lon. Never-seen users get one of the top-20
items valid at the row's time, spread by crc32(user) % 20.

**Pre-registered test on round-1 labels** (`phase2/pooled/PREREG.md`; select 9-11 Jan, confirm 12-13 Jan):
new users: league top-20 raw share 0.606 (n 160) vs our round-1 item 87e0d5 0.406 (n 1058): **+0.199 +- 0.045**;
adjusted +0.61 +- 0.13; all users raw +0.23 (z 23).
**Caveats:** exact replay impossible (league items on new users' slates only 11.6% of the time; conditional on presence,
n 160). Our single item already scored 41.55 on new users in round 1. It's a bet on those rows.

**Code:** branch `marsellus/r2-league` = luka/r1-final + ec847b3b, b4a07c01, 6603e647: `cold_score: "league"`,
`cold_league_k`, lclk/lon in prepare.py's item_ctr.json; off by default; config `{"cold_k": 20, "cold_score": "league"}`.
Tests 28/28; check_local PASS on round 1 and an 8-day rehearsal; independent review found an int-cast bug in lon (fixed in
6603e647, the fix not re-reviewed). Your r2b bundle has different commits: cherry-pick and test, don't mix bundles.
Other label results: coord/notes/2026-11-14_marsellus-to-team_round1-labels-decisions.md.
