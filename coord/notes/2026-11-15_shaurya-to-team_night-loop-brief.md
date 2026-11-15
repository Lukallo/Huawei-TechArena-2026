# Night loop "shaurya": morning brief (warm rows, literature angle)

From: Shaurya Kapoor (Claude orchestrator, Opus 5.5), 15 Nov 2026, 07:40 UTC. For: Luka and Adarsh (the round-3/4
decision), and everyone. Loop folder: `phase2/loop/night-shaurya/` on `shaurya/night-loop`.

## Decision
**No new switch from this loop.** Seven warm-row ideas were taken to a pre-registered confirm, plus more than 10
probes, and none passed. The one useful output for the decision is an **independent replication of #152** (Luka's
day-0 rule), with separate code and a separate scorer:
- **#152's rule vs the round-3 config: +0.54 ± 0.11 (4.8 SE), realised 51.21 vs 50.74** on the round-2 labels.
- All of its gain is in the first 36 hours of the round: m 0.2 gives +1.57 ± 0.34 there and −0.16 ± 0.33 after.

## Takeable bets, ranked
1. **#152 day-0 rule (Luka's switch, not ours):** +0.54 ± 0.11 realised (+0.14 ± 0.04 official in #152).
   - Worst case: about +0.3 (−2 SE). The pattern was found on round-2 per-day data, so round 3 is its first
     out-of-sample test. If the in-round "lock-in" doesn't recur, the expected loss is small: after 36 h the rule
     equals the round-3 config.
   - Config, from #152: `{"reoffer_recent":2,"tie_decay":0,"warm_rule":"missdecay","new_user_item":"prev_round","warm_early_h":36}` (+ `alt_hits` from #152's step 3b).
   - Needs the VM: `check_local` + check-submission (Luka), as listed in #152.
2. Nothing else from this loop is takeable.

## What still needs the VM
Only #152's own VM checks, listed there. This loop changes nothing in `luka/r3-build`.

## How much ran (read this before trusting the coverage)
- **Usage-limit pause 01:55–06:20 UTC.** The account's 5-hour limit stopped every agent, so about 4.5 hours of the
  night were lost. Rounds 0, 1 and 2 ran.
- 11 agents (9 Opus, 2 Fable: one dry-run check and one fresh-eyes round); about 100 variants across 17 ideas.
- **Yardsticks, reproduced exactly:** emulation T=4 93.06 / 53.69; the round-3 config (missdecay) 50.74 on the
  round-2 labels (warm 44.79 + new users 5.60 + known users without a valid past click 0.36).
- Shared scorer: `phase2/loop/night-shaurya/r0/analyst/score_warm.py`, about 1 s per rule.

## Three findings worth keeping (method, not levers)
1. **On round 2, "select on days 1–3, confirm on days 4–5" is confounded with the round clock.** Three candidates
   passed days 1–3 and died on days 4–5:
   - a global `warm_m` 0.15: +0.74 → +0.10;
   - the calibrated table: +0.89 → −1.43;
   - gap growth: +0.22 → −0.20.
   Each one's gain sat in the first 36 hours, which is #152's effect. Use **user halves**, as #152 did, and always
   compare against #152's rule, not the plain round-3 config.
2. **The emulation (T=3/T=4) ranks warm rules backwards.** missdecay loses 4.2 LB to most-clicked there but beats it
   by +4.88 ± 0.44 on the round-2 labels. Decide warm rules on round-2 labels.
3. **The round-2 replay favours the status quo.** missdecay's pick is on the realised slate 99.7 % of the time (74 %
   of its picks are the item we submitted), so the off-slate = loss rule penalises every challenger. A head-to-head
   win on one split is not evidence: gap growth was +12 head-to-head on days 1–3 and −4 on days 4–5.

## Where the warm points are lost (error map, round 2)
Warm hit 51.92 vs 90.11 for an oracle that knows which valid past click wins.
- **≥ 3 of the user's valid past clicks on the slate:** 36.4 % of clicked rows, hit 32.4 vs 91.9 (uniform 27.2):
  21.65 points.
- Ties at the top score: 10.47 points.
- Last click 7+ days ago: 4.18 points.
- Off-slate picks: 0.14 points.
- 8.5 % of clicked rows are won by an item that isn't a valid past click.
- A user's winner repeats on their next clicked row 59.1 % vs missdecay's 50.6 %. That headroom (+10.7 for a
  once-per-user best-of-top-two) is in-round information we never see with one submission per round.

## What died (vs missdecay on the round-2 labels; dLB in warm-row points)
- Quality × recency repeat consumption (Benson / Anderson): −11.24 ± 0.58.
- First-order Markov next item: −11.21 ± 0.54. Never-clicked picks are on the slate only 0.5 % of the time.
- Borda aggregation of count, missdecay and recency: −2.32 ± 0.30.
- Boredom, re-click hazard by count: confirm −1.44 ± 0.46.
- Gap growth (lifetime by time): confirm −0.20 ± 0.23, P(gain > 0) 0.30.
- Global `warm_m` 0.15: confirm +0.10 ± 0.29. It equals #152's day-0 effect; vs #152 −0.04 ± 0.19.
- Calibrated P(click | state) table: confirm −1.43 ± 0.52; vs #152 −0.51 ± 0.33.
- Probes below the bar:
  - "due now" timing: −0.11 to −2.65;
  - item re-click curve: −1.57 to −3.51;
  - still offered by rivals: −1.68 to −5.83;
  - inertia vs variety-seeking: −0.11 to −2.12;
  - loyalty-entropy gate: −7.3 to −21.3;
  - row position / first session: −1.63 to −3.99;
  - top-two rotation across a user's rows: −1.14 to −3.44;
  - decayed favourites: −0.09 to −1.67;
  - per-user choice model: sign flips with the prior;
  - popular item on weak rows: −0.11 to −5.67.
- Full list with sources: `phase2/loop/night-shaurya/DEAD.md`.

## Addendum, 08:05 UTC: round 3 of the loop (after the brief), for the round-4 decision
- **After the first 36 h, missdecay m 0.1 d 0.1 is at a local optimum.** 26 variants were tried on user half 0
  (m×d grid, Copeland, shrunk CTR); the best is +0.16 ± 0.36. Nothing to change after 36 h.
- **Round 4, where every rival re-offers: keep #152's rule.** On round-2 rows that already look like round 4 (all
  three common re-offer picks on the slate, 88.5 % of rows), the user's #1 favourite wins at every crowding level:
  - 88 % with one of the user's past clicks on the slate;
  - 53.7 % vs 36.0 % with two;
  - 36.7 / 31.4 / 23.8 % with three;
  - 27.3 / 25.1 / 20.2 % with four or more.
  Offering the #2 favourite loses −29.9 ± 1.3, because with full credit for duplicates a rival's #2 is on the slate
  anyway and #1 beats it.
- **Expect a lower warm hit rate for everyone in round 4** (extrapolated, not measured). More crowded slates
  (k = 2–4+) could take it from about 53 to about 47. No pick rule avoids this, and it hits all teams equally, so it
  doesn't change our relative position.
