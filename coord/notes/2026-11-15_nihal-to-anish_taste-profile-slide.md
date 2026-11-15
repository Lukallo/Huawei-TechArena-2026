# Taste profile by round + CONSC cross-check, for the deck (Nihal, 15 Nov 15:15 UTC)

For: Anish (deck owner); cc Luka, Tanmai. Fits as a **"Who are the users?"** box on slide 6 (or a backup slide right
before it) and one bullet on slide 8. It adds to Tanmai's numbers pack (`2026-11-15_tanmai-to-deck_numbers-pack.md`) and
doesn't repeat it. Every number comes from one of the scripts on branch `nihal/taste-profile`, in
`phase2/probes/2026-11-15_nihal-taste-profile/` (outputs committed as JSON/TXT next to them). They were run on the
organisers' released labels (`phase-2-round-N-labels.csv`), using only the events inside each round's window.

**One correction to the pack:** its slide-5 table lists the round-4 final entry as MDW5C. Luka's 14:47 CLAIMS line says
the final entry is **model_r4_CONSC.zip** (md5 c71a228d…) = MDW5C + consensus bonus CONS_W 2.0.

## Slide 6 box: who the users are, round by round

Rounds 1–2 share one population (5,000 users) and rounds 3–4 share another (20,000 users). Their top-100 clicked items
barely overlap (Jaccard 0.015).

| | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Rows / users | 75k / 5k | 75k / 5k | 400k / 20k |
| Rows with a click | 42 % | 45 % | **27.5 %** |
| Click rate, users with no history vs with history | 27 % vs 46 % | 36 % vs 47 % | 19 % vs 29 % |
| Share of clicks on the 10 most-clicked items | **37 %** | 36 % | **11 %** |
| Picks (by users with history) that went to an item they had clicked before | 71 % | 89 % | 99.8 % (*) |
| New users: median popularity rank of what they pick | 5 | 2 | 76 |

(*) Round 3's 99.8 % is mostly about what was offered, not taste: 99 % of slate items were already in the user's
history, because every team re-offered past clicks.

**Speaker line:** "Rounds 1 and 2 were a hits market: ten items took over a third of all clicks, and users without
history simply took the hit. Round 3 changed to four times the users with long-tail taste, where ten items took 11 %.
The constant across both populations is that people go back to what they already chose: 71 % of picks in round 1, 89 %
in round 2. That's why every round after the first is built on the user's own history."

Supporting numbers, if there's room:
- When a past click was on the slate, round-1 users picked it 71 % of the time, against 42 % if they had picked evenly
  across the slate (about a 1.7× lift). In round 2 it was 90 % against 73 %.
- Click rate rises with history depth (round 3: 12 % for users with 1–2 past clicks, 56 % for 11+) and with slate size
  (round 3: 10 % on single-item slates, 55 % on five-item slates).

## Slide 6 / Q&A: the rule that wins depends on the population

On round-2 labels, penalising items the user was shown and skipped (missdecay) beat "repeat the last click" by **+10.2 ±
0.3** points of pick-hit. On the round-3/4 population I ran a test inside round 3's own window: history up to day 2 or 3
of the window (so it has repeats, as round 4's history does), scored on the picks after it. There, pure missdecay was
**5–12 points below** "last", and plain "most-clicked, ties → most recent" was **+1.3 / +2.4** points above it.

Caveat (say it if asked; don't headline it): this test only credits items that were actually on the slate, so it
undercounts picks that differ from what rivals offered, which are exactly missdecay's. That's why CONSC adds the
consensus bonus, and with it the gap closes (next section).

## Slide 8 bullet: an independent rebuild lands on the same answer

- I built a round-4 policy from the taste profile alone (most-clicked past item, ties → most recent), without reading
  CONSC. On the real round-4 input it makes the **same pick as CONSC on 94.1 % of the 400,000 rows** (93.4 % of rows with
  history, 97.9 % of the rest, where both pick itm_4b2af150).
- Head-to-head on round 3's window: mode2 vs a CONSC-like rule (missdecay + 2.0 × consensus) is **+0.21 / +0.07 / +0.18
  ± 0.04–0.07** points (window split at day 2 / 3 / 4). That's a tie within a test that is tilted toward mode2.
- Where they differ (22,216 rows of users with history), mode2 re-offers the item rivals already show on 94.5 % of the
  user's slates, which the user had skipped about 13 times since last clicking it. CONSC offers a different past click
  with about 1 skip and 14 % rival overlap: a new option on the slate rather than a duplicate. We kept CONSC.

**Speaker line:** "Before submitting round 4, a teammate rebuilt the policy independently from the user profile alone.
It agreed with our entry on 94 % of rows, and on the rows where it disagreed our entry was the one adding a new option
to the slate."

## What this note does not cover
Round-4 results (not out yet), anything on the slate-position effect (the order in the label files looks arbitrary, so
I didn't use it), and item freshness (the catalogue clips validity to the round window, so item age means nothing).
