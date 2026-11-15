# Numbers pack for the deck: slides 5, 6, 8 (Tanmai, 15 Nov 15:20 UTC)

For: Anish (deck owner), Luka, whoever presents. Every figure below is already in the repo; the source is in brackets so you can
check it. No new runs. Paste, don't re-derive. Say "about" for anything with a ± next to it.

## Slide 5. Results by round

| round | what we shipped | official score | realised share of clicked rows won | rank / field |
|---|---|---|---|---|
| 1 | lane A LightGBM offer model (Phase-1 recipe) | **27.17** | 24.90 (replay) | 8th; leader 38.05 |
| 2 | re-offer the user's most-clicked past item, rival-aware (mode 4) | **48.53** | 42.40 (replay of r2ad) | — |
| 3 | last valid past click (L1 = r3c_last), most-clicked cold item | **52.96** | 46.07 ± 0.36 | 12 of 15 teams at 51.9–53.7; top 53.71; 6th overall (tied), 45.41 |
| 4 | MDW5 (missdecay warm rule + 5-day cold window), final zip MDW5C | pending | round-2 analogue: +8.9 over L1, +14.9 over r3 defaults | — |

Sources: round 1 and 2 scores in `coord/notes/2026-11-15_luka-to-team_discovery-run-14-cloud.md` §2 and Nihal's 14:43 CLAIMS line;
round 3 in `venue_data/round-3/README.md` and `phase2/probes/2026-11-15_tanmai-r3-realised/`; round 4 in #162 and #166.

**Why "official" is above "realised" every round.** The organisers' score is a per-row P(our item | click) averaged over
*all* rows, clicked or not; single-item (unanimous) slates always get full credit. Re-weighting our clicked-row wins to all
rows reconstructs each official score within about 1–2 points (r1 24.9 → 26–27 vs 27.17; r2 42.4 → 46–47 vs 48.53;
r3 46.1 → 54 vs 52.96). Single-item slates were 14.9 % of round-3 rows and worth about 15 of our 53 points. (Luka §2, Nihal 14:43.)

**Round 3 was a draw by construction:** the round-3 feedback had no game history, so every team's warm rule reduced to
"repeat the last click"; 12 of 15 teams landed within 1.8 points. Round 4 is the first round with history in the feedback.

## Slide 6. Learning from feedback (one lesson per round's labels)

| labels of | what they showed | what we changed | size of the effect |
|---|---|---|---|
| round 1 | users re-click their own past items: re-offering a past click replays at ~39 vs our 24.9 | round 2: re-offer the most-clicked past item, rival-aware | +8.3 ± 0.5 realised on round-2 labels (50.74 vs 42.40) |
| round 2 | cold users scored 16.8 because the cold item was wrong (#149); fatigue: an item clicked then shown unclicked loses appeal (#150, #162) | round 3: most-clicked valid cold item; round 4: missdecay warm rule | #149 +3.5 to +4.5 per round; #162 MDW5 vs L1 +8.86 ± 0.48 (z 18.5), both user halves, 3 independent replications |
| round 3 | lock-in: 73.6 % of game clicks repeat an earlier in-round click; re-click rate falls 0.66 → 0.15 as unclicked exposures go 0 → 6+ | confirms the round-4 rule; shows round-3 labels can't choose the warm rule (MDW5 = L1 there) | round-3 h2h MDW5 vs L1: null, n 7,347 |
| round 4 input | 87.9 % of x_pred users have game history; lock-in 97 %; MDW5 changes 34.9 % of warm rows vs L1 | ship MDW5; last-minute cold switch (MDW5C) checked: ~0.02 pt either way | AUC on round-4 data: history rule 0.796, LightGBM 0.789, CTR 0.564 |

**The one-line story:** the gain never came from a better model; it came from reading the labels. Within-slate AUC goes
from 0.56 (CTR, the best item statistic) to 0.80 (the user's own history) the moment history exists, and a LightGBM trained
on the same round-4 data lands 0.007 *below* the hand rule. Sources: `phase2/probes/2026-11-15_tanmai-auc-r34/`,
`phase2/probes/2026-11-15_tanmai-r3-realised/`, #149, #150, #162, #166.

## Slide 8. Validation discipline (what we did so the numbers can be trusted)

- **Pre-registration before every run:** 63 CLAIMS lines mention a pre-registration; the bar (≥ 2.5 SE, both user halves,
  no cut with z ≤ −1, ≥ 300 changed rows) was fixed before the data was touched, and it killed candidates (e.g. #165: 74 rows).
- **Append-only claims log:** 272 lines on 14–15 Nov; 115 DONE, 33 DEAD. Nothing is edited after the fact.
- **Independent replication of anything that ships:** the #162 bomb was replicated by three people (Tanmai, Mithil, Luka's
  cloud run) to ±0.1; the round-4 input was profiled three times (Mithil, Nihal, Tanmai) with matching checksums; the final
  zip's last-minute switch was checked twice within 20 minutes (Tanmai, Mithil's agent), with the same finding.
- **Controls, not just gains:** the shuffled-history control (PR #163): give every user someone else's history and the warm-rule
  gain goes from +8.86 to −0.3 on two fresh shuffles, while the history-free part stays at +6.0. The gain is the history.
- **Out-of-sample by construction:** rules were chosen on round-2 labels and tested blind on round-3 labels; the LightGBM
  picker (Mithil) and the EB booster (Adarsh) both passed on round 2 and died on round 3 or the harness, so they didn't ship.
- **Honest misses we say out loud:** lane A's AUC edge over plain CTR was within noise (−0.005 ± 0.003); the "51 %" rationale
  for the final cold switch did not reproduce (0 % on the rows it changes), stake ~0.02 pt.
- **Ship hygiene:** byte-identical pre-flight of the round-4 code against the submitted round-3 picks (400,000 / 400,000);
  forced-failure watchdog test (all 400k rows valid in 7.8 s after a forced exception); canonical-encoding check on the VM.
Sources: CLAIMS.md, #162, #163, #165, #166, Nihal and marsellus lines of 12:50–14:19.

## Not in the pack
The round-2 rank (I did not find it in the repo; whoever has the leaderboard screenshot should add it), and anything from the
Phase-1 recap (slides 1–4), which Anish's draft already covers.
