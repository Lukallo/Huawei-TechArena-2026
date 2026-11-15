# RESULTS (newest last)

<!-- banners: PASS / CANDIDATE BOMB lines go here -->

## r0 lever finder (L1), 01:5x UTC: 0 of 3 hypotheses reach the probe bar
Baseline reproduced: missdecay LB 50.79 on 18,521 warm rows (on-slate 99.72 %); 74.4 % of its picks = our submitted r2 item (LB bias toward the status quo). Gap growth +0.22 ± 0.18 (head-to-head 39.1 vs 27.2, n 552) -> Q5 as a bet check; due-now, item re-click curve, rival-still-offering DEAD. 19 variants; random control -2.53 ± 0.33. Details: r0/lever/IDEAS.md.

## r0 analyst: anchors exact; warm-row error map
Emulation T=4: 93.06 / 53.69 (exact). Round-3 config on round-2 labels: **50.74 exact** = warm 44.79 (29,271 rows, hit 51.92) + new users 5.60 (prev_round, hit 48.70) + known users without a valid past click 0.36 (764 rows, r2riv picks). Shared scorer `r0/analyst/score_warm.py`. Error map (ERRORMAP.md): warm hit 51.92 vs oracle 90.11; the biggest row is "≥ 3 of the user's valid past clicks on the slate" (36.4 % of clicked rows, hit 32.4 vs 91.9; a uniform pick gets 27.2) = 21.65 points; ties 10.47 (Mithil's area); 8.5 % of clicked rows are won by a non-past item. The emulation ranks missdecay backwards (−4.2 vs most-clicked; round 2 +4.88): decide warm rules on round 2.

## r0 E1: Q1–Q3 all FAIL on round 2 (head-to-head negative too, so not an off-slate artefact)
Q1 repeatq −11.24 ± 0.58; Q2 markov −11.21 ± 0.54; Q3 borda −2.32 ± 0.30 (pooled warm-row points; select and confirm agree). Controls all worse still. 6 variants. No code built.

## BLOCKED 01:55-06:20 UTC: account usage limit (HTTP 429, "5-hour limit")
All three round-1 agents stopped at ~01:55; heartbeats queued; the keep-awake and AC held. Resumed the same agents at 06:31 (work saved), one tick, not the backlog (playbook §11). About 4.5 h of the night lost: the brief reports round 0 + round 1 only.

## r1 B1 bomb finder: no bomb (12 variants)
Row position, first session, top-two rotation, decayed favourites all lose (dLB −0.09 to −3.99, head-to-head ≤ 0). The in-round repeat (59.1 % vs 50.6 %) is real but needs in-round feedback. Details r1/bomb/IDEAS.md.

## r1 E2: Q4 and Q5 FAIL on the confirm split (Q5 bet did not hold: P>0 = 0.30)
## r1 L2: 3 choice-model ideas FAIL; the probe bar is cleared only by missdecay warm_m 0.15 (+0.74 ± 0.23 on days 1-3) -> Q6

## r2 E3: Q6 FAIL; independent replication of #152
Global warm_m 0.15: days 1-3 +0.74 ± 0.23, days 4-5 +0.10 ± 0.29 (confirm FAIL), pooled +0.51 ± 0.22. Diagnostic: m 0.2 0-36 h +1.57 ± 0.34, after -0.16 ± 0.33. #152 rule vs r3 config +0.54 ± 0.11 (4.8 SE), realised 51.21. Global m vs #152 -0.04 ± 0.19. Posted on #152 and the board.

## r2 Fable fresh eyes: no bomb; the calibrated table clears the probe bar (+0.89 ± 0.38, days 1-3) -> Q7 (E4 confirming on days 4-5)
Replay bias noted again: missdecay is 99.7 % on-slate, so off-slate = loss penalises every challenger.

## r2 E4: Q7 FAIL (confirm −1.43 ± 0.52); third time the day split = round clock

## r3 L3: post-36 h warm rule, 0 at the probe bar (26 variants; random top-2 control -13.6 ± 0.84). User-half hash for confirmers: int(md5(user_id),16) % 2.

## r3 B2: no bomb; round 4: keep #152. #1 favourite wins at every k (88 / 53.7 / 36.7 / 27.3 %); #2 loses. Crowding may cut everyone's warm hit ~53 -> ~47 (extrapolated).
