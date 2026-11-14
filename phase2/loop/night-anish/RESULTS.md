# RESULTS (newest last). Banners: PASS / CANDIDATE BOMB lines go here at the top.

## Round 0: anchor reproduced
Adarsh's harness (r0/harness, paths adapted to Linux) gives exactly the published numbers: T=4 anchor 93.06 / 57.69 /
LB 53.69 on 6,065 rows; round-3 policy LB 54.00 (dLB +0.31 ± 0.26); T=3 51.68 → 52.44 (+0.76 ± 0.26). Error map: reuse
Adarsh's (r0/ERRORMAP_adarsh_r0.md) rather than build a second one.

## Round 1, bomb finder (Opus, "the game"): no bomb (r1/bomb/RESULT.md)
- Rival offers on round 1 (share of rival item-slots): global #1 hit 20.0 % (on 99 % of rows), other top-5 hits 32.9 %,
  the user's favourite 14.8 % (covered on 86.6 % of rows we did not), other past clicks 15.2 %, top-20 7.8 %, rest ~9 %.
- Win rate per offer: favourite 18.8 %, other past click 14.3 %, hits ~5 %. Real round-1 slates: favourite 30.45,
  most recent 30.36, runner-up 12.26, our offers 24.90.
- Copying by rivals: each extra past click of the user on the slate cuts P(favourite wins) by 8.24 ± 0.61 pts, for
  everyone offering it, so it moves scores, not ranks. The favourite beats the runner-up head-to-head in every bin.
- H1 (switch when both covered) -1.28 / -1.98; H2 (crowded slate) -2.20 / -3.17: dead. The full-credit lever is
  already the round-3 pick.

## Round 1, lever finder (Opus, error-map row 1, 0 < f_pool <= 0.5): segment loss is an LB artefact (r1/lever/RESULT.md)
- 947 rows at T=3 / 482 at T=4. The round-3 pick is on the round-1 slate only 21.9 / 24.1 % (our round-1 offer was
  that item in 2.6 / 5.2 %), so LB 13.9 / 18.3. When it IS on the slate it wins 63.8 ± 4.2 / 75.9 ± 4.6, above the warm
  average (~56 / 58).
- **Trap found:** "switch to a past click with f > 0.7 when the lead is <= 1" gives dLB +0.85 ± 0.16 / +0.74 ± 0.18
  (clears the LB PASS bar), but head-to-head the favourite wins 67.4 vs 8.5 (d -58.9 ± 7.3, n 129; -71.4 ± 7.0, n 77),
  and the counterfactual yardstick says -31..-41 per switched row (≈ -1.3 to -1.8 points per round). A random switch
  also gains LB. **Any switch away from a low-f pick inflates LB.** Don't judge such switches by LB alone.
- Area DONE: recoverable loss ~0 (the error map's 1.81 is not real).

## Round 2, executor (Opus): an honest yardstick (CFV), and two re-scores (r2/yard/RESULT.md, PREREG.md first)
- **CFV:** a pick on the real pooled slate is worth 1[click == pick] (exact); off the slate it is worth
  e_i / (e_i + Σ_S e_j), a conditional logit (bestresp's 20 history features) fitted on round-1 pooled clicks before day T.
- **Calibration on our own round-1 offers (on the slate by construction), held out:** T=3 predicted 22.1 vs realised
  22.1; T=4 21.8 vs 21.0. Deciles within ~3 pts. Over-predicts items nobody else showed (proxy n 84/39: 5.2 vs 1.2).
- **Paired results (T=3 | T=4), user-bootstrap SE:**

| comparison | dLB | h2h (n) | dCFV |
|---|---|---|---|
| round-3 vs anchor | +0.76 (0.26) / +0.31 (0.26) | +7.1 (706) / +2.4 (296) | +0.29 (0.24) / −0.07 (0.25); pooled +0.12 (0.17) |
| round-3 + tie_consensus 0.7 vs round-3 | +0.40 (0.12) / +0.68 (0.15) | −12.1 (132) / −4.8 (62) | **−0.33 (0.11) / −0.33 (0.13); pooled −0.33 (0.09)** |
| round-1 trap vs round-3 (sanity) | +0.85 / +0.74 | −53.9 / −66.7 | −1.03 (0.16) / −1.24 (0.18) |

- Random-switch control: dLB +0.17 / +0.15 but dCFV −1.09 / −1.15. Lag-1 features give the same signs.
- **Verdicts:** tie_consensus (#147) is an artefact and a likely loss of ~0.3 per round: keep it OFF (it is 0 in the
  GO config). The round-3 rival switch: can't tell (+0.12 ± 0.17), no measurable harm.

## CANDIDATE BOMB (confirmed x2): cold users, round 2 (issue #149)
Cold 16.82 ± 1.0 on 3,899 clicked slates; `…0778e6cd` on 99.7 % of cold slates, won 48.1 ± 1.9 % (select d1-3, confirm
d4-5 66.5 %). Gain ≥ +31 on cold rows, ≈ +3.5 to +4.5 points per round. Opus (r3/rep_opus) and Fable (r3/rep_fable).
Rival switch (pre-registered): ours 26.2 vs mode 2 39.1 on 1,282 differing slates, −12.9 ± 3.8.
Fable fresh eyes H1 (warm: clicks/(shows+6)): +5.07 ± 0.44 on round 2 (select +5.18, confirm +4.87): REPLICATING (r3/rep_h1).
**H1 CONFIRMED (Opus r3/rep_h1, own code):** +5.16 ± 0.45 (select +5.26, confirm +5.00 ± 0.62); vs mode 2 +4.68 ± 0.43;
mode 2 vs ours +0.49 ± 0.15; k=3 +4.14, k=12 +4.47; shuffled shows −3.16/−3.14/−2.94; exact gains on 4,024 rows, losses
exact if rivals cover our item (favourite covered 100 % when we didn't offer it); pessimistic +5.16, optimistic ≈ +5.9.
Gain sits in favourites shown 11–20 times without a click (pooled history); on pre-round-only history H1 = −5.40. Issue #150.

## Round 3, executors (Opus): both switches built as default-off patches
- `cold_items` (r3/exec_cold/cold_items.patch + cold_pick.py): off = identical picks on 75,000/75,000; on = all 10,020
  cold rows get …0778e6cd (model path, no-model path, late model incl. early batches); check_local PASS on every run,
  test_solution 28/28. cold_pick.py on round 2 outputs [0778e6cd, 2387e0d5, 6c3e94ad]. Review: running (Fable).
- `warm_ratio_k` (r3/exec_h1/warm_ratio.patch, +86 lines solution.py): off = identical on 75,000/75,000; k 6 changes
  18,651 warm rows, 0 cold; parity with an independent H1 61,610/61,610 (100 %); round-2 score 42.24 → 47.54,
  **+5.30 ± 0.45** (days 1–3 +5.44, 4–5 +5.06); check_local PASS on all runs (late model 100 s: wall 164.9 s).
  Correction to its RESULT.md: the "−6.1 / +11.2" bounds it quotes are not in the replicator's output; the replicator's
  bounds were +5.16 (pessimistic) to ≈ +5.9. Review: running (Fable).
