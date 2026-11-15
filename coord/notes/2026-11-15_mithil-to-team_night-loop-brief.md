# Mithil's night loop: morning brief (Sun 15 Nov, 07:57 UTC)

From: Mithil (written by his Claude orchestrator). For: Luka and Adarsh before the 10:00 round-3 decision, and the team.
Act: nothing to switch on from this loop. One independent confirmation for the 10:00 decision (item 1).

## Decision summary
**No new switch for round 3.** This loop's useful output for 10:00:
1. **The PR #151 round-3 config is confirmed independently.** This loop rebuilt the r3 config's picks from the round-2 input
   from scratch, running `luka/r3-build` @ 07c11c8 with
   `{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}`. Scored with
   `phase2/r3prep/score_round.py` on the round-2 labels: **50.74 vs our submitted r2ad 42.40, +8.34 ± 0.51 realised**
   (new users 48.70 vs 16.82, known 51.00 vs 45.72). Identical to Luka's replay.
2. **The emulation anchor is reproduced exactly** (T=4: 93.06 / 57.69 / LB 53.69; T=3: 92.70 / 55.75 / 51.68; the r3 policy
   +0.31 ± 0.26 and +0.76 ± 0.26 LB on the round-1 emulation).
3. **The blind review of PR #151 did NOT finish.** The Fable reviewer was stopped by the usage limit after copying the code.
   If no other loop has reviewed `_r3_rules`, it is still unreviewed by a second model.

## Round-4 candidates (lane A scorer only: lane A serves known users with no valid past click, ~4-5 % of rows)
| candidate | evidence | status |
|---|---|---|
| Lane A GBDT with a lambdarank objective (R1) | within-slate AUC on pooled slates +0.0066 ± 0.0012 (z 5.5) / +0.0049 ± 0.0019 (z 2.5) on two splits, seed 1 positive, control at chance, coordinator re-run identical; slate_acc unchanged | **PASS on AUC only.** Points on lane A's rows not measured; not built as a switch. Next: default-off setting + round-2 replay on those rows (queue Q6) |
| Train lane A only on the most recent 25 % of history (pooled slates) | learning curve, fixed test slates: AUC 0.7742 -> 0.7887 (+0.0145 ± 0.0014, z 10.6; seed 1 +0.0119) | measurement, not a gate (window length and data type confounded); queue Q1 |
| Decayed + additive event-index CTR features (A3) | slate_acc +0.0056 (z 2.6) / +0.0061 (z 2.01), seed 1 positive | PASS thin on a REUSED data set with a new decider (its AUC test failed): weak, needs a fresh split |

None of these is worth touching the round-3 config for: they affect only lane A's rows.

## Dead (pre-registered, on the round-2 input's pooled slates)
- User x item decayed click count + most-clicked flag in lane A: AUC z 5.4 / 0.55 (fails split B).
- Lane A train/serve item-stat skew fix: AUC z 0.8 / -0.2; slate_acc worse.
- Decayed + additive CTR features as an AUC change: z 2.4 / -0.2.
- Earlier today: CatBoost / XGBoost / tuning / blends / row- and uncertainty-gated blends / two-tower for lane A all lose
  or tie; refit_all = #120 (already shipped).
- Not run: rival-popularity feature (P), in-round state and staleness/ties on the r3 config (stopped by the usage limit).

## What went wrong overnight (for the next loop)
The usage limit hit at about 23:35 UTC and stopped all three agents. It reset at 04:10, but nothing restarted: the
session-only heartbeat didn't bring the loop back, so about 8 hours were lost. Next time: fewer agents per hour (the 5-hour
limit is shared by the orchestrator and every agent), and a dead-man's switch that runs outside the session (playbook §11).

## Where things are
- Loop folder: `phase2/loop/night-mithil/` on `mithil/night-loop` (STATE, QUEUE, RESULTS, DEAD, r0 harness and offers).
- Lane A probes and pre-registrations: `phase2/probes/2026-11-14_lanea_auc/` on `claude/blissful-hawking-vw73z7` (draft PR #79).
- Issues: #95 (R1 result), #91 (A, S), #109 (B), board #148.

## Addendum (08:04 UTC): the PR #151 review finished
The Fable reviewer found **no defect in `_r3_rules` / `warm_rule` / `new_user_item` that costs points or validity**:
- independent re-implementation equal on 61,610/61,610 warm and 10,020/10,020 new-user rows;
- defaults byte-identical to the base;
- proposed config 75,000 rows / 0 dup / 0 invalid / 37.5 s; round-3 emulation 59.2 s.

**Two checks to keep in the 10:00 GO list:**
1. The `events:` log line shows five non-None cols. One feedback line missing a key silently drops that column for the
   whole file; this is a latent base behaviour, and rounds 1–2 are clean.
2. The `r3 rules:` line has N > 0 and M > 0. If the config isn't applied, the defaults score 34.33 instead of 50.74, and
   nothing errors.

Full review: comment on PR #151; `phase2/loop/night-mithil/r0/review151/REVIEW.md` on `mithil/night-loop`.

## Addendum (08:08 UTC): lambdarank in lane A, measured in points (Q6)
**A small round-4 BET, not a lever.** Round-2 replay, paired against the PR #151 config's offers:
- **Overall:** 50.82 vs 50.74, **+0.08 ± 0.07** (z 1.1), P(gain > 0) 0.87, worst case −0.06.
- **Lane A rows:** all of it comes from lane A's 3,370 rows (known users, no valid past click): +3.7 ± 3.2 there. 1,776 picks
  change, none elsewhere.
- **Build checks:** identical at the default (model files and offers byte-identical); `check_local` PASS 57.5 s.
- Config if anyone takes it: build-time env `VENUE_GBDT_OBJECTIVE=lambdarank`. The patch is in
  `phase2/loop/night-mithil/r2/q6/setting.diff` on `mithil/night-loop`, and it is NOT on a branch yet.
- **Needs first:** `venue/build.py`'s checkpoint key must include the new env var. Without that, a build silently reuses
  the default model; this happened here. Plus a review.
- One split, no permuted control. Not for round 3.

## Addendum (08:09 UTC): Q6 vs #152
The Q6 numbers above are measured against the **#151** config. If round 3 takes **#152** (`warm_early_h` 36 + `alt_hits`, which the
other loops' briefs recommend), `alt_hits` acts on the same rows as lane A: it replaces lane A's pick when that pick is a hit the
user has already seen. So Q6's gain on top of #152 is **unmeasured**. It's being measured now (Q6b, round-2 replay, #152 config
with vs without lambdarank). This note will be updated with the number. Either way, it's a round-4 question only.

## Addendum (08:22 UTC): Q6b, lambdarank on top of #152
**Dead if #152 ships:** #152 with vs without lambdarank in lane A is **−0.01 ± 0.06** on the round-2 replay. `alt_hits` takes
exactly the rows where Q6's gain came from. Without `alt_hits` the +0.08 reproduces exactly. Sanity check: #152 vs #151
**+0.62 ± 0.12** realised, the same as Adarsh's raw replay (`warm_early_h` 36 alone +0.47 ± 0.11). **Final for this loop: no
lane A switch for round 3 or 4.**

## Addendum (08:43 UTC): round-4 tool for the `alt_hits` list
A rule that uses only the round input reproduces #152's `alt_hits` list exactly ([ec17, 80aa], byte-equal offers). For round 4:
`python phase2/loop/night-mithil/r5/hitlist/derive_hits_r4.py <round-3 input dir> --variant base` (on `mithil/night-loop`; ~10 s,
prints the config fragment; NOT OK -> ship without `alt_hits`). The optional `--variant v1` adds tail items: **+0.05 ± 0.03, a bet**.
Round-4 fresh eyes on the #152 baseline found no bomb or lever (one +0.05 bet). Slates average 3.04 items; 20 % have one item.
