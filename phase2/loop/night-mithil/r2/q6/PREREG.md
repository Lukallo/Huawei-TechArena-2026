# Q6 PREREG: R1 lambdarank in lane A -> points on the round-2 replay (written 2026-11-15 ~08:00 UTC, before any run)

## Change under test
A copy of the round-3 code (night-mithil worktree; venue/, phase2/offer/, toolkit/ identical to luka/r3-build @ 07c11c8
for those paths) gets one default-off setting: `OfferModel(gbdt_objective="binary"|"lambdarank")`, build-time env
`VENUE_GBDT_OBJECTIVE`. Default = "binary" = today's code path, not stored in cfg (byte-identical model).
"lambdarank" = R1 exactly as laneR_rank.py: same features / rows / time split; only events with exactly one click and
>= 2 rows become groups (train and early-stop); LightGBM lambdarank, early stopping on ndcg@1; scoring = sigmoid(raw
rank score) (task "binary" at inference, order-preserving). Seed 0, n_seeds as the build uses. One variant only (no tuning).

## Arms (both built from /home/user/ta/data/r2in, round-3 config
{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"})
- REF: r0/analyst/r3_offers_r2.csv (50.74). Default build of my copy must reproduce it byte-identical (sanity gate;
  if not identical, report and compare against my own default build instead, saying so).
- R1: same build with VENUE_GBDT_OBJECTIVE=lambdarank.

## Measurement
phase2/r3prep/score_round.py on phase-2-round-2-labels.csv: realised score of both files, paired diff with user
bootstrap SE (400 reps, seed 0). Plus the same paired diff restricted to lane A rows = rows whose pick comes from lane A
in the solution's own path: model-scored rows whose re-offer / r3-rule key (Solver.ro_key) is None (no valid past click,
not a new-user prev_round row), recorded by a passive test hook (`_test_hook.py`, ranked() returns `out` unchanged), with
cold_k / alt_hits off as in the config. Points on lane A rows reported both as the contribution to the overall score
(official scale) and as hit rate within those rows. Also: rows whose pick changed, 75,000 rows / 0 dup / 0 invalid, wall.

## Bar (playbook 8, fixed now)
- Lever PASS: overall dLB >= +0.30 at >= 2 SE (paired vs REF, user bootstrap).
- Otherwise: a BET, reported with gain, SE, P(gain > 0) (normal approx), worst plausible case (gain - 2 SE).
- Expectation: lane A serves ~4-5 % of rows, so a PASS is unlikely; a negative overall at >= 2 SE = DEAD for round 3.
- Single-split replay: no second split exists on round-2 labels; a pass here would still need the emulation split.
