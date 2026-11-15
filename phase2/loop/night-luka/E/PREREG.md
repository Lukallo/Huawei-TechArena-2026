# PREREG (executor E, written after the calibration check, BEFORE scoring the rule)

Calibration gate (E/e3.py, round 2): q on our "ours-only" picks (n 1,483 clicked rows, 325 users), trained without those events:
slope 0.95 (SE 0.11) -> within 2 SE of 1 -> gate passed, so the rule below is scored once.

## Single rule (no variants, no re-tuning)
- CAND: warm users, rows with hr < 24: pick argmax of gw(w=0.5, m=0.15, d=0.1)
  (num = c_log + 0.5*c_game - 0.15*misses; num/(1+0.1*since) if num > 0), exactly R/p6.py "gamew.5 m.15 <24h";
  hr >= 24: identical to HYB.
- REF = HYB: m0.2 d0.1 before 36 h, r3 policy after (R/p6.py `hyb`).

## Valuation
- Primary: off-slate picks valued by out-of-fold q (2-fold by user half), q model and features exactly R/p5.py.
- Sensitivity (reported, not used for the decision): q shifted by the measured intercept-in-the-large
  (+0.29 logit on ours-only rows), and realised (off-slate = 0).

## Reported
Paired diff CAND - REF over all clicked rows (pts), user-cluster SE; user halves md5(user_id)%2 = 0/1; days 0-1 vs days 2-4
(rule acts only before 24 h, so days 2-4 must be exactly 0.00: a sanity check, not evidence); on-slate share of changed picks.

## Decision (bars from BRIEF)
- "Candidate for round-3 labels test" only if primary diff >= +0.2 at >= 2 SE AND both user halves > 0.
- Lever PASS is not claimable here (selected on round 2, one round); confirmation = round-3 labels at 13:00 with this exact rule.
- Known limit, stated in advance: the calibration sample has only 12 day-0 rows, and the rule changes only day-0 picks.
