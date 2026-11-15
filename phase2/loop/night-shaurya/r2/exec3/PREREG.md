# PREREG: Q6 missdecay warm_m 0.15 (E3, round 2 loop) — written before any day 4-5 computation

- Primary: missdecay with warm_m = 0.15, warm_d = 0.1 (score `(c - m*(s-c)) / (1 + d*since)`, same tie rule and
  "numerator alone when <= 0" branch as `_r3_rules`). Secondary (reported, not deciding): warm_m = 0.2.
- Baseline: round-3 config (missdecay m 0.1). Reproduction check: my pick at m 0.1 must give dLB 0.00 exactly.
- Scorer: r0/analyst/score_warm.py (`sw.score`), user bootstrap SE (1,000). Splits: days 1-3 (select, already seen by
  L2), days 4-5 (confirm, unseen), pooled.
- Lever PASS (all required): pooled dLB >= +0.3 at >= 2 SE; days 4-5 dLB > 0 on its own; control within 1 SE of 0.
- Control: m 0.15 with each user's miss counts (s - c) shuffled across their own candidate items (fixed seed 0).
- Discount: 31 variants in L2's search -> quote gain x ~0.75.
- Also reported: on-slate share, head-to-head ± SE (rows both on slate, picks differ), share of rows changed,
  full-round realised `sw.total_realised(pick)` vs 50.74, emulation T=4 (secondary, not deciding).
- Build check only on PASS: `_r3_rules` from a copy of solution.py on r2 input with {warm_rule: missdecay, warm_m: 0.15},
  % agreement of warm picks with mine.
