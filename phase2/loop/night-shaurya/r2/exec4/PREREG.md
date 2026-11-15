# E4 / Q7 pre-registration (written before any day 4-5 number was computed)

## Rules under test (exactly Fable's code, r2/fresh/tests.py + tests2.py)
- Table: `build_table(cap=(6,6,6), clicked_only=False)`: over every history event with t >= R1 = T0_hist + 3 days
  (round-1 events; T0_hist = first history event), for each displayed item (click appended) whose user-state
  before the event has c > 0, key = (min(c,6), min(s-c,6), min(since,6)); N[key] += 1, K[key] += clicked.
  Rate = (K + 20*p0) / (N + 20), p0 = sum K / sum N, rounded to 4 dp.
- PRIMARY ("H2 table cap=(6,6,6) a=20 clicked_only=False", all candidates): argmax over valid past clicks of
  (rate, missdecay score, last-click index).
- SECONDARY ("H2 table all-events top3"): same rate, argmax only among missdecay's top-3 valid past clicks; rows
  with < 2 candidates keep missdecay.
- CONTROL: primary, but in each row the candidates' full state keys (rate, ms, lj) are permuted at random across
  that row's own valid past clicks (rng seed 0, fixed per row order).
- Variants tried by Fable on days 1-3: ~30. Discount: quote ~70 % of the pooled gain.

## Bar (lever PASS), on the primary
- dLB >= +0.3 pooled at >= 2 SE (user bootstrap, B=1000);
- dLB > 0 on days 4-5 alone (its z reported);
- control within 1 SE of 0 (literal clause). Note written in advance: a random reorder of past clicks is expected
  to be clearly NEGATIVE (uniform pick on >=3-candidate rows ~27 vs 32). If so, I report the literal clause as
  failed but read a negative control as "no artefactual gain"; the orchestrator decides. A POSITIVE control
  (> +1 SE) kills the lever.
- Safety: LB not negative on either split.

## Reported, not deciding
- dLB, on-slate, head-to-head, share changed per split; `sw.total_realised` vs 50.74.
- (a) dLB by time since round start: 0-36 h vs 36 h+, T0 = min x_pred timestamp.
- (b) #152 rule = missdecay m=0.2 if t < T0+36h else m=0.1. Report: #152 vs missdecay; table vs #152 (paired);
  combined C1 = table with #152's score as the tie-break; combined C2 = #152 for t < T0+36h, table after;
  C1, C2 vs #152 (paired).
