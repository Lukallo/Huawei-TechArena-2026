# QUEUE — `## Q<n> [OPEN|RUNNING|PASS|FAIL|BLOCKED: reason] title` (mechanism, probe evidence, bar, code location, leak note)

## Q1 [BLOCKED: superseded] br picks on the fallback paths (Franky F1)
- Mechanism: solution.py:930 `_ro_ranked` returns only the mode-2 re-offer; bestresp's (rival) pick is used only in score_rows. On no-model, model load/score/timeout failure, deadline, or tail rows yielded early, the round-3 rival/tie_decay picks are lost for 2.7-3.6 % of rows.
- Probe evidence: Franky r0 counts (2,027 rows real r2; 2,711 synthetic r3). Value per changed row = r3 vs mode-2 on changed rows (Robin r0: dLB +0.31/+0.76 overall comes from ~3 % changed rows).
- Bar: safety fix, not a lever. Build check: default-off setting `br_on_fallback` (0 = identical picks); with it on, on every fallback path the picks equal the model-path br picks for rows where br has a pick; 75,000 rows, 0 dup, 0 invalid; < 60 s; test_solution.py from a clean path.
- Code: venue/solution/solution.py `_ro_ranked` (~:930). Leak: none (same picks as the main path).
  -> Q1 BLOCKED: superseded 02:30 (round-2 labels: mode 4 rival loses; round-3 config PR #151 doesn't use bestresp). Same bug class re-checked on #151 by Zoro r3.
