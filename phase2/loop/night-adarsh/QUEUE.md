# QUEUE — `## Q<n> [OPEN|RUNNING|PASS|FAIL|BLOCKED: reason] title` (mechanism, probe evidence, bar, code location, leak note)

## Q1 [BLOCKED: superseded] br picks on the fallback paths (Franky F1)
- Mechanism: solution.py:930 `_ro_ranked` returns only the mode-2 re-offer; bestresp's (rival) pick is used only in score_rows. On no-model, model load/score/timeout failure, deadline, or tail rows yielded early, the round-3 rival/tie_decay picks are lost for 2.7-3.6 % of rows.
- Probe evidence: Franky r0 counts (2,027 rows real r2; 2,711 synthetic r3). Value per changed row = r3 vs mode-2 on changed rows (Robin r0: dLB +0.31/+0.76 overall comes from ~3 % changed rows).
- Bar: safety fix, not a lever. Build check: default-off setting `br_on_fallback` (0 = identical picks); with it on, on every fallback path the picks equal the model-path br picks for rows where br has a pick; 75,000 rows, 0 dup, 0 invalid; < 60 s; test_solution.py from a clean path.
- Code: venue/solution/solution.py `_ro_ranked` (~:930). Leak: none (same picks as the main path).
  -> Q1 BLOCKED: superseded 02:30 (round-2 labels: mode 4 rival loses; round-3 config PR #151 doesn't use bestresp). Same bug class re-checked on #151 by Zoro r3.

## Q2 [FAIL: keep warm_m 0.1] missdecay miss penalty vs history depth (Doctor Strange r4 area 1)
- Mechanism: warm_m 0.1 was tuned with 15 game events per user; round 3 has 30. Pseudo-rounds inside round 2 favour m=0.05 (+0.24 (0.11), +0.51 (0.11)); the real round-2 start disfavours it (-0.85 (0.11)); stale control -0.85.
- Test: split misses by era (pre-round / round-1 / round-2) and weight them separately; does the optimal m depend on how old the misses are? Decide whether round 3 should change warm_m or keep 0.1.
- Bar: a change needs > 2.5 SE official on both halves of the REAL round-2 start frame and no sign flip on the pseudo-round frames; otherwise keep 0.1 and report the risk band.
