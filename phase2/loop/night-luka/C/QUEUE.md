# Area C queue
- [done r1] Q1 day/user splits, Q1c random user split, Q2 sign-flip null, Q3 round-1 sweep, DECISION_RULE v1, score_round_v2.
- [next] Q2b: real tie-break null. Build a config whose picks differ from ref only by a random choice among
  equal missdecay scores (needs a scoring re-implementation; otherwise user-level mixture of two random ref/k6 mixtures).
  Confirms the sign-flip calibration on the real correlation structure.
- [next] Check that the combined k6+altA config is additive on round 2 (it needs a sweep run: 1 config, ~45 s).
- [next] Horizon-aware warm rule idea (k4/m0.2 on day 0 only, ref later): oracle upper bound on round 2 is about
  +0.45 (day-0 gains x 25 % share). This needs a solution.py change (forbidden for us), so hand it to the orchestrator
  as an idea with a round-2-only post-hoc caveat. Don't build it.
- [later] Dry-run the 13:00 procedure end to end on round 2 with v2 (timing).
