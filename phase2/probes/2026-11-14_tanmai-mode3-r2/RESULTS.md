# Result (pre-registered, PREREG.md committed before the round-2 labels existed)

**FAIL for both.** On the real round-2 labels (labels sha256 matches the organiser file; 29,269 clicked slates with a valid past click), vs mode 2:
- tie_decay (TD): -0.0015 +- 0.0012 (z -1.3), positive on 1/5 days; head-to-head both on slate M2 0.326 vs TD 0.257 (n 631).
- full mode 3: +0.0002 +- 0.0018 (z 0.1), positive on 3/5 days.
- control (random tie-break): -0.0247 +- 0.0029 (z -8.5): tie-breaks still matter; most-recent is the better one.

The round-2 simulation gain (+0.0054 +- 0.0021 on round-1 labels) did not replicate on real round-2 slates. No evidence to keep tie_decay on. Raw output: run_out.txt.
