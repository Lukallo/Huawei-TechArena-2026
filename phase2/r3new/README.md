# Round 3 new-model work (Luka's laptop, 15 Nov). Work in progress, pushed as it lands.
- `ref_sasrec/`: the organisers' reference SASRec-lite starter (from sasrec-lite-starter.zip), unmodified.
- `sasA/`: SASRec-lite vs our re-offer policy (r3b) on round-1 labels (round 1 = the logging-only analogue), hybrids.
- `sasB/`: a context-aware SASRec variant with re-offer features (time-split on round-3 feedback + round-1 labels).
- `sasD/`: speed-up to fit 240 s at round-3 scale (400k rows, 2M events).
- `diagC/`: round-3 diagnostics. No time-of-day/weekday context (item × time dispersion 1.04 after the global trend); click rate
  decays steeply from the window start (event click rate 39 % → 15 % → 7 % → ~2 % per 4 h); ~5 clicks per user.
