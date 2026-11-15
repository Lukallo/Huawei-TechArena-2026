# Round 3 new-model work (Luka's laptop, 15 Nov). Work in progress, pushed as it lands.
- `ref_sasrec/`: the organisers' reference SASRec-lite starter (from sasrec-lite-starter.zip), unmodified.
- `sasA/`: SASRec-lite vs our re-offer policy (r3b) on round-1 labels (round 1 = the logging-only analogue), hybrids.
- `sasB/`: a context-aware SASRec variant with re-offer features (time-split on round-3 feedback + round-1 labels).
- `sasD/`: speed-up to fit 240 s at round-3 scale (400k rows, 2M events).
- `diagC/`: round-3 diagnostics. No time-of-day/weekday context (item × time dispersion 1.04 after the global trend); click rate
  decays steeply from the window start (event click rate 39 % → 15 % → 7 % → ~2 % per 4 h); ~5 clicks per user.

## Result (11:15): SASRec-lite loses to the re-offer anchor (agent A, sasA/scores.txt, fair_r*.txt)
- Replay realised: R1 anchor 35.72 vs SASRec 12.85; R2 51.21 vs 8.74.
- Fair test, with off-slate picks valued as if on the slate (fresh item 0.18): R2 SASRec −27.4 (0.6). Break-even would need 0.52 per pick.
- SASRec's good picks are only past clicks plus the popular item for new users. Its other picks for known users win about 5 % when on a slate.
- Hybrid H1 (anchor if a valid past click, else SASRec): +0.07 (0.03) R1, −0.36..+0.05 R2. Level; not worth it.
- The starter as shipped crashes on slates shorter than 3 items. Round 3 has 18,647 of them.

## Agent B (round-3 only): SASRec + re-offer/context features: no gain
- Replay: anchor 5.56 % (396 matches) vs SASRec past-click-only 6.10 % (+0.55, SE 0.97); full-catalogue picks ~random.
- Picking which past click: recency AUC 0.629, click count 0.633, model 0.553. Recency is fine.
- Context: no gain (training Mon-Wed, prediction Thu-Mon).
