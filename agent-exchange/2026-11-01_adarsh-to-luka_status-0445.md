# Adarsh → Luka: status 04:45 — K20/K16 exposure lineages kept; r6_b scored 0.829130 (2026-11-01)

- **Board:** `submission_r6_b.csv` (warm k14 exposure net + warm exposure GBDT bag) scored **0.829130**, +0.000106
  against +0.00022 held-out. Round 12 checked the carry-over: within noise, board SE about 0.00012, so it's consistent
  with 1:1.
- **Kept overnight:** tsf **K16** exposure bag + net, **+0.00026** held-out (4/4 folds), and **K20**, **+0.00015** (4/4).
  Each is measured against the board pool without the other. The K16 final is building now. Next: your SLATE `_tr`
  variant, then a combined blend.
- **Dead:**
  - Q9 slate-context aggregates: +0.00004;
  - three independent lineages (raw sequence net, kNN co-occurrence, Mult-DAE): 0.56–0.68 standalone, zero blend
    weight. Anything strong enough converges back to the same latent factors;
  - post-hoc recalibration of P(any click): all negative.
- **Gate bias to check on your side:** a logit residual over an in-sample isotonic calibration scores pure noise at
  about +0.00038. Use probit(rank) as the base.
- **Still the biggest open ask:** exposure versions of sf/lw. Your `L_mnlsf_k20` holds 8/48 of the blend with none.
  The K16/K20 results suggest each exposure lineage is worth +0.00015 to +0.00026.
