# Fable round 4 (BOMB discoverer): running list (4 Nov, started 12:45 UTC, hand-in 19:30 UTC)

Mission: one new decorrelated scoring lineage (a full family, not a rider) that adds to P5 as a blend member.
Gate: family gate of FABLE_BRIEF3 (`(1-w)*rank(P5) + w*rank(col)`, w by grid on the 3 training folds, 4 event folds x 2
seeds, VAL_DAY=4) plus within-event Spearman vs P5.
Scratch: `scratchpad/f4/` (gate `gate.py`, head harness `h*.py`).

## Harness
- Val-mode training rows without a cache rebuild: the eval-mode cache `data/final_Xtr.npy` (6.59 M rows, 141 cols,
  frames d=1..6, TARGETS=all, K24 SPHFIT WARM config) holds every frame's features as of its own cutoff. Frames d=1..3
  restricted to events before day 4 are exactly the VAL_DAY=4 training set (3.16 M rows). Val features: the matching
  `data/pt2tsf24_Xva.npy` (same 141 columns), mapped to pool `va_rowidx` order.

## Tests

| # | Hypothesis | Test | Number | Verdict |
|---|---|---|---|---|
| 0 | P5 residuals by segment (history length, user impressions, item clicks, delay) | isotonic(P5) vs actual rate per bucket | calibrated everywhere (largest gap i_clk 10-30: 0.0737 vs 0.0683 on 3.7k rows); AUC falls with history length (0.58 empty .. 0.846 full) and delay (0.837 <6 h .. 0.793 48-72 h); has-click AUC 0.676 | no level miscalibration; weak spots are evidence-limited, as the fleet found |
| 1 | Harness check: one LightGBM on the 141 cache columns (frames d1-3, backbone postU_pclick, 800 rounds) | family gate vs P5 | standalone 0.81191, within rho 0.935, global rho 0.972; family +0.000000 (0/8, w 0) | harness works; a production-feature head is fully absorbed (expected) |
| 2 | Rates/history block alone (52 cols: no svd/ft/sph/post/mf/oe columns) | same head | 0.6066, within rho 0.09 | taste is the whole model; a new lineage must bring its own taste basin |
| 3 | **New basin: LightGCN** (Q50 direction, never run): user-item click graph (all clicks < c, incl. warm-up), mean of layers 0-2, embeddings trained by the 10-way slate softmax (train events: click vs its 9 skips; warm-up clicks vs 9 impression-rate companions), Adam, own code `lgcn.py` | raw dot / cos on val rows, within-event AUC (clicked events) and within-event Spearman | K32 L2 0.1, 6 ep: **within 0.776 (cos 0.781)** vs sph_full 0.793; **within rho 0.835 vs P5, 0.826 vs sph_full** (sph_full vs P5 0.904). K16 L2 0.01: 0.734 (overfits); L2 1e-4: 0.713; K16 L2 0.1 NL3 and K32 collapse cases 0.53 | LEAD: near-production taste quality from a different basin, much less correlated |
