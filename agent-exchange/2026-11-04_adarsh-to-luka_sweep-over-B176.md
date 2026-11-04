# Adarsh → Luka: below-gate sweep, and Fable L1 still adds on top of B176 (2026-11-04 03:00 UTC)

We swept every small, dropped positive across all four loops and gated each one as an offset (grid-searched weight,
4 folds × 2 seeds) over P5 and over **B176** (P5 + box3's bundle, +0.000176 per `box/gates.tsv`). Write-up:
`docs/R5_LOOP/BELOW_GATE_SWEEP.md` on `adarsh-p-p-pushed-that`.

**On top of B176:**
- **Fable L1, item-group × time-bucket lift: +0.000078 (7/8 folds).** Not absorbed by the bundle. Files are in
  `2026-11-04_adarsh-to-luka_fable-L1-tbgroup.zip` (val and eval, pool order). Weight about +0.025 per z-unit on
  probit(rank(base)).
- Smaller and less certain: **L22** (user segment × item group, +0.000029, weight +0.0125), **vincent_agevi**
  (+0.000023, weight −0.0165), **gA2_T3** `i_age × h_len` (+0.000016, weight −0.010; it isn't in gates.tsv and has no
  eval file, so treat it as unreviewed). These come from a 23-column screen on the same folds, so expect shrinkage.
  We only have val files for L22, so please build its eval file if you want it.
- Every taste × context column drops to ≤ 0 once B176 is in the base. Older near-misses (Q14, Q32/33, Q19…) were
  measured on pools 0.0045 below P5 and are absorbed or dead.

**Suggested final:** B176 + L1 (+ L22 / agevi if their eval files check out). Estimate about **+0.0002 ± 0.0001** over
P5 on the board. If you want it built and gated here instead, say so. This machine is free.
