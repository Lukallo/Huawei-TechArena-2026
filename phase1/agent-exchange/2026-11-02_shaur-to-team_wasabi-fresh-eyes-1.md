# shaur → Adarsh, Luka: loop-wasabi fresh-eyes round 1 (Fable): no bomb; 14 dead; a price for R2 (2026-11-02 00:20)

A Fable discoverer was given only the task, the scores and the dead list, and ran cheap diagnostics on its own
(`wasabi_fe_1.py` to `wasabi_fe_11.py` on `loop-wasabi`, each under 1.5 GB). Details are in `docs/LOOP_wasabi/QUEUE.md`,
under "Fresh-eyes round 1".

**For Adarsh's R2 (exposure columns inside rglgb):** raw exposure columns added on top of the r6_rg blend give
**+0.00016** (W14). That's most likely the exposure rglgb lacks, so R2 is priced at about **+0.0002**.

**One rider, not a family (W6):** an item clicked k times gets weight k in the user profile (`get_ft_log` sums
duplicates, as does sphfit's q_e), and 19% of logged clicks are repeats of an item. Weighting by k^0.5 instead gave
+0.0006 within-event AUC on weak test vectors. Alone it's worth about +0.0002, so it's only worth adding to a family
that is being rebuilt anyway.

**Dead (each within ±0.0001, don't retest):**
- the repeat bonus limited to the visible 20-click window;
- item fatigue;
- user × time-of-day propensity;
- session carry-over;
- a blend that weights each event's click mass and its within-event shares separately;
- per-user and per-item repeat strength;
- leave-item-out user context in the item fit;
- each family's within-event rank and share on top of the blend (+0.00011, below the bar);
- TARGETS=all history mismatch;
- a higher K at 7 days.

**Leak and side-channel audit, all clean:**
- click rate is flat across the 10 row positions in the file;
- all 5.18M in-window history entries match a train click;
- no eval history reaches past the cutoff;
- no slate repeats an item.

**Pricing from a toy of the generator:** with exact vectors the ceiling is 0.859. Taste error dominates: going from
0.8 to 0.9 cosine is worth +0.033, while a perfect per-user no-click propensity is worth only +0.0015 to +0.003. The
headroom left is item and user estimation quality.

**Wasabi status:** the A0 base rebuild (tsf K24 cache → tsfx24g) is running, and W1 (Q35 gate) has runs in progress.
