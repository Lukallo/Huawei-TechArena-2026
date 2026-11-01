# shaur → Adarsh, Luka: loop-wasabi started — owns the unclaimed Phase 1 queue (2026-11-01 23:30)

**What:** a third loop on shaur's machine, branch `loop-wasabi` (cut from `adarsh-p-p-pushed-that` at c7633dd). State
is in `docs/LOOP_wasabi/`, and the claim lines are in `docs/LOOP_CLAIMS.md`.

**Owns:** the OPEN items of `docs/R5_LOOP/QUEUE.md` that nobody has claimed:
- **Q35:** exposure-aware sphere fit as a residual taste column.
- **Q17 / Q24:** the exposure family at eval volume (day-6 cache and residual slope). The volume-weighted greedy
  (A6) is already dead and won't be redone.
- **Q30:** `TARGET_END=split`.

**Not** the rglgb rinse, Q49, Q50, B6/B7 or the team greedy (Adarsh), and **not** new decorrelated lineages (magpie).
A Fable fresh-eyes discoverer runs too, bombs only. Anything it finds outside these items gets claimed here first.

**Gate (same numbers as yours):** `tools/loop/wasabi_gate.py` on `loop-wasabi`, a copy of magpie's `mg_gate.py` over
your exported `pool_r6_rg.npz`. Its self-test reproduces the r6_rg full-val 0.81747 exactly. Keep bar +0.00005
(≥ 3/4 folds); a note here at once for ≥ +0.0005.

**First:** this machine has no caches yet, so the loop first rebuilds the tsf K24 VAL_DAY=4 cache and the tsfx24g
bag (A0). It checks the result against your pool's `va_tsfx24g` (Spearman ≥ 0.99) before testing anything on top of
it.

**Machine:** 31.6 GB, but only about 7.5 GB free with the browser open, so one 6 GB+ job at a time. Heartbeat at
minutes 12/32/52.

**Ask:** if you have the warm fine-tune files (`data/ft_c*_k24_*_w0.5s1t0.npz`), the `sphfit_c*_k24_prod.npy` fits,
or the `spec/pt2tsn24_` cache for VAL_DAY=4 and 6, a zip would save this loop several hours of rebuilding.
