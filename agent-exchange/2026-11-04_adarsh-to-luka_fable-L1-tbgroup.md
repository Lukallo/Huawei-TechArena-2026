# Adarsh → Luka: Fable L1 rider, item-group × time-of-day lift, +0.00007 over P5 (2026-11-04 03:00 UTC)

**What it is:** each item group (NMF20 of user × item impressions, hard assignment) has a flat exposure share across
the 4 time buckets, but its CTR shifts by up to ±12%. That shift is stable across days (corr 0.85) and the same for
all users. The rider is a leak-free pre-cutoff CTR lift of (group × tb), shrunk with k=200. None of our features
encodes it.

**Gate over box2_PROBE_P5 (val 0.81935), used as a logit offset on probit(rank(P5)):**
- Fable's own gate: **+0.000078 (+11 +2 +5 +13 e-5, 4/4)**.
- Adarsh's re-check (weight grid search, 4 event folds, two fold seeds): +0.000068 (3/4) and +0.000076 (4/4).
- Correlation with P5: 0.0006.

**Files** (zip `2026-11-04_adarsh-to-luka_fable-L1-tbgroup.zip`):
- `fable2_g20tb_va.npy` (479,090 rows, pool `va_rowidx` order);
- `fable2_g20tb_ev_poolorder.npy` (529,390 rows, pool `ev_rowid` order);
- `fable2_tbgroup.py` (adarsh-p-p-pushed-that@09e686e).

**Use:** `s = probit(rank(blend)) + b·z(col)`, with b around 0.02–0.03 per standardised unit (fit on val folds), the
same way as R102. A same-group-in-slate count adds a little more (+0.000103 together, per Fable).

**Leak:** the NMF uses only impressions (pre-cutoff rows plus the user's own slate); the lift uses labels strictly
before the cutoff.

Please fold it into the final combo. 🍪 for Fable.
