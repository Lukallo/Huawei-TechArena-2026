#!/usr/bin/env python3
"""G5 group click-share columns as an EXTRA expo npz for the L15 head (mg_l15_driver.sh EXPO_EXTRA), same layout as
mg_l28_expoB.py: Ftr / Ate aligned with the production cache rows (Rtr = {PRE}Rtr.npy, Rte = {PRE}Rva.npy | final_Rev.npy),
training block d computed as of its own cutoff c_d = T0 + d days, the test block as of C4 (val) / C7 (final).
Columns: box/box3_g5.py g5_cols (groups = k-means K20 on the exposure SVD at each cutoff; click shares from clicks < cutoff).

  MODE=val|final CACHE=<cache dir> [PRE=v_] OUT=<path.npz> [DATA_DIR=data] [G6=1] [MERGE=expoB.npz] [VAL_DAY=4] python box/box3_g5_extra.py
G6=1: the batch-9 column set (exposure K10/20/40/80 + L1 taste K32/128/512 click shares) instead of G5.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box3_g5 import g5_cols, g6_cols  # noqa: E402
COLS = g6_cols if os.environ.get("G6") == "1" else g5_cols

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
DAY, T0 = 86400, 1737331200
MODE = os.environ.get("MODE", "val"); assert MODE in ("val", "final"), MODE
CACHE = os.environ["CACHE"]; PRE = os.environ.get("PRE", "v_") if MODE == "val" else "final_"
OUT = os.environ["OUT"]; D = os.environ.get("DATA_DIR", "data")
VD = int(os.environ.get("VAL_DAY", 4))   # val cutoff day (4 = the house split; box5 has a day-6 cache)
NTR_DAYS = VD - 1 if MODE == "val" else 6; END_TR = T0 + (VD if MODE == "val" else 7) * DAY
T = dict(np.load(f"{D}/train.npz")); E = dict(np.load(f"{D}/eval.npz"))
r_ts = T["e_ts"][T["r_ev"]]

Rtr = np.load(f"{CACHE}/{PRE}Rtr.npy").astype(np.int64)
if MODE == "val":
    Rte = np.load(f"{CACHE}/{PRE}Rva.npy").astype(np.int64); S_te = T
else:
    Rte = np.load(f"{CACHE}/final_Rev.npy").astype(np.int64); S_te = E
    assert E["e_ts"].min() >= END_TR and r_ts.max() < END_TR
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR_DAYS + 1)) and (starts % 10 == 0).all(), "cache blocks"
say(f"{MODE}: train rows {len(Rtr):,} blocks {[(d, int((blk == d).sum())) for d in range(1, NTR_DAYS + 1)]}, test {len(Rte):,}")


def cols(c, rows, S):
    ev = S["r_ev"][rows]; assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "rows not in 10-row events"
    assert (S["e_ts"][ev] >= c).all(), "a target event lies before its cutoff"
    return COLS(c, S["r_user"][rows], S["r_item"][rows], ev, T, E)


NAMES = None; Ftr = None
for d in range(1, NTR_DAYS + 1):
    m = np.flatnonzero(blk == d); F = cols(T0 + d * DAY, Rtr[m], T)
    if NAMES is None:
        NAMES = list(F); Ftr = np.zeros((len(Rtr), len(NAMES)), np.float32)
    Ftr[m] = np.column_stack([F[n] for n in NAMES]); say(f"  block {d} done")
F = cols(END_TR, Rte, S_te); Ate = np.column_stack([F[n] for n in NAMES]).astype(np.float32)
assert np.isfinite(Ftr).all() and np.isfinite(Ate).all()
for j, n in enumerate(NAMES):
    say(f"  {n:12s} train mean {Ftr[:, j].mean():+.4f} sd {Ftr[:, j].std():.4f} | test mean {Ate[:, j].mean():+.4f} sd {Ate[:, j].std():.4f}")
MERGE = os.environ.get("MERGE", "")   # e.g. the L28 expoB_{mode}.npz: its columns are kept, G5's appended (one EXPO_EXTRA)
if MERGE:
    zb = np.load(MERGE)
    assert str(zb["mode"]) == MODE and np.array_equal(zb["Rtr"], Rtr) and np.array_equal(zb["Rte"], Rte), "MERGE rows differ"
    Ftr = np.hstack([zb["Ftr"], Ftr]); Ate = np.hstack([zb["Ate"], Ate]); NAMES = [str(x) for x in zb["names"]] + NAMES
    say(f"merged {MERGE}: {Ftr.shape[1]} columns")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); tmp = OUT + ".tmp.npz"
np.savez(tmp, Ftr=Ftr, Ate=Ate, names=np.array(NAMES), Rtr=Rtr, Rte=Rte, mode=MODE,
         cuts=np.array([T0 + d * DAY for d in range(1, NTR_DAYS + 2)], np.int64))
os.replace(tmp, OUT); say(f"G5X_OK wrote {OUT}: {NAMES}")
