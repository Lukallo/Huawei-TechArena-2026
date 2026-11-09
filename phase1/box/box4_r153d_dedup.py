#!/usr/bin/env python3
"""box4 (Marsellus 03:34): run hattori's R153d taste-drift grid (tools/hattori/r153d_taste_drift.py @ loop-hattori 697d349) with mia's
DEDUPED pool (mode 'cut', box/mia_dedup_check.py @ loop-mia: history entries only from events < C4 or the scored val events, then
np.unique on (u, i, ts)). box1_gridA.py is exec'd with mia's one-line hook after its pool line and registered as module 'box1_gridA'
before the R153d script imports it, so every Rocchio taste in R153d (std / old_tau / rec_tau, gA5 composite, anti10 rebuild) uses
the deduped pool.  BASE=<candidate va npy> ANTI10=<missing path → rebuilt on the deduped pool> python box/box4_r153d_dedup.py <R153D.py> [NPROC]
"""
import sys, types
import numpy as np

C4 = 1737676800
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
nT = len(T["e_ts"]); T_hev = np.repeat(np.arange(nT), np.diff(T["h_off"])); T_hts_ev = T["e_ts"][T_hev]
STATS = []


def pool(cu, ci, ct, hk, cut, scored_ev):          # = mia_dedup_check.pool, mode 'cut', va side
    nh = int(hk.sum()); assert len(hk) == len(T_hev)
    keep_full = (T_hts_ev < cut) | np.isin(T_hev, scored_ev)
    keep = np.r_[keep_full[hk], np.ones(len(cu) - nh, bool)]
    n0 = len(cu); cu, ci, ct = cu[keep], ci[keep], ct[keep]
    k = np.unique(np.stack([cu, ci, ct], 1), axis=0)
    STATS.append(f"pool rows {n0:,} -> history-cut {len(cu):,} -> unique (u,i,ts) {len(k):,}")
    return k[:, 0], k[:, 1], k[:, 2]


GA_POOL = 'ct = np.r_[T["h_ts"][hk], rt[pre & (r_c == 1)]]'
GA_HOOK = GA_POOL + '\ncu, ci, ct = __mia_pool__(cu, ci, ct, hk, C4, r_ev[vri])'
src = open("box/box1_gridA.py").read(); assert src.count(GA_POOL) == 1
src = src.replace(GA_POOL, GA_HOOK)
mod = types.ModuleType("box1_gridA"); mod.__file__ = "box/box1_gridA.py"; mod.__dict__["__mia_pool__"] = pool
exec(compile(src, "box/box1_gridA.py", "exec"), mod.__dict__); sys.modules["box1_gridA"] = mod
print("[box4] box1_gridA loaded with mia 'cut' dedup pool:", *STATS, flush=True)
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
import __main__                                     # exec into the real __main__ so Pool workers can pickle its functions by name
__main__.__dict__["__file__"] = script
exec(compile(open(script).read(), script, "exec"), __main__.__dict__)
