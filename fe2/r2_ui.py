"""User-item exposure before cutoff: prior impressions / clicks of the same (user,item), days since last such impression.
Columns for va / d6 / ev (ev in pool ev_rowid order)."""
import numpy as np
t = dict(np.load("data/train.npz")); e = dict(np.load("data/eval.npz")); z = np.load("data/r8/pool_r6_rg.npz")
T0 = int(t["e_ts"].min()); D = 86400
rts = t["e_ts"][t["r_ev"]]; nit = np.int64(1 << 22)
key = t["r_user"].astype(np.int64) * nit + t["r_item"]
o = np.lexsort((rts, key)); sk, st, sc = key[o], rts[o], t["r_click"][o].astype(np.int64)
cc = np.r_[0, np.cumsum(sc)]
def feats(users, items, ts, cut):
    C = T0 + cut * D; q = users.astype(np.int64) * nit + items
    a = np.searchsorted(sk, q); b = a + 0
    # b = first index with (key==q and ts>=C) or key>q
    lo = a; hi = np.searchsorted(sk, q, side="right")
    # within [lo,hi) ts sorted; count ts < C
    b = lo + np.array([np.searchsorted(st[l:h], C) for l, h in zip(lo, hi)]) if False else None
    comp = sk.astype(np.float64) * 0  # unused
    return lo, hi
# vectorised: composite key (key, ts) as two-level search via lexsorted pairs
kk = sk * np.int64(1 << 20) + ((st - T0) // 60)  # minutes fit in 20 bits (7d = 10080 min)
def get(users, items, cut):
    C = cut * D // 60; q = users.astype(np.int64) * nit + items
    a = np.searchsorted(kk, q * np.int64(1 << 20)); b = np.searchsorted(kk, q * np.int64(1 << 20) + C)
    n = b - a; c = cc[b] - cc[a]; last = np.where(n > 0, (cut * D - (st[np.maximum(b - 1, 0)] - T0)) / D, 9.)
    return n.astype(np.float32), c.astype(np.float32), last.astype(np.float32)
for n_, rows, cut in (("va", z["va_rowidx"], 4), ("d6", np.load("data/r8/d6/box5_d6_rows.npy"), 6)):
    nimp, nclk, last = get(t["r_user"][rows], t["r_item"][rows], cut)
    for nm, v in (("uiimp", nimp), ("uiclk", nclk), ("uilast", last), ("uinoclk", nimp - nclk)): np.save(f"fe2/cols/{nm}_{n_}.npy", v)
    print(n_, "frac seen before", (nimp > 0).mean(), "mean imp", nimp.mean())
pos = np.searchsorted(np.sort(e["r_rowid"]), z["ev_rowid"]); oe = np.argsort(e["r_rowid"])[pos]
assert (e["r_rowid"][oe] == z["ev_rowid"]).all()
nimp, nclk, last = get(e["r_user"][oe], e["r_item"][oe], 7)
for nm, v in (("uiimp", nimp), ("uiclk", nclk), ("uilast", last), ("uinoclk", nimp - nclk)): np.save(f"fe2/cols/{nm}_ev.npy", v)
print("ev frac seen before", (nimp > 0).mean(), "mean imp", nimp.mean())
