"""Context-matched item CTR lift: smoothed item CTR in the same day_type (or time_bucket) before cutoff, minus the item's
overall smoothed CTR. d6 (Sunday rows, Saturday is the only pre-cutoff weekend day) and va / ev."""
import numpy as np
t = dict(np.load("data/train.npz")); e = dict(np.load("data/eval.npz")); z = np.load("data/r8/pool_r6_rg.npz")
T0 = int(t["e_ts"].min()); D = 86400; rev = t["r_ev"]; rts = t["e_ts"][rev]; it = t["r_item"]; y = t["r_click"].astype(float); NI = 50000
rdt = t["e_dt"][rev]; rtb = t["e_tb"][rev]
def sm(m, a=20.):
    i = np.bincount(it[m], minlength=NI); c = np.bincount(it[m], weights=y[m], minlength=NI); g = c.sum() / i.sum()
    return (c + a * g) / (i + a)
def make(cut, items, dt, tb):
    m = rts < T0 + cut * D; base = sm(m); out = {}
    out["ctx_dt"] = np.zeros(len(items)); out["ctx_tb"] = np.zeros(len(items))
    for v in (0, 1):
        k = dt == v
        if (m & (rdt == v)).sum(): out["ctx_dt"][k] = np.log(sm(m & (rdt == v))[items[k]]) - np.log(base[items[k]])
    for v in range(4):
        k = tb == v; out["ctx_tb"][k] = np.log(sm(m & (rtb == v))[items[k]]) - np.log(base[items[k]])
    return out
for n, rows, cut in (("va", z["va_rowidx"], 4), ("d6", np.load("data/r8/d6/box5_d6_rows.npy"), 6)):
    for k, v in make(cut, it[rows], rdt[rows], rtb[rows]).items(): np.save(f"fe2/cols/{k}_{n}.npy", v.astype(np.float32))
pos = np.searchsorted(np.sort(e["r_rowid"]), z["ev_rowid"]); oe = np.argsort(e["r_rowid"])[pos]; ee = e["r_ev"][oe]
for k, v in make(7, e["r_item"][oe], e["e_dt"][ee], e["e_tb"][ee]).items(): np.save(f"fe2/cols/{k}_ev.npy", v.astype(np.float32))
