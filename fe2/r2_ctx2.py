"""Variants: ctx_tb50 (item CTR lift in same time_bucket, prior strength 50); utb = user's event click-rate lift in the same
time_bucket vs the user's overall (pre-cutoff events only, smoothed); itbpop = item impression-share lift in the bucket."""
import numpy as np
t = dict(np.load("data/train.npz")); e = dict(np.load("data/eval.npz")); z = np.load("data/r8/pool_r6_rg.npz")
T0 = int(t["e_ts"].min()); D = 86400; rev = t["r_ev"]; rts = t["e_ts"][rev]; it = t["r_item"]; y = t["r_click"].astype(float); NI = 50000; NU = 54456
rtb = t["e_tb"][rev]; evc = np.bincount(rev, weights=y, minlength=len(t["e_ts"])); eu = t["e_user"]; etb = t["e_tb"]; ets = t["e_ts"]
def sm(m, a):
    i = np.bincount(it[m], minlength=NI); c = np.bincount(it[m], weights=y[m], minlength=NI); g = c.sum() / i.sum(); return (c + a * g) / (i + a), i
def make(cut, users, items, tb):
    C = T0 + cut * D; m = rts < C; b, ib = sm(m, 50.); out = {k: np.zeros(len(items)) for k in ("ctx_tb50", "utb", "itbpop")}
    em = ets < C; ue = np.bincount(eu[em], minlength=NU); uc = np.bincount(eu[em], weights=evc[em], minlength=NU); g = uc.sum() / ue.sum()
    ur = (uc + 5 * g) / (ue + 5)
    for v in range(4):
        k = tb == v; s, iv = sm(m & (rtb == v), 50.); out["ctx_tb50"][k] = np.log(s[items[k]]) - np.log(b[items[k]])
        out["itbpop"][k] = np.log((iv[items[k]] + 1) / (ib[items[k]] + 4))
        ev = em & (etb == v); ue2 = np.bincount(eu[ev], minlength=NU); uc2 = np.bincount(eu[ev], weights=evc[ev], minlength=NU)
        out["utb"][k] = np.log((uc2[users[k]] + 5 * ur[users[k]]) / (ue2[users[k]] + 5)) - np.log(ur[users[k]])
    return out
for n, rows, cut in (("va", z["va_rowidx"], 4), ("d6", np.load("data/r8/d6/box5_d6_rows.npy"), 6)):
    for k, v in make(cut, t["r_user"][rows], it[rows], rtb[rows]).items(): np.save(f"fe2/cols/{k}_{n}.npy", v.astype(np.float32))
pos = np.searchsorted(np.sort(e["r_rowid"]), z["ev_rowid"]); oe = np.argsort(e["r_rowid"])[pos]; ee = e["r_ev"][oe]
for k, v in make(7, e["r_user"][oe], e["r_item"][oe], e["e_tb"][ee]).items(): np.save(f"fe2/cols/{k}_ev.npy", v.astype(np.float32))
