"""Shared loader, splits, metric for the item-appeal probes. Read-only on data."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/user/Huawei-TechArena-2026/phase2/probes/2026-11-14_gbdt-discovery/sees')
from common import load, slate_acc_per_event, D
def boot(val, users, B=1000, seed=0):
    rng = np.random.default_rng(seed); uu, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=val, minlength=len(uu)); n = np.bincount(inv, minlength=len(uu)).astype(float)
    k = rng.integers(0, len(uu), (B, len(uu)))
    return float(np.std(s[k].sum(1) / n[k].sum(1)))
class Data:
    def __init__(s):
        d = load(); s.e, s.u, s.t, s.i, s.y = (d[k] for k in 'eutiy'); s.nE, s.nI, s.nU = d['n_ev'], d['n_i'], d['n_u']
        s.iid = d['iid']; e = s.e
        first = np.r_[True, e[1:] != e[:-1]]; s.ev_u = s.u[first]; s.ev_t = s.t[first]
        s.has = np.bincount(e, weights=s.y, minlength=s.nE) > 0; s.size = np.bincount(e, minlength=s.nE)
        k = np.zeros(s.nE, int); cnt = np.zeros(s.nU, int)
        for j, uu in enumerate(s.ev_u): k[j] = cnt[uu]; cnt[uu] += 1
        s.kidx = k
        cat = pd.read_csv(D + 'catalog.csv'); s.cat = cat
        pos = np.full(s.nI, -1); vf = np.full(s.nI, np.nan); vt = np.full(s.nI, np.nan)
        for r, (it, a, b) in enumerate(zip(cat.itemID, cat.valid_from, cat.valid_to)):
            j = s.iid.get(it)
            if j is not None: pos[j] = r; vf[j] = a; vt[j] = b
        s.cpos, s.vf, s.vt = pos, vf, vt
    def cut(s, split):
        return int(s.nE * 0.8) if split == 'A' else int(np.searchsorted(s.ev_t, s.ev_t.min() + 2 * 86400))
    def counts(s, mask):
        imp = np.bincount(s.i[mask], minlength=s.nI).astype(float); clk = np.bincount(s.i[mask], weights=s.y[mask], minlength=s.nI)
        return imp, clk
    def ctr(s, mask, pn=20.0):
        imp, clk = s.counts(mask); return (clk + pn * clk.sum() / imp.sum()) / (imp + pn)
    def test_rows(s, lo, hi):
        return np.flatnonzero((s.e >= lo) & (s.e < hi) & s.has[s.e])
    def acc(s, score_rows, rows, seed=0):
        return slate_acc_per_event(score_rows, s.e[rows], s.y[rows], np.random.default_rng(seed))
    def rep(s, name, sc, base, rows):
        ee, h = s.acc(sc, rows); _, hb = s.acc(base, rows); uu = s.ev_u[ee]; d = h - hb; se = boot(d, uu)
        print(f'  {name:<34} slate_acc {h.mean():.4f} | vs base {d.mean():+.4f} +- {se:.4f} (z {d.mean()/max(se,1e-9):+.1f})', flush=True)
        return d.mean(), se
