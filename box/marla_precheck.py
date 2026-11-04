#!/usr/bin/env python3
"""marla independent precheck: python precheck.py CAND.csv EXPECTED_MD5 BASE.csv eval.npz pool_r6_rg.npz [DELTA_POOL.npy ...]"""
import hashlib, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
cand, md5x, base, evp, poolp = sys.argv[1:6]; deltas = sys.argv[6:]
md5 = hashlib.md5(open(cand, "rb").read()).hexdigest(); print(f"md5 {md5} {'==' if md5.startswith(md5x) else '!='} posted {md5x}")
C = pd.read_csv(cand, dtype={"rowid": str}); B = pd.read_csv(base, dtype={"rowid": str}); E = np.load(evp, allow_pickle=True)
assert list(C.columns) == ["rowid", "predicted_probability"], C.columns
p = C["predicted_probability"].to_numpy(float)
chk = dict(rows=len(C) == 529390, unique=C["rowid"].is_unique, set_eq_eval=set(C["rowid"]) == set(E["r_rowid"].astype(str)),
           finite=np.isfinite(p).all(), range01=(p >= 0).all() and (p <= 1).all(), order_eq_base=(C["rowid"].to_numpy() == B["rowid"].to_numpy()).all())
for k, v in chk.items(): print(f"{k:14s} {'PASS' if v else 'FAIL'}")
print(f"range [{p.min():.3g}, {p.max():.7f}]; Spearman vs base {spearmanr(p, B['predicted_probability'])[0]:.6f}")
P = np.load(poolp, allow_pickle=True); pool_rid = P["ev_rowid"].astype(str); assert (B["rowid"].to_numpy() == pool_rid).all(), "base CSV order != pool ev_rowid order"
d = p - B["predicted_probability"].to_numpy(float)
ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}; to_eval = np.array([ix[r] for r in pool_rid])
eev = E["r_ev"][to_eval]; o = np.argsort(eev, kind="stable")
def wcorr(a, b):   # mean within-event corr, events from eval.npz
    A = a[o].reshape(-1, 10); Bb = b[o].reshape(-1, 10); A = A - A.mean(1, keepdims=True); Bb = Bb - Bb.mean(1, keepdims=True)
    num = (A * Bb).sum(1); den = np.sqrt((A ** 2).sum(1) * (Bb ** 2).sum(1)); ok = den > 0; return float((num[ok] / den[ok]).mean())
for f in deltas:
    x = np.load(f).astype(float).ravel(); assert len(x) == len(d)
    xe = np.empty_like(x); xe[:] = x[np.argsort(to_eval)] if False else x   # as given (assumed POOL order)
    x_as_eval = x[to_eval] if False else None
    # read the delta as if it were in eval.npz order: element k of x belongs to eval row k -> pool position of eval row k
    inv = np.empty(len(to_eval), np.int64); inv[to_eval] = np.arange(len(to_eval)); x_from_eval = x[inv]
    from scipy.stats import spearmanr as sr
    print(f"{f.split('/')[-1]}: (cand - base) vs delta  within-event corr POOL {wcorr(d, x):+.3f} / eval-order {wcorr(d, x_from_eval):+.3f}  |  all-row Spearman POOL {sr(d, x)[0]:+.3f} / eval-order {sr(d, x_from_eval)[0]:+.3f}")
