#!/usr/bin/env python3
"""Round 3 R1: lane A default (binary) vs gbdt_objective=lambdarank (Q6 on 9f94d04, r3/q6b/code), rule PREREG.md.
  python sf.py SPLIT(A|B) SEED [--control]"""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path[:0] = ["/home/user/ta/night-mithil/phase2/loop/night-mithil/r3/q6b/code/phase2/offer", "/home/user/ta/night-mithil/phase2/loop/night-mithil/r3/q6b/code", "/home/user/Huawei-TechArena-2026/phase2/offer"]
import offer  # 9f94d04 offer.py + Q6 patch (default byte-identical)
import catboost_run as R                        # rows_from_long, slates (reuses the already-imported offer module)
assert "q6b/code" in offer.__file__, offer.__file__
D = "/home/user/ta/data/r3in"; CUT = {"A": (1736294400, 1736380800), "B": (1736208000, 1736294400)}
split, seed = sys.argv[1], int(sys.argv[2]); control = "--control" in sys.argv
t0 = time.time()
fl = pd.concat([pd.read_parquet(f"{D}/feedback_long.part{i}of4.parquet") for i in range(1, 5)])
cut, end = CUT[split]
fl = fl[fl.timestamp < end]
FRAC = 0.4                                      # memory: the full fit is OOM-killed at 13 GB; same users for both arms (PREREG)
import zlib
uk = fl.user_id.unique(); keepu = {u for u in uk if zlib.crc32(u.encode()) % 100 < int(FRAC * 100)}
fl = fl[fl.user_id.isin(keepu)]
print(f"user subsample {FRAC:.0%} by crc32(user_id): {len(keepu):,} of {len(uk):,} users", flush=True)
ev = pd.factorize(fl.event_id)[0]; us, ukeys = pd.factorize(fl.user_id); it, ikeys = pd.factorize(fl.itemID)
ts = fl.timestamp.to_numpy(np.int64); ck = fl.clicked.to_numpy(np.int64)
if control:                                     # permuted training item ids (one bijection), test ids untouched
    perm = np.random.default_rng(0).permutation(len(ikeys)); it = np.where(ts < cut, perm[it], it)
rows = R.rows_from_long(ev.astype(np.int64), us.astype(np.int64), it.astype(np.int64), ts, ck, len(ukeys), len(ikeys))
print(f"split {split} seed {seed} control {control}: {len(ts):,} rows, {len(rows.ev_ts):,} events, built in {time.time()-t0:.0f}s", flush=True)
tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut)); te = rows.subset_events(np.flatnonzero(rows.ev_ts >= cut))
clicks, negs = offer.logs_from_rows(tr, None)
hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
S, Y = R.slates(te); keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]; hk = [hs[i] for i in keep]; ok = S >= 0
print(f"  fit events {len(tr.ev_ts):,}, test one-click slates {len(S):,}, users {len(np.unique(users)):,}", flush=True)
rng = np.random.default_rng(seed)
def per_slate(P):
    auc = np.empty(len(S)); acc = np.empty(len(S))
    for r in range(len(S)):
        k = np.flatnonzero(ok[r]); pos = P[r, C[r]]; neg = P[r, k[k != C[r]]]
        auc[r] = ((pos > neg) + 0.5 * (pos == neg)).mean(); acc[r] = float(k[np.argmax(P[r, k] + 1e-9 * rng.random(len(k)))] == C[r])
    return auc, acc
out = {}
arms = [("on", {"gbdt_objective": "lambdarank"})] if control else [("default", {}), ("on", {"gbdt_objective": "lambdarank"})]
for name, kw in arms:
    t = time.time()
    m = offer.OfferModel(lib="lgb", device="cpu", seed=seed, **kw).fit(tr, t_end=cut)
    P = np.where(ok, np.nan_to_num(m.score(hk, S), nan=0.0, neginf=-1.0), -np.inf)
    out[name] = per_slate(P)
    print(f"  {name:<8} within-slate AUC {out[name][0].mean():.4f} slate_acc {out[name][1].mean():.4f} trees {m.gbdt[2]} ({time.time()-t:.0f}s) regime {m.fit_info.get('regime','')[:40]}", flush=True)
if not control:
    imp = np.bincount(tr.item, minlength=rows.n_items).astype(float); clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    g = clk.sum() / imp.sum(); ctr = (clk + 20 * g) / (imp + 20)
    out["ctr"] = per_slate(np.where(ok, ctr[np.where(ok, S, 0)], -np.inf))
    print(f"  ctr      within-slate AUC {out['ctr'][0].mean():.4f} slate_acc {out['ctr'][1].mean():.4f}")
    uu, inv = np.unique(users, return_inverse=True); dr = rng.integers(0, len(uu), (1000, len(uu))); nu = np.bincount(inv)
    def se(d):
        s = np.bincount(inv, weights=d); return d.mean(), (s[dr].sum(1) / nu[dr].sum(1)).std()
    for k, j in (("AUC", 0), ("slate_acc", 1)):
        for ref in ("default", "ctr"):
            m_, s_ = se(out["on"][j] - out[ref][j]); print(f"  on - {ref:<7} {k:<9} {m_:+.4f} +- {s_:.4f} (z {m_/s_:+.2f})")
np.savez(f"{os.path.dirname(os.path.abspath(__file__))}/res_{split}_s{seed}{'_ctl' if control else ''}.npz", **{f"{k}_{i}": v[i] for k, v in out.items() for i in (0, 1)})
print(f"  total {time.time()-t0:.0f}s")
