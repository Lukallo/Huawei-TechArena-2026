#!/usr/bin/env python3
"""fm-discoverer round 3, D3d: corrected multi-column test. In fm_d3_geom2.py the IRLS used A1's probit score as a FIXED
logistic offset; its scale is wrong for that likelihood, so any column correlated with the offset (within-centred ex_cos,
exd_j) was used to re-scale it and the held-out AUC fell by -0.002 even for [rec48 - flat, flat], whose single-column g is 0.
Here the offset enters as a free column (weight a, unpenalised) next to the candidate columns; the baseline is the same
fit with the offset alone (monotone in s0, so delta 0 by construction). Re-uses the feature part of fm_d3_geom2.py.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
src = open((_FMR + "/docs/LOOP_feinmaster/diag/fm_d3_geom2.py")).read()
exec(src[:src.index("print(\"\\n(3') recency sweep")])
say("features")


def irls_free(Z, tag, lam=100.0, iters=10):
    y_, fold = G.y, G.fold
    X = np.column_stack([s0, Z]); pen = np.r_[0.0, np.full(Z.shape[1], lam)]
    d = []
    for f in range(4):
        tr, te = fold != f, fold == f
        Xt, yt = X[tr], y_[tr].astype(np.float64); w = np.zeros(X.shape[1]); w[0] = 1.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(Xt @ w))); r = p * (1 - p)
            H = (Xt * r[:, None]).T @ Xt + np.diag(pen); g = Xt.T @ (yt - p) - pen * w
            w += np.linalg.solve(H, g)
        d.append(AUC(y_[te], X[te] @ w) - G.base[f])
    d = np.array(d)
    print(f"  {tag:44s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) a {w[0]:.3f} |w|max {np.abs(w[1:]).max(initial=0):.4f}", flush=True)
    return d


tuser_ts = np.zeros(NU, np.int64); tuser_ts[tgt_u] = tgt_ts
is_t = tuser_ts[base_u] > 0; age_t = np.where(is_t, (tuser_ts[base_u] - base_ts) / 3600.0, 1e9)
rec96t = prof_cos(Fi, base_u, base_i, np.exp(-age_t / 96)); zr = cen(rec96t - cos_flat)
fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
nb = np.bincount(base_u, minlength=NU).astype(F32); Pb = np.zeros((NU, K), F32); np.add.at(Pb, base_u, Fi[base_i])
eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
Zd = np.column_stack([cen(eu[:, j] * fi[:, j]) for j in range(1, K)])
print("IRLS with the A1 probit score as a FREE column (a), candidate columns L2 lam 100; delta vs A1 held out, 4 user folds")
irls_free(np.zeros((n, 0)), "offset alone (baseline, must be ~0)")
irls_free(cen(rng.normal(size=n))[:, None], "control: 1 noise column")
irls_free(np.column_stack([cen(rng.normal(size=n)) for _ in range(23)]), "control: 23 noise columns")
irls_free(zx[:, None], "flat ex_cos (in A1 already)")
irls_free(zr[:, None], "rec96(tgt) - flat (1 column)")
irls_free(np.column_stack([zr, zx]), "[rec96(tgt) - flat, flat]")
irls_free(Zd, "exd1..23")
irls_free(np.column_stack([Zd, zr]), "exd1..23 + rec96(tgt) - flat")
Zh = np.column_stack([cen(np.maximum(eu[:, j] * fi[:, j], 0)) for j in range(1, K)] + [cen(np.maximum(-eu[:, j] * fi[:, j], 0)) for j in range(1, K)])
irls_free(Zh, "per-dim hinges +/- (46)")
irls_free(Zd, "exd1..23, lam 1000", lam=1000.0)
say("done")
