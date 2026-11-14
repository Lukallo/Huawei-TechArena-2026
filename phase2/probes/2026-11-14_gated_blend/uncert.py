#!/usr/bin/env python3
"""Uncertainty-gated LightGBM / CTR blend (rule: UNCERT_PREREG.md).
    python phase2/probes/2026-11-14_gated_blend/uncert.py data/round-1/phase-2-round-1-input"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa
from gated import logit, slate_metrics, fast_auc  # noqa
GRID_W = np.round(np.arange(0, 1.01, 0.1), 2); GRID_K = 10.0 ** np.arange(-2, 4.01, 0.5)


def run(rows, tr, te, cut, rng):
    clicks, negs = offer.logs_from_rows(tr, None)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te); keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
    S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]; hk = [hs[i] for i in keep]; ok = S >= 0
    Z = []
    for seed in range(5):
        m = offer.OfferModel(lib="lgb", device="cpu", seed=seed).fit(tr, t_end=cut)
        Z.append(logit(np.nan_to_num(m.score(hk, S), nan=0.08, neginf=0.08)))
    Z = np.array(Z); zl = Z.mean(0); sl = Z.std(0) + 1e-6
    imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
    clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    g = clk.sum() / imp.sum(); a_ = clk + 20 * g; b_ = imp - clk + 20 * (1 - g)
    Si = np.where(ok, S, 0); zc = logit((a_ / (a_ + b_))[Si]); sc = np.sqrt(1 / a_ + 1 / b_)[Si]
    zl = np.where(ok, zl, -np.inf); zc = np.where(ok, zc, -np.inf)
    lr = np.log(sc / sl)
    print(f"  slates {len(S):,}; sigma_l median {np.median(sl[ok]):.3f}, sigma_c median {np.median(sc[ok]):.3f}, "
          f"corr(sigma_l, sigma_c) {np.corrcoef(sl[ok], sc[ok])[0, 1]:+.2f}", flush=True)

    def mix(w):
        return np.where(ok, (1 - w) * zl + w * zc, -np.inf)

    def w_global(p, idx): return np.full(S.shape, p)
    def w_ivar(k, idx): return k * sl ** 2 / (k * sl ** 2 + sc ** 2)

    def fit_ratio(idx):
        edges = np.quantile(lr[idx][ok[idx]], [0.25, 0.5, 0.75]); b = np.searchsorted(edges, lr)
        W = np.full(4, 0.5)
        for _ in range(3):
            for j in range(4):
                W[j] = max(GRID_W, key=lambda w: fast_auc(mix(np.where(np.arange(4) == j, w, W)[b])[idx], S[idx], C[idx]).mean())
        return W[b], W
    uu = np.unique(users); out = {}
    for name in ("global", "ivar", "ratio"):
        zs = np.zeros(S.shape); chosen = []
        for rep in range(5):
            half = set(rng.permutation(uu)[: len(uu) // 2].tolist()); inA = np.array([u in half for u in users])
            z = np.zeros(S.shape)
            for f, e in ((inA, ~inA), (~inA, inA)):
                idx = np.flatnonzero(f)
                if name == "ratio":
                    w, W = fit_ratio(idx); chosen.append(W)
                else:
                    fn, grid = (w_global, GRID_W) if name == "global" else (w_ivar, GRID_K)
                    p = max(grid, key=lambda q: fast_auc(mix(fn(q, idx))[idx], S[idx], C[idx]).mean())
                    w = fn(p, idx); chosen.append(p)
                z[e] = mix(w)[e]
            zs += np.where(ok, z, 0)
        out[name] = (np.where(ok, zs / 5, -np.inf), np.round(np.mean(chosen, 0), 3))
    mets = {k: slate_metrics(v, S, C, rng) for k, v in {"lgb5": zl, "ctr": zc, **{k: v[0] for k, v in out.items()}}.items()}
    uu_, inv = np.unique(users, return_inverse=True); dr = rng.integers(0, len(uu_), (1000, len(uu_))); nu = np.bincount(inv)

    def se(d):
        su = np.bincount(inv, weights=d); return d.mean(), (su[dr].sum(1) / nu[dr].sum(1)).std()
    res = {}
    for k, (auc, acc) in mets.items():
        line = f"  {k:<7} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f}"
        for ref in ("ctr", "global"):
            if k != ref and ref in mets and k not in ("lgb5",):
                dc, sdc = se(acc - mets[ref][1]); da, sda = se(auc - mets[ref][0])
                line += f" | vs {ref}: acc {dc:+.4f}+-{sdc:.4f} (z {dc / sdc:+.1f}) AUC {da:+.4f}+-{sda:.4f}"
                res[(k, ref)] = (dc, sdc)
        if k in out:
            line += f"  param {out[k][1].tolist()}"
        print(line, flush=True)
    return res


def main():
    rows, *_ = R.load(sys.argv[1]); rng = np.random.default_rng(0); allres = {}
    for sp in ("B", "A"):
        if sp == "A":
            evs = np.argsort(rows.ev_ts, kind="stable"); cut = int(rows.ev_ts[evs[int(0.8 * len(evs))]])
        else:
            cut = 1736294400
        print(f"split {sp} (cut {cut})")
        allres[sp] = run(rows, rows.subset_events(np.flatnonzero(rows.ev_ts < cut)),
                         rows.subset_events(np.flatnonzero(rows.ev_ts >= cut)), cut, rng)
    ok = any(all(allres["B"][(v, r)][0] / allres["B"][(v, r)][1] >= 2 for r in ("ctr", "global"))
             and all(allres["A"][(v, r)][0] > 0 for r in ("ctr", "global")) for v in ("ivar", "ratio"))
    print("PRE-REGISTERED RULE:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
