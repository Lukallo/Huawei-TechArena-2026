#!/usr/bin/env python3
"""#109: OfferModel(refit_all=True) vs shipped defaults on round 1 (rule: refit_all_PREREG.md).
    python phase2/offer/gates/refit_all_check.py data/round-1/phase-2-round-1-input"""
import os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa


def per_slate(m, tr, te, rng):
    clicks, negs = offer.logs_from_rows(tr, te)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te)
    keep = np.flatnonzero(Y.sum(1) == 1)
    P = m.score([hs[i] for i in keep], S[keep]); S, Y = S[keep], Y[keep]; ok = S >= 0
    auc = np.array([((P[r][Y[r] == 1][0] > P[r][ok[r] & (Y[r] == 0)]) + 0.5 * (P[r][Y[r] == 1][0] == P[r][ok[r] & (Y[r] == 0)])).mean()
                    if (ok[r] & (Y[r] == 0)).any() else np.nan for r in range(len(S))])
    acc = np.array([float(Y[r][np.flatnonzero(ok[r])[np.argmax(P[r][ok[r]] + 1e-9 * rng.random(ok[r].sum()))]] == 1) for r in range(len(S))])
    return auc, acc, te.ev_user[keep], S


def boot(d, users, rng):
    f = np.isfinite(d); d, users = d[f], users[f]
    uu, inv = np.unique(users, return_inverse=True); su = np.bincount(inv, weights=d); nu = np.bincount(inv)
    dr = rng.integers(0, len(uu), (1000, len(uu)))
    return d.mean(), (su[dr].sum(1) / nu[dr].sum(1)).std()


def split(rows, name):
    if name == "A":
        evs = np.argsort(rows.ev_ts, kind="stable"); cut = int(rows.ev_ts[evs[int(0.8 * len(evs))]])
    else:
        cut = 1736294400
    return rows.subset_events(np.flatnonzero(rows.ev_ts < cut)), rows.subset_events(np.flatnonzero(rows.ev_ts >= cut)), cut


def main():
    rows, *_ = R.load(sys.argv[1])
    out = {}
    for sp in ("A", "B"):
        tr, te, cut = split(rows, sp)
        imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
        clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
        g = clk.sum() / imp.sum(); ctr = (clk + 20 * g) / (imp + 20)
        for seed in (0, 1):
            rng = np.random.default_rng(seed); res = {}
            for name, kw in (("shipped", {}), ("refit", {"refit_all": True})):
                t = time.time()
                m = offer.OfferModel(lib="lgb", device="cpu", seed=seed, **kw).fit(tr, t_end=cut)
                res[name] = per_slate(m, tr, te, np.random.default_rng(seed)) + (time.time() - t,)
            S = res["shipped"][3]; ok = S >= 0
            Pc = np.where(ok, ctr[np.where(ok, S, 0)], -np.inf)
            Y = None
            users = res["shipped"][2]
            d_acc = res["refit"][1] - res["shipped"][1]; d_auc = res["refit"][0] - res["shipped"][0]
            ma, sa = boot(d_acc, users, rng); mu, su = boot(d_auc, users, rng)
            out[(sp, seed)] = (ma, sa)
            print(f"split {sp} seed {seed}: shipped acc {res['shipped'][1].mean():.4f} AUC {np.nanmean(res['shipped'][0]):.4f} "
                  f"({res['shipped'][4]:.0f}s) | refit acc {res['refit'][1].mean():.4f} AUC {np.nanmean(res['refit'][0]):.4f} "
                  f"({res['refit'][4]:.0f}s) | refit - shipped: acc {ma:+.4f} +- {sa:.4f} (z {ma / sa:+.1f}), "
                  f"AUC {mu:+.4f} +- {su:.4f} (z {mu / su:+.1f})", flush=True)
    # leak control with refit_all on (catboost_run.sanity recipe, split A)
    tr, te, cut = split(rows, "A")
    rng = np.random.default_rng(0); y = rows.clicked.astype(np.int64); in_tr = rows.ev_ts[rows.event] < cut
    o = np.lexsort((rng.random(len(y)), rows.event)); sz = np.bincount(rows.event, minlength=len(rows.ev_ts))
    for e0, n in zip(np.r_[0, np.cumsum(sz)[:-1]], sz):
        idx = o[e0:e0 + n]
        if n and in_tr[idx[0]]:
            y[idx] = y[idx][rng.permutation(n)]
    r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], rows.item, rows.ev_ts[rows.event], y, rows.n_users, rows.n_items)
    tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut)); te2 = r2.subset_events(np.flatnonzero(r2.ev_ts >= cut))
    m2 = offer.OfferModel(lib="lgb", device="cpu", refit_all=True).fit(tr2, t_end=cut)
    leak = R.slate_auc(m2, tr2, te2, query_hist=False)
    print(f"leak control (refit_all, scrambled training labels): within-slate AUC {leak.mean():.4f} +- "
          f"{leak.std(ddof=1) / np.sqrt(len(leak)):.4f}")
    ok = all(out[(s, 0)][0] / out[(s, 0)][1] >= 2 for s in "AB") and all(out[(s, 1)][0] > 0 for s in "AB") and leak.mean() < 0.52
    print("PRE-REGISTERED RULE:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
