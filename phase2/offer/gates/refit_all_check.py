#!/usr/bin/env python3
"""#109: OfferModel(refit_all=True) vs shipped defaults on round 1 (rule: refit_all_PREREG.md, rerun 2).
RECORD ONLY: refit_all was withdrawn (duplicate of #120); this runs only at commits cd8fed9 .. 16ae299.
    python phase2/offer/gates/refit_all_check.py data/round-1/phase-2-round-1-input"""
import os, sys, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa
import inspect  # noqa: E402
if "refit_all" not in inspect.signature(offer.OfferModel.__init__).parameters:
    sys.exit("refit_all_check.py: OfferModel has no refit_all here: it was withdrawn (#109, duplicate of #120). This "
             "script is a record; it runs only at commits cd8fed9 .. 16ae299 (git checkout 16ae299 -- phase2/offer/offer.py "
             "in a scratch worktree). See refit_all_PREREG.md.")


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
        for seed in (0, 1):
            rng = np.random.default_rng(seed); res = {}
            for name, kw in (("shipped", {}), ("refit", {"refit_all": True})):
                t = time.time()
                m = offer.OfferModel(lib="lgb", device="cpu", seed=seed, **kw).fit(tr, t_end=cut)
                res[name] = per_slate(m, tr, te, np.random.default_rng(seed)) + (time.time() - t,)
            users = res["shipped"][2]
            d_acc = res["refit"][1] - res["shipped"][1]; d_auc = res["refit"][0] - res["shipped"][0]
            ma, sa = boot(d_acc, users, rng); mu, su = boot(d_auc, users, rng)
            out[(sp, seed)] = (ma, sa)
            print(f"split {sp} seed {seed}: shipped acc {res['shipped'][1].mean():.4f} AUC {np.nanmean(res['shipped'][0]):.4f} "
                  f"({res['shipped'][4]:.0f}s) | refit acc {res['refit'][1].mean():.4f} AUC {np.nanmean(res['refit'][0]):.4f} "
                  f"({res['refit'][4]:.0f}s) | refit - shipped: acc {ma:+.4f} +- {sa:.4f} (z {ma / sa:+.1f}), "
                  f"AUC {mu:+.4f} +- {su:.4f} (z {mu / su:+.1f})", flush=True)
    # leak control (rerun 2 rule): permuted item ids in the training period, test ids untouched, both splits, both models
    ctl = {}
    perm = np.random.default_rng(0).permutation(rows.n_items)
    for sp in ("A", "B"):
        _, _, cut = split(rows, sp)
        in_tr = rows.ev_ts[rows.event] < cut
        items = np.where(in_tr, perm[rows.item], rows.item)
        r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], items, rows.ev_ts[rows.event],
                              rows.clicked.astype(np.int64), rows.n_users, rows.n_items)
        tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut)); te2 = r2.subset_events(np.flatnonzero(r2.ev_ts >= cut))
        for name, kw in (("shipped", {}), ("refit", {"refit_all": True})):
            m2 = offer.OfferModel(lib="lgb", device="cpu", **kw).fit(tr2, t_end=cut)
            a_ = R.slate_auc(m2, tr2, te2, query_hist=False)
            ctl[(sp, name)] = a_.mean()
            print(f"permuted-id control, split {sp}, {name}: within-slate AUC {a_.mean():.4f} +- "
                  f"{a_.std(ddof=1) / np.sqrt(len(a_)):.4f}", flush=True)
    perf = all(out[(s_, 0)][0] / out[(s_, 0)][1] >= 2 for s_ in "AB") and all(out[(s_, 1)][0] > 0 for s_ in "AB")
    ok = perf and all(v < 0.52 for v in ctl.values())
    print(f"performance clauses: {'PASS' if perf else 'FAIL'}; control clause: "
          f"{'PASS' if all(v < 0.52 for v in ctl.values()) else 'FAIL'}")
    print("PRE-REGISTERED RULE (rerun 2):", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
