#!/usr/bin/env python3
"""#109 paired check: OfferModel(refit_all=True) vs shipped, through the real OfferModel.fit. See PREREG.md.
    python phase2/refit/check_refit.py DATA_DIR --pr79 CHECKOUT_OF_PR79 [--split 8020|day8] [--seed 0] [--permute]
The split, slates, bootstrap and the permuted control are the discovery probe's own (PR #79:
phase2/offer/catboost_run.py and phase2/probes/2026-11-14_gbdt-discovery/learns/probe.py), imported from a checkout
of that branch; offer.py and toolkit come from THIS repo (imported first, so the probe reuses them)."""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer  # noqa: E402  (this repo's, with the refit_all switch)
from toolkit import gbdt, valid  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--pr79", required=True)
    ap.add_argument("--split", default="8020"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--permute", action="store_true")
    a = ap.parse_args()
    sys.path += [os.path.join(a.pr79, "phase2", "offer"),
                 os.path.join(a.pr79, "phase2", "probes", "2026-11-14_gbdt-discovery", "learns")]
    import catboost_run as CR
    import probe as PB
    assert offer.__file__.startswith(ROOT) and PB.offer is offer, "offer.py must be this repo's"
    rows, *_ = CR.load(a.data)
    evs = np.argsort(rows.ev_ts, kind="stable")
    cut = int(rows.ev_ts[evs[int(0.8 * len(evs))]]) if a.split == "8020" else 1736294400   # 8 Jan 2025 00:00 UTC
    if a.permute:
        rows = PB.permute_items(rows, cut, a.seed)
    tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut)); te = rows.subset_events(np.flatnonzero(rows.ev_ts >= cut))
    clicks, negs = offer.logs_from_rows(tr, None if a.permute else te)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = CR.slates(te); ok = S >= 0
    one = np.flatnonzero((Y.sum(1) == 1) & (ok.sum(1) > 1))
    users = te.ev_user[one]
    tie = np.random.default_rng(12345).random(S.shape) * 1e-9
    print(f"== split {a.split} cut {cut} seed {a.seed} permute {a.permute}: train {len(tr.ev_ts):,} events, "
          f"one-click test slates {len(one):,}, users {len(np.unique(users)):,}", flush=True)

    def measures(P):
        P = np.where(ok, P, -np.inf)
        acc = (Y[one, np.argmax(P[one] + tie[one], 1)] == 1).astype(float)
        auc = np.array([valid.AUC(Y[r][ok[r]], P[r][ok[r]])() for r in one])
        return acc, auc
    t = time.time()
    R, info = {}, {}
    for name, kw in (("shipped", {}), ("refit_off", {"refit_all": False}), ("refit_all", {"refit_all": True})):
        m = offer.OfferModel(lib="lgb", device="cpu", seed=a.seed, **kw).fit(tr, t_end=cut)
        R[name] = measures(m.score(hs, S))
        info[name] = dict(trees=m.gbdt[1].num_trees(), train=m.fit_info["train_rows"], es=m.fit_info["es_rows"])
    print("  " + str(info))
    same = all(np.array_equal(R["shipped"][k], R["refit_off"][k]) for k in (0, 1))
    print(f"  refit_all=False identical to shipped on every slate: {same}")
    print(f"{'scorer':<12}{'slate_acc':>18}{'slateAUC':>18}   | acc - shipped              | AUC - shipped")
    for n, (acc, auc) in R.items():
        ma, sa = PB.boot(acc, users); mu, su = PB.boot(auc, users)
        print(f"{n:<12}{ma:>9.4f} +- {sa:.4f}{mu:>9.4f} +- {su:.4f}   | {PB.fmt(acc - R['shipped'][0], users)} | "
              f"{PB.fmt(auc - R['shipped'][1], users)}")
    print(f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
