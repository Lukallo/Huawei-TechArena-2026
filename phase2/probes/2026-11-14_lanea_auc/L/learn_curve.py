#!/usr/bin/env python3
"""Executor L (PREREG2.md section L): learning curve on split A's fixed test slates. Window = most recent f of the
events before split A's cut (start = event at index int((1-f) n_pool) by time). Fit and test histories see only the
window. Harness copied from ../A/laneA_item.py.  python learn_curve.py <round-2 input dir> <f> <seeds comma>"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa
DAY = 86400; JAN9 = 1736380800   # 2025-01-09 00:00 UTC: organiser slates before, pooled after


def metrics(score, S, C, rng):
    ok = S >= 0; auc = np.empty(len(S)); acc = np.empty(len(S))
    for r in range(len(S)):
        k = np.flatnonzero(ok[r]); pos = score[r, C[r]]; neg = score[r, k[k != C[r]]]
        auc[r] = ((pos > neg) + 0.5 * (pos == neg)).mean()
        acc[r] = float(k[np.argmax(score[r, k] + 1e-9 * rng.random(len(k)))] == C[r])
    return auc, acc


def main():
    rows, *_ = R.load(sys.argv[1]); f = float(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(",")]
    evs = np.argsort(rows.ev_ts, kind="stable"); cut = int(rows.ev_ts[evs[int(0.8 * len(evs))]])
    pool = evs[rows.ev_ts[evs] < cut]; n_pool = len(pool)
    t_start = int(rows.ev_ts[pool[int((1 - f) * n_pool)]])
    trm = (rows.ev_ts >= t_start) & (rows.ev_ts < cut); tem = rows.ev_ts >= cut
    tr = rows.subset_events(np.flatnonzero(trm)); te = rows.subset_events(np.flatnonzero(tem))
    ts = tr.ev_ts; org = ts < JAN9
    ev_clk = np.zeros(len(ts)); ev_clk[tr.event[tr.clicked == 1]] = 1
    print(f"f {f}: cut {cut}, n_pool {n_pool:,}, window start {t_start} "
          f"({time.strftime('%Y-%m-%d %H:%M', time.gmtime(t_start))} UTC), days {(cut - t_start) / DAY:.2f}, "
          f"events {len(ts):,}; organiser (<9 Jan) {org.sum():,} click-rate {ev_clk[org].mean() if org.any() else float('nan'):.3f}, "
          f"pooled {(~org).sum():,} click-rate {ev_clk[~org].mean():.3f}", flush=True)
    for d0 in range(int(ts.min()) // DAY * DAY, cut, DAY):
        m = (ts >= d0) & (ts < d0 + DAY)
        if m.any():
            print(f"   day {time.strftime('%m-%d', time.gmtime(d0))}: events {m.sum():,} click-rate {ev_clk[m].mean():.3f}")
    clicks, negs = offer.logs_from_rows(tr, None)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te); keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
    S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]; hk = [hs[i] for i in keep]; ok = S >= 0
    print(f"test slates {len(S):,}, users {len(np.unique(users)):,}", flush=True)
    tag = f"f{int(round(f * 100)):03d}"
    rng = np.random.default_rng(0)
    imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
    clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    g = clk.sum() / imp.sum(); ctr_i = (clk + 20 * g) / (imp + 20)
    ctr = np.where(ok, ctr_i[np.where(ok, S, 0)], -np.inf)
    auc, acc = metrics(ctr, S, C, rng)
    np.savez(os.path.join(HERE, f"res_{tag}_ctr.npz"), auc=auc, acc=acc, users=users)
    print(f"ctr    slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f}", flush=True)
    for s in seeds:
        t = time.time(); rng = np.random.default_rng(s)
        m = offer.OfferModel(lib="lgb", device="cpu", seed=s).fit(tr, t_end=cut)
        sc = np.where(ok, np.nan_to_num(m.score(hk, S), nan=0, neginf=-1), -np.inf)
        auc, acc = metrics(sc, S, C, rng)
        np.savez(os.path.join(HERE, f"res_{tag}_s{s}_ship.npz"), auc=auc, acc=acc, users=users)
        print(f"ship s{s} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f} trees {m.gbdt[2]} "
              f"regime: {m.fit_info['regime']} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
