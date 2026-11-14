#!/usr/bin/env python3
"""Probe: what the lane A GBDT learns FROM (rows / item-count maturity / early-stop hold-out). See PREREG.md.
    python probe.py DATA_DIR [--split 8020|day8] [--seed 0] [--variants ...] [--scramble]
Variant = '+'-joined flags: base | kfold (H1) | clicked (H2) | refit (H3). Nothing in phase2/offer is edited:
ProbeModel.fit is a copy of OfferModel.fit with three switches."""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer  # noqa
from offer import HistBatch, asof_count, click_log, neg_log, _is_pos, F32, PLAY, DAY  # noqa
import catboost_run as CR  # noqa
from toolkit import gbdt, valid  # noqa


class ProbeModel(offer.OfferModel):
    def __init__(self, flags=(), kfold=5, **kw):
        super().__init__(**kw)
        self.flags, self.K = set(flags), kfold

    def fit(self, rows, t_end=None):
        lab = rows.clicked >= 0
        cu, ci, ct = click_log(rows)
        cr = np.full(len(cu), PLAY, np.int64)
        nu_, ni_, nt_, nr_ = neg_log(rows)
        r_ts = rows.ev_ts[rows.event]
        t_end = int(r_ts.max()) + 1 if t_end is None else int(t_end)
        t_lo, t_va, regime = self._windows(int(r_ts[lab].min()), t_end)
        imp_item, imp_ts, imp_clk = rows.item[lab], r_ts[lab], rows.clicked[lab].astype(F32)
        imp_user = rows.ev_user[rows.event[lab]]
        n_users, n_items = rows.n_users, rows.n_items
        assert regime != "standard"
        sts = [self._state(cu[cu % 2 != f], ci[cu % 2 != f], ct[cu % 2 != f], imp_item[imp_user % 2 != f],
                           imp_ts[imp_user % 2 != f], imp_clk[imp_user % 2 != f], n_users, n_items, t_end)
               for f in (0, 1)]
        ev = np.flatnonzero((rows.ev_ts >= t_lo) & (rows.ev_ts < t_end))
        sub = rows.subset_events(ev)
        o = np.lexsort((np.arange(len(sub.event)), sub.event))
        o = o[(sub.clicked >= 0)[o]]
        hb_all = HistBatch.from_logs((cu, ci, ct, cr), (nu_, ni_, nt_, nr_), sub.ev_user, sub.ev_ts)
        # H1: whole-window counts over the OTHER users (K user folds, scaled K/(K-1)); never the row's own user
        K = self.K
        if "kfold" in self.flags:
            wc, wi = ct < t_end, imp_ts < t_end
            sc = K / (K - 1.0)
            kf = []
            for f in range(K):
                a, b = wc & (cu % K != f), wi & (imp_user % K != f)
                kf.append((np.bincount(ci[a], minlength=n_items) * sc, np.bincount(imp_item[b], minlength=n_items) * sc,
                           np.bincount(imp_item[b], weights=imp_clk[b], minlength=n_items) * sc))
        X_list, y_list, ts_list, ev_list = [], [], [], []
        sizes = np.bincount(sub.event[o], minlength=len(sub.ev_ts))
        for sz in np.unique(sizes[sizes > 0]):
            for f in (0, 1):
                es = np.flatnonzero((sizes == sz) & (sub.ev_user % 2 == f))
                if len(es) == 0:
                    continue
                oo = o[np.isin(sub.event[o], es)]
                cand = sub.item[oo].reshape(-1, sz)
                evs = sub.event[oo].reshape(-1, sz)[:, 0]
                tq = sub.ev_ts[sub.event[oo]]
                it = sub.item[oo]
                if "kfold" in self.flags:
                    uf = sub.ev_user[sub.event[oo]] % K
                    clk = np.zeros(len(it), F32); imp = np.zeros(len(it), F32); iclk = np.zeros(len(it), F32)
                    tc = np.zeros(len(it), F32); ti = np.zeros(len(it), F32); tic = np.zeros(len(it), F32)
                    for g in range(K):
                        m = uf == g
                        clk[m], imp[m], iclk[m] = kf[g][0][it[m]], kf[g][1][it[m]], kf[g][2][it[m]]
                        tc[m], ti[m], tic[m] = kf[g][0].sum(), kf[g][1].sum(), kf[g][2].sum()
                    its = self._item_stat_feats(sts[f], it, clk=clk, imp=imp, iclk=iclk, tot_clk=tc, tot_imp=ti, tot_iclk=tic)
                else:
                    its = self._item_stat_feats(
                        sts[f], it, clk=asof_count(ci, ct, it, tq).astype(F32),
                        imp=asof_count(imp_item, imp_ts, it, tq).astype(F32),
                        iclk=asof_count(imp_item[imp_clk > 0], imp_ts[imp_clk > 0], it, tq).astype(F32),
                        tot_clk=np.searchsorted(np.sort(ct), tq).astype(F32),
                        tot_imp=np.searchsorted(np.sort(imp_ts), tq).astype(F32),
                        tot_iclk=np.searchsorted(np.sort(imp_ts[imp_clk > 0]), tq).astype(F32))
                X_list.append(self._X(sts[f], hb_all.take(evs), cand, its))
                y_list.append(self._labels(sub, oo, hb_all.C, np.repeat(evs, sz), cand.ravel()))
                ts_list.append(tq); ev_list.append(np.repeat(evs, sz))
        X = np.concatenate(X_list); y = np.concatenate(y_list); tq = np.concatenate(ts_list); er = np.concatenate(ev_list)
        yk = _is_pos(y).astype(F32)
        if "clicked" in self.flags:                                  # H2: rows of slates with a click only
            keep = np.bincount(er, weights=yk, minlength=len(sub.ev_ts))[er] > 0
            X, yk, tq = X[keep], yk[keep], tq[keep]
        va = tq >= t_va
        self.task = "binary"
        kw = dict(task="binary", lib="lgb", device="cpu", params=self.gbdt_params, seed=self.cfg["seed"])
        m = gbdt.fit(X[~va], yk[~va], X[va], yk[va], rounds=self.max_rounds, early_stop=self.cfg["early_stop"], **kw)
        self.info = dict(rows=len(yk), tr=int((~va).sum()), es=int(va.sum()), pos=float(yk.mean()), best=m[2])
        if "refit" in self.flags:                                    # H3: refit on all rows, trees scaled by rows
            n = max(1, int(round(m[2] * len(yk) / max(1, (~va).sum()))))
            m = gbdt.fit(X, yk, **dict(kw, params=dict(self.gbdt_params, n=n)))
            self.info["refit_trees"] = n
        self.gbdt_bag = [m]; self.gbdt = m
        self.new = None
        self.st = self._state(cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_end)
        self.n_items, self.n_users, self.t_end = n_items, n_users, t_end
        return self


def scramble(rows, cut, seed=0):
    """catboost_run.sanity leak control: training clicks moved to a random item of the same slate, histories rebuilt."""
    rng = np.random.default_rng(seed)
    y = rows.clicked.astype(np.int64)
    in_tr = rows.ev_ts[rows.event] < cut
    o = np.lexsort((rng.random(len(y)), rows.event))
    sz = np.bincount(rows.event, minlength=len(rows.ev_ts))
    for e0, n in zip(np.r_[0, np.cumsum(sz)[:-1]], sz):
        idx = o[e0:e0 + n]
        if n and in_tr[idx[0]]:
            y[idx] = y[idx][rng.permutation(n)]
    return CR.rows_from_long(rows.event, rows.ev_user[rows.event], rows.item, rows.ev_ts[rows.event], y,
                             rows.n_users, rows.n_items)


def permute_items(rows, cut, seed=0):
    """Post-hoc control (the prereg scramble keeps 1/3 of the clicks on the true item, so plain CTR still scores
    0.55 under it): item ids of the TRAINING rows relabelled by one random permutation, test rows untouched,
    histories rebuilt. No legitimate signal links train to test; anything above chance is a leak."""
    perm = np.random.default_rng(seed).permutation(rows.n_items)
    in_tr = rows.ev_ts[rows.event] < cut
    item = np.where(in_tr, perm[rows.item], rows.item)
    return CR.rows_from_long(rows.event, rows.ev_user[rows.event], item, rows.ev_ts[rows.event],
                             rows.clicked.astype(np.int64), rows.n_users, rows.n_items)


def boot(d, users, B=1000, seed=0):
    """mean and user-bootstrap SE of per-slate values d."""
    u, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(u)); c = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (B, len(u)))
    return d.mean(), (s[idx].sum(1) / c[idx].sum(1)).std(ddof=1)


def fmt(d, users):
    m, se = boot(d, users)
    return f"{m:+.4f} +- {se:.4f} (z {m / se if se > 0 else float('nan'):+.1f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--split", default="8020"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="base,kfold,clicked,refit")
    ap.add_argument("--scramble", action="store_true"); ap.add_argument("--permute", action="store_true"); ap.add_argument("--kfold", type=int, default=5)
    a = ap.parse_args()
    rows, *_ = CR.load(a.data)
    evs = np.argsort(rows.ev_ts, kind="stable")
    cut = int(rows.ev_ts[evs[int(0.8 * len(evs))]]) if a.split == "8020" else 1736294400   # 8 Jan 2025 00:00 UTC
    if a.scramble:
        rows = scramble(rows, cut, a.seed)
    if a.permute:
        rows = permute_items(rows, cut, a.seed); a.scramble = True
    tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut)); te = rows.subset_events(np.flatnonzero(rows.ev_ts >= cut))
    clicks, negs = offer.logs_from_rows(tr, None if a.scramble else te)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = CR.slates(te); ok = S >= 0
    one = np.flatnonzero((Y.sum(1) == 1) & (ok.sum(1) > 1))
    users = te.ev_user[one]
    tie = np.random.default_rng(12345).random(S.shape) * 1e-9
    print(f"== split {a.split} cut {cut} seed {a.seed} scramble {a.scramble}: train {len(tr.ev_ts):,} events, test "
          f"{len(te.ev_ts):,}, one-click test slates {len(one):,}, users {len(np.unique(users)):,}", flush=True)

    def measures(P):
        P = np.where(ok, P, -np.inf)
        acc = (Y[one, np.argmax(P[one] + tie[one], 1)] == 1).astype(float)
        auc = np.array([valid.AUC(Y[r][ok[r]], P[r][ok[r]])() for r in one])
        return acc, auc
    lab = tr.clicked >= 0
    imp = np.bincount(tr.item[lab], minlength=rows.n_items).astype(float)
    ic = np.bincount(tr.item[lab], weights=tr.clicked[lab], minlength=rows.n_items)
    g = (ic.sum() + 1) / (imp.sum() + 10)
    R = {"ctr20": measures(((ic + 20 * g) / (imp + 20))[np.maximum(S, 0)]),
         "pop": measures(ic[np.maximum(S, 0)])}
    t = time.time()
    ship = offer.OfferModel(lib="lgb", device="cpu", seed=a.seed).fit(tr, t_end=cut)
    R["shipped"] = measures(ship.score(hs, S))
    for v in a.variants.split(","):
        m = ProbeModel(flags=v.split("+"), kfold=a.kfold, lib="lgb", device="cpu", seed=a.seed).fit(tr, t_end=cut)
        R[v] = measures(m.score(hs, S))
        imp_ = gbdt.importance(m.gbdt, m.features, top=5)
        print(f"  [{v}] {m.info}  top: " + ", ".join(f"{n} {x:.0f}" for n, x in imp_), flush=True)
    print(f"{'scorer':<22}{'slate_acc':>18}{'slateAUC':>18}   | acc - ctr20            | acc - shipped          | AUC - shipped")
    for n, (acc, auc) in R.items():
        ma, sa = boot(acc, users); mu, su = boot(auc, users)
        print(f"{n:<22}{ma:>9.4f} +- {sa:.4f}{mu:>9.4f} +- {su:.4f}   | {fmt(acc - R['ctr20'][0], users)} | "
              f"{fmt(acc - R['shipped'][0], users)} | {fmt(auc - R['shipped'][1], users)}")
    print(f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
