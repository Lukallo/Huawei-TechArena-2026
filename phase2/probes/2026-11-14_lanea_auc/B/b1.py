#!/usr/bin/env python3
"""Executor B, variant B1 of ../PREREG.md: lane A GBDT TRAINING rows get item_clk_share / item_imp_share / item_ctr
from the WHOLE fit window (ts < t_end, as self.st at serving) counted over the OTHER users only (K=5 folds by user id
% K, counts and totals scaled by K/(K-1)); the row's own user never contributes. Serving unchanged (self.st).
Everything else is a verbatim copy of OfferModel.fit (offer.py is not edited). mode="asof" = the shipped path (used
to check the copy reproduces OfferModel exactly and to record the train-row count diagnostic).
  python b1.py DATA_DIR SEED SPLIT(A|B) [--control]
Harness copied from ../../2026-11-14_round2_gbdt/pooled.py (80/20 split, serving-like histories, one-click slates,
ctr / mode2 baselines, permuted-id control, paired 1,000-resample user bootstrap)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa
from offer import (HistBatch, asof_count, click_log, neg_log, _is_pos, _log, F32, PLAY, GROUPS, TYPE_NAMES)  # noqa


class B1Model(offer.OfferModel):
    def __init__(self, mode="kfold", K=5, **kw):
        super().__init__(**kw)
        assert mode in ("kfold", "asof")
        self.mode, self.K = mode, K

    def fit(self, rows, t_end=None):
        from toolkit import gbdt
        t = time.time()
        lab = rows.clicked >= 0
        cu, ci, ct = click_log(rows)
        cr = np.full(len(cu), PLAY, np.int64)
        nu_, ni_, nt_, nr_ = neg_log(rows)
        r_ts = rows.ev_ts[rows.event]
        t_end = int(r_ts.max()) + 1 if t_end is None else int(t_end)
        t_lo, t_va, regime = self._windows(int(r_ts[lab].min()) if lab.any() else t_end - offer.DAY, t_end)
        imp_item, imp_ts, imp_clk = rows.item[lab], r_ts[lab], rows.clicked[lab].astype(F32)
        imp_user = rows.ev_user[rows.event[lab]]
        n_users, n_items = rows.n_users, rows.n_items
        fold_mode = regime != "standard"
        if fold_mode:
            sts = [self._state(cu[cu % 2 != f], ci[cu % 2 != f], ct[cu % 2 != f], imp_item[imp_user % 2 != f],
                               imp_ts[imp_user % 2 != f], imp_clk[imp_user % 2 != f], n_users, n_items, t_end)
                   for f in (0, 1)]
            st0 = sts[0]
        else:
            st0 = self._state(cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_lo)
            sts = [st0, st0]
        ev = np.flatnonzero((rows.ev_ts >= t_lo) & (rows.ev_ts < t_end))
        sub = rows.subset_events(ev)
        sub_lab = sub.clicked >= 0
        o = np.lexsort((np.arange(len(sub.event)), sub.event))
        o = o[sub_lab[o]]
        hb_all = HistBatch.from_logs((cu, ci, ct, cr), (nu_, ni_, nt_, nr_), sub.ev_user, sub.ev_ts)
        K = self.K
        if self.mode == "kfold":           # B1: whole-window counts over the other users, scaled K/(K-1)
            wc, wi = ct < t_end, imp_ts < t_end
            sc = K / (K - 1.0)
            kf = []
            for g in range(K):
                a, b = wc & (cu % K != g), wi & (imp_user % K != g)
                kf.append((np.bincount(ci[a], minlength=n_items) * sc, np.bincount(imp_item[b], minlength=n_items) * sc,
                           np.bincount(imp_item[b], weights=imp_clk[b], minlength=n_items) * sc))
        X_list, y_list, ts_list, it_list, ev_list, d_imp, d_ctr = [], [], [], [], [], [], []
        sizes = np.bincount(sub.event[o], minlength=len(sub.ev_ts))
        groups = [(sz, f) for sz in np.unique(sizes[sizes > 0]) for f in ((0, 1) if fold_mode else (None,))]
        for sz, f in groups:
            es = np.flatnonzero((sizes == sz) & ((sub.ev_user % 2 == f) if f is not None else True))
            if len(es) == 0:
                continue
            st_g = sts[f] if f is not None else st0
            oo = o[np.isin(sub.event[o], es)]
            cand = sub.item[oo].reshape(-1, sz)
            evs = sub.event[oo].reshape(-1, sz)[:, 0]
            tq = sub.ev_ts[sub.event[oo]]
            it = sub.item[oo]
            if self.mode == "kfold":
                uf = sub.ev_user[sub.event[oo]] % K
                clk = np.zeros(len(it), F32); imp = np.zeros(len(it), F32); iclk = np.zeros(len(it), F32)
                tc = np.zeros(len(it), F32); ti = np.zeros(len(it), F32); tic = np.zeros(len(it), F32)
                for g in range(K):
                    m = uf == g
                    clk[m], imp[m], iclk[m] = kf[g][0][it[m]], kf[g][1][it[m]], kf[g][2][it[m]]
                    tc[m], ti[m], tic[m] = kf[g][0].sum(), kf[g][1].sum(), kf[g][2].sum()
                its = self._item_stat_feats(st_g, it, clk=clk, imp=imp, iclk=iclk, tot_clk=tc, tot_imp=ti, tot_iclk=tic)
            else:
                imp = asof_count(imp_item, imp_ts, it, tq).astype(F32)
                its = self._item_stat_feats(
                    st_g, it,
                    clk=asof_count(ci, ct, it, tq).astype(F32), imp=imp,
                    iclk=asof_count(imp_item[imp_clk > 0], imp_ts[imp_clk > 0], it, tq).astype(F32),
                    tot_clk=np.searchsorted(np.sort(ct), tq).astype(F32),
                    tot_imp=np.searchsorted(np.sort(imp_ts), tq).astype(F32),
                    tot_iclk=np.searchsorted(np.sort(imp_ts[imp_clk > 0]), tq).astype(F32))
            d_imp.append(np.asarray(imp, float)); d_ctr.append(its["item_ctr"].astype(float))
            X_list.append(self._X(st_g, hb_all.take(evs), cand, its))
            y_list.append(self._labels(sub, oo, hb_all.C, np.repeat(evs, sz), cand.ravel()))
            ts_list.append(tq); it_list.append(cand.ravel()); ev_list.append(np.repeat(evs, sz))
        X = np.concatenate(X_list); y = np.concatenate(y_list); tq = np.concatenate(ts_list)
        self.diag = dict(imp=np.concatenate(d_imp), ctr=np.concatenate(d_ctr), item=np.concatenate(it_list))
        va = tq >= t_va
        assert self.cfg["heads"] == "binary" and not self.cfg["shuffle_groups"]
        yk = _is_pos(y).astype(F32)
        if va.all() or not va.any():
            va = tq >= np.quantile(tq, 2 / 3)
            regime += "; early-stop = last third of the GBDT rows"
        self.fit_info = dict(regime=regime, train_rows=int((~va).sum()), es_rows=int(va.sum()), t_lo=int(t_lo),
                             t_va=int(t_va), t_end=int(t_end), mode=self.mode)
        self.task = "binary"
        assert not (fold_mode and self.cfg.get("short_fixed_rounds", 0))
        self.gbdt_bag = [gbdt.fit(X[~va], yk[~va], X[va], yk[va], task="binary", lib=self.lib, device=self.device,
                                  params=self.gbdt_params, rounds=self.max_rounds, early_stop=self.cfg["early_stop"],
                                  seed=self.cfg["seed"] + j, num_class=None)
                         for j in range(max(1, int(self.cfg.get("n_seeds", 1))))]
        self.gbdt = self.gbdt_bag[0]
        if self.new is not None:
            self._fit_new(st0, cu, ci, ct, cr, rows, t_lo, np.concatenate(ev_list), sub, hb_all,
                          np.concatenate(it_list), _is_pos(y))
        self.st = self._state(cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_end)
        self.n_items, self.n_users, self.t_end = n_items, n_users, t_end
        if self.new is not None:
            c = ct < t_end
            self._user_csr(cu[c], ci[c], n_users)
            self.recent = (np.zeros(0, np.int64),) * 4
            self.new.state = None
        _log(f"[B1 {self.mode}] regime {regime}; fit {time.time() - t:.0f}s; best_iter {self.gbdt[2]}")
        return self


def metrics(score, S, C, rng):                     # pooled.py
    ok = S >= 0; auc = np.empty(len(S)); acc = np.empty(len(S))
    for r in range(len(S)):
        k = np.flatnonzero(ok[r]); pos = score[r, C[r]]; neg = score[r, k[k != C[r]]]
        auc[r] = ((pos > neg) + 0.5 * (pos == neg)).mean()
        acc[r] = float(k[np.argmax(score[r, k] + 1e-9 * rng.random(len(k)))] == C[r])
    return auc, acc


def cuts(rows, split):
    evs = np.argsort(rows.ev_ts, kind="stable")
    if split == "A":
        cut = int(rows.ev_ts[evs[int(0.8 * len(evs))]]); return cut, cut, np.iinfo(np.int64).max
    return 1736553600, 1736553600, 1736640000


def q(x):
    return " ".join(f"p{p}={np.percentile(x, p):.3g}" for p in (10, 25, 50, 75, 90)) + f" mean={x.mean():.3g}"


def main():
    rows, *_ = R.load(sys.argv[1])
    seed, split = int(sys.argv[2]), sys.argv[3]
    control = "--control" in sys.argv
    cut, t0, t1 = cuts(rows, split)
    print(f"seed {seed}, split {split}, cut {cut}, test [{t0}, {t1})", flush=True)
    if control:                                    # pooled.py control, B1 model, seed 0
        perm = np.random.default_rng(0).permutation(rows.n_items); in_tr = rows.ev_ts[rows.event] < cut
        r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], np.where(in_tr, perm[rows.item], rows.item),
                              rows.ev_ts[rows.event], rows.clicked.astype(np.int64), rows.n_users, rows.n_items)
        tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut))
        te2 = r2.subset_events(np.flatnonzero((r2.ev_ts >= t0) & (r2.ev_ts < t1)))
        for nm, mk in (("B1", lambda: B1Model(mode="kfold", lib="lgb", device="cpu", seed=0)),):
            ctl = R.slate_auc(mk().fit(tr2, t_end=cut), tr2, te2, query_hist=False)
            print(f"CONTROL {nm} split {split} (permuted training item ids): within-slate AUC {ctl.mean():.4f} +- "
                  f"{ctl.std(ddof=1) / np.sqrt(len(ctl)):.4f} on {len(ctl):,} slates", flush=True)
        return
    rng = np.random.default_rng(seed)
    tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut))
    te = rows.subset_events(np.flatnonzero((rows.ev_ts >= t0) & (rows.ev_ts < t1)))
    clicks, negs = offer.logs_from_rows(tr, None)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te); keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
    S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]; hk = [hs[i] for i in keep]; ok = S >= 0
    print(f"test one-click slates (>= 2 items): {len(S):,}; users {len(np.unique(users)):,}", flush=True)
    sc = lambda m: np.where(ok, np.nan_to_num(m.score(hk, S), nan=0, neginf=-1), -np.inf)  # noqa: E731
    ship = offer.OfferModel(lib="lgb", device="cpu", seed=seed).fit(tr, t_end=cut)
    P = {"shipped": sc(ship)}
    print(f"shipped regime: {ship.fit_info['regime']}; t_lo {ship.fit_info['t_lo']} t_va {ship.fit_info['t_va']}", flush=True)
    copy = None
    if seed == 0:                                  # the copy must reproduce OfferModel exactly
        copy = B1Model(mode="asof", lib="lgb", device="cpu", seed=seed).fit(tr, t_end=cut)
        pc = sc(copy)
        print(f"copy(asof) == shipped: max |score diff| {np.abs(np.where(ok, pc - P['shipped'], 0)).max():.3g}", flush=True)
    b1 = B1Model(mode="kfold", lib="lgb", device="cpu", seed=seed).fit(tr, t_end=cut)
    P["B1"] = sc(b1)
    imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
    clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    g = clk.sum() / imp.sum(); ctr_i = (clk + 20 * g) / (imp + 20)
    Si = np.where(ok, S, 0); P["ctr"] = np.where(ok, ctr_i[Si], -np.inf)
    c1 = tr.clicked == 1; pcn = {}
    for u, i in zip(tr.ev_user[tr.event[c1]], tr.item[c1]):
        pcn[(int(u), int(i))] = pcn.get((int(u), int(i)), 0) + 1
    cnt = np.array([[pcn.get((int(u), int(i)), 0) if i >= 0 else 0 for i in s] for u, s in zip(users, S)], float)
    P["mode2"] = np.where(ok, cnt + 1e-3 * ctr_i[Si], -np.inf)
    M = {k: metrics(v, S, C, rng) for k, v in P.items()}
    uu, inv = np.unique(users, return_inverse=True); dr = rng.integers(0, len(uu), (1000, len(uu)))

    def se(d):
        n = np.bincount(inv).astype(float); s = np.bincount(inv, weights=d)
        return s.sum() / n.sum(), (s[dr].sum(1) / np.maximum(n[dr].sum(1), 1)).std()
    for k, (auc, acc) in M.items():
        print(f"   {k:<8} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f}", flush=True)
    for a, b in (("B1", "shipped"), ("B1", "ctr"), ("B1", "mode2"), ("shipped", "ctr"), ("shipped", "mode2")):
        da, sa = se(M[a][0] - M[b][0]); dc, sc_ = se(M[a][1] - M[b][1])
        print(f"   {a} - {b}: AUC {da:+.4f} +- {sa:.4f} (z {da / sa:+.2f}) | slate_acc {dc:+.4f} +- {sc_:.4f} (z {dc / sc_:+.2f})", flush=True)
    imp_names = __import__("toolkit.gbdt", fromlist=["x"]).importance
    for nm, m in (("shipped", ship), ("B1", b1)):
        print(f"   top features {nm} (best_iter {m.gbdt[2]}):", ", ".join(f"{n} {x:.0f}" for n, x in imp_names(m.gbdt, m.features, top=8)))
    # skew diagnostic: impressions / item_ctr of each GBDT training row vs of each served test candidate
    served_items = S[ok]
    st = b1.st
    gs = (st["iclk"].sum() + 1) / (st["imp"].sum() + 10)
    served_ctr = (st["iclk"][served_items] + 20 * gs) / (st["imp"][served_items] + 20)
    print("DIAG served (test candidates, whole window):  imp", q(st["imp"][served_items]), "| item_ctr", q(served_ctr))
    if copy is not None:
        print("DIAG train rows shipped (as-of):              imp", q(copy.diag["imp"]), "| item_ctr", q(copy.diag["ctr"]))
    print("DIAG train rows B1 (whole window, other users): imp", q(b1.diag["imp"]), "| item_ctr", q(b1.diag["ctr"]))
    print(f"DIAG std(item_ctr): served {served_ctr.std():.4f}; B1 train {b1.diag['ctr'].std():.4f}"
          + (f"; shipped train {copy.diag['ctr'].std():.4f}" if copy is not None else ""))


if __name__ == "__main__":
    main()
