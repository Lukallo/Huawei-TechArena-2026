#!/usr/bin/env python3
"""Executor P (PREREG2.md row P): OfferModel subclass adding ONE item feature
  item_rivalpop = (#distinct users with a click on the item before t, minus the row's own user if among them)
                  / (#distinct users with any click before t, minus the row's own user if among them)
FORM (fixed before any test result): the raw share, no log scaling.
Clicks = offer.click_log (clicked rows + history entries), all users, ts < t_end (like lane A's as-of item counts).
GBDT training rows: as-of (clicks strictly before the row's time), own user = the row's user.
Serving: whole fit window; own user's membership read from the scored history's click entries (all of the user's
training-period clicks; up to offer.LONG = 256 of them, see the truncation count printed).
Harness (splits, slates, metrics, control) = A/laneA_item.py, imported read-only.
  python laneP_rivalpop.py <round-2 input dir> <seed> <A|B> [variants ship,base,P] [--control]"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "A"))
import laneA_item as LA  # noqa
offer, R, G = LA.offer, LA.R, LA.G
F32 = np.float32
NM = "item_rivalpop"


class RivalPop(offer.OfferModel):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.new_feats = [NM]
        self.features = self.features + [NM]

    # ------------------------------------------------------------ as-of machinery
    def _prep(self, rows, t_end):
        cu, ci, ct = offer.click_log(rows)
        m = ct < t_end; cu, ci, ct = cu[m].astype(np.int64), ci[m].astype(np.int64), ct[m].astype(np.int64)
        ni = int(rows.n_items)
        key = cu * ni + ci
        o = np.lexsort((ct, key)); k, t = key[o], ct[o]
        first = np.r_[True, k[1:] != k[:-1]]
        fk, ft = k[first], t[first]                       # first click time per (user, item), sorted by key
        fi = fk % ni
        uo = np.lexsort((ct, cu)); us, ut = cu[uo], ct[uo]
        uf = np.r_[True, us[1:] != us[:-1]]
        self._P = dict(ni=ni, fk=fk, ft=ft, fi=fi, fit_t=ft,  # pair-level
                       ufu=us[uf], uft=ut[uf], uft_sorted=np.sort(ut[uf]))

    def _vals(self, users, items, tq):
        """As-of share for (user, item, t): strictly-before clicks."""
        P = self._P
        users = np.asarray(users, np.int64); items = np.asarray(items, np.int64); tq = np.asarray(tq, np.int64)
        n_i = offer.asof_count(P["fi"], P["ft"], items, tq).astype(np.float64)
        q = users * P["ni"] + items
        j = np.searchsorted(P["fk"], q); jj = np.minimum(j, len(P["fk"]) - 1)
        own = (P["fk"][jj] == q) & (P["ft"][jj] < tq)
        U = np.searchsorted(P["uft_sorted"], tq, side="left").astype(np.float64)
        j = np.searchsorted(P["ufu"], users); jj = np.minimum(j, len(P["ufu"]) - 1)
        ownU = (P["ufu"][jj] == users) & (P["uft"][jj] < tq)
        return ((n_i - own) / np.maximum(U - ownU, 1.0)).astype(F32)

    def _row_users(self, rows, t_end):
        """Replicates OfferModel.fit's GBDT-row grouping order -> list of per-call user arrays."""
        lab = rows.clicked >= 0
        r_ts = rows.ev_ts[rows.event]
        t_lo, _, regime = self._windows(int(r_ts[lab].min()) if lab.any() else t_end - offer.DAY, t_end)
        fold_mode = regime != "standard"
        ev = np.flatnonzero((rows.ev_ts >= t_lo) & (rows.ev_ts < t_end))
        sub = rows.subset_events(ev)
        o = np.lexsort((np.arange(len(sub.event)), sub.event)); o = o[(sub.clicked >= 0)[o]]
        sizes = np.bincount(sub.event[o], minlength=len(sub.ev_ts))
        out = []
        for sz in np.unique(sizes[sizes > 0]):
            for f in ((0, 1) if fold_mode else (None,)):
                es = np.flatnonzero((sizes == sz) & ((sub.ev_user % 2 == f) if f is not None else True))
                if len(es) == 0:
                    continue
                oo = o[np.isin(sub.event[o], es)]
                out.append((sub.item[oo].astype(np.int64), sub.ev_user[sub.event[oo]].astype(np.int64),
                            sub.ev_ts[sub.event[oo]].astype(np.int64)))
        return out

    # ------------------------------------------------------------ hooks
    def _item_stat_feats(self, st, items, clk=None, imp=None, iclk=None, tot_clk=None, tot_imp=None, tot_iclk=None):
        d = super()._item_stat_feats(st, items, clk, imp, iclk, tot_clk, tot_imp, tot_iclk)
        if clk is not None:                                # GBDT training row: as-of with the row's user
            it, us, tq = self._queue.pop(0)
            assert np.array_equal(it, np.asarray(items, np.int64)) and np.array_equal(tq, self._tq[1])
            d[NM] = self._vals(us, it, tq)
        else:                                              # serving goes through _X below (needs the user)
            raise RuntimeError("item_rivalpop at serving needs the scored histories (use score / score_raw)")
        return d

    def _X(self, st, hb, cand, item_stats=None, chunk=1024):
        if item_stats is None and getattr(self, "_serve_own", None) is not None:
            cs = np.maximum(cand, 0)
            its = super()._item_stat_feats(st, cs.ravel())
            nU = self.st["rp_U"] - self._serve_anyclk[:, None]
            its[NM] = ((self.st["rp_n"][cs] - self._serve_own) / np.maximum(nU, 1.0)).astype(F32).ravel()
            return super()._X(st, hb, cand, its, chunk)
        return super()._X(st, hb, cand, item_stats, chunk)

    def score_raw(self, histories, cand):
        cand = np.asarray(cand, np.int64)
        clk_sets = [{e[0] for e in h if e[2] in (offer.PLAY, offer.REPLAY)} for h in histories]
        self._serve_own = np.array([[c in s for c in row] for s, row in zip(clk_sets, cand)], np.float64)
        self._serve_anyclk = np.array([len(s) > 0 for s in clk_sets], np.float64)
        try:
            return super().score_raw(histories, cand)
        finally:
            self._serve_own = None

    def fit(self, rows, t_end=None):
        t_end = int(rows.ev_ts.max()) + 1 if t_end is None else int(t_end)
        self._prep(rows, t_end)
        self._queue = self._row_users(rows, t_end)
        orig = offer.asof_count
        first = [True]

        def rec(key_ev, t_ev, key_q, t_q):                  # first call of each group = clk, carries (items, tq)
            self._tq = (np.asarray(key_q, np.int64), np.asarray(t_q, np.int64))
            return orig(key_ev, t_ev, key_q, t_q)
        offer.asof_count = rec
        try:
            super().fit(rows, t_end)
        finally:
            offer.asof_count = orig
        assert not self._queue, "row-user replication out of sync"
        P = self._P
        self.st["rp_n"] = np.bincount(P["fi"], minlength=rows.n_items).astype(np.float64)  # distinct users / item
        self.st["rp_U"] = float(len(P["ufu"]))
        self._P = None; self._tq = None
        return self


def make(variant, seed):
    kw = dict(lib="lgb", device="cpu", seed=seed)
    return offer.OfferModel(**kw) if variant == "ship" else RivalPop(**kw)


def main():
    rows, *_ = R.load(sys.argv[1])
    seed = int(sys.argv[2]); split = sys.argv[3]
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else ["ship", "base", "P"]
    control = "--control" in sys.argv
    cut, t_hi = LA.cut_of(rows, split)
    print(f"seed {seed}, split {split}, cut {cut}, test end {t_hi}", flush=True)
    trm = rows.ev_ts < cut
    tem = (rows.ev_ts >= cut) & ((rows.ev_ts < t_hi) if t_hi else True)
    tr = rows.subset_events(np.flatnonzero(trm)); te = rows.subset_events(np.flatnonzero(tem))
    clicks, negs = offer.logs_from_rows(tr, None)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te); keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
    S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]; hk = [hs[i] for i in keep]; ok = S >= 0
    print(f"test slates {len(S):,}, users {len(np.unique(users)):,}", flush=True)
    cu = clicks[0]; nck = np.bincount(cu, minlength=rows.n_users)
    print(f"test users with > {offer.LONG} training clicks (history truncated): {int((nck[np.unique(users)] > offer.LONG).sum())}", flush=True)
    rng = np.random.default_rng(seed)
    if "base" in variants:
        imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
        clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
        g = clk.sum() / imp.sum(); ctr_i = (clk + 20 * g) / (imp + 20)
        Si = np.where(ok, S, 0); ctr = np.where(ok, ctr_i[Si], -np.inf)
        c1 = tr.clicked == 1; pc = {}
        for u, i in zip(tr.ev_user[tr.event[c1]], tr.item[c1]):
            pc[(int(u), int(i))] = pc.get((int(u), int(i)), 0) + 1
        cnt = np.array([[pc.get((int(u), int(i)), 0) if i >= 0 else 0 for i in s] for u, s in zip(users, S)], float)
        mode2 = np.where(ok, cnt + 1e-3 * ctr_i[Si], -np.inf)
        for nm, sc in (("ctr", ctr), ("mode2", mode2)):
            auc, acc = LA.metrics(sc, S, C, rng)
            np.savez(os.path.join(HERE, f"res_{split}_s{seed}_{nm}.npz"), auc=auc, acc=acc, users=users)
            print(f"{nm:<6} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f}", flush=True)
    for v in [x for x in variants if x != "base"]:
        t = time.time()
        m = make(v, seed).fit(tr, t_end=cut)
        sc = np.where(ok, np.nan_to_num(m.score(hk, S), nan=0, neginf=-1), -np.inf)
        auc, acc = LA.metrics(sc, S, C, rng)
        np.savez(os.path.join(HERE, f"res_{split}_s{seed}_{v}.npz"), auc=auc, acc=acc, users=users)
        imp_ = G.importance(m.gbdt, m.features, top=len(m.features))
        rank = {n: (j + 1, gn) for j, (n, gn) in enumerate(imp_)}
        tot = sum(gn for _, gn in imp_)
        print(f"{v:<6} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f} best_iter {m.gbdt[2]} "
              f"({time.time() - t:.0f}s); {len(m.features)} features", flush=True)
        print(f"       gain top8: " + ", ".join(f"{n} {gn:.0f}" for n, gn in imp_[:8])
              + (f" | new: {NM} rank {rank[NM][0]}/{len(imp_)} gain {rank[NM][1]:.0f} ({rank[NM][1] / tot:.1%})" if v == "P" else ""), flush=True)
        if v == "P":                                   # correlation with item_ctr on the serving rows of the test slates
            hb = m._hb(hk); cs = np.where(ok, S, -1)
            clk_sets = [{e[0] for e in h if e[2] in (offer.PLAY, offer.REPLAY)} for h in hk]
            m._serve_own = np.array([[c in s for c in row] for s, row in zip(clk_sets, cs)], np.float64)
            m._serve_anyclk = np.array([len(s) > 0 for s in clk_sets], np.float64)
            X = m._X(m.st, hb, cs); m._serve_own = None
            a = X[:, m.features.index(NM)]; b = X[:, m.features.index("item_ctr")]; f_ = np.isfinite(a) & np.isfinite(b)
            from scipy.stats import spearmanr
            print(f"       {NM} on test slate rows: mean {a[f_].mean():.4f} sd {a[f_].std():.4f}; corr with item_ctr "
                  f"pearson {np.corrcoef(a[f_], b[f_])[0, 1]:.3f} spearman {spearmanr(a[f_], b[f_])[0]:.3f}; "
                  f"corr with item_clk_share spearman {spearmanr(a[f_], X[f_, m.features.index('item_clk_share')])[0]:.3f}", flush=True)
    if control:                                        # permuted training item ids, decision variant P, seed-0 bijection
        perm = np.random.default_rng(0).permutation(rows.n_items); in_tr = rows.ev_ts[rows.event] < cut
        r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], np.where(in_tr, perm[rows.item], rows.item),
                              rows.ev_ts[rows.event], rows.clicked.astype(np.int64), rows.n_users, rows.n_items)
        t2m = (r2.ev_ts >= cut) & ((r2.ev_ts < t_hi) if t_hi else True)
        tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut)); te2 = r2.subset_events(np.flatnonzero(t2m))
        ctl = R.slate_auc(make("P", seed).fit(tr2, t_end=cut), tr2, te2, query_hist=False)
        print(f"control P (permuted training item ids): within-slate AUC {ctl.mean():.4f} +- "
              f"{ctl.std(ddof=1) / np.sqrt(len(ctl)):.4f} ({len(ctl):,} slates)", flush=True)


if __name__ == "__main__":
    main()
